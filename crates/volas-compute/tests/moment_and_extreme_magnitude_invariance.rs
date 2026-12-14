//! Bit-exact invariance across batch, checkpoint-restore, slice, and window APIs
//! under mixed magnitudes, 1e-17 floating-point noise, and extreme regimes.

use volas_compute::metadata::{BollLine, LinregLine, MaKind, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::window::{WindowMetric as M, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions, VolasError};

fn ws() -> volas_core::materialization::AdmittedWorkspace {
    MemoryBudget::with_cap(Some(64 << 20)).workspace("moment-invariance")
}

fn col_values(col: &Column) -> Vec<Option<f64>> {
    (0..col.len())
        .map(|r| col.is_valid(r).then(|| col.get_f64(r)))
        .collect()
}

fn same_bits(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        _ => false,
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit_signed(&mut self) -> f64 {
        (self.next_u64() % 2_000_001) as f64 / 1_000_000.0 - 1.0
    }

    fn gen_regime(&mut self, len: usize, regime: u64) -> Vec<f64> {
        (0..len)
            .map(|_| {
                let u = self.unit_signed();
                let e: i32 = match regime {
                    0 => 0,
                    1 => [0, 150, -150][(self.next_u64() % 3) as usize],
                    2 => [0, 300, -300, 0, 0, 0][(self.next_u64() % 6) as usize],
                    3 => [0, 16, 0, 0, 0, -16, 0, 0][(self.next_u64() % 8) as usize],
                    4 => [0, 0, 0, 0, 0, 0, 0, 307][(self.next_u64() % 8) as usize],
                    _ => [-320, -310, -305][(self.next_u64() % 3) as usize],
                };
                let base = if regime == 0 { 12345.67 + u * 1e-3 } else { u };
                let v = base * 10.0_f64.powi(e);
                if self.next_u64().is_multiple_of(37) { 0.0 } else { v }
            })
            .collect()
    }
}

fn assert_codec_paths_agree(
    tag: &str,
    codec: &IndicatorCodec,
    inputs: &[Vec<f64>],
    check_slices: bool,
) {
    let n = inputs[0].len();
    let cols: Vec<Column> = inputs.iter().map(|v| Column::f64(v.clone())).collect();
    let refs: Vec<&Column> = cols.iter().collect();
    let mut budget = MemoryBudget::with_cap(None);
    let w = ws();

    let batch = col_values(&codec.column(&refs, 0, &mut budget).unwrap());
    let pass = col_values(&codec.capture_pass(&refs, 0, 0..n, &[], &w).unwrap().values);
    for r in 0..n {
        assert!(
            same_bits(batch[r], pass[r]),
            "{tag} batch!=pass row {r}: {:?} vs {:?}",
            batch[r],
            pass[r]
        );
    }

    for split in 0..n {
        let before = codec.capture(&refs, 0, 0..split, &w).unwrap();
        let mut words = vec![0.0; before.word_len()];
        codec.write_words(&before, &mut words).unwrap();
        let mut state = codec.restore(&words, &w).unwrap();
        for row in split..n {
            let rin: Vec<Option<f64>> = inputs.iter().map(|v| Some(v[row])).collect();
            let StepOutcome::Value(got) = codec
                .advance_row(&mut state, row, &rin, Clock::Observations, &w)
                .unwrap()
            else {
                panic!("{tag} split {split} row {row}: unexpected non-value outcome");
            };
            assert!(
                same_bits(got, batch[row]),
                "{tag} restore@{split} row {row}: got {got:?} vs batch {:?}",
                batch[row]
            );
        }
    }

    if check_slices {
        let lookback = (0..n).find(|&r| batch[r].is_some()).unwrap_or(n);
        for st in [1usize, 3, 7, 12] {
            if st + lookback >= n {
                continue;
            }
            let sliced_cols: Vec<Column> = inputs
                .iter()
                .map(|v| Column::f64(v[st..].to_vec()))
                .collect();
            let sliced_refs: Vec<&Column> = sliced_cols.iter().collect();
            let part = col_values(&codec.column(&sliced_refs, st, &mut budget).unwrap());
            for r in (st + lookback)..n {
                assert!(
                    same_bits(batch[r], part[r - st]),
                    "{tag} full!=slice@{st} row {r}: full {:?} vs slice {:?}",
                    batch[r],
                    part[r - st]
                );
            }
        }
    }
}

#[test]
fn ring_second_moments_are_bit_identical_after_checkpoint_restore_with_noise() {
    // Exact rational oracle for Var(ddof=0) on [-2.1216100000000005e-17, 0.08250399999999991, 0.0]:
    // Python fractions.Fraction exact rounded f64 = 0.0015126466702222194 (0x3f58c87ffea81009).
    const EXACT_VAR0_ROW4_BITS: u64 = 0x3f58_c87f_fea8_1009;
    let series = vec![
        0.3,
        0.7,
        -2.1216100000000005e-17,
        0.08250399999999991,
        0.0,
        0.5,
        0.25,
    ];
    let codec = IndicatorCodec::new(
        K::WindowReduction { period: 3, reduction: Reduction::Var { ddof: 0 } },
        IndicatorOptions::default(),
    )
    .unwrap();
    let col = Column::f64(series.clone());
    let mut budget = MemoryBudget::with_cap(None);
    let batch = col_values(&codec.column(&[&col], 0, &mut budget).unwrap());
    assert_eq!(batch[4].unwrap().to_bits(), EXACT_VAR0_ROW4_BITS);
    assert_codec_paths_agree("var0_1e17_fixture", &codec, &[series], true);

    // Randomized 1e-17 noise + mixed-magnitude sweep across Var, Std, StandardDeviation, Correlation.
    let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
    for iter in 0..16 {
        let regime = iter % 5;
        let x = rng.gen_regime(20, regime);
        let y = rng.gen_regime(20, regime);
        for (name, kernel, paired) in [
            ("var0", K::WindowReduction { period: 3, reduction: Reduction::Var { ddof: 0 } }, false),
            ("std1", K::WindowReduction { period: 3, reduction: Reduction::Std { ddof: 1 } }, false),
            ("stddev", K::StandardDeviation { period: 3, multiplier: 1.0 }, false),
            ("correl", K::Correlation { period: 3 }, true),
        ] {
            let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
            let inputs = if paired { vec![x.clone(), y.clone()] } else { vec![x.clone()] };
            assert_codec_paths_agree(&format!("{name}_iter{iter}_r{regime}"), &codec, &inputs, true);
        }
    }
}

#[test]
fn window_request_second_moments_are_history_independent_across_regimes() {
    // Exact rational oracle for Var(ddof=1) on [-0.41290899999999997, 0.5269109999999999, 0.0]:
    // Python fractions.Fraction exact rounded f64 = 0.22189844610033327 (0x3fcc672b14845f08).
    const EXACT_VAR1_ROW4_BITS: u64 = 0x3fcc_672b_1484_5f08;
    let x = vec![
        -6.015349999999999e-17,
        0.767096,
        -0.41290899999999997,
        0.5269109999999999,
        0.0,
    ];
    let mut budget = MemoryBudget::with_cap(None);
    let req = WindowRequest::Trailing {
        window: 3,
        min_periods: 3,
        center: false,
        metric: M::Var(1),
        options: ReductionOptions::default(),
    };
    let full = col_values(&req.run(&Column::f64(x.clone()), None, &mut budget).unwrap());
    let alone = col_values(&req.run(&Column::f64(x[2..].to_vec()), None, &mut budget).unwrap());
    assert_eq!(full[4].unwrap().to_bits(), EXACT_VAR1_ROW4_BITS);
    assert_eq!(alone[2].unwrap().to_bits(), EXACT_VAR1_ROW4_BITS);

    let mut rng = XorShift64(0x517c_c1b7_2722_0a95);
    for iter in 0..24 {
        let regime = iter % 6;
        let data = rng.gen_regime(22, regime);
        let cx = Column::f64(data.clone());
        for metric in [M::Var(0), M::Var(1), M::Std(1), M::Sem(1)] {
            for wlen in [2usize, 3, 5, 7] {
                let req = WindowRequest::Trailing {
                    window: wlen,
                    min_periods: wlen,
                    center: false,
                    metric,
                    options: ReductionOptions::default(),
                };
                let full = col_values(&req.run(&cx, None, &mut budget).unwrap());
                for r in (wlen - 1)..data.len() {
                    let sx = Column::f64(data[r + 1 - wlen..=r].to_vec());
                    let alone = col_values(&req.run(&sx, None, &mut budget).unwrap());
                    assert!(
                        same_bits(full[r], alone[wlen - 1]),
                        "WindowRequest::{metric:?} w={wlen} iter={iter} r={regime} row={r}: full {:?} vs alone {:?}",
                        full[r],
                        alone[wlen - 1]
                    );
                }
            }
        }
    }
}

#[test]
fn bollinger_dense_batch_matches_step_resume_and_slice_across_mixed_magnitudes() {
    // Round the exact rational comoment RN(3·Σx² − (Σx)²), divide by 9,
    // then take the square root. Add twice that deviation to RN(Σx/3).
    const EXACT_BOLL_ROW4_BITS: u64 = 0x5f0174ca7f96570d;
    let fixture = vec![
        7.932240000000002e149,
        0.9427719999999999,
        -7.324560000000003e149,
        0.0,
        2.2162999999999924e-152,
        0.5,
    ];
    let codec = IndicatorCodec::new(
        K::Bollinger { period: 3, times: 2.0, line: BollLine::Upper },
        IndicatorOptions::default(),
    )
    .unwrap();
    let mut budget = MemoryBudget::with_cap(None);
    let batch = col_values(&codec.column(&[&Column::f64(fixture.clone())], 0, &mut budget).unwrap());
    assert_eq!(batch[4].unwrap().to_bits(), EXACT_BOLL_ROW4_BITS);
    assert_codec_paths_agree("boll_1e150_fixture", &codec, &[fixture], true);

    let mut rng = XorShift64(0x2545_f491_4f6c_dd1d);
    for iter in 0..24 {
        let regime = iter % 5;
        let data = rng.gen_regime(24, regime);
        for line in [BollLine::Upper, BollLine::Lower, BollLine::Width] {
            let codec = IndicatorCodec::new(
                K::Bollinger { period: 3, times: 2.0, line },
                IndicatorOptions::default(),
            )
            .unwrap();
            assert_codec_paths_agree(&format!("boll_{line:?}_it{iter}_r{regime}"), &codec, std::slice::from_ref(&data), true);
        }
    }
}

#[test]
fn extreme_magnitude_batch_matches_step_resume_and_slice_for_linreg_cci_kama_t3() {
    // 1. LinearRegression(3) at 1e299/1e306 mixed magnitudes.
    // Exact rational oracle for window [4.058070000000003e299, -0.343179, 0.1749590000000001]:
    // -6.763450000000004e298 (0xfdf9dab28fd2f751).
    const EXACT_LINREG_BITS: u64 = 0xfdf9_dab2_8fd2_f751;
    let lr_series = vec![
        1.0e306,
        -1.0e306,
        0.5,
        0.25,
        -0.75,
        0.125,
        4.058070000000003e299,
        -0.343179,
        0.1749590000000001,
        0.5,
    ];
    let lr_codec = IndicatorCodec::new(
        K::LinearRegression { period: 3, line: LinregLine::Value },
        IndicatorOptions::default(),
    )
    .unwrap();
    let mut budget = MemoryBudget::with_cap(None);
    let lr_batch = col_values(&lr_codec.column(&[&Column::f64(lr_series.clone())], 0, &mut budget).unwrap());
    assert_eq!(lr_batch[8].unwrap().to_bits(), EXACT_LINREG_BITS);
    assert_codec_paths_agree("linreg_extreme", &lr_codec, &[lr_series], true);

    // 2. CCI(3) at 1e±306 mixed magnitudes.
    let mut rng = XorShift64(0xd1b5_4a32_d192_ed03);
    for iter in 0..8 {
        let mut h = rng.gen_regime(20, 2);
        let mut l = rng.gen_regime(20, 2);
        let c = rng.gen_regime(20, 2);
        for i in 0..20 {
            let (hi, lo) = (h[i].max(l[i]), h[i].min(l[i]));
            h[i] = hi;
            l[i] = lo;
        }
        let cci_codec = IndicatorCodec::new(
            K::CommodityChannel { period: 3 },
            IndicatorOptions::default(),
        )
        .unwrap();
        assert_codec_paths_agree(&format!("cci_extreme_{iter}"), &cci_codec, &[h, l, c], true);
    }

    // 3. KAMA(3) and T3(2, 0.6) in the 1e-308 subnormal regime.
    let subnormal = rng.gen_regime(28, 5);
    let kama_codec = IndicatorCodec::new(
        K::MovingAverage(MaStage::new(3, 6).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_codec_paths_agree("kama_subnormal", &kama_codec, std::slice::from_ref(&subnormal), false);

    let t3_codec = IndicatorCodec::new(
        K::Tillson { period: 2, vfactor: 0.6 },
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_codec_paths_agree("t3_subnormal", &t3_codec, &[subnormal], false);
}

#[test]
fn linear_regression_rounds_the_exact_rational_window_across_batch_slice_and_resume() {
    let codec = IndicatorCodec::new(
        K::LinearRegression { period: 3, line: LinregLine::Value },
        IndicatorOptions::default(),
    ).unwrap();
    let assert_series = |series: Vec<f64>, expected: &[u64]| {
        let mut budget = MemoryBudget::with_cap(None);
        let col = Column::f64(series.clone());
        let batch = codec.column(&[&col], 0, &mut budget).unwrap();
        assert_eq!(expected.len(), series.len() - 2);
        for (i, &oracle) in expected.iter().enumerate() {
            assert!(batch.is_valid(i + 2));
            assert_eq!(batch.get_f64(i + 2).to_bits(), oracle, "row {}", i + 2);
        }
        assert_codec_paths_agree("exact linear regression", &codec, &[series], true);
    };

    // Independently generated with Python Fraction.from_float. For three
    // points the last fitted value is RN((-oldest + 2·middle + 5·newest) / 6).
    let cases = [
        (0x4a7f901f7371c4ca, [1e+150, 1e-150, 1.0], [
            0x5ee6c8e44ef93f9a, 0xdf07e1219e91180a, 0xdef7346cf377fad7,
            0x5edbd9d06bf976a6, 0xdf101e33620e5a39, 0xdf003df8d8799d2e,
            0x5ee2dd3e4fafc163, 0x5eb97532944e4434, 0xdef9857d95f4dcb1,
            0x5ef6609dde023c76, 0x5ef22380d677c3cb, 0xdeda119c3dc0c8e9,
            0x5f098da316c828f0, 0xdf01b7f831f9088f, 0xdf0049608cd4a185,
            0x5ee65a1976f2cc44, 0x5ebb7e92c92153e7, 0x5ea5fedbd41aa985,
            0xdf02ea471dcea1c7, 0xdeedfd423d0a4720, 0x5eddfd423d0a4720,
            0xbfd0c00000000000,
        ]),
        (0xdcecfb25d6ed2c8f, [1e+300, 1e-300, 1.0], [
            0xfe0f83612cb89b21, 0x818e3bdd24918dfc, 0x817bd1f5e61bd93e,
            0x3fe60eaaaaaaaaab, 0x3fc35aaaaaaaaaab, 0xbfc8055555555555,
            0x3f99800000000000, 0x019133e67f02d758, 0x3fd3a2aaaaaaaaab,
            0xfe21939332b85686, 0x7e1d064589388ee1, 0x7e1843cd7a207773,
            0x7e246c4468ec6489, 0x7e13c90220a06165, 0xfe03c90220a06165,
            0x3fd2000000000000, 0x3fd08aaaaaaaaaab, 0x3fc0c00000000000,
            0x3fa6c00000000000, 0x3fa6800000000000, 0xbf96800000000000,
            0xbfe352aaaaaaaaab,
        ]),
        (0x0e93f43f45a439a0, [1e+307, 1.0, 1.0], [
            0xff4fbe90264ae184, 0xffa34ea17796bd45, 0xff8ee4358c246208,
            0x7f7ee4358c246208, 0x3fe7e95555555555, 0xbfad2aaaaaaaaaab,
            0xff9a489f93be263c, 0xff8506e60fcb51c9, 0xff91dff0456990ee,
            0x7f3005419221015b, 0x7f80dadcfc680ec4, 0xff5e68caaf72cc11,
            0xbfbef55555555555, 0x3fc4f00000000000, 0xff9709edd9ff2aff,
            0xff826e57e198ef33, 0x7f726e57e198ef33, 0xbfd45d5555555555,
            0x3fe8115555555555, 0xbfa8400000000000, 0xffa330f68c62344c,
            0xff92f8004de8db64,
        ]),
    ];
    for (seed, scales, expected) in cases {
        let mut rng = XorShift64(seed);
        let series = (0..24).map(|_| {
            let mantissa = ((rng.next_u64() % 2047) as f64 - 1023.0) / 1024.0;
            mantissa * scales[(rng.next_u64() % 3) as usize]
        }).collect();
        assert_series(series, &expected);
    }
    assert_series(
        vec![
            5.916800000000002e149, 0.353942, 4.7086200000000005e149, -6.549890000000002e149,
            -0.60225, -4.528290000000002e149, 4.952989999999997e-151, 5.299250000000002e149,
            -4.602160000000001e149, 1.69326e-151, -0.49766699999999997,
        ],
        &[0x5ef6f98d89550216, 0xdefe6980fd8fc81a, 0xdef73650ebd854dc, 0xdef4f970a6953c3a, 0xdee79c0231d27330, 0x5f0438246ae09baf, 0xdef02dbe1f6da110, 0xdef2e78f083d3064, 0x5ed7fe9abff55627],
    );
    assert_series(
        vec![
            0.47151199999999993, 0.7044159999999999, -0.660031, -2.849120000000002e306,
            -0.75766, 6.694610000000004e306, 0.680043, 0.8865369999999999,
        ],
        &[0xbfd9341d61c9011f, 0xff8b0c6d5c49b92c, 0xff75a38ab03afa89, 0x7fa13dd2a9030fd2, 0x7f896c29966566a9, 0xff796c29966566a9],
    );
}

#[test]
fn subnormal_t3_and_adaptive_period_banks_agree_with_capture() {
    let selectors: Vec<_> = (0..40).map(|i| if i % 2 == 0 { 2.0 } else { 3.0 }).collect();
    for scale in [1e-316, 1e-308] {
        let series: Vec<_> = (1..=40).map(|i| i as f64 * scale).collect();
        let close = Column::f64(series.clone());
        let selection = Column::f64(selectors.clone());
        let cases: [(K, &[&Column], usize); 3] = [
            (K::MovingAverage(MaStage::new(2, 8).unwrap()), &[&close], 6),
            (K::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(8).unwrap() }, &[&close, &selection], 12),
            (K::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(6).unwrap() }, &[&close, &selection], if scale == 1e-316 { 5 } else { 22 }),
        ];
        for (case, (kernel, inputs, row)) in cases.into_iter().enumerate() {
            let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
            let mut budget = MemoryBudget::with_cap(None);
            let batch = col_values(&codec.column(inputs, 0, &mut budget).unwrap());
            let capture = col_values(&codec.capture_pass(inputs, 0, 0..40, &[], &ws()).unwrap().values);
            assert_eq!(
                batch.iter().map(|x| x.map(f64::to_bits)).collect::<Vec<_>>(),
                capture.iter().map(|x| x.map(f64::to_bits)).collect::<Vec<_>>(),
                "case {case}, scale {scale:e}",
            );
            let actual = batch[row].unwrap().to_bits();
            if case == 2 {
                // On this monotone ramp, |net change| equals the total variation,
                // so the adaptive coefficient is (2/3)². These bits follow the
                // scalar EMA recurrence, starting at the last seed input.
                let oracle = if scale == 1e-316 { 0x5fd3113 } else { 0x438cc7aa63e141 };
                assert_eq!(actual, oracle);
            } else {
                // Each seeded period-2 EMA lags the ramp by half a row.
                // Three generalized DEMA stages with v=0.7 lag by 0.45 rows.
                // Allow the intermediate EMA rounding here. The entry-point
                // comparison above requires exact bits for every row.
                let expected = (row as f64 + 0.55) * scale;
                assert!(actual.abs_diff(expected.to_bits()) <= 4);
            }
        }
    }
}

#[cfg(volas_test_work)]
#[test]
fn bollinger_overflowing_squares_do_not_rescan_each_window() {
    use volas_numeric::exact::work::measure_work;

    const N: usize = 10_000;
    const W: usize = 2001;
    let high = 2.0_f64.powi(600);
    let input = Column::f64((0..N).map(|i| if i % 2 == 0 { high } else { 1.0 }).collect());
    let codec = IndicatorCodec::new(
        K::Bollinger { period: W, times: 2.0, line: BollLine::Upper },
        IndicatorOptions::default(),
    ).unwrap();
    let mut budget = MemoryBudget::with_cap(None);
    let (output, work) = measure_work(48 * N, || codec.column(&[&input], 0, &mut budget).unwrap());
    assert!(work >= W, "the wide window recovery must be counted");
    for row in W - 1..N {
        let high_count = if row % 2 == 0 { W.div_ceil(2) } else { W / 2 };
        let count = W as f64;
        // In units of 2^600, the low price is below a rounding bit.
        // The exact comoment rounds to high_count · low_count in these units.
        let variance = (high_count * (W - high_count)) as f64 / (count * count);
        let expected = high * (high_count as f64 / count + 2.0 * variance.sqrt());
        assert_eq!(output.get_f64(row).to_bits(), expected.to_bits(), "row {row}");
    }
}

#[test]
fn indicator_extrema_share_window_reduction_integer_admission() {
    // This is an input-conversion contract even for extrema that would select
    // a different row. The neighboring exact integer remains admissible.
    let opts = IndicatorOptions::default();
    let rounded = Column::i64(vec![0, (1_i64 << 53) + 1]);
    let exact = Column::i64(vec![0, 1_i64 << 53]);
    let mut budget = MemoryBudget::with_cap(None);
    for (reduction, indicator, from, expected) in [
        (
            Reduction::Max,
            volas_compute::indicators::hhv as fn(&Column, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>,
            volas_compute::indicators::hhv_from as fn(&Column, usize, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>,
            (1_i64 << 53) as f64,
        ),
        (Reduction::Min, volas_compute::indicators::llv, volas_compute::indicators::llv_from, 0.0),
    ] {
        let codec = IndicatorCodec::new(K::WindowReduction { period: 2, reduction }, opts).unwrap();
        // The directive lowers to this WindowReduction with the same options.
        let error = codec.column(&[&rounded], 11, &mut budget).unwrap_err();
        assert!(matches!(error, VolasError::PrecisionLoss(_)));
        assert_eq!(from(&rounded, 2, 11, opts, &mut budget).unwrap_err().to_string(), error.to_string());
        assert!(matches!(indicator(&rounded, 2, opts, &mut budget), Err(VolasError::PrecisionLoss(_))));
        let output = indicator(&exact, 2, opts, &mut budget).unwrap();
        assert!(!output.is_valid(0));
        assert_eq!(output.get_f64(1).to_bits(), expected.to_bits());
    }
}

#[test]
fn squeeze_channel_uses_the_certified_deviation_on_dense_and_selected_rows() {
    use volas_compute::indicators::ttm_squeeze_on;
    use volas_core::Validity;

    let options = IndicatorOptions::default();
    // High=1 and low=0 give a true range of 1 on every complete row.
    // Fraction.from_float for each close in [0.1, 0.55, 0.7] gives a
    // population deviation of 0x1.0511de5a8265fp-2 under the certified
    // moment rounding contract. The Bollinger and Keltner widths touch.
    let width = f64::from_bits(0x3fd0_511d_e5a8_265f);
    for (prices, validity) in [
        (vec![0.5, 0.1, 0.55, 0.7], vec![true, true, true, true]),
        (vec![0.5, 0.1, 0.0, 0.0, 0.0, 0.55, 0.7], vec![true, true, false, false, false, true, true]),
    ] {
        let n = prices.len();
        let mask = Validity::from_valid_iter(n, validity).unwrap();
        let high = Column::f64_with(vec![1.0; n], mask.clone()).unwrap();
        let low = Column::f64_with(vec![0.0; n], mask.clone()).unwrap();
        let close = Column::f64_with(prices, mask).unwrap();
        let mut budget = MemoryBudget::with_cap(None);
        let touching = ttm_squeeze_on(&high, &low, &close, 3, 1.0, width, 0, options, &mut budget).unwrap();
        let inside = ttm_squeeze_on(&high, &low, &close, 3, 1.0, width.next_up(), 0, options, &mut budget).unwrap();
        assert!(touching.is_valid(n - 1) && inside.is_valid(n - 1));
        assert_eq!(touching.get_f64(n - 1), 0.0);
        assert_eq!(inside.get_f64(n - 1), 1.0);
    }
}

#[test]
fn commodity_channel_reads_the_same_mean_deviation_in_dense_and_borrowed_windows() {
    let codec = IndicatorCodec::new(K::CommodityChannel { period: 3 }, IndicatorOptions::default()).unwrap();
    let series = vec![0.0, 0.0, 3.0, 0.0, 3.0];
    let col = Column::f64(series.clone());
    let mut budget = MemoryBudget::with_cap(None);
    let actual = codec.column(&[&col, &col, &col], 0, &mut budget).unwrap();
    // For [0, 0, 3], the mean is 1, the deviation is 4/3 and
    // the numerator is 2. CCI reads 2 / (0.015 · 4/3).
    assert_eq!(actual.get_f64(2).to_bits(), 100.0_f64.to_bits());
    assert_codec_paths_agree("mean absolute deviation", &codec, &[series.clone(), series.clone(), series], true);
}

#[test]
fn sample_variance_deviation_and_error_agree_with_hand_computed_moments() {
    use volas_core::Validity;

    // With one missing value the trailing window still observes [0, 0, 3].
    // Its mean is 1 and its squared deviations sum to 6.
    let valid = Validity::from_valid_iter(4, [true, false, true, true]).unwrap();
    let masked = Column::f64_with(vec![0.0, 99.0, 0.0, 3.0], valid).unwrap();
    let dense = Column::f64(vec![0.0, 0.0, 3.0]);
    let mut budget = MemoryBudget::with_cap(None);
    for (metric, reduction, expected) in [
        (M::Var(1), Reduction::Var { ddof: 1 }, 3.0),
        (M::Std(1), Reduction::Std { ddof: 1 }, 3.0_f64.sqrt()),
        (M::Sem(1), Reduction::Sem { ddof: 1 }, 1.0),
    ] {
        let request = WindowRequest::Trailing {
            window: 4,
            min_periods: 3,
            center: false,
            metric,
            options: ReductionOptions { skipna: true, ..ReductionOptions::default() },
        };
        let result = request.run(&masked, None, &mut budget).unwrap();
        assert!(result.is_valid(3));
        assert_eq!(result.get_f64(3).to_bits(), expected.to_bits());

        let codec = IndicatorCodec::new(
            K::WindowReduction { period: 3, reduction },
            IndicatorOptions::default(),
        ).unwrap();
        let pass = codec.capture_pass(&[&dense], 0, 0..3, &[], &ws()).unwrap();
        assert!(pass.values.is_valid(2));
        assert_eq!(pass.values.get_f64(2).to_bits(), expected.to_bits());
    }
}
