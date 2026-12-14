//! Bit-exact invariance across batch, checkpoint-restore, slice, and window APIs
//! under mixed magnitudes, 1e-17 floating-point noise, and extreme regimes.

use volas_compute::metadata::{BollLine, LinregLine, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel as K, StepOutcome};
use volas_compute::window::{WindowMetric as M, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions};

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
    // Exact Decimal-120 oracle for Bollinger(3, 2.0, Upper) on
    // [-7.324560000000003e149, 0.0, 2.2162999999999924e-152]:
    // 4.464141393610319e149 (0x5f0174ca7f96570c).
    const EXACT_BOLL_ROW4_BITS: u64 = 0x5f01_74ca_7f96_570c;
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
    assert!(
        batch[4].unwrap().to_bits().abs_diff(EXACT_BOLL_ROW4_BITS) <= 1,
        "row 4 bits {:016x} vs oracle {:016x}",
        batch[4].unwrap().to_bits(),
        EXACT_BOLL_ROW4_BITS,
    );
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
