//! Regression tests for `volas-compute` kernel fixes.

use volas_compute::indicators;
use volas_compute::metadata::{BollLine, DirectionalLine, KdjLine, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::materialization::AllocSink;
use volas_core::{
    Column, DType, MemoryBudget, NanPolicy, Reduction, ReductionOptions,
    Validity, VolasError,
};

fn capture_pass_test(
    codec: &IndicatorCodec,
    inputs: &[&Column],
    origin: usize,
    rows: std::ops::Range<usize>,
    sink: &mut AllocSink<'_, '_>,
) -> volas_compute::resume::IndicatorCapture {
    codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: inputs, origin: volas_core::PhysicalRow(origin) },
            rows: volas_core::PhysicalRow(origin + rows.start)..volas_core::PhysicalRow(origin + rows.end),
            marks: &[],
            initial: None,
        })
        .unwrap()
        .capture(sink)
        .unwrap()
}

fn col_opt_f64(values: &[Option<f64>]) -> Column {
    let payload: Vec<f64> = values.iter().map(|v| v.unwrap_or(0.0)).collect();
    let validity =
        Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    Column::f64_with(payload, validity).unwrap()
}

/// `Direction` `adxr` checkpoint round-trip with NA rows where `lag.count < reachable(rows)`.
#[test]
fn adxr_ring_snapshot_roundtrip_with_na_rows() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional {
            line: DirectionalLine::Adxr,
            period: 3,
        },
        IndicatorOptions::default(),
    )
    .unwrap();

    // 12 rows with NA gaps so lag.count < reachable(12) == 3.
    let mut h = Vec::new();
    let mut l = Vec::new();
    let mut c = Vec::new();
    for row in 0..12usize {
        if row == 2 || row == 5 || row == 8 {
            h.push(None);
            l.push(None);
            c.push(None);
        } else {
            let base = 100.0 + row as f64 * 1.5;
            h.push(Some(base + 2.0));
            l.push(Some(base - 1.5));
            c.push(Some(base + 0.5));
        }
    }
    let ch = col_opt_f64(&h);
    let cl = col_opt_f64(&l);
    let cc = col_opt_f64(&c);
    let full = capture_pass_test(&codec, &[&ch, &cl, &cc], 0, 0..12, &mut sink);

    // Restore at split = 6 (where lag.count == 0 < reachable(6) == 1) and step through row 11.
    let split = 6;
    let prefix = capture_pass_test(&codec, &[&ch, &cl, &cc], 0, 0..split, &mut sink);
    let mut words = vec![0.0; prefix.end.word_len()];
    codec.write_words(&prefix.end, &mut words).unwrap();
    let mut state = codec.restore(&words, &mut sink).unwrap();

    for row in split..12 {
        let outcome = codec
            .advance_row(&mut state, row, &[h[row], l[row], c[row]], Clock::Observations, &mut sink)
            .unwrap();
        let expected = full.values.is_valid(row).then(|| full.values.get_f64(row));
        match (outcome, expected) {
            (StepOutcome::Value(Some(g)), Some(w)) => {
                assert_eq!(g.to_bits(), w.to_bits(), "adxr mismatch at row {row}");
            }
            (StepOutcome::Value(None), None) => {}
            other => panic!("adxr mismatch at row {row}: {other:?}"),
        }
        // Round-trip checkpoint through both write_words/restore and encode_state/decode_state.
        let mut snap = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut snap).unwrap();
        {
            let mut b = MemoryBudget::unbounded();
            let mut s = b.scope();
            let mut chk = s.sink("indicator checkpoint");
            codec.restore(&snap, &mut chk).unwrap();
            drop(chk);
            s.commit();
        }
        codec.restore(&snap, &mut sink).unwrap();
        let mut record = sink.vec::<u8>(0).unwrap();
        codec.encode_state(&state, &mut record, &mut sink).unwrap();
        let decoded = codec.decode_state(record.as_slice(), &mut sink).unwrap();
        assert_eq!(decoded.cursor().next_row, row + 1);
    }
    drop(sink);
    ws_scope.commit();
}

/// `DirectionalStage::read` accepts valid `poisoned=true, extremes=None` state under `Clock::Positions`.
#[test]
fn directional_stage_poisoned_without_extremes_roundtrips() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let options = IndicatorOptions {
        recursive_clock: Clock::Positions,
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional {
            line: DirectionalLine::Adx,
            period: 2,
        },
        options,
    )
    .unwrap();

    let mut state = codec.start(0, &mut sink).unwrap();
    // Row 0: valid bar -> sets extremes.
    codec
        .advance_row(&mut state, 0, &[Some(10.0), Some(8.0), Some(9.0)], Clock::Positions, &mut sink)
        .unwrap();
    // Row 1: NaN bar -> poisons DirectionalStage (seen=1, poisoned=true).
    codec
        .advance_row(&mut state, 1, &[Some(f64::NAN), Some(8.0), Some(9.0)], Clock::Positions, &mut sink)
        .unwrap();
    // Row 2: NA bar under Clock::Positions -> clears extremes = None while poisoned stays true!
    codec
        .advance_row(&mut state, 2, &[None, None, None], Clock::Positions, &mut sink)
        .unwrap();

    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();

    {
        let mut budget = MemoryBudget::unbounded();
        let mut s = budget.scope();
        let mut chk = s.sink("indicator checkpoint");
        codec.restore(&words, &mut chk).unwrap();
        drop(chk);
        s.commit();
    }
    let mut restored = codec.restore(&words, &mut sink).unwrap();

    // Advance both original and restored with a subsequent valid bar; both must stay poisoned (NaN).
    let StepOutcome::Value(v1) = codec
        .advance_row(&mut state, 3, &[Some(11.0), Some(9.0), Some(10.0)], Clock::Positions, &mut sink)
        .unwrap()
    else {
        panic!("unexpected outcome");
    };
    let StepOutcome::Value(v2) = codec
        .advance_row(&mut restored, 3, &[Some(11.0), Some(9.0), Some(10.0)], Clock::Positions, &mut sink)
        .unwrap()
    else {
        panic!("unexpected outcome");
    };
    assert_eq!(v1.map(f64::to_bits), v2.map(f64::to_bits));
    drop(sink);
    ws_scope.commit();
}

/// `stddev`/`var`/`sem`/`correl`/`Cov`/`Corr` are bit-exact between full series and
/// fresh tail slice after out-of-window non-exact history.
#[test]
fn window_moments_heal_inexact_csum_for_full_vs_slice_bit_exactness() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let opt = IndicatorOptions::default();

    // Prefix forces Csum::is_exact() == false via catastrophic scale jump, then ordinary tail.
    let period = 3usize;
    let tail_x = [1.1, 2.3, 3.7, 4.2, 5.9, 6.4, 7.1, 8.8];
    let tail_y = [2.4, 1.9, 4.1, 3.3, 6.2, 5.7, 8.0, 7.5];
    let mut full_x = vec![1e16, 1.0, -1e16, 1e-16, 1e16];
    let mut full_y = vec![-1e16, 2.0, 1e16, -1e-16, -1e16];
    let prefix_len = full_x.len();
    full_x.extend_from_slice(&tail_x);
    full_y.extend_from_slice(&tail_y);

    let col_fx = Column::f64(full_x);
    let col_fy = Column::f64(full_y);
    let col_tx = Column::f64(tail_x.to_vec());
    let col_ty = Column::f64(tail_y.to_vec());

    let single_kernels = [
        ("stddev", IndicatorKernel::StandardDeviation { period, multiplier: 1.0 }),
        ("var", IndicatorKernel::WindowReduction { period, reduction: Reduction::Var { ddof: 0 } }),
        ("std", IndicatorKernel::WindowReduction { period, reduction: Reduction::Std { ddof: 1 } }),
        ("sem", IndicatorKernel::WindowReduction { period, reduction: Reduction::Sem { ddof: 1 } }),
        ("sum", IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum }),
        ("mean", IndicatorKernel::WindowReduction { period, reduction: Reduction::Mean }),
        ("sma", IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap())),
        ("wma", IndicatorKernel::MovingAverage(MaStage::new(period, 2).unwrap())),
        ("trima", IndicatorKernel::MovingAverage(MaStage::new(period, 5).unwrap())),
    ];
    for (name, kernel) in single_kernels {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let full_out = capture_pass_test(&codec, &[&col_fx], 0, 0..col_fx.len(), &mut sink).values;
        let slice_out = capture_pass_test(&codec, &[&col_tx], prefix_len, 0..col_tx.len(), &mut sink).values;
        for i in (period - 1)..tail_x.len() {
            let f = full_out.get_f64(prefix_len + i);
            let s = slice_out.get_f64(i);
            assert_eq!(
                f.to_bits(),
                s.to_bits(),
                "{name} full-vs-slice divergence at tail row {i}: full={f:?} vs slice={s:?}"
            );
        }
    }

    // HistoricalVolatility requires positive prices for log-returns.
    let mut hv_full = vec![1e16, 1.0, 1e-16, 1e16, 1.0];
    let hv_prefix = hv_full.len();
    hv_full.extend_from_slice(&tail_x);
    let col_hv_full = Column::f64(hv_full);
    let hv_codec = IndicatorCodec::new(
        IndicatorKernel::HistoricalVolatility { period, annualization: 252.0 },
        opt,
    )
    .unwrap();
    let hv_f = capture_pass_test(&hv_codec, &[&col_hv_full], 0, 0..col_hv_full.len(), &mut sink).values;
    let hv_s = capture_pass_test(&hv_codec, &[&col_tx], hv_prefix, 0..col_tx.len(), &mut sink).values;
    for i in period..tail_x.len() {
        assert_eq!(
            hv_f.get_f64(hv_prefix + i).to_bits(),
            hv_s.get_f64(i).to_bits(),
            "hv full-vs-slice divergence at tail row {i}"
        );
    }

    let pair_kernels = [
        ("correl", IndicatorKernel::Correlation { period }),
        ("cov", IndicatorKernel::WindowReduction { period, reduction: Reduction::Cov { ddof: 1 } }),
        ("corr", IndicatorKernel::WindowReduction { period, reduction: Reduction::Corr }),
    ];
    for (name, kernel) in pair_kernels {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let full_out = capture_pass_test(&codec, &[&col_fx, &col_fy], 0, 0..col_fx.len(), &mut sink).values;
        let slice_out = capture_pass_test(&codec, &[&col_tx, &col_ty], prefix_len, 0..col_tx.len(), &mut sink).values;
        for i in (period - 1)..tail_x.len() {
            let f = full_out.get_f64(prefix_len + i);
            let s = slice_out.get_f64(i);
            assert_eq!(
                f.to_bits(),
                s.to_bits(),
                "{name} full-vs-slice divergence at tail row {i}: full={f:?} vs slice={s:?}"
            );
        }
    }
    drop(sink);
    ws_scope.commit();
}

/// Independent Lagrange-identity naive oracle for `S_ab = Σ_{i<j} (a_i - a_j)(b_i - b_j)`
/// (equals `n * Σ(a_i - ā)(b_i - b̄)`), computed directly without `Csum` or `certified_comoment`.
fn naive_lagrange_comoment(xs: &[f64], ys: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..xs.len() {
        for j in (i + 1)..xs.len() {
            total += (xs[i] - xs[j]) * (ys[i] - ys[j]);
        }
    }
    total
}

/// Public `WindowRequest` (`Var`/`Std`/`Sem`) and `indicators::*` (`stddev`/`var`/`correl`)
/// plus ring `WindowReduction` (`Var`/`Std`/`Sem`/`Cov`/`Corr`) must be bit-identical
/// between full series and true-origin slices after `1e200` / `-6.114e156` overflow and
/// mixed-magnitude history, matching independent exact/rational oracles.
#[test]
fn second_moment_windows_are_bit_identical_after_overflow_and_mixed_magnitude_history() {
    let mut budget = MemoryBudget::unbounded();
    let mut ws_budget = MemoryBudget::with_cap(4 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let opt = IndicatorOptions::default();

    // 1. Exact rational oracle (Python `fractions.Fraction`):
    //    `Var(ddof=0)` over period=4 after `-6.114166038803977e156` overflow leaves at row 5.
    let overflow_x = vec![
        -0.9495844868927508,
        -6.114166038803977e156,
        -1.0097044625054918,
        6.233922602257573,
        -4.221156691534134,
        -1.8756354892435487,
    ];
    let exact_var0_bits: u64 = 0x402e8378ab7aa0cd;
    let col_full = Column::f64(overflow_x.clone());
    let col_slice = Column::f64(overflow_x[2..].to_vec());

    let var_codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction {
            period: 4,
            reduction: Reduction::Var { ddof: 0 },
        },
        opt,
    )
    .unwrap();
    let full_ring = capture_pass_test(&var_codec, &[&col_full], 0, 0..col_full.len(), &mut sink).values;
    let slice_ring = capture_pass_test(&var_codec, &[&col_slice], 2, 0..col_slice.len(), &mut sink).values;
    assert_eq!(full_ring.get_f64(5).to_bits(), exact_var0_bits);
    assert_eq!(slice_ring.get_f64(3).to_bits(), exact_var0_bits);

    let full_ind_var = indicators::var(&col_full, 4, 0, opt, &mut budget).unwrap();
    let slice_ind_var = indicators::var(&col_slice, 4, 2, opt, &mut budget).unwrap();
    assert_eq!(full_ind_var.get_f64(5).to_bits(), exact_var0_bits);
    assert_eq!(slice_ind_var.get_f64(3).to_bits(), exact_var0_bits);

    // 2. Exact rational oracle (Python `fractions.Fraction`) on PUBLIC `WindowRequest::Trailing`:
    //    22-row series with `-4.6680512046023114e156` at row 8; tail [19..22] has exact Var(1).
    let mut win_data = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
        -4.6680512046023114e156,
        1.5, -2.5, 3.5, -4.5, 5.5, -6.5, 7.5, -8.5, 9.5, -10.5,
        7.0245171401016115,
        -1.1170032310881406,
        -2.193103746002607,
    ];
    let exact_var1_bits: u64 = 0x403966b18f460f3d;
    let col_win_full = Column::f64(win_data.clone());
    let col_win_slice = Column::f64(win_data[9..].to_vec());

    for metric in [WindowMetric::Var(1), WindowMetric::Std(1), WindowMetric::Sem(1)] {
        let req = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
            min_periods: volas_compute::ObsCount(3),
            center: false,
            metric,
            options: ReductionOptions::default(),
        };
        let out_full = req.run(&col_win_full, None, &mut budget).unwrap();
        let out_slice = req.run(&col_win_slice, None, &mut budget).unwrap();
        let fv = out_full.get_f64(21);
        let sv = out_slice.get_f64(12);
        assert_eq!(
            fv.to_bits(),
            sv.to_bits(),
            "WindowRequest {metric:?} diverged full vs slice after overflow history"
        );
        if matches!(metric, WindowMetric::Var(1)) {
            assert_eq!(fv.to_bits(), exact_var1_bits);
        }
    }
    // Also check `kernels::rolling_std` on the same series.
    let rstd_full =
        volas_compute::kernels::rolling_std(&col_win_full, 3, 1, 0, opt, &mut budget).unwrap();
    let rstd_slice =
        volas_compute::kernels::rolling_std(&col_win_slice, 3, 1, 9, opt, &mut budget).unwrap();
    assert_eq!(rstd_full.get_f64(21).to_bits(), rstd_slice.get_f64(12).to_bits());

    // 3. `1e200` expiring at a non-anchor row (period=5, row 6 % 5 != 0):
    //    single-column `var`/`stddev`/`Var`/`Std`/`Sem` and pair `correl`/`Corr`/`Cov`.
    let x_1e200 = vec![
        1.0,
        1e200,
        0.0012252752846631397,
        0.00824217894655703,
        0.002639876207718597,
        0.00516939650526489,
        0.0034225159321032736,
    ];
    let col_x_full = Column::f64(x_1e200.clone());
    let col_x_slice = Column::f64(x_1e200[2..].to_vec());
    let oracle_sxx = naive_lagrange_comoment(&x_1e200[2..], &x_1e200[2..]);
    let oracle_var0 = oracle_sxx / (5.0 * 5.0);
    let oracle_std0 = oracle_var0.sqrt();
    let oracle_sem1 = (oracle_sxx / (5.0 * 4.0) / 5.0).sqrt();

    let ind_var_f = indicators::var(&col_x_full, 5, 0, opt, &mut budget).unwrap();
    let ind_var_s = indicators::var(&col_x_slice, 5, 2, opt, &mut budget).unwrap();
    assert_eq!(ind_var_f.get_f64(6).to_bits(), ind_var_s.get_f64(4).to_bits());
    assert!((ind_var_f.get_f64(6) - oracle_var0).abs() <= oracle_var0 * 1e-14);

    let ind_std_f = indicators::stddev(&col_x_full, 5, 1.0, 0, opt, &mut budget).unwrap();
    let ind_std_s = indicators::stddev(&col_x_slice, 5, 1.0, 2, opt, &mut budget).unwrap();
    assert_eq!(ind_std_f.get_f64(6).to_bits(), ind_std_s.get_f64(4).to_bits());
    assert!((ind_std_f.get_f64(6) - oracle_std0).abs() <= oracle_std0 * 1e-14);

    for (name, reduction, oracle) in [
        ("Var(0)", Reduction::Var { ddof: 0 }, oracle_var0),
        ("Std(0)", Reduction::Std { ddof: 0 }, oracle_std0),
        ("Sem(1)", Reduction::Sem { ddof: 1 }, oracle_sem1),
    ] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period: 5, reduction },
            opt,
        )
        .unwrap();
        let f_out = capture_pass_test(&codec, &[&col_x_full], 0, 0..7, &mut sink).values;
        let s_out = capture_pass_test(&codec, &[&col_x_slice], 2, 0..5, &mut sink).values;
        assert_eq!(
            f_out.get_f64(6).to_bits(),
            s_out.get_f64(4).to_bits(),
            "{name} diverged full vs slice at non-anchor 1e200 expiry"
        );
        assert!((f_out.get_f64(6) - oracle).abs() <= oracle * 1e-14);
    }

    let px = vec![
        1.0,
        1e200,
        0.00235936724752173,
        0.006606883830765003,
        0.010522552024461923,
        0.0033813497816169054,
        0.0018869027092323879,
    ];
    let py = vec![
        1.0,
        1e200,
        0.002981156142889791,
        0.010575855473423344,
        0.0010943559617955134,
        0.006776839788485514,
        0.006773674460540916,
    ];
    let cpx_f = Column::f64(px.clone());
    let cpy_f = Column::f64(py.clone());
    let cpx_s = Column::f64(px[2..].to_vec());
    let cpy_s = Column::f64(py[2..].to_vec());
    let o_xx = naive_lagrange_comoment(&px[2..], &px[2..]);
    let o_yy = naive_lagrange_comoment(&py[2..], &py[2..]);
    let o_xy = naive_lagrange_comoment(&px[2..], &py[2..]);
    let o_corr = o_xy / (o_xx * o_yy).sqrt();
    let o_cov1 = o_xy / (5.0 * 4.0);

    let correl_f = indicators::correl(&cpx_f, &cpy_f, 5, 0, opt, &mut budget).unwrap();
    let correl_s = indicators::correl(&cpx_s, &cpy_s, 5, 2, opt, &mut budget).unwrap();
    assert_eq!(correl_f.get_f64(6).to_bits(), correl_s.get_f64(4).to_bits());
    assert!((correl_f.get_f64(6) - o_corr).abs() <= 1e-14);

    for (name, reduction, oracle) in [
        ("Corr", Reduction::Corr, o_corr),
        ("Cov(1)", Reduction::Cov { ddof: 1 }, o_cov1),
    ] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period: 5, reduction },
            opt,
        )
        .unwrap();
        let f_out = capture_pass_test(&codec, &[&cpx_f, &cpy_f], 0, 0..7, &mut sink).values;
        let s_out = capture_pass_test(&codec, &[&cpx_s, &cpy_s], 2, 0..5, &mut sink).values;
        assert_eq!(
            f_out.get_f64(6).to_bits(),
            s_out.get_f64(4).to_bits(),
            "{name} diverged full vs slice at non-anchor 1e200 expiry"
        );
        assert!((f_out.get_f64(6) - oracle).abs() <= oracle.abs().max(1.0) * 1e-14);
    }

    // 4. Mixed-magnitude (non-overflowing 2^±50) prefix followed by ordinary tail.
    win_data[8] = 2.0_f64.powi(50);
    win_data[7] = 2.0_f64.powi(-50);
    let col_mix_full = Column::f64(win_data.clone());
    let col_mix_slice = Column::f64(win_data[9..].to_vec());
    let req_var1 = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(3),
        center: false,
        metric: WindowMetric::Var(1),
        options: ReductionOptions::default(),
    };
    let mix_full = req_var1.run(&col_mix_full, None, &mut budget).unwrap();
    let mix_slice = req_var1.run(&col_mix_slice, None, &mut budget).unwrap();
    assert_eq!(mix_full.get_f64(21).to_bits(), exact_var1_bits);
    assert_eq!(mix_slice.get_f64(12).to_bits(), exact_var1_bits);
    drop(sink);
    ws_scope.commit();
}

/// `ultosc` and `imi` preserve IEEE `±inf` across batch, resume, and bounded paths.
#[test]
fn ultosc_and_imi_ieee_infinity_batch_and_resume() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let opt = IndicatorOptions::default();
    let mut budget = MemoryBudget::unbounded();

    // ULTOSC: high[4] = +inf => tr[4] = +inf, bp[4] finite => all 3 period ratios = 0.0 => 0.0!
    let h = Column::f64(vec![12.0, 13.0, 14.0, 15.0, f64::INFINITY, 17.0, 18.0]);
    let l = Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
    let c = Column::f64(vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]);
    let batch_ult = indicators::ultosc(&h, &l, &c, 2, 3, 4, 0, opt, &mut budget).unwrap();
    assert_eq!(batch_ult.get_f64(4), 0.0, "ultosc with high=+inf must yield 0.0, not NaN");

    let ult_codec =
        IndicatorCodec::new(IndicatorKernel::UltimateOscillator { periods: [2, 3, 4] }, opt)
            .unwrap();
    let pass_ult = capture_pass_test(&ult_codec, &[&h, &l, &c], 0, 0..7, &mut sink).values;
    assert_eq!(pass_ult.get_f64(4).to_bits(), 0.0_f64.to_bits());

    // Resume from row 3 across row 4 (+inf).
    let before = ult_codec.capture(&[&h, &l, &c], 0, 0..3, &mut sink).unwrap();
    let mut words = vec![0.0; before.word_len()];
    ult_codec.write_words(&before, &mut words).unwrap();
    let mut state = ult_codec.restore(&words, &mut sink).unwrap();
    for row in 3..7 {
        let StepOutcome::Value(got) = ult_codec
            .advance_row(
                &mut state,
                row,
                &[Some(h.get_f64(row)), Some(l.get_f64(row)), Some(c.get_f64(row))],
                Clock::Observations,
                &mut sink,
            )
            .unwrap()
        else {
            panic!("unexpected rescale");
        };
        let expected = batch_ult.is_valid(row).then(|| batch_ult.get_f64(row));
        assert_eq!(
            got.map(f64::to_bits),
            expected.map(f64::to_bits),
            "ultosc resume mismatch at row {row}"
        );
    }

    // IMI: open[3] = +inf => down[3] = +inf, up finite => 100 * up / +inf = 0.0!
    let o = Column::f64(vec![10.0, 11.0, 12.0, f64::INFINITY, 14.0, 15.0]);
    let ic = Column::f64(vec![11.0, 12.0, 13.0, 13.5, 15.0, 16.0]);
    let batch_imi = indicators::imi(&o, &ic, 3, 0, opt, &mut budget).unwrap();
    assert_eq!(batch_imi.get_f64(3), 0.0, "imi with open=+inf must yield 0.0, not NaN");

    let imi_codec =
        IndicatorCodec::new(IndicatorKernel::IntradayMomentum { period: 3 }, opt).unwrap();
    let pass_imi = capture_pass_test(&imi_codec, &[&o, &ic], 0, 0..6, &mut sink).values;
    assert_eq!(pass_imi.get_f64(3).to_bits(), 0.0_f64.to_bits());

    let before = imi_codec.capture(&[&o, &ic], 0, 0..2, &mut sink).unwrap();
    let mut words = vec![0.0; before.word_len()];
    imi_codec.write_words(&before, &mut words).unwrap();
    let mut state = imi_codec.restore(&words, &mut sink).unwrap();
    for row in 2..6 {
        let StepOutcome::Value(got) = imi_codec
            .advance_row(
                &mut state,
                row,
                &[Some(o.get_f64(row)), Some(ic.get_f64(row))],
                Clock::Observations,
                &mut sink,
            )
            .unwrap()
        else {
            panic!("unexpected rescale");
        };
        let expected = batch_imi.is_valid(row).then(|| batch_imi.get_f64(row));
        assert_eq!(
            got.map(f64::to_bits),
            expected.map(f64::to_bits),
            "imi resume mismatch at row {row}"
        );
    }
    drop(sink);
    ws_scope.commit();
}

/// `increase` unified batch and resume produce identical Bool output and NaN errors.
#[test]
fn increase_unified_batch_and_resume() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let mut budget = MemoryBudget::unbounded();
    let data = col_opt_f64(&[Some(1.0), Some(2.0), None, Some(3.0), Some(2.5), Some(4.0)]);

    for clock in [Clock::Observations, Clock::Positions] {
        let opt = IndicatorOptions {
            window_clock: clock,
            ..IndicatorOptions::default()
        };
        let via_entry = indicators::increase_from(&data, 2, 1, 10, opt, &mut budget).unwrap();
        let codec = IndicatorCodec::new(
            IndicatorKernel::Increase {
                repeat: 2,
                direction: 1,
            },
            opt,
        )
        .unwrap();
        let via_codec = codec.column(&[&data], volas_core::PhysicalRow(10), &mut budget).unwrap();
        let via_pass = capture_pass_test(&codec, &[&data], 10, 0..data.len(), &mut sink).values;
        assert_eq!(via_entry.dtype(), DType::Bool);
        assert_eq!(via_codec.dtype(), DType::Bool);
        assert_eq!(via_pass.dtype(), DType::Bool);
        for row in 0..data.len() {
            let a = via_entry.is_valid(row).then(|| via_entry.as_bool().unwrap()[row]);
            let b = via_codec.is_valid(row).then(|| via_codec.as_bool().unwrap()[row]);
            let c = via_pass.is_valid(row).then(|| via_pass.as_bool().unwrap()[row]);
            assert_eq!(a, b, "increase entry vs codec mismatch at row {row} ({clock:?})");
            assert_eq!(a, c, "increase entry vs capture_pass mismatch at row {row} ({clock:?})");
        }
    }
    drop(sink);
    ws_scope.commit();

    // NanPolicy::Raise reports exact origin-based row without duplicate " at row " suffix.
    let raise = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let with_nan = col_opt_f64(&[Some(f64::NAN), None, Some(2.0)]);
    let err = indicators::increase_from(&with_nan, 1, 1, 50, raise, &mut budget).unwrap_err();
    match &err {
        VolasError::Value(msg) => {
            assert!(msg.ends_with(" at row 50"), "unexpected error: {msg}");
            assert_eq!(msg.matches(" at row ").count(), 1, "duplicate row suffix: {msg}");
        }
        other => panic!("expected Value error, got {other:?}"),
    }
}

/// `SpillExhausted` maps to `VolasError::Memory` reporting real budget cap/source.
#[test]
fn spill_exhausted_reports_real_budget_cap_and_source() {
    let period = 64;
    let mut vals = vec![1.0; period * 2];
    vals[0] = f64::MAX;
    vals[1] = 1e-300;
    vals[2] = -f64::MAX;
    let ordinary = Column::f64(vec![1.0; vals.len()]);
    let spanning = Column::f64(vals);
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();

    // Find tight cap that admits ordinary output but exhausts spill recovery on spanning input.
    let mut lo = 0u64;
    let mut hi = 1u64 << 20;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut b = MemoryBudget::with_cap(mid);
        if codec.column(&[&ordinary], volas_core::PhysicalRow(0), &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo + 32;
    let mut tight = MemoryBudget::with_cap(cap);
    let err = codec.column(&[&spanning], volas_core::PhysicalRow(0), &mut tight).unwrap_err();
    match &err {
        VolasError::Memory(msg) => {
            assert!(
                msg.message.contains(&format!("the memory budget of {cap} bytes")),
                "spill error must report real cap/source via over_budget_for_spill, got: {}",
                msg.message
            );
        }
        other => panic!("expected Memory error, got {other:?}"),
    }
}

/// `Pipeline::{allocate, decode}` accumulate resident bytes across stages.
#[test]
fn pipeline_allocate_and_decode_track_resident_bytes_across_stages() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::Kdj {
            period_rsv: 256,
            period_k: 3,
            period_d: 3,
            init: 50.0,
            line: KdjLine::J,
        },
        IndicatorOptions::default(),
    )
    .unwrap();

    let n = 300;
    let h = Column::f64((0..n).map(|i| 105.0 + i as f64).collect());
    let l = Column::f64((0..n).map(|i| 95.0 + i as f64).collect());
    let c = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());

    let mut ample_budget = MemoryBudget::with_cap(1 << 20);
    let mut ample_scope = ample_budget.scope();
    let mut ample = ample_scope.sink("window healing and resume contracts");
    let pass = capture_pass_test(&codec, &[&h, &l, &c], 0, 0..n, &mut ample);
    let mut pass_after = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut pass_after).unwrap();
    drop(ample);
    ample_scope.commit();
    let peak = codec.peak_state_bytes_for_prefix(n).unwrap();
    assert!(peak > 0);

    // A workspace smaller than total pipeline stage storage must reject both capture (allocate) and restore (decode).
    {
        let mut small_budget = MemoryBudget::with_cap((peak / 2) as u64);
        let mut small_scope = small_budget.scope();
        let mut too_small = small_scope.sink("window healing and resume contracts");
        assert!(matches!(codec.capture(&[&h, &l, &c], 0, 0..n, &mut too_small), Err(VolasError::Memory(_))));
        assert!(matches!(codec.restore(&pass_after, &mut too_small), Err(VolasError::Memory(_))));
        drop(too_small);
    }

    // A workspace with full peak + margin must succeed for both capture (allocate) and restore (decode).
    {
        let mut suff_budget = MemoryBudget::with_cap((peak + 4096) as u64);
        let mut suff_scope = suff_budget.scope();
        let mut sufficient = suff_scope.sink("window healing and resume contracts");
        assert!(codec.capture(&[&h, &l, &c], 0, 0..n, &mut sufficient).is_ok());
        assert!(codec.restore(&pass_after, &mut sufficient).is_ok());
        drop(sufficient);
        suff_scope.commit();
    }
}

/// Full series vs non-aligned `origin`-suffix slice for `correl`, `cov`, `corr`, `vwma`, `cog`,
/// and single-series moment rings under repeated extreme scale transitions (`1e12` / `1e-8`).
#[test]
fn correl_and_cov_origin_suffix_slice_matches_full() {
    let mut ws_budget = MemoryBudget::with_cap(4 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let opt = IndicatorOptions::default();
    let n = 400usize;
    let origin = 123usize;
    let period = 5usize;

    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (bits >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let mut walk = 1000.0;
    for i in 0..n {
        walk += (next_u() - 0.5) * std::f64::consts::PI;
        let scale = if (i / 13) % 2 == 0 { 1e12 } else { 1e-8 };
        x.push(walk * scale);
        y.push((100.0 + 800.0 * next_u()) * std::f64::consts::SQRT_2 * scale);
    }

    let col_fx = Column::f64(x.clone());
    let col_fy = Column::f64(y.clone());
    let col_sx = Column::f64(x[origin..].to_vec());
    let col_sy = Column::f64(y[origin..].to_vec());

    let pair_kernels = [
        ("correl", IndicatorKernel::Correlation { period }),
        ("cov", IndicatorKernel::WindowReduction { period, reduction: Reduction::Cov { ddof: 1 } }),
        ("corr", IndicatorKernel::WindowReduction { period, reduction: Reduction::Corr }),
        ("vwma", IndicatorKernel::VolumeWeightedAverage { period }),
    ];
    for (name, kernel) in pair_kernels {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let full = capture_pass_test(&codec, &[&col_fx, &col_fy], 0, 0..n, &mut sink).values;
        let slice = capture_pass_test(&codec, &[&col_sx, &col_sy], origin, 0..(n - origin), &mut sink).values;
        for i in (period - 1)..(n - origin) {
            let f = full.get_f64(origin + i);
            let s = slice.get_f64(i);
            assert_eq!(
                f.to_bits(),
                s.to_bits(),
                "{name} full-vs-origin-slice divergence at row {}: full={f:?} slice={s:?}",
                origin + i
            );
        }
    }

    let single_kernels = [
        ("stddev", IndicatorKernel::StandardDeviation { period, multiplier: 1.0 }),
        ("var", IndicatorKernel::WindowReduction { period, reduction: Reduction::Var { ddof: 0 } }),
        ("std", IndicatorKernel::WindowReduction { period, reduction: Reduction::Std { ddof: 1 } }),
        ("sem", IndicatorKernel::WindowReduction { period, reduction: Reduction::Sem { ddof: 1 } }),
        ("cog", IndicatorKernel::CenterOfGravity { period }),
    ];
    for (name, kernel) in single_kernels {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let full = capture_pass_test(&codec, &[&col_fx], 0, 0..n, &mut sink).values;
        let slice = capture_pass_test(&codec, &[&col_sx], origin, 0..(n - origin), &mut sink).values;
        for i in (period - 1)..(n - origin) {
            let f = full.get_f64(origin + i);
            let s = slice.get_f64(i);
            assert_eq!(
                f.to_bits(),
                s.to_bits(),
                "{name} full-vs-origin-slice divergence at row {}: full={f:?} slice={s:?}",
                origin + i
            );
        }
    }

    // Immediate post-expiry non-aligned origin (origin = 3, period = 5) from first full window.
    let probe = vec![
        0.05, 1e-5, 2e-16, 0.0067209999999999995, -0.009224999999999999,
        -0.004961999999999999, -0.009548, -0.003646,
    ];
    let probe_full = Column::f64(probe.clone());
    let probe_slice = Column::f64(probe[3..].to_vec());
    for (name, kernel) in [
        ("var0", IndicatorKernel::WindowReduction { period: 5, reduction: Reduction::Var { ddof: 0 } }),
        ("var1", IndicatorKernel::WindowReduction { period: 5, reduction: Reduction::Var { ddof: 1 } }),
        ("std1", IndicatorKernel::WindowReduction { period: 5, reduction: Reduction::Std { ddof: 1 } }),
        ("sem1", IndicatorKernel::WindowReduction { period: 5, reduction: Reduction::Sem { ddof: 1 } }),
        ("stddev", IndicatorKernel::StandardDeviation { period: 5, multiplier: 1.0 }),
    ] {
        let codec = IndicatorCodec::new(kernel, opt).unwrap();
        let full = capture_pass_test(&codec, &[&probe_full], 0, 0..probe.len(), &mut sink).values;
        let slice = capture_pass_test(&codec, &[&probe_slice], 3, 0..(probe.len() - 3), &mut sink).values;
        assert_eq!(
            full.get_f64(7).to_bits(),
            slice.get_f64(4).to_bits(),
            "{name} diverged at first post-expiry window (row 7)"
        );
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn bollinger_extreme_magnitude_batch_matches_step() {
    let mut ws_budget = MemoryBudget::with_cap(4 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("window healing and resume contracts");
    let opt = IndicatorOptions::default();
    let mut budget = MemoryBudget::unbounded();
    let series = [
        vec![1.01508e-298, 99.871, 9.9851e-299, 98.962, 100.976, 98.402, 1.01304e-298],
        vec![1e-300, 1e300, 1e-300, 1e300, 1e150, 1e-150, 1e150, 1e-150],
    ];
    for data in series {
        let col = Column::f64(data.clone());
        for line in [BollLine::Upper, BollLine::Lower, BollLine::Width] {
            let codec = IndicatorCodec::new(
                IndicatorKernel::Bollinger { period: 4, times: 2.0, line },
                opt,
            )
            .unwrap();
            let batch = codec.column(&[&col], volas_core::PhysicalRow(0), &mut budget).unwrap();
            let pass = capture_pass_test(&codec, &[&col], 0, 0..data.len(), &mut sink).values;
            let mut state = codec.start(0, &mut sink).unwrap();
            for (row, &val) in data.iter().enumerate() {
                let StepOutcome::Value(stepped) = codec
                    .advance_row(&mut state, row, &[Some(val)], Clock::Observations, &mut sink)
                    .unwrap()
                else {
                    panic!("unexpected rescale for Bollinger {line:?} at row {row}");
                };
                assert_eq!(batch.is_valid(row), pass.is_valid(row));
                assert_eq!(batch.is_valid(row), stepped.is_some());
                if let Some(sv) = stepped {
                    let bv = batch.get_f64(row);
                    let pv = pass.get_f64(row);
                    assert_eq!(
                        bv.to_bits(),
                        pv.to_bits(),
                        "Bollinger {line:?} batch vs capture_pass mismatch at row {row}: {bv:?} vs {pv:?}"
                    );
                    assert_eq!(
                        bv.to_bits(),
                        sv.to_bits(),
                        "Bollinger {line:?} batch vs step mismatch at row {row}: {bv:?} vs {sv:?}"
                    );
                }
            }
        }
    }
    drop(sink);
    ws_scope.commit();
}
