mod support;

use support::{assert_exact_cap_boundary, assert_reclaimed, capped_budget, tracked_budget};
use volas_compute::{
    IndicatorCodec, IndicatorKernel, indicators as prod, metadata::LinregLine,
};
use volas_core::materialization::{
    AllocLayout, AllocSink, BufferLayout, DirectWideSpillLayout, MemoryBudget, VecLayout,
};
use volas_core::{Column, NanPolicy, ReductionOptions, VolasError};
use volas_compute::indicators::{IchimokuLine, MikeLine};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};

fn col(values: &[f64]) -> Column {
    Column::f64(values.to_vec())
}

fn prop_options() -> IndicatorOptions {
    IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() }
}

fn with_sink<R>(cap: u64, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
    let (handle, mut budget) = capped_budget(cap);
    let result = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("recovery budget test");
        f(&mut sink)
    };
    assert_eq!(handle.committed(), 0, "memory budget leaked debit");
    result
}

fn measure_sink_peak(f: impl FnOnce(&mut AllocSink<'_, '_>)) -> u64 {
    let (handle, mut budget) = tracked_budget();
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("recovery peak probe");
        f(&mut sink);
    }
    assert_eq!(handle.committed(), 0, "tracked probe leaked debit");
    u64::try_from(handle.report().peak_committed_bytes).expect("peak fits u64")
}

fn measure_budget_peak(f: impl FnOnce(&mut MemoryBudget)) -> u64 {
    let (handle, mut budget) = tracked_budget();
    f(&mut budget);
    u64::try_from(handle.report().peak_committed_bytes).expect("peak fits u64")
}

fn wide_binade_prices(len: usize) -> Vec<f64> {
    (0..len).map(|i| 2.0_f64.powi(-1020 + (i % 35) as i32 * 60)).collect()
}

#[test]
fn emv_resume_recovery_respects_tight_workspace() {
    let period = 3;
    let codec = IndicatorCodec::new(IndicatorKernel::EaseOfMovement { period }, prop_options()).unwrap();
    // Ordinary step determines the exact base peak requirement without recovery.
    let ord_h = col(&[2.0, 3.0, 4.0, 5.0]);
    let ord_l = col(&[1.0, 2.0, 3.0, 4.0]);
    let ord_v = col(&[10.0; 4]);
    let cap = with_sink(1 << 20, |ample| {
        let st = codec.capture(&[&ord_h, &ord_l, &ord_v], 0, 0..3, ample).unwrap();
        measure_sink_peak(|ws| {
            let mut st = st;
            codec.advance_row(&mut st, 3, &[Some(5.0), Some(4.0), Some(10.0)], Clock::Observations, ws).unwrap();
        })
    });
    // Recovery-triggering step: alternating extreme high with tiny volume makes emv_term_at overflow,
    // entering emv_window_wide_at with QuotientSum recovery.
    let high = col(&[f64::MAX, f64::MAX / 2.0, f64::MAX, f64::MAX / 2.0]);
    let low = col(&[0.0; 4]);
    let volume = col(&[f64::MIN_POSITIVE; 4]);
    let bar = [Some(f64::MAX / 2.0), Some(0.0), Some(f64::MIN_POSITIVE)];
    with_sink(1 << 20, |ample| {
        let mut state = codec.capture(&[&high, &low, &volume], 0, 0..3, ample).unwrap();
        let res = with_sink(cap, |tight| {
            codec.advance_row(&mut state, 3, &bar, Clock::Observations, tight)
        });
        assert!(matches!(res, Err(VolasError::Memory(_))));
        let recovery_peak = measure_sink_peak(|ws| {
            let mut state = state;
            codec.advance_row(&mut state, 3, &bar, Clock::Observations, ws).unwrap();
        });
        assert!(recovery_peak > cap);
    });
}

#[test]
fn beta_resume_recovery_respects_tight_workspace() {
    let period = 3;
    let codec = IndicatorCodec::new(IndicatorKernel::Beta { period }, prop_options()).unwrap();
    let ord_x = col(&[1.0, 2.0, 3.0, 4.0]);
    let ord_y = col(&[1.0, 3.0, 2.0, 5.0]);
    let cap = with_sink(1 << 20, |ample| {
        let st = codec.capture(&[&ord_x, &ord_y], 0, 0..3, ample).unwrap();
        measure_sink_peak(|ws| {
            let mut st = st;
            codec.advance_row(&mut st, 3, &[Some(4.0), Some(5.0)], Clock::Observations, ws).unwrap();
        })
    });
    let x = col(&[1.0, 2.0, 1.0, 2.0]);
    let y = col(&[f64::MIN_POSITIVE, f64::MAX, f64::MIN_POSITIVE, f64::MAX]);
    let bar = [Some(2.0), Some(f64::MAX)];
    with_sink(1 << 20, |ample| {
        let mut state = codec.capture(&[&x, &y], 0, 0..3, ample).unwrap();
        let res = with_sink(cap, |tight| {
            codec.advance_row(&mut state, 3, &bar, Clock::Observations, tight)
        });
        assert!(matches!(res, Err(VolasError::Memory(_))));
        let recovery_peak = measure_sink_peak(|ws| {
            let mut state = state;
            codec.advance_row(&mut state, 3, &bar, Clock::Observations, ws).unwrap();
        });
        assert!(recovery_peak > cap);
    });
}

#[test]
fn wvad_resume_recovery_respects_tight_workspace() {
    let period = 2;
    let codec = IndicatorCodec::new(
        IndicatorKernel::WilliamsVariableAccumulationDistribution { period },
        prop_options(),
    ).unwrap();
    let ord = [col(&[1.0; 3]), col(&[2.0; 3]), col(&[0.5; 3]), col(&[1.5; 3]), col(&[10.0; 3])];
    let cap = with_sink(1 << 20, |ample| {
        let mut st = codec.capture(&[&ord[0], &ord[1], &ord[2], &ord[3], &ord[4]], 0, 0..2, ample).unwrap();
        measure_sink_peak(|ws| {
            codec.advance_row(&mut st, 2, &[Some(1.0), Some(2.0), Some(0.5), Some(1.5), Some(10.0)], Clock::Observations, ws).unwrap();
        })
    });
    let open = col(&[0.0; 3]);
    let high = col(&[f64::MAX; 3]);
    let low = col(&[-f64::MAX; 3]);
    let close = col(&[1.0; 3]);
    let volume = col(&[f64::MAX; 3]);
    let bar = [Some(0.0), Some(f64::MAX), Some(-f64::MAX), Some(1.0), Some(f64::MAX)];
    with_sink(1 << 20, |ample| {
        let mut state = codec.capture(&[&open, &high, &low, &close, &volume], 0, 0..2, ample).unwrap();
        let res = with_sink(cap, |tight| {
            codec.advance_row(&mut state, 2, &bar, Clock::Observations, tight)
        });
        assert!(matches!(res, Err(VolasError::Memory(_))));
        let recovery_peak = measure_sink_peak(|ws| {
            codec.advance_row(&mut state, 2, &bar, Clock::Observations, ws).unwrap();
        });
        assert!(recovery_peak > cap);
    });
}

#[test]
fn rvi_batch_and_resume_recovery_respect_tight_budget() {
    let n = 40usize;
    let len = n + 8;
    let ord = col(&vec![1.0; len]);
    let ord_h = col(&vec![2.0; len]);
    let ord_c = col(&vec![1.5; len]);

    // Resume path (signal = true).
    let codec = IndicatorCodec::new(
        IndicatorKernel::RelativeVigor { period: n, signal: true },
        prop_options(),
    ).unwrap();
    let resume_cap = with_sink(1 << 20, |ample| {
        let mut st = codec.capture(&[&ord, &ord_h, &ord, &ord_c], 0, 0..len - 1, ample).unwrap();
        measure_sink_peak(|ws| {
            codec.advance_row(&mut st, len - 1, &[Some(1.0), Some(2.0), Some(1.0), Some(1.5)], Clock::Observations, ws).unwrap();
        })
    });
    // Multi-binade bars where close-open overflows f64 while high-low is tiny across distinct binades,
    // so rvi overflows to +inf and rvi_signal_wide spills beyond the base batch headroom.
    let open: Vec<f64> = (0..len).map(|i| if i % 4 == 0 { -f64::MAX } else { 0.0 }).collect();
    let close: Vec<f64> = (0..len).map(|i| if i % 4 == 0 { f64::MAX } else { 2.0_f64.powi(-1020 + (i % 35) as i32 * 60) }).collect();
    let low = vec![0.0; len];
    let high: Vec<f64> = (0..len).map(|i| 2.0_f64.powi(-1020 + ((i * 7) % 35) as i32 * 5)).collect();
    let (oc, hc, lc, cc) = (col(&open), col(&high), col(&low), col(&close));
    let bar = [Some(open[len - 1]), Some(high[len - 1]), Some(low[len - 1]), Some(close[len - 1])];
    with_sink(1 << 20, |ample| {
        let mut state = codec.capture(&[&oc, &hc, &lc, &cc], 0, 0..len - 1, ample).unwrap();
        let res = with_sink(resume_cap, |tight| {
            codec.advance_row(&mut state, len - 1, &bar, Clock::Observations, tight)
        });
        assert!(matches!(res, Err(VolasError::Memory(_))));
        let recovery_peak = measure_sink_peak(|ws| {
            codec.advance_row(&mut state, len - 1, &bar, Clock::Observations, ws).unwrap();
        });
        assert!(recovery_peak > resume_cap);
    });

    // Batch path (relative_vigor_signal): exact base peak for ordinary inputs, must refuse on wide spill.
    let batch_cap = measure_budget_peak(|b| {
        let _ = prod::relative_vigor_signal(&ord, &ord_h, &ord, &ord_c, n, 0, prop_options(), b).unwrap();
    });
    let (tight_h, mut tight) = capped_budget(batch_cap);
    assert!(matches!(
        prod::relative_vigor_signal(&oc, &hc, &lc, &cc, n, 0, prop_options(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_h.committed(), 0);
}

#[test]
fn iii_batch_recovery_respects_tight_budget() {
    let ord = [col(&[2.0; 2]), col(&[1.0; 2]), col(&[1.5; 2]), col(&[10.0; 2])];
    let ordinary_peak = measure_budget_peak(|b| {
        let _ = prod::iii(&ord[0], &ord[1], &ord[2], &ord[3], 0, prop_options(), b).unwrap();
    });
    assert_eq!(ordinary_peak, BufferLayout::<f64>::new(2).exact_bytes().unwrap() as u64);
    // Ordinary inputs succeed at their exact output-buffer peak and refuse below it.
    let (_, mut exact) = capped_budget(ordinary_peak);
    assert!(prod::iii(&ord[0], &ord[1], &ord[2], &ord[3], 0, prop_options(), &mut exact).is_ok());
    let (below_h, mut below) = capped_budget(ordinary_peak.saturating_sub(1));
    assert!(matches!(
        prod::iii(&ord[0], &ord[1], &ord[2], &ord[3], 0, prop_options(), &mut below),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(below_h.committed(), 0);

    // Recovery-triggering inputs admit a lazy direct-sink spill header (`LedgerSpill`) during
    // `iii_in` and drop it before publishing the output buffer. Derive the direct spill header
    // from `DirectWideSpillLayout` and verify the exact peak, recovered values, and both caps.
    let direct_spill_header = DirectWideSpillLayout::new().exact_bytes().unwrap();
    let high = 2.0_f64.powi(400);
    let close = [2.0_f64.powi(-700), 3.0 * 2.0_f64.powi(-675)];
    let (hc, lc, cc, vc) = (col(&[high; 2]), col(&[-high; 2]), col(&close), col(&[high; 2]));
    let expected_recovery_peak = BufferLayout::<f64>::new(2)
        .exact_bytes()
        .unwrap()
        .max(VecLayout::<f64>::new(2).exact_bytes().unwrap() + direct_spill_header)
        as u64;
    let recovery_peak = measure_budget_peak(|b| {
        let _ = prod::iii(&hc, &lc, &cc, &vc, 0, prop_options(), b).unwrap();
    });
    assert_eq!(recovery_peak, expected_recovery_peak);
    let (_, mut exact_recovery) = capped_budget(expected_recovery_peak);
    let recovered = prod::iii(&hc, &lc, &cc, &vc, 0, prop_options(), &mut exact_recovery).unwrap();
    assert_eq!(recovered.get_f64(0).to_bits(), close[0].to_bits());
    assert_eq!(recovered.get_f64(1).to_bits(), close[1].to_bits());
    let (below_rec_h, mut below_recovery) = capped_budget(expected_recovery_peak.saturating_sub(1));
    assert!(matches!(
        prod::iii(&hc, &lc, &cc, &vc, 0, prop_options(), &mut below_recovery),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(below_rec_h.committed(), 0);
}

#[test]
fn wma_batch_careful_recovery_respects_tight_budget() {
    // HMA routes directly through MaStage::Wma -> wma_pass -> wma_nonfinite -> wma_careful.
    let ord = col(&vec![1.0; 96]);
    let cap = measure_budget_peak(|b| {
        let _ = prod::hma(&ord, 36, 0, prop_options(), b).unwrap();
    });
    let mut wide_vals = wide_binade_prices(96);
    wide_vals[1] = f64::NAN;
    let prices = col(&wide_vals);
    let (tight_h, mut tight) = capped_budget(cap);
    assert!(matches!(
        prod::hma(&prices, 36, 0, prop_options(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_h.committed(), 0);
}

#[test]
fn linreg_resume_recovery_respects_tight_workspace() {
    let period = 36;
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period, line: LinregLine::Value },
        prop_options(),
    ).unwrap();
    let ord = col(&vec![1.0; 72]);
    let cap = with_sink(1 << 20, |ample| {
        let st = codec.capture(&[&ord], 0, 0..period - 1, ample).unwrap();
        measure_sink_peak(|ws| {
            let mut st = st;
            codec.advance_row(&mut st, period - 1, &[Some(1.0)], Clock::Observations, ws).unwrap();
        })
    });
    let prices = wide_binade_prices(72);
    let pc = col(&prices);
    with_sink(1 << 20, |ample| {
        let mut state = codec.capture(&[&pc], 0, 0..period - 1, ample).unwrap();
        let res = with_sink(cap, |tight| {
            codec.advance_row(&mut state, period - 1, &[Some(prices[period - 1])], Clock::Observations, tight)
        });
        assert!(matches!(res, Err(VolasError::Memory(_))));
        let recovery_peak = measure_sink_peak(|ws| {
            let mut state = state;
            codec.advance_row(&mut state, period - 1, &[Some(prices[period - 1])], Clock::Observations, ws).unwrap();
        });
        assert!(recovery_peak > cap);
    });
}

#[test]
fn repeat_column_entry_matches_expected_truths_and_enforces_memory_budget() {
    let truths = vec![Some(true), Some(true), None, Some(true), Some(false), Some(true), Some(true)];
    let bool_col = Column::bool_from_options(truths);
    let (zero_h, mut zero) = tracked_budget();
    assert!(matches!(
        prod::repeat(&bool_col, 0, &mut zero),
        Err(VolasError::Value(message)) if message == "rolling window must be >= 1"
    ));
    assert_eq!(zero_h.committed(), 0);
    let cases: &[(usize, &[Option<bool>])] = &[
        (1, &[Some(true), Some(true), None, Some(true), Some(false), Some(true), Some(true)]),
        (2, &[None, Some(true), None, None, Some(false), Some(false), Some(true)]),
        (3, &[None, None, None, None, Some(false), Some(false), Some(false)]),
    ];
    for &(period, expected) in cases {
        let mut budget = MemoryBudget::tracked();
        let actual = prod::repeat(&bool_col, period, &mut budget).expect("repeat bool");
        let values = actual.as_bool().expect("bool output");
        assert_eq!(actual.len(), expected.len());
        for (row, exp) in expected.iter().enumerate() {
            let got = actual.is_valid(row).then_some(values[row]);
            assert_eq!(got, *exp, "period={period} row={row}");
        }
    }

    let ints = Column::i64(vec![1, 2, 0, 3, 4]);
    let mut budget = MemoryBudget::tracked();
    let actual = prod::repeat(&ints, 2, &mut budget).expect("repeat i64");
    let expected = [None, Some(true), Some(false), Some(false), Some(true)];
    let values = actual.as_bool().expect("bool output");
    for (row, exp) in expected.iter().enumerate() {
        assert_eq!(actual.is_valid(row).then_some(values[row]), *exp, "i64 row={row}");
    }

    let floats = Column::f64_with(
        vec![f64::NAN, f64::INFINITY, -0.0, 1.0, 0.0, 2.0],
        volas_core::Validity::from_valid_iter(6, [true, true, true, true, false, true]).unwrap(),
    ).unwrap();
    let mut budget = MemoryBudget::tracked();
    let actual = prod::repeat(&floats, 1, &mut budget).expect("repeat f64");
    let values = actual.as_bool().expect("bool output");
    for (row, &val) in values.iter().enumerate() {
        assert_eq!(actual.is_valid(row).then_some(val), floats.truth_at(row), "f64 row={row}");
    }

    let (tight_h, mut tight) = capped_budget(0);
    let err = prod::repeat(&bool_col, 2, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight_h.committed(), 0);
}

#[test]
fn mike_and_ichimoku_senkou_enforce_workspace_budget() {
    let n = 64;
    let high = Column::f64((0..n).map(|i| 105.0 + i as f64).collect());
    let low = Column::f64((0..n).map(|i| 95.0 + i as f64).collect());
    let close = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let options = IndicatorOptions::default();

    let payload_cap = u64::try_from(VecLayout::<f64>::new(n).exact_bytes().unwrap()).unwrap();

    for line in [MikeLine::WeakR, MikeLine::MidR, MikeLine::StrongR] {
        let (tight_h, mut tight) = capped_budget(payload_cap);
        let err = prod::mike(&high, &low, &close, 5, line, 0, options, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "mike {line:?}: expected Memory error, got {err:?}");
        assert_eq!(tight_h.committed(), 0);

        let (_, mut ok_budget) = tracked_budget();
        let col = prod::mike(&high, &low, &close, 5, line, 0, options, &mut ok_budget).expect("mike ok");
        assert_eq!(col.len(), n);

        assert_exact_cap_boundary(|budget| prod::mike(&high, &low, &close, 5, line, 0, options, budget));
    }

    for line in [IchimokuLine::SenkouA, IchimokuLine::SenkouB] {
        let (tight_h, mut tight) = capped_budget(payload_cap);
        let err = prod::ichimoku(&high, &low, &close, 9, 26, 52, line, 0, options, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "ichimoku {line:?}: expected Memory error, got {err:?}");
        assert_eq!(tight_h.committed(), 0);

        let (_, mut ok_budget) = tracked_budget();
        let col = prod::ichimoku(&high, &low, &close, 9, 26, 52, line, 0, options, &mut ok_budget)
            .expect("ichimoku ok");
        assert_eq!(col.len(), n);

        assert_exact_cap_boundary(|budget| {
            prod::ichimoku(&high, &low, &close, 9, 26, 52, line, 0, options, budget)
        });
    }
}

/// Regression test (V-07 retention): `IndicatorCodec::required_history` accepts and uses
/// the caller's `MemoryBudget` instead of minting an unbounded ledger.
#[test]
fn required_history_uses_caller_budget_for_observation_clock() {
    let close = col(&(0..32).map(|i| 100.0 + i as f64).collect::<Vec<_>>());
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period: 5, line: LinregLine::Value },
        IndicatorOptions {
            window_clock: Clock::Observations,
            nan_policy: NanPolicy::Omit,
            ..IndicatorOptions::default()
        },
    )
    .unwrap();
    let input = volas_compute::IndicatorInput {
        columns: &[&close],
        origin: volas_core::PhysicalRow(0),
    };
    let (handle, mut budget) = tracked_budget();
    let need = codec
        .required_history(input, volas_core::PhysicalRow(16), None, &mut budget)
        .unwrap();
    assert!(need.earliest_exact_row.is_some());
    assert_eq!(handle.committed(), 0);
}

/// Regression test (V-07 cascade): `t3` polynomial spill is funded through the caller's
/// `MemoryBudget` rather than a private unbudgeted `SpillBudget::new(8192)`.
#[test]
fn t3_polynomial_spill_uses_caller_budget() {
    let prices = col(&(0..64).map(|i| 100.0 + (i as f64) * 1e-12).collect::<Vec<_>>());
    assert_exact_cap_boundary(|budget| {
        prod::t3(&prices, 5, 1e-40, prop_options(), budget)
    });
}

/// Regression test (V-08 raw indicators): admitted indicator outputs keep their owners
/// alive through publication and enforce exact cap boundaries without leaks.
#[test]
fn raw_indicator_admitted_outputs_enforce_exact_cap_boundary() {
    let n = 64;
    let high = col(&(0..n).map(|i| 105.0 + i as f64).collect::<Vec<_>>());
    let low = col(&(0..n).map(|i| 95.0 + i as f64).collect::<Vec<_>>());
    let close = col(&(0..n).map(|i| 100.0 + i as f64).collect::<Vec<_>>());
    let options = IndicatorOptions::default();

    assert_exact_cap_boundary(|budget| prod::swma(&close, 0, options, budget));
    assert_exact_cap_boundary(|budget| prod::kst(&close, 0, options, budget));
    assert_exact_cap_boundary(|budget| prod::trima(&close, 5, 0, options, budget));
    assert_exact_cap_boundary(|budget| prod::chop(&high, &low, &close, 14, 0, options, budget));
}

/// Regression test (V-16 ring): `Window::stage_extent` -> `install_extent` retains its
/// foreign-ledger resident hold until old buffers are replaced, preventing an unheld gap.
#[test]
fn ring_stage_extent_retains_foreign_resident_hold_until_install() {
    let n = 64;
    let prices: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.5).collect();
    let col_prices = col(&prices);
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period: 16, line: LinregLine::Value },
        prop_options(),
    )
    .unwrap();

    // Capture an initial prefix on a foreign ledger so the ring's extent is smaller than `period`.
    let (foreign_h, mut foreign_budget) = tracked_budget();
    let state = {
        let mut scope = foreign_budget.scope();
        let mut ws = scope.sink("foreign ring capture");
        let st = codec.capture(&[&col_prices], 0, 0..4, &mut ws).unwrap();
        drop(ws);
        scope.commit();
        st
    };
    assert!(foreign_h.committed() > 0);

    // Advancing across the extent growth boundary on a separate caller ledger must
    // keep the foreign resident hold until install_extent and reclaim both ledgers to 0.
    let (caller_h, mut caller_budget) = tracked_budget();
    {
        let mut scope = caller_budget.scope();
        let mut ws = scope.sink("caller ring growth");
        let mut st = state;
        for (row, &price) in prices.iter().enumerate().take(20).skip(4) {
            let _ = codec
                .advance_row(&mut st, row, &[Some(price)], Clock::Positions, &mut ws)
                .unwrap();
        }
        drop(ws);
        scope.commit();
        drop(st);
    }
    assert_reclaimed(&caller_h, 1);
    assert_eq!(foreign_h.committed(), 0);
}

#[test]
fn mfi_dense_path_respects_budget_through_value_sink() {
    let n = 32;
    let high_v: Vec<f64> = (0..n).map(|i| 102.0 + (i as f64 * 0.3).sin()).collect();
    let low_v: Vec<f64> = (0..n).map(|i| 98.0 + (i as f64 * 0.3).sin()).collect();
    let close_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).cos()).collect();
    let vol_v: Vec<f64> = (0..n).map(|i| 1000.0 + i as f64 * 10.0).collect();

    let high = Column::f64(high_v);
    let low = Column::f64(low_v);
    let close = Column::f64(close_v);
    let volume = Column::f64(vol_v);

    let (tight_h, mut tight) = capped_budget(0);
    let err = prod::mfi(&high, &low, &close, &volume, 5, 0, IndicatorOptions::default(), &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight_h.committed(), 0);

    let mut ok_budget = MemoryBudget::tracked();
    let col = prod::mfi(&high, &low, &close, &volume, 5, 0, IndicatorOptions::default(), &mut ok_budget)
        .expect("mfi ok");
    assert_eq!(col.len(), n);
    for row in 0..5 { assert!(!col.is_valid(row), "expected warmup NA at row {row}"); }
    for row in 5..n {
        assert!(col.is_valid(row), "expected valid MFI at row {row}");
        let v = col.get_f64(row);
        assert!((0.0..=100.0).contains(&v), "MFI out of range at row {row}: {v}");
    }
}

#[test]
fn adosc_raise_reports_canonical_indicator_input_row_error() {
    let high = Column::f64(vec![2.0, 2.0, 2.0, 2.0]);
    let low = Column::f64(vec![1.0, 1.0, 1.0, 1.0]);
    let close = Column::f64(vec![2.0, 1.0, 1.5, 1.5]);
    let volume = Column::f64(vec![f64::INFINITY, f64::INFINITY, 1.0, 1.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise,..IndicatorOptions::default() };
    let mut budget = MemoryBudget::tracked();
    let err = prod::adosc(&high, &low, &close, &volume, 2, 3, options, &mut budget).unwrap_err();
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg == "NaN in an indicator input at row 1"),
        "expected canonical row error, got {err:?}",
    );
}

#[test]
fn window_nunique_canonicalizes_distinct_nan_payloads() {
    let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);
    let col = Column::f64(vec![nan_a, nan_b, 1.0]);
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Nunique,
        options: ReductionOptions { skipna: true, min_count: 1, nan_policy: NanPolicy::Propagate },
    };
    let mut budget = MemoryBudget::tracked();
    let out = request.run(&col, None, &mut budget).expect("nunique");
    assert_eq!(out.as_i64().expect("i64 output"), &[1, 1, 2]);
}
