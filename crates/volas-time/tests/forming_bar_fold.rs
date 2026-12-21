mod support;
use support::forming_bar::{capture_checked, restore_raw_period};
use support::{ar7_tracked_budget, assert_ar7_reclaimed};

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{CombineOp, AggSpec, FoldOutcome, FormingBar, TimeFrame};

fn dt_index(ts: &[i64]) -> Index {
    Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()
}

fn bar_f64(ts: i64, names: &[&str], vals: &[f64]) -> DataFrame {
    DataFrame::new(
        names.iter().map(|s| (*s).to_owned()).collect(),
        vals.iter().map(|&v| Column::f64(vec![v])).collect(),
        Some(dt_index(&[ts])),
    )
    .unwrap()
}

fn bar_i64(ts: i64, names: &[&str], vals: &[i64]) -> DataFrame {
    DataFrame::new(
        names.iter().map(|s| (*s).to_owned()).collect(),
        vals.iter().map(|&v| Column::i64(vec![v])).collect(),
        Some(dt_index(&[ts])),
    )
    .unwrap()
}

#[test]
fn fold_forming_row_combines_in_place() {
    let mut budget = MemoryBudget::tracked();
    let seed = bar_f64(0, &["high", "vol"], &[2.0, 20.0]);
    let spec = AggSpec::new(
        CombineOp::Replace,
        [("high".into(), CombineOp::Max), ("vol".into(), CombineOp::Sum)],
    );
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Hour1, spec, &mut budget).unwrap();

    let bar = bar_f64(1, &["high", "vol"], &[5.0, 3.0]);
    match fb.fold_bar(&bar, 0, &mut budget).unwrap() {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(!replaced_last_fine);
            assert_eq!(row.column("high").unwrap().get_f64(0), 5.0); // max(2, 5)
            assert_eq!(row.column("vol").unwrap().get_f64(0), 23.0); // 20 + 3
        }
        FoldOutcome::RolledOver { .. } => panic!("expected same-period update"),
    }

    // Re-folding over unchanged open bars keeps the exact values.
    let refolded = fb.refold(&mut budget).unwrap();
    assert_eq!(refolded.column("high").unwrap().get_f64(0), 5.0);
    assert_eq!(refolded.column("vol").unwrap().get_f64(0), 23.0);
}

#[test]
fn a_fold_that_overflows_changes_nothing() {
    let mut budget = MemoryBudget::tracked();
    let spec = AggSpec::new(
        CombineOp::Replace,
        [("high".into(), CombineOp::Max), ("volume".into(), CombineOp::Sum)],
    );
    let seed = bar_i64(0, &["high", "volume"], &[1, i64::MAX - 5]);
    let mut fb =
        FormingBar::from_bars(seed.clone(), TimeFrame::Hour1, spec.clone(), &mut budget).unwrap();

    // `high` (max) folds fine, `volume` (sum) overflows: neither is written.
    let overflow_bar = bar_i64(1, &["high", "volume"], &[50, 6]);
    assert!(matches!(
        fb.fold_bar(&overflow_bar, 0, &mut budget),
        Err(volas_time::TimeError::Core(VolasError::Overflow(_)))
    ));
    assert!(fb.bars().unwrap().equals(&seed));
    assert_eq!(fb.last_ts(), Some(0));

    // A bar that fits succeeds cleanly.
    let fits = bar_i64(1, &["high", "volume"], &[50, 5]);
    match fb.fold_bar(&fits, 0, &mut budget).unwrap() {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(!replaced_last_fine);
            assert_eq!(
                (
                    row.column("high").unwrap().as_i64().unwrap()[0],
                    row.column("volume").unwrap().as_i64().unwrap()[0]
                ),
                (50, i64::MAX)
            );
        }
        FoldOutcome::RolledOver { .. } => panic!("expected same-period update"),
    }

    // A re-cumulation (same-timestamp revision) that overflows changes nothing either.
    let period = DataFrame::new(
        vec!["high".into(), "volume".into()],
        vec![Column::i64(vec![3, 4]), Column::i64(vec![i64::MAX, 0])],
        Some(dt_index(&[0, 1])),
    )
    .unwrap();
    let mut fb2 =
        restore_raw_period(TimeFrame::Hour1, spec, &period, &mut budget).unwrap();
    let bad_rev = bar_i64(1, &["high", "volume"], &[4, 1]);
    assert!(matches!(
        fb2.fold_bar(&bad_rev, 0, &mut budget),
        Err(volas_time::TimeError::Core(VolasError::Overflow(_)))
    ));
    assert!(fb2.bars().unwrap().equals(&period));

    // Re-sent bar that does not overflow succeeds.
    let ok_rev = bar_i64(1, &["high", "volume"], &[4, 0]);
    match fb2.fold_bar(&ok_rev, 0, &mut budget).unwrap() {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(replaced_last_fine);
            assert_eq!(row.column("volume").unwrap().as_i64().unwrap()[0], i64::MAX);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected revision"),
    }
}

#[test]
fn fold_forming_row_over_the_only_nan() {
    let mut budget = MemoryBudget::tracked();
    let spec = AggSpec::new(CombineOp::Replace, Vec::new());
    let seed = bar_f64(0, &["x"], &[f64::NAN]);
    assert!(seed.column("x").unwrap().has_nan());
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Hour1, spec, &mut budget).unwrap();

    // A missing aggregate stays missing through a fold; re-cumulating the period
    // (its re-sent bar) writes the value and clears the fact.
    let next = bar_f64(1, &["x"], &[5.0]);
    match fb.fold_bar(&next, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, .. } => {
            assert!(row.column("x").unwrap().has_nan());
        }
        FoldOutcome::RolledOver { .. } => panic!("expected update"),
    }
    let mut fb_resent = FormingBar::from_bars(
        bar_f64(0, &["x"], &[f64::NAN]),
        TimeFrame::Hour1,
        AggSpec::new(CombineOp::Replace, Vec::new()),
        &mut budget,
    )
    .unwrap();
    let rev = bar_f64(0, &["x"], &[5.0]);
    match fb_resent.fold_bar(&rev, 0, &mut budget).unwrap() {
        FoldOutcome::Updated {
            row,
            replaced_last_fine,
        } => {
            assert!(replaced_last_fine);
            assert_eq!(row.column("x").unwrap().get_f64(0), 5.0);
            assert!(!row.column("x").unwrap().has_nan());
        }
        FoldOutcome::RolledOver { .. } => panic!("expected revision"),
    }
}

#[test]
fn fold_forming_row_writing_a_nan() {
    let mut budget = MemoryBudget::tracked();
    for agg in [CombineOp::Replace, CombineOp::Sum] {
        let spec = AggSpec::new(agg, Vec::new());
        let seed = bar_f64(0, &["x"], &[1.0]);
        assert!(!seed.column("x").unwrap().has_nan());
        let mut fb = FormingBar::from_bars(seed, TimeFrame::Hour1, spec, &mut budget).unwrap();
        let incoming = bar_f64(1, &["x"], &[f64::NAN]);
        match fb.fold_bar(&incoming, 0, &mut budget).unwrap() {
            FoldOutcome::Updated { row, .. } => {
                assert!(row.column("x").unwrap().has_nan(), "agg={agg:?}");
            }
            FoldOutcome::RolledOver { .. } => panic!("expected update"),
        }
    }
}

#[test]
fn history_and_reduction_errors_leave_the_period_unchanged() {
    for names in [["close", "volume"], ["volume", "close"]] {
        for replace in [false, true] {
            let mut budget = ar7_tracked_budget();
            let make = |ts: i64, close: i64, volume: i64| {
                let vals = names.map(|n| if n == "close" { close } else { volume });
                bar_i64(ts, &names, &vals)
            };
            let base = make(0, 1 << 53, i64::MAX);
            let spec = AggSpec::new(CombineOp::Sum, Vec::new());
            let mut fb =
                FormingBar::from_bars(base.clone(), TimeFrame::Hour1, spec, &mut budget).unwrap();
            if replace {
                let zero = make(1, 0, 0);
                fb.fold_bar(&zero, 0, &mut budget).unwrap();
            }
            let ts = 1;
            let snapshot_bars = fb.bars().unwrap().try_clone().unwrap();

            // Both history precision loss and reduction overflow must leave the snapshots intact.
            for _ in 0..2 {
                let incoming = make(ts, 1, 1);
                let reserved = budget.report().reserved_bytes;
                let mut probe_budget = ar7_tracked_budget();
                let mut probe = fb.try_clone(&mut probe_budget).unwrap();
                let probe_reserved = probe_budget.report().reserved_bytes;
                let err = capture_checked(&mut probe, &incoming, &Tz::Utc, None, &mut budget, |name, val| {
                        if name == "close" && val.unsigned_abs() > (1u64 << 53) {
                            Err(VolasError::PrecisionLoss(format!(
                                "column {name:?} exceeds f64 exact integer"
                            )))
                        } else {
                            Ok(())
                        }
                    })
                    .unwrap_err();
                if names[0] == "close" {
                    assert!(
                        matches!(err, volas_time::TimeError::Core(VolasError::PrecisionLoss(ref m)) if m.contains("close")),
                        "{err}"
                    );
                } else {
                    assert!(matches!(err, volas_time::TimeError::Core(VolasError::Overflow(_))), "{err}");
                }
                assert!(probe.bars().unwrap().equals(&snapshot_bars));
                assert_eq!(probe.last_ts(), Some(if replace { 1 } else { 0 }));
                assert!(fb.bars().unwrap().equals(&snapshot_bars));
                assert_eq!(budget.report().reserved_bytes, reserved);
                assert_eq!(probe_budget.report().reserved_bytes, probe_reserved);
                drop(probe);
                // M13: dropping the cross-ledger clone releases its serving leases immediately.
                assert_ar7_reclaimed(&probe_budget, probe_reserved);
            }

            // A legal incoming bar succeeds cleanly.
            let ok_bar = make(ts, -1, 0);
            let (rows, replaces_forming) = capture_checked(&mut fb, &ok_bar, &Tz::Utc, None, &mut budget, |name, val| {
                    if name == "close" && val.unsigned_abs() > (1u64 << 53) {
                        Err(VolasError::PrecisionLoss(format!(
                            "column {name:?} exceeds f64 exact integer"
                        )))
                    } else {
                        Ok(())
                    }
                })
                .unwrap();
            assert!(replaces_forming);
            assert_eq!(
                rows.column("close").unwrap().as_i64().unwrap()[0],
                (1 << 53) - 1
            );
            assert_eq!(
                rows.column("volume").unwrap().as_i64().unwrap()[0],
                i64::MAX
            );
        }
    }
}

#[test]
fn defer_non_memory_propagates_memory_and_defers_other_errors() {
    let mut budget = MemoryBudget::tracked();
    let spec = AggSpec::new(CombineOp::Replace, Vec::new());
    let seed = bar_i64(0, &["x"], &[1]);
    let before = seed.try_clone().unwrap();

    // 1. Memory error during lossless cast in `follow` propagates as VolasError::Memory.
    let mut fb_mem =
        FormingBar::from_bars(seed.clone(), TimeFrame::Hour1, spec.clone(), &mut budget).unwrap();
    let after_f64 = bar_f64(0, &["x"], &[1.0]);
    let mut zero_budget = MemoryBudget::with_cap(0);
    let mem_err = fb_mem.follow(Some(&before), Some(&after_f64), None, &mut zero_budget);
    assert!(matches!(mem_err, Err(volas_time::TimeError::Core(VolasError::Memory(_)))), "{mem_err:?}");

    // 2. Non-memory cast failure (e.g. I64 -> Utf8) is deferred: follow succeeds and sets refold_next / replaces open bars.
    let mut fb_defer =
        FormingBar::from_bars(seed.clone(), TimeFrame::Hour1, spec.clone(), &mut budget).unwrap();
    let after_str = DataFrame::new(
        vec!["x".into()],
        vec![Column::str(vec!["hello".into()])],
        Some(dt_index(&[0])),
    )
    .unwrap();
    fb_defer
        .follow(Some(&before), Some(&after_str), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb_defer.bars().unwrap().column("x").unwrap().dtype(),
        volas_core::DType::Utf8
    );

    // 3. Valid lossless cast (I64 -> F64) with sufficient budget succeeds and retains bars.
    let mut fb_ok = FormingBar::from_bars(seed, TimeFrame::Hour1, spec, &mut budget).unwrap();
    fb_ok
        .follow(Some(&before), Some(&after_f64), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb_ok.bars().unwrap().column("x").unwrap().dtype(),
        volas_core::DType::F64
    );
    assert_eq!(fb_ok.bars().unwrap().column("x").unwrap().get_f64(0), 1.0);
}

#[test]
fn wrong_index_kind_is_rejected_before_row_bounds_or_publication() {
    let seed = bar_i64(0, &["x"], &[4]);
    let mut budget = ar7_tracked_budget();
    let mut forming = FormingBar::from_bars(
        seed.try_clone().unwrap(), TimeFrame::Min5, AggSpec::new(CombineOp::Replace, []), &mut budget,
    ).unwrap();
    for raw in [vec![], vec![9]] {
        let non_datetime = DataFrame::new(
            vec!["x".into()], vec![Column::i64(raw)], None,
        ).unwrap();
        let reserved = budget.report().reserved_bytes;
        for row in [0, usize::MAX] {
            assert!(matches!(forming.fold_bar(&non_datetime, row, &mut budget), Err(volas_time::TimeError::Core(VolasError::DType(_)))));
            assert!(matches!(forming.rollover(&non_datetime, row, &mut budget), Err(volas_time::TimeError::Core(VolasError::DType(_)))));
        }
        let result = forming
            .prepare(
                volas_time::FormingEdit::Append { fine: &non_datetime, tz: &Tz::Utc, index_name: None },
                |_, _| Ok(()),
                &mut budget,
            )
            .err();
        assert!(matches!(result, Some(volas_time::TimeError::Core(VolasError::DType(_)))));
        assert_eq!(budget.report().reserved_bytes, reserved);
        assert_eq!(forming.last_ts(), Some(0));
        assert!(forming.bars().unwrap().equals(&seed));
    }
}
