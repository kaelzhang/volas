//! Round-1 correctness regression tests for `volas-time` (`P2-I2`, `P2-I3`, `P2-I4`).

use std::collections::HashMap;

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, CombineOp, FormingBar, TimeFrame};

#[test]
fn p2_i2_forming_bar_branch_charges_slice_sum_heap_on_foreign_ledger() {
    let names: Vec<String> = (0..32).map(|i| format!("c{i}")).collect();
    let cols: Vec<Column> = (0..32)
        .map(|i| Column::f64(vec![1.0 + i as f64, 2.0 + i as f64]))
        .collect();
    let bars = DataFrame::new(
        names,
        cols,
        Some(Index::new(None, IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    let mut source = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
    let fb = FormingBar::from_bars(
        bars,
        TimeFrame::Hour1,
        AggSpec::new(CombineOp::Sum, []),
        &mut source,
    )
    .unwrap();
    let source_reserved = source.report().reserved_bytes;
    assert!(
        source_reserved > 16_000,
        "expected source ledger to hold 64 SliceSum heaps (> 16000 B), got {source_reserved}"
    );

    let mut foreign = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
    let cloned = fb.try_clone(&mut foreign).unwrap();
    assert_eq!(
        foreign.report().reserved_bytes,
        source_reserved,
        "foreign ledger must charge the same SliceSum heap bytes as the source ledger"
    );

    let mut tight = MemoryBudget::with_cap_and_quantum(source_reserved - 16_000, 1);
    let refused = fb.try_clone(&mut tight);
    assert!(
        matches!(refused, Err(VolasError::Memory(_))),
        "expected Memory refusal when cloning onto a cap 16000 B below source ({source_reserved}), got {}",
        if refused.is_ok() { "Ok" } else { "non-Memory Err" }
    );
    assert_eq!(tight.report().reserved_bytes, 0);

    drop((cloned, fb));
    assert_eq!(foreign.report().reserved_bytes, 0);
    assert_eq!(source.report().reserved_bytes, 0);
}

#[test]
fn p2_i3_forming_bar_follow_empty_seed_retains_foreign_leases() {
    let empty_df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(CombineOp::Replace, [("x".into(), CombineOp::Sum)]);

    let mut source = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
    let mut fb = FormingBar::seeded(TimeFrame::Min1, spec, &empty_df, &mut source).unwrap();
    assert!(
        source.report().reserved_bytes > 0,
        "seeded FormingBar must hold admitted override/seed storage on source"
    );

    let mut foreign = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
    fb.follow(None, None, None, &mut foreign).unwrap();
    assert!(
        foreign.report().reserved_bytes > 0,
        "follow(None, None, None) on EmptySeed must retain leases on the foreign ledger"
    );

    drop(fb);
    assert_eq!(foreign.report().reserved_bytes, 0);
    assert_eq!(source.report().reserved_bytes, 0);
}

#[test]
fn p2_i4_forming_bar_renamed_updates_unseeded_overrides() {
    let spec = AggSpec::new(CombineOp::Replace, [("x".into(), CombineOp::Sum)]);
    let bars = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    let mut budget = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
    let mut fb = FormingBar::from_bars(bars, TimeFrame::Min1, spec, &mut budget).unwrap();
    fb.follow(None, None, None, &mut budget).unwrap();

    let mapping = HashMap::from([("x".into(), "y".into())]);
    let renamed = fb.renamed(&mapping, &mut budget).unwrap();
    assert_eq!(
        renamed.spec().op_for("y"),
        CombineOp::Sum,
        "renaming an Unseeded FormingBar must remap override keys"
    );

    let empty_df_col_y = DataFrame::new(
        vec!["y".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    assert!(
        renamed.validate_against(&empty_df_col_y).is_ok(),
        "renamed Unseeded FormingBar must validate against empty display with renamed column: {:?}",
        renamed.validate_against(&empty_df_col_y)
    );

    drop((renamed, fb));
    assert_eq!(budget.report().reserved_bytes, 0);
}
