use super::*;
use volas_core::{CombineOp, ReductionOptions};

const MIN: i64 = 60_000_000_000;

fn vol_bar(t: i64, v: f64) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()],
        vec![Column::f64(vec![v])],
        Some(Index::new(None, IndexKind::Datetime(vec![t].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn timed_bar_rejects_non_datetime_and_awareness_mismatch() {
    let ranged = DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let ranged_layout = FoldLayout::new(&ranged, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
    let admitted = ranged_layout.admit(&ranged, &ranged).unwrap();
    let proof = admitted.bar().unwrap();
    assert!(TimedBar::new(&proof, TimeFrame::Min5, &Tz::Utc).is_err());

    let utc = vol_bar(0, 2.);
    let layout = FoldLayout::new(&utc, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
    let admitted = layout.admit(&utc, &utc).unwrap();
    let proof = admitted.bar().unwrap();
    assert!(TimedBar::new(&proof, TimeFrame::Min5, &Tz::Naive).is_err());
    assert!(proof.reduced(Index::positional(0).unwrap()).is_err());
}

#[test]
fn running_aggregate_prefix_and_publish_bar_guards() {
    let mut open = vol_bar(0, 1.);
    let spec = AggSpec::ohlcv();
    let mut budget = MemoryBudget::host_default();
    let mut agg = RunningAggregate::new_in_budget(&open, &spec, TimeFrame::Min5, &Tz::Utc, &mut budget).unwrap();
    assert!(agg.prefix(false).is_some());
    assert!(agg.prefix(true).is_none());

    let layout = FoldLayout::new(&open, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
    let rows = vol_bar(MIN, 2.);
    let admitted = layout.admit(&open, &rows).unwrap();
    let proof = admitted.bar().unwrap();
    let wrong_grid = TimedBar::new(&proof, TimeFrame::Min1, &Tz::Utc).unwrap();
    let append = proof.prepare_append(&mut open).unwrap();
    assert!(agg
        .publish_bar(append, &wrong_grid, 0, &mut budget)
        .is_err());

    let timed = TimedBar::new(&proof, TimeFrame::Min5, &Tz::Utc).unwrap();
    let append = proof.prepare_append(&mut open).unwrap();
    agg.publish_bar(append, &timed, 0, &mut budget).unwrap();
    assert!(agg.prefix(true).is_some());
    assert_eq!(agg.current().columns()[0].get_f64(0), 3.);
}

#[test]
fn prepare_checkpoint_rejects_mismatched_previous_or_ops() {
    let make = |name: &str, values| DataFrame::new(vec![name.into()], vec![Column::i64(values)], None).unwrap();
    let mut target = make("x", vec![1]);
    let src = make("x", vec![2]);
    let before = target.clone();
    let op = CombineOp::Replace;
    let ops = [(0, 0, op)];
    let layout = FoldLayout::new(&before, |_| op, ReductionOptions::default()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut checkpoint = layout.seed_checkpoint(&before, &[0], &mut budget).unwrap();
    let input = layout.admit(&before, &src).unwrap();
    let bar = input.bar().unwrap();
    for mut previous in [make("y", vec![1]), make("x", vec![1, 2])] {
        assert!(bar.prepare_checkpoint(&mut target, &mut previous, &ops, &mut checkpoint, false).is_err());
        assert!(target.equals(&before));
    }
    assert!(bar.prepare_checkpoint(&mut target, &mut before.clone(), &[], &mut checkpoint, false).is_err());
    assert!(target.equals(&before));
}

#[test]
fn from_current_respects_passed_budget_for_ops_storage() {
    let ncols = 64;
    let names: Vec<String> = (0..ncols).map(|i| format!("c_{i}")).collect();
    let cols: Vec<Column> = (0..ncols).map(|_| Column::f64(vec![1.0])).collect();
    let bar = DataFrame::new(
        names,
        cols,
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let layout = FoldLayout::new(&bar, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
    let admitted = layout.admit(&bar, &bar).unwrap();
    let proof = admitted.bar().unwrap();
    let timed = TimedBar::new(&proof, TimeFrame::Min5, &Tz::Utc).unwrap();

    // Measure checkpoint bytes alone.
    let mut cp_budget = MemoryBudget::host_default();
    let _cp = proof.seed_checkpoint(&mut cp_budget).unwrap();
    let checkpoint_bytes = cp_budget.committed() as u64;
    let ops_bytes = (ncols * std::mem::size_of::<(usize, usize, CombineOp)>()) as u64;

    // Budget that covers checkpoint only (not ops) must be rejected without leaking committed bytes.
    let mut tight = MemoryBudget::with_cap(Some(checkpoint_bytes));
    let err = RunningAggregate::from_current(bar.clone(), &timed, &mut tight)
        .err()
        .expect("from_current must charge ops storage against the passed budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
    assert_eq!(tight.committed(), 0);

    // Budget covering checkpoint + ops must succeed and account for both.
    let mut exact = MemoryBudget::with_cap(Some(checkpoint_bytes + ops_bytes));
    RunningAggregate::from_current(bar.clone(), &timed, &mut exact).unwrap();
    assert_eq!(exact.committed() as u64, checkpoint_bytes + ops_bytes);
}

#[test]
fn follow_respects_passed_budget_for_column_plans() {
    let ncols = 32;
    let names: Vec<String> = (0..ncols).map(|i| format!("c_{i}")).collect();
    let cols: Vec<Column> = (0..ncols).map(|_| Column::f64(vec![1.0])).collect();
    let bar = DataFrame::new(
        names,
        cols,
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(crate::Agg::Last, []);
    let mut init_budget = MemoryBudget::host_default();
    let mut forming =
        FormingBar::from_bars(bar.clone(), TimeFrame::Min5, spec, &mut init_budget).unwrap();

    // Output Vec<Column> alone costs ncols * size_of::<Column>().
    // The transient column-plans Vec must also fit in the passed budget.
    let output_bytes = (ncols * std::mem::size_of::<Column>()) as u64;
    let mut tight = MemoryBudget::with_cap(Some(output_bytes));
    let err = forming
        .follow(Some(&bar), Some(&bar), None, &mut tight)
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
    assert_eq!(tight.committed(), 0);
}

#[test]
fn fold_batch_respects_passed_budget_for_out_rows_and_combine_append() {
    let spec = AggSpec::new(crate::Agg::Last, []);
    let payload = "x".repeat(512);
    let seed = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec![payload.clone()])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut init_budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(seed, TimeFrame::Min1, spec, &mut init_budget).unwrap();
    let before_open_key = forming.open_key();

    // 4 bars across 4 distinct 1-minute periods so `fold_batch` produces 4 `out_rows`
    // and appends 3 of them into `combined`.
    let fine = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec![
            payload.clone(),
            payload.clone(),
            payload.clone(),
            payload,
        ])],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(vec![MIN, 2 * MIN, 3 * MIN, 4 * MIN].into(), Tz::Utc),
            )
            .unwrap(),
        ),
    )
    .unwrap();

    // Measure budget consumed by the 4 `fold_bar` steps alone (without `out_rows` or `combined.append`).
    let mut probe = forming.clone();
    let mut fold_only_budget = MemoryBudget::host_default();
    for i in 0..fine.height() {
        probe.fold_bar(&fine, i, &mut fold_only_budget).unwrap();
    }
    let fold_only_bytes = fold_only_budget.committed() as u64;

    // A budget sized only for the per-bar folds must reject `out_rows` / `combined.append_new_with_budget`
    // and leave both `forming` and `budget` unchanged.
    let mut tight = MemoryBudget::with_cap(Some(fold_only_bytes));
    let err = forming
        .fold_batch(&fine, &Tz::Utc, None, &mut tight)
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
    assert_eq!(forming.open_key(), before_open_key);
    assert_eq!(tight.committed(), 0);

    // With sufficient budget, `fold_batch` succeeds and charges more than `fold_only_bytes`.
    let mut generous = MemoryBudget::host_default();
    let (combined, replaces) = forming
        .fold_batch(&fine, &Tz::Utc, None, &mut generous)
        .unwrap();
    assert!(!replaces);
    assert_eq!(combined.height(), 4);
    assert!(generous.committed() as u64 > fold_only_bytes);
}

fn check_mapped_fold_checkpoint(replace: bool) {
    let one = |v| DataFrame::new(vec!["x".into()], vec![Column::i64(vec![v])], None).unwrap();
    let mut current = one(10);
    let mut before = one(3);
    let source = DataFrame::new(
        vec!["unused".into(), "x".into()],
        vec![Column::i64(vec![100]), Column::i64(vec![5])],
        None,
    )
    .unwrap();

    let raw = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![3, 7])], None).unwrap();
    let layout = FoldLayout::new(&raw, |_| CombineOp::Sum, ReductionOptions::default()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut checkpoint = layout.seed_checkpoint(&raw, &[0, 1], &mut budget).unwrap();
    let selected = source.select(&["x".into()]).unwrap();
    let admitted = layout.admit(&current, &selected).unwrap();
    let bar = admitted.bar().unwrap();
    let plan = bar
        .prepare_checkpoint(
            &mut current,
            &mut before,
            &[(0, 0, CombineOp::Sum)],
            &mut checkpoint,
            replace,
        )
        .unwrap();
    plan.land(&mut budget, |_| Ok(())).unwrap();

    assert_eq!(
        current.column("x").unwrap().as_i64().unwrap(),
        &[if replace { 8 } else { 15 }],
    );
    assert_eq!(
        before.column("x").unwrap().as_i64().unwrap(),
        &[if replace { 3 } else { 10 }],
    );
}

#[test]
fn fold_with_checkpoint_mapped_new_bar() {
    check_mapped_fold_checkpoint(false);
}

#[test]
fn fold_with_checkpoint_mapped_replacement() {
    check_mapped_fold_checkpoint(true);
}

#[test]
fn refold_replace_string_avoids_before_copy_and_dead_na_payload() {
    let big = "A".repeat(65_536);
    let mut before = DataFrame::new(vec!["s".into()], vec![Column::str(vec![big])], None).unwrap();
    let mut current =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["x".into()])], None).unwrap();
    let src_short =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["y".into()])], None).unwrap();
    let src_na = DataFrame::new(
        vec!["s".into()],
        vec![Column::str_from_options([None])],
        None,
    )
    .unwrap();
    let ops = [(0, 0, CombineOp::Replace)];

    let raw = DataFrame::new(
        vec!["s".into()],
        vec![Column::concat(&[before.column("s").unwrap(), current.column("s").unwrap()]).unwrap()],
        None,
    )
    .unwrap();
    let options = ReductionOptions {
        skipna: false,
        ..Default::default()
    };
    let layout = FoldLayout::new(&raw, |_| CombineOp::Replace, options).unwrap();
    let mut checkpoint = layout
        .seed_checkpoint(&raw, &[0, 1], &mut MemoryBudget::host_default())
        .unwrap();

    // Replacing a short string with another short string must never admit or copy `before`'s 64 KiB payload.
    let admitted = layout.admit(&current, &src_short).unwrap();
    let bar = admitted.bar().unwrap();
    let mut tight = MemoryBudget::with_cap(Some(4096));
    let plan = bar
        .prepare_checkpoint(&mut current, &mut before, &ops, &mut checkpoint, true)
        .unwrap();
    plan.land(&mut tight, |_| Ok(())).unwrap();
    assert!(
        tight.committed() < 4096,
        "replace=true Replace must not copy before's 64 KiB payload (committed={})",
        tight.committed()
    );
    assert_eq!(current.column("s").unwrap().str_at(0).unwrap(), "y");

    // Replacing with <NA> must clear `current`'s stored payload rather than copying `before`.
    let admitted = layout.admit(&current, &src_na).unwrap();
    let bar = admitted.bar().unwrap();
    let mut tight = MemoryBudget::with_cap(Some(4096));
    let plan = bar
        .prepare_checkpoint(&mut current, &mut before, &ops, &mut checkpoint, true)
        .unwrap();
    plan.land(&mut tight, |_| Ok(())).unwrap();
    assert!(
        tight.committed() < 4096,
        "replace=true Replace with NA must not copy before's 64 KiB payload (committed={})",
        tight.committed()
    );
    assert!(!current.column("s").unwrap().is_valid(0));
    let volas_core::ColumnView::Str(buf, _) = current.column("s").unwrap().view() else {
        unreachable!()
    };
    assert_eq!(buf.buffers().1.as_slice(), b"");
}

#[test]
fn refold_keep_new_bar_does_not_overreserve_incoming_string() {
    let mut current = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["first".into()])],
        None,
    )
    .unwrap();
    let mut before = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["init".into()])],
        None,
    )
    .unwrap();
    let incoming = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["B".repeat(70_000)])],
        None,
    )
    .unwrap();
    let ops = [(0, 0, CombineOp::Keep)];
    let layout =
        FoldLayout::new(&current, |_| CombineOp::Keep, ReductionOptions::default()).unwrap();
    let mut checkpoint = layout
        .seed_checkpoint(&current, &[0], &mut MemoryBudget::host_default())
        .unwrap();

    let admitted = layout.admit(&current, &incoming).unwrap();
    let bar = admitted.bar().unwrap();
    let mut tight = MemoryBudget::with_cap(Some(4096));
    let plan = bar
        .prepare_checkpoint(&mut current, &mut before, &ops, &mut checkpoint, false)
        .unwrap();
    plan.land(&mut tight, |_| Ok(())).unwrap();
    assert!(
        tight.committed() < 4096,
        "replace=false Keep must not reserve unused incoming string payload (committed={})",
        tight.committed()
    );
    assert_eq!(current.column("s").unwrap().str_at(0).unwrap(), "first");
}

#[test]
fn checkpoint_refold_publishes_target_without_second_admission_or_dead_payload() {
    let big = "A".repeat(70_000);
    let idx = Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap();
    let target = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["x".into()])],
        Some(idx.clone()),
    )
    .unwrap();
    let mut current = target.clone();
    let mut before = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![big])],
        Some(idx.clone()),
    )
    .unwrap();
    let incoming = DataFrame::new(
        vec!["s".into()],
        vec![Column::str_from_options([None])],
        Some(idx),
    )
    .unwrap();
    let layout =
        FoldLayout::new(&target, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let admitted = layout.admit(&target, &incoming).unwrap();
    let bar = admitted.bar().unwrap();
    let mut checkpoint = layout
        .seed_checkpoint(&current, &[0], &mut MemoryBudget::host_default())
        .unwrap();
    let plan = bar
        .prepare_checkpoint(
            &mut current,
            &mut before,
            &[(0, 0, CombineOp::Replace)],
            &mut checkpoint,
            true,
        )
        .unwrap();

    // No 64 KiB+ allocation/admission should occur when refolding a short cell to <NA> with a large `before`.
    let mut tight = MemoryBudget::with_cap(Some(4096));
    plan.land(&mut tight, |_| Ok(())).unwrap();
    assert!(tight.committed() < 4096);
    assert!(!current.column("s").unwrap().is_valid(0));
    let volas_core::ColumnView::Str(buf, _) = current.column("s").unwrap().view() else {
        unreachable!()
    };
    assert_eq!(buf.buffers().1.as_slice(), b"");
}

#[test]
fn refused_fold_range_append_preserves_source_history_and_refunds_budget() {
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let incoming = make(vec![3.0]);
    let mut unedited = make(vec![1.0; 64]);
    let layout = FoldLayout::new(
        &unedited,
        |_| CombineOp::Replace,
        ReductionOptions::default(),
    )
    .unwrap();
    let bars = layout.admit(&unedited, &incoming).unwrap();
    let bar = bars.bar().unwrap();
    let mut column_budget = MemoryBudget::host_default();
    bar.prepare_append(&mut unedited)
        .unwrap()
        .reserve(&mut column_budget)
        .unwrap()
        .land();
    let column_bytes = u64::try_from(column_budget.committed()).unwrap();
    assert!(column_bytes >= 64 * 8);

    let mut frame = make(vec![1.0; 64]);
    let mut budget = MemoryBudget::with_cap(Some(column_bytes - 1));
    assert!(matches!(
        bar.prepare_append(&mut frame)
            .unwrap()
            .reserve(&mut budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.committed(), 0);
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[63], 1.0);
    assert_eq!(frame.index().len(), 64);

    let mut budget = MemoryBudget::host_default();
    bar.prepare_append(&mut frame)
        .unwrap()
        .reserve(&mut budget)
        .unwrap()
        .land();
    assert_eq!(frame.height(), 65);
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[64], 3.0);
}

#[test]
fn dropping_a_reserved_raw_append_leaves_the_directory_unpublished() {
    let make = || DataFrame::from_columns(Vec::new(), Vec::new(), 1).unwrap();
    let mut raw = make().try_clone().unwrap();
    let incoming = make();
    let layout =
        FoldLayout::new(&raw, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let bars = layout.admit(&raw, &incoming).unwrap();
    let bar = bars.bar().unwrap();
    let mut budget = MemoryBudget::host_default();

    let reserved = bar
        .prepare_append(&mut raw)
        .unwrap()
        .reserve(&mut budget)
        .unwrap();
    drop(reserved);
    assert_eq!(raw.height(), 1);

    bar.prepare_append(&mut raw)
        .unwrap()
        .reserve(&mut MemoryBudget::host_default())
        .unwrap()
        .land();
    assert_eq!(raw.height(), 2);
}

#[test]
fn follow_preserves_raw_dtype_for_count_and_rejects_count_overwrite() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, DType, Index, IndexKind, Tz, Validity};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(
        Agg::Sum,
        [("s".into(), Agg::Count), ("f".into(), Agg::Count)],
    );
    let mut budget = MemoryBudget::host_default();

    // Case 1: n == 2 with Utf8 + F64 Count columns; unchanged follow must succeed and preserve raw dtypes.
    let idx2 = Index::new(
        None,
        IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Utc),
    )
    .unwrap();
    let open2 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::str(vec!["a".into(), "b".into()]),
            Column::f64(vec![1.0, 2.0]),
            Column::f64(vec![10.0, 20.0]),
        ],
        Some(idx2),
    )
    .unwrap();
    let mut fb2 = FormingBar::from_cumulated(tf, spec.clone(), Some(open2), None).unwrap();
    let idx_disp = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let disp2 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![2]),
            Column::i64(vec![2]),
            Column::f64(vec![30.0]),
        ],
        Some(idx_disp.clone()),
    )
    .unwrap();
    fb2.follow(Some(&disp2), Some(&disp2), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb2.bars().unwrap().column("s").unwrap().dtype(),
        DType::Utf8
    );
    assert_eq!(fb2.bars().unwrap().column("f").unwrap().dtype(), DType::F64);

    // Case 2: n == 1 with single NA Utf8 cell (count == 0); unchanged follow must keep Utf8 NA so refold stays 0.
    let idx1 = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let na_str = Column::str_with(
        vec![String::new()],
        Validity::from_valid_iter(1, [false]).unwrap(),
    )
    .unwrap();
    let open1 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![na_str, Column::f64(vec![1.0]), Column::f64(vec![10.0])],
        Some(idx1),
    )
    .unwrap();
    let mut fb1 = FormingBar::from_cumulated(tf, spec, Some(open1), None).unwrap();
    let disp1 = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![0]),
            Column::i64(vec![1]),
            Column::f64(vec![10.0]),
        ],
        Some(idx_disp.clone()),
    )
    .unwrap();
    fb1.follow(Some(&disp1), Some(&disp1), None, &mut budget)
        .unwrap();
    assert_eq!(
        fb1.bars().unwrap().column("s").unwrap().dtype(),
        DType::Utf8
    );
    assert_eq!(fb1.bars().unwrap().column("f").unwrap().dtype(), DType::F64);
    let refolded = fb1.refold(&mut budget).unwrap();
    assert_eq!(refolded.column("s").unwrap().as_i64().unwrap(), &[0]);

    // Case 3: overwriting a Count column even at n == 1 must be rejected.
    let modified = DataFrame::new(
        vec!["s".into(), "f".into(), "v".into()],
        vec![
            Column::i64(vec![5]),
            Column::i64(vec![1]),
            Column::f64(vec![10.0]),
        ],
        Some(idx_disp),
    )
    .unwrap();
    assert!(matches!(
        fb1.follow(Some(&disp1), Some(&modified), None, &mut budget),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn fold_batch_streaming_single_rows_is_amortized_not_quadratic() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let mut fb = FormingBar::from_cumulated(tf, spec, None, None).unwrap();
    let mut budget = MemoryBudget::host_default();

    let mut last_ptr: Option<*const f64> = None;
    let mut reallocs = 0usize;
    for i in 0..128_i64 {
        let ts = i * 1_000_000_000;
        let idx = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        let bar = DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![i as f64])],
            Some(idx.clone()),
        )
        .unwrap();
        fb.fold_batch_checked(&bar, &Tz::Utc, None, &mut budget, |_, _| Ok(()))
            .unwrap();
        let ptr = fb
            .bars()
            .unwrap()
            .column("x")
            .unwrap()
            .as_f64()
            .unwrap()
            .as_ptr();
        if last_ptr.is_some_and(|prev| prev != ptr) {
            reallocs += 1;
        }
        last_ptr = Some(ptr);

        // Resending the latest bar must overwrite in place when sole-owned, not COW-copy all K rows.
        let resend = DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![(i as f64) + 0.5])],
            Some(idx),
        )
        .unwrap();
        fb.fold_batch_checked(&resend, &Tz::Utc, None, &mut budget, |_, _| Ok(()))
            .unwrap();
        let ptr = fb
            .bars()
            .unwrap()
            .column("x")
            .unwrap()
            .as_f64()
            .unwrap()
            .as_ptr();
        if last_ptr.is_some_and(|prev| prev != ptr) {
            reallocs += 1;
        }
        last_ptr = Some(ptr);
    }
    assert!(
        reallocs <= 16,
        "expected O(log K) reallocations for 128 streamed bars + resends, got {reallocs}"
    );
}

#[test]
fn fold_bar_and_follow_are_atomic_on_error() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let bar = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![1_i64 << 54])],
        Some(idx.clone()),
    )
    .unwrap();

    // Case 1a: fold_bar_checked failure in check_i64 must leave empty FormingBar unchanged.
    let mut fb = FormingBar::from_cumulated(tf, spec.clone(), None, None).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let err = fb
        .fold_bar_checked(&bar, 0, &mut budget, &mut |_, _| {
            Err(VolasError::PrecisionLoss("too wide".into()))
        })
        .unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)));
    assert!(
        fb.bars().is_none(),
        "fold_bar_checked mutated open_bars before check_i64"
    );
    assert!(
        fb.open_key().is_none(),
        "fold_bar_checked mutated open_key before check_i64"
    );
    assert_eq!(
        budget.committed(),
        0,
        "fold_bar_checked leaked budget on check_i64 error"
    );

    // Case 1b: fold_batch_checked failure in check_i64 must leave empty FormingBar unchanged.
    let mut fb_batch = FormingBar::from_cumulated(tf, spec.clone(), None, None).unwrap();
    let err = fb_batch
        .fold_batch_checked(&bar, &Tz::Utc, None, &mut budget, |_, _| {
            Err(VolasError::PrecisionLoss("too wide".into()))
        })
        .unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)));
    assert!(
        fb_batch.bars().is_none(),
        "fold_batch_checked mutated open_bars before check_i64"
    );
    assert_eq!(
        budget.committed(),
        0,
        "fold_batch_checked leaked budget on check_i64 error"
    );

    // Case 2: follow with open_bars == None must validate spec before mutating state.
    let empty_idx =
        Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap();
    let seed =
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], Some(empty_idx)).unwrap();
    let mut fb_follow = FormingBar::from_cumulated(tf, spec, None, Some(seed)).unwrap();
    let bad_after = DataFrame::new(
        vec!["x".into()],
        vec![Column::str(vec!["bad".into()])],
        Some(idx),
    )
    .unwrap();
    let err = fb_follow
        .follow(Some(&bad_after), Some(&bad_after), None, &mut budget)
        .unwrap_err();
    assert!(matches!(err, VolasError::DType(_)));
    assert!(
        fb_follow.bars().is_none(),
        "follow mutated open_bars on unsupported dtype"
    );
    assert!(
        fb_follow.empty_raw_seed().is_some(),
        "follow cleared empty_raw_seed on error"
    );
}

#[test]
fn prepared_checkpoint_commit_retains_persistent_budget_charge() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let mut fb = FormingBar::from_cumulated(tf, spec, None, None).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));

    let mk = |ts: i64, v: f64| {
        let idx = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![v])], Some(idx)).unwrap()
    };
    fb.fold_bar(&mk(0, 1.0), 0, &mut budget).unwrap();
    let after_first = budget.committed();
    for i in 1..=32_i64 {
        fb.fold_bar(&mk(i * 1_000_000_000, i as f64), 0, &mut budget)
            .unwrap();
    }
    assert!(
        budget.committed() > after_first,
        "PreparedCheckpoint::commit refunded all persistent charges (before={after_first}, after={})",
        budget.committed()
    );
}

#[test]
fn admit_restored_open_meta_rejects_empty_open_ts_and_empty_fine_does_not_panic() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, DType, Index, IndexKind, Tz};

    let tf = TimeFrame::from_label("1D").unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let names = vec!["x".to_string()];
    let dtypes = vec![DType::F64];
    let err = FormingBar::admit_restored_open_meta(
        &RestoredOpenMeta {
            spec: &spec,
            data_names: &names,
            data_dtypes: &dtypes,
            main_tz: &Tz::Utc,
            time_frame: tf,
            forming_key: Some(0),
            open_names: &names,
            open_dtypes: &dtypes,
            open_tz: Some(&Tz::Utc),
        },
        std::iter::empty::<i64>(),
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)));

    let mut fb = FormingBar::from_cumulated(tf, spec, None, None).unwrap();
    let empty_idx =
        Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap();
    let empty_fine =
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], Some(empty_idx)).unwrap();
    let mut budget = MemoryBudget::host_default();
    let (out, replaces) = fb
        .fold_batch_checked(&empty_fine, &Tz::Utc, None, &mut budget, |_, _| Ok(()))
        .unwrap();
    assert_eq!(out.height(), 0);
    assert!(!replaces);
}

#[test]
fn admit_restored_header_propagates_period_start_overflow() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let empty = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(Agg::Last, []);
    let err = FormingBar::admit_restored_header(
        true,
        Some(&Tz::Utc),
        Some(i64::MIN + 1),
        &empty,
        TimeFrame::Day1,
        &spec,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "expected Overflow, got {err:?}");
}

#[test]
fn fold_batch_rejects_tz_awareness_mismatch_including_empty_batch() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let empty = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), tz)).unwrap()),
        )
        .unwrap()
    };
    let single = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), tz)).unwrap()),
        )
        .unwrap()
    };

    let mut fb = FormingBar::from_cumulated(TimeFrame::Day1, AggSpec::new(Agg::Sum, []), None, None).unwrap();
    let mut budget = MemoryBudget::host_default();

    let err = fb
        .fold_batch(&empty(Tz::Naive), &Tz::Utc, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-naive bar to a tz-aware period-aggregated DataFrame"),
        "expected tz-naive/tz-aware mismatch for empty batch, got {err:?}"
    );

    let err = fb
        .fold_batch(&empty(Tz::Utc), &Tz::Naive, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for empty batch, got {err:?}"
    );

    let err = fb
        .fold_batch(&single(Tz::Utc), &Tz::Naive, None, &mut budget)
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(m) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for non-empty batch, got {err:?}"
    );
    assert!(fb.bars().is_none());

    let (out, replaces) = fb
        .fold_batch(&empty(Tz::Naive), &Tz::Naive, None, &mut budget)
        .unwrap();
    assert_eq!(out.height(), 0);
    assert!(!replaces);
}

#[test]
fn from_bars_releases_row_positions_and_rolls_back_on_failure() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let make_bars = |n: usize| {
        let idx = Index::new(None, IndexKind::Datetime((0..n as i64).collect::<Vec<_>>().into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; n])], Some(idx)).unwrap()
    };
    let spec = AggSpec::new(Agg::Sum, []);

    // Failure rollback: 850B fits 100 * 8B row_positions, but not RunningAggregatePlan.
    let mut tight = MemoryBudget::with_cap(Some(850));
    let err = FormingBar::from_bars(make_bars(100), TimeFrame::Min1, spec.clone(), &mut tight)
        .err().expect("from_bars must fail under tight budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory, got {err}");
    assert_eq!(tight.committed(), 0, "failed from_bars must roll back row_positions");

    // Success non-leak: persistent committed bytes for Sum(f64) must not include 8 * rows positions.
    let mut b10 = MemoryBudget::host_default();
    let _ = FormingBar::from_bars(make_bars(10), TimeFrame::Min1, spec.clone(), &mut b10).unwrap();
    let mut b1000 = MemoryBudget::host_default();
    let _ = FormingBar::from_bars(make_bars(1000), TimeFrame::Min1, spec, &mut b1000).unwrap();
    assert_eq!(b1000.committed(), b10.committed(), "transient row_positions must not remain in committed()");
}

#[test]
fn fold_bar_rollover_and_projected_enforce_caller_budget_on_admit_and_slice() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    const SEC: i64 = 1_000_000_000;
    let width = 500;
    let names: Vec<String> = (0..width).map(|i| format!("c{i}")).collect();
    let dt = |ts: Vec<i64>| Some(Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap());
    let wide_i64 = |ts: i64| DataFrame::new(names.clone(), (0..width).map(|_| Column::i64(vec![2])).collect(), dt(vec![ts])).unwrap();
    let open_df = DataFrame::new(names.clone(), (0..width).map(|_| Column::f64(vec![1.0])).collect(), dt(vec![0])).unwrap();
    let spec = AggSpec::new(Agg::Sum, []);
    let mut fb = FormingBar::from_bars(open_df, TimeFrame::Min1, spec.clone(), &mut MemoryBudget::host_default()).unwrap();

    // Earlier-period timestamp: bypassing budget in admit_cached would return Value instead of Memory.
    let mut tiny = MemoryBudget::with_cap(Some(512));
    let err = fb.fold_bar(&wide_i64(-SEC), 0, &mut tiny).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "fold_bar must enforce budget on admit_cached, got {err}");
    assert_eq!(tiny.committed(), 0);

    // Same-period timestamp on rollover: bypassing budget in admit_cached would return Value.
    let wide_same = wide_i64(0);
    let mut tiny = MemoryBudget::with_cap(Some(512));
    let err = fb.rollover(&wide_same, 0, &mut tiny).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "rollover must enforce budget on admit_cached, got {err}");
    assert_eq!(tiny.committed(), 0);

    // EmptySeed start_first_bar path must also enforce budget on admit_cached.
    let empty_seed = DataFrame::new(names.clone(), (0..width).map(|_| Column::f64(vec![])).collect(), dt(vec![])).unwrap();
    let mut seeded = FormingBar::from_cumulated(TimeFrame::Min1, spec, None, Some(empty_seed)).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(512));
    let err = seeded.fold_bar(&wide_same, 0, &mut tiny).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "start_first_bar must enforce budget on admit_cached, got {err}");
    assert_eq!(tiny.committed(), 0);

    // Multi-row slice with large string cell & earlier period timestamp:
    // bypassing budget in single_row_slice would return Value instead of Memory.
    let str_open = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["a".into()])], dt(vec![0])).unwrap();
    let mut str_fb = FormingBar::from_bars(str_open, TimeFrame::Min1, AggSpec::new(Agg::Last, []), &mut MemoryBudget::host_default()).unwrap();
    let multi = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["a".into(), "x".repeat(4096)])], dt(vec![-2 * SEC, -SEC])).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(512));
    let err = str_fb.fold_bar(&multi, 1, &mut tiny).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "fold_bar must enforce budget on single_row_slice, got {err}");
    assert_eq!(tiny.committed(), 0);

    let mut tiny = MemoryBudget::with_cap(Some(512));
    let err = str_fb.projected(&multi, &mut tiny).err().expect("projected must enforce budget on slice_rows");
    assert!(matches!(err, VolasError::Memory(_)), "projected must enforce budget on slice_rows, got {err}");
    assert_eq!(tiny.committed(), 0);
}
