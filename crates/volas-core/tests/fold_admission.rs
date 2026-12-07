//! A bar carries its checked schema through displayed and checkpoint updates.
use volas_core::{Column, CombineOp, DataFrame, FoldLayout, Index, IndexKind, Tz, History, Reach, MAX_ROWS};
use std::sync::Arc;

#[path = "support/publish.rs"]
mod publish;
use publish::Publish;
fn frame(values: Vec<f64>) -> DataFrame {
    let n = values.len();
    DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(Index::new(None, IndexKind::Datetime((0..n as i64).collect(), Tz::Utc)).unwrap())).unwrap()
}

#[test]
fn schema_changes_retire_proofs_but_value_writes_keep_them() {
    let mut target = frame(vec![1.]);
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    target.set_column("x", Column::f64(vec![2.])).unwrap();
    assert!(plan.matches(&target));
    target.set_column("x", Column::i64(vec![2])).unwrap();
    assert!(!plan.matches(&target));
    assert!(plan.admit(&target, &frame(vec![1.])).is_err());
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    target.set_computed("x", Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }).unwrap();
    assert!(!plan.matches(&target));
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    assert!(!plan.matches(&target.take(&[0]).unwrap()));
    target.invalidate_computed_on_write("x").unwrap();
    assert!(!plan.matches(&target));
}

#[test]
fn restoring_different_computed_roles_retires_fold_proofs() {
    let plain = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![Column::f64(vec![2.]), Column::f64(vec![5.])],
        None,
    ).unwrap();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window };
    let restore = |name| {
        let mut cached = plain.clone();
        cached.set_computed(name, Arc::new(()), reach).unwrap();
        plain.clone().with_continuation(cached.continuation().unwrap(), |_| Ok((Arc::new(()), reach)), |_, _| true).unwrap()
    };
    let left = restore("y");
    let mut right = restore("x");
    let layout = FoldLayout::new(&left, |_| CombineOp::Sum).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    let batch = layout.admit(&left, &rows).unwrap();
    assert!(batch.bar(0).unwrap().fold(&mut right).is_err());
    assert_eq!(right.column("x").unwrap().get_f64(0), 2.);
    assert!(right.is_computed("x"));
}

fn forming_fold_with_state() -> (DataFrame, DataFrame) {
    let mut target = frame(vec![1., 2., 3.]);
    target.set_column("ema", Column::f64(vec![1., 1.5, 2.25])).unwrap();
    target.set_computed("ema", Arc::new(()), Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried }).unwrap();
    target.set_computed_states("ema", Some(vec![2.25]), Some(vec![1.5])).unwrap();
    (target, frame(vec![9.]))
}

#[test]
fn refold_rejects_an_interior_row_without_disturbing_computed_state() {
    let (mut target, src) = forming_fold_with_state();
    let before = target.continuation().unwrap();
    assert!(target.refold_forming_row(0, &src, &[(0, 0, CombineOp::Replace)]).is_err());
    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[1., 2., 3.]);
    assert_eq!(target.continuation().unwrap(), before);
}

#[test]
fn checked_forming_fold_rejects_an_interior_row_before_landing() {
    let (mut target, src) = forming_fold_with_state();
    let before = target.continuation().unwrap();
    assert!(target.check_forming_fold(0, &src, 0, &[(0, 0, CombineOp::Replace)]).is_err());
    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[1., 2., 3.]);
    assert_eq!(target.continuation().unwrap(), before);
}

#[test]
fn marking_an_unknown_column_computed_preserves_schema_and_metadata() {
    let mut target = frame(vec![1.]);
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let before = target.continuation().unwrap();
    target.set_computed("absent", Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }).unwrap();
    assert!(!target.is_computed("absent"));
    assert_eq!(target.continuation().unwrap(), before);
    assert!(layout.matches(&target));
}

#[test]
fn admitted_bar_updates_without_allocating_or_rechecking_positions() {
    let mut target = frame(vec![2.]);
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let rows = frame(vec![3.]);
    let batch = plan.admit(&target, &rows).unwrap();
    assert!(batch.bar(1).is_err());
    let bar = batch.bar(0).unwrap();
    let mut current = frame(vec![2.]);
    let mut before = current.clone();
    let p = bar.project(&current).unwrap();
    let b = bar.project(&before).unwrap();
    bar.check_from(&target, Some((&current, &p))).unwrap();
    bar.checkpoint(&mut current, &p, &mut before, &b, &[false], false).unwrap();
    bar.publish(&mut target, &current, &p).unwrap();
    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[5.]);
    bar.fold(&mut target).unwrap();
    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[8.]);
    bar.reduce(&mut current, &p).unwrap();
    assert_eq!(current.column("x").unwrap().as_f64().unwrap(), &[3.]);
    before.set_column("x", Column::f64(vec![f64::NAN])).unwrap();
    bar.checkpoint(&mut current, &p, &mut before, &b, &[true], true).unwrap();
    assert!(current.column("x").unwrap().get_f64(0).is_nan());
    let q = bar.project(&target).unwrap();
    bar.append(&mut target, &q).unwrap(); // same timestamp replaces
    assert_eq!(target.height(), 1);
    assert_eq!(target.column("x").unwrap().get_f64(0), 3.);
}

#[test]
fn foreign_and_retired_layouts_are_rejected_before_writing() {
    let target = frame(vec![1.]);
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let rows = frame(vec![2., 3.]);
    let batch = plan.admit(&target, &rows).unwrap();
    let bar = batch.bar(0).unwrap();
    let mut foreign = frame(vec![9.]);
    let other = FoldLayout::new(&foreign, |_| CombineOp::Sum).unwrap();
    assert!(bar.fold(&mut foreign).is_err());
    assert!(bar.publish(&mut foreign, &target, &plan).is_err());
    assert!(bar.check_from(&target, Some((&foreign, &other))).is_err());
    let p = bar.project(&foreign).unwrap();
    let mut before = foreign.clone();
    assert!(bar.checkpoint(&mut foreign, &p, &mut before, &p, &[], false).is_err());
    let empty = frame(vec![]);
    let empty_plan = bar.project(&empty).unwrap();
    assert!(bar.check_from(&target, Some((&empty, &empty_plan))).is_err());
    assert!(bar.publish(&mut foreign, &empty, &empty_plan).is_err());
    foreign.set_column("x", Column::str(vec!["bad".into()])).unwrap();
    assert!(bar.project(&foreign).is_err());
    assert!(bar.append(&mut foreign, &p).is_err());
    let empty = DataFrame::new(vec![], vec![], Some(Index::positional(1).unwrap())).unwrap();
    assert!(bar.project(&empty).is_err());
    let unsupported = DataFrame::new(vec!["x".into()], vec![Column::str(vec!["s".into()])], None).unwrap();
    assert!(FoldLayout::new(&unsupported, |_| CombineOp::Sum).is_err());
}

#[test]
fn integer_overflow_is_atomic_across_checkpoint_and_destination() {
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![i64::MAX])], None).unwrap();
    let mut current = target.clone();
    let mut before = target.clone();
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let batch = plan.admit(&target, &rows).unwrap();
    let bar = batch.bar(0).unwrap();
    let p = bar.project(&current).unwrap();
    assert!(bar.check_from(&target, Some((&current, &p))).is_err());
    assert!(bar.checkpoint(&mut current, &p, &mut before, &p, &[false], false).is_err());
    assert_eq!(current.column("x").unwrap().as_i64().unwrap(), &[i64::MAX]);
    assert_eq!(before.column("x").unwrap().as_i64().unwrap(), &[i64::MAX]);
    bar.fold(&mut target).unwrap_err();
    assert_eq!(target.column("x").unwrap().as_i64().unwrap(), &[i64::MAX]);
}

struct NoReplay;
impl volas_core::Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> { Ok(None) }
    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::CarriedStates>> { Ok(None) }
}

fn projected_frame_with_lead() -> DataFrame {
    let plain = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    let history = volas_core::dataframe::Continuation {
        origin: 2,
        stale_by_write: false,
        lead_rows: 1,
        lead: vec![("x".into(), Column::f64(vec![2.]))],
        computed: vec![],
    };
    plain.with_continuation(history, |_| unreachable!(), |_, _| unreachable!()).unwrap()
}

#[test]
fn projected_writes_admit_their_own_retained_history() {
    let mut before = projected_frame_with_lead();
    assert!(before.lead_rows() > 0);
    let mut current = before.clone();
    let plan = FoldLayout::new(&current, |_| CombineOp::Sum).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![4.])], None).unwrap();
    let batch = plan.admit(&current, &rows).unwrap();
    let bar = batch.bar(0).unwrap();
    let p = bar.project(&current).unwrap();
    let b = bar.project(&before).unwrap();
    bar.checkpoint(&mut current, &p, &mut before, &b, &[false], false).unwrap();
    assert_eq!(current.columns()[0].get_f64(0), 7.);
    bar.append(&mut before, &b).unwrap();
    assert_eq!(before.height(), 2);
    let next = bar.reduced(Index::new(None, IndexKind::Range { start: 4, len: 1 }).unwrap()).unwrap();
    next.append_new(&mut before).unwrap();
    assert_eq!(before.height(), 3);
}

#[test]
fn independent_prefix_admission_retains_its_full_checks() {
    let target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![i64::MAX])], None).unwrap();
    let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let ops = [(0, 0, CombineOp::Sum)];
    assert!(target.check_fold_from(Some(&target), &source, &ops).is_err());
    target.check_fold_from(None, &source, &ops).unwrap();
    assert!(target.check_fold_from(None, &source, &[(0, 1, CombineOp::Sum)]).is_err());
    let empty = frame(vec![]);
    assert!(empty.check_fold_from(None, &frame(vec![1.]), &ops).is_err());
    let floats = frame(vec![1.]);
    floats.check_fold_from(Some(&floats), &frame(vec![2.]), &ops).unwrap();
}

#[path = "support/allocation.rs"]
mod allocation;
#[test]
fn warm_admitted_float_fold_has_no_per_bar_allocation() {
    let mut target = frame(vec![1.]);
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let rows = frame(vec![2.]);
    let admitted = plan.admit(&target, &rows).unwrap();
    let bar = admitted.bar(0).unwrap();
    bar.fold(&mut target).unwrap();
    let (_, allocations, bytes) = allocation::measure(|| {
        for _ in 0..100 { bar.fold(&mut target).unwrap(); }
    });
    assert_eq!((allocations, bytes), (0, 0));
    assert_eq!(target.columns()[0].get_f64(0), 203.);
}

#[test]
fn range_step_rejects_capacity_before_publishing_the_index() {
    for (start, held, added, message) in [
        (0, MAX_ROWS, 1, "a frame holds at most"),
        (i64::MAX, 1, 1, "range index labels overflow int64"),
    ] {
        let mut target = DataFrame::new(vec![], vec![], Some(Index::new(None, IndexKind::Range { start, len: held }).unwrap())).unwrap();
        let rows = DataFrame::new(vec![], vec![], Some(Index::positional(added).unwrap())).unwrap();
        let index = target.index().clone();
        assert!(target.append(&rows).unwrap_err().to_string().contains(message));
        assert_eq!(target.height(), held);
        assert_eq!(target.index(), &index);
        let retained = volas_core::Retained { from: 0, shown: 0 };
        assert!(target.append_retaining(&rows, retained, &NoReplay).unwrap_err().to_string().contains(message));
        assert_eq!(target.index(), &index);
    }
}

#[test]
fn dropping_a_computed_cell_retires_its_previous_fold_layout() {
    let mut target = DataFrame::new(vec!["x".into(), "cache".into()], vec![Column::f64(vec![1.]), Column::f64(vec![2.])], None).unwrap();
    target.set_computed("cache", Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }).unwrap();
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    target.check_writes(vec![volas_core::CellWrite { col: 1, rows: vec![0], values: Column::f64(vec![3.]) }]).unwrap().land();
    assert!(!target.is_computed("cache"));
    assert!(!layout.matches(&target));
    assert_eq!(target.columns()[1].get_f64(0), 3.);
}

#[test]
fn incoming_computed_values_become_complete_admitted_data() {
    let mut source = DataFrame::new(vec!["x".into(), "y".into()], vec![Column::f64(vec![2., 3.]), Column::f64(vec![5., 7.])], None).unwrap();
    source.set_computed("y", Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }).unwrap();
    let mut target = DataFrame::new(vec!["x".into(), "y".into()], vec![Column::f64(vec![0.]), Column::f64(vec![0.])], None).unwrap();
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let admitted = layout.admit(&target, &source).unwrap();
    assert!(source.is_computed("y"));
    assert!(!admitted.rows().is_computed("y"));
    for i in 0..2 { admitted.bar(i).unwrap().fold(&mut target).unwrap(); }
    assert_eq!(target.columns()[0].get_f64(0), 5.);
    assert_eq!(target.columns()[1].get_f64(0), 12.);
}

#[test]
fn virtual_range_replacement_needs_no_label_materialization() {
    let held = MAX_ROWS;
    let mut target = DataFrame::new(vec![], vec![], Some(Index::new(None, IndexKind::Range { start: 0, len: held }).unwrap())).unwrap();
    let last = i64::try_from(held - 1).unwrap();
    let row = DataFrame::new(vec![], vec![], Some(Index::new(None, IndexKind::Int64(vec![last].into())).unwrap())).unwrap();
    let index = target.index().clone();
    target.append(&row).unwrap();
    assert_eq!(target.height(), held);
    assert!(std::sync::Arc::ptr_eq(target.index(), &index));
}

#[test]
fn admitted_numeric_proofs_keep_float32_and_mixed_overflow_atomicity() {
    let make = |a, b| DataFrame::new(vec!["a".into(), "b".into()], vec![a, b], None).unwrap();
    let mut target = make(Column::f32(vec![2.]), Column::f64(vec![3.]));
    let rows = make(Column::f32(vec![4.]), Column::f64(vec![5.]));
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let batch = plan.admit(&target, &rows).unwrap();
    let bar = batch.bar(0).unwrap();
    let mut current = target.clone();
    let mut before = current.clone();
    let projected = bar.project(&current).unwrap();
    bar.fold(&mut target).unwrap();
    bar.checkpoint(&mut current, &projected, &mut before, &projected, &[false, false], false).unwrap();
    assert!(current.equals(&target));
    assert_eq!(target.columns()[0].get_f64(0), 6.);
    assert_eq!(target.columns()[1].get_f64(0), 8.);
    bar.check_from(&target, Some((&current, &projected))).unwrap();
    bar.reduce(&mut current, &projected).unwrap();
    assert_eq!(current.columns()[0].get_f64(0), 4.);

    let mut target = make(Column::f64(vec![2.]), Column::i64(vec![i64::MAX]));
    let snapshot = target.clone();
    let rows = make(Column::f64(vec![4.]), Column::i64(vec![1]));
    let plan = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let batch = plan.admit(&target, &rows).unwrap();
    let bar = batch.bar(0).unwrap();
    let mut current = target.clone();
    let mut before = current.clone();
    let projected = bar.project(&current).unwrap();
    assert!(bar.fold(&mut target).is_err());
    assert!(bar.check_from(&target, Some((&current, &projected))).is_err());
    assert!(bar.checkpoint(&mut current, &projected, &mut before, &projected, &[false, false], false).is_err());
    assert!(target.equals(&snapshot));
    assert!(current.equals(&snapshot));
    assert!(before.equals(&snapshot));
    bar.reduce(&mut current, &projected).unwrap();
    assert_eq!(current.columns()[0].get_f64(0), 4.);
    assert_eq!(current.columns()[1].as_i64().unwrap(), &[1]);
}

#[test]
fn checked_replacement_lands_converted_cells_once_and_keeps_missing_payloads() {
    let mut target = DataFrame::new(vec!["y".into(), "x".into(), "z".into(), "cache".into()],
        vec![Column::f64(vec![1.]), Column::i64(vec![2]), Column::bool(vec![false]), Column::f64(vec![99.])],
        Some(Index::new(None, IndexKind::Datetime(vec![17].into(), Tz::Utc)).unwrap())).unwrap();
    target.set_computed("cache", Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }).unwrap();
    let source = DataFrame::new(vec!["extra".into(), "z".into(), "y".into(), "x".into(), "cache".into()],
        vec![Column::str(vec!["a".into(), "b".into()]), Column::bool(vec![false, true]), Column::i64(vec![7, 8]),
             Column::f64(vec![3., 4.]), Column::str(vec!["ignored".into(), "ignored".into()])],
        Some(Index::new(None, IndexKind::Str(vec!["a".to_string(), "b".into()].into())).unwrap())).unwrap();
    let index = target.index().clone();
    target.replace_last_row(&source, 1).unwrap();
    assert_eq!(target.columns()[0].get_f64(0), 8.);
    assert_eq!(target.columns()[1].as_i64().unwrap(), &[4]);
    assert_eq!(target.columns()[2].as_bool().unwrap(), &[true]);
    assert_eq!(target.columns()[3].get_f64(0), 99.);
    assert!(target.is_computed("cache"));
    assert!(Arc::ptr_eq(target.index(), &index));
    let before = target.clone();
    let bad = DataFrame::new(vec!["y".into(), "x".into()],
        vec![Column::i64(vec![9]), Column::f64(vec![4.5])], None).unwrap();
    assert!(target.replace_last_row(&bad, 0).is_err());
    assert!(target.equals(&before));
    assert!(target.is_computed("cache"));
    let absent = DataFrame::new(vec!["extra".into()], vec![Column::i64(vec![0])], None).unwrap();
    target.replace_last_row(&absent, 0).unwrap();
    assert!(target.columns()[0].get_f64(0).is_nan());
    assert!(!target.columns()[1].is_valid(0));
    assert_eq!(target.columns()[1].as_i64().unwrap(), &[4]);
    assert!(!target.columns()[2].is_valid(0));
    assert_eq!(target.columns()[2].as_bool().unwrap(), &[true]);
    assert_eq!(target.columns()[3].get_f64(0), 99.);
    assert!(Arc::ptr_eq(target.index(), &index));
}

#[test]
fn standalone_last_cell_admission_keeps_prefix_and_na_bits() {
    let mut target = Column::i64(vec![1, 2]);
    let source = Column::i64(vec![9]);
    target.set_last_from(&source, 0).unwrap();
    assert_eq!(target.as_i64().unwrap(), &[1, 9]);
    let before = target.clone();
    assert!(target.set_last_from(&source, 1).is_err());
    assert_eq!(target, before);
    assert!(Column::i64(vec![]).set_last_from(&source, 0).is_err());
    let missing = Column::na_of(volas_core::DType::I64, 1).unwrap();
    target.set_last_from(&missing, 0).unwrap();
    assert!(target.is_valid(0));
    assert!(!target.is_valid(1));
    assert_eq!(target.as_i64().unwrap()[0], 1);
    assert_eq!(target.as_i64().unwrap()[1], missing.as_i64().unwrap()[0]);
}

#[test]
fn schema_preserving_derivation_reuses_proof_and_coercion_retires_it() {
    let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![3, 4])], None).unwrap();
    let proof = FoldLayout::new(&source, |_| CombineOp::Sum).unwrap();
    assert!(proof.matches(&source.take(&[1]).unwrap()));
    assert!(proof.matches(&source.slice_data(1, 2).unwrap()));
    let target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![0.])], None).unwrap();
    let converted = target.admit_data_rows(&source).unwrap();
    assert_eq!(converted.columns()[0].as_f64().unwrap(), &[3., 4.]);
    assert!(!proof.matches(&converted));
    assert!(proof.matches(&source));
    assert_eq!(source.columns()[0].as_i64().unwrap(), &[3, 4]);
}

#[test]
fn cached_admission_and_bound_checkpoint_carry_each_target_once() {
    let mut target = frame(vec![2.]);
    let rows = frame(vec![3.]);
    let mut cached = None;
    let bars = FoldLayout::admit_cached(&mut cached, &target, &rows, |_| CombineOp::Sum).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut current = frame(vec![2.]);
    let mut before = current.clone();
    let mut projections = None;
    bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(()))
        .unwrap().refold(&mut target, true).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(0), 5.);
    assert_eq!(current.column("x").unwrap().get_f64(0), 5.);
    assert_eq!(before.column("x").unwrap().get_f64(0), 2.);
    target.set_column("x", Column::i64(vec![7])).unwrap();
    // A changed schema is rebound at the single outer admission, not reused.
    let bars = FoldLayout::admit_cached(&mut cached, &target, &rows, |_| CombineOp::Sum).unwrap();
    assert_eq!(bars.rows().column("x").unwrap().dtype(), volas_core::DType::I64);
}

#[test]
fn bound_checkpoint_rejects_shape_schema_and_overflow_before_publication() {
    let mut target = frame(vec![2.]);
    let rows = frame(vec![3.]);
    let mut cached = None;
    let bars = FoldLayout::admit_cached(&mut cached, &target, &rows, |_| CombineOp::Sum).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut current = target.clone();
    let mut before = target.clone();
    let mut projections = None;
    assert!(bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[], false, || Ok(())).is_err());
    let mut empty = frame(vec![]);
    assert!(bar.prepare_checkpoint(&mut empty, &mut before, &mut projections, &[false], false, || Ok(())).is_err());
    assert!(bar.prepare_checkpoint(&mut current, &mut empty, &mut projections, &[false], false, || Ok(())).is_err());
    let plan = bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(())).unwrap();
    assert!(plan.refold(&mut empty, true).is_err());
    let mut foreign = DataFrame::new(vec!["y".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let plan = bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(())).unwrap();
    assert!(plan.refold(&mut foreign, true).is_err());
    assert!(current.equals(&target) && before.equals(&target));
    bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(())).unwrap().refold(&mut target, true).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(0), 5.);

    let make = |value| DataFrame::new(vec!["x".into()], vec![Column::i64(vec![value])], None).unwrap();
    let mut target = make(i64::MAX);
    let source = make(1);
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let bars = layout.admit(&target, &source).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut current = target.clone();
    let mut before = current.clone();
    let snapshot = current.clone();
    let mut projections = None;
    assert!(bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(())).unwrap().refold(&mut target, true).is_err());
    assert!(current.equals(&snapshot) && before.equals(&snapshot) && target.equals(&snapshot));
    assert!(bar.prepare_checkpoint(&mut current, &mut before, &mut projections, &[false], false, || Ok(())).unwrap().land(true).is_err());
}

#[test]
fn bound_checkpoint_keeps_retained_lead_and_cancelled_append_keeps_dense_mask() {
    let mut before = projected_frame_with_lead();
    let mut current = before.clone();
    let plan = FoldLayout::new(&current, |_| CombineOp::Sum).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![4.])], None).unwrap();
    let bars = plan.admit(&current, &rows).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut projected = None;
    bar.prepare_checkpoint(&mut current, &mut before, &mut projected, &[false], false, || Ok(())).unwrap().land(false).unwrap();
    assert_eq!(current.column("x").unwrap().get_f64(0), 7.);
    assert!(before.lead_rows() > 0);

    let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let rows = DataFrame::new(vec!["x".into()], vec![Column::i64_from_options([None])], None).unwrap();
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let bars = layout.admit(&target, &rows).unwrap();
    let bar = bars.bar(0).unwrap();
    let snapshot = target.clone();
    let mut projected = None;
    let plan = bar.prepare_append_cached(&mut target, &mut projected).unwrap();
    assert!(!plan.replaces());
    drop(plan);
    assert!(target.equals(&snapshot));
    assert_eq!(target.column("x").unwrap().null_count(), 0);
    bar.prepare_append_cached(&mut target, &mut projected).unwrap().land().unwrap();
    assert_eq!(target.column("x").unwrap().null_count(), 1);
}

#[test]
fn a_frame_with_only_a_lead_keeps_its_origin() {
    let frame = projected_frame_with_lead();
    assert_eq!(frame.lead_rows(), 1);
    assert!(!frame.is_computed("x"));
    assert_eq!(frame.clone().with_origin(frame.origin()).unwrap().origin(), 2);
    assert!(matches!(frame.with_origin(3), Err(volas_core::VolasError::Value(_))));
}

#[test]
fn operation_admission_is_cached_only_after_its_owner_accepts_it() {
    use std::cell::Cell;
    let target = frame(vec![2.]);
    let rows = frame(vec![3.]);
    let layout = FoldLayout::new(&target, |_| CombineOp::Sum).unwrap();
    let bars = layout.admit(&target, &rows).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut current = target.clone();
    let mut before = target.clone();
    let mut projected = None;
    let checks = Cell::new(0);
    let rejected = bar.prepare_checkpoint(&mut current, &mut before, &mut projected, &[false], false, || {
        checks.set(checks.get() + 1);
        Err(volas_core::VolasError::Value("operation rejected".into()))
    });
    assert!(rejected.is_err());
    drop(rejected);
    assert!(projected.is_none());
    bar.prepare_checkpoint(&mut current, &mut before, &mut projected, &[false], false, || {
        checks.set(checks.get() + 1);
        Ok(())
    }).unwrap().land(false).unwrap();
    bar.prepare_checkpoint(&mut current, &mut before, &mut projected, &[false], false, || {
        panic!("the cached operation admission must flow to its consumer")
    }).unwrap().land(true).unwrap();
    assert_eq!(checks.get(), 2);
    assert_eq!(current.column("x").unwrap().get_f64(0), 8.);
}

#[test]
fn single_selection_keeps_its_empty_and_out_of_bounds_errors() {
    let column = Column::i64(vec![1]);
    for (rows, message) in [
        (&[][..], "aggregation requires at least one row"),
        (&[1][..], "aggregation row is outside the column"),
    ] {
        assert!(matches!(
            column.reduce_selection(CombineOp::Keep, rows),
            Err(volas_core::VolasError::Value(error)) if error == message
        ));
    }
}

#[test]
fn missing_string_fold_fits_only_offsets_and_validity() {
    use volas_core::{ColumnView, RowGroups};
    // The "last" endpoint is missing whenever any input is absent. Its two
    // offsets and one bitmap word are the entire allocation.
    let col = Column::str_from_options([Some("masked payload".into()), None]);
    let groups = RowGroups::single(&[0, 1], 2).unwrap();
    assert!(groups.prefix(0).reduce(&col, CombineOp::Keep).unwrap().is_empty());
    let groups = groups.prefix(1);
    let mut mat = volas_core::MaterializationPlan::new("fold", 1);
    let fold = groups.plan_fold(&mut mat, &col, CombineOp::Replace, 0, 0).unwrap();
    assert_eq!(mat.peak_bytes(), 24);
    let mut budget = volas_core::MemoryBudget::with_cap(Some(24));
    let mut admitted = mat.admit(&mut budget).unwrap();
    let output = fold.execute(&mut admitted).unwrap();
    admitted.finish();
    let ColumnView::Str(buf, _) = output.view() else { unreachable!() };
    assert!(buf.buffers().1.as_slice().is_empty());
    assert!(!output.is_valid(0));
}

#[test]
fn missing_string_endpoint_writes_empty_payload_not_first_cell() {
    use volas_core::{ColumnView, RowGroups};

    let col = Column::str_from_options([Some("TOP_SECRET_PAYLOAD".into()), None, Some("ok".into())]);

    // Single-selection endpoint reduction (first & last)
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let reduced = col.reduce_selection(op, &[0, 1]).unwrap();
        assert!(!reduced.is_valid(0));
        let ColumnView::Str(buf, _) = reduced.view() else { unreachable!() };
        assert_eq!(buf.buffers().1.as_slice(), b"");
    }

    // Grouped endpoint reduction with spare capacity (flat and nested group proofs)
    let groups = RowGroups::from_offsets(&[0, 1, 2], &[0, 2, 3], 3).unwrap();
    let nested_vecs = vec![vec![0, 1], vec![2]];
    let nested = RowGroups::new(&nested_vecs, 3).unwrap();
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let reduced = groups.reduce_with_spare(&col, op, 2, 4).unwrap();
        assert!(!reduced.is_valid(0));
        assert!(reduced.is_valid(1));
        let ColumnView::Str(buf, _) = reduced.view() else { unreachable!() };
        assert_eq!(buf.buffers().1.as_slice(), b"ok");
        let mut nested_plan = volas_core::MaterializationPlan::new("fold", 2);
        nested.plan_fold(&mut nested_plan, &col, op, 2, 4).unwrap();
        let mut flat_plan = volas_core::MaterializationPlan::new("fold", 2);
        groups.plan_fold(&mut flat_plan, &col, op, 2, 4).unwrap();
        assert_eq!(nested_plan.peak_bytes(), flat_plan.peak_bytes());
    }
    let mut overflow_plan = volas_core::MaterializationPlan::new("fold", 2);
    assert!(matches!(
        nested.plan_fold(&mut overflow_plan, &col, CombineOp::Keep, usize::MAX, 0),
        Err((0, volas_core::VolasError::Memory(_)))
    ));

    // Live forming-row fold marking a string cell missing clears its stored payload
    let mut target = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["TOP_SECRET_PAYLOAD".into()])],
        None,
    ).unwrap();
    let incoming = DataFrame::new(
        vec!["s".into()],
        vec![Column::str_from_options([None::<String>])],
        None,
    ).unwrap();
    let layout = FoldLayout::new(&target, |_| CombineOp::Replace).unwrap();
    let bars = layout.admit(&target, &incoming).unwrap();
    bars.bar(0).unwrap().fold(&mut target).unwrap();
    assert!(!target.columns()[0].is_valid(0));
    let ColumnView::Str(buf, _) = target.columns()[0].view() else { unreachable!() };
    assert_eq!(buf.buffers().1.as_slice(), b"");
}

#[test]
fn admitted_bar_reduced_admits_shared_wide_strings_before_allocating() {
    let cell_len = 16_000_000;
    let over_cols = (volas_core::host_memory() as usize) / cell_len + 2;
    let col = Column::str(vec!["x".repeat(cell_len)]);
    let names: Vec<String> = (0..over_cols).map(|i| format!("c_{i}")).collect();
    let idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let bar_df = DataFrame::new(names, vec![col; over_cols], Some(idx.clone())).unwrap();
    let layout = FoldLayout::new(&bar_df, |_| CombineOp::Replace).unwrap();
    let batch = layout.admit(&bar_df, &bar_df).unwrap();
    let bar = batch.bar(0).unwrap();
    assert!(matches!(bar.reduced(idx), Err(volas_core::VolasError::Memory(_))));
}

#[test]
fn incremental_string_fold_refuses_a_checkpoint_reservation_before_publication() {
    let frame = |s: &str| {
        DataFrame::new(vec!["text".into()], vec![Column::str(vec![s.into()])], None).unwrap()
    };
    let mut target = frame("view!");
    let mut current = frame("checkpoints");
    let mut before = frame("prev");
    let saved = (target.clone(), current.clone(), before.clone());
    let row = frame("bar");
    let layout = FoldLayout::new(&target, |_| CombineOp::Replace).unwrap();
    let batch = layout.admit(&target, &row).unwrap();
    let bar = batch.bar(0).unwrap();
    let mut cache = None;

    // A byte-aligned payload reservation isolates one checkpoint from the other
    // buffers, whose offset words are eight-byte aligned.
    let (result, fired) = allocation::refuse_next_layout(11, 1, || {
        bar.prepare_checkpoint(&mut current, &mut before, &mut cache, &[false], false, || Ok(()))
            .unwrap()
            .fold(&mut target, true)
    });
    assert!(fired);
    assert!(matches!(result, Err(volas_core::VolasError::Memory(message)) if message.starts_with("cannot reserve column growth")));
    assert!(target.equals(&saved.0));
    assert!(current.equals(&saved.1));
    assert!(before.equals(&saved.2));

    assert!(bar.prepare_checkpoint(&mut current, &mut before, &mut cache, &[false], false, || Ok(()))
        .unwrap()
        .fold(&mut target, true)
        .unwrap());
    assert_eq!(target.columns()[0].str_at(0), Some("bar"));
    assert_eq!(current.columns()[0].str_at(0), Some("bar"));
    assert_eq!(before.columns()[0].str_at(0), Some("checkpoints"));
}

#[test]
fn a_shared_timed_append_admits_index_and_values_against_one_budget() {
    let make = |ts, v| {
        let index = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![v])], Some(index)).unwrap()
    };
    let mut target = make(10, 3.0);
    let snapshot = target.clone();
    let incoming = make(20, 5.0);
    // Each shared buffer copies to a capacity of four eight-byte words.
    let mut tight = volas_core::MemoryBudget::with_cap(Some(63));
    let rejected = target.append_new_with_budget(&incoming, Some(&mut tight));
    assert_eq!(
        rejected.unwrap_err(),
        volas_core::VolasError::Memory("cannot reserve 2 column growth: 64 bytes exceed the memory budget of 63 bytes".into())
    );
    assert!(target.equals(&snapshot));
    assert_eq!(tight.committed(), 0);

    let mut exact = volas_core::MemoryBudget::with_cap(Some(64));
    target.append_new_with_budget(&incoming, Some(&mut exact)).unwrap();
    assert_eq!(exact.committed(), 64);
    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[3.0, 5.0]);
    assert_eq!(target.index().label_at(1), volas_core::Label::I64(20));
    assert_eq!(snapshot.column("x").unwrap().as_f64().unwrap(), &[3.0]);
    assert_eq!(snapshot.index().len(), 1);
}

#[test]
fn timed_append_releases_its_budget_when_column_growth_is_refused() {
    let make = |ts, v| {
        let index = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![v])], Some(index)).unwrap()
    };
    let mut target = make(10, 3.0);
    let snapshot = target.clone();
    let incoming = make(20, 5.0);
    let mut budget = volas_core::MemoryBudget::with_cap(Some(64));
    // The first four-word reservation belongs to the shared value column.
    let (result, fired) = allocation::refuse_next_layout(32, 8, || {
        target.append_new_with_budget(&incoming, Some(&mut budget))
    });
    assert!(fired);
    assert!(matches!(result, Err(volas_core::VolasError::Overflow(message)) if message.starts_with("cannot reserve column growth")));
    assert_eq!(budget.committed(), 0);
    assert!(target.equals(&snapshot));
    assert!(Arc::ptr_eq(target.index(), snapshot.index()));
}
