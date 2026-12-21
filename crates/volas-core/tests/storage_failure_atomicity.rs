//! Frame operations preserve live views and the serving budget on refusal or cancellation.

use volas_core::index::RowStride;
use volas_core::{
    CellWrite, Column, DataFrame, Index, IndexKind, Label, MemoryBudget, SliceMode, Tz, Validity,
    VolasError,
};

fn index_i64_labels(idx: &Index) -> Vec<i64> {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "test").unwrap();
    idx.to_i64_labels_funded(&mut res).unwrap()
}

#[test]
fn dropping_prepared_rows_preserves_labels_and_refunds_growth() {
    let frame = |label, value| DataFrame::new(
        vec!["value".into()], vec![Column::i64(vec![value])],
        Some(Index::new(None, IndexKind::Int64(vec![label].into())).unwrap()),
    ).unwrap();
    let mut target = frame(10, 15);
    let incoming = frame(20, 25);
    let snapshot = target.clone();
    let budget = MemoryBudget::tracked_with_quantum(1);

    let plan = target.index().admit_input(incoming.index()).unwrap().row_plan(0, 0).unwrap();
    let prepared = target.prepare_row_append_funded(&incoming, true, plan, &budget).unwrap();
    assert!(budget.report().reserved_bytes > 0);
    drop(prepared);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(target.equals(&snapshot));
    target.append_in_window_funded(&incoming, 0, 0, &budget).unwrap();
    assert_eq!(target.columns()[0].as_i64().unwrap(), [15, 25]);
    assert_eq!(index_i64_labels(target.index()), &[10, 20]);
    assert_eq!(snapshot.columns()[0].as_i64().unwrap(), [15]);
}

#[test]
fn fixed_and_text_writes_preserve_live_views_under_refusal_abandonment_and_landing() {
    for (source, replacement, expected) in [
        (Column::i32(vec![1, 2, 3]), Column::i64(vec![9]), Column::i32(vec![1, 9, 3])),
        (Column::str(vec!["a".into(), "b".into(), "c".into()]), Column::str(vec!["replacement".into()]),
            Column::str(vec!["a".into(), "replacement".into(), "c".into()])),
    ] {
        let mut target = DataFrame::new(vec!["value".into()], vec![source], None).unwrap();
        let old = target.clone();
        let writes = [CellWrite { col: 0, rows: vec![1], values: replacement }];
        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(target.stage_cell_writes_funded(&writes, &tight), Err(VolasError::Memory(_))));
        assert!(target.equals(&old));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
        let budget = MemoryBudget::tracked_with_quantum(1);
        let staged = target.stage_cell_writes_funded(&writes, &budget).unwrap();
        assert!(staged.frame().equals(&old));
        assert!(budget.report().reserved_bytes > 0);
        drop(staged);
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(target.equals(&old));
        target.stage_cell_writes_funded(&writes, &budget).unwrap().land();
        assert_eq!(target.columns()[0], expected);
        assert_eq!(target.index().as_ref(), old.index().as_ref());
        assert!(!target.equals(&old));
    }
}

#[test]
fn last_row_replacement_preserves_the_shared_old_validity() {
    const ROWS: usize = 129;
    for width in [1, 2] {
        for value in [Some(9), None] {
            let mask = Validity::from_valid_iter(ROWS, (0..ROWS).map(|row| row != 1)).unwrap();
            let column = Column::i64_with(vec![3; ROWS], mask).unwrap();
            let names: Vec<_> = (0..width).map(|pos| format!("value_{pos}")).collect();
            let dt = |labels: Vec<i64>| Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap();
            let mut target = DataFrame::new(
                names.clone(), vec![column; width], Some(dt((0..ROWS as i64).collect())),
            ).unwrap();
            let old = target.clone();
            let incoming = DataFrame::new(
                names, vec![Column::i64_from_options([value]); width], Some(dt(vec![ROWS as i64 - 1])),
            ).unwrap();
            let tight = MemoryBudget::with_cap_and_quantum(0, 1);
            assert!(matches!(target.append_in_window_funded(&incoming, 0, 0, &tight), Err(VolasError::Memory(_))));
            assert!(target.equals(&old));
            assert_eq!(tight.report().reserved_bytes, 0);
            assert!(tight.report().refusal_count >= 1);
            target.append_in_window_funded(&incoming, 0, 0, &MemoryBudget::tracked()).unwrap();
            assert_eq!(target.index().as_ref(), old.index().as_ref());
            for (prior, current) in old.columns().iter().zip(target.columns()) {
                assert!(prior.is_valid(ROWS - 1));
                assert_eq!(prior.as_i64().unwrap()[ROWS - 1], 3);
                assert!(!current.is_valid(1));
                assert_eq!(current.is_valid(ROWS - 1), value.is_some());
                if let Some(value) = value {
                    assert_eq!(current.as_i64().unwrap()[ROWS - 1], value);
                }
            }
        }
    }
}

#[test]
fn empty_text_growth_preserves_values_and_releases_unused_payload() {
    let frame = |label: &str, value: &str| DataFrame::new(
        vec!["text".into()], vec![Column::str(vec![value.into()])],
        Some(Index::new(None, IndexKind::Str(volas_core::StrBuffer::from_vec(vec![label.into()]))).unwrap()),
    ).unwrap();
    let mut target = frame("a", &"x".repeat(5000));
    target.append_in_window_funded(&frame("a", ""), 0, 0, &MemoryBudget::tracked()).unwrap();
    let prior = target.try_clone().unwrap();
    target.append_in_window_funded(&frame("", ""), 0, 0, &MemoryBudget::tracked()).unwrap();
    assert_eq!(target.index().label_at(1), Label::Str(String::new()));
    assert_eq!(target.columns()[0].str_at(0), Some(""));
    assert_eq!(target.columns()[0].str_at(1), Some(""));
    assert_eq!(prior.columns()[0].str_at(0), Some(""));
    assert!(target.columns()[0].allocated_bytes() < 5000);
}

#[test]
fn refused_and_successful_gathers_keep_the_source_and_charge_the_returned_frame() {
    for width in [1, 40] {
        for explicit in [false, true] {
            let names = (0..width).map(|pos| format!("v{pos}")).collect();
            let columns = (0..width).map(|pos| Column::i64_from_options([None, Some(pos)])).collect();
            let index = explicit.then(|| Index::new(None, IndexKind::Int64(vec![5, 9].into())).unwrap());
            let source = DataFrame::new(names, columns, index).unwrap();
            for strided in [false, true] {
                let gather = |budget: &MemoryBudget| if strided {
                    source.take_data_stride_funded(RowStride::new(1, 1, 1), budget)
                } else {
                    source.take_funded(&[1], budget)
                };
                let tight = MemoryBudget::with_cap_and_quantum(0, 1);
                assert!(matches!(gather(&tight), Err(VolasError::Memory(_))));
                assert_eq!(tight.report().reserved_bytes, 0);
                assert!(tight.report().refusal_count >= 1);
                let budget = MemoryBudget::tracked_with_quantum(1);
                let gathered = gather(&budget).unwrap();
                assert_eq!(index_i64_labels(gathered.index()), &[if explicit { 9 } else { 1 }]);
                assert_eq!(gathered.columns()[0].as_i64().unwrap(), [0]);
                assert!(gathered.columns()[0].is_valid(0));
                assert!(!source.columns()[0].is_valid(0));
                assert!(budget.report().reserved_bytes > 0);
                drop(gathered);
                assert_eq!(budget.report().reserved_bytes, 0);
            }
        }
    }
}

#[test]
fn strided_axis_funds_explicit_labels_when_its_step_exceeds_i64() {
    let index = Index::integer_range(None, i64::MIN, 1i128 << 62, 3).unwrap();
    let source = DataFrame::new(Vec::new(), Vec::new(), Some(index)).unwrap();
    let stride = RowStride::new(0, 2, 2);
    let low = MemoryBudget::with_cap_and_quantum(0, 1);
    assert!(matches!(source.take_data_stride_funded(stride, &low), Err(VolasError::Memory(_))));
    assert_eq!(low.report().reserved_bytes, 0);
    assert!(low.report().refusal_count >= 1);
    let actual = source.take_data_stride_funded(stride, &MemoryBudget::tracked()).unwrap();
    assert_eq!(index_i64_labels(actual.index()), &[i64::MIN, 0]);
}

#[test]
fn construction_projection_slice_and_schema_growth_refuse_atomically() {
    let tight = MemoryBudget::with_cap_and_quantum(0, 1);
    let index = Index::positional(1).unwrap();
    assert!(matches!(
        DataFrame::try_new_funded(vec!["x".into()], vec![Column::i64(vec![1])], Some(index), None, &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut source = DataFrame::new(vec!["one".into()], vec![Column::i64(vec![42, 43])], None).unwrap();
    let old = source.clone();
    assert!(matches!(source.set_column_funded("two", Column::i64(vec![7, 9]), &tight), Err(VolasError::Memory(_))));
    assert!(source.equals(&old));
    for end in [1, 2] {
        assert!(matches!(source.slice_rows_funded(0, end, SliceMode::ReadOnly, &tight), Err(VolasError::Memory(_))));
        assert!(matches!(source.project_funded(&["one".into()], 0, end, &tight), Err(VolasError::Memory(_))));
        let projected = source.project_funded(&[], 0, end, &MemoryBudget::tracked()).unwrap();
        assert_eq!(projected.height(), end);
        assert_eq!(projected.width(), 0);
    }
    assert_eq!(tight.report().reserved_bytes, 0);
}

#[test]
fn cached_tail_refusal_keeps_fixed_and_text_cells_unchanged() {
    for (before, tail, expected) in [
        (Column::i32(vec![1, 2, 3]), Column::i32(vec![9]), Column::i32(vec![1, 9, 3])),
        (Column::str(vec!["a".into(), "b".into(), "c".into()]), Column::str(vec!["replacement".into()]),
            Column::str(vec!["a".into(), "replacement".into(), "c".into()])),
    ] {
        let mut frame = DataFrame::new(vec!["cell".into()], vec![before.clone()], None).unwrap();
        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        let writes = [CellWrite { col: 0, rows: vec![1], values: tail }];
        assert!(matches!(frame.stage_cell_writes_funded(&writes, &tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(frame.columns()[0], before);
        frame.stage_cell_writes_funded(&writes, &MemoryBudget::tracked()).unwrap().land();
        assert_eq!(frame.columns()[0], expected);
        assert_eq!(index_i64_labels(frame.index()), &[0, 1, 2]);
    }
}

#[test]
fn storage_accounting_coalesces_repeated_admission_and_releases_on_last_view() {
    let mut frame = DataFrame::new(
        (0..48).map(|i| format!("v{i}")).collect(),
        (0..48).map(|i| Column::i64(vec![i])).collect(),
        None,
    ).unwrap();
    let first = MemoryBudget::tracked_with_quantum(1);
    let second = MemoryBudget::tracked_with_quantum(1);
    for budget in [&first, &second] {
        frame.admit_on(budget, "serving").unwrap();
        let committed = budget.report().reserved_bytes;
        assert!(committed > 0);
        frame.admit_on(budget, "serving").unwrap();
        assert_eq!(budget.report().reserved_bytes, committed);
    }
    let view = frame.try_clone_funded(&second).unwrap();
    assert!(first.report().reserved_bytes > 0 && second.report().reserved_bytes > 0);
    drop(frame);
    assert!(first.report().reserved_bytes > 0);
    drop(view);
    assert_eq!(first.report().reserved_bytes, 0);
    assert_eq!(second.report().reserved_bytes, 0);
}
