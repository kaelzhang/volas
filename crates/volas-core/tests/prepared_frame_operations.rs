//! Prepared appends validate their actual frame and publish with observed indexes.

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};

#[test]
fn weak_index_observers_cannot_block_range_or_datetime_appends() {
    for datetime in [false, true] {
        let frame = |mut labels: Vec<i64>, values| {
            let index = datetime.then(|| {
                let mut stamps = Vec::with_capacity(16);
                stamps.append(&mut labels);
                Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()
            });
            DataFrame::new(vec!["value".into()], vec![Column::i64(values)], index).unwrap()
        };
        let mut target = frame(vec![10, 20], vec![1, 2]);
        let incoming = frame(vec![30], vec![3]);
        let weak = target.index().downgrade();
        let old_capacity = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(0));
        assert!(matches!(target.append_in_window(&incoming, 0, 0, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), old_capacity);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2]);
        assert_eq!(weak.upgrade().unwrap().len(), 2);

        let mut budget = MemoryBudget::with_cap(Some(4096));
        let layout = target.row_growth_layout_in_budget(&incoming, false, &mut budget).unwrap();
        target.append_in_window(&incoming, 0, 0, &mut budget).unwrap();
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert_eq!(target.index().len(), 3);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), layout.retained_bytes);
        assert!(weak.upgrade().is_none());
    }
}

#[path = "support/allocation.rs"]
mod allocation;

fn frame(values: Vec<i64>, index: Option<Index>) -> DataFrame {
    DataFrame::new(vec!["value".into()], vec![Column::i64(values)], index).unwrap()
}

#[test]
fn a_plan_for_one_row_cannot_land_on_a_five_row_target() {
    let initial = frame(vec![10], None);
    let incoming = frame(vec![20], None);
    let mut wrong = frame(vec![1, 2, 3, 4, 5], None);
    let mut budget = MemoryBudget::with_cap(Some(4096));
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 0, 0, &mut budget).unwrap();
    assert!(matches!(
        wrong.prepare_row_append(&rows, leads, plan, &mut budget),
        Err(VolasError::Shape(message)) if message == "row append plan does not match the target or rows",
    ));
    assert_eq!(budget.committed(), 0);
    assert_eq!(wrong.height(), 5);
    assert_eq!(wrong.index().to_i64_labels().unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!(wrong.columns()[0].as_i64().unwrap(), [1, 2, 3, 4, 5]);

    let mut staged = frame(vec![10], None);
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 0, 0, &mut budget).unwrap();
    staged.prepare_row_append(&rows, leads, plan, &mut budget).unwrap().land();
    assert_eq!(staged.height(), 2);
    assert_eq!(staged.index().to_i64_labels().unwrap(), [0, 1]);
    assert_eq!(staged.columns()[0].as_i64().unwrap(), [10, 20]);
}

#[test]
fn a_compacted_target_still_checks_retained_label_overlap() {
    let labelled = |labels: Vec<i64>, values| {
        frame(values, Some(Index::new(None, IndexKind::Int64(labels.into())).unwrap()))
    };
    let initial = labelled(vec![30, 10, 20], vec![3, 1, 2]);
    let incoming = labelled(vec![30], vec![4]);
    let mut budget = MemoryBudget::with_cap(Some(4096));
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 1, 1, &mut budget).unwrap();
    assert_eq!(plan.compact_from(), 1);
    let mut overlapping = labelled(vec![10, 30], vec![1, 3]);
    assert!(matches!(
        overlapping.prepare_row_append(&rows, leads, plan, &mut budget),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(budget.committed(), 0);
    assert_eq!(overlapping.index().to_i64_labels().unwrap(), [10, 30]);
    assert_eq!(overlapping.columns()[0].as_i64().unwrap(), [1, 3]);

    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 1, 1, &mut budget).unwrap();
    let mut suffix = labelled(vec![10, 20], vec![1, 2]);
    suffix.prepare_row_append(&rows, leads, plan, &mut budget).unwrap().land();
    assert_eq!(suffix.height(), 3);
    assert_eq!(suffix.index().to_i64_labels().unwrap(), [10, 20, 30]);
    assert_eq!(suffix.columns()[0].as_i64().unwrap(), [1, 2, 4]);
}

#[test]
fn upgraded_index_observers_keep_old_labels_during_refusal_and_landing() {
    use std::sync::mpsc;
    for datetime in [false, true] {
        let make = |labels: Vec<i64>, values| {
            let index = datetime.then(|| Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap());
            frame(values, index)
        };
        let mut values = Vec::with_capacity(if datetime { 8 } else { 2 });
        values.extend([1, 2]);
        let mut target = make(vec![10, 20], values);
        let incoming = make(vec![30], vec![3]);
        let observer = target.index().downgrade();
        let old_labels: &[i64] = if datetime { &[10, 20] } else { &[0, 1] };
        let expected: &[i64] = if datetime { &[10, 20, 30] } else { &[0, 1, 2] };
        let mut budget = MemoryBudget::with_cap(Some(4096));
        let old_bytes = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
        std::thread::scope(|threads| {
            let (ready_tx, ready_rx) = mpsc::channel();
            let (published_tx, published_rx) = mpsc::channel();
            let weak = observer.clone();
            let worker = threads.spawn(move || {
                let held = weak.upgrade().unwrap();
                ready_tx.send(()).unwrap();
                if published_rx.recv().is_ok() {
                    assert_eq!(held.len(), 2);
                    assert_eq!(held.to_i64_labels().unwrap(), old_labels);
                }
            });
            ready_rx.recv().unwrap();
            // The Range case grows the column and stages the index descriptor.
            // The Datetime case reuses the column and grows its shared label buffer.
            let (failure, fired) = allocation::refuse_next_layout(32, align_of::<i64>(), || {
                target.append_in_window(&incoming, 0, 0, &mut budget)
            });
            let unchanged = (
                budget.committed(), target.height(), volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(),
                target.index().to_i64_labels().unwrap(), target.columns()[0].as_i64().unwrap().to_vec(),
            );
            let retry = target.append_in_window(&incoming, 0, 0, &mut budget);
            published_tx.send(()).unwrap();
            worker.join().unwrap();
            assert!(fired);
            assert!(matches!(failure, Err(VolasError::Memory(message))
                if message.contains(if datetime { "datetime index labels" } else { "column" })));
            assert_eq!(unchanged, (0, 2, old_bytes, old_labels.to_vec(), vec![1, 2]));
            retry.unwrap();
        });
        assert_eq!(target.height(), 3);
        assert_eq!(target.index().to_i64_labels().unwrap(), expected);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert!(observer.upgrade().is_none());
    }
}

#[test]
fn prepared_cells_bind_coordinates_and_refund_conversion_on_drop() {
    use volas_core::CellWrite;

    let frame = DataFrame::new(
        vec!["x".into()], vec![Column::f64(vec![1., 2., 3.])], None,
    ).unwrap();
    let writes = || vec![CellWrite { col: 0, rows: vec![2, 0], values: Column::i64(vec![9, 8]) }];
    let identity = frame.columns()[0].storage_identity();
    let mut budget = MemoryBudget::host_default();
    let token = frame.prepare_cell_writes(writes(), &mut budget).unwrap();
    assert_eq!(token.writes()[0].rows, [2, 0]);
    assert_eq!(token.writes()[0].values.as_f64().unwrap(), [9., 8.]);
    assert_eq!(budget.committed(), (std::mem::size_of::<CellWrite>() + 16) as u128);
    drop(token);
    assert_eq!(budget.committed(), 0);

    let mut unrelated = DataFrame::new(
        vec!["x".into()], vec![Column::f64(vec![1., 2., 3.])], None,
    ).unwrap();
    let old = unrelated.columns()[0].storage_identity();
    let token = frame.prepare_cell_writes(writes(), &mut budget).unwrap();
    assert!(matches!(unrelated.stage_prepared_writes(token, &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(unrelated.columns()[0].storage_identity(), old);
    assert_eq!(unrelated.columns()[0].as_f64().unwrap(), [1., 2., 3.]);

    let mut candidate = frame.try_clone().unwrap();
    let token = frame.prepare_cell_writes(writes(), &mut budget).unwrap();
    let staged = candidate.stage_prepared_writes(token, &mut budget).unwrap();
    assert_eq!(staged.frame().index().to_i64_labels().unwrap(), [0, 1, 2]);
    assert_eq!(staged.frame().columns()[0].storage_identity(), identity);
    staged.land();
    assert_eq!(candidate.columns()[0].as_f64().unwrap(), [8., 2., 9.]);
    assert_eq!(frame.columns()[0].as_f64().unwrap(), [1., 2., 3.]);
    assert_eq!(frame.columns()[0].storage_identity(), identity);
    assert_eq!(budget.committed(), 24);
}
