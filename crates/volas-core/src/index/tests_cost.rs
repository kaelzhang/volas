//! Count actual label materializations during admission, excluding the necessary
//! label copy at commit. No timer or machine-load-dependent assertion is used.
use super::*;
use std::cell::Cell;

thread_local! { static LABEL_READS: Cell<usize> = const { Cell::new(0) }; }
pub(super) fn record_label_read() { LABEL_READS.with(|n| n.set(n.get() + 1)); }

#[test]
fn datetime_new_rows_admission_reads_only_the_boundary() {
    for held in [0, 100_000] {
        let target = Index::new(None, IndexKind::Datetime((0..held).collect(), Tz::Utc)).unwrap();
        for count in [0, 1, 10_000] {
            let incoming = Index::new(None, IndexKind::Datetime((held..held + count).collect(), Tz::Utc)).unwrap();
            LABEL_READS.with(|n| n.set(0));
            let plan = target.plan_append(&incoming, AppendMode::NewRows).unwrap();
            assert_eq!(plan.appended(), count as usize);
            let reads = LABEL_READS.with(Cell::get);
            assert!(reads <= 2, "a checked datetime batch needs only its boundary: {count} incoming labels caused {reads} label reads");
        }
    }
}

#[test]
fn new_rows_keep_non_datetime_order_and_error_rules() {
    let target = Index::new(None, IndexKind::Int64(vec![1, 2].into())).unwrap();
    let rows = Index::new(None, IndexKind::Int64(vec![3, 4].into())).unwrap();
    assert!(target.plan_append(&rows, AppendMode::NewRows).is_ok());
    for labels in [vec![4, 3], vec![1], vec![2]] {
        let rows = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        assert!(target.plan_append(&rows, AppendMode::NewRows).is_err());
    }
    let empty = Index::new(None, IndexKind::Str(Vec::<String>::new().into())).unwrap();
    let first = Index::new(None, IndexKind::Str(["a"].into_iter().collect())).unwrap();
    assert!(empty.plan_append(&first, AppendMode::NewRows).is_ok());
    let second = Index::new(None, IndexKind::Str(["b"].into_iter().collect())).unwrap();
    let result = first.plan_append(&second, AppendMode::NewRows);
    assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("does not follow the last row")));
}

/// A Series holds the frame's index of its moment; the frame's next labels land
/// past it in the same storage instead of copying every label per bar.
#[test]
fn a_held_series_does_not_copy_the_labels_on_append() {
    use crate::{Column, DataFrame};
    for datetime in [true, false] {
        let frame = |labels: Vec<i64>| {
            let values = Column::f64(labels.iter().map(|&label| label as f64).collect());
            let kind = if datetime { IndexKind::Datetime(labels.into(), Tz::Utc) } else { IndexKind::Int64(labels.into()) };
            DataFrame::new(vec!["x".into()], vec![values], Some(Index::new(None, kind).unwrap())).unwrap()
        };
        let labels = |index: &Index| match index.kind() {
            IndexKind::Datetime(v, _) | IndexKind::Int64(v) => (v.as_ptr(), v.to_vec()),
            _ => unreachable!(), // LCOV_EXCL_LINE
        };
        let mut df = frame((0..128).collect());
        let mut budget = crate::MemoryBudget::tracked();
        df.append_in_window(&frame(vec![128]), 0, 0, &mut budget).unwrap(); // the one growth leaves spare
        let at = labels(df.index()).0;
        let held = df.series("x").unwrap();
        for next in 129..140 {
            df.append_in_window(&frame(vec![next]), 0, 0, &mut budget).unwrap();
        }
        assert_eq!(labels(df.index()), (at, (0..140).collect()), "the held Series forced a label copy");
        assert_eq!(labels(held.index()), (at, (0..129).collect()));
    }
}

/// The string labels of an index: where they live and what they are.
fn string_labels(index: &Index) -> ((usize, usize), Vec<String>) {
    match index.kind() {
        IndexKind::Str(v) => ((v.buffers().0.as_ptr() as usize, v.buffers().1.as_ptr() as usize), v.to_vec()),
        _ => unreachable!(), // LCOV_EXCL_LINE
    }
}

/// String labels are views too: a held Series keeps the labels of its moment, and
/// the frame's next labels land past them in place — also the forming row's.
#[test]
fn a_held_series_does_not_copy_the_string_labels_on_append() {
    use crate::{Column, DataFrame};
    let label = |i: usize| format!("s{i:05}");
    let frame = |labels: Vec<String>, x: f64| {
        let values = Column::f64(vec![x; labels.len()]);
        DataFrame::new(vec!["x".into()], vec![values], Some(Index::new(None, IndexKind::Str(labels.into())).unwrap())).unwrap()
    };
    let mut df = frame((0..128).map(label).collect(), 0.0);
    let mut budget = crate::MemoryBudget::tracked();
    df.append_in_window(&frame(vec![label(128)], 0.0), 0, 0, &mut budget).unwrap(); // the one growth leaves spare
    let at = string_labels(df.index()).0;
    let mut held = Vec::new();
    for next in 129..140 {
        held.push(df.series("x").unwrap());
        df.append_in_window(&frame(vec![label(next)], 0.0), 0, 0, &mut budget).unwrap();
        df.append_in_window(&frame(vec![label(next)], 1.0), 0, 0, &mut budget).unwrap(); // the forming row, replaced
    }
    assert_eq!(string_labels(df.index()), (at, (0..140).map(label).collect()), "a held Series forced a label copy");
    for (k, series) in held.iter().enumerate() {
        assert_eq!(string_labels(series.index()).1, (0..129 + k).map(label).collect::<Vec<_>>());
    }
    assert_eq!(df.series("x").unwrap().data().as_f64().unwrap()[139], 1.0);
}

/// Readers on other threads hold string-index snapshots while the frame keeps
/// appending labelled rows, revising its forming row, and handing out new ones.
#[test]
fn string_index_snapshots_stay_fixed_under_a_concurrent_writer() {
    use crate::{Column, DataFrame};
    const ROWS: usize = 4_000;
    let label = |i: usize| format!("k{i:06}");
    let intact = move |index: &Index| (0..index.len()).all(|i| index.label_at(i) == Label::Str(label(i)));
    let frame = |i: usize| DataFrame::new(vec!["x".into()], vec![Column::f64(vec![i as f64])],
        Some(Index::new(None, IndexKind::Str([label(i)].into_iter().collect())).unwrap())).unwrap();
    let mut df = frame(0);
    let readers: Vec<_> = (0..4).map(|_| {
        let (send, receive) = std::sync::mpsc::channel::<super::SharedIndex>();
        let handle = std::thread::spawn(move || {
            let mut held = Vec::new();
            for view in receive {
                held.push(view);
                assert!(held.iter().all(|index| intact(index)), "a string-index snapshot changed");
            }
            held.len()
        });
        (send, handle)
    }).collect();
    let mut budget = crate::MemoryBudget::tracked();
    for i in 1..ROWS {
        df.append_in_window(&frame(i), 0, 0, &mut budget).unwrap();
        df.append_in_window(&frame(i), 0, 0, &mut budget).unwrap(); // the forming row, revised under its label
        if i % 97 == 0 {
            for (send, _) in &readers { send.send(df.series("x").unwrap().index().clone()).unwrap(); }
        }
    }
    for (send, handle) in readers {
        drop(send);
        assert_eq!(handle.join().unwrap(), (ROWS - 1) / 97);
    }
    assert!(intact(df.index()) && df.index().len() == ROWS);
}

#[test]
fn to_i64_labels_uses_fallible_reservation_for_int64_and_datetime() {
    use crate::materialization::fail_next_alloc_vec;

    let labels = |idx: &Index| {
        let mut budget = crate::MemoryBudget::tracked();
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("labels");
            idx.to_i64_labels_in(&mut sink)
        };
        if out.is_ok() { scope.commit(); }
        out.map(|v| v.as_slice().to_vec())
    };
    let int_idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    {
        let _guard = fail_next_alloc_vec(0);
        assert!(matches!(labels(&int_idx), Err(VolasError::Memory(_))));
    }
    assert_eq!(labels(&int_idx).unwrap(), vec![1, 2, 3]);

    let dt_idx = Index::new(None, IndexKind::Datetime(vec![10, 20, 30].into(), Tz::Utc)).unwrap();
    {
        let _guard = fail_next_alloc_vec(0);
        assert!(matches!(labels(&dt_idx), Err(VolasError::Memory(_))));
    }
    assert_eq!(labels(&dt_idx).unwrap(), vec![10, 20, 30]);
}
