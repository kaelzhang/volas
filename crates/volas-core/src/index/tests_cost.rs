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
    let empty = Index::new(None, IndexKind::Str(vec![])).unwrap();
    let first = Index::new(None, IndexKind::Str(vec!["a".into()])).unwrap();
    assert!(empty.plan_append(&first, AppendMode::NewRows).is_ok());
    let second = Index::new(None, IndexKind::Str(vec!["b".into()])).unwrap();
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
        df.append(&frame(vec![128])).unwrap(); // the one growth leaves spare
        let at = labels(df.index()).0;
        let held = df.series("x").unwrap();
        for next in 129..140 {
            df.append(&frame(vec![next])).unwrap();
        }
        assert_eq!(labels(df.index()), (at, (0..140).collect()), "the held Series forced a label copy");
        assert_eq!(labels(held.index()), (at, (0..129).collect()));
    }
}
