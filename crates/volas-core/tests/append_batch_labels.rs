//! Batch routing preserves last-row replacement, first error and atomicity.
use volas_core::{Column, DataFrame, Index, IndexKind, Result};

fn checked_frame(labels: &[i64], strings: bool) -> Result<DataFrame> {
    let kind = if strings {
        IndexKind::Str(labels.iter().map(|n| n.to_string()).collect())
    } else {
        IndexKind::Int64(labels.to_vec().into())
    };
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64((0..labels.len()).map(|i| i as f64).collect())],
        Some(Index::new(None, kind)?),
    )
}

fn frame(labels: &[i64], strings: bool) -> DataFrame {
    checked_frame(labels, strings).unwrap()
}

#[test]
fn ordered_and_unordered_batches_replace_consecutive_resends() {
    for strings in [false, true] {
        // The existing last row may be replaced by the first incoming row.
        // Repeated labels inside the incoming frame fail at its construction.
        for labels in [vec![2, 3, 4], vec![2, 1, 0], vec![2, 4, 3]] {
            let mut target = frame(&[8, 2], strings);
            target.append_in_window_funded(&frame(&labels, strings), 0, 0, &volas_core::MemoryBudget::tracked()).unwrap();
            let kept: Vec<i64> = [vec![8], labels.clone()].concat();
            assert!(target.index().label_eq(frame(&kept, strings).index()));
            let values: Vec<f64> = [vec![0.], (0..labels.len()).map(|i| i as f64).collect()].concat();
            assert_eq!(target.columns()[0].as_f64().unwrap(), values);
        }
        for labels in [&[2, 2, 3, 3, 4][..], &[2, 2, 1, 1, 0], &[2, 2, 4, 4, 3, 3]] {
            assert!(checked_frame(labels, strings).unwrap_err().to_string().contains("duplicate labels"));
        }
    }
}

#[test]
fn separated_duplicates_reject_the_whole_batch() {
    for strings in [false, true] {
        for labels in [&[2, 3, 2][..], &[4, 4, 3, 4], &[4, 3, 3, 4]] {
            assert!(checked_frame(labels, strings).unwrap_err().to_string().contains("duplicate labels"));
        }
        let mut target = frame(&[8, 2], strings);
        let before = target.clone();
        let err = target.append_in_window_funded(&frame(&[4, 3, 8], strings), 0, 0, &volas_core::MemoryBudget::tracked()).unwrap_err();
        assert!(err.to_string().contains("an earlier row has that label"), "{err}");
        assert!(target.equals(&before));
    }
}

#[test]
fn conversion_errors_keep_their_priority_and_atomicity() {
    let mut target = frame(&[0, 1], false);
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![(1 << 53) + 1, 1])],
        Some(Index::new(None, IndexKind::Int64(vec![2, 3].into())).unwrap()),
    ).unwrap();
    let before = target.clone();
    let err = target.append_in_window_funded(&rows, 0, 0, &volas_core::MemoryBudget::tracked()).unwrap_err();
    assert!(err.to_string().contains("not exactly representable"), "{err}");
    assert!(target.equals(&before));
}

#[test]
fn incoming_duplicate_labels_are_rejected_at_construction() {
    // An ordinary input frame cannot contain even consecutive re-sends.
    let err = checked_frame(&[2, 3, 2], false).unwrap_err();
    assert!(err.to_string().contains("duplicate labels"));
}
