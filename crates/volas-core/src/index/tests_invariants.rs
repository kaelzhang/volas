//! Index owns construction and derivation invariants before a frame can exist.
use super::*;
use crate::DataFrame;
use crate::dataframe::NoReplay;

fn frame(kind: IndexKind) -> Result<DataFrame> {
    let index = Index::new(None, kind)?;
    DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1; index.len()])], Some(index))
}

#[test]
fn datetime_column_rejects_out_of_order_labels() {
    let err = Index::from_column(&Column::datetime(vec![2, 1]).unwrap()).unwrap_err();
    assert!(err.to_string().contains("monotonic"));
}

#[test]
fn datetime_column_rejects_nat() {
    let err = Index::from_column(&{ let values = vec![NAT]; let valid = crate::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }).unwrap_err();
    assert!(matches!(err, crate::VolasError::Value(message) if message.contains("datetime column containing volas.NA")));
}

#[test]
fn frame_rejects_direct_datetime_disorder() {
    assert!(frame(IndexKind::Datetime(vec![2, 1].into(), Tz::Utc)).is_err());
}

#[test]
fn frame_rejects_direct_datetime_nat() {
    assert!(frame(IndexKind::Datetime(vec![NAT].into(), Tz::Utc)).is_err());
}

#[test]
fn frame_rejects_direct_datetime_duplicates() {
    let err = frame(IndexKind::Datetime(vec![1, 1].into(), Tz::Utc)).unwrap_err();
    assert!(err.to_string().contains("duplicate labels"));
}

#[test]
fn frame_rejects_direct_integer_duplicates() {
    assert!(frame(IndexKind::Int64(vec![1, 1].into())).is_err());
}

#[test]
fn frame_rejects_direct_string_duplicates() {
    assert!(frame(IndexKind::Str(["x", "x"].into_iter().collect())).is_err());
}

#[test]
fn unique_unordered_integer_and_string_labels_are_valid() {
    assert!(frame(IndexKind::Int64(vec![2, 0, 1].into())).is_ok());
    assert!(frame(IndexKind::Str(["z", "a", "m"].into_iter().collect())).is_ok());
}

#[test]
fn take_rechecks_labels_before_constructing_a_frame() {
    let datetime = frame(IndexKind::Datetime(vec![1, 2, 3].into(), Tz::Utc)).unwrap();
    let invalid = [&[1usize, 0][..], &[0, 0], &[9]];
    for positions in invalid {
        assert!(datetime.index().take(positions).is_err());
        assert!(datetime.take(positions).is_err());
        assert!(datetime.take_data(positions).is_err());
        assert!(datetime.select_rows(positions, &NoReplay).is_err());
    }
    assert!(datetime.take(&[0, 2]).unwrap().index().is_strict_datetime());
    assert!(Index::new(None, crate::IndexKind::Range { start: 0, len: 2 }).unwrap().take(&[0, 0]).is_err());
    let string = Index::new(None, IndexKind::Str(["a", "b"].into_iter().collect())).unwrap();
    assert!(string.take(&[0, 0]).is_err());
}

#[test]
fn rejected_extension_leaves_each_kind_unchanged() {
    let kinds = [
        (IndexKind::Datetime(vec![2, 3].into(), Tz::Utc), IndexKind::Datetime(vec![1, 4].into(), Tz::Utc)),
        (IndexKind::Int64(vec![2, 1].into()), IndexKind::Int64(vec![1, 4].into())),
        (IndexKind::Str(["b", "a"].into_iter().collect()), IndexKind::Str(["a", "c"].into_iter().collect())),
        (IndexKind::Range { start: 0, len: 2 }, IndexKind::Int64(vec![1].into())),
        (IndexKind::Int64(vec![2, 1].into()), IndexKind::Range { start: 0, len: 1 }),
    ];
    for (mine, added) in kinds {
        let mut index = Index::new(None, mine).unwrap();
        let before = index.clone();
        assert!(index.extend(&Index::new(None, added).unwrap()).is_err());
        assert_eq!(index, before);
    }
}

#[test]
fn frame_admission_checks_the_stored_order_fact() {
    // Only the owning crate can forge this representation. Admission still
    // refuses a corrupt construction fact without scanning all labels again.
    let index = Index {
        name: None,
        kind: IndexKind::Datetime(vec![2, 1].into(), Tz::Utc),
        order: LabelOrder::NONE,
    };
    assert!(DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], Some(index)).is_err());
}

#[test]
fn explicit_ranges_check_label_overflow() {
    assert!(Index::new(None, IndexKind::Range { start: i64::MAX, len: 2 }).is_err());
    assert!(Index::new(None, IndexKind::Range { start: i64::MAX, len: 0 }).is_ok());
    assert!(!Index::new(None, crate::IndexKind::Range { start: 0, len: 0 }).unwrap().is_strict_datetime());
}

#[test]
fn range_extension_checks_overflow_without_mutating() {
    let mut index = Index::new(None, IndexKind::Range { start: i64::MAX, len: 1 }).unwrap();
    assert_eq!(index.to_i64_labels().unwrap(), vec![i64::MAX]);
    assert_eq!(index.to_column().unwrap().as_i64().unwrap(), &[i64::MAX]);
    let before = index.clone();
    assert!(index.extend(&Index::new(None, IndexKind::Range { start: 0, len: 1 }).unwrap()).is_err());
    assert_eq!(index, before);
    assert!(Index::new(None, IndexKind::Range { start: 0, len: usize::MAX }).is_err());
}

#[test]
fn contiguous_slices_inherit_valid_labels_and_clamp_bounds() {
    let datetime = Index::new(None, IndexKind::Datetime(vec![1, 2, 3].into(), Tz::Utc)).unwrap();
    assert_eq!(datetime.slice(usize::MAX, 0).len(), 0);
    assert_eq!(datetime.slice(0, usize::MAX), datetime);
    assert!(datetime.slice(1, 0).is_strict_datetime());
    let last = Index::new(None, IndexKind::Range { start: i64::MAX, len: 1 }).unwrap();
    assert!(last.slice(1, 1).is_empty());
    assert!(last.slice(usize::MAX, 0).is_empty());
    let frame = frame(IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap();
    assert!(frame.select_rows(&[usize::MAX, 0], &NoReplay).is_err());
}

#[test]
fn range_label_slicing_handles_the_inclusive_last_int64_label() {
    let index = Index::new(None, IndexKind::Range { start: i64::MAX, len: 1 }).unwrap();
    let last = SliceBound::exact(Label::I64(i64::MAX));
    assert_eq!(index.label_slice(Some(&last), Some(&last)).unwrap(), (0, 1));
    // the widest range a frame holds, ending on the last int64 label
    let wide = Index::new(None, IndexKind::Range { start: i64::MAX - (MAX_ROWS as i64 - 1), len: MAX_ROWS }).unwrap();
    assert_eq!(wide.label_slice(None, Some(&last)).unwrap(), (0, MAX_ROWS));
}

#[test]
fn a_range_is_at_most_as_long_as_a_frame_holds() {
    assert_eq!(MAX_ROWS, isize::MAX as usize / 8);
    assert!(admit_rows(MAX_ROWS).is_ok());
    assert_eq!(Index::positional(MAX_ROWS).unwrap().len(), MAX_ROWS);
    for len in [MAX_ROWS + 1, i64::MAX as usize + 1, usize::MAX] {
        let refused = VolasError::Value(format!("a frame holds at most {MAX_ROWS} rows, not {len}"));
        assert_eq!(admit_rows(len), Err(refused.clone()));
        assert_eq!(Index::positional(len), Err(refused.clone()));
        assert_eq!(Index::new(None, IndexKind::Range { start: -1, len }), Err(refused));
    }
}

#[test]
fn checked_extension_rejects_incompatible_index_kinds() {
    let integer = Index::new(None, IndexKind::Int64(vec![1, 2].into())).unwrap();
    let string = Index::new(None, IndexKind::Str(["a"].into_iter().collect())).unwrap();
    assert!(integer.plan_append(&string, AppendMode::Extend).is_err());
    assert!(string.plan_append(&integer, AppendMode::Extend).is_err());
    let explicit_range = Index::new(None, IndexKind::Range { start: 1, len: 1 }).unwrap();
    assert!(integer.plan_append(&explicit_range, AppendMode::Extend).is_err());
}

#[test]
fn integer_extension_rejects_unmaterializable_range_without_mutation() {
    // This nominal Range is valid (as long as a frame holds) and needs no buffer.
    // Casting a length past int64 to i64 used to make the append iterator empty, so
    // the extension silently reported success without appending any labels; its
    // labels are now reserved first, which no allocation can hold.
    let range = Index::new(None, IndexKind::Range { start: 0, len: MAX_ROWS }).unwrap();
    let mut integer = Index::new(None, IndexKind::Int64(vec![].into())).unwrap();
    let before = integer.clone();
    let result = integer.extend(&range);
    assert!(matches!(&result, Err(VolasError::Memory(message)) if message.contains("integer index labels")), "{result:?}");
    assert_eq!(integer, before);
}

#[test]
fn wide_integer_continuation_checks_its_inclusive_end_without_truncation() {
    let added = i64::MAX as usize + 1;
    let integer = Index::new(None, IndexKind::Int64(vec![1, -1].into())).unwrap();
    assert_eq!(integer.continuation_clash(added, 0..2), Some(1));
    // two held labels and a range as long as a frame holds are more rows than it holds
    let range = Index::new(None, IndexKind::Range { start: 0, len: MAX_ROWS }).unwrap();
    assert!(matches!(integer.plan_append(&range, AppendMode::Rows { from: 2, shown: 2 }), Err(VolasError::Value(m)) if m.contains("a frame holds at most")));
}

#[test]
fn zero_column_frame_rejects_unmaterializable_append_without_mutation() {
    let index = Index::new(None, IndexKind::Range { start: 0, len: MAX_ROWS }).unwrap();
    let rows = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    let mut target = DataFrame::new(vec![], vec![], Some(Index::new(None, IndexKind::Int64(vec![].into())).unwrap())).unwrap();
    let before = target.clone();
    assert!(matches!(target.append(&rows), Err(VolasError::Memory(message)) if message.contains("integer index labels")));
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (0, 0));
}

#[test]
fn wide_range_to_integer_extension_rejects_capacity_without_mutation() {
    let added = Index::new(None, IndexKind::Int64(vec![-1].into())).unwrap();
    // one row under the capacity: its labels are reserved, which no allocation holds
    let mut index = Index::new(None, IndexKind::Range { start: 0, len: MAX_ROWS - 1 }).unwrap();
    let before = index.clone();
    assert!(matches!(index.extend(&added), Err(VolasError::Memory(message)) if message.contains("integer index labels")));
    assert_eq!(index, before);
    // at the capacity: one more row is more than a frame holds
    let mut index = Index::new(None, IndexKind::Range { start: 0, len: MAX_ROWS }).unwrap();
    let before = index.clone();
    assert!(matches!(index.extend(&added), Err(VolasError::Value(m)) if m.contains("a frame holds at most")));
    assert_eq!(index, before);
}

#[test]
fn nonzero_wide_range_normalization_rejects_capacity_without_mutation() {
    // a nonzero range's labels are explicit: with the one held label they are more
    // rows than a frame holds, refused before any label is routed or written
    let added = Index::new(None, IndexKind::Range { start: -1, len: MAX_ROWS }).unwrap();
    let mut integer = Index::new(None, IndexKind::Int64(vec![5].into())).unwrap();
    let before = integer.clone();
    assert!(matches!(integer.extend(&added), Err(VolasError::Value(m)) if m.contains("a frame holds at most")));
    assert_eq!(integer, before);
}

#[test]
fn decreasing_integer_prefix_does_not_hide_late_duplicate_labels() {
    let error = Index::new(None, IndexKind::Int64(vec![4, 3, 2, 1, 2].into())).unwrap_err();
    assert!(error.to_string().contains("duplicate labels"));
}

#[test]
fn decreasing_string_prefix_does_not_hide_late_duplicate_labels() {
    let labels = ["e", "d", "c", "b", "c"].into_iter().map(String::from).collect();
    let error = Index::new(None, IndexKind::Str(labels)).unwrap_err();
    assert!(error.to_string().contains("duplicate labels"));
}

#[test]
fn range_append_column_capacity_error_preserves_frame_and_caches() {
    let rows = DataFrame::from_columns(vec![], vec![], MAX_ROWS - 1).unwrap();
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    target.set_computed("x", std::sync::Arc::new("x".to_string()), crate::Reach { lookback: 0, resume: 0, continuation: 0, history: crate::History::Window }).unwrap();
    let before = target.clone();
    let result = target.append(&rows);
    assert!(matches!(result, Err(VolasError::Overflow(_))), "{result:?}");
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (1, 1));
    assert!(std::sync::Arc::ptr_eq(target.index(), before.index()));
    assert_eq!(target.has_stale_computed(), before.has_stale_computed());
    assert_eq!(target.computed_since("x"), before.computed_since("x"));
    assert_eq!(target.series("x").unwrap().len(), 1);
    assert_eq!(target.index().len(), target.series("x").unwrap().len());
}

#[test]
fn typed_same_last_route_borrows_datetime_and_string_labels() {
    for (held, incoming, expected) in [
        (IndexKind::Datetime(vec![1, 2].into(), Tz::Utc), IndexKind::Datetime(vec![2].into(), Tz::Utc), true),
        (IndexKind::Datetime(vec![1, 2].into(), Tz::Utc), IndexKind::Datetime(vec![3].into(), Tz::Utc), false),
        (IndexKind::Str(["a"].into_iter().collect()), IndexKind::Str(["a"].into_iter().collect()), true),
        (IndexKind::Range { start: -2, len: 2 }, IndexKind::Int64(vec![-1].into()), true),
        (IndexKind::Int64(vec![2].into()), IndexKind::Range { start: 2, len: 1 }, true),
    ] {
        let held = Index::new(None, held).unwrap();
        let incoming = Index::new(None, incoming).unwrap();
        assert_eq!(held.admit_input(&incoming).unwrap().same_last(), expected);
    }
}

#[test]
fn every_storage_capacity_returns_error_without_publication() {
    // the target's row and these make as many rows as a frame holds: each column's
    // storage cannot grow to them
    let rows = DataFrame::from_columns(vec![], vec![], MAX_ROWS - 1).unwrap();
    let columns = [
        Column::f64(vec![1.]), Column::f32(vec![1.]), Column::i64(vec![1]),
        Column::i32(vec![1]), Column::bool(vec![true]), Column::str(vec!["x".into()]),
        Column::datetime(vec![1]).unwrap(), Column::i64_from_options([None]),
        Column::bool_from_options([None]), Column::str_from_options([None]),
    ];
    for column in columns {
        let mut target = DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
        let before = target.clone();
        assert!(matches!(target.append(&rows), Err(VolasError::Memory(m)) if m.contains("physical memory")));
        assert!(target.equals(&before));
        assert!(std::sync::Arc::ptr_eq(target.index(), before.index()));
        assert_eq!(target.height(), target.index().len());
    }
}

#[test]
fn physical_column_extent_carries_positional_capacity() {
    let column = Column::i64(vec![4, 5]);
    let extent = column.extent();
    assert_eq!(extent.len(), 2);
    let index = Index::for_extent(extent);
    assert_eq!(index.to_i64_labels().unwrap(), [0, 1]);
    let empty = Column::str(vec![]);
    assert!(Index::for_extent(empty.extent()).is_empty());
    assert!(Index::positional(usize::MAX).is_err());
}

#[test]
fn completing_partial_rows_admits_missing_column_capacity() {
    let rows = DataFrame::from_columns(vec![], vec![], MAX_ROWS - 1).unwrap();
    let target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
    let before = target.clone();
    assert!(matches!(target.admit_data_rows(&rows), Err(VolasError::Memory(m)) if m.contains("physical memory")));
    assert!(target.equals(&before));
    assert!(std::sync::Arc::ptr_eq(target.index(), before.index()));
}

#[test]
fn unordered_index_admits_hashset_bytes_against_host_memory_before_allocating() {
    struct VirtualUnorderedRun {
        len: usize,
        labels: [i64; 3],
    }

    impl LabelRun for VirtualUnorderedRun {
        type Label = i64;
        fn count(&self) -> usize { self.len }
        fn at(&self, i: usize) -> &i64 {
            match i {
                0 => &self.labels[0],
                1 => &self.labels[1],
                _ => &self.labels[2],
            }
        }
    }

    // Exceeds both HashSet capacity and host memory; must return VolasError::Memory
    // before any reservation rather than panicking or aborting in HashSet::with_capacity.
    let host = crate::host_memory();
    let just_over_i64 = usize::try_from(host / 9).unwrap_or(usize::MAX).saturating_add(1);
    for len in [just_over_i64, usize::MAX / 2] {
        let run = VirtualUnorderedRun { len, labels: [2, 0, 1] };
        let result = unique_unordered_labels(&run, "int64");
        assert!(
            matches!(&result, Err(VolasError::Memory(msg)) if msg.contains("physical memory")),
            "expected MemoryError before allocating for len={len}, got {result:?}"
        );
    }
}

#[test]
fn unordered_index_and_selection_grow_progressively_past_initial_chunk() {
    // 8,000 unique unordered labels cross the initial 4096-slot hash table cap.
    let n = 8_000usize;
    let mut labels = Vec::with_capacity(n);
    for i in (0..n as i64).step_by(2) {
        labels.push(i);
    }
    for i in (1..n as i64).step_by(2) {
        labels.push(i);
    }
    let idx = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
    assert_eq!(idx.len(), n);
    assert_eq!(idx.order, LabelOrder::NONE);

    let str_labels: StrBuffer = (0..n)
        .map(|i| {
            let v = if i < n / 2 { i * 2 } else { (i - n / 2) * 2 + 1 };
            format!("k{v:05}")
        })
        .collect();
    let str_idx = Index::new(None, IndexKind::Str(str_labels)).unwrap();
    assert_eq!(str_idx.len(), n);
    assert_eq!(str_idx.order, LabelOrder::NONE);

    let positions: Vec<usize> = (0..n).step_by(2).chain((1..n).step_by(2)).collect();
    let taken = Index::positional(n).unwrap().take(&positions).unwrap();
    assert_eq!(taken.len(), n);
    assert_eq!(taken.order, LabelOrder::NONE);
}
