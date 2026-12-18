use volas_core::index::SharedIndex;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::{Column, Index, IndexKind, MemoryBudget, Series, StrBuffer, VolasError};

#[test]
fn scalar_fill_admits_exact_bytes_and_preserves_wide_integers() {
    let large = (1i64 << 53) + 1;
    let values = Column::i64_from_options([Some(large), None, Some(7)]);
    let labels = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c"].into_iter()).unwrap())).unwrap();
    let series = Series::new(Some("x".into()), values, SharedIndex::try_new(labels).unwrap()).unwrap();
    let cell = Column::f64(vec![3.0]);
    let prepare = || Selection::new(
        series.data(), Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell),
    ).unwrap();
    let mut probe = MemoryBudget::host_default();
    let probe_out = prepare().execute(&mut probe).unwrap();
    let peak = probe.report().peak_committed_bytes as u64;
    assert_eq!(probe.report().committed_bytes, u128::from(peak));
    assert!(u128::from(peak) >= probe_out.storage_bytes());
    drop(probe_out);
    let four = Column::i64_from_options([Some(large), None, Some(7), Some(9)]);
    let mut probe4 = MemoryBudget::host_default();
    let _out4 = Selection::new(&four, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell))
        .unwrap()
        .execute(&mut probe4)
        .unwrap();
    assert_eq!(probe4.report().peak_committed_bytes - u128::from(peak), size_of::<i64>() as u128);
    assert_eq!(prepare().peak_bytes(), u128::from(peak));
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(prepare().execute(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let output = prepare().execute(&mut MemoryBudget::with_cap(Some(peak))).unwrap();
    assert_eq!(output.as_i64().unwrap(), [large, 3, 7]);
    assert!(!output.has_missing());
}

#[test]
fn drop_missing_admits_positions_data_and_index_together() {
    let large = (1i64 << 53) + 1;
    let values = Column::i64_from_options([Some(large), None, Some(7)]);
    let labels = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c"].into_iter()).unwrap())).unwrap();
    let series = Series::new(Some("x".into()), values, SharedIndex::try_new(labels).unwrap()).unwrap();
    let mut probe = MemoryBudget::host_default();
    let probe_out = series.drop_missing(&mut probe).unwrap();
    let peak = probe.report().peak_committed_bytes as u64;
    let committed = probe.report().committed_bytes;
    let expected_data = 2 * size_of::<i64>() as u128;
    let expected_index = (3 * size_of::<i64>() + 2) as u128;
    assert_eq!(probe_out.data().storage_bytes(), expected_data);
    assert_eq!(probe_out.index().slice_bytes(0, 2), expected_index);
    assert!(committed >= expected_data + expected_index);
    assert!(u128::from(peak) >= committed + 2 * size_of::<usize>() as u128);
    drop(probe_out);
    let values4 = Column::i64_from_options([Some(large), None, Some(7), Some(9)]);
    let labels4 = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c", "dddd"].into_iter()).unwrap())).unwrap();
    let series4 = Series::new(Some("x".into()), values4, SharedIndex::try_new(labels4).unwrap()).unwrap();
    let mut probe4 = MemoryBudget::host_default();
    let _out4 = series4.drop_missing(&mut probe4).unwrap();
    assert_eq!(
        probe4.report().committed_bytes - committed,
        (size_of::<i64>() + size_of::<i64>() + 4) as u128
    );
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(series.drop_missing(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let out = series.drop_missing(&mut MemoryBudget::with_cap(Some(peak))).unwrap();
    assert_eq!(out.data().as_i64().unwrap(), [large, 7]);
    assert_eq!(out.index().label_at(0).as_str(), Some("a"));
    assert_eq!(out.index().label_at(1).as_str(), Some("c"));
    let unchanged = out.drop_missing(&mut MemoryBudget::with_cap(Some(0))).unwrap();
    assert!(out.index().ptr_eq(unchanged.index()));
    assert_eq!(out.data().storage_identity(), unchanged.data().storage_identity());
}
