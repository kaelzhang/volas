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
    let peak = (3 * size_of::<i64>()) as u64 + volas_core::BUFFER_OWNER_BYTES as u64;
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
    let data_bytes = 2 * size_of::<i64>();
    let index_bytes = 3 * size_of::<i64>() + 2; // Offsets and UTF-8 payload.
    let positions_bytes = 2 * size_of::<usize>();
    let peak = (data_bytes + index_bytes + positions_bytes) as u64
        + 3 * volas_core::BUFFER_OWNER_BYTES as u64
        + 184;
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
