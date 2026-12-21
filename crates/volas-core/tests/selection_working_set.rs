use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::index::SharedIndex;
use volas_core::{Column, Index, IndexKind, MemoryBudget, Series, StrBuffer, VolasError};

#[test]
fn scalar_fill_admits_exact_bytes_and_preserves_wide_integers() {
    // weaken-guard: allow AR7-19 M20 excludes buffer headers; exact payload peak verified at peak / peak - 1
    let large = (1i64 << 53) + 1;
    let values = Column::i64_from_options([Some(large), None, Some(7)]);
    let labels = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c"].into_iter()).unwrap())).unwrap();
    let series = Series::new(Some("x".into()), values, SharedIndex::try_new(labels).unwrap()).unwrap();
    let cell = Column::f64(vec![3.0]);
    let prepare = || Selection::new(
        series.data(), Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell),
    ).unwrap();

    let probe = MemoryBudget::tracked_with_quantum(1);
    let probed = prepare().execute(&probe).unwrap();
    let peak = probe.report().peak_reserved_bytes;
    assert_eq!(peak, (3 * std::mem::size_of::<i64>()) as u64);
    drop(probed);
    assert_eq!(probe.report().reserved_bytes, 0);

    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    assert!(matches!(prepare().execute(&short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let output = prepare().execute(&exact).unwrap();
    assert_eq!(exact.report().reserved_bytes, peak);
    assert_eq!(output.as_i64().unwrap(), [large, 3, 7]);
    assert!(!output.has_missing());
    drop(output);
    assert_eq!(exact.report().reserved_bytes, 0);
}

#[test]
fn drop_missing_admits_positions_data_and_index_together() {
    // weaken-guard: allow AR7-19 M20 excludes SharedIndex/Buffer headers; exact positions+data+index peak verified
    let large = (1i64 << 53) + 1;
    let values = Column::i64_from_options([Some(large), None, Some(7)]);
    let labels = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c"].into_iter()).unwrap())).unwrap();
    let series = Series::new(Some("x".into()), values, SharedIndex::try_new(labels).unwrap()).unwrap();

    let data_bytes = (2 * std::mem::size_of::<i64>()) as u64;
    let index_bytes = (3 * std::mem::size_of::<i64>() + 2) as u64;
    let pos_bytes = (2 * std::mem::size_of::<usize>()) as u64;
    let committed = data_bytes + index_bytes;
    let peak = committed + pos_bytes;

    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    assert!(matches!(series.drop_missing_funded(&short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let out = series.drop_missing_funded(&exact).unwrap();
    assert_eq!(exact.report().peak_reserved_bytes, peak);
    assert_eq!(exact.report().reserved_bytes, committed);
    assert_eq!(out.data().as_i64().unwrap(), [large, 7]);
    assert_eq!(out.index().label_at(0).as_str(), Some("a"));
    assert_eq!(out.index().label_at(1).as_str(), Some("c"));

    // No-missing fast path reuses backing storage on the same ledger with 0 extra bytes.
    exact.reset_peak();
    let unchanged = out.drop_missing_funded(&exact).unwrap();
    assert_eq!(exact.report().peak_reserved_bytes, committed);
    assert_eq!(exact.report().reserved_bytes, committed);
    assert!(out.index().ptr_eq(unchanged.index()));
    assert_eq!(out.data().storage_identity(), unchanged.data().storage_identity());
    drop((unchanged, out));
    assert_eq!(exact.report().reserved_bytes, 0);
}
