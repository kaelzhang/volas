use volas_core::index::SharedIndex;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout, VecLayout};
use volas_core::{
    BudgetLedgerHandle, Column, Element, Index, IndexKind, MemoryBudget, Series, StrBuffer, VolasError,
};

fn buffer_bytes<T: Element>(n: usize) -> u128 { BufferLayout::<T>::new(n).exact_bytes().unwrap() }
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u128 { Utf8BufferLayout::new(rows, payload).exact_bytes().unwrap() }
fn vec_bytes<T>(n: usize) -> u128 { VecLayout::<T>::new(n).exact_bytes().unwrap() }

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
    let peak = buffer_bytes::<i64>(3) as u64;
    assert_eq!(prepare().peak_bytes(), u128::from(peak));
    let short_h = BudgetLedgerHandle::with_cap(peak - 1);
    let mut short = short_h.open_budget();
    assert!(matches!(prepare().execute(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);
    let exact_h = BudgetLedgerHandle::with_cap(peak);
    let mut exact = exact_h.open_budget();
    let output = prepare().execute(&mut exact).unwrap();
    assert_eq!(exact_h.committed(), u128::from(peak));
    assert_eq!(output.as_i64().unwrap(), [large, 3, 7]);
    assert!(!output.has_missing());
}

#[test]
fn drop_missing_admits_positions_data_and_index_together() {
    let large = (1i64 << 53) + 1;
    let values = Column::i64_from_options([Some(large), None, Some(7)]);
    let labels = Index::new(None, IndexKind::Str(StrBuffer::try_from_slices(["a", "b", "c"].into_iter()).unwrap())).unwrap();
    let series = Series::new(Some("x".into()), values, SharedIndex::try_new(labels).unwrap()).unwrap();
    let data_bytes = buffer_bytes::<i64>(2);
    let index_bytes = utf8_buffer_bytes(2, 2);
    let committed = data_bytes + index_bytes + SharedIndex::BYTES;
    let peak = (committed + vec_bytes::<usize>(2)) as u64;
    let short_h = BudgetLedgerHandle::with_cap(peak - 1);
    let mut short = short_h.open_budget();
    assert!(matches!(series.drop_missing(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);
    let exact_h = BudgetLedgerHandle::with_cap(peak);
    let mut exact = exact_h.open_budget();
    let out = series.drop_missing(&mut exact).unwrap();
    assert_eq!(exact_h.committed(), committed);
    assert_eq!(out.data().as_i64().unwrap(), [large, 7]);
    assert_eq!(out.index().label_at(0).as_str(), Some("a"));
    assert_eq!(out.index().label_at(1).as_str(), Some("c"));
    let unchanged = out.drop_missing(&mut MemoryBudget::with_cap(0)).unwrap();
    assert!(out.index().ptr_eq(unchanged.index()));
    assert_eq!(out.data().storage_identity(), unchanged.data().storage_identity());
}
