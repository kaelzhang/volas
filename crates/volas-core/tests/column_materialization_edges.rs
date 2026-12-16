//! Exact results and storage for small edge cases in column materialization.
#[path = "support/optional_gather.rs"]
mod optional_gather;
use optional_gather::gather_positions;

#[path = "support/allocation.rs"]
mod allocation;
use volas_core::{
    Column, MaterializationPlan, MemoryBudget, StrBuffer, VolasError,
};

#[test]
fn zero_shift_prices_dense_string_offsets_and_multibyte_payload() {
    let column = Column::str(vec!["é".into()]);
    let shifted = column.shift(0).unwrap();
    assert_eq!(shifted.storage_bytes(), 2 * 8 + 2);
    assert_eq!(shifted.str_at(0), Some("é"));
}

#[test]
fn gather_with_spare_uses_the_minimum_fixed_width_capacity() {
    let column = Column::i32(vec![-7]);
    let positions = [0].into_iter();
    let kind = column.gather_buffer_kind(positions.clone(), 1, 0).unwrap();
    assert_eq!(kind.bytes(), 4 * 4);
    let (plan, slot) = MaterializationPlan::single("gathered values", 1, kind);
    let mut budget = MemoryBudget::with_cap(Some(16));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let result = column
        .gather_admitted(positions, 1, 0, &mut admitted, slot)
        .unwrap();
    admitted.finish();
    scope.commit();
    assert!(result.equals(&Column::i32(vec![-7])));
    assert_eq!(budget.committed(), 16);
}

#[test]
fn forward_fill_keeps_an_unfilled_leading_string_mask() {
    let column = Column::str_from_options([None, Some("é".into()), None]);
    // Four offsets, two copies of the two UTF-8 bytes and one validity word.
    let result = column.fill_dir(true).unwrap();
    assert_eq!(result.storage_bytes(), 4 * 8 + 4 + 8);
    assert!(!result.is_valid(0));
    assert_eq!(result.str_at(0), Some(""));
    assert_eq!(result.str_at(1), Some("é"));
    assert_eq!(result.str_at(2), Some("é"));
    assert_eq!(result.null_count(), 1);
}

#[test]
fn forward_fill_of_a_dense_column_charges_no_output_storage() {
    let column = Column::i32(vec![12]);
    let op = volas_core::ColumnOp::Unary(volas_core::UnaryOp::FillDir { forward: true });
    assert_eq!(volas_core::plan_column_op(&column, op).persistent_bytes(), 0);
    let (out, calls, bytes) = allocation::measure(|| column.fill_dir(true).unwrap());
    assert_eq!(out.storage_identity(), column.storage_identity());
    assert_eq!((calls, bytes), (0, 0));
}

#[test]
fn a_dense_optional_integer_gather_keeps_its_dtype_and_has_no_mask() {
    let source = Column::i32(vec![-7, 12]);
    let result = gather_positions(&source, &[Some(1)]).unwrap();
    assert!(result.equals(&Column::i32(vec![12])));
    assert_eq!(result.storage_bytes(), 4);
}

#[test]
fn a_string_gather_preserves_source_nulls_and_missing_positions() {
    let source = Column::str_from_options([Some("é".into()), None]);
    let result = gather_positions(&source, &[Some(1), Some(0), None]).unwrap();
    assert_eq!(result.len(), 3);
    assert!(!result.is_valid(0));
    assert_eq!(result.str_at(0), Some(""));
    assert_eq!(result.str_at(1), Some("é"));
    assert!(!result.is_valid(2));
    assert_eq!(result.str_at(2), Some(""));
    assert_eq!(result.null_count(), 2);
}

#[test]
fn a_string_gather_can_reserve_payload_spare_without_offset_spare() {
    let source = Column::str(vec!["é".into()]);
    let rows = [0].into_iter();
    let kind = source.gather_buffer_kind(rows.clone(), 0, 3).unwrap();
    assert_eq!(kind.bytes(), 2 * 8 + 2 + 3);
    let (plan, slot) = MaterializationPlan::single("gathered text", 1, kind);
    let mut budget = MemoryBudget::with_cap(Some(21));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let out = source
        .gather_admitted(rows, 0, 3, &mut admitted, slot)
        .unwrap();
    admitted.finish();
    scope.commit();
    assert_eq!(out.str_at(0), Some("é"));
    assert_eq!(budget.committed(), 21);
}

#[test]
fn a_utf8_subslice_prices_only_its_payload_and_sentinel() {
    let source = StrBuffer::from_vec(vec!["long".into(), "é".into(), "tail".into()]);
    assert_eq!(source.slice_bytes(1, 2), 2 * 8 + 2);
    assert_eq!(source.slice_bytes(1, 1), 8);
}

#[test]
fn same_dtype_casts_plan_zero_persistent_and_transient_storage() {
    for col in [
        Column::i64_from_options([None, Some(-7)]),
        Column::i32(vec![-9]),
        Column::bool(vec![true]),
    ] {
        let dtype = col.dtype();
        let op = volas_core::CastTarget::DType(dtype).action(&col).unwrap();
        assert_eq!((op.persistent_bytes(), op.transient_bytes()), (0, 0));
        let output = col.astype(volas_core::CastTarget::DType(dtype)).unwrap();
        assert_eq!(output.storage_identity(), col.storage_identity());
    }
}

#[test]
fn a_dense_optional_gather_never_builds_a_validity_mask() {
    for source in [Column::bool(vec![false, true]), Column::i64(vec![11, 13])] {
        let result = gather_positions(&source, &[Some(1)]).unwrap();
        let expected = source.slice(1, 2).unwrap();
        assert!(result.equals(&expected));
        assert_eq!(result.null_count(), 0);
        assert_eq!(result.storage_bytes(), expected.storage_bytes());
    }
}

#[test]
fn a_gather_of_nullable_rows_moves_the_validity_with_the_values() {
    let source = Column::i64_from_options([Some(7), None]);
    let out = source.take(&[1, 0]).unwrap();
    assert!(out.equals(&Column::i64_from_options([None, Some(7)])));
}

#[test]
fn optional_gather_propagates_a_refused_validity_word() {
    let cases = [
        Column::bool(vec![true]),
        Column::i64(vec![7]),
        Column::i32(vec![7]),
        Column::str(vec!["é".into()]),
    ];
    for column in cases {
        // Two slots require one bitmap word. Their value storage cannot have
        // the same eight-byte, eight-aligned layout as the word.
        let (result, fired) =
            allocation::refuse_next_layout(8, 8, || gather_positions(&column, &[None, Some(0)]));
        assert!(fired, "{}", column.dtype());
        assert_eq!(
            result.unwrap_err(),
            VolasError::Memory("cannot reserve 1 column values".into()),
        );
        assert_eq!(column.len(), 1);
        assert!(column.is_valid(0));
    }
}

#[test]
fn optional_gather_of_dense_text_keeps_its_utf8_without_a_bitmap() {
    let column = Column::str(vec!["é".into()]);
    let out = gather_positions(&column, &[Some(0)]).unwrap();
    assert_eq!(out.str_at(0), Some("é"));
    assert_eq!(out.storage_bytes(), 2 * 8 + 2);
}

#[test]
fn string_gather_returns_a_reservation_error_for_refused_payload() {
    let column = Column::str(vec!["é".into()]);
    let rows = [0].into_iter();
    let kind = column.gather_buffer_kind(rows.clone(), 0, 3).unwrap();
    let (plan, slot) = MaterializationPlan::single("gathered text", 1, kind);
    let mut budget = MemoryBudget::with_cap(Some(21));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let (result, fired) = allocation::refuse_next_layout(5, 1, || {
        column.gather_admitted(rows, 0, 3, &mut admitted, slot)
    });
    drop(admitted);
    drop(scope);
    assert!(fired);
    assert!(
        matches!(result, Err(VolasError::Memory(message)) if message == "cannot reserve 5 string bytes")
    );
    assert_eq!(column.str_at(0), Some("é"));
}

#[test]
fn validity_mask_returns_memory_error_when_allocation_is_refused() {
    let column = Column::i32(vec![1; 16]);
    for present in [false, true] {
        let (result, fired) = allocation::refuse_next_layout(
            column.len() * std::mem::size_of::<bool>(),
            std::mem::align_of::<bool>(),
            || column.validity_mask(present),
        );
        assert!(fired, "expected validity_mask({present}) allocation to hit refusal");
        assert!(matches!(result, Err(VolasError::Memory(_))));
    }
}

#[test]
fn string_reservation_reports_the_actual_offset_count() {
    let column = Column::str(vec!["é".into()]);
    let rows = [0].into_iter();
    let kind = column.gather_buffer_kind(rows.clone(), 0, 3).unwrap();
    let (plan, slot) = MaterializationPlan::single("gathered text", 1, kind);
    let mut budget = MemoryBudget::with_cap(Some(21));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let (result, fired) = allocation::refuse_next_layout(16, align_of::<i64>(), || {
        column.gather_admitted(rows, 0, 3, &mut admitted, slot)
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(message)) if message == "cannot reserve 2 string offsets"));
    drop(scope);
    assert_eq!(budget.committed(), 0);
}
