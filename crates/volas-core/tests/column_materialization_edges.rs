//! Exact results and storage for small edge cases in column materialization.
#[path = "support/optional_gather.rs"]
mod optional_gather;
use optional_gather::gather_positions;

#[path = "support/allocation.rs"]
mod allocation;
use volas_core::{
    Column, CombineOp, MemoryBudget, ReductionOptions, RowGroups, StrBuffer, VolasError,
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
    let groups = RowGroups::single(&[0], 1).unwrap();
    let fold = groups
        .plan_fold(&column, CombineOp::Keep, ReductionOptions::default(), 1, 0)
        .unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let result = fold.execute_funded(&budget).unwrap();
    assert!(result.equals(&Column::i32(vec![-7])));
    assert!(budget.report().reserved_bytes >= 16);
}

#[test]
fn forward_fill_keeps_an_unfilled_leading_string_mask() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "str").unwrap();
    let column = Column::str_from_options_funded(
        [None, Some("é"), None].into_iter(),
        &mut res,
    )
    .unwrap();
    drop(res);
    // Four offsets, two copies of the two UTF-8 bytes, and a prefix mask (no bitmap word).
    let result = column.fill_dir(true).unwrap();
    assert_eq!(result.storage_bytes(), 4 * 8 + 4);
    assert!(!result.is_valid(0));
    assert_eq!(result.str_at(0), Some(""));
    assert_eq!(result.str_at(1), Some("é"));
    assert_eq!(result.str_at(2), Some("é"));
    assert_eq!(result.null_count(), 1);
}

#[test]
fn forward_fill_of_a_dense_column_charges_no_output_storage() {
    let mut column = Column::i32(vec![12]);
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    assert!(matches!(
        column.unary_funded(volas_core::UnaryOp::FillDir { forward: true }, &zero),
        Err(VolasError::Memory(_))
    ));
    let exact = MemoryBudget::with_cap_and_quantum(4, 1);
    column.admit_on(&exact, "dense input").unwrap();
    let budgeted = column
        .unary_funded(volas_core::UnaryOp::FillDir { forward: true }, &exact)
        .unwrap();
    assert_eq!(exact.report().peak_reserved_bytes, 4);
    assert_eq!(budgeted.storage_identity(), column.storage_identity());
    let (out, calls, bytes) = allocation::measure(|| {
        column.unary_funded(volas_core::UnaryOp::FillDir { forward: true }, &exact).unwrap()
    });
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
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "str").unwrap();
    let source = Column::str_from_options_funded(
        [Some("é"), None].into_iter(),
        &mut res,
    )
    .unwrap();
    drop(res);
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
    let groups = RowGroups::single(&[0], 1).unwrap();
    let fold = groups
        .plan_fold(&source, CombineOp::Keep, ReductionOptions::default(), 0, 3)
        .unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let out = fold.execute_funded(&budget).unwrap();
    assert_eq!(out.str_at(0), Some("é"));
    assert!(budget.report().reserved_bytes >= 21);
}

#[test]
fn a_utf8_subslice_prices_only_its_payload_and_sentinel() {
    let source = StrBuffer::from_vec(vec!["long".into(), "é".into(), "tail".into()]);
    assert_eq!(source.slice_bytes(1, 2), 2 * 8 + 2);
    assert_eq!(source.slice_bytes(1, 1), 8);
}

#[test]
fn same_dtype_casts_plan_zero_persistent_and_transient_storage() {
    for mut col in [
        Column::i64_from_options([None, Some(-7)]),
        Column::i32(vec![-9]),
        Column::bool(vec![true]),
    ] {
        let dtype = col.dtype();
        let budget = MemoryBudget::tracked_with_quantum(1);
        col.admit_on(&budget, "pre-admit").unwrap();
        budget.reset_peak();
        let before = budget.report().reserved_bytes;
        let output = col
            .astype_funded(volas_core::CastTarget::DType(dtype), &budget)
            .unwrap();
        assert_eq!(budget.report().reserved_bytes, before);
        assert_eq!(budget.report().peak_reserved_bytes, before);
        assert_eq!(output.storage_identity(), col.storage_identity());
    }
}

#[test]
fn a_dense_optional_gather_never_builds_a_validity_mask() {
    for source in [Column::bool(vec![false, true]), Column::i64(vec![11, 13])] {
        let result = gather_positions(&source, &[Some(1)]).unwrap();
        let expected = source
            .slice_in_ar7_budget(1, 2, &MemoryBudget::tracked())
            .unwrap();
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
        // Two slots with a trailing missing cell require one packed bitmap word.
        // Their value storage cannot have the same eight-byte, eight-aligned layout as the word.
        let (result, fired) =
            allocation::refuse_next_layout(8, 8, || gather_positions(&column, &[Some(0), None]));
        assert!(fired, "{}", column.dtype());
        assert!(matches!(result, Err(VolasError::Memory(_))), "{}", column.dtype());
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
    let groups = RowGroups::single(&[0], 1).unwrap();
    let fold = groups
        .plan_fold(&column, CombineOp::Keep, ReductionOptions::default(), 0, 3)
        .unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let (result, fired) = allocation::refuse_next_layout(5, 1, || fold.execute_funded(&budget));
    assert!(fired);
    assert!(
        matches!(result, Err(VolasError::Memory(message)) if message.message == "cannot reserve 5 string bytes")
    );
    assert_eq!(budget.report().reserved_bytes, 0);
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
    let groups = RowGroups::single(&[0], 1).unwrap();
    let fold = groups
        .plan_fold(&column, CombineOp::Keep, ReductionOptions::default(), 0, 3)
        .unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let (result, fired) = allocation::refuse_next_layout(16, align_of::<i64>(), || {
        fold.execute_funded(&budget)
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(message)) if message.message == "cannot reserve 2 string offsets"));
    assert_eq!(budget.report().reserved_bytes, 0);
}
