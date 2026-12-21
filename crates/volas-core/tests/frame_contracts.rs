use volas_core::datetime::{epoch_value_to_ns, TimeUnit, NAT};
use volas_core::materialization::{BudgetLedgerHandle, MemoryBudget};
use volas_core::missing::{joint_cell_fact, CellFact, JointCellFact};
use volas_core::{
    CastTarget, CellWrite, Column, DType, DataFrame, Index, IndexKind, MembershipInput,
    MembershipValue, Scalar, Tz, VolasError,
};

#[test]
fn replacing_a_dtype_binds_the_next_write_to_the_new_column() {
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let original = frame.try_clone().unwrap();
    let mut budget = MemoryBudget::tracked();
    frame.set_column_in_budget("x", Column::i32(vec![1, 2]), &mut budget).unwrap();
    let writes = [CellWrite { col: 0, rows: vec![1], values: Column::i64(vec![9]) }];
    frame.stage_cell_writes(&writes, &mut budget).unwrap().land();
    assert_eq!(frame.columns()[0], Column::i32(vec![1, 9]));
    assert_eq!(original.columns()[0], Column::f64(vec![1.0, 2.0]));
}

#[test]
fn explicit_and_lossless_casts_share_exact_numeric_and_missing_facts() {
    let source = Column::f64_with(vec![0.0, f64::NAN, 1.25], volas_core::Validity::from_valid_iter(3, [false, true, true]).unwrap()).unwrap();
    let mut budget = MemoryBudget::tracked();
    let explicit = source.astype_in_budget(CastTarget::DType(DType::F32), &mut budget).unwrap();
    let lossless = source.convert_lossless(DType::F32, &mut budget).unwrap();
    assert!(explicit.equals(&lossless));
    assert_eq!(explicit.cell_fact(0).unwrap(), CellFact::Na);
    assert_eq!(explicit.cell_fact(1).unwrap(), CellFact::Nan);
    assert!(matches!(source.convert_lossless(DType::I32, &mut budget), Err(VolasError::InvalidCastValue(_))));
    assert!(matches!(source.convert_lossless(DType::Bool, &mut budget), Err(VolasError::DType(_))));
    assert_eq!(Column::i64(vec![2]).astype_in_budget(CastTarget::DType(DType::Bool), &mut budget).unwrap(),
        Column::bool(vec![true]));
    for dtype in DType::ALL {
        assert_eq!(DType::from_name(dtype.name()), Some(dtype));
    }
    assert_eq!(joint_cell_fact([CellFact::NegativeInfinity, CellFact::PositiveInfinity]), JointCellFact::MixedInfinity);
    assert_eq!(joint_cell_fact([CellFact::PositiveInfinity, CellFact::Nan, CellFact::Na]), JointCellFact::Na);
}

#[test]
fn a_failing_late_write_preserves_the_frame_its_view_and_its_budget() {
    let mut frame = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::i32(vec![1, 2])],
        None,
    ).unwrap();
    let view = frame.try_clone().unwrap();
    let budget_h = BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    let mut scope = budget.scope();
    frame.admit_storage_in(&mut scope).unwrap();
    scope.commit();
    let before = budget_h.committed();
    let writes = [
        CellWrite { col: 0, rows: vec![0], values: Column::i64(vec![3]) },
        CellWrite { col: 1, rows: vec![1], values: Column::f64(vec![2.5]) },
    ];
    assert!(matches!(frame.stage_cell_writes(&writes, &mut budget), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(budget_h.committed(), before);
    assert!(frame.equals(&view));
    assert_eq!(view.columns()[0], Column::f64(vec![1.0, 2.0]));
}

#[test]
fn membership_never_matches_a_rounded_candidate() {
    let mut budget = MemoryBudget::tracked();
    let source = Column::f32(vec![(1 << 24) as f32, ((1 << 24) + 2) as f32]);
    let probes = [MembershipValue::Scalar(Scalar::I64((1 << 24) + 1)),
        MembershipValue::Scalar(Scalar::I64((1 << 24) + 2))];
    let mask = source.isin_many(&[MembershipInput::Values(&probes)], &mut budget).unwrap();
    assert_eq!(mask, Column::bool(vec![false, true]));

    let source = Column::f64(vec![(1u64 << 53) as f64, (1u64 << 63) as f64, (1u128 << 80) as f64]);
    let magnitude = (1u128 << 80).to_le_bytes();
    let probes = [MembershipValue::U64((1 << 53) + 1),
        MembershipValue::Integer { negative: false, magnitude_le: &magnitude }];
    let mask = source.isin_many(&[MembershipInput::Values(&probes)], &mut budget).unwrap();
    assert_eq!(mask, Column::bool(vec![false, false, true]));
    let probes = [MembershipValue::U64(1 << 63)];
    assert_eq!(source.isin_many(&[MembershipInput::Values(&probes)], &mut budget).unwrap(),
        Column::bool(vec![false, true, false]));
    let inexact_u64 = [MembershipValue::U64((1 << 63) + 1)];
    assert!(matches!(
        source.isin_many(&[MembershipInput::Values(&inexact_u64)], &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    let inexact_wide = ((1u128 << 80) + 1).to_le_bytes();
    let inexact_int = [MembershipValue::Integer { negative: true, magnitude_le: &inexact_wide }];
    assert!(matches!(
        source.isin_many(&[MembershipInput::Values(&inexact_int)], &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    let huge = [1u8; 129];
    let huge_int = [MembershipValue::Integer { negative: false, magnitude_le: &huge }];
    assert!(matches!(
        source.isin_many(&[MembershipInput::Values(&huge_int)], &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));

    let dt = Column::datetime(vec![0]).unwrap();
    let sub_ns = [MembershipValue::Text("1970-01-01T00:00:00.0000000005")];
    assert_eq!(
        dt.isin_many(&[MembershipInput::Values(&sub_ns)], &mut budget).unwrap(),
        Column::bool(vec![false])
    );
}

#[test]
fn later_nat_precedes_earlier_duplicate_and_order_diagnostics() {
    let budget_h = BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    for labels in [[2, 2, NAT], [2, 1, NAT]] {
        let error = Index::new_in_budget(None, IndexKind::Datetime(labels.to_vec().into(), Tz::Utc), &mut budget).unwrap_err();
        assert!(matches!(error, VolasError::Value(message) if message.contains("without NaT")));
        assert_eq!(budget_h.committed(), 0);
    }
}

#[test]
fn extreme_fixed_epoch_returns_overflow_before_range_validation() {
    let unit = TimeUnit::Fixed((u128::MAX / 1_000_000_000) * 1_000_000_000);
    assert!(matches!(epoch_value_to_ns(i64::MAX, unit), Err(VolasError::Overflow(_))));
    assert!(matches!(epoch_value_to_ns(i64::MIN, unit), Err(VolasError::Overflow(_))));
    assert_eq!(epoch_value_to_ns(0, unit).unwrap(), 0);
}

#[test]
fn records_round_trip_float_bits_validity_text_and_label_kinds() {
    let f64_cells = Column::f64_with(vec![f64::from_bits(0x7ff8_0000_0000_0042), 0.0, -0.0], volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
    let source = DataFrame::new(
        vec!["floats".into(), "text".into()],
        vec![f64_cells, Column::str_from_options_in_budget([Some("β".into()), Some("".into()), None], &mut MemoryBudget::tracked()).unwrap()],
        Some(Index::integer_range(Some("step".into()), 9, -2, 3).unwrap()),
    ).unwrap();
    let mut budget = MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("test record");
    let mut bytes = workspace.vec(0).unwrap();
    source.encode_record(&mut bytes, &mut workspace).unwrap();
    let mut decode_budget = MemoryBudget::tracked();
    let recovered = DataFrame::decode_record(bytes.as_slice(), &mut decode_budget).unwrap();
    assert!(source.equals(&recovered));
    assert_eq!(recovered.index().range_parameters(), Some((9, -2, 3)));
    assert_eq!(recovered.columns()[0].get_f64(0).to_bits(), 0x7ff8_0000_0000_0042);
    assert_eq!(recovered.columns()[0].get_f64(2).to_bits(), (-0.0f64).to_bits());
    assert_eq!(recovered.columns()[0].cell_fact(1).unwrap(), CellFact::Na);

    let empty = DataFrame::from_columns(vec![], vec![], 13).unwrap();
    let empty_out = DataFrame::from_columns(vec![], vec![], 0).unwrap();
    for frame in [empty, empty_out] {
        let mut bytes = workspace.vec(0).unwrap();
        frame.encode_record(&mut bytes, &mut workspace).unwrap();
        let out = DataFrame::decode_record(bytes.as_slice(), &mut decode_budget).unwrap();
        assert!(frame.equals(&out));
        assert_eq!(out.height(), frame.height());
    }
    drop(workspace);
    scope.commit();
}

#[test]
fn truncated_trailing_and_invalid_text_records_rollback() {
    let mut budget = MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("test record");
    let mut record = workspace.vec(0).unwrap();
    let source = Column::str(vec!["last".into()]);
    source.encode_record(&mut record, &mut workspace).unwrap();
    let decode_h = BudgetLedgerHandle::tracked();
    let mut decode_budget = decode_h.open_budget();
    assert!(Column::decode_record(record.as_slice(), &mut decode_budget).unwrap().equals(&source));
    let mut bad_text = record.as_slice().to_vec();
    *bad_text.last_mut().unwrap() = 0xff;
    for bytes in [&bad_text[..], &record.as_slice()[..record.len() - 1]] {
        assert!(Column::decode_record(bytes, &mut decode_budget).is_err());
        assert_eq!(decode_h.committed(), 0);
    }

    let frame = DataFrame::from_columns(vec![], vec![], 3).unwrap();
    let mut record = workspace.vec(0).unwrap();
    frame.encode_record(&mut record, &mut workspace).unwrap();
    record.try_push(1, &mut workspace).unwrap();
    drop(workspace);
    scope.commit();
    assert!(DataFrame::decode_record(record.as_slice(), &mut decode_budget).is_err());
    assert_eq!(decode_h.committed(), 0);
}
