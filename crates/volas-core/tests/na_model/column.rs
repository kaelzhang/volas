use super::{mask, scalars};
use volas_core::column::selection::{Keep, Selection};
use volas_core::{
    arith_f64, compare_numeric, kleene, neg_numeric, ArithOp, BinOp, BoolOp, CastTarget, CellKey,
    CmpOp, Column, ColumnView, DType, DatetimeParseErrors, FloatNaNMode, MemoryBudget, Operand,
    Placement, RankMethod, ReductionOptions, Replacement, Scalar, SortOptions, Tz, Validity,
    VolasError,
};

#[test]
fn test_dense_f32_valid_nan() {
    let nan = f32::from_bits(0x7fc0_1234);
    let column = Column::f32(vec![nan, -0.0]);
    let ColumnView::F32(values, validity) = column.view() else { panic!("expected F32") };
    assert!(validity.bitmap().is_none());
    assert_eq!(values[0].to_bits(), nan.to_bits());
    assert_eq!(values[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(column.count(), 2);
    assert_eq!(column.nan_count(), 1);
    let picked = column.take(&[0]).unwrap();
    let ColumnView::F32(values, _) = picked.view() else { panic!("expected F32") };
    assert_eq!(values[0].to_bits(), nan.to_bits());
}

#[test]
fn datetime_missing_is_typed_and_epoch_validation_respects_the_mask() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "na").unwrap();
    let missing = Column::na_of_funded(DType::Datetime, 2, &mut res).unwrap();
    assert_eq!(missing.dtype(), DType::Datetime);
    assert_eq!(missing.null_count(), 2);
    assert!(missing.validity().bitmap().is_some());
    assert!(matches!(Column::datetime(vec![i64::MIN]), Err(VolasError::Overflow(_))));
    let masked = Column::datetime_with(vec![i64::MIN, 42], mask(&[false, true])).unwrap();
    assert_eq!(masked.arg_extreme_with_options(true, ReductionOptions::default()).unwrap(), Some(1));
    assert!(volas_core::Index::from_column(&masked).is_err());
}

#[test]
fn slice_gather_and_cow_preserve_float_validity_across_word_boundary() {
    let mut source = Column::f64_with(
        (0..130).map(|i| i as f64).collect(),
        Validity::from_valid_iter(130, (0..130).map(|i| i != 64 && i != 129)).unwrap(),
    ).unwrap();
    let snapshot = source.clone();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let sliced = snapshot.slice_in_budget(63, 130, &budget).unwrap();
    assert_eq!(sliced.null_count(), 2);
    source.scatter_funded(&[64, 65], &Column::f64_with(vec![99.0, f64::INFINITY], mask(&[true, false])).unwrap(), &budget).unwrap();
    assert_eq!(scalars(&source.take(&[63, 64, 65]).unwrap()),
        [Scalar::F64(63.0), Scalar::F64(99.0), Scalar::NA(DType::F64)]);
    assert_eq!(scalars(&sliced.take(&[0, 1, 2, 66]).unwrap()),
        [Scalar::F64(63.0), Scalar::NA(DType::F64), Scalar::F64(65.0), Scalar::NA(DType::F64)]);
    assert!(!source.valid_float_facts().has_infinity);
}

#[test]
fn hidden_payload_cannot_poison_facts_or_trigger_conversion() {
    let source = Column::f64_with(vec![f64::NAN, f64::INFINITY, 9.0], mask(&[false, false, true])).unwrap();
    assert!(!source.valid_float_facts().has_nan);
    assert!(!source.valid_float_facts().has_infinity);
    let cast = source.astype(CastTarget::DType(DType::I64)).unwrap();
    assert_eq!(scalars(&cast), [Scalar::NA(DType::I64), Scalar::NA(DType::I64), Scalar::I64(9)]);
    let ordinary = Column::f64(vec![f64::NAN, f64::INFINITY]);
    assert!(ordinary.valid_float_facts().has_nan);
    assert!(ordinary.valid_float_facts().has_infinity);
    let masked = ordinary.with_missing_mask(&[true, false]).unwrap();
    assert!(!masked.valid_float_facts().has_nan);
    assert!(masked.valid_float_facts().has_infinity);
}

#[test]
fn nullable_float_facts_stay_known_during_append_and_follow_mask_writes() {
    use volas_core::missing::InputFact;

    let holes = mask(&[true, false]);
    let mut live = Column::f64_with(vec![1.0, f64::NAN], holes.clone()).unwrap();
    let hidden_infinity = Column::f64_with(vec![2.0, f64::INFINITY], holes).unwrap();
    assert!(!live.has_nan());
    assert_eq!(live.input_fact_with_floor(), InputFact::WithinBand);
    let budget = MemoryBudget::tracked_with_quantum(1);
    for _ in 0..34 {
        live.append_funded(&hidden_infinity, &budget).unwrap();
        assert_eq!(live.known_has_nan(), Some(false));
        assert_eq!(live.known_input_fact(), Some(InputFact::Bounded));
        assert!(!live.valid_float_facts().has_infinity);
    }
    let snapshot = live.clone();
    live.append_funded(&Column::f64(vec![f64::MIN_POSITIVE, f64::NEG_INFINITY, f64::NAN]), &budget).unwrap();
    assert_eq!(live.known_input_fact(), Some(InputFact::NonFinite));
    assert!(live.has_nan() && live.valid_float_facts().has_infinity);
    assert_eq!(snapshot.known_input_fact(), Some(InputFact::Bounded));
    assert!(!snapshot.valid_float_facts().has_infinity);

    live.set_last_na().unwrap();
    assert!(!live.has_nan() && live.valid_float_facts().has_infinity);
    let finite = live.slice_in_budget(snapshot.len(), snapshot.len() + 1, &budget).unwrap();
    assert_eq!(finite.input_fact_with_floor(), InputFact::Bounded);

    let masked = Column::f32_with(vec![f32::NAN, f32::INFINITY], mask(&[false, true])).unwrap();
    assert!(!masked.has_nan() && masked.valid_float_facts().has_infinity);
    assert_eq!(masked.known_input_fact(), Some(InputFact::NonFinite));
}

#[test]
fn masked_arithmetic_checks_only_valid_pairs_in_both_operand_orders() {
    let lhs = Column::i64(vec![i64::MAX, 5]);
    let rhs = Column::f64_with(vec![f64::INFINITY, 2.0], mask(&[false, true])).unwrap();
    for (op, value) in [
        (ArithOp::Bin(BinOp::Add), 7.0), (ArithOp::Div, 2.5), (ArithOp::FloorDiv, 2.0),
    ] {
        let budget = MemoryBudget::tracked_with_quantum(1);
        let out = lhs.arith_funded(Operand::Column(&rhs), op, &budget).unwrap();
        assert_eq!(scalars(&out), [Scalar::NA(DType::F64), Scalar::F64(value)]);
    }
    let divisor = Column::i32_with(vec![0, -3], mask(&[false, true])).unwrap();
    let dividend = Column::i32(vec![i32::MIN, 7]);
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert_eq!(scalars(&dividend.arith_funded((&divisor).into(), ArithOp::FloorDiv, &budget).unwrap()), [Scalar::NA(DType::I32), Scalar::I32(-3)]);
    let negative_one = Column::i32(vec![-1]);
    let reflected = Operand::Cell { cell: &negative_one, reflected: true };
    assert_eq!(scalars(&divisor.arith_funded(reflected, ArithOp::FloorDiv, &budget).unwrap()), [Scalar::NA(DType::I32), Scalar::I32(0)]);
}

#[test]
fn scalar_f64_arithmetic_matches_promoted_columns() {
    let cases = [
        (ArithOp::Bin(BinOp::Add), Scalar::Bool(true), Scalar::Bool(true), 1.0, 1.0, 2.0),
        (ArithOp::Bin(BinOp::Sub), Scalar::Bool(false), Scalar::Bool(true), 0.0, 1.0, -1.0),
        (ArithOp::Bin(BinOp::Mul), Scalar::F32(-1.5), Scalar::I32(2), -1.5, 2.0, -3.0),
        (ArithOp::Div, Scalar::I64(1), Scalar::F64(-0.0), 1.0, -0.0, f64::NEG_INFINITY),
        (ArithOp::FloorDiv, Scalar::I32(1), Scalar::F64(0.1), 1.0, 0.1, 9.0),
    ];
    for (op, lhs, rhs, x, y, expected) in cases {
        let column = Column::f64(vec![x])
            .arith_funded((&Column::f64(vec![y])).into(), op, &MemoryBudget::tracked())
            .unwrap();
        assert_eq!(arith_f64(lhs, rhs, op).unwrap(), Scalar::F64(expected));
        assert_eq!(column.numeric_scalar_at(0).unwrap(), Scalar::F64(expected));
    }
    assert!(matches!(
        arith_f64(Scalar::F64(0.0), Scalar::F64(0.0), ArithOp::Div),
        Ok(Scalar::F64(value)) if value.is_nan()
    ));
    assert!(matches!(
        arith_f64(Scalar::F32(f32::NAN), Scalar::I32(1), ArithOp::Bin(BinOp::Add)),
        Ok(Scalar::F64(value)) if value.is_nan()
    ));
}

#[test]
fn scalar_f64_arithmetic_checks_precision_only_for_present_pairs() {
    let limit = 1_i64 << 53;
    let zero = Scalar::F64(0.0);
    let missing = Scalar::NA(DType::Bool);
    let op = ArithOp::Bin(BinOp::Add);
    for value in [limit, -limit] {
        assert_eq!(arith_f64(Scalar::I64(value), zero, op).unwrap(), Scalar::F64(value as f64));
    }
    for value in [limit + 1, -limit - 1] {
        let integer = Scalar::I64(value);
        let column_error = Column::i64(vec![value])
            .arith_funded((&Column::f64(vec![0.0])).into(), op, &MemoryBudget::tracked())
            .unwrap_err();
        assert!(matches!(column_error, VolasError::PrecisionLoss(_)));
        assert_eq!(arith_f64(integer, zero, op).unwrap_err(), column_error);
        assert_eq!(arith_f64(zero, integer, op).unwrap_err(), column_error);
        assert_eq!(arith_f64(integer, missing, op).unwrap(), Scalar::NA(DType::F64));
        assert_eq!(arith_f64(missing, integer, op).unwrap(), Scalar::NA(DType::F64));
    }
    assert!(matches!(arith_f64(missing, Scalar::NA(DType::Utf8), op), Err(VolasError::DType(_))));
}

#[test]
fn scalar_negation_preserves_numeric_width_and_checked_overflow() {
    for (value, column) in [
        (Scalar::I32(i32::MIN), Column::i32(vec![i32::MIN])),
        (Scalar::I64(i64::MIN), Column::i64(vec![i64::MIN])),
    ] {
        let column_error = column.neg().unwrap_err();
        assert!(matches!(column_error, VolasError::Overflow(_)));
        assert_eq!(neg_numeric(value).unwrap_err(), column_error);
    }
    for (value, expected) in [
        (Scalar::I32(4), Scalar::I32(-4)),
        (Scalar::I64(i64::MAX), Scalar::I64(-i64::MAX)),
        (Scalar::F32(1.0), Scalar::F32(-1.0)),
        (Scalar::F64(f64::INFINITY), Scalar::F64(f64::NEG_INFINITY)),
        (Scalar::Bool(true), Scalar::I64(-1)),
        (Scalar::NA(DType::Bool), Scalar::NA(DType::I64)),
    ] {
        assert_eq!(neg_numeric(value).unwrap(), expected);
    }
    for dtype in [DType::I32, DType::I64, DType::F32, DType::F64] {
        assert_eq!(neg_numeric(Scalar::NA(dtype)).unwrap(), Scalar::NA(dtype));
    }
    assert!(matches!(neg_numeric(Scalar::F64(0.0)), Ok(Scalar::F64(value)) if value.to_bits() == (-0.0_f64).to_bits()));
    assert!(matches!(neg_numeric(Scalar::F32(f32::NAN)), Ok(Scalar::F32(value)) if value.is_nan()));
    assert!(matches!(neg_numeric(Scalar::NA(DType::Datetime)), Err(VolasError::DType(_))));
}

#[test]
fn comparison_budget_includes_the_bitmap_when_it_must_be_built() {
    // weaken-guard: allow AR7-19 M20 excludes buffer headers; exact 65B bool output + 16B bitmap verified
    let val_bytes = (65usize.div_ceil(64) * std::mem::size_of::<u64>()) as u64;
    let bool_bytes = 65u64;
    let rhs = Column::f64(vec![0.0]);

    let short = MemoryBudget::with_cap_and_quantum(val_bytes + bool_bytes - 1, 1);
    let mut short_res = short.try_reserve(0, "validity").unwrap();
    let short_val = Validity::try_from_flags_funded((0..65).map(|i| i != 64), &mut short_res).unwrap();
    drop(short_res);
    let short_src = Column::f64_with(vec![0.0; 65], short_val).unwrap();
    assert!(matches!(
        short_src.compare_funded(Operand::Cell { cell: &rhs, reflected: false }, CmpOp::Eq, &short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, val_bytes);
    assert!(short.report().refusal_count >= 1);
    drop(short_src);
    assert_eq!(short.report().reserved_bytes, 0);

    let shared = MemoryBudget::with_cap_and_quantum(val_bytes + bool_bytes, 1);
    let mut shared_res = shared.try_reserve(0, "validity").unwrap();
    let shared_val = Validity::try_from_flags_funded((0..65).map(|i| i != 64), &mut shared_res).unwrap();
    drop(shared_res);
    let source = Column::f64_with(vec![0.0; 65], shared_val).unwrap();
    let result = source.compare_funded(Operand::Cell { cell: &rhs, reflected: false }, CmpOp::Eq, &shared).unwrap();
    assert_eq!(result.validity_mask(true).unwrap(), source.validity_mask(true).unwrap());
    assert_eq!(shared.report().reserved_bytes, val_bytes + bool_bytes);
    drop(result);
    assert_eq!(shared.report().reserved_bytes, val_bytes);

    let rhs_nullable = Column::f64_with(vec![0.0; 65], Validity::from_valid_iter(65, (0..65).map(|i| i != 0)).unwrap()).unwrap();
    let result = source.compare_funded((&rhs_nullable).into(), CmpOp::Eq, &shared);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(shared.report().reserved_bytes, val_bytes);
    assert!(shared.report().refusal_count >= 1);
    drop(source);
    assert_eq!(shared.report().reserved_bytes, 0);
}

#[test]
fn missing_scalar_short_circuits_promotion_in_both_directions() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "na").unwrap();
    let missing = Column::na_of_funded(DType::F64, 1, &mut res).unwrap();
    for source in [Column::i64(vec![i64::MAX]), Column::i32(vec![7]), Column::f32(vec![7.0])] {
        for reflected in [false, true] {
            for op in [ArithOp::Div, ArithOp::FloorDiv, ArithOp::Bin(BinOp::Add)] {
                let out = source.arith_funded(Operand::Cell { cell: &missing, reflected }, op, &budget).unwrap();
                assert_eq!(out.dtype(), DType::F64);
                assert_eq!(scalars(&out), [Scalar::NA(DType::F64)]);
            }
        }
    }
    let zero = Column::f64(vec![0.0]);
    let quotient = zero.arith_funded((&zero).into(), ArithOp::Div, &budget).unwrap();
    assert!(quotient.is_valid(0));
    assert!(quotient.as_f64().unwrap()[0].is_nan());
}

#[test]
fn comparisons_distinguish_unordered_values_from_absent_pairs() {
    let left = Column::f64_with(vec![f64::NAN, 0.0], mask(&[true, false])).unwrap();
    let right = Column::f64(vec![0.0, f64::NAN]);
    for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge] {
        assert_eq!(scalars(&left.compare_funded((&right).into(), op, &MemoryBudget::tracked()).unwrap()),
            [Scalar::Bool(op == CmpOp::Ne), Scalar::NA(DType::Bool)]);
    }
    assert_eq!(compare_numeric(Scalar::I64(9_007_199_254_740_993), Scalar::F64(9_007_199_254_740_992.0), CmpOp::Gt).unwrap(), Some(true));
    assert_eq!(compare_numeric(Scalar::NA(DType::I64), Scalar::F64(f64::NAN), CmpOp::Ne).unwrap(), None);
}

#[test]
fn kleene_and_selection_observe_only_selected_cells() {
    let condition = Column::bool_from_options([Some(false), None, Some(true)]);
    let rhs = Column::bool_from_options([None, Some(true), None]);
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert_eq!(scalars(&condition.logical_funded((&rhs).into(), BoolOp::And, &budget).unwrap()),
        [Scalar::Bool(false), Scalar::NA(DType::Bool), Scalar::NA(DType::Bool)]);
    assert_eq!(kleene(None, Some(true), BoolOp::Or), Some(true));
    assert!(condition.logical_funded((&Column::i64(vec![1; 3])).into(), BoolOp::And, &budget).is_err());
    let mut pos_res = budget.try_reserve(0, "true pos").unwrap();
    assert_eq!(condition.true_positions_funded(&mut pos_res).unwrap(), [2]);
    drop(pos_res);

    let source = Column::bool(vec![false, false, true]);
    let keep = Keep::Condition { values: &condition, keep_on_true: true };
    // Bool column rejects aligned numeric replacements (including 0/1) with DTypeError.
    assert!(matches!(
        Selection::new(&source, keep, Replacement::Aligned(&Column::i32(vec![1, 2, 2]))),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        Selection::new(&source, keep, Replacement::Aligned(&Column::i32(vec![1, 0, 1]))),
        Err(VolasError::DType(_))
    ));
    let bool_replacement = Column::bool(vec![true, false, false]);
    let out = Selection::new(&source, keep, Replacement::Aligned(&bool_replacement)).unwrap().execute(&budget).unwrap();
    assert_eq!(scalars(&out), [Scalar::Bool(true), Scalar::NA(DType::Bool), Scalar::Bool(true)]);
    // Selection still observes only replaced cells when converting numeric values.
    let int_source = Column::i32(vec![0, 0, 1]);
    let float_replacement = Column::f64(vec![1.0, 2.5, 2.5]);
    let out = Selection::new(&int_source, keep, Replacement::Aligned(&float_replacement)).unwrap().execute(&budget).unwrap();
    assert_eq!(scalars(&out), [Scalar::F64(1.0), Scalar::NA(DType::F64), Scalar::F64(1.0)]);
}

#[test]
fn diff_xors_booleans_and_only_integral_native_epochs_cast() {
    let flags = Column::bool_from_options([Some(true), Some(false), None]);
    assert_eq!(scalars(&flags.diff(1).unwrap()), [Scalar::NA(DType::Bool), Scalar::Bool(true), Scalar::NA(DType::Bool)]);
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds };
    assert!(matches!(Column::f64(vec![1.5]).astype(target), Err(VolasError::DType(_))));
    assert!(matches!(target.check(DType::F64), Err(VolasError::DType(_))));
    let exact = 9_007_199_254_740_993;
    let before = Column::i64_with(vec![exact, i64::MIN], mask(&[true, false])).unwrap();
    let dt = before.astype(target).unwrap();
    assert_eq!(dt.dtype(), DType::Datetime);
    assert_eq!(dt.as_datetime().unwrap()[0], exact);
    assert_eq!(dt.validity_mask(true).unwrap(), [true, false]);
}

#[test]
fn datetime_ingest_applies_parse_policy_per_text_cell() {
    let src_budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = src_budget.try_reserve(0, "str").unwrap();
    let source = Column::str_from_options_funded(
        [Some("1970/01/02"), Some("bad date"), None, Some("NaT"), Some(" "), Some("1970/01/03")]
            .into_iter(),
        &mut res,
    ).unwrap();
    let target = |errors| CastTarget::Ingest {
        unit: volas_core::datetime::EpochUnit::Nanoseconds, format: Some("%Y/%m/%d"), tz: &Tz::Utc, errors, nan_to_na: FloatNaNMode::Preserve,
    };
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert!(matches!(source.astype_funded(target(DatetimeParseErrors::Raise), &budget), Err(VolasError::Value(_))));
    assert_eq!(budget.report().reserved_bytes, 0);

    let parsed = source.astype_funded(target(DatetimeParseErrors::Coerce), &budget).unwrap();
    assert_eq!(parsed.dtype(), DType::Datetime);
    assert_eq!(parsed.validity_mask(true).unwrap(), [true, false, false, false, false, true]);
    assert_eq!(parsed.as_datetime().unwrap()[0], 86_400_000_000_000);
    assert_eq!(parsed.as_datetime().unwrap()[5], 172_800_000_000_000);
    assert_eq!(source.str_at(1), Some("bad date"));
    assert!(source.is_valid(1));
}

#[test]
fn datetime_ingest_prices_new_bitmap_and_keeps_dtype_and_range_errors() {
    use DatetimeParseErrors::{Coerce, Raise};
    use FloatNaNMode::{AsNA, Preserve};

    let target = |errors, nan_to_na| CastTarget::Ingest { unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc, errors, nan_to_na };
    for source in [Column::f32(vec![1.5, f32::NAN]), Column::f64(vec![1.5, f64::NAN])] {
        let rows = source.len();
        let values_bytes = (rows * size_of::<i64>()) as u64;
        let bitmap_bytes = (rows.div_ceil(64) * size_of::<u64>()) as u64;
        let budget = MemoryBudget::tracked_with_quantum(1);
        assert!(matches!(source.astype_funded(target(Raise, Preserve), &budget), Err(VolasError::InvalidCastValue(_))));
        assert_eq!(budget.report().reserved_bytes, 0);

        for cast in [target(Coerce, Preserve), target(Raise, AsNA)] {
            let peak = values_bytes + bitmap_bytes;
            let tight = MemoryBudget::with_cap_and_quantum(values_bytes, 1);
            assert!(matches!(source.astype_funded(cast, &tight), Err(VolasError::Memory(_))));
            assert_eq!(tight.report().reserved_bytes, 0);
            assert!(tight.report().refusal_count >= 1);
            let one_short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
            assert!(matches!(source.astype_funded(cast, &one_short), Err(VolasError::Memory(_))));
            assert_eq!(one_short.report().reserved_bytes, 0);
            assert!(one_short.report().refusal_count >= 1);
            let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
            let parsed = source.astype_funded(cast, &exact).unwrap();
            assert_eq!(exact.report().peak_reserved_bytes, peak);
            assert_eq!(exact.report().reserved_bytes, peak);
            assert_eq!(parsed.validity_mask(true).unwrap(), [true, false]);
            assert_eq!(parsed.as_datetime().unwrap()[0], 1_500_000_000);
            assert!(source.is_valid(1));
        }
    }

    let cast = target(Coerce, Preserve);
    let hidden = Column::f64_with(vec![f64::MAX, 1.0], mask(&[false, true])).unwrap();
    assert_eq!(hidden.astype(target(Raise, Preserve)).unwrap().validity_mask(true).unwrap(), [false, true]);
    assert!(matches!(Column::f64(vec![1.0, f64::MAX]).astype(cast), Err(VolasError::Overflow(_))));
    assert!(matches!(Column::bool(vec![true]).astype(cast), Err(VolasError::DType(_))));
    assert!(matches!(volas_core::datetime::EpochUnit::parse("days"), Err(VolasError::Value(message))
        if message.contains("unknown epoch unit")));
}

#[test]
fn import_nan_mode_only_masks_nan_when_requested() {
    assert!(FloatNaNMode::AsNA.is_na(f32::NAN));
    assert!(FloatNaNMode::AsNA.is_na(f64::from_bits(0xfff8_0000_0000_1234)));
    assert!(!FloatNaNMode::Preserve.is_na(f64::NAN));
    for value in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!FloatNaNMode::AsNA.is_na(value));
        assert!(!FloatNaNMode::Preserve.is_na(value));
    }
}

#[test]
fn keys_normalize_nan_and_zero_independently_of_na() {
    let first_nan = f64::from_bits(0x7ff8_0000_0000_1111);
    let second_nan = f64::from_bits(0xfff8_0000_0000_2222);
    let source = Column::f64_with(vec![first_nan, second_nan, -0.0, 0.0, 1.0], mask(&[true, true, true, true, false])).unwrap();
    assert_eq!(source.cell_key(0), source.cell_key(1));
    assert_eq!(source.cell_key(2), Some(CellKey::Float(0)));
    assert_eq!(source.cell_key(4), None);
    let budget = MemoryBudget::tracked_with_quantum(1);
    let unique_idx = source.unique_indices_funded(&budget).unwrap();
    assert_eq!(unique_idx, [0, 2, 4]);
    let (vc_vals, vc_counts) = source.value_counts_funded(false, false, false, &budget).unwrap();
    assert_eq!(vc_counts.as_i64().unwrap(), &[2, 2, 1]);
    assert_eq!(vc_vals.validity_mask(true).unwrap(), [true, true, false]);
    let unique = source.take(&unique_idx).unwrap();
    assert_eq!(unique.as_f64().unwrap()[0].to_bits(), first_nan.to_bits());
    assert_eq!(unique.as_f64().unwrap()[1].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn membership_matches_exact_numeric_values_and_preserves_na_and_nan() {
    use volas_core::{MembershipInput, MembershipValue};
    let budget = MemoryBudget::tracked_with_quantum(1);
    let wide = Column::f64_with(
        vec![-0.0, 1.0, f64::from_bits(0xfff8_0000_0000_1234), 1.0],
        mask(&[true, true, true, false]),
    ).unwrap();
    let flags = Column::bool(vec![false, true]);
    let small = Column::i32(vec![0, 1]);
    let narrow = Column::f32(vec![0.0, 1.0, f32::NAN]);
    for (source, expected) in [
        (&flags, [true, true, false, false]),
        (&small, [true, true, false, false]),
        (&narrow, [true, true, true, false]),
    ] {
        let result = wide.isin_many_funded(MembershipInput::Column(source), &budget).unwrap();
        assert_eq!(result.as_bool().unwrap(), expected);
    }
    let missing = [MembershipValue::Scalar(Scalar::NA(DType::F64))];
    let result = wide.isin_many_funded(MembershipInput::Values(&missing), &budget).unwrap();
    assert_eq!(result.as_bool().unwrap(), [false, false, false, true]);

    let large = 1_i64 << 53;
    let ints = Column::i64(vec![large, large + 1, i64::MIN, i64::MAX]);
    let floats = Column::f64(vec![large as f64, i64::MIN as f64, i64::MAX as f64, 0.5, f64::INFINITY]);
    let membership = ints.isin_many_funded(MembershipInput::Column(&floats), &budget).unwrap();
    assert_eq!(membership.as_bool().unwrap(), [true, false, true, false]);

    let dates = Column::datetime(vec![1]).unwrap();
    let text = Column::str(vec!["1970-01-01T00:00:00.000000001Z".into()]);
    assert_eq!(dates.isin_many_funded(MembershipInput::Column(&text), &budget).unwrap().as_bool().unwrap(), [true]);
    assert_eq!(text.isin_many_funded(MembershipInput::Column(&text), &budget).unwrap().as_bool().unwrap(), [true]);
}

#[test]
fn sort_placement_top_and_rank_keep_special_slots_distinct() {
    use Placement::{First, Last};
    let sample = Column::f64_with(vec![3.0, 2.0, f64::NAN, 1.0], mask(&[true, false, true, true])).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert_eq!(sample.argsort_funded(SortOptions::default(), &budget).unwrap(), [3, 0, 2, 1]);
    assert_eq!(sample.top_positions(2, false).unwrap(), [0, 3]);
    let source = Column::f64_with(vec![2.0, f64::NAN, 2.0, 0.0, 1.0, f64::NAN], mask(&[true, true, true, false, true, true])).unwrap();
    for (na_position, nan_position, expected) in [
        (Last, Last, [0, 2, 4, 1, 5, 3]),
        (First, Last, [3, 0, 2, 4, 1, 5]),
        (Last, First, [1, 5, 0, 2, 4, 3]),
        (First, First, [3, 1, 5, 0, 2, 4]),
    ] {
        let options = SortOptions { ascending: false, na_position, nan_position };
        assert_eq!(source.argsort_funded(options, &budget).unwrap(), expected);
    }
    assert_eq!(source.top_positions(100, true).unwrap(), [4, 0, 2]);
    let rank = source.rank(RankMethod::Dense, true, true).unwrap();
    assert_eq!(rank.validity_mask(true).unwrap(), [true, true, true, false, true, true]);
    assert_eq!(rank.nan_count(), 2);
    assert_eq!(scalars(&rank.take(&[0, 2, 4]).unwrap()), [Scalar::F64(1.0), Scalar::F64(1.0), Scalar::F64(0.5)]);
}

#[test]
fn predicates_fill_and_join_keep_na_nan_and_infinity_distinct() {
    let source = Column::f64_with(
        vec![f64::NAN, f64::NAN, f64::INFINITY, 2.0],
        mask(&[true, false, true, true]),
    ).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert_eq!(source.isnan_funded(&budget).unwrap().as_bool().unwrap(),
        [true, false, false, false]);
    assert_eq!(source.isfinite_funded(&budget).unwrap().as_bool().unwrap(),
        [false, false, false, true]);
    let kept: Vec<usize> = (0..source.len()).filter(|&r| !source.is_nan_at(r)).collect();
    let removed = source.take(&kept).unwrap();
    assert_eq!(scalars(&removed), [Scalar::NA(DType::F64), Scalar::F64(f64::INFINITY), Scalar::F64(2.0)]);
    let seven = Column::f64(vec![7.0]);
    let filled = Selection::new_replace_nan(&source, Replacement::Cell(&seven))
        .unwrap()
        .execute(&budget)
        .unwrap();
    assert_eq!(scalars(&filled), [Scalar::F64(7.0), Scalar::NA(DType::F64), Scalar::F64(f64::INFINITY), Scalar::F64(2.0)]);
    let forwarded = source.fill_dir(true).unwrap();
    assert_eq!(forwarded.validity_mask(true).unwrap(), [true; 4]);
    assert_eq!(forwarded.nan_count(), 2);
    let mut join_res = budget.try_reserve(0, "joined column bytes").unwrap();
    let joined = Column::join_segments_funded(
        &[(&source, 0, source.len()), (&filled, 0, filled.len())],
        0,
        &mut join_res,
    ).unwrap();
    drop(join_res);
    assert_eq!(joined.validity_mask(true).unwrap(), [true, false, true, true, true, false, true, true]);
    assert_eq!(joined.nan_count(), 1);
}

#[test]
fn column_capacity_counts_shared_storage_and_reserved_slots() {
    use volas_core::Buffer;
    let mut values = Vec::with_capacity(128);
    values.extend([1.0, 2.0, 3.0]);
    let bytes = values.capacity() as u128 * size_of::<f64>() as u128;
    let values = Buffer::from_vec(values);
    let frame_col = Column::from_f64_buffer(values.clone(), mask(&[true, false, true])).unwrap();
    assert!(frame_col.allocated_bytes() >= bytes + size_of::<u64>() as u128);
    let shared = frame_col.clone();
    assert_eq!(shared.allocated_bytes(), frame_col.allocated_bytes());
    assert_eq!(Column::from_f64_buffer(values, Validity::dense()).unwrap().allocated_bytes(), bytes);
    let mut slab = Vec::with_capacity(96);
    slab.extend([1.0, 2.0, 3.0]);
    let slab_bytes = slab.capacity() as u128 * size_of::<f64>() as u128;
    let slab = std::sync::Arc::new(slab);
    let ptr = std::ptr::NonNull::new(slab[1..2].as_ptr() as *mut f64).unwrap();
    let keepalive = volas_core::budget::KeepAlive::try_new(
        slab,
        volas_core::MemoryHold::empty(),
        volas_core::budget::LeaseBag::empty(),
        "test slab",
    )
    .unwrap();
    let res = MemoryBudget::tracked().try_reserve(slab_bytes, "test slab").unwrap();
    // SAFETY: `keepalive` owns the `Arc<Vec<f64>>` backing element `1`.
    let view = unsafe { Buffer::try_from_foreign_tracked(ptr, 1, keepalive, res, slab_bytes as u64).unwrap() };
    assert_eq!(Column::from_f64_buffer(view, Validity::dense()).unwrap().allocated_bytes(), slab_bytes);
    let strings = Column::str(vec!["a".into(), "abc".into()]);
    assert!(strings.allocated_bytes() >= 3 * size_of::<i64>() as u128 + 4);
    for column in [
        Column::f32(vec![1.0]), Column::f64(vec![1.0]), Column::i32(vec![1]),
        Column::i64(vec![1]), Column::bool(vec![true]), Column::datetime(vec![1]).unwrap(),
    ] {
        assert!(column.allocated_bytes() >= column.storage_bytes());
    }
}
