use volas_core::dataframe::CachePublication;
use volas_core::column::selection::{Keep, Selection};
use volas_core::{
    arith_f64, compare_numeric, kleene, neg_numeric, plan_cast_unbuilt, reduce_scalars, ArithOp, BinOp, BoolOp,
    CastTarget, CellKey, CmpOp, Column, ColumnView, DType, DataFrame, DatetimeParseErrors, FloatNaNMode,
    History, Index, IndexKind, IndicatorOptions, MemoryBudget,
    NanPolicy, NumericFold, Operand, Placement, RankMethod, Reach, Reduction, ReductionOptions,
    Replacement, Scalar, SortOptions, Tz, Validity, ValiditySpec, VolasError,
};

fn mask(flags: &[bool]) -> Validity {
    Validity::from_valid_iter(flags.len(), flags.iter().copied()).unwrap()
}

fn range_index(start: i64, len: usize) -> Index {
    Index::new(None, IndexKind::Range { start, len }).unwrap()
}

fn scalars(column: &Column) -> Vec<Scalar> {
    (0..column.len()).map(|i| column.numeric_scalar_at(i).unwrap()).collect()
}

struct NoReplay;

impl volas_core::Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        Ok(None)
    }

    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::CarriedStates>> {
        Ok(None)
    }
}

fn execution_workspace(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("execution workspace", 0);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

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
    let missing = Column::na_of(DType::Datetime, 2).unwrap();
    assert_eq!(missing.dtype(), DType::Datetime);
    assert_eq!(missing.null_count(), 2);
    assert!(missing.validity().bitmap().is_some());
    assert!(matches!(Column::datetime(vec![i64::MIN]), Err(VolasError::Overflow(_))));
    let masked = Column::datetime_with(vec![i64::MIN, 42], mask(&[false, true])).unwrap();
    assert_eq!(masked.arg_extreme(true), Some(1));
    assert!(volas_core::Index::from_column(&masked).is_err());
}

#[test]
fn slice_gather_and_cow_preserve_float_validity_across_word_boundary() {
    let mut source = Column::f64_with(
        (0..130).map(|i| i as f64).collect(),
        Validity::from_valid_iter(130, (0..130).map(|i| i != 64 && i != 129)).unwrap(),
    ).unwrap();
    let snapshot = source.clone();
    let sliced = snapshot.slice(63, 130).unwrap();
    assert_eq!(sliced.null_count(), 2);
    source.scatter(&[64, 65], &Column::f64_with(vec![99.0, f64::INFINITY], mask(&[true, false])).unwrap()).unwrap();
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
    for _ in 0..34 {
        live.append(&hidden_infinity).unwrap();
        assert_eq!(live.known_has_nan(), Some(false));
        assert_eq!(live.known_input_fact(), Some(InputFact::Bounded));
        assert!(!live.valid_float_facts().has_infinity);
    }
    let snapshot = live.clone();
    live.append(&Column::f64(vec![f64::MIN_POSITIVE, f64::NEG_INFINITY, f64::NAN])).unwrap();
    assert_eq!(live.known_input_fact(), Some(InputFact::NonFinite));
    assert!(live.has_nan() && live.valid_float_facts().has_infinity);
    assert_eq!(snapshot.known_input_fact(), Some(InputFact::Bounded));
    assert!(!snapshot.valid_float_facts().has_infinity);

    live.set_last_na().unwrap();
    assert!(!live.has_nan() && live.valid_float_facts().has_infinity);
    let finite = live.slice(snapshot.len(), snapshot.len() + 1).unwrap();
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
        let mut budget = MemoryBudget::host_default();
        let out = lhs.arith_in_budget(Operand::Column(&rhs), op, &mut budget).unwrap();
        assert_eq!(scalars(&out), [Scalar::NA(DType::F64), Scalar::F64(value)]);
    }
    let divisor = Column::i32_with(vec![0, -3], mask(&[false, true])).unwrap();
    let dividend = Column::i32(vec![i32::MIN, 7]);
    assert_eq!(scalars(&dividend.floordiv(&divisor).unwrap()), [Scalar::NA(DType::I32), Scalar::I32(-3)]);
    let negative_one = Column::i32(vec![-1]);
    let reflected = Operand::Cell { cell: &negative_one, reflected: true };
    assert_eq!(scalars(&divisor.floordiv(reflected).unwrap()), [Scalar::NA(DType::I32), Scalar::I32(0)]);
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
            .arith_in_budget((&Column::f64(vec![y])).into(), op, &mut MemoryBudget::host_default())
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
            .arith_in_budget((&Column::f64(vec![0.0])).into(), op, &mut MemoryBudget::host_default())
            .unwrap_err();
        assert!(matches!(column_error, VolasError::Overflow(_)));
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
fn comparison_budget_includes_the_bitmap() {
    let source = Column::f64_with(vec![0.0; 65], Validity::from_valid_iter(65, (0..65).map(|i| i != 64)).unwrap()).unwrap();
    let rhs = Column::f64(vec![0.0]);
    let mut budget = MemoryBudget::with_cap(Some(65));
    let result = source.compare_in_budget(Operand::Cell { cell: &rhs, reflected: false }, CmpOp::Eq, &mut budget);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn missing_scalar_short_circuits_promotion_in_both_directions() {
    let missing = Column::na_of(DType::F64, 1).unwrap();
    for source in [Column::i64(vec![i64::MAX]), Column::i32(vec![7]), Column::f32(vec![7.0])] {
        for reflected in [false, true] {
            for op in [ArithOp::Div, ArithOp::FloorDiv, ArithOp::Bin(BinOp::Add)] {
                let mut budget = MemoryBudget::host_default();
                let out = source.arith_in_budget(Operand::Cell { cell: &missing, reflected }, op, &mut budget).unwrap();
                assert_eq!(out.dtype(), source.dtype());
                assert_eq!(scalars(&out), [Scalar::NA(source.dtype())]);
            }
        }
    }
    let zero = Column::f64(vec![0.0]);
    let quotient = zero.div(&zero).unwrap();
    assert!(quotient.is_valid(0));
    assert!(quotient.as_f64().unwrap()[0].is_nan());
}

#[test]
fn comparisons_distinguish_unordered_values_from_absent_pairs() {
    let left = Column::f64_with(vec![f64::NAN, 0.0], mask(&[true, false])).unwrap();
    let right = Column::f64(vec![0.0, f64::NAN]);
    for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge] {
        assert_eq!(scalars(&left.compare(&right, op).unwrap()),
            [Scalar::Bool(op == CmpOp::Ne), Scalar::NA(DType::Bool)]);
    }
    assert_eq!(compare_numeric(Scalar::I64(9_007_199_254_740_993), Scalar::F64(9_007_199_254_740_992.0), CmpOp::Gt).unwrap(), Some(true));
    assert_eq!(compare_numeric(Scalar::NA(DType::I64), Scalar::F64(f64::NAN), CmpOp::Ne).unwrap(), None);
}

#[test]
fn kleene_and_selection_observe_only_selected_cells() {
    let condition = Column::bool_from_options([Some(false), None, Some(true)]);
    let rhs = Column::bool_from_options([None, Some(true), None]);
    assert_eq!(scalars(&condition.logical(&rhs, BoolOp::And).unwrap()),
        [Scalar::Bool(false), Scalar::NA(DType::Bool), Scalar::NA(DType::Bool)]);
    assert_eq!(kleene(None, Some(true), BoolOp::Or), Some(true));
    assert!(condition.logical(&Column::i64(vec![1; 3]), BoolOp::And).is_err());
    let mut budget = MemoryBudget::host_default();
    assert_eq!(condition.true_positions(&mut budget).unwrap(), [2]);

    let source = Column::bool(vec![false, false, true]);
    let replacement = Column::i32(vec![1, 2, 2]);
    let keep = Keep::Condition { values: &condition, keep_on_true: true };
    let out = Selection::new(&source, keep, Replacement::Aligned(&replacement)).unwrap().execute(&mut budget).unwrap();
    assert_eq!(scalars(&out), [Scalar::Bool(true), Scalar::NA(DType::Bool), Scalar::Bool(true)]);
    assert!(Selection::new(&source, keep, Replacement::Aligned(&Column::i32(vec![2, 1, 1]))).is_err());
}

#[test]
fn diff_xors_booleans_and_only_integral_native_epochs_cast() {
    let flags = Column::bool_from_options([Some(true), Some(false), None]);
    assert_eq!(scalars(&flags.diff(1).unwrap()), [Scalar::NA(DType::Bool), Scalar::Bool(true), Scalar::NA(DType::Bool)]);
    let target = CastTarget::Datetime { unit: "ns" };
    assert!(matches!(Column::f64(vec![1.5]).astype(target), Err(VolasError::DType(_))));
    assert!(matches!(plan_cast_unbuilt(target, Some(DType::F64), 1), Err(VolasError::DType(_))));
    let exact = 9_007_199_254_740_993;
    let before = Column::i64_with(vec![exact, i64::MIN], mask(&[true, false])).unwrap();
    let dt = before.astype(target).unwrap();
    assert_eq!(dt.dtype(), DType::Datetime);
    assert_eq!(dt.as_datetime().unwrap()[0], exact);
    assert_eq!(dt.validity_mask(true), [true, false]);
}

#[test]
fn datetime_ingest_applies_parse_policy_per_text_cell() {
    let source = Column::str_from_options(
        [Some("1970/01/02"), Some("bad date"), None, Some("NaT"), Some(" "), Some("1970/01/03")]
            .map(|value| value.map(str::to_owned)),
    );
    let target = |errors| CastTarget::Ingest {
        unit: "ns", format: Some("%Y/%m/%d"), tz: &Tz::Utc, errors, nan_to_na: FloatNaNMode::Preserve,
    };
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(source.astype_in_budget(target(DatetimeParseErrors::Raise), &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), 0);

    let parsed = source.astype_in_budget(target(DatetimeParseErrors::Coerce), &mut budget).unwrap();
    assert_eq!(parsed.dtype(), DType::Datetime);
    assert_eq!(parsed.validity_mask(true), [true, false, false, false, false, true]);
    assert_eq!(parsed.as_datetime().unwrap()[0], 86_400_000_000_000);
    assert_eq!(parsed.as_datetime().unwrap()[5], 172_800_000_000_000);
    assert_eq!(source.str_at(1), Some("bad date"));
    assert!(source.is_valid(1));
}

#[test]
fn datetime_ingest_prices_new_bitmap_and_keeps_dtype_and_range_errors() {
    use DatetimeParseErrors::{Coerce, Raise};
    use FloatNaNMode::{AsNA, Preserve};

    let target = |errors, nan_to_na| CastTarget::Ingest { unit: "s", format: None, tz: &Tz::Utc, errors, nan_to_na };
    for source in [Column::f32(vec![1.5, f32::NAN]), Column::f64(vec![1.5, f64::NAN])] {
        let rows = source.len();
        let values_bytes = (rows * size_of::<i64>()) as u64;
        let peak = u128::from(values_bytes) + (ValiditySpec::Bitmap { rows }).bytes();
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(source.astype_in_budget(target(Raise, Preserve), &mut budget), Err(VolasError::Value(_))));
        assert_eq!(budget.committed(), 0);

        for cast in [target(Coerce, Preserve), target(Raise, AsNA)] {
            assert_eq!(plan_cast_unbuilt(cast, Some(source.dtype()), rows).unwrap().persistent_bytes(), peak);
            assert_eq!(plan_cast_unbuilt(cast, None, rows).unwrap().persistent_bytes(), peak);
            assert_eq!(cast.action(&source).unwrap().persistent_bytes(), peak);
            let mut tight = MemoryBudget::with_cap(Some(values_bytes));
            assert!(matches!(source.astype_in_budget(cast, &mut tight), Err(VolasError::Memory(_))));
            assert_eq!(tight.committed(), 0);
            let mut exact = MemoryBudget::with_cap(Some(u64::try_from(peak).unwrap()));
            let parsed = source.astype_in_budget(cast, &mut exact).unwrap();
            assert_eq!(parsed.validity_mask(true), [true, false]);
            assert_eq!(parsed.as_datetime().unwrap()[0], 1_500_000_000);
            assert!(source.is_valid(1));
        }
    }

    let cast = target(Coerce, Preserve);
    let hidden = Column::f64_with(vec![f64::MAX, 1.0], mask(&[false, true])).unwrap();
    assert_eq!(hidden.astype(target(Raise, Preserve)).unwrap().validity_mask(true), [false, true]);
    assert!(matches!(Column::f64(vec![1.0, f64::MAX]).astype(cast), Err(VolasError::Overflow(_))));
    assert!(matches!(Column::bool(vec![true]).astype(cast), Err(VolasError::DType(_))));
    let invalid_unit = CastTarget::Ingest { unit: "days", format: None, tz: &Tz::Utc, errors: Coerce, nan_to_na: AsNA };
    assert!(matches!(Column::i64(vec![]).astype(invalid_unit), Err(VolasError::Value(_))));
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
fn ordered_extremes_share_prefix_and_whole_column_participation() {
    let text = Column::str_from_options([Some("b"), Some("a"), None, Some("a"), Some("c")].map(|v| v.map(str::to_owned)));
    let epoch = 9_007_199_254_740_992;
    let dates = Column::datetime_with(vec![epoch + 1, epoch, i64::MIN, epoch, epoch + 2], mask(&[true, true, false, true, true])).unwrap();
    let mut budget = MemoryBudget::host_default();
    let defaults = ReductionOptions::default();
    let skip_none = ReductionOptions { skipna: false, ..defaults };
    let min_two = ReductionOptions { min_count: 2, ..defaults };
    let min_five = ReductionOptions { min_count: 5, ..defaults };
    let min_zero = ReductionOptions { min_count: 0, ..defaults };

    for source in [&text, &dates] {
        assert_eq!(source.arg_extreme_with_options(false, min_two, &mut budget).unwrap(), Some(1));
        assert_eq!(source.arg_extreme_with_options(true, defaults, &mut budget).unwrap(), Some(4));
        assert_eq!(source.arg_extreme_with_options(true, skip_none, &mut budget).unwrap(), None);
        assert_eq!(source.arg_extreme_with_options(false, min_five, &mut budget).unwrap(), None);
        for rows in [0, 2] {
            let empty = Column::na_of(source.dtype(), rows).unwrap();
            assert_eq!(empty.arg_extreme_with_options(true, min_zero, &mut budget).unwrap(), None);
            let cumulative = empty.cumulatively_reduce(Reduction::Min, min_zero, &mut budget).unwrap();
            assert_eq!(cumulative.dtype(), source.dtype());
            assert_eq!(cumulative.null_count(), rows);
        }

        let minimum = source.cumulatively_reduce(Reduction::Min, min_two, &mut budget).unwrap();
        let expected = source.take_optional(&[None, Some(1), None, Some(1), Some(1)]).unwrap();
        assert_eq!(minimum.dtype(), source.dtype());
        assert_eq!(minimum.validity_mask(true), [false, true, false, true, true]);
        assert!(minimum.equals(&expected));
        let maximum = source.cumulatively_reduce(Reduction::Max, skip_none, &mut budget).unwrap();
        let expected = source.take_optional(&[Some(0), Some(0), None, None, None]).unwrap();
        assert_eq!(maximum.dtype(), source.dtype());
        assert_eq!(maximum.validity_mask(true), [true, true, false, false, false]);
        assert!(maximum.equals(&expected));

        let mut tight = MemoryBudget::with_cap(Some(0));
        assert!(matches!(source.cumulatively_reduce(Reduction::Max, defaults, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
    }
}

#[test]
fn extreme_positions_respect_numeric_nan_policy_and_first_ties() {
    let source = Column::f64(vec![2.0, f64::NAN, 2.0, 1.0]);
    let mut budget = MemoryBudget::with_cap(Some(0));
    let defaults = ReductionOptions::default();
    assert_eq!(source.arg_extreme_with_options(true, defaults, &mut budget).unwrap(), None);
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(source.arg_extreme_with_options(true, omit, &mut budget).unwrap(), Some(0));
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert!(matches!(source.arg_extreme_with_options(true, raise, &mut budget), Err(VolasError::Value(_))));
}

#[test]
fn reductions_distinguish_empty_identity_nan_and_exact_integer_results() {
    let mut budget = MemoryBudget::host_default();
    let defaults = ReductionOptions::default();
    let empty = Column::na_of(DType::F32, 2).unwrap();
    assert_eq!(empty.reduce(Reduction::Sum, None, defaults, &mut budget).unwrap(), Scalar::NA(DType::F32));
    let identity = ReductionOptions { min_count: 0, ..defaults };
    assert_eq!(empty.reduce(Reduction::Sum, None, identity, &mut budget).unwrap(), Scalar::F32(0.0));
    assert_eq!(empty.reduce(Reduction::Prod, None, identity, &mut budget).unwrap(), Scalar::F32(1.0));
    let float = Column::f64(vec![1e308, 3.0, -1e308]);
    assert_eq!(float.reduce(Reduction::Sum, None, defaults, &mut budget).unwrap(), Scalar::F64(3.0));
    let ints = Column::i64(vec![9_007_199_254_740_993, 2]);
    assert_eq!(ints.reduce(Reduction::Sum, None, defaults, &mut budget).unwrap(), Scalar::I64(9_007_199_254_740_995));
    let nans = Column::f64_with(vec![3.0, f64::NAN, f64::NAN, 1.0], mask(&[true, false, true, true])).unwrap();
    assert_eq!(nans.count(), 3);
    assert!(matches!(nans.reduce(Reduction::Min, None, defaults, &mut budget).unwrap(), Scalar::F64(x) if x.is_nan()));
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(nans.reduce(Reduction::Mean, None, omit, &mut budget).unwrap(), Scalar::F64(2.0));
    assert_eq!(scalars(&nans.cumulatively_reduce(Reduction::Sum, omit, &mut budget).unwrap()),
        [Scalar::F64(3.0), Scalar::NA(DType::F64), Scalar::NA(DType::F64), Scalar::F64(4.0)]);
    let paired = Column::f64_with(vec![4.0, 0.0, 0.0, 2.0], mask(&[true, false, false, true])).unwrap();
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert_eq!(nans.reduce(Reduction::Cov { ddof: 1 }, Some(&paired), raise, &mut budget).unwrap(), Scalar::F64(2.0));
    assert!(matches!(nans.reduce(Reduction::Sum, None, raise, &mut budget), Err(VolasError::Value(_))));
    let mut fold = NumericFold::new(DType::F64, Reduction::Sum, raise, &mut budget).unwrap();
    fold.push(Scalar::F64(3.0), &mut budget).unwrap();
    assert!(fold.push(Scalar::F64(f64::NAN), &mut budget).is_err());
    assert_eq!(fold.count(), 1);
    assert_eq!(fold.finish().unwrap(), Scalar::F64(3.0));
}

#[test]
fn reduction_matrix_preserves_na_and_applies_nan_policy_to_valid_values() {
    let mut budget = MemoryBudget::host_default();
    let defaults = ReductionOptions::default();
    let ints = Column::i64_with(vec![1, 7, 3], mask(&[true, false, true])).unwrap();
    let floats = Column::f64_with(vec![3.0, 2.0, f64::NAN, 1.0], mask(&[true, false, true, true])).unwrap();
    assert_eq!(ints.count(), 2);
    assert_eq!(floats.count(), 3);
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    for (op, int_result, omit_result) in [
        (Reduction::Sum, Scalar::I64(4), 4.0),
        (Reduction::Mean, Scalar::F64(2.0), 2.0),
        (Reduction::Prod, Scalar::I64(3), 3.0),
        (Reduction::Min, Scalar::I64(1), 1.0),
        (Reduction::Max, Scalar::I64(3), 3.0),
    ] {
        assert_eq!(ints.reduce(op, None, defaults, &mut budget).unwrap(), int_result);
        assert!(matches!(floats.reduce(op, None, defaults, &mut budget).unwrap(), Scalar::F64(x) if x.is_nan()));
        assert_eq!(floats.reduce(op, None, omit, &mut budget).unwrap(), Scalar::F64(omit_result));
        assert!(matches!(floats.reduce(op, None, raise, &mut budget), Err(VolasError::Value(_))));
    }

    let infinite = Column::f64(vec![1.0, f64::INFINITY, 3.0]);
    let other = Column::f64(vec![1.0, 2.0, 3.0]);
    for op in [Reduction::Cov { ddof: 1 }, Reduction::Corr] {
        assert!(matches!(infinite.reduce(op, Some(&other), raise, &mut budget).unwrap(),
            Scalar::F64(value) if value.is_nan()));
    }
}

#[test]
fn cloned_fold_resumes_from_exact_state_under_the_budget() {
    let options = ReductionOptions { min_count: 3, ..ReductionOptions::default() };
    let mut budget = MemoryBudget::host_default();
    let mut fold = NumericFold::new(DType::F64, Reduction::Sum, options, &mut budget).unwrap();
    fold.push(Scalar::F64(1e308), &mut budget).unwrap();
    fold.push(Scalar::F64(3.0), &mut budget).unwrap();
    assert_eq!(fold.finish().unwrap(), Scalar::NA(DType::F64));

    let bytes = size_of::<NumericFold>() as u64;
    let mut too_small = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(fold.try_clone_in(&mut too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.committed(), 0);

    let mut exact_budget = MemoryBudget::with_cap(Some(bytes));
    let mut copy = fold.try_clone_in(&mut exact_budget).unwrap();
    assert_eq!(exact_budget.committed(), u128::from(bytes));
    assert_eq!(copy.count(), 2);
    copy.push(Scalar::F64(-1e308), &mut exact_budget).unwrap();
    assert_eq!(copy.finish().unwrap(), Scalar::F64(3.0));
    assert_eq!(fold.count(), 2);
    assert_eq!(fold.finish().unwrap(), Scalar::NA(DType::F64));
}

#[test]
fn cloned_extremes_preserve_the_candidate_and_its_missing_states() {
    let mut budget = MemoryBudget::host_default();
    let defaults = ReductionOptions::default();
    let mut min = NumericFold::new(DType::I64, Reduction::Min, defaults, &mut budget).unwrap();
    min.push(Scalar::I64(i64::MIN), &mut budget).unwrap();
    let mut copy = min.try_clone_in(&mut budget).unwrap();
    copy.push(Scalar::I64(0), &mut budget).unwrap();
    assert_eq!(copy.finish().unwrap(), Scalar::I64(i64::MIN));

    for (missing, options) in [
        (Scalar::NA(DType::F32), ReductionOptions { skipna: false, ..defaults }),
        (Scalar::F32(f32::NAN), defaults),
    ] {
        let mut max = NumericFold::new(DType::F32, Reduction::Max, options, &mut budget).unwrap();
        max.push(missing, &mut budget).unwrap();
        let mut copy = max.try_clone_in(&mut budget).unwrap();
        copy.push(Scalar::F32(1.0), &mut budget).unwrap();
        match missing {
            Scalar::NA(_) => {
                assert_eq!(copy.count(), 1);
                assert_eq!(copy.finish().unwrap(), Scalar::NA(DType::F32));
            }
            _ => {
                assert_eq!(copy.count(), 2);
                assert!(matches!(copy.finish().unwrap(), Scalar::F32(x) if x.is_nan()));
            }
        }
    }
}

#[test]
fn cloned_buffered_fold_prices_values_and_keeps_the_buffers_independent() {
    let mut budget = MemoryBudget::host_default();
    let mut fold = NumericFold::new(DType::F64, Reduction::Median, ReductionOptions::default(), &mut budget).unwrap();
    fold.push(Scalar::F64(2.0), &mut budget).unwrap();
    fold.push(Scalar::F64(4.0), &mut budget).unwrap();

    let bytes = (size_of::<NumericFold>() + 4 * size_of::<f64>()) as u64;
    let mut too_small = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(fold.try_clone_in(&mut too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.committed(), 0);
    let mut exact_budget = MemoryBudget::with_cap(Some(bytes));
    let copy = fold.try_clone_in(&mut exact_budget).unwrap();
    assert_eq!(copy.finish().unwrap(), Scalar::F64(3.0));
    fold.push(Scalar::F64(9.0), &mut budget).unwrap();
    assert_eq!(fold.finish().unwrap(), Scalar::F64(4.0));
    assert_eq!(copy.count(), 2);
    assert_eq!(copy.finish().unwrap(), Scalar::F64(3.0));
}

#[test]
fn scalar_reductions_classify_na_and_nan_before_precision_checks() {
    let mut budget = MemoryBudget::with_cap(Some(0));
    let defaults = ReductionOptions::default();
    let large = Scalar::I64(i64::MAX);
    let missing = Scalar::NA(DType::F64);
    let nan = Scalar::F32(f32::NAN);
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(reduce_scalars(&[large, missing, nan], Reduction::Sum, omit, &mut budget).unwrap(), large);
    assert!(matches!(
        reduce_scalars(&[large, nan], Reduction::Sum, defaults, &mut budget).unwrap(),
        Scalar::F64(x) if x.is_nan()
    ));
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F64(2.0), nan], Reduction::Sum, raise, &mut budget),
        Err(VolasError::Value(_))
    ));
    let skipna = ReductionOptions { skipna: false, ..defaults };
    assert_eq!(
        reduce_scalars(&[large, missing], Reduction::Sum, skipna, &mut budget).unwrap(),
        Scalar::NA(DType::I64)
    );
    let minimum = ReductionOptions { min_count: 3, ..defaults };
    assert_eq!(
        reduce_scalars(&[large, Scalar::F32(2.0)], Reduction::Sum, minimum, &mut budget).unwrap(),
        Scalar::NA(DType::F64)
    );
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F64(f64::INFINITY)], Reduction::Var { ddof: 1 }, defaults, &mut budget).unwrap(),
        Scalar::F64(x) if x.is_nan()
    ));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn scalar_reductions_promote_participants_and_check_required_conversions() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let narrow = [Scalar::F32(3.0), Scalar::NA(DType::F64)];
    assert_eq!(reduce_scalars(&narrow, Reduction::Sum, options, &mut budget).unwrap(), Scalar::F32(3.0));
    let mixed = [Scalar::I32(7), Scalar::F32(3.5)];
    assert_eq!(reduce_scalars(&mixed, Reduction::Sum, options, &mut budget).unwrap(), Scalar::F64(10.5));
    assert_eq!(reduce_scalars(&mixed, Reduction::Median, options, &mut budget).unwrap(), Scalar::F64(5.25));
    assert_eq!(budget.committed(), 0);
    let large = [Scalar::I64(i64::MAX), Scalar::F32(1.0)];
    assert!(matches!(reduce_scalars(&large, Reduction::Sum, options, &mut budget), Err(VolasError::Overflow(_))));
    assert_eq!(reduce_scalars(&large, Reduction::Min, options, &mut budget).unwrap(), Scalar::F64(1.0));
    assert!(matches!(reduce_scalars(&large, Reduction::Max, options, &mut budget), Err(VolasError::Overflow(_))));
    let identity = ReductionOptions { min_count: 0, ..options };
    assert_eq!(reduce_scalars(&[Scalar::NA(DType::F32)], Reduction::Prod, identity, &mut budget).unwrap(), Scalar::F32(1.0));
}

#[test]
fn keys_normalize_nan_and_zero_independently_of_na() {
    let first_nan = f64::from_bits(0x7ff8_0000_0000_1111);
    let second_nan = f64::from_bits(0xfff8_0000_0000_2222);
    let source = Column::f64_with(vec![first_nan, second_nan, -0.0, 0.0, 1.0], mask(&[true, true, true, true, false])).unwrap();
    assert_eq!(source.cell_key(0), source.cell_key(1));
    assert_eq!(source.cell_key(2), Some(CellKey::Float(0)));
    assert_eq!(source.cell_key(4), None);
    assert_eq!(source.group_records_in_budget(&MemoryBudget::host_default()).unwrap(),
        [(0, 2, false), (2, 2, false), (4, 1, true)]);
    let unique = source.take(&source.unique_indices().unwrap()).unwrap();
    assert_eq!(unique.as_f64().unwrap()[0].to_bits(), first_nan.to_bits());
    assert_eq!(unique.as_f64().unwrap()[1].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn membership_keys_unify_only_exact_numeric_values() {
    let flags = Column::bool(vec![false, true]);
    let small = Column::i32(vec![0, 1]);
    let narrow = Column::f32(vec![0.0, 1.0, f32::NAN]);
    let wide = Column::f64_with(
        vec![-0.0, 1.0, f64::from_bits(0xfff8_0000_0000_1234), 1.0],
        mask(&[true, true, true, false]),
    ).unwrap();
    for row in 0..2 {
        let key = Some(CellKey::Int(row as i64));
        for column in [&flags, &small, &narrow, &wide] {
            assert_eq!(column.membership_key(row), key);
        }
    }
    assert_eq!(flags.cell_key(1), Some(CellKey::Bool(true)));
    assert_eq!(wide.membership_key(2), narrow.membership_key(2));
    assert_ne!(wide.membership_key(2), wide.membership_key(3));
    assert_eq!(wide.membership_key(3), None);

    let large = 1_i64 << 53;
    let ints = Column::i64(vec![large, large + 1, i64::MIN, i64::MAX]);
    let floats = Column::f64(vec![large as f64, i64::MIN as f64, i64::MAX as f64, 0.5, f64::INFINITY]);
    assert_eq!(ints.membership_key(0), floats.membership_key(0));
    assert_ne!(ints.membership_key(1), floats.membership_key(0));
    assert_eq!(ints.membership_key(2), floats.membership_key(1));
    assert_ne!(ints.membership_key(3), floats.membership_key(2));
    for row in 2..floats.len() {
        assert_eq!(floats.membership_key(row), floats.cell_key(row));
    }
    let text = Column::str(vec!["1".into()]);
    let dates = Column::datetime(vec![1]).unwrap();
    assert_eq!(text.membership_key(0), Some(CellKey::Str("1")));
    assert_eq!(dates.membership_key(0), Some(CellKey::Datetime(1)));
}

#[test]
fn sort_placement_top_and_rank_keep_special_slots_distinct() {
    use Placement::{First, Last};
    let sample = Column::f64_with(vec![3.0, 2.0, f64::NAN, 1.0], mask(&[true, false, true, true])).unwrap();
    assert_eq!(sample.argsort(SortOptions::default()).unwrap(), [3, 0, 2, 1]);
    assert_eq!(sample.top_positions(2, false).unwrap(), [0, 3]);
    let source = Column::f64_with(vec![2.0, f64::NAN, 2.0, 0.0, 1.0, f64::NAN], mask(&[true, true, true, false, true, true])).unwrap();
    for (na_position, nan_position, expected) in [
        (Last, Last, [0, 2, 4, 1, 5, 3]),
        (First, Last, [3, 0, 2, 4, 1, 5]),
        (Last, First, [1, 5, 0, 2, 4, 3]),
        (First, First, [3, 1, 5, 0, 2, 4]),
    ] {
        let options = SortOptions { ascending: false, na_position, nan_position };
        assert_eq!(source.argsort(options).unwrap(), expected);
    }
    assert_eq!(source.top_positions(100, true).unwrap(), [4, 0, 2]);
    let rank = source.rank(RankMethod::Dense, true, true).unwrap();
    assert_eq!(rank.validity_mask(true), [true, true, true, false, true, true]);
    assert_eq!(rank.nan_count(), 2);
    assert_eq!(scalars(&rank.take(&[0, 2, 4]).unwrap()), [Scalar::F64(1.0), Scalar::F64(1.0), Scalar::F64(0.5)]);
}

#[test]
fn typed_cache_publication_rolls_back_wrong_dtype_and_preserves_valid_nan() {
    let source = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = source(vec![1.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let key = std::sync::Arc::<str>::from("y");
    let source_binding = Some(frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap());
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![1.0]),
        directive: std::sync::Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: [Some(vec![1.0].try_into().unwrap()), None],
        anchors: Vec::new(),
        options,
        binding_key: key,
        source_binding,
    }).unwrap();
    frame.append(&source(vec![2.0])).unwrap();
    let wrong = frame.advance_computed("y", |frame, session| {
        session.step_words(frame, |_, _, _, next| {
            next[0] = 99.0;
            Ok(Some(Scalar::Bool(true)))
        }).map(drop)
    });
    assert!(matches!(wrong, Err(VolasError::DType(_))));
    assert!(!frame.column("y").unwrap().is_valid(1));
    let value = frame.advance_computed("y", |frame, session| {
        session.step_words(frame, |_, words, _, next| {
            assert_eq!(words, [1.0]);
            next[0] = 2.0;
            Ok(Some(Scalar::F64(f64::NAN)))
        }).map(drop)
    }).unwrap();
    assert!(matches!(value, Some(Scalar::F64(x)) if x.is_nan()));
    assert!(frame.column("y").unwrap().is_valid(1));
}

#[test]
fn predicates_fill_and_join_keep_na_nan_and_infinity_distinct() {
    let source = Column::f64_with(
        vec![f64::NAN, f64::NAN, f64::INFINITY, 2.0],
        mask(&[true, false, true, true]),
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    assert_eq!(source.isnan_in_budget(&mut budget).unwrap().as_bool().unwrap(),
        [true, false, false, false]);
    assert_eq!(source.isfinite_in_budget(&mut budget).unwrap().as_bool().unwrap(),
        [false, false, false, true]);
    let removed = source.drop_nans_in_budget(&mut budget).unwrap();
    assert_eq!(scalars(&removed), [Scalar::NA(DType::F64), Scalar::F64(f64::INFINITY), Scalar::F64(2.0)]);
    let filled = source.fill_nan_in_budget(Replacement::Cell(&Column::f64(vec![7.0])), &mut budget).unwrap();
    assert_eq!(scalars(&filled), [Scalar::F64(7.0), Scalar::NA(DType::F64), Scalar::F64(f64::INFINITY), Scalar::F64(2.0)]);
    let forwarded = source.fill_dir(true).unwrap();
    assert_eq!(forwarded.validity_mask(true), [true; 4]);
    assert_eq!(forwarded.nan_count(), 2);
    let joined = Column::concat(&[&source, &filled]).unwrap();
    assert_eq!(joined.validity_mask(true), [true, false, true, true, true, false, true, true]);
    assert_eq!(joined.nan_count(), 1);
}

#[test]
fn checkpoints_share_the_prefix_and_reject_a_different_branch_or_revised_row() {
    use std::sync::Arc;
    use volas_core::CheckpointPhase;
    let make = |start, values: Vec<f64>| {
        let index = range_index(start, values.len());
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let mut frame = make(0, vec![1.0, 2.0]);
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    assert_eq!(forming.phase, CheckpointPhase::Forming);
    let mut fork = frame.try_clone().unwrap();
    assert!(fork.proves_checkpoint(&forming));

    frame.append_new(&make(2, vec![3.0])).unwrap();
    fork.append_new(&make(2, vec![30.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming) && fork.proves_checkpoint(&forming));
    assert_eq!(frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap().phase, CheckpointPhase::Closed);
    let last = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(!fork.proves_checkpoint(&last));

    frame.replace_last_row(&make(2, vec![3.0]), 0).unwrap();
    assert!(frame.proves_checkpoint(&last));
    frame.replace_last_row(&make(2, vec![4.0]), 0).unwrap();
    assert!(!frame.proves_checkpoint(&last));
    assert!(frame.proves_checkpoint(&forming));
}

#[test]
fn publication_and_forming_rewind_keep_the_closed_proof() {
    use std::sync::Arc;
    use volas_core::{Checkpoint, CheckpointPhase};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = make(vec![1.0, 2.0, 3.0]);
    let foreign = make(vec![1.0, 2.0, 3.0]);
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    let install = |proof| CachePublication::Install {
        values: Column::f64(vec![1.0, 2.0, 3.0]), directive: Arc::new(()), reach,
        states: [Some(vec![3.0].try_into().unwrap()), Some(vec![2.0].try_into().unwrap())],
        anchors: Vec::new(), options, binding_key: key.clone(), source_binding: Some(proof),
    };
    let foreign_point = foreign.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    assert!(frame.publish_computed("y", install(foreign_point)).is_err());
    assert!(!frame.has_column("y"));
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    frame.publish_computed("y", install(forming.clone())).unwrap();
    assert_eq!(frame.computed_options("y"), Some(options));
    let closed = frame.computed_state_binding("y", true).cloned().unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    for (binding, bytes) in [(closed.clone(), 2.0), (forming.clone(), 3.0)] {
        let point = Checkpoint::with_state(binding, vec![bytes].try_into().unwrap()).unwrap();
        frame.set_computed_pending("y", Some(point)).unwrap();
    }
    let wrong = frame.checkpoint_binding(Arc::from("wrong"), options, 0, 2).unwrap();
    let wrong = Checkpoint::with_state(wrong, vec![2.0].try_into().unwrap()).unwrap();
    assert!(frame.set_computed_pending("y", Some(wrong)).is_err());
    assert!(frame.has_computed_pending("y", 2));

    frame.replace_last_row(&make(vec![30.0]), 0).unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&closed));
    assert!(frame.computed_state_binding("y", true).is_none());
    assert!(!frame.has_computed_pending("y", 2));
    assert!(!frame.proves_checkpoint(&forming));
}

#[test]
fn cell_and_column_edits_keep_only_the_unchanged_prefix() {
    use std::sync::Arc;
    use volas_core::CellWrite;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])], None).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let last = frame.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    frame.check_writes(vec![CellWrite {
        col: 0, rows: vec![0, 0, 2], values: Column::f64(vec![99.0, 1.0, 30.0]),
    }]).unwrap().land();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&last));
    let still = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    frame.set_column("x", Column::f64(vec![1.0, 2.0, 30.0, 40.0])).unwrap();
    assert!(frame.proves_checkpoint(&first) && frame.proves_checkpoint(&still));
}

#[test]
fn continuation_checks_independent_source_records_and_retains_zero_column_warmup() {
    use std::sync::Arc;
    use volas_core::{Checkpoint, CheckpointPhase, SourceGeneration};
    let options = IndicatorOptions::default();
    let key: Arc<str> = Arc::from("output");
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    let mut frame = DataFrame::from_columns(Vec::new(), Vec::new(), 4).unwrap();
    let proof = frame.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    let boundary = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    assert!(SourceGeneration::from_words([1, 2, 0]).is_err());
    assert_eq!(SourceGeneration::from_words(proof.source.words()).unwrap(), proof.source);
    let raw = Checkpoint::with_raw(boundary.clone(), Vec::new()).unwrap();
    assert_eq!(raw.raw_span(), Some((0, 2)));
    assert!(Checkpoint::with_raw(boundary, vec![("x".into(), Column::f64(vec![1.0]))]).is_err());
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![0.0; 4]), directive: Arc::new(()), reach,
        states: [Some(vec![4.0].try_into().unwrap()), Some(vec![3.0].try_into().unwrap())],
        anchors: Vec::new(), options, binding_key: key.clone(), source_binding: Some(proof.clone()),
    }).unwrap();
    frame.set_computed_checkpoint("y", Ok(raw.clone())).unwrap();
    let left = frame.rows(2, 4, &NoReplay).unwrap();
    assert_eq!(left.computed_checkpoint("y"), Some(&raw));
    assert_eq!(left.computed_state_binding("y", false), Some(&proof));
    let cropped = frame.rows(0, 3, &NoReplay).unwrap();
    assert!(cropped.computed_state_binding("y", false).is_none());
    assert!(!cropped.proves_checkpoint(&proof));
    assert_eq!(cropped.checkpoint_binding(key, options, 0, 3).unwrap().phase, CheckpointPhase::Forming);

    let rebuild = |carried| {
        DataFrame::new(left.names().to_vec(), left.columns().to_vec(), Some((**left.index()).clone())).unwrap()
            .with_continuation(carried, |_| Ok((Arc::new(()) as volas_core::Directive, reach)), |_, _| true)
    };
    let current = left.continuation().unwrap();
    assert_eq!(rebuild(current.clone()).unwrap().continuation().unwrap(), current);
    let mut bad = current.clone();
    bad.computed[0].state.as_mut().unwrap().binding.source = SourceGeneration::from_words([83, 59, 12]).unwrap();
    assert!(rebuild(bad).is_err());
    let mut bad = current;
    bad.source_history.spans.clear();
    assert!(rebuild(bad).is_err());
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
    let view = Buffer::from_shared_range(std::sync::Arc::new(slab), 1..2).unwrap();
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

#[test]
fn row_publication_requires_the_candidate_range_and_options_before_writing() {
    use std::sync::Arc;
    use volas_core::dataframe::CacheStates;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    frame.set_computed_column("y", Column::f64(vec![10.0, 20.0]), Arc::new(()), reach, key.clone(), options).unwrap();
    let tail = Column::f64(vec![21.0]);
    let rows = |proof| CachePublication::Rows {
        from: 1, tail: &tail, continues: false, states: CacheStates::Words([Some(vec![21.0]), None]),
        anchors: Vec::new(), pending: None, source_binding: proof,
    };
    let wrong_end = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let wrong_options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
    let wrong_options = frame.checkpoint_binding(key.clone(), wrong_options, 0, 2).unwrap();
    for proof in [None, Some(wrong_end), Some(wrong_options)] {
        assert!(frame.publish_computed("y", rows(proof)).is_err());
        assert_eq!(scalars(frame.column("y").unwrap()), [Scalar::F64(10.0), Scalar::F64(20.0)]);
        assert!(frame.computed_state_binding("y", false).is_none());
    }
    let expected = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    frame.publish_computed("y", rows(Some(expected.clone()))).unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&expected));
    assert_eq!(scalars(frame.column("y").unwrap()), [Scalar::F64(10.0), Scalar::F64(21.0)]);
}

#[test]
fn positional_append_keeps_proof_until_a_covered_cell_changes() {
    use std::sync::Arc;
    use volas_core::{CellWrite, CheckpointPhase};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = make(vec![1.0, 2.0]);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![10.0, 20.0]),
        directive: Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: [Some(vec![20.0].try_into().unwrap()), None],
        anchors: Vec::new(),
        options,
        binding_key: key.clone(),
        source_binding: Some(forming.clone()),
    }).unwrap();

    frame.append(&make(vec![3.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let closed = frame.computed_state_binding("y", false).unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    assert_eq!(closed.source, forming.source);
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(frame.proves_checkpoint(&appended));

    frame.check_writes(vec![CellWrite { col: 0, rows: vec![1], values: Column::f64(vec![4.0]) }])
        .unwrap().land();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert!(!frame.proves_checkpoint(&appended));
}

#[test]
fn same_label_append_revises_the_forming_row_before_sealing_it() {
    use std::sync::Arc;
    use volas_core::{CheckpointPhase, Index, IndexKind};
    let make = |labels: Vec<i64>, values| {
        let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let mut frame = make(vec![10, 20], vec![1.0, 0.0]);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();

    frame.append(&make(vec![20], vec![0.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    frame.append(&make(vec![20, 30], vec![-0.0, 3.0])).unwrap();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[1].to_bits(), (-0.0f64).to_bits());
    let revised = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert_eq!(revised.phase, CheckpointPhase::Closed);
    assert_ne!(revised.source, appended.source);
}

#[test]
fn folded_forming_row_keeps_proof_for_identical_validity_and_value_bits() {
    use std::sync::Arc;
    use volas_core::CombineOp;
    let make = |column| DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let mut frame = make(Column::f64(vec![nan]));
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let ops = [(0, 0, CombineOp::Replace)];
    let fold = |frame: &mut DataFrame, column| {
        frame.check_folded_row(&make(column), &ops).unwrap().land().unwrap();
    };
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    fold(&mut frame, Column::f64(vec![nan]));
    assert!(frame.proves_checkpoint(&forming));
    fold(&mut frame, Column::f64(vec![f64::from_bits(nan.to_bits() + 1)]));
    assert!(!frame.proves_checkpoint(&forming));
    let valid = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    fold(&mut frame, Column::na_of(DType::F64, 1).unwrap());
    assert!(!frame.proves_checkpoint(&valid));
    let missing = frame.checkpoint_binding(key, options, 0, 1).unwrap();
    fold(&mut frame, Column::na_of(DType::F64, 1).unwrap());
    assert!(frame.proves_checkpoint(&missing));
}

#[test]
fn refused_fold_range_append_preserves_source_history_and_refunds_budget() {
    use std::sync::Arc;
    use volas_core::{CombineOp, FoldLayout};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let incoming = make(vec![3.0]);
    let mut unedited = make(vec![1.0; 64]);
    let layout = FoldLayout::new(&unedited, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let bars = layout.admit(&unedited, &incoming).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut column_budget = MemoryBudget::host_default();
    let mut unedited_cache = None;
    bar.prepare_append_cached(&mut unedited, &mut unedited_cache).unwrap()
        .reserve(&mut column_budget).unwrap().land();
    let column_bytes = u64::try_from(column_budget.committed()).unwrap();
    assert!(column_bytes >= 64 * 8);

    let mut frame = make(vec![1.0; 64]);
    frame.replace_last_row(&make(vec![2.0]), 0).unwrap();
    let before = frame.continuation().unwrap().source_history;
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 64).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(column_bytes));
    let mut cache = None;
    assert!(matches!(
        bar.prepare_append_cached(&mut frame, &mut cache).unwrap().reserve(&mut budget),
        Err(VolasError::Memory(message)) if message.contains("source history")
    ));
    assert_eq!(budget.committed(), 0);
    assert!(cache.is_none());
    assert_eq!(frame.continuation().unwrap().source_history, before);
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[63], 2.0);
    assert_eq!(frame.index().len(), 64);
    assert!(frame.proves_checkpoint(&forming));

    let mut budget = MemoryBudget::host_default();
    bar.prepare_append_cached(&mut frame, &mut cache).unwrap().reserve(&mut budget).unwrap().land();
    assert!(frame.proves_checkpoint(&forming));
    assert!(frame.checkpoint_binding(key, options, 0, 65).is_ok());
}

#[test]
fn append_new_prices_a_fork_even_without_column_or_index_growth() {
    use std::sync::Arc;
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = make(0).try_clone().unwrap();
    let incoming = make(1);
    let before = frame.continuation().unwrap().source_history;
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));

    assert!(matches!(frame.append_new_with_budget(&incoming, Some(&mut budget)), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(frame.continuation().unwrap().source_history, before);
    assert_eq!(frame.index().len(), 1);
    assert!(frame.proves_checkpoint(&forming));

    frame.append_new_with_budget(&incoming, Some(&mut MemoryBudget::host_default())).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let appended = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    assert_ne!(appended.source, forming.source);
}

#[test]
fn dropping_a_reserved_raw_append_leaves_the_directory_unpublished() {
    use volas_core::{CombineOp, FoldLayout};
    let make = || DataFrame::from_columns(Vec::new(), Vec::new(), 1).unwrap();
    let mut raw = make().try_clone().unwrap();
    let incoming = make();
    let layout = FoldLayout::new(&raw, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let bars = layout.admit(&raw, &incoming).unwrap();
    let bar = bars.bar(0).unwrap();
    let before = raw.continuation().unwrap().source_history;
    let mut cached = None;
    let mut budget = MemoryBudget::host_default();

    let reserved = bar.prepare_append_cached(&mut raw, &mut cached).unwrap().reserve(&mut budget).unwrap();
    assert!(budget.committed() > 0);
    drop(reserved);
    assert!(cached.is_none());
    assert_eq!(raw.height(), 1);
    assert_eq!(raw.source_directory_bytes(), 0);
    assert_eq!(raw.continuation().unwrap().source_history, before);

    bar.prepare_append_cached(&mut raw, &mut cached).unwrap()
        .reserve(&mut MemoryBudget::host_default()).unwrap().land();
    let after = raw.continuation().unwrap().source_history;
    assert_eq!(after.generation_at(0), before.generation_at(0));
    assert_ne!(after.generation_at(1), after.generation_at(0));
    assert!(after.generation_at(1).is_some());
}

#[test]
fn forming_probe_charges_the_callers_budget_and_reuses_its_generation() {
    let frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    assert!(matches!(frame.forming_fold_probe_with_budget(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let mut budget = MemoryBudget::host_default();
    let probe = frame.forming_fold_probe_with_budget(&mut budget).unwrap();
    let proof = frame.checkpoint_binding("x".into(), IndicatorOptions::default(), 0, 2).unwrap();
    assert!(budget.committed() > 0);
    assert_eq!((probe.origin(), probe.height()), (1, 1));
    assert!(probe.proves_checkpoint(&proof));
}

#[test]
fn execution_slice_admits_the_directory_and_reports_it_as_resident() {
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = make(0).try_clone().unwrap();
    frame.append_new(&make(1)).unwrap();
    let before = frame.continuation().unwrap().source_history;
    let (slice, bytes) = frame.slice_data_for_execution(0, 2, None, 0).unwrap();
    assert!(bytes > 0);
    assert!(slice.source_directory_bytes() > 0);
    assert_eq!(bytes, slice.source_directory_bytes() + frame.index().slice_bytes(0, 2));
    assert_eq!(slice.continuation().unwrap().source_history, before);

    let resident = 64;
    let tight = execution_workspace(resident + bytes - 1);
    assert!(matches!(frame.slice_data_for_execution(0, 2, Some(tight), resident), Err(VolasError::Memory(_))));
    let exact = execution_workspace(resident + bytes);
    let (slice, charged) = frame.slice_data_for_execution(0, 2, Some(exact), resident).unwrap();
    assert_eq!(charged, bytes);
    assert_eq!(slice.continuation().unwrap().source_history, before);

    let index_bytes = frame.index().slice_bytes(1, 2);
    let inline = execution_workspace(index_bytes);
    let (slice, charged) = frame.slice_data_for_execution(1, 2, Some(inline), 0).unwrap();
    assert_eq!(charged, index_bytes);
    assert_eq!(slice.source_directory_bytes(), 0);
    assert_eq!(slice.continuation().unwrap().source_history.generation_at(1), before.generation_at(1));
}

#[test]
fn lead_materialization_spends_the_workspace_on_the_retained_directory() {
    use std::sync::Arc;
    use volas_core::dataframe::lead_frame_in;
    let make = |start, len| {
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; len])], Some(range_index(start, len))).unwrap()
    };
    let mut fragmented = make(0, 1);
    for start in 1..64 {
        fragmented = fragmented.try_clone().unwrap();
        fragmented.append_new(&make(start, 1)).unwrap();
    }
    let keep_lead = |mut frame: DataFrame| {
        frame.set_computed_column(
            "y", Column::f64(vec![1.0; 64]), Arc::new(()),
            Reach { lookback: 31, resume: 0, continuation: 0, history: History::Window },
            "y".into(), IndicatorOptions::default(),
        ).unwrap();
        let retained = frame.rows(32, 64, &NoReplay).unwrap();
        assert_eq!(retained.lead_rows(), 32);
        retained
    };
    let fragmented = keep_lead(fragmented);
    let contiguous = keep_lead(make(0, 64));
    let expected = fragmented.led(&fragmented, 32).unwrap();
    let directory = expected.source_directory_bytes();
    assert!(directory > 0);
    let limited = execution_workspace(directory - 1);
    assert!(lead_frame_in(&contiguous, 32, &limited, 0).is_ok());
    assert!(matches!(lead_frame_in(&fragmented, 32, &limited, 0), Err(VolasError::Memory(_))));

    let ample = execution_workspace(directory * 2);
    let led = lead_frame_in(&fragmented, 32, &ample, 0).unwrap();
    assert!(led.equals(&expected));
    assert_eq!(led.continuation().unwrap().source_history, expected.continuation().unwrap().source_history);
}

#[test]
fn borrowed_ring_snapshot_can_be_encoded_twice() {
    use std::sync::Arc;
    use volas_core::dataframe::{RingLayout, RingSnapshot, RingTail};

    const WIDTH: usize = 6;
    const LAYOUT: RingLayout = RingLayout { reach: 2, slots: 1, kernel_words: 1 };

    fn write_snapshot(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        let node = snapshot.node(0).unwrap();
        assert_eq!(node.count, 2);
        let tail = node.tails[0].unwrap();
        let mut validity = 0_u32;
        for (index, word) in words[..2].iter_mut().enumerate() {
            let value = tail.get(index).unwrap();
            *word = value.unwrap_or(0.0);
            validity |= u32::from(value.is_some()) << index;
        }
        words[2..4].copy_from_slice(node.positions);
        words[4] = f64::from(validity);
        words[5] = node.kernel[0];
    }

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        write_snapshot(snapshot, words);
        let mut second = [f64::INFINITY; WIDTH];
        write_snapshot(snapshot, &mut second);
        assert!(words.iter().zip(second).all(|(first, second)| first.to_bits() == second.to_bits()));
    }

    let make = |value| DataFrame::new(vec!["x".into()], vec![Column::f64(vec![value])], None).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0123);
    let mut frame = make(nan);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let binding = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![1.0]),
        directive: Arc::new(()),
        reach: Reach { lookback: 1, resume: 0, continuation: 2, history: History::Carried },
        states: [Some(vec![nan, 0.0, 0.0, 0.0, 1.0, 7.0].try_into().unwrap()), None],
        anchors: Vec::new(),
        options,
        binding_key: key,
        source_binding: Some(binding),
    }).unwrap();

    frame.append(&make(2.0)).unwrap();
    let published = frame.advance_computed("y", |data, session| {
        session.step_ring_words(data, &[LAYOUT], WIDTH, |words, seeds| {
            seeds[0].tails[0] = Some(RingTail::from_snapshot(&words[..1], &words[4..5]).ok()?);
            seeds[0].positions = &words[2..3];
            seeds[0].kernel = &words[5..];
            Some(())
        }, encode, |_, ring| {
            ring.push_row(0, 1, [None; 8])?;
            ring.operands(0).unwrap().next_kernel[0] = -0.0;
            Ok(Some(Scalar::F64(2.0)))
        }).map(drop)
    }).unwrap();
    assert_eq!(published, Some(Scalar::F64(2.0)));
    let words = frame.copy_computed_checkpoint_words("y").unwrap().unwrap();
    let expected = [nan, 0.0, 0.0, 1.0, 1.0, -0.0].map(f64::to_bits);
    assert_eq!(words.into_iter().map(f64::to_bits).collect::<Vec<_>>(), expected);
}

#[test]
fn rejected_incremental_kernel_step_preserves_both_queue_endpoints() {
    use std::sync::Arc;
    use volas_core::dataframe::{RingLayout, RingSnapshot, RingStep};

    const WIDTH: usize = 10;
    const LAYOUT: RingLayout = RingLayout { reach: 0, slots: 0, kernel_words: WIDTH };

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        words.copy_from_slice(snapshot.node(0).unwrap().kernel);
    }

    fn advance(
        frame: &mut DataFrame,
        update: impl FnOnce(&mut RingStep<'_>) -> volas_core::Result<Option<Scalar>>,
        reject: bool,
    ) -> volas_core::Result<Option<Scalar>> {
        frame.advance_computed("queue", |data, session| {
            session.step_ring_words(data, &[LAYOUT], WIDTH, |words, seeds| {
                seeds[0].kernel = words;
                Some(())
            }, encode, |_, ring| {
                ring.hold_row(0)?;
                update(ring)
            })?;
            if reject {
                return Err(VolasError::Value("reject queue update".into()));
            }
            Ok(())
        })
    }

    fn endpoints(frame: &DataFrame) -> [Vec<u64>; 2] {
        let (_, states) = frame.computed_tail("queue", 0).unwrap();
        states.map(|state| {
            state.unwrap().snapshot(0, &mut MemoryBudget::host_default()).unwrap()
                .iter().map(|word| word.to_bits()).collect()
        })
    }

    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = make(vec![3.0, -0.0, -1.0, -2.0]);
    let options = IndicatorOptions::default();
    let key: Arc<str> = Arc::from("queue");
    let binding = frame.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    // A full deque wrapped at slot three, with head, length and four (row, value) pairs.
    let seed: [f64; WIDTH] = [3.0, 4.0, 1.0, -0.0, 2.0, -1.0, 3.0, -2.0, 0.0, 3.0];
    frame.publish_computed("queue", CachePublication::Install {
        values: Column::f64(vec![3.0; 4]),
        directive: Arc::new(()),
        reach: Reach { lookback: 3, resume: 0, continuation: 4, history: History::Carried },
        states: [Some(seed.to_vec().try_into().unwrap()), None],
        anchors: Vec::new(), options, binding_key: key, source_binding: Some(binding),
    }).unwrap();

    frame.append(&make(vec![-3.0])).unwrap();
    assert_eq!(advance(&mut frame, |ring| {
        ring.operands_prefix(0, 2).unwrap().next_kernel[0] = 0.0;
        ring.set_kernel_word(0, 8, 4.0)?;
        ring.set_kernel_word(0, 9, -3.0)?;
        Ok(Some(Scalar::F64(-0.0)))
    }, false).unwrap(), Some(Scalar::F64(-0.0)));
    let last: [f64; WIDTH] = [0.0, 4.0, 1.0, -0.0, 2.0, -1.0, 3.0, -2.0, 4.0, -3.0];
    let original = [last.map(f64::to_bits).to_vec(), seed.map(f64::to_bits).to_vec()];
    assert_eq!(endpoints(&frame), original);

    let replace_queue = |ring: &mut RingStep<'_>| {
        ring.set_kernel_word(0, 0, 1.0)?;
        ring.set_kernel_word(0, 1, 1.0)?;
        for word in 2..WIDTH {
            ring.set_kernel_word(0, word, 0.0)?;
        }
        ring.set_kernel_word(0, 4, 5.0)?;
        ring.set_kernel_word(0, 5, 9.0)?;
        assert_eq!(ring.kernel_word(0, 5), Some(9.0));
        Ok(Some(Scalar::F64(9.0)))
    };
    frame.append(&make(vec![9.0])).unwrap();
    assert_eq!(advance(&mut frame, |ring| {
        replace_queue(ring)?;
        Ok(None)
    }, false).unwrap(), None);
    assert_eq!(endpoints(&frame), original);
    assert!(matches!(advance(&mut frame, replace_queue, true), Err(VolasError::Value(_))));
    assert_eq!(endpoints(&frame), original);
    assert_eq!(advance(&mut frame, replace_queue, false).unwrap(), Some(Scalar::F64(9.0)));
    let popped: [f64; WIDTH] = [1.0, 1.0, 0.0, 0.0, 5.0, 9.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(endpoints(&frame), [popped.map(f64::to_bits).to_vec(), original[0].clone()]);

    frame.replace_last_row(&make(vec![-4.0]), 0).unwrap();
    assert_eq!(advance(&mut frame, |ring| {
        assert_eq!(ring.kernel_word(0, 3).map(f64::to_bits), Some((-0.0_f64).to_bits()));
        ring.set_kernel_word(0, 2, 5.0)?;
        ring.set_kernel_word(0, 3, -4.0)?;
        let queue = ring.operands_prefix(0, 4).unwrap();
        assert_eq!(&*queue.next_kernel, &[0.0, 4.0, 5.0, -4.0]);
        queue.next_kernel[0] = 1.0;
        Ok(Some(Scalar::F64(-1.0)))
    }, false).unwrap(), Some(Scalar::F64(-1.0)));
    let retry: [f64; WIDTH] = [1.0, 4.0, 5.0, -4.0, 2.0, -1.0, 3.0, -2.0, 4.0, -3.0];
    assert_eq!(endpoints(&frame), [retry.map(f64::to_bits).to_vec(), original[0].clone()]);
}
