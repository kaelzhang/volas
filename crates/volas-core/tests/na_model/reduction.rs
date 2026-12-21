use super::{mask, scalars};
use volas_core::{
    reduce_scalars, BudgetLedgerHandle, Column, CombineOp, DType, MemoryBudget, NanPolicy,
    NumericFold, Reduction, ReductionOptions, Scalar, VolasError,
};

#[test]
fn ordered_extremes_share_prefix_and_whole_column_participation() {
    let mut budget = MemoryBudget::tracked();
    let text = Column::str_from_options_in_budget([Some("b"), Some("a"), None, Some("a"), Some("c")].map(|v| v.map(str::to_owned)), &mut budget).unwrap();
    let epoch = 9_007_199_254_740_992;
    let dates = Column::datetime_with(vec![epoch + 1, epoch, i64::MIN, epoch, epoch + 2], mask(&[true, true, false, true, true])).unwrap();
    let defaults = ReductionOptions::default();
    let skip_none = ReductionOptions { skipna: false, ..defaults };
    let min_two = ReductionOptions { min_count: 2, ..defaults };
    let min_five = ReductionOptions { min_count: 5, ..defaults };
    let min_zero = ReductionOptions { min_count: 0, ..defaults };

    for source in [&text, &dates] {
        assert_eq!(source.arg_extreme_with_options(false, min_two).unwrap(), Some(1));
        assert_eq!(source.arg_extreme_with_options(true, defaults).unwrap(), Some(4));
        assert_eq!(source.arg_extreme_with_options(true, skip_none).unwrap(), None);
        assert_eq!(source.arg_extreme_with_options(false, min_five).unwrap(), None);
        for rows in [0, 2] {
            let empty = Column::na_of_in_budget(source.dtype(), rows, &mut budget).unwrap();
            assert_eq!(empty.arg_extreme_with_options(true, min_zero).unwrap(), None);
            let cumulative = empty.cumulatively_reduce(Reduction::Min, min_zero, &mut budget).unwrap();
            assert_eq!(cumulative.dtype(), source.dtype());
            assert_eq!(cumulative.null_count(), rows);
        }

        let minimum = source.cumulatively_reduce(Reduction::Min, min_two, &mut budget).unwrap();
        let expected = match source.dtype() {
            DType::Utf8 => Column::str_from_options_in_budget([None, Some("a".into()), None, Some("a".into()), Some("a".into())], &mut budget).unwrap(),
            DType::Datetime => Column::datetime_with(vec![i64::MIN, epoch, i64::MIN, epoch, epoch], mask(&[false, true, false, true, true])).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(minimum.dtype(), source.dtype());
        assert_eq!(minimum.validity_mask(true).unwrap(), [false, true, false, true, true]);
        assert!(minimum.equals(&expected));
        let maximum = source.cumulatively_reduce(Reduction::Max, skip_none, &mut budget).unwrap();
        let expected = match source.dtype() {
            DType::Utf8 => Column::str_from_options_in_budget([Some("b".into()), Some("b".into()), None, None, None], &mut budget).unwrap(),
            DType::Datetime => Column::datetime_with(vec![epoch + 1, epoch + 1, i64::MIN, i64::MIN, i64::MIN], mask(&[true, true, false, false, false])).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(maximum.dtype(), source.dtype());
        assert_eq!(maximum.validity_mask(true).unwrap(), [true, true, false, false, false]);
        assert!(maximum.equals(&expected));

        let tight_h = BudgetLedgerHandle::with_cap(0);
        let mut tight = tight_h.open_budget();
        assert!(matches!(source.cumulatively_reduce(Reduction::Max, defaults, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight_h.committed(), 0);
    }
}

#[test]
fn extreme_positions_respect_numeric_nan_policy_and_first_ties() {
    let source = Column::f64(vec![2.0, f64::NAN, 2.0, 1.0]);
    let defaults = ReductionOptions::default();
    assert_eq!(source.arg_extreme_with_options(true, defaults).unwrap(), None);
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(source.arg_extreme_with_options(true, omit).unwrap(), Some(0));
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert!(matches!(source.arg_extreme_with_options(true, raise), Err(VolasError::Value(_))));
}

#[test]
fn arg_extreme_with_options_propagates_valid_nan_and_ignores_masked_nan() {
    let with_nan = Column::f64(vec![2.0, f64::NAN, 3.0]);
    let with_nan_f32 = Column::f32(vec![2.0, f32::NAN, 3.0]);
    let masked = Column::f64_with(vec![f64::NAN, 2.0, 3.0], mask(&[false, true, true])).unwrap();
    let defaults = ReductionOptions::default();
    assert_eq!(with_nan.arg_extreme_with_options(true, defaults).unwrap(), None);
    assert_eq!(with_nan.arg_extreme_with_options(false, defaults).unwrap(), None);
    assert_eq!(with_nan_f32.arg_extreme_with_options(true, defaults).unwrap(), None);
    assert_eq!(with_nan_f32.arg_extreme_with_options(false, defaults).unwrap(), None);
    assert_eq!(masked.arg_extreme_with_options(true, defaults).unwrap(), Some(2));
    assert_eq!(masked.arg_extreme_with_options(false, defaults).unwrap(), Some(1));
}

#[test]
fn reductions_distinguish_empty_identity_nan_and_exact_integer_results() {
    let mut budget = MemoryBudget::tracked();
    let defaults = ReductionOptions::default();
    let empty = Column::na_of_in_budget(DType::F32, 2, &mut budget).unwrap();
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
    assert_eq!(fold.count(), 1);
    assert_eq!(fold.finish_in_budget(&mut budget).unwrap(), Scalar::F64(3.0));
    fold.push(Scalar::F64(f64::NAN), &mut budget).unwrap();
    assert_eq!(fold.count(), 2);
    assert!(matches!(fold.finish_in_budget(&mut budget), Err(VolasError::Value(_))));
}

#[test]
fn reduction_matrix_preserves_na_and_applies_nan_policy_to_valid_values() {
    let mut budget = MemoryBudget::tracked();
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
    let mut budget = MemoryBudget::tracked();
    let mut fold = NumericFold::new(DType::F64, Reduction::Sum, options, &mut budget).unwrap();
    fold.push(Scalar::F64(1e308), &mut budget).unwrap();
    fold.push(Scalar::F64(3.0), &mut budget).unwrap();
    assert_eq!(fold.finish_in_budget(&mut budget).unwrap(), Scalar::NA(DType::F64));

    let bytes = u64::try_from(fold.clone_bytes()).unwrap();
    let too_small_h = BudgetLedgerHandle::with_cap(bytes - 1);
    let mut too_small = too_small_h.open_budget();
    assert!(matches!(fold.try_clone_in(&mut too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small_h.committed(), 0);

    let exact_h = BudgetLedgerHandle::with_cap(bytes);
    let mut exact_budget = exact_h.open_budget();
    let mut copy = fold.try_clone_in(&mut exact_budget).unwrap();
    assert_eq!(exact_h.committed(), u128::from(bytes));
    assert_eq!(copy.count(), 2);
    copy.push(Scalar::F64(-1e308), &mut exact_budget).unwrap();
    assert_eq!(copy.finish_in_budget(&mut exact_budget).unwrap(), Scalar::F64(3.0));
    assert_eq!(fold.count(), 2);
    assert_eq!(fold.finish_in_budget(&mut budget).unwrap(), Scalar::NA(DType::F64));
}

#[test]
fn cloned_extremes_preserve_the_candidate_and_its_missing_states() {
    let mut budget = MemoryBudget::tracked();
    let defaults = ReductionOptions::default();
    let mut min = NumericFold::new(DType::I64, Reduction::Min, defaults, &mut budget).unwrap();
    min.push(Scalar::I64(i64::MIN), &mut budget).unwrap();
    let mut copy = min.try_clone_in(&mut budget).unwrap();
    copy.push(Scalar::I64(0), &mut budget).unwrap();
    assert_eq!(copy.finish_in_budget(&mut budget).unwrap(), Scalar::I64(i64::MIN));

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
                assert_eq!(copy.finish_in_budget(&mut budget).unwrap(), Scalar::NA(DType::F32));
            }
            _ => {
                assert_eq!(copy.count(), 2);
                assert!(matches!(copy.finish_in_budget(&mut budget).unwrap(), Scalar::F32(x) if x.is_nan()));
            }
        }
    }
}

#[test]
fn cloned_buffered_fold_prices_values_and_keeps_the_buffers_independent() {
    let mut budget = MemoryBudget::tracked();
    let mut fold = NumericFold::new(DType::F64, Reduction::Median, ReductionOptions::default(), &mut budget).unwrap();
    fold.push(Scalar::F64(2.0), &mut budget).unwrap();
    fold.push(Scalar::F64(4.0), &mut budget).unwrap();

    let bytes = u64::try_from(fold.clone_bytes()).unwrap();
    let too_small_h = BudgetLedgerHandle::with_cap(bytes - 1);
    let mut too_small = too_small_h.open_budget();
    assert!(matches!(fold.try_clone_in(&mut too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small_h.committed(), 0);
    let mut exact_budget = MemoryBudget::with_cap(bytes);
    let copy = fold.try_clone_in(&mut exact_budget).unwrap();
    let mut finish_budget = MemoryBudget::with_cap(bytes + 80);
    assert_eq!(copy.finish_in_budget(&mut finish_budget).unwrap(), Scalar::F64(3.0));
    fold.push(Scalar::F64(9.0), &mut budget).unwrap();
    assert_eq!(fold.finish_in_budget(&mut budget).unwrap(), Scalar::F64(4.0));
    assert_eq!(copy.count(), 2);
    assert_eq!(copy.finish_in_budget(&mut finish_budget).unwrap(), Scalar::F64(3.0));
}

#[test]
fn scalar_reductions_classify_na_and_nan_before_precision_checks() {
    let budget_h = BudgetLedgerHandle::with_cap(0);
    let mut budget = budget_h.open_budget();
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
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F32(2.0)], Reduction::Sum, minimum, &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F64(f64::INFINITY)], Reduction::Var { ddof: 1 }, defaults, &mut budget).unwrap(),
        Scalar::F64(x) if x.is_nan()
    ));
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn scalar_reductions_promote_participants_and_check_required_conversions() {
    let budget_h = BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    let options = ReductionOptions::default();
    let narrow = [Scalar::F32(3.0), Scalar::NA(DType::F64)];
    assert_eq!(reduce_scalars(&narrow, Reduction::Sum, options, &mut budget).unwrap(), Scalar::F32(3.0));
    let mixed = [Scalar::I32(7), Scalar::F32(3.5)];
    assert_eq!(reduce_scalars(&mixed, Reduction::Sum, options, &mut budget).unwrap(), Scalar::F64(10.5));
    assert_eq!(reduce_scalars(&mixed, Reduction::Median, options, &mut budget).unwrap(), Scalar::F64(5.25));
    assert_eq!(budget_h.committed(), 0);
    let large = [Scalar::I64(i64::MAX), Scalar::F32(1.0)];
    assert!(matches!(reduce_scalars(&large, Reduction::Sum, options, &mut budget), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(reduce_scalars(&large, Reduction::Min, options, &mut budget).unwrap(), Scalar::F64(1.0));
    assert!(matches!(reduce_scalars(&large, Reduction::Max, options, &mut budget), Err(VolasError::PrecisionLoss(_))));
    let identity = ReductionOptions { min_count: 0, ..options };
    assert_eq!(reduce_scalars(&[Scalar::NA(DType::F32)], Reduction::Prod, identity, &mut budget).unwrap(), Scalar::F32(1.0));
}

#[test]
fn selection_and_numeric_folds_report_same_raise_error_on_valid_nan() {
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let expected = VolasError::Value("reduction input contains NaN".into());
    let mut budget = MemoryBudget::tracked();
    for source in [Column::f64(vec![1.0, f64::NAN, 3.0]), Column::f32(vec![1.0, f32::NAN, 3.0])] {
        let first_err = source.reduce_selection_in_budget(CombineOp::Keep, &[0, 1, 2], raise, &mut budget).unwrap_err();
        let last_err = source.reduce_selection_in_budget(CombineOp::Replace, &[0, 1, 2], raise, &mut budget).unwrap_err();
        let max_err = source.reduce_selection_in_budget(CombineOp::Max, &[0, 1, 2], raise, &mut budget).unwrap_err();
        assert_eq!(first_err, expected);
        assert_eq!(last_err, expected);
        assert_eq!(max_err, expected);
        assert_eq!(first_err, max_err);
    }
}

#[test]
fn moment_reductions_refuse_when_spill_exceeds_budget() {
    // 36 disjoint binades force exact-expansion heap spill in volas_numeric::moments.
    let wide_gap: Vec<f64> = (-18..18).map(|k| 2.0f64.powi(k * 54)).collect();
    let wide_rev: Vec<f64> = wide_gap.iter().rev().copied().collect();
    let col = Column::f64(wide_gap);
    let rev = Column::f64(wide_rev);
    let opts = ReductionOptions::default();

    // Paired reductions (Corr, Cov): exact cap for left+right (36 * 2 * 8 = 576B) leaves 0B for spill.
    let paired_cap = (col.len() * 2 * size_of::<f64>()) as u64;
    for op in [Reduction::Corr, Reduction::Cov { ddof: 1 }] {
        let tight_h = BudgetLedgerHandle::with_cap(paired_cap);
        let mut tight = tight_h.open_budget();
        let err = col.reduce(op, Some(&rev), opts, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{op:?}: unexpected {err:?}");
        assert_eq!(tight_h.committed(), 0, "{op:?} leaked budget on spill refusal");

        let ample_h = BudgetLedgerHandle::tracked();
        let mut ample = ample_h.open_budget();
        assert!(matches!(col.reduce(op, Some(&rev), opts, &mut ample).unwrap(), Scalar::F64(_)));
        assert_eq!(ample_h.committed(), 0);
    }

    // Unary moment reductions: capacity grows 0->4->8->16->32->64 (64 * 2 * 8 = 1024B) leaving 0B for spill.
    let unary_cap = (64 * 2 * size_of::<f64>()) as u64;
    for op in [
        Reduction::Var { ddof: 1 },
        Reduction::Std { ddof: 1 },
        Reduction::Sem { ddof: 1 },
        Reduction::Skew,
        Reduction::Kurt,
    ] {
        let tight_h = BudgetLedgerHandle::with_cap(unary_cap);
        let mut tight = tight_h.open_budget();
        let err = col.reduce(op, None, opts, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{op:?}: unexpected {err:?}");
        assert_eq!(tight_h.committed(), 0, "{op:?} leaked budget on spill refusal");

        let ample_h = BudgetLedgerHandle::tracked();
        let mut ample = ample_h.open_budget();
        assert!(matches!(col.reduce(op, None, opts, &mut ample).unwrap(), Scalar::F64(_)));
        assert_eq!(ample_h.committed(), 0);
    }
}
