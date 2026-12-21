use super::{mask, scalars};
use volas_core::{
    reduce_scalars, Column, CombineOp, DType, DataFrame, MemoryBudget, NanPolicy, NumericFold,
    Reduction, ReductionOptions, Scalar, VolasError,
};

#[test]
fn ordered_extremes_share_prefix_and_whole_column_participation() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut str_res = budget.try_reserve(0, "str").unwrap();
    let text = Column::str_from_options_funded([Some("b"), Some("a"), None, Some("a"), Some("c")].into_iter(), &mut str_res).unwrap();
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
            let mut na_res = budget.try_reserve(0, "na").unwrap();
            let empty = Column::na_of_funded(source.dtype(), rows, &mut na_res).unwrap();
            assert_eq!(empty.arg_extreme_with_options(true, min_zero).unwrap(), None);
            let cumulative = empty.cumulatively_reduce_funded(Reduction::Min, min_zero, &budget).unwrap();
            assert_eq!(cumulative.dtype(), source.dtype());
            assert_eq!(cumulative.null_count(), rows);
        }

        let minimum = source.cumulatively_reduce_funded(Reduction::Min, min_two, &budget).unwrap();
        let expected = match source.dtype() {
            DType::Utf8 => Column::str_from_options_funded([None, Some("a"), None, Some("a"), Some("a")].into_iter(), &mut str_res).unwrap(),
            DType::Datetime => Column::datetime_with(vec![i64::MIN, epoch, i64::MIN, epoch, epoch], mask(&[false, true, false, true, true])).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(minimum.dtype(), source.dtype());
        assert_eq!(minimum.validity_mask(true).unwrap(), [false, true, false, true, true]);
        assert!(minimum.equals(&expected));
        let maximum = source.cumulatively_reduce_funded(Reduction::Max, skip_none, &budget).unwrap();
        let expected = match source.dtype() {
            DType::Utf8 => Column::str_from_options_funded([Some("b"), Some("b"), None, None, None].into_iter(), &mut str_res).unwrap(),
            DType::Datetime => Column::datetime_with(vec![epoch + 1, epoch + 1, i64::MIN, i64::MIN, i64::MIN], mask(&[true, true, false, false, false])).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(maximum.dtype(), source.dtype());
        assert_eq!(maximum.validity_mask(true).unwrap(), [true, true, false, false, false]);
        assert!(maximum.equals(&expected));

        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(source.cumulatively_reduce_funded(Reduction::Max, defaults, &tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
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
    let budget = MemoryBudget::tracked_with_quantum(1);
    let defaults = ReductionOptions::default();
    let mut na_res = budget.try_reserve(0, "na").unwrap();
    let empty = Column::na_of_funded(DType::F32, 2, &mut na_res).unwrap();
    assert_eq!(empty.reduce_funded(Reduction::Sum, defaults, &budget).unwrap(), Scalar::NA(DType::F32));
    let identity = ReductionOptions { min_count: 0, ..defaults };
    assert_eq!(empty.reduce_funded(Reduction::Sum, identity, &budget).unwrap(), Scalar::F32(0.0));
    assert_eq!(empty.reduce_funded(Reduction::Prod, identity, &budget).unwrap(), Scalar::F32(1.0));
    let float = Column::f64(vec![1e308, 3.0, -1e308]);
    assert_eq!(float.reduce_funded(Reduction::Sum, defaults, &budget).unwrap(), Scalar::F64(3.0));
    let ints = Column::i64(vec![9_007_199_254_740_993, 2]);
    assert_eq!(ints.reduce_funded(Reduction::Sum, defaults, &budget).unwrap(), Scalar::I64(9_007_199_254_740_995));
    let nans = Column::f64_with(vec![3.0, f64::NAN, f64::NAN, 1.0], mask(&[true, false, true, true])).unwrap();
    assert_eq!(nans.count(), 3);
    assert!(matches!(nans.reduce_funded(Reduction::Min, defaults, &budget).unwrap(), Scalar::F64(x) if x.is_nan()));
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(nans.reduce_funded(Reduction::Mean, omit, &budget).unwrap(), Scalar::F64(2.0));
    assert_eq!(scalars(&nans.cumulatively_reduce_funded(Reduction::Sum, omit, &budget).unwrap()),
        [Scalar::F64(3.0), Scalar::NA(DType::F64), Scalar::NA(DType::F64), Scalar::F64(4.0)]);
    let paired = Column::f64_with(vec![4.0, 0.0, 0.0, 2.0], mask(&[true, false, false, true])).unwrap();
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert_eq!(nans.paired_reduce_funded(&paired, Reduction::Cov { ddof: 1 }, raise, &budget).unwrap(), Scalar::F64(2.0));
    assert!(matches!(nans.reduce_funded(Reduction::Sum, raise, &budget), Err(VolasError::Value(_))));
    let mut fold = NumericFold::new_funded(DType::F64, Reduction::Sum, raise, &budget).unwrap();
    fold.push_funded(Scalar::F64(3.0), &budget).unwrap();
    assert_eq!(fold.count(), 1);
    assert_eq!(fold.finish_funded(&budget).unwrap(), Scalar::F64(3.0));
    fold.push_funded(Scalar::F64(f64::NAN), &budget).unwrap();
    assert_eq!(fold.count(), 2);
    assert!(matches!(fold.finish_funded(&budget), Err(VolasError::Value(_))));
}

#[test]
fn reduction_matrix_preserves_na_and_applies_nan_policy_to_valid_values() {
    let budget = MemoryBudget::tracked_with_quantum(1);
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
        assert_eq!(ints.reduce_funded(op, defaults, &budget).unwrap(), int_result);
        assert!(matches!(floats.reduce_funded(op, defaults, &budget).unwrap(), Scalar::F64(x) if x.is_nan()));
        assert_eq!(floats.reduce_funded(op, omit, &budget).unwrap(), Scalar::F64(omit_result));
        assert!(matches!(floats.reduce_funded(op, raise, &budget), Err(VolasError::Value(_))));
    }

    let infinite = Column::f64(vec![1.0, f64::INFINITY, 3.0]);
    let other = Column::f64(vec![1.0, 2.0, 3.0]);
    let pair_df = DataFrame::new(vec!["a".into(), "b".into()], vec![infinite, other], None).unwrap();
    for op in [Reduction::Cov { ddof: 1 }, Reduction::Corr] {
        let mat = pair_df.pairwise_funded(op, raise, &budget).unwrap();
        assert!(matches!(mat.columns()[1].numeric_scalar_at(0).unwrap(),
            Scalar::F64(value) if value.is_nan()));
    }
}

#[test]
fn cloned_fold_resumes_from_exact_state_under_the_budget() {
    let options = ReductionOptions { min_count: 3, ..ReductionOptions::default() };
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut fold = NumericFold::new_funded(DType::F64, Reduction::Sum, options, &budget).unwrap();
    fold.push_funded(Scalar::F64(1e308), &budget).unwrap();
    fold.push_funded(Scalar::F64(3.0), &budget).unwrap();
    assert_eq!(fold.finish_funded(&budget).unwrap(), Scalar::NA(DType::F64));

    let probe = MemoryBudget::tracked_with_quantum(1);
    let probed = fold.try_clone_funded(&probe).unwrap();
    let bytes = probe.report().reserved_bytes;
    assert!(bytes > 0);
    drop(probed);
    assert_eq!(probe.report().reserved_bytes, 0);

    let too_small = MemoryBudget::with_cap_and_quantum(bytes - 1, 1);
    assert!(matches!(fold.try_clone_funded(&too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.report().reserved_bytes, 0);
    assert!(too_small.report().refusal_count >= 1);

    let exact_budget = MemoryBudget::with_cap_and_quantum(bytes, 1);
    let mut copy = fold.try_clone_funded(&exact_budget).unwrap();
    assert_eq!(exact_budget.report().reserved_bytes, bytes);
    assert_eq!(copy.count(), 2);
    copy.push_funded(Scalar::F64(-1e308), &exact_budget).unwrap();
    assert_eq!(copy.finish_funded(&exact_budget).unwrap(), Scalar::F64(3.0));
    assert_eq!(fold.count(), 2);
    assert_eq!(fold.finish_funded(&budget).unwrap(), Scalar::NA(DType::F64));
    drop(copy);
    assert_eq!(exact_budget.report().reserved_bytes, 0);
}

#[test]
fn cloned_extremes_preserve_the_candidate_and_its_missing_states() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let defaults = ReductionOptions::default();
    let mut min = NumericFold::new_funded(DType::I64, Reduction::Min, defaults, &budget).unwrap();
    min.push_funded(Scalar::I64(i64::MIN), &budget).unwrap();
    let mut copy = min.try_clone_funded(&budget).unwrap();
    copy.push_funded(Scalar::I64(0), &budget).unwrap();
    assert_eq!(copy.finish_funded(&budget).unwrap(), Scalar::I64(i64::MIN));

    for (missing, options) in [
        (Scalar::NA(DType::F32), ReductionOptions { skipna: false, ..defaults }),
        (Scalar::F32(f32::NAN), defaults),
    ] {
        let mut max = NumericFold::new_funded(DType::F32, Reduction::Max, options, &budget).unwrap();
        max.push_funded(missing, &budget).unwrap();
        let mut copy = max.try_clone_funded(&budget).unwrap();
        copy.push_funded(Scalar::F32(1.0), &budget).unwrap();
        match missing {
            Scalar::NA(_) => {
                assert_eq!(copy.count(), 1);
                assert_eq!(copy.finish_funded(&budget).unwrap(), Scalar::NA(DType::F32));
            }
            _ => {
                assert_eq!(copy.count(), 2);
                assert!(matches!(copy.finish_funded(&budget).unwrap(), Scalar::F32(x) if x.is_nan()));
            }
        }
    }
}

#[test]
fn cloned_buffered_fold_prices_values_and_keeps_the_buffers_independent() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut fold = NumericFold::new_funded(DType::F64, Reduction::Median, ReductionOptions::default(), &budget).unwrap();
    fold.push_funded(Scalar::F64(2.0), &budget).unwrap();
    fold.push_funded(Scalar::F64(4.0), &budget).unwrap();

    let probe = MemoryBudget::tracked_with_quantum(1);
    let probed = fold.try_clone_funded(&probe).unwrap();
    let bytes = probe.report().reserved_bytes;
    assert_eq!(bytes, (2 * size_of::<f64>()) as u64);
    drop(probed);
    assert_eq!(probe.report().reserved_bytes, 0);

    let too_small = MemoryBudget::with_cap_and_quantum(bytes - 1, 1);
    assert!(matches!(fold.try_clone_funded(&too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.report().reserved_bytes, 0);
    assert!(too_small.report().refusal_count >= 1);
    let exact_budget = MemoryBudget::with_cap_and_quantum(bytes, 1);
    let copy = fold.try_clone_funded(&exact_budget).unwrap();
    let finish_budget = MemoryBudget::with_cap_and_quantum(bytes + 80, 1);
    assert_eq!(copy.finish_funded(&finish_budget).unwrap(), Scalar::F64(3.0));
    fold.push_funded(Scalar::F64(9.0), &budget).unwrap();
    assert_eq!(fold.finish_funded(&budget).unwrap(), Scalar::F64(4.0));
    assert_eq!(copy.count(), 2);
    assert_eq!(copy.finish_funded(&finish_budget).unwrap(), Scalar::F64(3.0));
    drop(copy);
    assert_eq!(exact_budget.report().reserved_bytes, 0);
}

#[test]
fn scalar_reductions_classify_na_and_nan_before_precision_checks() {
    let budget = MemoryBudget::with_cap_and_quantum(0, 1);
    let defaults = ReductionOptions::default();
    let large = Scalar::I64(i64::MAX);
    let missing = Scalar::NA(DType::F64);
    let nan = Scalar::F32(f32::NAN);
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..defaults };
    assert_eq!(reduce_scalars(&[large, missing, nan], Reduction::Sum, omit, &budget).unwrap(), large);
    assert!(matches!(
        reduce_scalars(&[large, nan], Reduction::Sum, defaults, &budget).unwrap(),
        Scalar::F64(x) if x.is_nan()
    ));
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..defaults };
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F64(2.0), nan], Reduction::Sum, raise, &budget),
        Err(VolasError::Value(_))
    ));
    let skipna = ReductionOptions { skipna: false, ..defaults };
    assert_eq!(
        reduce_scalars(&[large, missing], Reduction::Sum, skipna, &budget).unwrap(),
        Scalar::NA(DType::I64)
    );
    let minimum = ReductionOptions { min_count: 3, ..defaults };
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F32(2.0)], Reduction::Sum, minimum, &budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        reduce_scalars(&[large, Scalar::F64(f64::INFINITY)], Reduction::Var { ddof: 1 }, defaults, &budget).unwrap(),
        Scalar::F64(x) if x.is_nan()
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn scalar_reductions_promote_participants_and_check_required_conversions() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let options = ReductionOptions::default();
    let narrow = [Scalar::F32(3.0), Scalar::NA(DType::F64)];
    assert_eq!(reduce_scalars(&narrow, Reduction::Sum, options, &budget).unwrap(), Scalar::F32(3.0));
    let mixed = [Scalar::I32(7), Scalar::F32(3.5)];
    assert_eq!(reduce_scalars(&mixed, Reduction::Sum, options, &budget).unwrap(), Scalar::F64(10.5));
    assert_eq!(reduce_scalars(&mixed, Reduction::Median, options, &budget).unwrap(), Scalar::F64(5.25));
    assert_eq!(budget.report().reserved_bytes, 0);
    let large = [Scalar::I64(i64::MAX), Scalar::F32(1.0)];
    assert!(matches!(reduce_scalars(&large, Reduction::Sum, options, &budget), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(reduce_scalars(&large, Reduction::Min, options, &budget).unwrap(), Scalar::F64(1.0));
    assert!(matches!(reduce_scalars(&large, Reduction::Max, options, &budget), Err(VolasError::PrecisionLoss(_))));
    let identity = ReductionOptions { min_count: 0, ..options };
    assert_eq!(reduce_scalars(&[Scalar::NA(DType::F32)], Reduction::Prod, identity, &budget).unwrap(), Scalar::F32(1.0));
}

#[test]
fn selection_and_numeric_folds_report_same_raise_error_on_valid_nan() {
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let expected = VolasError::Value("reduction input contains NaN".into());
    let budget = MemoryBudget::tracked_with_quantum(1);
    for source in [Column::f64(vec![1.0, f64::NAN, 3.0]), Column::f32(vec![1.0, f32::NAN, 3.0])] {
        let first_err = source.reduce_selection_funded(CombineOp::Keep, &[0, 1, 2], raise, &budget).unwrap_err();
        let last_err = source.reduce_selection_funded(CombineOp::Replace, &[0, 1, 2], raise, &budget).unwrap_err();
        let max_err = source.reduce_selection_funded(CombineOp::Max, &[0, 1, 2], raise, &budget).unwrap_err();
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
    let pair_df = DataFrame::new(vec!["a".into(), "b".into()], vec![col.clone(), rev], None).unwrap();
    let paired_cap = (col.len() * 2 * size_of::<f64>()) as u64;
    for op in [Reduction::Corr, Reduction::Cov { ddof: 1 }] {
        let tight = MemoryBudget::with_cap_and_quantum(paired_cap, 1);
        let err = pair_df.pairwise_funded(op, opts, &tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{op:?}: unexpected {err:?}");
        assert_eq!(tight.report().reserved_bytes, 0, "{op:?} leaked budget on spill refusal");
        assert!(tight.report().refusal_count >= 1);

        let ample = MemoryBudget::tracked_with_quantum(1);
        let out = pair_df.pairwise_funded(op, opts, &ample).unwrap();
        assert!(matches!(out.columns()[1].numeric_scalar_at(0).unwrap(), Scalar::F64(_)));
        drop(out);
        assert_eq!(ample.report().reserved_bytes, 0);
    }

    // Unary moment reductions: exact input copy (36 * 8 = 288B) leaves 0B for spill.
    let unary_cap = (col.len() * size_of::<f64>()) as u64;
    for op in [
        Reduction::Var { ddof: 1 },
        Reduction::Std { ddof: 1 },
        Reduction::Sem { ddof: 1 },
        Reduction::Skew,
        Reduction::Kurt,
    ] {
        let tight = MemoryBudget::with_cap_and_quantum(unary_cap, 1);
        let err = col.reduce_funded(op, opts, &tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{op:?}: unexpected {err:?}");
        assert_eq!(tight.report().reserved_bytes, 0, "{op:?} leaked budget on spill refusal");
        assert!(tight.report().refusal_count >= 1);

        let ample = MemoryBudget::tracked_with_quantum(1);
        assert!(matches!(col.reduce_funded(op, opts, &ample).unwrap(), Scalar::F64(_)));
        assert_eq!(ample.report().reserved_bytes, 0);
    }
}
