//! Core admission, bounds, write-domain, datetime, and reduction invariants.

use volas_core::index::SharedIndex;
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[path = "support/allocation.rs"]
mod allocation;


use volas_core::column::fold::ColumnFold;
use volas_core::column::join::ColumnSegment;
use volas_core::column::selection::{Keep, Selection};
use volas_core::datetime::{
    locate_ns_in_tz, parse_freq_ns, parse_ns, rescale_exact, TextInstant, TextInstantCmp, TimeUnit,
};
use volas_core::numeric::f16_bits_to_f64;
use volas_core::{
    explicit_infinity,
    reduce_bool_scalars, reduce_scalars, BoolReduction, CastTarget, CellWrite,
    CmpOp, Column, CombineOp, DType, DataFrame, DuplicateKeep, Index, IndexKind,
    MemoryBudget, PeriodGranularity, Reduction, ReductionOptions, Replacement,
    RowGroups, Scalar, Series, Tz,
    Validity, VolasError,
};

fn sample_column(dtype: DType) -> Column {
    match dtype {
        DType::F64 => Column::f64(vec![1.0]),
        DType::F32 => Column::f32(vec![1.0]),
        DType::Bool => Column::bool(vec![true]),
        DType::I64 => Column::i64(vec![1]),
        DType::I32 => Column::i32(vec![1]),
        DType::Datetime => Column::datetime(vec![0]).unwrap(),
        DType::Utf8 => Column::str(vec!["a".into()]),
    }
}

#[test]
fn over_budget_for_spill_reports_real_budget_cap() {
    let budget = MemoryBudget::with_cap_and_quantum(1024, 1);
    let _held = budget.try_reserve(800, "spill test").unwrap();
    let err = budget.spill_refusal_error("rolling spill");
    drop(_held);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(
        matches!(err, VolasError::Memory(ref msg) if msg.message.contains("1024 bytes") && msg.message.contains("rolling spill")),
        "expected real budget cap 1024 in message, got {err:?}"
    );
}

#[test]
fn column_reduce_var_and_corr_spill_errors_report_real_budget_cap() {
    // 36 disjoint binades (> QUAD_SPAN and > Partials::INLINE) force exact/wide
    // expansion heap spill in both Var (`try_dispersion`) and Corr (`try_corr`).
    let wide_gap: Vec<f64> = (-18..18).map(|k| 2.0f64.powi(k * 54)).collect();
    let wide_rev: Vec<f64> = wide_gap.iter().rev().copied().collect();
    let rows = wide_gap.len();
    let left = Column::f64(wide_gap);
    let right = Column::f64(wide_rev);

    let var_cap = (rows * std::mem::size_of::<f64>()) as u64;
    let var_budget = MemoryBudget::with_cap_and_quantum(var_cap, 1);
    let var_err = left
        .reduce_funded(Reduction::Var { ddof: 0 }, ReductionOptions::default(), &var_budget)
        .unwrap_err();
    let var_cap_label = format!("{var_cap} bytes");
    assert!(
        matches!(
            var_err,
            VolasError::Memory(ref msg)
                if msg.message.contains(&var_cap_label) && msg.message.contains("reduction moment spill")
        ),
        "expected real budget cap {var_cap} in Var spill error, got {var_err:?}"
    );
    assert_eq!(var_budget.report().reserved_bytes, 0);

    let df = DataFrame::new(vec!["l".into(), "r".into()], vec![left, right], None).unwrap();
    let corr_cap = (2 * std::mem::size_of::<String>()
        + 2
        + 2 * std::mem::size_of::<&Column>()
        + 2 * std::mem::size_of::<Column>()
        + 2 * std::mem::size_of::<f64>()
        + 2 * rows * std::mem::size_of::<f64>()) as u64;
    let corr_budget = MemoryBudget::with_cap_and_quantum(corr_cap, 1);
    let corr_err = df
        .pairwise_funded(Reduction::Corr, ReductionOptions::default(), &corr_budget)
        .unwrap_err();
    let cap_label = format!("{corr_cap} bytes");
    assert!(
        matches!(
            corr_err,
            VolasError::Memory(ref msg)
                if msg.message.contains(&cap_label) && msg.message.contains("paired reduction spill")
        ),
        "expected real budget cap {corr_cap} in Corr spill error, got {corr_err:?}"
    );
    assert_eq!(corr_budget.report().reserved_bytes, 0);
}

#[test]
fn row_groups_distinguishes_empty_group_from_out_of_bounds_index() {
    // Empty groups are structural shape errors.
    let (group_idx, err) = RowGroups::new(&[vec![0], vec![]], 2).err().unwrap();
    assert_eq!(group_idx, 1);
    assert!(matches!(err, VolasError::Shape(_)), "expected Shape for empty group, got {err:?}");

    let (group_idx, err) = RowGroups::single(&[], 2).err().unwrap();
    assert_eq!(group_idx, 0);
    assert!(matches!(err, VolasError::Shape(_)), "expected Shape for empty single group, got {err:?}");

    // Out-of-bounds row positions route through bounds::check_pos -> VolasError::Index.
    let (group_idx, err) = RowGroups::new(&[vec![0], vec![1, 2]], 2).err().unwrap();
    assert_eq!(group_idx, 1);
    assert!(matches!(err, VolasError::Index(_)), "expected Index for OOB row, got {err:?}");

    let (group_idx, err) = RowGroups::from_offsets(&[0, 3], &[0, 1, 2], 2).err().unwrap();
    assert_eq!(group_idx, 1);
    assert!(matches!(err, VolasError::Index(_)), "expected Index for OOB flat row, got {err:?}");

    let (group_idx, err) = RowGroups::single(&[0, 5], 2).err().unwrap();
    assert_eq!(group_idx, 0);
    assert!(matches!(err, VolasError::Index(_)), "expected Index for OOB single row, got {err:?}");

    // Single bounds owner exposed for cross-crate callers.
    assert!(volas_core::bounds::check_pos(0, 2, "row").is_ok());
    assert!(matches!(
        volas_core::bounds::check_pos(2, 2, "row"),
        Err(VolasError::Index(ref msg)) if msg.contains("row 2 out of bounds for length 2")
    ));
}

#[test]
fn write_domain_matrix_agrees_across_all_owners_and_entries() {
    let budget = MemoryBudget::tracked();
    let cond = Column::bool(vec![false]);
    let keep = Keep::Condition { values: &cond, keep_on_true: true };

    for target_dt in DType::ALL {
        let target_col = sample_column(target_dt);
        for source_dt in DType::ALL {
            let source_col = sample_column(source_dt);
            let independent_rule = target_dt == source_dt
                || (matches!(target_dt, DType::F64 | DType::F32 | DType::I64 | DType::I32)
                    && matches!(
                        source_dt,
                        DType::F64 | DType::F32 | DType::I64 | DType::I32 | DType::Bool
                    ));
            let owner = target_dt.accepts_write_from(source_dt);
            assert_eq!(
                owner, independent_rule,
                "DType::accepts_write_from disagrees with specification for ({target_dt}, {source_dt})"
            );

            let mut target_copy = target_col.clone();
            let scatter_res = target_copy.scatter_funded(&[0], &source_col, &budget);
            assert_eq!(
                scatter_res.is_ok(),
                owner,
                "Column::scatter_funded disagrees with DType::accepts_write_from for ({target_dt}, {source_dt})"
            );
            if !owner {
                assert!(matches!(scatter_res, Err(VolasError::DType(_))));
            }

            let selection_res =
                Selection::new(&target_col, keep, Replacement::Aligned(&source_col));
            assert_eq!(
                selection_res.is_ok(),
                owner,
                "Selection::new (check_domain) disagrees with DType::accepts_write_from for ({target_dt}, {source_dt})"
            );
            if !owner {
                assert!(matches!(selection_res.err(), Some(VolasError::DType(_))));
            }

            let cast_res = source_col.convert_lossless_funded(target_dt, &budget);
            assert_eq!(
                cast_res.is_ok(),
                owner,
                "Column::convert_lossless_funded disagrees with DType::accepts_write_from for ({target_dt}, {source_dt})"
            );
            if !owner {
                assert!(matches!(cast_res.err(), Some(VolasError::DType(_))));
            }
        }
    }
}

#[test]
fn column_isin_many_rejects_incomparable_dtypes_like_comparison() {
    let budget = MemoryBudget::tracked();
    for left_dt in DType::ALL {
        let left = sample_column(left_dt);
        for right_dt in DType::ALL {
            let right = sample_column(right_dt);
            let cmp_ok = left.compare_funded((&right).into(), CmpOp::Eq, &budget).is_ok();
            if (left_dt, right_dt) == (DType::Datetime, DType::Utf8) { continue; }
            let isin_res = left.isin_many_funded(volas_core::MembershipInput::Column(&right), &budget);
            assert_eq!(
                isin_res.is_ok(),
                cmp_ok,
                "isin_many_funded and compare_funded disagreed for ({left_dt}, {right_dt})"
            );
            if !cmp_ok {
                assert!(
                    matches!(isin_res, Err(VolasError::DType(_))),
                    "expected DType error for ({left_dt}, {right_dt}), got {isin_res:?}"
                );
            }
        }
    }
}

#[test]
fn parse_ns_format_checks_calendar_and_trailing_before_sub_ns() {
    // Invalid calendar date with sub-nanosecond digits must report Value, not PrecisionLoss.
    let err = explicit_utc("2024-02-30 12:00:00.1234567891", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for Feb 30 + sub-ns, got {err:?}");

    // Trailing garbage with sub-nanosecond digits must report Value, not PrecisionLoss.
    let err = explicit_utc("2024-01-15 12:00:00.1234567891xyz", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for trailing garbage + sub-ns, got {err:?}");

    // RFC3339 %+ with invalid calendar date + sub-ns must also report Value.
    let err = explicit_utc("2024-02-30T12:00:00.1234567891Z", "%+").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for %+ Feb 30 + sub-ns, got {err:?}");

    // Valid date with nonzero sub-ns digits reports PrecisionLoss.
    let err = explicit_utc("2024-01-15 12:00:00.1234567891", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err:?}");

    // Valid date with trailing zeros beyond 9 fractional digits succeeds.
    let exact = explicit_utc("2024-01-15 12:00:00.123456789000", "%Y-%m-%d %H:%M:%S.%f").unwrap();
    assert_eq!(exact, explicit_utc("2024-01-15 12:00:00.123456789", "%Y-%m-%d %H:%M:%S.%f").unwrap());

    // Frequency parser maps integer overflow to Overflow and bad syntax to Value.
    assert!(matches!(parse_freq_ns("999999999999999999999999s"), Err(VolasError::Overflow(_))));
    assert!(matches!(parse_freq_ns("0s"), Err(VolasError::Value(_))));
}

#[test]
fn selection_bool_column_rejects_aligned_numeric_replacement() {
    let source = Column::bool(vec![true, false, true]);
    let cond = Column::bool(vec![true, false, true]);
    let keep = Keep::Condition { values: &cond, keep_on_true: true };

    for replacement in [
        Column::i64(vec![0, 1, 0]),
        Column::i32(vec![1, 0, 1]),
        Column::f64(vec![0.0, 1.0, 0.0]),
        Column::f32(vec![0.0, 1.0, 0.0]),
    ] {
        let err = Selection::new(&source, keep, Replacement::Aligned(&replacement))
            .err()
            .expect("numeric aligned replacement into Bool must fail");
        assert!(matches!(err, VolasError::DType(_)), "expected DTypeError, got {err:?}");
    }

    // Matching Bool replacement still succeeds.
    let budget = MemoryBudget::tracked();
    let replacement = Column::bool(vec![false, true, false]);
    let out = Selection::new(&source, keep, Replacement::Aligned(&replacement))
        .unwrap()
        .execute(&budget)
        .unwrap();
    assert_eq!(out, Column::bool(vec![true, true, true]));
}

#[test]
fn text_instant_sub_nanosecond_bounds_and_comparisons() {
    let exact = locate_ns_in_tz("2024-01-15 12:00:00.123456789", &Tz::Utc).unwrap();
    let ns = parse_ns("2024-01-15 12:00:00.123456789").unwrap();
    assert_eq!(exact, TextInstant::Exact(ns));
    assert_eq!(exact.exact(), Some(ns));
    assert_eq!(exact.slice_start_ns(), Some(ns));
    assert_eq!(exact.slice_end_ns(), Some(ns));
    assert_eq!(exact.cmp_target(CmpOp::Eq), TextInstantCmp::Exact(CmpOp::Eq, ns));
    assert_eq!(exact.cmp_target(CmpOp::Gt), TextInstantCmp::Exact(CmpOp::Gt, ns));
    assert_eq!(exact.cmp_target(CmpOp::Lt), TextInstantCmp::Exact(CmpOp::Lt, ns));

    let between = locate_ns_in_tz("2024-01-15 12:00:00.1234567895", &Tz::Utc).unwrap();
    assert_eq!(between, TextInstant::Between { floor: ns, ceil: ns + 1 });
    assert_eq!(between.exact(), None);
    assert_eq!(between.slice_start_ns(), Some(ns + 1));
    assert_eq!(between.slice_end_ns(), Some(ns));
    assert_eq!(between.cmp_target(CmpOp::Ge), TextInstantCmp::Exact(CmpOp::Ge, ns + 1));
    assert_eq!(between.cmp_target(CmpOp::Gt), TextInstantCmp::Exact(CmpOp::Ge, ns + 1));
    assert_eq!(between.cmp_target(CmpOp::Le), TextInstantCmp::Exact(CmpOp::Le, ns));
    assert_eq!(between.cmp_target(CmpOp::Lt), TextInstantCmp::Exact(CmpOp::Le, ns));
    assert_eq!(between.cmp_target(CmpOp::Eq), TextInstantCmp::Const(false));
    assert_eq!(between.cmp_target(CmpOp::Ne), TextInstantCmp::Const(true));
}

#[test]
fn bounds_and_oob_return_index_error() {
    let stamps = vec![
        parse_ns("2024-01-01 00:00:00").unwrap(),
        parse_ns("2024-01-15 00:00:00").unwrap(),
    ];
    let idx = Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap();
    // Reversed and OOB ranges in period_rows return Index error (never panic).
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "period rows").unwrap();
    #[allow(clippy::reversed_empty_ranges)]
    let rev_period = idx.period_rows_funded("2024-01", PeriodGranularity::YearMonth, 2..1, &mut res);
    assert!(matches!(rev_period, Err(VolasError::Index(_))));
    assert!(matches!(
        idx.period_rows_funded("2024-01", PeriodGranularity::YearMonth, 0..3, &mut res),
        Err(VolasError::Index(_))
    ));

    // Tz::period_of_text takes PeriodGranularity and returns Option<(i64, i64)>.
    let (lo, hi) = Tz::Utc
        .period_of_text("2024-01", PeriodGranularity::YearMonth)
        .unwrap()
        .unwrap();
    assert_eq!(lo, parse_ns("2024-01-01 00:00:00").unwrap());
    assert_eq!(hi, parse_ns("2024-02-01 00:00:00").unwrap());

    // ColumnSegment::len saturates on reversed range; plan_join_segments rejects reversed & OOB.
    let col = Column::i64(vec![10, 20]);
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = ColumnSegment::Slice(&col, 2..1);
    assert_eq!(reversed.len(), 0);
    assert!(matches!(
        Column::plan_join_segments(&[reversed], DType::I64),
        Err(VolasError::Index(_))
    ));
    let oob_seg = ColumnSegment::Slice(&col, 0..3);
    assert!(matches!(
        Column::plan_join_segments(&[oob_seg], DType::I64),
        Err(VolasError::Index(_))
    ));

    // scatter / take / reduce_selection / dataframe OOB return VolasError::Index.
    let mut mut_col = col.clone();
    assert!(matches!(mut_col.scatter_funded(&[2], &Column::i64(vec![9]), &budget), Err(VolasError::Index(_))));
    assert!(matches!(mut_col.write_rows_funded(&[3], &Column::i64(vec![9]), &budget), Err(VolasError::Index(_))));
    assert!(matches!(idx.take_funded(&[2], &budget), Err(VolasError::Index(_))));
    assert!(matches!(
        col.reduce_selection_funded(CombineOp::Sum, &[2], ReductionOptions::default(), &budget),
        Err(VolasError::Index(_))
    ));

    let mut df = DataFrame::new(vec!["x".into()], vec![col.clone()], None).unwrap();
    assert!(matches!(df.replace_column_at(1, col.clone()), Err(VolasError::Index(_))));
    let source = df.clone();
    assert!(matches!(append_replacement(&mut df, &source, 5), Err(VolasError::Index(_))));
    assert!(matches!(
        df.stage_cell_writes_funded(
            &[CellWrite { col: 1, rows: vec![0], values: Column::i64(vec![1]) }],
            &budget
        ),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        df.stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![5], values: Column::i64(vec![1]) }],
            &budget
        ),
        Err(VolasError::Index(_))
    ));
}

#[test]
fn describe_and_reduce_columns_honor_tight_budget() {
    let col_df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        None,
    )
    .unwrap();
    let tight = MemoryBudget::with_cap_and_quantum(1, 1);
    assert!(matches!(
        col_df.describe_funded(ReductionOptions::default(), &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);

    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        None,
    )
    .unwrap();
    let tight = MemoryBudget::with_cap_and_quantum(1, 1);
    assert!(matches!(
        df.reduce_columns_funded(Reduction::Sum, ReductionOptions::default(), &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);

    let tight = MemoryBudget::with_cap_and_quantum(1, 1);
    assert!(matches!(
        df.reduce_bool_columns_funded(BoolReduction::Any, true, &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);

    // cast_columns_funded honors caller budget.
    let tight = MemoryBudget::with_cap_and_quantum(1, 1);
    assert!(matches!(
        df.cast_columns_funded(&[(0, CastTarget::DType(DType::I64))], &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
}

#[test]
fn reduce_scalars_i64_f64_na_early_exit_and_rescale_exact_overflow() {
    let inexact_i64 = (1_i64 << 53) + 1;
    let opts = ReductionOptions { skipna: false, ..ReductionOptions::default() };
    let budget = MemoryBudget::tracked();
    let values = [Scalar::I64(inexact_i64), Scalar::F64(1.0), Scalar::NA(DType::F64)];
    assert!(matches!(
        reduce_scalars(&values, Reduction::Sum, opts, &budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        reduce_scalars(&values, Reduction::Prod, opts, &budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    // Min/Max do not convert I64 to F64, so NA early-exit returns NA.
    assert_eq!(
        reduce_scalars(&values, Reduction::Min, opts, &budget).unwrap(),
        Scalar::NA(DType::F64)
    );

    // rescale_exact with src_step = u128::MAX must return Overflow (never wrap via `as i128`).
    let err = rescale_exact(
        1,
        TimeUnit::Calendar(1),
        u128::MAX,
        TimeUnit::NANOSECOND,
        1,
        false,
        || "calendar overflow".into(),
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "expected Overflow, got {err:?}");
}

#[test]
fn column_fold_heap_bytes_matches_global_alloc_measurement() {
    for (dtype, op) in [
        (DType::F64, CombineOp::Sum),
        (DType::F32, CombineOp::Sum),
        (DType::I64, CombineOp::Sum),
        (DType::F64, CombineOp::Max),
        (DType::Utf8, CombineOp::Keep),
        (DType::F64, CombineOp::Count),
    ] {
        let budget = MemoryBudget::tracked_with_quantum(1);
        let (fold, _calls, allocated_bytes) = allocation::measure(|| {
            ColumnFold::<()>::new_funded(dtype, op, ReductionOptions::default(), &budget)
        });
        let _fold = fold.unwrap();
        let reported = ColumnFold::<()>::heap_bytes(dtype, op);
        assert_eq!(
            reported,
            allocated_bytes as u128,
            "heap_bytes disagrees with GlobalAlloc measurement for ({dtype}, {op:?})"
        );
        assert_eq!(
            reported,
            u128::from(budget.report().reserved_bytes),
            "heap_bytes disagrees with budget.reserved_bytes for ({dtype}, {op:?})"
        );
    }
    assert!(ColumnFold::<()>::heap_bytes(DType::F64, CombineOp::Sum) > 0);
    assert_eq!(ColumnFold::<()>::heap_bytes(DType::I64, CombineOp::Sum), 0);
}

#[test]
fn explicit_infinity_predicate() {
    for token in ["inf", "+inf", "-inf", "INF", "Infinity", "+INFINITY", "-infinity", " -inf "] {
        assert!(explicit_infinity(token), "expected explicit_infinity({token:?}) == true");
    }
    for token in ["1e400", "-1e400", "nan", "NaN", "", " ", "inff", "+-inf", "infinity1"] {
        assert!(!explicit_infinity(token), "expected explicit_infinity({token:?}) == false");
    }
}

#[test]
fn cast_float_to_i64_rejects_fractional_values_with_precision_loss() {
    let frac_f64 = Column::f64(vec![1.5]);
    assert!(matches!(
        frac_f64.astype(CastTarget::DType(DType::I64)),
        Err(VolasError::PrecisionLoss(_))
    ));

    let frac_f32 = Column::f32(vec![-2.25]);
    assert!(matches!(
        frac_f32.astype(CastTarget::DType(DType::I64)),
        Err(VolasError::PrecisionLoss(_))
    ));

    let exact_f64 = Column::f64(vec![2.0, -3.0, 0.0]);
    let cast = exact_f64.astype(CastTarget::DType(DType::I64)).unwrap();
    assert_eq!(cast.as_i64(), Some(&[2, -3, 0][..]));
}

#[test]
fn reduction_any_and_all_follow_kleene_three_valued_logic() {
    let tf_na = Column::bool_with(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let f_na = Column::bool_with(
        vec![false, false],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let t_na = Column::bool_with(
        vec![true, false],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();

    // Kleene OR: true | NA == true even when skipna=false; false | NA == NA when skipna=false
    assert_eq!(tf_na.reduce_bool(BoolReduction::Any, false), Scalar::Bool(true));
    assert_eq!(f_na.reduce_bool(BoolReduction::Any, false), Scalar::NA(DType::Bool));
    assert_eq!(f_na.reduce_bool(BoolReduction::Any, true), Scalar::Bool(false));

    // Kleene AND: false & NA == false even when skipna=false; true & NA == NA when skipna=false
    assert_eq!(tf_na.reduce_bool(BoolReduction::All, false), Scalar::Bool(false));
    assert_eq!(t_na.reduce_bool(BoolReduction::All, false), Scalar::NA(DType::Bool));
    assert_eq!(t_na.reduce_bool(BoolReduction::All, true), Scalar::Bool(true));

    // Non-bool dtypes follow Scalar::truth
    let ints = Column::i64(vec![0, 5, 0]);
    assert_eq!(ints.reduce_bool(BoolReduction::Any, true), Scalar::Bool(true));
    assert_eq!(ints.reduce_bool(BoolReduction::All, true), Scalar::Bool(false));

    // Scalar slice reduction matches Column reduction
    assert_eq!(
        reduce_bool_scalars(&[Scalar::Bool(false), Scalar::NA(DType::Bool)], BoolReduction::Any, false),
        Scalar::NA(DType::Bool)
    );
    assert_eq!(
        reduce_bool_scalars(&[Scalar::Bool(true), Scalar::NA(DType::Bool)], BoolReduction::Any, false),
        Scalar::Bool(true)
    );
    assert_eq!(
        reduce_bool_scalars(&[Scalar::Bool(false), Scalar::NA(DType::Bool)], BoolReduction::All, false),
        Scalar::Bool(false)
    );
    assert_eq!(
        reduce_bool_scalars(&[Scalar::Bool(true), Scalar::NA(DType::Bool)], BoolReduction::All, false),
        Scalar::NA(DType::Bool)
    );
}

#[test]
fn validate_quantile_checks_unit_interval() {
    let input = Column::f64(vec![1.0, 2.0]);
    let budget = MemoryBudget::tracked();
    for q in [0.0, 0.5, 1.0, -0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = input.reduce_funded(
            Reduction::Quantile { q, interpolation: volas_core::QuantileMethod::Linear },
            ReductionOptions::default(),
            &budget,
        );
        if (0.0..=1.0).contains(&q) {
            assert!(result.is_ok());
        } else {
            assert!(matches!(result, Err(VolasError::Value(_))));
        }
    }
}

#[test]
fn scalar_truth_matches_pandas_truthiness() {
    assert_eq!(Scalar::NA(DType::F64).truth(), None);
    assert_eq!(Scalar::Bool(true).truth(), Some(true));
    assert_eq!(Scalar::Bool(false).truth(), Some(false));
    assert_eq!(Scalar::I64(0).truth(), Some(false));
    assert_eq!(Scalar::I64(-1).truth(), Some(true));
    assert_eq!(Scalar::I32(0).truth(), Some(false));
    assert_eq!(Scalar::I32(2).truth(), Some(true));
    assert_eq!(Scalar::F64(0.0).truth(), Some(false));
    assert_eq!(Scalar::F64(-0.0).truth(), Some(false));
    assert_eq!(Scalar::F64(f64::NAN).truth(), Some(true));
    assert_eq!(Scalar::F32(0.0).truth(), Some(false));
    assert_eq!(Scalar::F32(1.5).truth(), Some(true));
}

#[test]
fn column_value_counts_mode_and_isin() {
    let budget = MemoryBudget::tracked();
    let col = Column::i64_with(
        vec![2, 1, 2, 0, 1, 3],
        Validity::from_valid_iter(6, [true, true, true, false, true, true]).unwrap(),
    )
    .unwrap();

    let (vals, counts) = col.value_counts_funded(true, true, false, &budget).unwrap();
    assert_eq!(vals.as_i64(), Some(&[2, 1, 3][..]));
    assert_eq!(counts.as_i64(), Some(&[2, 2, 1][..]));

    let (vals_na, counts_na) = col.value_counts_funded(false, false, false, &budget).unwrap();
    assert_eq!(vals_na.len(), 4);
    assert_eq!(counts_na.as_i64(), Some(&[2, 2, 1, 1][..]));

    // Mode returns ties sorted ascending
    let modes = col.mode_funded(true, &budget).unwrap();
    assert_eq!(modes.as_i64(), Some(&[1, 2][..]));

    // Membership shares exact integer keys across numeric widths and tracks NA
    let probe = Column::f64_with(
        vec![1.0, 0.0],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let mask = col
        .isin_many_funded(volas_core::MembershipInput::Column(&probe), &budget)
        .unwrap();
    assert_eq!(mask.as_bool(), Some(&[false, true, false, true, true, false][..]));
}

#[test]
fn dataframe_row_duplicated_honors_keep_and_subset() {
    let budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::i64(vec![1, 1, 2, 1]),
            Column::str(vec!["x".into(), "y".into(), "x".into(), "x".into()]),
        ],
        None,
    )
    .unwrap();

    let first = df.row_duplicated_funded(None, DuplicateKeep::First, &budget).unwrap();
    assert_eq!(first.as_bool(), Some(&[false, false, false, true][..]));

    let last = df.row_duplicated_funded(None, DuplicateKeep::Last, &budget).unwrap();
    assert_eq!(last.as_bool(), Some(&[true, false, false, false][..]));

    let none = df.row_duplicated_funded(None, DuplicateKeep::None, &budget).unwrap();
    assert_eq!(none.as_bool(), Some(&[true, false, false, true][..]));

    let sub = df.row_duplicated_funded(Some(&["a"]), DuplicateKeep::First, &budget).unwrap();
    assert_eq!(sub.as_bool(), Some(&[false, true, false, true][..]));

    assert!(matches!(
        df.row_duplicated_funded(Some(&["missing"]), DuplicateKeep::First, &budget),
        Err(VolasError::ColumnNotFound(_))
    ));
}

#[test]
fn f16_bits_to_f64_decodes_specials_subnormals_and_normals() {
    assert_eq!(f16_bits_to_f64(0x0000).to_bits(), 0.0f64.to_bits());
    assert_eq!(f16_bits_to_f64(0x8000).to_bits(), (-0.0f64).to_bits());
    assert_eq!(f16_bits_to_f64(0x3c00), 1.0);
    assert_eq!(f16_bits_to_f64(0xc000), -2.0);
    assert_eq!(f16_bits_to_f64(0x0001), 2.0f64.powi(-24));
    assert_eq!(f16_bits_to_f64(0x7c00), f64::INFINITY);
    assert_eq!(f16_bits_to_f64(0xfc00), f64::NEG_INFINITY);
    assert!(f16_bits_to_f64(0x7e00).is_nan());
}

#[test]
fn series_tz_localize_and_tz_convert() {
    let budget = MemoryBudget::tracked();
    let ns = volas_core::datetime::parse_ns("2021-01-01 12:00:00").unwrap();
    let naive_idx = SharedIndex::try_new(
        Index::new(None, IndexKind::Datetime(vec![ns].into(), Tz::Naive)).unwrap(),
    ).unwrap();
    let s = Series::new(Some("px".into()), Column::f64(vec![100.0]), naive_idx).unwrap();

    // Naive cannot tz_convert
    assert!(matches!(s.tz_convert(Tz::Utc), Err(VolasError::DType(_))));

    // Localize naive -> NY shifts wall clock +5h to UTC instant
    let ny = Tz::parse("America/New_York").unwrap();
    let localized = s.tz_localize_funded(Some(ny.clone()), &budget).unwrap();
    assert_eq!(localized.index().tz(), ny);
    assert!(matches!(localized.tz_localize_funded(Some(Tz::Utc), &budget), Err(VolasError::DType(_))));

    // Convert aware -> UTC preserves instant
    let utc = localized.tz_convert(Tz::Utc).unwrap();
    assert_eq!(utc.index().tz(), Tz::Utc);

    // Localize(None) strips timezone back to naive wall clock
    let stripped = localized.tz_localize_funded(None, &budget).unwrap();
    assert_eq!(stripped.index().tz(), Tz::Naive);

    // Non-datetime index errors
    let plain = Series::from_f64(Some("p".into()), vec![1.0]).unwrap();
    assert!(matches!(plain.tz_localize_funded(Some(Tz::Utc), &budget), Err(VolasError::DType(_))));
    assert!(matches!(plain.tz_convert(Tz::Utc), Err(VolasError::DType(_))));
}

#[test]
fn fractional_text_just_outside_the_axis_has_mathematical_bounds() {
    use CmpOp::*;
    let cases = [
        ("1677-09-21 00:12:43.1452241925", Some(i64::MIN + 1), None, false),
        ("2262-04-11 23:47:16.8547758075", None, Some(i64::MAX), true),
    ];
    for (text, start, end, axis_is_lower) in cases {
        let location = locate_ns_in_tz(text, &Tz::Utc).unwrap();
        assert_eq!(location.exact(), None);
        assert_eq!(location.slice_start_ns(), start);
        assert_eq!(location.slice_end_ns(), end);
        for (op, expected) in [
            (Eq, false), (Ne, true), (Lt, axis_is_lower), (Le, axis_is_lower),
            (Gt, !axis_is_lower), (Ge, !axis_is_lower),
        ] {
            assert_eq!(location.cmp_target(op), TextInstantCmp::Const(expected));
        }
        let budget = volas_core::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "strptime").unwrap();
        let formatted = volas_core::datetime::Strptime::new_funded("%Y-%m-%d %H:%M:%S%.f", &mut res).unwrap();
        assert!(matches!(parse_ns(text), Err(VolasError::PrecisionLoss(_))));
        assert!(matches!(formatted.parse_funded(text, &Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res), Err(VolasError::PrecisionLoss(_))));
    }
    let source = Column::str(cases.iter().map(|(text, ..)| (*text).into()).collect());
    for format in [None, Some("%Y-%m-%d %H:%M:%S%.f")] {
        use volas_core::{CastTarget, DatetimeParseErrors, FloatNaNMode};
        let target = CastTarget::Ingest {
            unit: volas_core::datetime::EpochUnit::Nanoseconds, format, tz: &Tz::Utc, errors: DatetimeParseErrors::Coerce,
            nan_to_na: FloatNaNMode::AsNA,
        };
        let coerced = source.astype(target).unwrap();
        assert_eq!(coerced.dtype(), DType::Datetime);
        assert_eq!(coerced.null_count(), 2);
        assert!(!coerced.is_valid(0));
        assert!(!coerced.is_valid(1));
    }
    for text in ["1677-09-21 00:12:43.145224192", "2262-04-11 23:47:16.854775808"] {
        assert!(matches!(parse_ns(text), Err(VolasError::Overflow(_))));
    }
}

#[test]
fn mapping_error_detail_preserves_structured_payloads() {
    let conflict = VolasError::DuplicateIndexLabel { label: "10".into(), position: 2 };
    assert_eq!(conflict.clone().with_column("close"), conflict);

    let error = VolasError::quantized_memory_failure(
        "out of cap",
        volas_core::MemoryRefusalOrigin::ExplicitCap,
        128,
        128,
        0,
        64,
    );
    let mapped = error.map_message(|message| format!("opening: {message}"));
    assert!(matches!(mapped, VolasError::Memory(failure)
        if failure.origin == volas_core::MemoryRefusalOrigin::ExplicitCap
            && failure.limit_bytes == 64
            && failure.requested_bytes == 128
            && failure.message == "opening: out of cap"));
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime").unwrap();
    Ok(volas_core::datetime::Strptime::new_funded(format, &mut res)?
        .parse_funded(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res)?
        .expect("strict explicit parse yields an instant"))
}
