//! Core storage, admission, bounds, write-domain, datetime, and reduction invariants.

#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[path = "support/allocation.rs"]
mod allocation;

use std::sync::Arc;

use volas_core::column::fold::ColumnFold;
use volas_core::column::join::ColumnSegment;
use volas_core::column::selection::{Keep, Selection};
use volas_core::datetime::{
    locate_ns_in_tz, parse_freq_ns, parse_ns, parse_ns_format, rescale_exact, TimeUnit,
};
use volas_core::{
    explicit_infinity, f16_bits_to_f64, frame_shell_bytes, hashtable_bytes,
    reduce_bool_scalars, reduce_scalars, validate_quantile, BoolReduction, CastTarget, CellWrite,
    CmpOp, Column, CombineOp, DType, DataFrame, DuplicateKeep, Index, IndexKind, Lifetime,
    MaterializationPlan, MemoryBudget, PeriodGranularity, Reduction, ReductionOptions, Replacement,
    RowGroups, Scalar, Series, SliceMode, StrBufferBuilder, TextInstant, TextInstantCmp, Tz,
    Validity, VolasError, BUFFER_OWNER_BYTES, VALIDITY_OWNER_BYTES,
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
    let budget = MemoryBudget::with_cap(Some(1024));
    let ws = budget.workspace("spill test").with_resident(800);
    let err = ws.over_budget_for_spill("rolling spill");
    assert!(
        matches!(err, VolasError::Memory(ref msg) if msg.contains("1024 bytes") && msg.contains("rolling spill")),
        "expected real budget cap 1024 in message, got {err:?}"
    );
}

#[test]
fn column_reduce_var_and_corr_spill_errors_report_real_budget_cap() {
    // 4 f64 rows -> reduction_values_bytes(4) = 4 * 2 * 8 = 64 bytes.
    // A 64-byte cap admits the value buffer and leaves 0 bytes for exact-sum
    // spill recovery when 1e308 + 1e308 overflows IEEE f64.
    let left = Column::f64(vec![1e308, 1e308, -1e308, -1e308]);
    let right = Column::f64(vec![1e308, -1e308, 1e308, -1e308]);

    let mut var_budget = MemoryBudget::with_cap(Some(64));
    let var_err = left
        .reduce(Reduction::Var { ddof: 0 }, None, ReductionOptions::default(), &mut var_budget)
        .unwrap_err();
    assert!(
        matches!(
            var_err,
            VolasError::Memory(ref msg)
                if msg.contains("64 bytes") && msg.contains("reduction moment spill")
        ),
        "expected real budget cap 64 in Var spill error, got {var_err:?}"
    );
    assert_eq!(var_budget.committed(), 0);

    let mut corr_budget = MemoryBudget::with_cap(Some(64));
    let corr_err = left
        .reduce(Reduction::Corr, Some(&right), ReductionOptions::default(), &mut corr_budget)
        .unwrap_err();
    assert!(
        matches!(
            corr_err,
            VolasError::Memory(ref msg)
                if msg.contains("64 bytes") && msg.contains("paired reduction spill")
        ),
        "expected real budget cap 64 in Corr spill error, got {corr_err:?}"
    );
    assert_eq!(corr_budget.committed(), 0);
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
    let mut budget = MemoryBudget::host_default();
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

            let assignable_res = target_col.assignable(&source_col, &mut budget);
            assert_eq!(
                assignable_res.is_ok(),
                owner,
                "Column::assignable disagrees with DType::accepts_write_from for ({target_dt}, {source_dt})"
            );
            if !owner {
                assert!(matches!(assignable_res, Err(VolasError::DType(_))));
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

            let mut mat = MaterializationPlan::new("write domain matrix", 1);
            let cast_res =
                source_col.plan_lossless_cast(target_dt, &mut mat, Lifetime::Persistent, 0);
            assert_eq!(
                cast_res.is_ok(),
                owner,
                "Column::plan_lossless_cast disagrees with DType::accepts_write_from for ({target_dt}, {source_dt})"
            );
            if !owner {
                assert!(matches!(cast_res.err(), Some(VolasError::DType(_))));
            }
        }
    }
}

#[test]
fn column_isin_many_rejects_incomparable_dtypes_like_comparison() {
    let mut budget = MemoryBudget::host_default();
    for left_dt in DType::ALL {
        let left = sample_column(left_dt);
        for right_dt in DType::ALL {
            let right = sample_column(right_dt);
            let cmp_ok = left.compare(&right, CmpOp::Eq).is_ok();
            let isin_res = left.isin_many(&[right], &mut budget);
            assert_eq!(
                isin_res.is_ok(),
                cmp_ok,
                "isin_many and compare disagreed for ({left_dt}, {right_dt})"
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
    let err = parse_ns_format("2024-02-30 12:00:00.1234567891", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for Feb 30 + sub-ns, got {err:?}");

    // Trailing garbage with sub-nanosecond digits must report Value, not PrecisionLoss.
    let err = parse_ns_format("2024-01-15 12:00:00.1234567891xyz", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for trailing garbage + sub-ns, got {err:?}");

    // RFC3339 %+ with invalid calendar date + sub-ns must also report Value.
    let err = parse_ns_format("2024-02-30T12:00:00.1234567891Z", "%+").unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value for %+ Feb 30 + sub-ns, got {err:?}");

    // Valid date with nonzero sub-ns digits reports PrecisionLoss.
    let err = parse_ns_format("2024-01-15 12:00:00.1234567891", "%Y-%m-%d %H:%M:%S.%f").unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err:?}");

    // Valid date with trailing zeros beyond 9 fractional digits succeeds.
    let exact = parse_ns_format("2024-01-15 12:00:00.123456789000", "%Y-%m-%d %H:%M:%S.%f").unwrap();
    assert_eq!(exact, parse_ns_format("2024-01-15 12:00:00.123456789", "%Y-%m-%d %H:%M:%S.%f").unwrap());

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
    let mut budget = MemoryBudget::host_default();
    let replacement = Column::bool(vec![false, true, false]);
    let out = Selection::new(&source, keep, Replacement::Aligned(&replacement))
        .unwrap()
        .execute(&mut budget)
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
    #[allow(clippy::reversed_empty_ranges)]
    let rev_period = idx.period_rows("2024-01", PeriodGranularity::YearMonth, 2..1);
    assert!(matches!(rev_period, Err(VolasError::Index(_))));
    assert!(matches!(
        idx.period_rows("2024-01", PeriodGranularity::YearMonth, 0..3),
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
    assert!(matches!(mut_col.scatter(&[2], &Column::i64(vec![9])), Err(VolasError::Index(_))));
    assert!(matches!(mut_col.write_rows(3, &Column::i64(vec![9]), &volas_core::MemoryBudget::host_default()), Err(VolasError::Index(_))));
    assert!(matches!(idx.take(&[2]), Err(VolasError::Index(_))));
    assert!(matches!(
        col.reduce_selection(CombineOp::Sum, &[2], ReductionOptions::default()),
        Err(VolasError::Index(_))
    ));

    let mut df = DataFrame::new(vec!["x".into()], vec![col.clone()], None).unwrap();
    assert!(matches!(df.replace_column_at(1, col.clone()), Err(VolasError::Index(_))));
    assert!(matches!(df.write_column_rows(1, 0, &col, &volas_core::MemoryBudget::host_default()), Err(VolasError::Index(_))));
    let source = df.clone();
    assert!(matches!(append_replacement(&mut df, &source, 5), Err(VolasError::Index(_))));
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(
        df.check_writes(
            vec![CellWrite { col: 1, rows: vec![0], values: Column::i64(vec![1]) }],
            &mut budget
        ),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        df.check_writes(
            vec![CellWrite { col: 0, rows: vec![5], values: Column::i64(vec![1]) }],
            &mut budget
        ),
        Err(VolasError::Index(_))
    ));
}

#[test]
fn describe_and_reduce_columns_honor_tight_budget() {
    let col = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
    let mut tight = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        col.describe(ReductionOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        None,
    )
    .unwrap();
    let mut tight = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        df.reduce_columns(Reduction::Sum, ReductionOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    let mut tight = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        df.reduce_bool_columns(BoolReduction::Any, true, &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    // cast_columns honors caller budget.
    let mut tight = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        df.cast_columns(&[(0, CastTarget::DType(DType::I64))], &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
}

#[test]
fn reduce_scalars_i64_f64_na_early_exit_and_rescale_exact_overflow() {
    let inexact_i64 = (1_i64 << 53) + 1;
    let opts = ReductionOptions { skipna: false, ..ReductionOptions::default() };
    let mut budget = MemoryBudget::host_default();
    let values = [Scalar::I64(inexact_i64), Scalar::F64(1.0), Scalar::NA(DType::F64)];
    assert!(matches!(
        reduce_scalars(&values, Reduction::Sum, opts, &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    assert!(matches!(
        reduce_scalars(&values, Reduction::Prod, opts, &mut budget),
        Err(VolasError::PrecisionLoss(_))
    ));
    // Min/Max do not convert I64 to F64, so NA early-exit returns NA.
    assert_eq!(
        reduce_scalars(&values, Reduction::Min, opts, &mut budget).unwrap(),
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
        let mut budget = MemoryBudget::host_default();
        let (fold, _calls, allocated_bytes) = allocation::measure(|| {
            ColumnFold::<()>::new(dtype, op, ReductionOptions::default(), &mut budget)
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
            budget.committed(),
            "heap_bytes disagrees with budget.committed() for ({dtype}, {op:?})"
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
fn strbuf_try_push_admits_doubling_reallocation_peak() {
    let mut builder = StrBufferBuilder::with_capacity(0);
    // A tight budget large enough for the first small push, too small for a huge
    // doubling reallocation peak.
    let tight = MemoryBudget::with_cap(Some(64));
    assert!(builder.try_push_in_budget("ab", &tight, builder.capacity_bytes()).is_ok());
    let huge = "x".repeat(128);
    let err = builder.try_push_in_budget(&huge, &tight, builder.capacity_bytes());
    assert!(matches!(err, Err(VolasError::Memory(_))));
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
    assert!(validate_quantile(0.0).is_ok());
    assert!(validate_quantile(0.5).is_ok());
    assert!(validate_quantile(1.0).is_ok());
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(validate_quantile(bad), Err(VolasError::Value(_))));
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
    let mut budget = MemoryBudget::host_default();
    let col = Column::i64_with(
        vec![2, 1, 2, 0, 1, 3],
        Validity::from_valid_iter(6, [true, true, true, false, true, true]).unwrap(),
    )
    .unwrap();

    let (vals, counts) = col.value_counts(true, false, true, &mut budget).unwrap();
    assert_eq!(vals.as_i64(), Some(&[2, 1, 3][..]));
    assert_eq!(counts.as_i64(), Some(&[2, 2, 1][..]));

    let (vals_na, counts_na) = col.value_counts(false, false, false, &mut budget).unwrap();
    assert_eq!(vals_na.len(), 4);
    assert_eq!(counts_na.as_i64(), Some(&[2, 2, 1, 1][..]));

    // Mode returns ties sorted ascending
    let modes = col.mode(true, &mut budget).unwrap();
    assert_eq!(modes.as_i64(), Some(&[1, 2][..]));

    // Membership shares exact integer keys across numeric widths and tracks NA
    let probe = Column::f64_with(
        vec![1.0, 0.0],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let mask = col.isin(&probe, &mut budget).unwrap();
    assert_eq!(mask.as_bool(), Some(&[false, true, false, true, true, false][..]));
}

#[test]
fn dataframe_row_duplicated_honors_keep_and_subset() {
    let mut budget = MemoryBudget::host_default();
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::i64(vec![1, 1, 2, 1]),
            Column::str(vec!["x".into(), "y".into(), "x".into(), "x".into()]),
        ],
        None,
    )
    .unwrap();

    let first = df.row_duplicated(None, DuplicateKeep::First, &mut budget).unwrap();
    assert_eq!(first.as_bool(), Some(&[false, false, false, true][..]));

    let last = df.row_duplicated(None, DuplicateKeep::Last, &mut budget).unwrap();
    assert_eq!(last.as_bool(), Some(&[true, false, false, false][..]));

    let none = df.row_duplicated(None, DuplicateKeep::None, &mut budget).unwrap();
    assert_eq!(none.as_bool(), Some(&[true, false, false, true][..]));

    let sub = df.row_duplicated(Some(&[0]), DuplicateKeep::First, &mut budget).unwrap();
    assert_eq!(sub.as_bool(), Some(&[false, true, false, true][..]));

    assert!(matches!(
        df.row_duplicated(Some(&[9]), DuplicateKeep::First, &mut budget),
        Err(VolasError::Index(_))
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
    let mut budget = MemoryBudget::host_default();
    let ns = volas_core::datetime::parse_ns("2021-01-01 12:00:00").unwrap();
    let naive_idx = Arc::new(
        Index::new(None, IndexKind::Datetime(vec![ns].into(), Tz::Naive)).unwrap(),
    );
    let s = Series::new(Some("px".into()), Column::f64(vec![100.0]), naive_idx).unwrap();

    // Naive cannot tz_convert
    assert!(matches!(s.tz_convert(Tz::Utc), Err(VolasError::DType(_))));

    // Localize naive -> NY shifts wall clock +5h to UTC instant
    let ny = Tz::parse("America/New_York").unwrap();
    let localized = s.tz_localize(Some(ny.clone()), &mut budget).unwrap();
    assert_eq!(localized.index().tz(), ny);
    assert!(matches!(localized.tz_localize(Some(Tz::Utc), &mut budget), Err(VolasError::DType(_))));

    // Convert aware -> UTC preserves instant
    let utc = localized.tz_convert(Tz::Utc).unwrap();
    assert_eq!(utc.index().tz(), Tz::Utc);

    // Localize(None) strips timezone back to naive wall clock
    let stripped = localized.tz_localize(None, &mut budget).unwrap();
    assert_eq!(stripped.index().tz(), Tz::Naive);

    // Non-datetime index errors
    let plain = Series::from_f64(Some("p".into()), vec![1.0]).unwrap();
    assert!(matches!(plain.tz_localize(Some(Tz::Utc), &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(plain.tz_convert(Tz::Utc), Err(VolasError::DType(_))));
}

#[test]
fn hashtable_bytes_and_owner_pricing_constants() {
    assert_eq!(hashtable_bytes(0, 16), 0);
    // 1 entry -> minimum 4 buckets (1B ctrl + 16B slot each = 68B) + 16B SwissTable control tail = 84B
    assert_eq!(hashtable_bytes(1, 16), 4 * (16 + 1) + 16);
    const {
        assert!(BUFFER_OWNER_BYTES > 0);
        assert!(VALIDITY_OWNER_BYTES > 0);
    }

    let idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    assert!(idx.slice_bytes(0, idx.len()) >= 24);
    assert!(frame_shell_bytes(3, 12) >= 12);
}

#[test]
fn dataframe_slice_rows_supports_read_only_and_live_append_modes() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::f64(vec![10.0, 20.0, 30.0, 40.0])],
        None,
    )
    .unwrap();

    let ro = df.slice_rows(1, 3, SliceMode::ReadOnly).unwrap();
    assert_eq!(ro.height(), 2);
    assert_eq!(ro.column("a").unwrap().as_f64(), Some(&[2.0, 3.0][..]));
    assert_eq!(ro.column("b").unwrap().as_f64(), Some(&[20.0, 30.0][..]));

    let mut live = df.slice_rows(1, 3, SliceMode::LiveAppend).unwrap();
    assert_eq!(live.height(), 2);
    let extra = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![5.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Int64(vec![3].into())).unwrap()),
    )
    .unwrap();
    live.append(&extra).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.column("a").unwrap().as_f64(), Some(&[2.0, 3.0, 5.0][..]));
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
        let formatted = volas_core::datetime::Strptime::new("%Y-%m-%d %H:%M:%S%.f");
        assert!(matches!(parse_ns(text), Err(VolasError::PrecisionLoss(_))));
        assert!(matches!(formatted.parse(text, &Tz::Utc), Err(VolasError::PrecisionLoss(_))));
    }
    let source = Column::str(cases.iter().map(|(text, ..)| (*text).into()).collect());
    for format in [None, Some("%Y-%m-%d %H:%M:%S%.f")] {
        use volas_core::{CastTarget, DatetimeParseErrors, FloatNaNMode};
        let target = CastTarget::Ingest {
            unit: "ns", format, tz: &Tz::Utc, errors: DatetimeParseErrors::Coerce,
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
    let payload = volas_core::ValueConflict::AppendIncludesCachedDirectiveColumns {
        cached: vec!["mean".into()],
        data: vec!["close".into()],
    };
    let conflict = VolasError::ValueConflict(Box::new(payload.clone()));
    assert!(matches!(conflict.with_column("close"), VolasError::ValueConflict(value) if *value == payload));

    let error = VolasError::Io(Box::new(volas_core::IoFailure {
        errno: Some(2),
        message: "no such file".into(),
        path: "prices.csv".into(),
    }));
    let mapped = error.map_message(|message| format!("opening: {message}"));
    assert!(matches!(mapped, VolasError::Io(failure)
        if failure.errno == Some(2) && failure.path == "prices.csv"
            && failure.message == "opening: no such file"));
}
