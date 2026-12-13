//! Round-12 regression tests for `volas-core` (`L4-core-facade`).

use volas_core::column::fold::ColumnFold;
use volas_core::column::join::ColumnSegment;
use volas_core::column::selection::{Keep, Selection};
use volas_core::datetime::{locate_ns_in_tz, parse_ns, parse_ns_format, rescale_exact, TimeUnit};
use volas_core::{
    explicit_infinity, reduce_scalars, BoolReduction, CastTarget, CellWrite, CmpOp, Column,
    CombineOp, DType, DataFrame, Index, IndexKind, MemoryBudget, PeriodGranularity, Reduction,
    ReductionOptions, Replacement, Scalar, TextInstant, TextInstantCmp, Tz, VolasError,
};

#[test]
fn r12_10_over_budget_for_spill_reports_real_budget_cap() {
    let budget = MemoryBudget::with_cap(Some(1024));
    let ws = budget.workspace("spill test").with_resident(800);
    let err = ws.over_budget_for_spill("rolling spill", 500);
    assert!(
        matches!(err, VolasError::Memory(ref msg) if msg.contains("1024 bytes") && msg.contains("rolling spill")),
        "expected real budget cap 1024 in message, got {err:?}"
    );
}

#[test]
fn r12_23_parse_ns_format_checks_calendar_and_trailing_before_sub_ns() {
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
}

#[test]
fn r12_24_selection_bool_column_rejects_aligned_numeric_replacement() {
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
fn r12_25_text_instant_m19_helpers() {
    let exact = locate_ns_in_tz("2024-01-15 12:00:00.123456789", &Tz::Utc).unwrap();
    let ns = parse_ns("2024-01-15 12:00:00.123456789").unwrap();
    assert_eq!(exact, TextInstant::Exact(ns));
    assert_eq!(exact.exact(), Some(ns));
    assert_eq!(exact.slice_start_ns(), ns);
    assert_eq!(exact.slice_end_ns(), ns);
    assert_eq!(exact.cmp_target(CmpOp::Eq), TextInstantCmp::Exact(CmpOp::Eq, ns));
    assert_eq!(exact.cmp_target(CmpOp::Gt), TextInstantCmp::Exact(CmpOp::Gt, ns));
    assert_eq!(exact.cmp_target(CmpOp::Lt), TextInstantCmp::Exact(CmpOp::Lt, ns));

    let between = locate_ns_in_tz("2024-01-15 12:00:00.1234567895", &Tz::Utc).unwrap();
    assert_eq!(between, TextInstant::Between { floor: ns, ceil: ns + 1 });
    assert_eq!(between.exact(), None);
    assert_eq!(between.slice_start_ns(), ns + 1);
    assert_eq!(between.slice_end_ns(), ns);
    assert_eq!(between.cmp_target(CmpOp::Ge), TextInstantCmp::Exact(CmpOp::Ge, ns + 1));
    assert_eq!(between.cmp_target(CmpOp::Gt), TextInstantCmp::Exact(CmpOp::Ge, ns + 1));
    assert_eq!(between.cmp_target(CmpOp::Le), TextInstantCmp::Exact(CmpOp::Le, ns));
    assert_eq!(between.cmp_target(CmpOp::Lt), TextInstantCmp::Exact(CmpOp::Le, ns));
    assert_eq!(between.cmp_target(CmpOp::Eq), TextInstantCmp::Const(false));
    assert_eq!(between.cmp_target(CmpOp::Ne), TextInstantCmp::Const(true));
}

#[test]
fn r12_26_bounds_and_oob_return_index_error() {
    let stamps = vec![
        parse_ns("2024-01-01 00:00:00").unwrap(),
        parse_ns("2024-01-15 00:00:00").unwrap(),
    ];
    let idx = Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap();
    // Reversed and OOB ranges in period_rows return Index error (never panic).
    #[allow(clippy::reversed_empty_ranges)]
    let rev_period = idx.period_rows("2024-01", PeriodGranularity::YearMonth, 2..1);
    assert!(matches!(
        rev_period,
        Err(VolasError::Index(_))
    ));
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
    assert!(matches!(mut_col.write_rows(3, &Column::i64(vec![9])), Err(VolasError::Index(_))));
    assert!(matches!(idx.take(&[2]), Err(VolasError::Index(_))));
    assert!(matches!(
        col.reduce_selection(CombineOp::Sum, &[2], ReductionOptions::default()),
        Err(VolasError::Index(_))
    ));

    let mut df = DataFrame::new(vec!["x".into()], vec![col.clone()], None).unwrap();
    assert!(matches!(df.replace_column_at(1, col.clone()), Err(VolasError::Index(_))));
    assert!(matches!(df.write_column_rows(1, 0, &col), Err(VolasError::Index(_))));
    assert!(matches!(df.replace_last_row(&df.clone(), 5), Err(VolasError::Index(_))));
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(
        df.check_writes(vec![CellWrite { col: 1, rows: vec![0], values: Column::i64(vec![1]) }], &mut budget),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        df.check_writes(vec![CellWrite { col: 0, rows: vec![5], values: Column::i64(vec![1]) }], &mut budget),
        Err(VolasError::Index(_))
    ));
}

#[test]
fn r12_27_describe_and_reduce_columns_honor_tight_budget() {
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

    // cast_columns and append_new_with_budget honor caller budget.
    let mut tight = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        df.cast_columns(&[(0, CastTarget::DType(DType::I64))], &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
}

#[test]
fn r12_28_reduce_scalars_i64_f64_na_early_exit_and_rescale_exact_overflow() {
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
fn r12_32_column_fold_heap_bytes_matches_committed_bytes() {
    for (dtype, op) in [
        (DType::F64, CombineOp::Sum),
        (DType::F32, CombineOp::Sum),
        (DType::I64, CombineOp::Sum),
        (DType::F64, CombineOp::Max),
        (DType::Utf8, CombineOp::Keep),
        (DType::F64, CombineOp::Count),
    ] {
        let mut budget = MemoryBudget::host_default();
        let _fold = ColumnFold::<()>::new(dtype, op, ReductionOptions::default(), &mut budget).unwrap();
        assert_eq!(
            ColumnFold::<()>::heap_bytes(dtype, op),
            budget.committed(),
            "heap_bytes mismatch for ({dtype}, {op:?})"
        );
    }
    assert!(ColumnFold::<()>::heap_bytes(DType::F64, CombineOp::Sum) > 0);
    assert_eq!(ColumnFold::<()>::heap_bytes(DType::I64, CombineOp::Sum), 0);
}

#[test]
fn r12_51_explicit_infinity_predicate() {
    for token in ["inf", "+inf", "-inf", "INF", "Infinity", "+INFINITY", "-infinity", " -inf "] {
        assert!(explicit_infinity(token), "expected explicit_infinity({token:?}) == true");
    }
    for token in ["1e400", "-1e400", "nan", "NaN", "", " ", "inff", "+-inf", "infinity1"] {
        assert!(!explicit_infinity(token), "expected explicit_infinity({token:?}) == false");
    }
}
