use volas_core::index::SharedIndex;
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[path = "support/allocation.rs"]
mod allocation;

use volas_core::{
    datetime, BinOp, Buffer, BudgetLedgerHandle, CastTarget, ClipBound, Column, CombineOp,
    DataFrame, DType, DatetimeParseErrors, DuplicateKeep, FloatNaNMode, Index,
    MemoryBudget, Operand, QuantileMethod, Reduction, ReductionOptions, RowGroups, Scalar,
    Series, StrBuffer, Tz, UnaryOp, Validity, VolasError,
};

#[test]
fn cast_columns_rejects_duplicate_positions_without_panic() {
    let df = DataFrame::from_columns(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], 3).unwrap();
    let targets = [
        (0, CastTarget::DType(DType::F64)),
        (0, CastTarget::DType(DType::I64)),
    ];
    let mut budget = MemoryBudget::tracked();
    assert!(matches!(df.cast_columns(&targets, &mut budget), Err(VolasError::Value(_))));
    let targets_str = [
        (0, CastTarget::DType(DType::Utf8)),
        (0, CastTarget::DType(DType::F64)),
    ];
    assert!(matches!(df.cast_columns(&targets_str, &mut budget), Err(VolasError::Value(_))));
}

#[test]
fn buffer_slice_rejects_reversed_and_oob_ranges() {
    let buf = Buffer::from_vec(vec![1_i64, 2, 3]);
    for (start, end) in [(2, 1), (0, 4), (3, 4), (4, 4), (0, usize::MAX), (usize::MAX, 0)] {
        assert!(
            matches!(buf.slice(start, end), Err(VolasError::Index(_))),
            "expected Index error for ({start}, {end})"
        );
    }
    assert_eq!(buf.slice(1, 3).unwrap().as_slice(), &[2, 3]);
    assert_eq!(buf.slice(3, 3).unwrap().as_slice(), &[]);
}

#[test]
fn str_buffer_slice_rejects_reversed_and_oob_ranges() {
    let buf = StrBuffer::from_vec(vec!["a".into(), "b".into()]);
    for (start, end) in [(2, 1), (0, 3), (2, 3), (3, 3), (0, usize::MAX), (usize::MAX, 0)] {
        assert!(
            matches!(buf.slice(start, end), Err(VolasError::Index(_))),
            "expected Index error for ({start}, {end})"
        );
    }
    assert_eq!(buf.slice(1, 2).unwrap().len(), 1);
    assert_eq!(buf.slice(2, 2).unwrap().len(), 0);
}

#[test]
fn column_export_and_compact_reject_reversed_and_oob_ranges() {
    let col = Column::i64(vec![1, 2, 3]);
    let rev = std::ops::Range { start: 2, end: 1 };
    assert!(matches!(col.check_f64_export(rev.clone(), None), Err(VolasError::Index(_))));
    assert!(matches!(col.check_f64_export(0..4, None), Err(VolasError::Index(_))));
    assert!(matches!(col.check_f64_export(0..usize::MAX, None), Err(VolasError::Index(_))));

    let s = Column::str(vec!["a".into(), "b".into()]);
    assert!(matches!(
        s.selected_string_bytes(CombineOp::Keep, rev, ReductionOptions::default()),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        s.take(&[2]),
        Err(VolasError::Index(_))
    ));

    let df = DataFrame::from_columns(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], 3).unwrap();
    assert!(matches!(df.slice_rows_in_budget(2, 1, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::tracked()), Err(VolasError::Index(_))));
    assert!(matches!(df.slice_rows_in_budget(0, 4, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::tracked()), Err(VolasError::Index(_))));
}

#[test]
fn datetime_parse_classifies_extreme_years_and_epoch_overflow() {
    let format_overflows = [
        ("+300000000000-01-01", "%Y-%m-%d"),
        ("-300000000000-01-01", "%Y-%m-%d"),
        ("+300000000000-001", "%Y-%j"),
        ("+300000000000-W01-1", "%G-W%V-%u"),
        ("+300000000000-01-1", "%Y-%W-%u"),
        ("+300000000000", "%Y"),
        ("+99999999999999999999-01-01", "%Y-%m-%d"),
        ("99999999999999999999", "%s"),
        ("-99999999999999999999", "%s"),
    ];
    for (text, fmt) in format_overflows {
        assert!(
            matches!(explicit_utc(text, fmt), Err(VolasError::Overflow(_))),
            "expected Overflow for ({text:?}, {fmt:?}), got {:?}",
            explicit_utc(text, fmt)
        );
    }

    let plain_overflows = [
        "+300000000000-01-01",
        "-300000000000-01-01",
        "+300000000000-01-01Z",
        "+300000000000-01-01+08:00",
        "+99999999999999999999-01-01",
    ];
    for text in plain_overflows {
        assert!(
            matches!(datetime::parse_ns(text), Err(VolasError::Overflow(_))),
            "expected Overflow for {text:?}, got {:?}",
            datetime::parse_ns(text)
        );
    }

    // Malformed text or invalid calendar dates must stay Value even with huge numbers.
    let format_invalids = [
        ("99999999999999999999abc", "%s"),
        ("+300000000000-02-30", "%Y-%m-%d"),
        ("+99999999999999999999-02-30", "%Y-%m-%d"),
        ("+300000000000-01-01 25:00:00", "%Y-%m-%d %H:%M:%S"),
    ];
    for (text, fmt) in format_invalids {
        assert!(
            matches!(explicit_utc(text, fmt), Err(VolasError::Value(_))),
            "expected Value for ({text:?}, {fmt:?}), got {:?}",
            explicit_utc(text, fmt)
        );
    }

    let plain_invalids = [
        "+300000000000-02-30",
        "+99999999999999999999-02-30",
        "+300000000000-01-01+99:99",
    ];
    for text in plain_invalids {
        assert!(
            matches!(datetime::parse_ns(text), Err(VolasError::Value(_))),
            "expected Value for {text:?}, got {:?}",
            datetime::parse_ns(text)
        );
    }

    assert!(matches!(datetime::parse_freq_ns("99999999999999999999s"), Err(VolasError::Overflow(_))));
    assert!(matches!(datetime::parse_freq_ns("99999999999999999999bogus"), Err(VolasError::Value(_))));
    assert!(matches!(datetime::epoch_text_to_ns("1e999999999999", datetime::EpochUnit::Seconds), Err(VolasError::Overflow(_))));
    assert!(matches!(datetime::epoch_text_to_ns("1e-999999999999", datetime::EpochUnit::Seconds), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(datetime::epoch_text_to_ns("0e-999999999999", datetime::EpochUnit::Seconds).unwrap(), 0);
    assert!(matches!(datetime::epoch_text_to_ns("abc1e999999999999", datetime::EpochUnit::Seconds), Err(VolasError::Value(_))));
}

#[test]
fn static_dtype_check_precedes_argument_value_checks() {
    let s = Column::str(vec!["a".into()]);
    let dt = Column::datetime(vec![0]).unwrap();
    let lo = Some(ClipBound::Integer(5));
    let hi = Some(ClipBound::Integer(1));
    assert!(matches!(s.clip(lo, hi), Err(VolasError::DType(_))));
    assert!(matches!(s.unary(UnaryOp::Clip { lower: lo, upper: hi }), Err(VolasError::DType(_))));
    assert!(matches!(dt.clip(lo, hi), Err(VolasError::DType(_))));
    assert!(matches!(dt.unary(UnaryOp::Clip { lower: lo, upper: hi }), Err(VolasError::DType(_))));

    let mut budget = MemoryBudget::tracked();
    assert!(matches!(
        s.reduce(
            Reduction::Quantile { q: 2.0, interpolation: QuantileMethod::Linear },
            None,
            ReductionOptions::default(),
            &mut budget
        ),
        Err(VolasError::DType(_))
    ));

    assert!(matches!(
        CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds }.check(DType::Bool),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        CastTarget::Ingest {
            unit: volas_core::datetime::EpochUnit::Nanoseconds,
            format: None,
            tz: &Tz::Utc,
            errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        }
        .check(DType::Bool),
        Err(VolasError::DType(_))
    ));
}

#[test]
fn empty_f64_column_with_out_of_domain_i64_scalar_matches_all_na() {
    let empty = Column::f64(vec![]);
    let all_na = Column::na_of_in_budget(DType::F64, 1, &mut MemoryBudget::tracked()).unwrap();
    let scalar = Column::i64(vec![(1_i64 << 53) + 1]);

    for reflected in [false, true] {
        let cell = Operand::Cell { cell: &scalar, reflected };
        let empty_out = empty.binary(cell, BinOp::Add).unwrap();
        let all_na_out = all_na.binary(cell, BinOp::Add).unwrap();
        assert_eq!(empty_out.dtype(), DType::F64);
        assert_eq!(empty_out.len(), 0);
        assert_eq!(all_na_out.dtype(), DType::F64);
        assert_eq!(all_na_out.len(), 1);
        assert!(!all_na_out.is_valid(0));
    }
}

#[test]
fn invalid_positions_and_ranges_return_errors_without_panicking() {
    let len = 3usize;
    let width = 2usize;
    let bad_ranges = [(2, 1), (0, len + 1), (len, len + 1), (len + 1, len + 1), (0, usize::MAX), (usize::MAX, 0)];
    let bad_pos = [len, len + 1, usize::MAX];
    let bad_col_pos = [width, width + 1, usize::MAX];

    let buf = Buffer::from_vec(vec![10_i64, 20, 30]);
    let sbuf = StrBuffer::from_vec(vec!["a".into(), "b".into(), "c".into()]);
    let val = Validity::from_valid_iter(len, [true, false, true]).unwrap();
    let col = Column::i64(vec![10, 20, 30]);
    let scol = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let one = Column::i64(vec![99]);
    let idx = Index::positional(len).unwrap();
    let df = DataFrame::from_columns(
        vec!["a".into(), "b".into()],
        vec![col.clone(), scol.clone()],
        len,
    )
    .unwrap();
    let other_df = DataFrame::from_columns(
        vec!["a".into(), "b".into()],
        vec![Column::i64(vec![40]), Column::str(vec!["d".into()])],
        1,
    )
    .unwrap();

    // Every entry returns Result<(), VolasError> or Result<_, VolasError> mapped to Result<(), String>.
    type Case = (&'static str, Box<dyn FnMut() -> bool>);
    let mut cases: Vec<Case> = Vec::new();

    for (start, end) in bad_ranges {
        let b = buf.clone();
        cases.push(("Buffer::slice", Box::new(move || b.slice(start, end).is_err())));
        let sb = sbuf.clone();
        cases.push(("StrBuffer::slice", Box::new(move || sb.slice(start, end).is_err())));
        let v = val.clone();
        cases.push(("Validity::slice", Box::new(move || v.slice_in_budget(start, end, &mut MemoryBudget::tracked()).is_err())));
        let c = col.clone();
        cases.push(("Column::slice", Box::new(move || c.slice_in_budget(start, end, &mut MemoryBudget::tracked()).is_err())));
        let c = col.clone();
        cases.push(("Column::check_f64_export", Box::new(move || c.check_f64_export(start..end, None).is_err())));
        let sc = scol.clone();
        cases.push(("Column::selected_string_bytes", Box::new(move || {
            sc.selected_string_bytes(CombineOp::Keep, start..end, ReductionOptions::default()).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_in_budget", Box::new(move || {
            d.slice_rows_in_budget(start, end, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::tracked()).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::prepare_compact_tail_in", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            let mut scope = budget.scope();
            d.prepare_compact_tail_in(start, end, 0, |_| false, |_| false, &mut scope)
                .is_err()
        })));
        let d = df.clone();
        let o = other_df.clone();
        cases.push(("DataFrame::plan_append_in_window", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            d.plan_append_in_window(&o, start, end, &mut budget).is_err()
        })));
        let mut d = df.clone();
        let o = other_df.clone();
        cases.push(("DataFrame::append_in_window", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            d.append_in_window(&o, start, end, &mut budget).is_err()
        })));
    }

    for pos in bad_pos {
        let v = val.clone();
        cases.push(("Validity::take", Box::new(move || v.take(&[pos]).is_err())));
        let mut v = val.clone();
        cases.push(("Validity::set", Box::new(move || v.set(pos, len, false).is_err())));
        let c = col.clone();
        cases.push(("Column::numeric_scalar_at", Box::new(move || c.numeric_scalar_at(pos).is_err())));
        let c = col.clone();
        cases.push(("Column::take", Box::new(move || c.take(&[pos]).is_err())));
        let c = col.clone();
        cases.push(("Column::optional_gather_in", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            c.optional_gather_in([Some(pos)].into_iter(), &mut budget).is_err()
        })));
        let sc = scol.clone();
        cases.push(("Column::take (str)", Box::new(move || sc.take(&[pos]).is_err())));
        let c = col.clone();
        cases.push(("Column::reduce_selection", Box::new(move || {
            c.reduce_selection_in_budget(CombineOp::Sum, &[pos], ReductionOptions::default(), &mut MemoryBudget::tracked()).is_err()
        })));
        let mut c = col.clone();
        let src = col.clone();
        cases.push(("Column::set_last_from", Box::new(move || c.set_last_from_in_budget(&src, pos, &mut MemoryBudget::tracked()).is_err())));
        let mut c = col.clone();
        let o = one.clone();
        cases.push(("Column::scatter", Box::new(move || c.scatter_in_budget(&[pos], &o, &mut MemoryBudget::tracked()).is_err())));
        let mut ser = Series::new(Some("a".into()), col.clone(), SharedIndex::try_new(idx.clone()).unwrap()).unwrap();
        let o = one.clone();
        cases.push(("Series::scatter", Box::new(move || ser.scatter(&[pos], &o).is_err())));
        let ix = idx.clone();
        cases.push(("Index::take", Box::new(move || ix.take_in_budget(&[pos], &mut MemoryBudget::tracked()).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::take_in_budget", Box::new(move || d.take_in_budget(&[pos], &mut volas_core::MemoryBudget::tracked()).is_err())));
        let mut d = df.clone();
        let src = df.clone();
        cases.push(("replacement source row", Box::new(move || append_replacement(&mut d, &src, pos).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_in_budget", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            d.slice_rows_in_budget(pos, pos.saturating_add(1), volas_core::SliceMode::ReadOnly, &mut budget).is_err()
        })));
        cases.push(("RowGroups::new", Box::new(move || RowGroups::new(&[vec![pos]], len).is_err())));
        cases.push(("RowGroups::single", Box::new(move || RowGroups::single(&[pos], len).is_err())));
        cases.push(("RowGroups::from_offsets", Box::new(move || RowGroups::from_offsets(&[pos], &[0, 1], len).is_err())));
    }

    // Start-cursor APIs reject `len + 1` and `usize::MAX` (`len` is a valid empty-tail cursor).
    for start in [len + 1, usize::MAX] {
        let c = col.clone();
        cases.push(("Column::scatter_growth_bytes", Box::new(move || c.scatter_growth_bytes(start, false).is_err())));
        let mut c = col.clone();
        let o = one.clone();
        cases.push(("Column::write_rows", Box::new(move || c.write_rows(start, &o, &mut volas_core::MemoryBudget::tracked()).is_err())));
    }

    // Column-position APIs on DataFrame reject `width`, `width + 1`, `usize::MAX`.
    for pos in bad_col_pos {
        let mut d = df.clone();
        let c = col.clone();
        cases.push(("DataFrame::replace_column_at", Box::new(move || d.replace_column_at(pos, c.clone()).is_err())));
        let mut d = df.clone();
        let o = one.clone();
        cases.push(("DataFrame::write_column_rows", Box::new(move || d.write_column_rows(pos, 0, &o, &mut volas_core::MemoryBudget::tracked()).is_err())));
        let mut d = df.clone();
        cases.push(("DataFrame::prepare_column_scatter", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            let mut scope = budget.scope();
            let mut sink = scope.sink("test");
            let err = d.prepare_column_scatter(pos, 0, false, 0, &mut sink, "test").is_err();
            drop(sink);
            scope.commit();
            err
        })));
        let mut d = df.clone();
        cases.push(("DataFrame::write_admitted_scalar_at", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            let mut scope = budget.scope();
            let mut sink = scope.sink("test");
            let err = d.write_admitted_scalar_at(pos, 0, Scalar::I64(1), &mut sink).is_err();
            drop(sink);
            scope.commit();
            err
        })));
        let d = df.clone();
        cases.push(("DataFrame::row_duplicated", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            d.row_duplicated(Some(&[pos]), DuplicateKeep::First, &mut budget).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::cast_columns(oob)", Box::new(move || {
            let mut budget = MemoryBudget::tracked();
            d.cast_columns(&[(pos, CastTarget::DType(DType::F64))], &mut budget).is_err()
        })));
    }

    // Duplicate-position contract checks.
    let d = df.clone();
    cases.push(("DataFrame::cast_columns(dup)", Box::new(move || {
        let mut budget = MemoryBudget::tracked();
        matches!(
            d.cast_columns(&[(0, CastTarget::DType(DType::F64)), (0, CastTarget::DType(DType::I64))], &mut budget),
            Err(VolasError::Value(_))
        )
    })));
    cases.push(("RowGroups::from_offsets(reversed)", Box::new(|| {
        RowGroups::from_offsets(&[0, 1], &[0, 2, 1, 2], 3).is_err()
    })));

    for (name, mut f) in cases {
        assert!(f(), "Class A entry {name} must return Err on invalid input");
    }
}

#[test]
fn admitted_scalar_write_and_scatter_reject_unsupported_dtypes_without_panicking() {
    let mut budget = MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut sink = scope.sink("scatter test");
    let mut dt_df = DataFrame::new(
        vec!["t".into()],
        vec![Column::datetime(vec![1_000_000_000]).unwrap()],
        None,
    )
    .unwrap();
    assert!(matches!(
        dt_df.prepare_column_scatter(0, 0, true, 0, &mut sink, "scatter test"),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        dt_df.write_admitted_scalar_at(0, 0, Scalar::NA(DType::Datetime), &mut sink),
        Err(VolasError::DType(_))
    ));

    let mut str_df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into()])],
        None,
    )
    .unwrap();
    assert!(matches!(
        str_df.prepare_column_scatter(0, 0, true, 0, &mut sink, "scatter test"),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        str_df.write_admitted_scalar_at(0, 0, Scalar::NA(DType::Utf8), &mut sink),
        Err(VolasError::DType(_))
    ));
    drop(sink);
    scope.commit();
}

#[test]
fn capacity_arithmetic_and_allocation_admission_have_distinct_errors() {
    use volas_core::StrBufferBuilder;
    let budget_h = BudgetLedgerHandle::with_cap(0);
    let mut budget = budget_h.open_budget();
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("string storage");
        assert!(matches!(sink.vec::<u64>(usize::MAX), Err(VolasError::Overflow(_))));
        assert!(matches!(sink.reserve(1, 1), Err(VolasError::Memory(_))));
        drop(sink);
        scope.commit();
    }
    assert_eq!(budget_h.committed(), 0);

    assert!(matches!(StrBufferBuilder::try_with_total(usize::MAX, 0), Err(VolasError::Overflow(_))));
    assert!(matches!(
        StrBufferBuilder::try_with_total(1, usize::MAX as u128 + 1),
        Err(VolasError::Overflow(_)),
    ));
}

#[test]
fn impossible_capacity_and_actual_reservation_refusals_are_distinct() {
    use volas_core::column::join::ColumnSegment;
    use volas_core::materialization::checked_array_cells;

    assert!(matches!(
        Column::plan_join_segments(&[ColumnSegment::Missing(usize::MAX), ColumnSegment::Missing(1)], DType::I64),
        Err(VolasError::Overflow(message)) if message.contains("joined column length")
    ));
    assert!(matches!(
        checked_array_cells(&[usize::MAX, 2], size_of::<i64>(), "matrix cells"),
        Err(VolasError::Overflow(message)) if message.contains("matrix cells")
    ));

    let mut host = MemoryBudget::tracked();
    {
        let mut scope = host.scope();
        let mut sink = scope.sink("state cells");
        assert!(matches!(
            sink.vec::<u64>(isize::MAX as usize / size_of::<u64>() + 1),
            Err(VolasError::Overflow(message)) if message.contains("state cells")
        ));
        let (result, fired) = allocation::refuse_next_layout(size_of::<u64>(), align_of::<u64>(), || {
            sink.vec::<u64>(1)
        });
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(message)) if message.message == "cannot reserve 1 state cells"));
        assert_eq!(sink.vec::<u64>(1).unwrap().capacity(), 1);
        drop(sink);
        scope.commit();
    }

    let budget_h = BudgetLedgerHandle::with_cap(7);
    let mut budget = budget_h.open_budget();
    {
        use volas_core::materialization::{AllocPlan, VecLayout};
        let mut scope = budget.scope();
        let mut plan = AllocPlan::empty();
        let _ = plan.output(VecLayout::<u8>::new(8)).unwrap();
        let refusal = plan.fund(&mut scope, "state cells", 1).unwrap_err();
        assert!(matches!(refusal, VolasError::Memory(message) if message.message.contains("memory budget")));
        scope.commit();
    }
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn an_unrepresentable_group_output_reports_overflow_before_consulting_host_capacity() {
    let groups = RowGroups::single(&[0], 1).unwrap();
    let source = Column::i64(vec![5]);
    let spare = isize::MAX as usize / size_of::<i64>();
    assert!(matches!(
        groups.reduce_with_spare(&source, CombineOp::Keep, spare, 0),
        Err((0, VolasError::Overflow(message))) if message == "cannot reserve column values: capacity overflow",
    ));
    assert_eq!(groups.reduce_with_spare(&source, CombineOp::Keep, 1, 0).unwrap().as_i64().unwrap(), [5]);
}

#[test]
fn datetime_index_slicing_labels_refuse_budget_and_allocator_separately() {
    let index = Index::new(None, volas_core::IndexKind::Datetime(vec![10, 20, 30].into(), Tz::Utc)).unwrap();
    let short_h = BudgetLedgerHandle::with_cap(15);
    let mut short = short_h.open_budget();
    assert!(matches!(
        index.try_slice_in_budget(1, 3, &mut short),
        Err(VolasError::Memory(message)) if message.message.contains("2 datetime index labels") && message.message.contains("memory budget"),
    ));
    assert_eq!(short_h.committed(), 0);
    let exact_bytes = {
        use volas_core::materialization::{AllocLayout, BufferLayout};
        BufferLayout::<i64>::new(2).exact_bytes().unwrap()
    };
    assert!(exact_bytes >= 16);
    let one_short_h = BudgetLedgerHandle::with_cap(exact_bytes as u64 - 1);
    let mut one_short = one_short_h.open_budget();
    assert!(matches!(
        index.try_slice_in_budget(1, 3, &mut one_short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(one_short_h.report().committed_bytes, 0);
    let exact_h = BudgetLedgerHandle::with_cap(exact_bytes as u64);
    let mut exact = exact_h.open_budget();
    let (error, fired) = allocation::refuse_next_layout(16, align_of::<i64>(), || {
        index.try_slice_in_budget(1, 3, &mut exact)
    });
    assert!(fired);
    assert!(matches!(error, Err(VolasError::Memory(message)) if message.message == "cannot reserve 2 datetime index labels"));
    assert_eq!(exact_h.committed(), 0);
    let sliced = index.try_slice_in_budget(1, 3, &mut exact).unwrap();
    assert_eq!(sliced.to_i64_labels_in(&mut MemoryBudget::tracked().scope().sink("test")).unwrap().as_slice(), &[20, 30]);
    assert_eq!(exact_h.report().committed_bytes, exact_bytes);
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let mut budget = volas_core::MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut sink = scope.sink("strptime");
    let parser = volas_core::datetime::Strptime::new_in(format, &mut sink)?;
    let out = parser
        .parse_in(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut sink)?
        .expect("strict explicit parse yields an instant");
    drop(sink);
    scope.commit();
    Ok(out)
}
