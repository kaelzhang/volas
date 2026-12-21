use volas_core::index::SharedIndex;
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[path = "support/allocation.rs"]
mod allocation;

use volas_core::budget::{checked_array_cells, try_alloc_exact_vec};
use volas_core::{
    datetime, BinOp, Buffer, CastTarget, ClipBound, Column, CombineOp, DataFrame, DType,
    DatetimeParseErrors, DuplicateKeep, FloatNaNMode, Index, MemoryBudget, Operand,
    QuantileMethod, Reduction, ReductionOptions, RowGroups, Series, StrBuffer, Tz, UnaryOp,
    Validity, VolasError,
};

#[test]
fn cast_columns_rejects_duplicate_positions_without_panic() {
    let df = DataFrame::from_columns(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], 3).unwrap();
    let targets = [
        (0, CastTarget::DType(DType::F64)),
        (0, CastTarget::DType(DType::I64)),
    ];
    let budget = MemoryBudget::tracked();
    assert!(matches!(df.cast_columns_funded(&targets, &budget), Err(VolasError::Value(_))));
    let targets_str = [
        (0, CastTarget::DType(DType::Utf8)),
        (0, CastTarget::DType(DType::F64)),
    ];
    assert!(matches!(df.cast_columns_funded(&targets_str, &budget), Err(VolasError::Value(_))));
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
    let budget = MemoryBudget::tracked();
    assert!(matches!(df.slice_rows_funded(2, 1, volas_core::SliceMode::ReadOnly, &budget), Err(VolasError::Index(_))));
    assert!(matches!(df.slice_rows_funded(0, 4, volas_core::SliceMode::ReadOnly, &budget), Err(VolasError::Index(_))));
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

    let budget = MemoryBudget::tracked();
    assert!(matches!(
        s.reduce_funded(
            Reduction::Quantile { q: 2.0, interpolation: QuantileMethod::Linear },
            ReductionOptions::default(),
            &budget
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
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "na").unwrap();
    let all_na = Column::na_of_funded(DType::F64, 1, &mut res).unwrap();
    drop(res);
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
        let c = col.clone();
        cases.push(("Column::slice_in_ar7_budget", Box::new(move || c.slice_in_ar7_budget(start, end, &MemoryBudget::tracked()).is_err())));
        let c = col.clone();
        cases.push(("Column::check_f64_export", Box::new(move || c.check_f64_export(start..end, None).is_err())));
        let sc = scol.clone();
        cases.push(("Column::selected_string_bytes", Box::new(move || {
            sc.selected_string_bytes(CombineOp::Keep, start..end, ReductionOptions::default()).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_funded", Box::new(move || {
            d.slice_rows_funded(start, end, volas_core::SliceMode::ReadOnly, &MemoryBudget::tracked()).is_err()
        })));
        let mut d = df.clone();
        cases.push(("DataFrame::compact_tail_funded", Box::new(move || {
            let budget = MemoryBudget::tracked();
            d.compact_tail_funded(start, end, Index::positional(0).unwrap(), &budget).is_err()
        })));
        let mut d = df.clone();
        let o = other_df.clone();
        cases.push(("DataFrame::append_in_window_funded", Box::new(move || {
            let budget = MemoryBudget::tracked();
            d.append_in_window_funded(&o, start, end, &budget).is_err()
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
        cases.push(("Column::optional_gather_funded", Box::new(move || {
            let budget = MemoryBudget::tracked();
            let mut res = budget.try_reserve(0, "gather").unwrap();
            c.optional_gather_funded(&[Some(pos)], &mut res).is_err()
        })));
        let sc = scol.clone();
        cases.push(("Column::take (str)", Box::new(move || sc.take(&[pos]).is_err())));
        let c = col.clone();
        cases.push(("Column::reduce_selection_funded", Box::new(move || {
            c.reduce_selection_funded(CombineOp::Sum, &[pos], ReductionOptions::default(), &MemoryBudget::tracked()).is_err()
        })));
        let mut c = col.clone();
        let src = col.clone();
        cases.push(("Column::set_last_from_funded", Box::new(move || c.set_last_from_funded(&src, pos, &MemoryBudget::tracked()).is_err())));
        let mut c = col.clone();
        let o = one.clone();
        cases.push(("Column::scatter_funded", Box::new(move || c.scatter_funded(&[pos], &o, &MemoryBudget::tracked()).is_err())));
        let mut ser = Series::new(Some("a".into()), col.clone(), SharedIndex::try_new(idx.clone()).unwrap()).unwrap();
        let o = one.clone();
        cases.push(("Series::scatter_funded", Box::new(move || ser.scatter_funded(&[pos], &o, &MemoryBudget::tracked()).is_err())));
        let ix = idx.clone();
        cases.push(("Index::take_funded", Box::new(move || ix.take_funded(&[pos], &MemoryBudget::tracked()).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::take_funded", Box::new(move || d.take_funded(&[pos], &MemoryBudget::tracked()).is_err())));
        let mut d = df.clone();
        let src = df.clone();
        cases.push(("replacement source row", Box::new(move || append_replacement(&mut d, &src, pos).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_funded", Box::new(move || {
            let budget = MemoryBudget::tracked();
            d.slice_rows_funded(pos, pos.saturating_add(1), volas_core::SliceMode::ReadOnly, &budget).is_err()
        })));
        cases.push(("RowGroups::new", Box::new(move || RowGroups::new(&[vec![pos]], len).is_err())));
        cases.push(("RowGroups::single", Box::new(move || RowGroups::single(&[pos], len).is_err())));
        cases.push(("RowGroups::from_offsets", Box::new(move || RowGroups::from_offsets(&[pos], &[0, 1], len).is_err())));
    }

    // Out-of-bounds row positions on write_rows_funded reject `len`, `len + 1`, and `usize::MAX`.
    for start in [len, len + 1, usize::MAX] {
        let mut c = col.clone();
        let o = one.clone();
        cases.push(("Column::write_rows_funded", Box::new(move || c.write_rows_funded(&[start], &o, &MemoryBudget::tracked()).is_err())));
    }

    // Column-position APIs on DataFrame reject `width`, `width + 1`, `usize::MAX`.
    for pos in bad_col_pos {
        let mut d = df.clone();
        let c = col.clone();
        cases.push(("DataFrame::replace_column_at", Box::new(move || d.replace_column_at(pos, c.clone()).is_err())));
        let mut d = df.clone();
        let o = one.clone();
        cases.push(("DataFrame::stage_cell_writes_funded(oob col)", Box::new(move || {
            let budget = MemoryBudget::tracked();
            d.stage_cell_writes_funded(
                &[volas_core::CellWrite { col: pos, rows: vec![0], values: o.clone() }],
                &budget,
            )
            .is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::cast_columns_funded(oob)", Box::new(move || {
            let budget = MemoryBudget::tracked();
            d.cast_columns_funded(&[(pos, CastTarget::DType(DType::F64))], &budget).is_err()
        })));
    }
    let d = df.clone();
    cases.push(("DataFrame::row_duplicated_funded(missing subset)", Box::new(move || {
        let budget = MemoryBudget::tracked();
        d.row_duplicated_funded(Some(&["missing"]), DuplicateKeep::First, &budget).is_err()
    })));

    // Duplicate-position contract checks.
    let d = df.clone();
    cases.push(("DataFrame::cast_columns_funded(dup)", Box::new(move || {
        let budget = MemoryBudget::tracked();
        matches!(
            d.cast_columns_funded(&[(0, CastTarget::DType(DType::F64)), (0, CastTarget::DType(DType::I64))], &budget),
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
    let budget = MemoryBudget::tracked();
    let mut dt_df = DataFrame::new(
        vec!["t".into()],
        vec![Column::datetime(vec![1_000_000_000]).unwrap()],
        None,
    )
    .unwrap();
    assert!(matches!(
        dt_df.stage_cell_writes_funded(
            &[volas_core::CellWrite { col: 0, rows: vec![0], values: Column::i64(vec![1]) }],
            &budget,
        ),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        dt_df.columns()[0].clone().scatter_funded(&[0], &Column::str(vec!["x".into()]), &budget),
        Err(VolasError::DType(_))
    ));

    let mut str_df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into()])],
        None,
    )
    .unwrap();
    assert!(matches!(
        str_df.stage_cell_writes_funded(
            &[volas_core::CellWrite { col: 0, rows: vec![0], values: Column::i64(vec![1]) }],
            &budget,
        ),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        str_df.columns()[0].clone().scatter_funded(&[0], &Column::bool(vec![true]), &budget),
        Err(VolasError::DType(_))
    ));
}

#[test]
fn capacity_arithmetic_and_allocation_admission_have_distinct_errors() {
    use volas_core::StrBufferBuilder;
    let budget = MemoryBudget::with_cap_and_quantum(0, 1);
    {
        let mut res = budget.try_reserve(0, "string storage").unwrap();
        assert!(matches!(
            try_alloc_exact_vec::<u64>(usize::MAX, &mut res, "string storage"),
            Err(VolasError::Overflow(_))
        ));
        assert!(matches!(budget.try_reserve(1, "string storage"), Err(VolasError::Memory(_))));
    }
    assert_eq!(budget.report().reserved_bytes, 0);

    assert!(matches!(StrBufferBuilder::try_with_total(usize::MAX, 0), Err(VolasError::Overflow(_))));
    assert!(matches!(
        StrBufferBuilder::try_with_total(1, usize::MAX as u128 + 1),
        Err(VolasError::Overflow(_)),
    ));
}

#[test]
fn impossible_capacity_and_actual_reservation_refusals_are_distinct() {
    assert!(matches!(
        checked_array_cells(&[usize::MAX, 2], size_of::<i64>(), "matrix cells"),
        Err(VolasError::Overflow(message)) if message.contains("matrix cells")
    ));

    let host = MemoryBudget::tracked();
    {
        let mut res = host.try_reserve(0, "state cells").unwrap();
        assert!(matches!(
            try_alloc_exact_vec::<u64>(isize::MAX as usize / size_of::<u64>() + 1, &mut res, "state cells"),
            Err(VolasError::Overflow(message)) if message.contains("state cells")
        ));
        let (result, fired) = allocation::refuse_next_layout(size_of::<u64>(), align_of::<u64>(), || {
            try_alloc_exact_vec::<u64>(1, &mut res, "state cells")
        });
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(message)) if message.message == "cannot reserve 1 state cells"));
        assert_eq!(try_alloc_exact_vec::<u64>(1, &mut res, "state cells").unwrap().capacity(), 1);
    }

    let budget = MemoryBudget::with_cap_and_quantum(7, 1);
    let refusal = budget.try_reserve(8, "state cells").unwrap_err();
    assert!(matches!(refusal, VolasError::Memory(message) if message.message.contains("memory budget")));
    assert_eq!(budget.report().reserved_bytes, 0);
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
    let short = MemoryBudget::with_cap_and_quantum(15, 1);
    assert!(matches!(
        index.slice_funded(1, 3, &short),
        Err(VolasError::Memory(message)) if message.message.contains("index slice") && message.message.contains("memory budget"),
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    let exact_bytes = (2 * size_of::<i64>()) as u64;
    assert_eq!(exact_bytes, 16);
    let one_short = MemoryBudget::with_cap_and_quantum(exact_bytes - 1, 1);
    assert!(matches!(
        index.slice_funded(1, 3, &one_short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(one_short.report().reserved_bytes, 0);
    let exact = MemoryBudget::with_cap_and_quantum(exact_bytes, 1);
    let (error, fired) = allocation::refuse_next_layout(16, align_of::<i64>(), || {
        index.slice_funded(1, 3, &exact)
    });
    assert!(fired);
    assert!(matches!(error, Err(VolasError::Memory(message)) if message.message == "cannot reserve 2 index slice"));
    assert_eq!(exact.report().reserved_bytes, 0);
    let sliced = index.slice_funded(1, 3, &exact).unwrap();
    let probe = MemoryBudget::tracked();
    let mut lres = probe.try_reserve(0, "test").unwrap();
    assert_eq!(sliced.to_i64_labels_funded(&mut lres).unwrap().as_slice(), &[20, 30]);
    assert_eq!(exact.report().reserved_bytes, exact_bytes);
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime")?;
    let parser = volas_core::datetime::Strptime::new_funded(format, &mut res)?;
    let out = parser
        .parse_funded(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &mut res)?
        .expect("strict explicit parse yields an instant");
    Ok(out)
}
