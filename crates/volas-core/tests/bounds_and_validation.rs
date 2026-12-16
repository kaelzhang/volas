use volas_core::index::SharedIndex;
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[path = "support/allocation.rs"]
mod allocation;

use volas_core::{
    datetime, BinOp, Buffer, BufferKind, CastTarget, ClipBound, Column, CombineOp, DataFrame,
    DType, DatetimeParseErrors, DuplicateKeep, FloatNaNMode, Index, Lifetime, MaterializationPlan,
    MemoryBudget, Operand, QuantileInterpolation, Reduction, ReductionOptions, RowGroups, Scalar,
    Series, SharingMode, StrBuffer, Tz, UnaryOp, Validity, VolasError,
};

#[test]
fn cast_columns_rejects_duplicate_positions_without_panic() {
    let df = DataFrame::from_columns(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], 3).unwrap();
    let targets = [
        (0, CastTarget::DType(DType::F64)),
        (0, CastTarget::DType(DType::I64)),
    ];
    let mut budget = MemoryBudget::host_default();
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
        s.gather_buffer_kind([2].into_iter(), 0, 0),
        Err(VolasError::Index(_))
    ));

    let df = DataFrame::from_columns(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], 3).unwrap();
    assert!(matches!(df.slice_rows_in_budget(2, 1, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::host_default()), Err(VolasError::Index(_))));
    assert!(matches!(df.slice_rows_in_budget(0, 4, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::host_default()), Err(VolasError::Index(_))));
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

    let mut budget = MemoryBudget::host_default();
    assert!(matches!(
        s.reduce(
            Reduction::Quantile { q: 2.0, interpolation: QuantileInterpolation::Linear },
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
    let all_na = Column::na_of(DType::F64, 1).unwrap();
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
        cases.push(("Validity::slice", Box::new(move || v.slice(start, end).is_err())));
        let c = col.clone();
        cases.push(("Column::slice", Box::new(move || c.slice(start, end).is_err())));
        let c = col.clone();
        cases.push(("Column::slice_admitted", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            let (plan, slot) = MaterializationPlan::single("test", 0, BufferKind::Overhead { bytes: 0 });
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let err = c.slice_admitted(start, end, &mut admitted, slot).is_err();
            admitted.finish();
            err
        })));
        let c = col.clone();
        cases.push(("Column::check_f64_export", Box::new(move || c.check_f64_export(start..end, None).is_err())));
        let sc = scol.clone();
        cases.push(("Column::selected_string_bytes", Box::new(move || {
            sc.selected_string_bytes(CombineOp::Keep, start..end, ReductionOptions::default()).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_in_budget", Box::new(move || {
            d.slice_rows_in_budget(start, end, volas_core::SliceMode::ReadOnly, &mut MemoryBudget::host_default()).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::prepare_compact_tail", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            let mut mat = MaterializationPlan::new("test", 0);
            let idx_slot = mat.push(BufferKind::Overhead { bytes: 0 }, SharingMode::ZeroCopy, Lifetime::Persistent);
            let col_slot = mat.push(BufferKind::Overhead { bytes: 0 }, SharingMode::ZeroCopy, Lifetime::Persistent);
            let _ = mat.push(BufferKind::Overhead { bytes: 0 }, SharingMode::ZeroCopy, Lifetime::Persistent);
            let mut scope = budget.scope();
            let mut admitted = mat.admit(&mut scope).unwrap();
            let err = d
                .prepare_compact_tail(start, end, 0, |_| false, |_| false, &mut admitted, idx_slot, col_slot)
                .is_err();
            admitted.finish();
            err
        })));
        let d = df.clone();
        let o = other_df.clone();
        cases.push(("DataFrame::plan_append_in_window", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            d.plan_append_in_window(&o, start, end, &mut budget).is_err()
        })));
        let mut d = df.clone();
        let o = other_df.clone();
        cases.push(("DataFrame::append_in_window", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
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
        cases.push(("Column::optional_gather_admitted", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            let kind = BufferKind::Overhead { bytes: 0 };
            let (plan, slot) = MaterializationPlan::single("optional gather", 1, kind);
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            c.optional_gather_admitted([Some(pos)].into_iter(), kind, &mut admitted, slot).is_err()
        })));
        let c = col.clone();
        cases.push(("Column::gather_admitted", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            let (plan, slot) = MaterializationPlan::single("test", 0, BufferKind::Overhead { bytes: 0 });
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let err = c.gather_admitted([pos].into_iter(), 0, 0, &mut admitted, slot).is_err();
            admitted.finish();
            err
        })));
        let c = col.clone();
        cases.push(("Column::optional_gather_admitted", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            let (plan, slot) = MaterializationPlan::single("test", 0, BufferKind::Overhead { bytes: 0 });
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let err = c
                .optional_gather_admitted([Some(pos)].into_iter(), BufferKind::Overhead { bytes: 0 }, &mut admitted, slot)
                .is_err();
            admitted.finish();
            err
        })));
        let sc = scol.clone();
        cases.push(("Column::gather_buffer_kind", Box::new(move || sc.gather_buffer_kind([pos].into_iter(), 0, 0).is_err())));
        let c = col.clone();
        cases.push(("Column::reduce_selection", Box::new(move || {
            c.reduce_selection(CombineOp::Sum, &[pos], ReductionOptions::default()).is_err()
        })));
        let mut c = col.clone();
        let src = col.clone();
        cases.push(("Column::set_last_from", Box::new(move || c.set_last_from(&src, pos).is_err())));
        let mut c = col.clone();
        let o = one.clone();
        cases.push(("Column::scatter", Box::new(move || c.scatter(&[pos], &o).is_err())));
        let mut ser = Series::new(Some("a".into()), col.clone(), SharedIndex::try_new(idx.clone()).unwrap()).unwrap();
        let o = one.clone();
        cases.push(("Series::scatter", Box::new(move || ser.scatter(&[pos], &o).is_err())));
        let ix = idx.clone();
        cases.push(("Index::take", Box::new(move || ix.take(&[pos]).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::take_in_budget", Box::new(move || d.take_in_budget(&[pos], &mut volas_core::MemoryBudget::host_default()).is_err())));
        let mut d = df.clone();
        let src = df.clone();
        cases.push(("replacement source row", Box::new(move || append_replacement(&mut d, &src, pos).is_err())));
        let d = df.clone();
        cases.push(("DataFrame::slice_rows_in_budget", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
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
        cases.push(("Column::write_rows", Box::new(move || c.write_rows(start, &o, &volas_core::MemoryBudget::host_default()).is_err())));
    }

    // Column-position APIs on DataFrame reject `width`, `width + 1`, `usize::MAX`.
    for pos in bad_col_pos {
        let mut d = df.clone();
        let c = col.clone();
        cases.push(("DataFrame::replace_column_at", Box::new(move || d.replace_column_at(pos, c.clone()).is_err())));
        let mut d = df.clone();
        let o = one.clone();
        cases.push(("DataFrame::write_column_rows", Box::new(move || d.write_column_rows(pos, 0, &o, &volas_core::MemoryBudget::host_default()).is_err())));
        let mut d = df.clone();
        cases.push(("DataFrame::prepare_column_scatter", Box::new(move || {
            let ws = MemoryBudget::host_default().workspace("test");
            d.prepare_column_scatter(pos, 0, false, 0, &ws, "test").is_err()
        })));
        let mut d = df.clone();
        cases.push(("DataFrame::write_admitted_scalar_at", Box::new(move || {
            d.write_admitted_scalar_at(pos, 0, Scalar::I64(1)).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::row_duplicated", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            d.row_duplicated(Some(&[pos]), DuplicateKeep::First, &mut budget).is_err()
        })));
        let d = df.clone();
        cases.push(("DataFrame::cast_columns(oob)", Box::new(move || {
            let mut budget = MemoryBudget::host_default();
            d.cast_columns(&[(pos, CastTarget::DType(DType::F64))], &mut budget).is_err()
        })));
    }

    // Duplicate-position contract checks.
    let d = df.clone();
    cases.push(("DataFrame::cast_columns(dup)", Box::new(move || {
        let mut budget = MemoryBudget::host_default();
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
    let ws = MemoryBudget::host_default().workspace("scatter test");
    let mut dt_df = DataFrame::new(
        vec!["t".into()],
        vec![Column::datetime(vec![1_000_000_000]).unwrap()],
        None,
    )
    .unwrap();
    assert!(matches!(
        dt_df.prepare_column_scatter(0, 0, true, 0, &ws, "scatter test"),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        dt_df.write_admitted_scalar_at(0, 0, Scalar::NA(DType::Datetime)),
        Err(VolasError::DType(_))
    ));

    let mut str_df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["a".into()])],
        None,
    )
    .unwrap();
    assert!(matches!(
        str_df.prepare_column_scatter(0, 0, true, 0, &ws, "scatter test"),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        str_df.write_admitted_scalar_at(0, 0, Scalar::NA(DType::Utf8)),
        Err(VolasError::DType(_))
    ));
}

#[test]
fn capacity_arithmetic_and_allocation_admission_have_distinct_errors() {
    use volas_core::{BufferKind, MaterializationPlan, MemoryBudget, StrBufferBuilder};
    let (plan, slot) = MaterializationPlan::single("string storage", 1, BufferKind::Overhead { bytes: 0 });
    let mut budget = MemoryBudget::with_cap(Some(0));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    assert!(matches!(admitted.alloc_str_builder(slot, 1, usize::MAX, 0, 0), Err(VolasError::Overflow(_))));
    let mut existing = vec![3u8];
    assert!(matches!(admitted.reserve_existing(slot, &mut existing, usize::MAX), Err(VolasError::Overflow(_))));
    assert_eq!(existing, [3]);
    admitted.finish();
    drop(scope);
    assert_eq!(budget.committed(), 0);

    assert!(matches!(StrBufferBuilder::try_with_total(usize::MAX, 0), Err(VolasError::Overflow(_))));
    assert!(matches!(
        StrBufferBuilder::try_with_total(1, usize::MAX as u128 + 1),
        Err(VolasError::Overflow(_)),
    ));
    let (plan, _) = MaterializationPlan::single("string storage", 1, BufferKind::Overhead { bytes: 1 });
    let mut scope = budget.scope();
    assert!(matches!(plan.admit(&mut scope), Err(VolasError::Memory(_))));
}

#[test]
fn impossible_capacity_and_actual_reservation_refusals_are_distinct() {
    use volas_core::column::join::ColumnSegment;
    use volas_core::materialization::{checked_array_cells, StateWorkspace};

    assert!(matches!(
        Column::plan_join_segments(&[ColumnSegment::Missing(usize::MAX), ColumnSegment::Missing(1)], DType::I64),
        Err(VolasError::Overflow(message)) if message.contains("joined column length")
    ));
    assert!(matches!(
        checked_array_cells(&[usize::MAX, 2], size_of::<i64>(), "matrix cells"),
        Err(VolasError::Overflow(message)) if message.contains("matrix cells")
    ));

    let mut workspace = StateWorkspace::admit("state cells", 0, 8, &mut MemoryBudget::host_default()).unwrap();
    let mut reservation = workspace.claim(1, 8).unwrap();
    assert!(matches!(
        reservation.alloc_vec::<u64>(isize::MAX as usize / size_of::<u64>() + 1),
        Err(VolasError::Overflow(message)) if message.contains("state cells")
    ));
    let (result, fired) = allocation::refuse_next_layout(size_of::<u64>(), align_of::<u64>(), || {
        reservation.alloc_vec::<u64>(1)
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(message)) if message == "cannot reserve 1 state cells"));
    assert_eq!(reservation.alloc_vec::<u64>(1).unwrap().capacity(), 1);

    let mut budget = MemoryBudget::with_cap(Some(7));
    let refusal = StateWorkspace::admit("state cells", 0, 8, &mut budget);
    assert!(matches!(refusal, Err(VolasError::Memory(message)) if message.contains("memory budget")));
    assert_eq!(budget.committed(), 0);
}

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

fn capacity_arithmetic_bypasses(source: &str, require_shared_error: bool) -> Vec<usize> {
    use prod_source::Token::{Ident, Punct};
    let tokens = prod_source::tokenize_rust(source);
    tokens.iter().enumerate().filter_map(|(index, &(line, token))| {
        let array_layout = matches!(
            tokens.get(index..index + 4),
            Some([(_, Ident("Layout")), (_, Punct(b':')), (_, Punct(b':')), (_, Ident("array"))])
        );
        if !array_layout && !matches!(token, Ident("checked_add" | "checked_mul" | "try_from")) {
            return None;
        }
        let mut error_conversion = false;
        for &(_, token) in &tokens[index + 1..] {
            match token {
                Punct(b';' | b'?') => break,
                Ident("ok_or_else" | "map_err") => error_conversion = true,
                Ident("reservation_error") if error_conversion => return Some(line),
                Ident("Memory" | "Overflow") if error_conversion && require_shared_error => return Some(line),
                Ident("capacity_overflow") if error_conversion => break,
                _ => {},
            }
        }
        None
    }).collect()
}

#[test]
fn capacity_error_scan_distinguishes_arithmetic_from_allocator_refusal() {
    assert_eq!(capacity_arithmetic_bypasses(
        "let count = len.checked_add(spare).ok_or_else(|| reservation_error(n, role))?;", false,
    ), [1]);
    assert_eq!(capacity_arithmetic_bypasses(
        "let count = usize::try_from(bytes).map_err(|_| reservation_error(n, role))?;", false,
    ), [1]);
    assert!(capacity_arithmetic_bypasses(
        "let count = len.checked_add(spare).ok_or_else(|| capacity_overflow(role))?;
         rows.try_reserve_exact(count).map_err(|_| reservation_error(count, role))?;", true,
    ).is_empty());
    for bypass in [
        "first.checked_add(tail).ok_or_else(|| VolasError :: Overflow(message))?",
        "Layout :: array::<T>(width).map_err(|failure| reservation_error(width, role))?",
        "rows.checked_mul(columns).ok_or_else(|| VolasError :: Memory(message))?",
    ] {
        assert_eq!(capacity_arithmetic_bypasses(bypass, true), [1], "{bypass}");
    }
}

#[test]
fn production_capacity_arithmetic_uses_the_overflow_variant() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in prod_source::production_rs_files(&root) {
        let source = prod_source::prod_source(&std::fs::read_to_string(&path).unwrap());
        let relative = path.strip_prefix(&root).unwrap();
        let shared_owner = matches!(
            relative.to_str(),
            Some("column/join.rs" | "materialization/state.rs" | "materialization/mod.rs" | "materialization/alloc.rs"),
        );
        let wrong_errors = capacity_arithmetic_bypasses(&source, shared_owner);
        assert!(wrong_errors.is_empty(), "{path:?}: capacity arithmetic bypasses the error owner on {wrong_errors:?}");
    }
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
    let mut short = MemoryBudget::with_cap(Some(15));
    assert!(matches!(
        index.try_slice_in_budget(1, 3, &mut short),
        Err(VolasError::Memory(message)) if message.contains("2 datetime index labels") && message.contains("memory budget"),
    ));
    assert_eq!(short.committed(), 0);
    let mut exact = MemoryBudget::with_cap(Some(16));
    let (error, fired) = allocation::refuse_next_layout(16, align_of::<i64>(), || {
        index.try_slice_in_budget(1, 3, &mut exact)
    });
    assert!(fired);
    assert!(matches!(error, Err(VolasError::Memory(message)) if message == "cannot reserve 2 datetime index labels"));
    assert_eq!(exact.committed(), 0);
    assert_eq!(index.try_slice_in_budget(1, 3, &mut exact).unwrap().to_i64_labels().unwrap(), [20, 30]);
    assert_eq!(exact.committed(), 16);
}

fn explicit_utc(text: &str, format: &str) -> volas_core::Result<i64> {
    let budget = volas_core::MemoryBudget::host_default();
    Ok(volas_core::datetime::Strptime::new_in_budget(format, &budget)?
        .parse_in_budget(text, &volas_core::Tz::Utc, volas_core::DatetimeParseErrors::Raise, &budget)?
        .expect("strict explicit parse yields an instant"))
}
