mod support;

use support::{assert_reclaimed, capped_budget, tracked_budget};
use volas_core::budget::{try_alloc_exact_vec, KeepAlive, LeaseBag, MemoryHold};
use volas_core::index::SharedIndex;
#[path = "support/allocation.rs"]
mod allocation;

use allocation::{measure, measure_peak};
use volas_core::{
    datetime::NAT, BoolOp, Buffer, CastTarget, Column, ColumnView, DType, DataFrame, Index,
    IndexKind, MemoryBudget, Operand, Series, StrBuffer, Tz, Validity, VolasError,
};

fn utf8_buffer_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * std::mem::size_of::<i64>() + payload) as u64
}

fn validity_bytes(n: usize) -> u64 {
    (n.div_ceil(64) * std::mem::size_of::<u64>()) as u64
}

fn timestamps(epochs: Vec<i64>) -> Column {
    let valid = Validity::from_valid_iter(epochs.len(), epochs.iter().map(|&v| v != NAT)).unwrap();
    Column::datetime_with(epochs, valid).unwrap()
}

#[test]
fn datetime_to_integer_reuses_admitted_values_and_validity() {
    let target = CastTarget::DType(DType::I64);
    for epochs in [vec![], vec![-1, 0, 3], vec![-1, NAT, 3], vec![1_704_187_800_123_456_789, NAT]] {
        let input = timestamps(epochs);
        assert!(target.check(DType::Datetime).is_ok());
        let budget = tracked_budget();
        let integers = input.astype_funded(target, &budget).unwrap();
        let reserved = budget.report().reserved_bytes;
        let peak_before = budget.report().peak_reserved_bytes;
        let second = input.astype_funded(target, &budget).unwrap();
        assert_eq!(budget.report().reserved_bytes, reserved);
        assert_eq!(budget.report().peak_reserved_bytes, peak_before);
        let pre_admitted = tracked_budget();
        let mut pre = input.clone();
        pre.admit_on(&pre_admitted, "pre-admit").unwrap();
        pre_admitted.reset_peak();
        let before = pre_admitted.report().reserved_bytes;
        let _reused = pre.astype_funded(target, &pre_admitted).unwrap();
        assert_eq!(pre_admitted.report().reserved_bytes, before);
        assert_eq!(pre_admitted.report().peak_reserved_bytes, before);
        assert_eq!(integers.as_i64().unwrap(), input.as_datetime().unwrap());
        assert_eq!(integers.validity_mask(true).unwrap(), input.validity_mask(true).unwrap());
        assert_eq!(integers, second);
    }
}

#[test]
fn epoch_cast_round_trips_values_and_validity_under_the_serving_budget() {
    let to_int = CastTarget::DType(DType::I64);
    let to_datetime = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds };
    for epochs in [vec![], vec![0, -7, 12], vec![0, NAT, 12]] {
        let stamps = timestamps(epochs);
        let budget = tracked_budget();
        let ints = stamps.astype_funded(to_int, &budget).unwrap();
        let baseline = budget.report().reserved_bytes;
        let round_trip = ints.astype_funded(to_datetime, &budget).unwrap();
        assert!(round_trip.equals(&stamps));
        drop(round_trip);
        assert_eq!(budget.report().reserved_bytes, baseline);
    }
}

#[test]
fn cast_refusal_precedes_conversion_and_keeps_prior_commitments() {
    let invalid = Column::i64(vec![i64::MAX]);
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds };
    let budget = capped_budget(8);
    let mut res = budget.try_reserve(0, "resident values").unwrap();
    let retained = try_alloc_exact_vec::<i64>(1, &mut res, "resident values").unwrap();
    assert!(matches!(invalid.astype_funded(target, &budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, 8);
    assert_eq!(invalid.as_i64().unwrap(), [i64::MAX]);
    drop(retained);
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);

    let frame = DataFrame::new(
        vec!["dense".into(), "nullable".into()],
        vec![Column::datetime(vec![1, 2]).unwrap(), timestamps(vec![3, NAT])],
        None,
    ).unwrap();
    let integer = CastTarget::DType(DType::I64);
    let targets = [(0, integer), (1, integer)];
    let zero = capped_budget(0);
    assert!(matches!(frame.cast_columns_funded(&targets, &zero), Err(VolasError::Memory(_))));
    assert_eq!(zero.report().reserved_bytes, 0);
    let out = frame.cast_columns_funded(&targets, &MemoryBudget::tracked()).unwrap();
    assert_eq!(out.columns()[0].as_i64().unwrap(), &[1, 2]);
    assert_eq!(out.columns()[1].as_i64().unwrap()[0], 3);
    assert_eq!(out.columns()[1].validity_mask(true).unwrap(), [true, false]);

    let epochs = DataFrame::new(
        vec!["first".into(), "second".into()],
        vec![Column::i64_from_options([Some(1), None]), Column::i64(vec![2, i64::MAX])],
        None,
    ).unwrap();
    let old = epochs.try_clone().unwrap();
    let budget = tracked_budget();
    assert!(matches!(epochs.cast_columns_funded(&[(0, target), (1, target)], &budget), Err(VolasError::Overflow(_))));
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(epochs.equals(&old));
}

#[test]
fn float_bitwise_and_window_admission_have_named_failures() {
    let f64s = Column::f64(vec![1.5, f64::NAN]);
    let f32s = Column::f32(vec![1.5, f32::NAN]);
    let scalar = Column::f64(vec![1.5]);
    for input in [&f64s, &f32s] {
        for rhs in [
            Operand::Column(input),
            Operand::Cell { cell: &scalar, reflected: false },
            Operand::Cell { cell: &scalar, reflected: true },
        ] {
            for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
                let budget = capped_budget(0);
                let err = input.logical_funded(rhs, op, &budget).unwrap_err();
                assert!(matches!(
                    err,
                    VolasError::DType(ref message) if message == "bitwise operands require boolean or integer dtype"
                ), "{err:?}");
                assert_eq!(budget.report().reserved_bytes, 0);
            }
        }
    }
    let _ = f64s;
}

#[test]
fn integer_and_boolean_text_prices_match_written_cells() {
    let ints = [
        (Some(i64::MIN), Some("-9223372036854775808")),
        (Some(i64::MAX), Some("9223372036854775807")),
        (Some(-10), Some("-10")),
        (Some(-9), Some("-9")),
        (Some(0), Some("0")),
        (Some(9), Some("9")),
        (Some(10), Some("10")),
        (None, None),
    ];
    let narrow = [(i32::MIN, "-2147483648"), (i32::MAX, "2147483647"), (0, "0")];
    let flags = [(Some(true), Some("True")), (Some(false), Some("False")), (None, None)];
    for (col, expected) in [
        (
            Column::i64_from_options(ints.map(|(value, _)| value)),
            ints.map(|(_, text)| text).to_vec(),
        ),
        (
            Column::i32(narrow.map(|(value, _)| value).to_vec()),
            narrow.map(|(_, text)| Some(text)).to_vec(),
        ),
        (
            Column::bool_from_options(flags.map(|(value, _)| value)),
            flags.map(|(_, text)| text).to_vec(),
        ),
    ] {
        let target = CastTarget::DType(DType::Utf8);
        let payload_len: usize = expected.iter().filter_map(|s| *s).map(str::len).sum();
        let retained = utf8_buffer_bytes(col.len(), payload_len);
        let peak = retained + if col.has_missing() { validity_bytes(col.len()) } else { 0 };
        let exact = capped_budget(peak);
        let out = col.astype_funded(target, &exact).unwrap();
        assert_eq!(exact.report().reserved_bytes, peak);
        assert_eq!(exact.report().peak_reserved_bytes, peak);
        let short = capped_budget(peak - 1);
        assert!(matches!(col.astype_funded(target, &short), Err(VolasError::Memory(_))));
        assert_eq!(short.report().reserved_bytes, 0);
        assert_eq!(out.validity_mask(true).unwrap(), col.validity_mask(true).unwrap());
        for (row, want) in expected.into_iter().enumerate() {
            let actual = out.str_at(row).unwrap();
            assert_eq!(actual, want.unwrap_or(""));
            assert_eq!(out.is_valid(row), want.is_some());
        }
        drop(out);
        assert_reclaimed(&exact);
    }
}

#[test]
fn index_take_reuses_the_admitted_label_layout() {
    const ROWS: usize = 4096;
    let labels = StrBuffer::from_vec((0..ROWS).map(|row| format!("label-{row:04}-{}", "日".repeat(12))).collect());
    let index = SharedIndex::try_new(Index::new(Some("labels".into()), IndexKind::Str(labels)).unwrap()).unwrap();
    let mut dense = Series::new(None, Column::i64(vec![7; ROWS]), index.clone()).unwrap();
    let pre = tracked_budget();
    dense.admit_on(&pre, "pre-admit").unwrap();
    let before = pre.report().reserved_bytes;
    pre.reset_peak();
    let (unchanged, calls, _) = measure(|| dense.drop_missing_funded(&pre).unwrap());
    assert_eq!(calls, 0);
    assert!(unchanged.index().ptr_eq(&index));
    assert_eq!(unchanged.data().storage_identity(), dense.data().storage_identity());
    assert_eq!(pre.report().reserved_bytes, before);
    assert_eq!(pre.report().peak_reserved_bytes, before);

    let rows = (0..ROWS).step_by(2).collect::<Vec<_>>();
    let wanted = index.take_funded(&rows, &MemoryBudget::tracked()).unwrap();
    let data = Column::i64_from_options((0..ROWS).map(|i| (i % 2 == 0).then_some(i as i64)));
    let nullable = Series::new(None, data, index.clone()).unwrap();
    let wanted_payload = match wanted.kind() {
        IndexKind::Str(buf) => buf.buffers().1.len(),
        _ => unreachable!(),
    };
    let persistent = (rows.len() * std::mem::size_of::<i64>()) as u64
        + utf8_buffer_bytes(rows.len(), wanted_payload)
        + "labels".len() as u64;
    let peak = persistent + (rows.len() * std::mem::size_of::<usize>()) as u64;
    let short = capped_budget(peak + 7);
    let mut resident_res = short.try_reserve(0, "resident values").unwrap();
    let _resident = try_alloc_exact_vec::<i64>(1, &mut resident_res, "resident values").unwrap();
    let (err, _, bytes) = measure(|| nullable.drop_missing_funded(&short));
    assert!(matches!(err, Err(VolasError::Memory(_))));
    assert!(bytes < 1024 + rows.len() * std::mem::size_of::<usize>(), "the refusal allocated {bytes} bytes");
    assert_eq!(short.report().reserved_bytes, 8);
    assert!(nullable.index().ptr_eq(&index));
    assert_eq!(nullable.len(), ROWS);

    let exact = capped_budget(peak);
    let (out, live) = measure_peak(|| nullable.drop_missing_funded(&exact).unwrap());
    assert!(live <= peak as usize + 1024, "planned {peak}, live {live}");
    assert_eq!(exact.report().reserved_bytes, persistent);
    assert!(out.index().label_eq(&wanted));
    assert_eq!(out.index().name(), wanted.name());
    assert!(out.data().as_i64().unwrap().iter().copied().eq(rows.iter().map(|&row| row as i64)));
    let (IndexKind::Str(original), IndexKind::Str(gathered)) = (index.kind(), out.index().kind()) else {
        panic!("selection preserves string labels");
    };
    assert_ne!(original.buffers().0.as_ptr(), gathered.buffers().0.as_ptr());
    assert_ne!(original.buffers().1.as_ptr(), gathered.buffers().1.as_ptr());
    drop(out);
    assert_reclaimed(&exact);
}

#[test]
fn unbuilt_cast_entry_names_the_generic_contract() {
    let input = Column::i32(vec![1, 2]);
    let target = CastTarget::DType(DType::I64);
    assert!(target.check(input.dtype()).is_ok());
    let peak2 = (2 * std::mem::size_of::<i64>()) as u64;
    let exact = capped_budget(peak2);
    let out = input.astype_funded(target, &exact).unwrap();
    assert!(matches!(out.view(), ColumnView::I64(values, _) if values.as_slice() == [1, 2]));
    assert_eq!(out.storage_bytes(), 16);
    assert_eq!(exact.report().reserved_bytes, peak2);
    assert_eq!(exact.report().peak_reserved_bytes, peak2);
    drop(out);
    assert_reclaimed(&exact);
    let short = capped_budget(peak2 - 1);
    assert!(matches!(input.astype_funded(target, &short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);

    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(ingest.check(DType::Bool), Err(VolasError::DType(_))));
}

#[test]
fn cast_plan_borrowed_datetime_to_i64_is_zero_bytes_and_utf8_skips_validity_over_reservation() {
    use std::ptr::NonNull;
    use std::sync::Arc;

    // V-20: Borrowed excluded Datetime -> I64 shares the borrowed buffer with 0 peak bytes.
    let backing = Arc::new(vec![1_704_187_800_000_000_000i64; 16]);
    let keepalive = KeepAlive::try_new(
        Arc::clone(&backing),
        MemoryHold::empty(),
        LeaseBag::empty(),
        "test",
    )
    .unwrap();
    let borrowed = unsafe {
        Buffer::try_from_foreign_excluded(
            NonNull::new(backing.as_ptr() as *mut i64).unwrap(),
            backing.len(),
            keepalive,
        )
        .unwrap()
    };
    let dt = Column::from_datetime_buffer(borrowed, Validity::dense()).unwrap();
    let zero = capped_budget(0);
    let out = dt.astype_funded(CastTarget::DType(DType::I64), &zero).unwrap();
    assert_eq!(out.as_i64().unwrap(), backing.as_slice());
    assert_eq!(zero.report().reserved_bytes, 0);

    // V-20: Nullable column -> Utf8 charges exact offsets + payload + validity lease only.
    let nullable = Column::i64_from_options([Some(1), None, Some(22)]);
    let exact_bytes = utf8_buffer_bytes(3, 3) + validity_bytes(3);
    let exact = capped_budget(exact_bytes);
    let s = nullable.astype_funded(CastTarget::DType(DType::Utf8), &exact).unwrap();
    assert_eq!(s.str_at(0), Some("1"));
    assert!(!s.is_valid(1));
    assert_eq!(s.str_at(2), Some("22"));
    assert_eq!(exact.report().reserved_bytes, exact_bytes);
    drop(s);
    assert_reclaimed(&exact);
}

#[test]
fn cast_plan_includes_strptime_tokens_and_strftime_exposes_token_layout() {
    use volas_core::datetime::{EpochUnit, Strftime};
    use volas_core::{DatetimeParseErrors, FloatNaNMode};

    // V-06: long strptime format (> 8 inline tokens) is charged beside the output buffer.
    let long_fmt = "%Y-%m-%d %H:%M:%S %z";
    let text = Column::str(vec!["2024-01-02 09:30:00 +0000".into()]);
    let target = CastTarget::Ingest {
        unit: EpochUnit::Nanoseconds,
        format: Some(long_fmt),
        tz: &Tz::Utc,
        errors: DatetimeParseErrors::Raise,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let probe = tracked_budget();
    let parsed_probe = text.astype_funded(target, &probe).unwrap();
    let peak = probe.report().peak_reserved_bytes;
    drop(parsed_probe);
    assert_reclaimed(&probe);
    let base_buf = std::mem::size_of::<i64>() as u64;
    assert!(
        peak > base_buf,
        "long strptime format tokens must be included in peak ({peak} vs base {base_buf})"
    );
    let exact_b = capped_budget(peak);
    let parsed = text.astype_funded(target, &exact_b).unwrap();
    assert_eq!(parsed.len(), 1);
    drop(parsed);
    assert_reclaimed(&exact_b);
    let short_b = capped_budget(peak - 1);
    assert!(matches!(text.astype_funded(target, &short_b), Err(VolasError::Memory(_))));
    assert_eq!(short_b.report().reserved_bytes, 0);

    // V-13: Strftime::new_funded charges exact token storage and refunds on drop.
    let probe_fmt = tracked_budget();
    let expected_bytes = {
        let mut res = probe_fmt.try_reserve(0, "strftime").unwrap();
        let formatter = Strftime::new_funded("%Y-%m-%d %H:%M:%S", &mut res).unwrap();
        let bytes = probe_fmt.report().reserved_bytes;
        drop(formatter);
        bytes
    };
    assert!(expected_bytes > 0);
    assert_reclaimed(&probe_fmt);
    let fmt_b = capped_budget(expected_bytes);
    {
        let mut res = fmt_b.try_reserve(0, "strftime").unwrap();
        let formatter = Strftime::new_funded("%Y-%m-%d %H:%M:%S", &mut res).unwrap();
        assert_eq!(fmt_b.report().reserved_bytes, expected_bytes);
        drop(formatter);
    }
    assert_reclaimed(&fmt_b);
    let mut bad_res = probe_fmt.try_reserve(0, "strftime").unwrap();
    assert!(Strftime::new_funded("%Q", &mut bad_res).is_err());
}
