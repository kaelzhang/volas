mod support;

use support::{assert_reclaimed, capped_budget, tracked_budget};
use volas_core::index::SharedIndex;
use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout, VecLayout};
#[path = "support/allocation.rs"]
mod allocation;


use allocation::{measure, measure_peak};
use volas_core::{
    datetime::NAT, BoolOp, Buffer, CastTarget, Column,
    ColumnView, DType, DataFrame, Index, IndexKind, MemoryBudget, Operand, Series,
    StrBuffer, Tz, Validity, VolasError,
};

fn timestamps(epochs: Vec<i64>) -> Column {
    let valid = volas_core::Validity::from_valid_iter(epochs.len(), epochs.iter().map(|&v| v != NAT)).unwrap();
    Column::datetime_with(epochs, valid).unwrap()
}

#[test]
fn datetime_to_integer_reuses_admitted_values_and_validity() {
    let target = CastTarget::DType(DType::I64);
    for epochs in [vec![], vec![-1, 0, 3], vec![-1, NAT, 3], vec![1_704_187_800_123_456_789, NAT]] {
        let input = timestamps(epochs);
        assert!(target.check(DType::Datetime).is_ok());
        let (budget_h, mut budget) = tracked_budget();
        let integers = input.astype_in_budget(target, &mut budget).unwrap();
        let committed = budget_h.committed();
        let peak_before = budget_h.report().peak_committed_bytes;
        let second = input.astype_in_budget(target, &mut budget).unwrap();
        assert_eq!(budget_h.committed(), committed);
        assert_eq!(budget_h.report().peak_committed_bytes, peak_before);
        let (pre_h, mut pre_admitted) = tracked_budget();
        let mut scope = pre_admitted.scope();
        input.admit_storage_in(&mut scope).unwrap();
        scope.commit();
        pre_h.reset_peak();
        let before = pre_h.report().committed_bytes;
        let _reused = input.astype_in_budget(target, &mut pre_admitted).unwrap();
        assert_eq!(pre_h.report().committed_bytes, before);
        assert_eq!(pre_h.report().peak_committed_bytes, before);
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
        let (budget_h, mut budget) = tracked_budget();
        let ints = stamps.astype_in_budget(to_int, &mut budget).unwrap();
        let baseline = budget_h.committed();
        let round_trip = ints.astype_in_budget(to_datetime, &mut budget).unwrap();
        assert!(round_trip.equals(&stamps));
        drop(round_trip);
        assert_eq!(budget_h.committed(), baseline);
    }
}

#[test]
fn cast_refusal_precedes_conversion_and_keeps_prior_commitments() {
    let invalid = Column::i64(vec![i64::MAX]);
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds };
    let (budget_h, mut budget) = capped_budget(8);
    let retained = {
        let mut scope = budget.scope();
        let v = scope.sink("resident values").vec::<i64>(1).unwrap();
        scope.commit();
        v
    };
    assert!(matches!(invalid.astype_in_budget(target, &mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget_h.committed(), 8);
    assert_eq!(invalid.as_i64().unwrap(), [i64::MAX]);
    drop(retained);
    assert_eq!(budget_h.committed(), 0);

    let frame = DataFrame::new(
        vec!["dense".into(), "nullable".into()],
        vec![Column::datetime(vec![1, 2]).unwrap(), timestamps(vec![3, NAT])],
        None,
    ).unwrap();
    let integer = CastTarget::DType(DType::I64);
    let targets = [(0, integer), (1, integer)];
    let (zero_h, mut zero) = capped_budget(0);
    assert!(matches!(frame.cast_columns(&targets, &mut zero), Err(VolasError::Memory(_))));
    assert_eq!(zero_h.committed(), 0);
    let out = frame.cast_columns(&targets, &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(out.columns()[0].as_i64().unwrap(), &[1, 2]);
    assert_eq!(out.columns()[1].as_i64().unwrap()[0], 3);
    assert_eq!(out.columns()[1].validity_mask(true).unwrap(), [true, false]);

    let epochs = DataFrame::new(
        vec!["first".into(), "second".into()],
        vec![Column::i64_from_options([Some(1), None]), Column::i64(vec![2, i64::MAX])],
        None,
    ).unwrap();
    let old = epochs.try_clone().unwrap();
    let (budget_h, mut budget) = tracked_budget();
    assert!(matches!(epochs.cast_columns(&[(0, target), (1, target)], &mut budget), Err(VolasError::Overflow(_))));
    assert_eq!(budget_h.committed(), 0);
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
                let (budget_h, mut budget) = capped_budget(0);
                let err = input.logical_in_budget(rhs, op, &mut budget).unwrap_err();
                assert!(matches!(
                    err,
                    VolasError::DType(ref message) if message == "bitwise operands require boolean or integer dtype"
                ), "{err:?}");
                assert_eq!(budget_h.committed(), 0);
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
        let retained = Utf8BufferLayout::new(col.len(), payload_len).exact_bytes().unwrap();
        let peak = volas_core::column::CastPlan::for_column_target(&col, target)
            .unwrap()
            .peak_bytes() as u64;
        assert_eq!(u128::from(peak), retained);
        let (exact_h, mut exact) = capped_budget(peak);
        let out = col.astype_in_budget(target, &mut exact).unwrap();
        assert_eq!(exact_h.report().committed_bytes, retained);
        assert_eq!(exact_h.report().peak_committed_bytes, u128::from(peak));
        let (short_h, mut short) = capped_budget(peak - 1);
        assert!(matches!(col.astype_in_budget(target, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short_h.report().committed_bytes, 0);
        assert_eq!(out.validity_mask(true).unwrap(), col.validity_mask(true).unwrap());
        for (row, want) in expected.into_iter().enumerate() {
            let actual = out.str_at(row).unwrap();
            assert_eq!(actual, want.unwrap_or(""));
            assert_eq!(out.is_valid(row), want.is_some());
        }
    }
}

#[test]
fn index_take_reuses_the_admitted_label_layout() {
    const ROWS: usize = 4096;
    let labels = StrBuffer::from_vec((0..ROWS).map(|row| format!("label-{row:04}-{}", "日".repeat(12))).collect());
    let index = SharedIndex::try_new(Index::new(Some("labels".into()), IndexKind::Str(labels)).unwrap()).unwrap();
    let dense = Series::new(None, Column::i64(vec![7; ROWS]), index.clone()).unwrap();
    let (empty_h, mut empty) = capped_budget(0);
    let (unchanged, calls, _) = measure(|| dense.drop_missing(&mut empty).unwrap());
    assert_eq!(calls, 0);
    assert!(unchanged.index().ptr_eq(&index));
    assert_eq!(unchanged.data().storage_identity(), dense.data().storage_identity());
    assert_eq!(empty_h.committed(), 0);

    let rows = (0..ROWS).step_by(2).collect::<Vec<_>>();
    let wanted = index.take_in_budget(&rows, &mut MemoryBudget::tracked()).unwrap();
    let data = Column::i64_from_options((0..ROWS).map(|i| (i % 2 == 0).then_some(i as i64)));
    let nullable = Series::new(None, data, index.clone()).unwrap();
    let wanted_payload = match wanted.kind() {
        IndexKind::Str(buf) => buf.buffers().1.len(),
        _ => unreachable!(),
    };
    let persistent = BufferLayout::<i64>::new(rows.len()).exact_bytes().unwrap()
        + Utf8BufferLayout::new(rows.len(), wanted_payload).exact_bytes().unwrap()
        + SharedIndex::BYTES
        + "labels".len() as u128;
    let peak = persistent + VecLayout::<usize>::new(rows.len()).exact_bytes().unwrap();
    let (short_h, mut short) = capped_budget(peak as u64 + 7);
    let _resident = {
        let mut scope = short.scope();
        let v = scope.sink("resident values").vec::<i64>(1).unwrap();
        scope.commit();
        v
    };
    let (err, _, bytes) = measure(|| nullable.drop_missing(&mut short));
    assert!(matches!(err, Err(VolasError::Memory(_))));
    assert!(bytes < 1024, "the refusal allocated {bytes} bytes");
    assert_eq!(short_h.committed(), 8);
    assert!(nullable.index().ptr_eq(&index));
    assert_eq!(nullable.len(), ROWS);

    let (exact_h, mut exact) = capped_budget(peak as u64);
    let (out, live) = measure_peak(|| nullable.drop_missing(&mut exact).unwrap());
    assert!(live <= peak as usize + 1024, "planned {peak}, live {live}");
    assert_eq!(exact_h.committed(), persistent);
    assert!(out.index().label_eq(&wanted));
    assert_eq!(out.index().name(), wanted.name());
    assert!(out.data().as_i64().unwrap().iter().copied().eq(rows.iter().map(|&row| row as i64)));
    let (IndexKind::Str(original), IndexKind::Str(gathered)) = (index.kind(), out.index().kind()) else {
        panic!("selection preserves string labels");
    };
    assert_ne!(original.buffers().0.as_ptr(), gathered.buffers().0.as_ptr());
    assert_ne!(original.buffers().1.as_ptr(), gathered.buffers().1.as_ptr());
}

#[test]
fn unbuilt_cast_entry_names_the_generic_contract() {
    let input = Column::i32(vec![1, 2]);
    let target = CastTarget::DType(DType::I64);
    assert!(target.check(input.dtype()).is_ok());
    let peak2 = BufferLayout::<i64>::new(2).exact_bytes().unwrap();
    let (exact_h, mut exact) = capped_budget(peak2 as u64);
    let out = input.astype_in_budget(target, &mut exact).unwrap();
    assert!(matches!(out.view(), ColumnView::I64(values, _) if values.as_slice() == [1, 2]));
    assert_eq!(out.storage_bytes(), 16);
    assert_eq!(exact_h.report().committed_bytes, peak2);
    assert_eq!(exact_h.report().peak_committed_bytes, peak2);
    drop(out);
    assert_reclaimed(&exact_h, peak2);
    let (short_h, mut short) = capped_budget(peak2 as u64 - 1);
    assert!(matches!(input.astype_in_budget(target, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.report().committed_bytes, 0);

    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(ingest.check(DType::Bool), Err(VolasError::DType(_))));
}

#[test]
fn cast_plan_borrowed_datetime_to_i64_is_zero_bytes_and_utf8_skips_validity_over_reservation() {
    use std::ptr::NonNull;
    use std::sync::Arc;
    use volas_core::column::CastPlan;

    // V-20: Borrowed Datetime -> I64 shares the borrowed buffer with 0 peak bytes.
    let backing = Arc::new(vec![1_704_187_800_000_000_000i64; 16]);
    let borrowed = unsafe {
        Buffer::from_foreign(
            NonNull::new(backing.as_ptr() as *mut i64).unwrap(),
            backing.len(),
            Arc::clone(&backing) as Arc<dyn std::any::Any + Send + Sync>,
        )
    };
    let dt = Column::from_datetime_buffer(borrowed, Validity::dense()).unwrap();
    let plan = CastPlan::for_column(&dt, DType::I64).unwrap();
    assert_eq!(plan.peak_bytes(), 0);
    let (zero_h, mut zero) = capped_budget(0);
    let out = dt.astype_in_budget(CastTarget::DType(DType::I64), &mut zero).unwrap();
    assert_eq!(out.as_i64().unwrap(), backing.as_slice());
    assert_eq!(zero_h.committed(), 0);

    // V-20: Nullable column -> Utf8 does not reserve extra validity bytes.
    let nullable = Column::i64_from_options([Some(1), None, Some(22)]);
    let utf8_plan = CastPlan::for_column(&nullable, DType::Utf8).unwrap();
    let exact_bytes = Utf8BufferLayout::new(3, 3).exact_bytes().unwrap();
    assert_eq!(utf8_plan.peak_bytes(), exact_bytes);
    let (exact_h, mut exact) = capped_budget(exact_bytes as u64);
    let s = nullable.astype_in_budget(CastTarget::DType(DType::Utf8), &mut exact).unwrap();
    assert_eq!(s.str_at(0), Some("1"));
    assert!(!s.is_valid(1));
    assert_eq!(s.str_at(2), Some("22"));
    drop(s);
    assert_reclaimed(&exact_h, exact_bytes);
}

#[test]
fn cast_plan_includes_strptime_tokens_and_strftime_exposes_token_layout() {
    use volas_core::column::CastPlan;
    use volas_core::datetime::{EpochUnit, Strftime};
    use volas_core::{DatetimeParseErrors, FloatNaNMode};

    // V-06: long strptime format (> 8 inline tokens) is included in CastPlan::peak_bytes()
    // and executes through FundedPlan without scope_mut()/budget_mut() escapes.
    let long_fmt = "%Y-%m-%d %H:%M:%S %z";
    let text = Column::str(vec!["2024-01-02 09:30:00 +0000".into()]);
    let target = CastTarget::Ingest {
        unit: EpochUnit::Nanoseconds,
        format: Some(long_fmt),
        tz: &Tz::Utc,
        errors: DatetimeParseErrors::Raise,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let plan = CastPlan::for_column_target(&text, target).unwrap();
    let base_buf = BufferLayout::<i64>::new(1).exact_bytes().unwrap();
    assert!(
        plan.peak_bytes() > base_buf,
        "long strptime format tokens must be included in CastPlan peak ({} vs base {base_buf})",
        plan.peak_bytes()
    );
    let (exact_h, mut exact_b) = capped_budget(plan.peak_bytes() as u64);
    let parsed = text.astype_in_budget(target, &mut exact_b).unwrap();
    assert_eq!(parsed.len(), 1);
    drop(parsed);
    assert_reclaimed(&exact_h, plan.peak_bytes());

    // V-13: Strftime::token_layout computes exact token storage without allocating.
    let layout = Strftime::token_layout("%Y-%m-%d %H:%M:%S").unwrap();
    let expected_bytes = layout.exact_bytes().unwrap();
    assert!(expected_bytes > 0);
    let (fmt_h, mut fmt_b) = capped_budget(expected_bytes as u64);
    let formatter = Strftime::new_in_budget("%Y-%m-%d %H:%M:%S", &mut fmt_b).unwrap();
    assert_eq!(fmt_h.committed(), expected_bytes);
    drop(formatter);
    assert_reclaimed(&fmt_h, expected_bytes);
    assert!(Strftime::token_layout("%Q").is_err());
}
