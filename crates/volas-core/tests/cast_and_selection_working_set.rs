use volas_core::index::SharedIndex;
#[path = "support/allocation.rs"]
mod allocation;


use allocation::{measure, measure_peak};
use volas_core::{
    datetime::NAT, BoolOp, CastTarget, Column,
    ColumnView, DType, DataFrame, Index, IndexKind, MemoryBudget, Operand, Series,
    StrBuffer, Tz, VolasError,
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
        let mut budget = MemoryBudget::host_default();
        let integers = input.astype_in_budget(target, &mut budget).unwrap();
        let committed = budget.committed();
        let peak_before = budget.report().peak_committed_bytes;
        let second = input.astype_in_budget(target, &mut budget).unwrap();
        assert_eq!(budget.committed(), committed);
        assert_eq!(budget.report().peak_committed_bytes, peak_before);
        let mut pre_admitted = MemoryBudget::host_default();
        let mut scope = pre_admitted.scope();
        input.admit_storage_in(&mut scope).unwrap();
        scope.commit();
        let before = pre_admitted.report().committed_bytes;
        let _reused = input.astype_in_budget(target, &mut pre_admitted).unwrap();
        assert_eq!(pre_admitted.report().committed_bytes, before);
        assert_eq!(pre_admitted.report().peak_committed_bytes, before);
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
        let mut budget = MemoryBudget::host_default();
        let ints = stamps.astype_in_budget(to_int, &mut budget).unwrap();
        let baseline = budget.committed();
        let round_trip = ints.astype_in_budget(to_datetime, &mut budget).unwrap();
        assert!(round_trip.equals(&stamps));
        drop(round_trip);
        assert_eq!(budget.committed(), baseline);
    }
}

#[test]
fn cast_refusal_precedes_conversion_and_keeps_prior_commitments() {
    let invalid = Column::i64(vec![i64::MAX]);
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds };
    let mut budget = MemoryBudget::with_cap(Some(8));
    let scope = budget.scope();
    let retained = scope.workspace("resident values").vec::<i64>(1).unwrap();
    scope.commit();
    assert!(matches!(invalid.astype_in_budget(target, &mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 8);
    assert_eq!(invalid.as_i64().unwrap(), [i64::MAX]);
    drop(retained);
    assert_eq!(budget.committed(), 0);

    let frame = DataFrame::new(
        vec!["dense".into(), "nullable".into()],
        vec![Column::datetime(vec![1, 2]).unwrap(), timestamps(vec![3, NAT])],
        None,
    ).unwrap();
    let integer = CastTarget::DType(DType::I64);
    let targets = [(0, integer), (1, integer)];
    let mut zero = MemoryBudget::with_cap(Some(0));
    assert!(matches!(frame.cast_columns(&targets, &mut zero), Err(VolasError::Memory(_))));
    assert_eq!(zero.committed(), 0);
    let out = frame.cast_columns(&targets, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(out.columns()[0].as_i64().unwrap(), &[1, 2]);
    assert_eq!(out.columns()[1].as_i64().unwrap()[0], 3);
    assert_eq!(out.columns()[1].validity_mask(true).unwrap(), [true, false]);

    let epochs = DataFrame::new(
        vec!["first".into(), "second".into()],
        vec![Column::i64_from_options([Some(1), None]), Column::i64(vec![2, i64::MAX])],
        None,
    ).unwrap();
    let old = epochs.try_clone().unwrap();
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(epochs.cast_columns(&[(0, target), (1, target)], &mut budget), Err(VolasError::Overflow(_))));
    assert_eq!(budget.committed(), 0);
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
                let mut budget = MemoryBudget::with_cap(Some(0));
                let err = input.logical_in_budget(rhs, op, &mut budget).unwrap_err();
                assert!(matches!(
                    err,
                    VolasError::DType(ref message) if message == "bitwise operands require boolean or integer dtype"
                ), "{err:?}");
                assert_eq!(budget.committed(), 0);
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
        let mut budget = MemoryBudget::host_default();
        let out = col.astype_in_budget(target, &mut budget).unwrap();
        let mask_words = if col.has_missing() { (col.len().div_ceil(64) * 8) as u128 } else { 0 };
        let payload = out.storage_bytes() - mask_words;
        let committed = budget.report().committed_bytes;
        let peak = budget.report().peak_committed_bytes;
        assert!(committed >= payload);
        assert!(committed <= out.allocated_bytes() + 512, "committed {committed} too far above allocated {}", out.allocated_bytes());
        assert!(peak >= committed);
        let mut exact = MemoryBudget::with_cap(Some(peak as u64));
        let admitted = col.astype_in_budget(target, &mut exact).unwrap();
        assert!(admitted.equals(&out));
        let mut short = MemoryBudget::with_cap(Some(peak as u64 - 1));
        assert!(matches!(col.astype_in_budget(target, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.report().committed_bytes, 0);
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
    let mut empty = MemoryBudget::with_cap(Some(0));
    let (unchanged, calls, _) = measure(|| dense.drop_missing(&mut empty).unwrap());
    assert_eq!(calls, 0);
    assert!(unchanged.index().ptr_eq(&index));
    assert_eq!(unchanged.data().storage_identity(), dense.data().storage_identity());
    assert_eq!(empty.committed(), 0);

    let rows = (0..ROWS).step_by(2).collect::<Vec<_>>();
    let wanted = index.take(&rows).unwrap();
    let data = Column::i64_from_options((0..ROWS).map(|i| (i % 2 == 0).then_some(i as i64)));
    let nullable = Series::new(None, data, index.clone()).unwrap();
    let mut probe = MemoryBudget::host_default();
    let probe_out = nullable.drop_missing(&mut probe).unwrap();
    let persistent = probe.report().committed_bytes;
    let peak = probe.report().peak_committed_bytes;
    let expected_data = (rows.len() * size_of::<i64>()) as u128;
    let expected_index = wanted.slice_bytes(0, rows.len());
    let positions_bytes = (rows.len() * size_of::<usize>()) as u128;
    assert_eq!(probe_out.data().storage_bytes(), expected_data);
    assert!(persistent >= expected_data + expected_index);
    assert!(persistent <= expected_data + expected_index + 1024);
    assert!(peak >= persistent + positions_bytes);
    assert!(peak <= persistent + positions_bytes + 512);
    drop(probe_out);
    let mut short = MemoryBudget::with_cap(Some(peak as u64 + 7));
    { let mut scope = short.scope(); scope.charge_persistent(1, 8, "resident values").unwrap(); scope.commit(); }
    let (err, _, bytes) = measure(|| nullable.drop_missing(&mut short));
    assert!(matches!(err, Err(VolasError::Memory(_))));
    assert!(bytes < 1024, "the refusal allocated {bytes} bytes");
    assert_eq!(short.committed(), 8);
    assert!(nullable.index().ptr_eq(&index));
    assert_eq!(nullable.len(), ROWS);

    let mut exact = MemoryBudget::with_cap(Some(peak as u64));
    let (out, live) = measure_peak(|| nullable.drop_missing(&mut exact).unwrap());
    assert!(live >= peak as usize && live <= peak as usize + 1024, "planned {peak}, live {live}");
    assert_eq!(exact.committed(), persistent);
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
    let mut budget = MemoryBudget::host_default();
    let out = input.astype_in_budget(target, &mut budget).unwrap();
    assert!(matches!(out.view(), ColumnView::I64(values, _) if values.as_slice() == [1, 2]));
    assert_eq!(out.storage_bytes(), 16);
    let peak2 = budget.report().peak_committed_bytes;
    assert_eq!(budget.report().committed_bytes, peak2);
    assert!(peak2 >= 16);
    let mut budget3 = MemoryBudget::host_default();
    let _out3 = Column::i32(vec![1, 2, 3]).astype_in_budget(target, &mut budget3).unwrap();
    assert_eq!(budget3.report().peak_committed_bytes - peak2, size_of::<i64>() as u128);
    let mut exact = MemoryBudget::with_cap(Some(peak2 as u64));
    assert!(input.astype_in_budget(target, &mut exact).is_ok());
    let mut short = MemoryBudget::with_cap(Some(peak2 as u64 - 1));
    assert!(matches!(input.astype_in_budget(target, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().committed_bytes, 0);

    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(ingest.check(DType::Bool), Err(VolasError::DType(_))));
}
