use volas_core::index::SharedIndex;
#[path = "support/allocation.rs"]
mod allocation;


use allocation::{measure, measure_peak};
use volas_core::{
    datetime::NAT, plan_cast_unbuilt, text_cast_price, BoolOp, CastTarget, Column,
    ColumnOpPlan, ColumnView, DType, DataFrame, Index, IndexKind, MemoryBudget, Operand, Series,
    StrBuffer, TextCastCell, Tz, VolasError,
};

fn timestamps(epochs: Vec<i64>) -> Column {
    let valid = volas_core::Validity::from_valid_iter(epochs.len(), epochs.iter().map(|&v| v != NAT)).unwrap();
    Column::datetime_with(epochs, valid).unwrap()
}

#[test]
fn datetime_to_integer_plans_share_values_and_validity() {
    let target = CastTarget::DType(DType::I64);
    for epochs in [vec![], vec![-1, 0, 3], vec![-1, NAT, 3], vec![1_704_187_800_123_456_789, NAT]] {
        let input = timestamps(epochs);
        assert_eq!(plan_cast_unbuilt(target, Some(DType::Datetime), input.len()).unwrap(), volas_core::ColumnOpAction::ZeroCopy);
        assert_eq!(target.action(&input).unwrap(), volas_core::ColumnOpAction::ZeroCopy);
        let width = (input.len() * size_of::<i64>()) as u64;
        if let Some(short) = width.checked_sub(1) {
            assert!(matches!(
                input.astype_in_budget(target, &mut MemoryBudget::with_cap(Some(short))),
                Err(VolasError::Memory(_))
            ));
        }
        let mut budget = MemoryBudget::with_cap(Some(width));
        let integers = input.astype_in_budget(target, &mut budget).unwrap();
        assert_eq!(integers.as_i64().unwrap().as_ptr(), input.as_datetime().unwrap().as_ptr());
        assert_eq!(integers.as_i64().unwrap(), input.as_datetime().unwrap());
        assert_eq!(integers.validity_mask(true).unwrap(), input.validity_mask(true).unwrap());
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn epoch_cast_admits_values_and_validity_before_committing() {
    let to_int = CastTarget::DType(DType::I64);
    let to_datetime = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Nanoseconds };
    for epochs in [vec![], vec![0, -7, 12], vec![0, NAT, 12]] {
        let values_bytes = (epochs.len() * size_of::<i64>()) as u64;
        let want_valid = epochs.iter().map(|&epoch| epoch != NAT).collect::<Vec<_>>();
        let stamps = timestamps(epochs.clone());
        let ints = stamps.astype_in_budget(to_int, &mut MemoryBudget::with_cap(Some(values_bytes))).unwrap();
        assert_eq!(ints.validity_mask(true).unwrap(), want_valid);
        for (row, &epoch) in epochs.iter().enumerate() {
            if want_valid[row] {
                assert_eq!(ints.as_i64().unwrap()[row], epoch);
            }
        }

        let bytes = to_datetime.action(&ints).unwrap().persistent_bytes() as u64;
        assert!(bytes >= values_bytes);
        for cap in [values_bytes.checked_sub(1), bytes.checked_sub(1)].into_iter().flatten() {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            assert!(matches!(ints.astype_in_budget(to_datetime, &mut budget), Err(VolasError::Memory(_))));
            assert_eq!(budget.committed(), 0);
        }
        let mut budget = MemoryBudget::with_cap(Some(bytes));
        let round_trip = ints.astype_in_budget(to_datetime, &mut budget).unwrap();
        assert!(round_trip.equals(&stamps));
        assert_eq!(budget.committed(), u128::from(bytes));
    }
}

#[test]
fn cast_refusal_precedes_conversion_and_keeps_prior_commitments() {
    let invalid = Column::i64(vec![i64::MAX]);
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds };
    for (cap, exceeds_cap) in [(15, true), (16, false)] {
        let mut budget = MemoryBudget::with_cap(Some(cap));
        { let mut scope = budget.scope(); scope.charge_persistent(1, 8, "resident values").unwrap(); scope.commit(); }
        let input = invalid.storage_identity();
        let err = invalid.astype_in_budget(target, &mut budget).unwrap_err();
        if exceeds_cap {
            assert!(matches!(err, VolasError::Memory(message) if message.contains("cast values")));
        } else {
            assert!(matches!(err, VolasError::Overflow(_)));
        }
        assert_eq!(budget.committed(), 8);
        assert_eq!(invalid.storage_identity(), input);
    }

    let frame = DataFrame::new(
        vec!["dense".into(), "nullable".into()],
        vec![Column::datetime(vec![1, 2]).unwrap(), timestamps(vec![3, NAT])],
        None,
    ).unwrap();
    let target = CastTarget::DType(DType::I64);
    let targets = [(0, target), (1, target)];
    let layout = ColumnOpPlan::for_astype(frame.columns(), &targets, 0, "cast frame bytes");
    assert_eq!(layout.peak_bytes(), 0);
    let before = frame.columns().iter().map(Column::storage_identity).collect::<Vec<_>>();
    let width = (frame.height() * frame.width() * size_of::<i64>()) as u64;
    let mut zero = MemoryBudget::with_cap(Some(0));
    assert!(matches!(
        frame.cast_columns(&targets, &mut zero),
        Err(VolasError::Memory(message)) if message.contains("cast frame bytes")
    ));
    let mut data_only = MemoryBudget::with_cap(Some(width));
    assert!(matches!(frame.cast_columns(&targets, &mut data_only), Err(VolasError::Memory(_))));
    assert_eq!(data_only.committed(), 0);
    let descriptors = 2 * size_of::<Column>();
    let names = 2 * size_of::<String>() + "densenullable".len()
        + volas_core::materialization::state::share_bytes::<Vec<String>>();
    let mut exact = MemoryBudget::with_cap(Some((descriptors + names) as u64));
    let out = frame.cast_columns(&targets, &mut exact).unwrap();
    assert_eq!(exact.committed(), (descriptors + names) as u128);
    assert!(frame.columns().iter().map(Column::storage_identity).eq(before.iter().copied()));
    assert_eq!(out.columns()[0].as_i64().unwrap(), &[1, 2]);
    assert_eq!(out.columns()[1].as_i64().unwrap()[0], 3);
    assert_eq!(out.columns()[1].validity_mask(true).unwrap(), [true, false]);

    let epochs = DataFrame::new(
        vec!["first".into(), "second".into()],
        vec![Column::i64_from_options([Some(1), None]), Column::i64(vec![2, i64::MAX])],
        None,
    ).unwrap();
    let target = CastTarget::Datetime { unit: volas_core::datetime::EpochUnit::Seconds };
    let targets = [(0, target), (1, target)];
    let peak = ColumnOpPlan::for_astype(epochs.columns(), &targets, 0, "cast frame bytes").peak_bytes() as u64;
    let mut tight = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(
        epochs.cast_columns(&targets, &mut tight),
        Err(VolasError::Memory(message)) if message.contains("cast frame bytes")
    ));
    let mut data_only = MemoryBudget::with_cap(Some(peak));
    assert!(matches!(epochs.cast_columns(&targets, &mut data_only), Err(VolasError::Memory(_))));
    assert_eq!(data_only.committed(), 0);
    let mut exact_peak = MemoryBudget::with_cap(Some(peak + descriptors as u64));
    assert!(matches!(epochs.cast_columns(&targets, &mut exact_peak), Err(VolasError::Overflow(_))));
    assert_eq!(exact_peak.committed(), 0);
    assert_eq!(epochs.columns()[0].dtype(), DType::I64);
    assert_eq!(epochs.columns()[0].validity_mask(true).unwrap(), [true, false]);
    assert_eq!(epochs.columns()[1].as_i64().unwrap(), &[2, i64::MAX]);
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
    for (col, cells, expected) in [
        (
            Column::i64_from_options(ints.map(|(value, _)| value)),
            ints.map(|(value, _)| value.map_or(TextCastCell::Missing, TextCastCell::I64)).to_vec(),
            ints.map(|(_, text)| text).to_vec(),
        ),
        (
            Column::i32(narrow.map(|(value, _)| value).to_vec()),
            narrow.map(|(value, _)| TextCastCell::I32(value)).to_vec(),
            narrow.map(|(_, text)| Some(text)).to_vec(),
        ),
        (
            Column::bool_from_options(flags.map(|(value, _)| value)),
            flags.map(|(value, _)| value.map_or(TextCastCell::Missing, TextCastCell::Bool)).to_vec(),
            flags.map(|(_, text)| text).to_vec(),
        ),
    ] {
        let target = CastTarget::DType(DType::Utf8);
        let out = col.astype(target).unwrap();
        assert_eq!(target.action(&col).unwrap().persistent_bytes(), out.storage_bytes());
        assert_eq!(out.validity_mask(true).unwrap(), col.validity_mask(true).unwrap());
        let whole = text_cast_price(cells.iter().copied());
        assert_eq!(whole.payload_bytes, expected.iter().flatten().map(|text| text.len() as u128).sum::<u128>());
        assert_eq!(whole.has_missing, expected.iter().any(Option::is_none));
        for (row, (cell, want)) in cells.into_iter().zip(expected).enumerate() {
            let actual = out.str_at(row).unwrap();
            assert_eq!(actual, want.unwrap_or(""));
            assert_eq!(out.is_valid(row), want.is_some());
            let price = text_cast_price([cell]);
            assert_eq!(price.payload_bytes, actual.len() as u128);
            assert_eq!(price.has_missing, want.is_none());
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
    let persistent = wanted.slice_bytes(0, rows.len()) + (rows.len() * size_of::<i64>()) as u128;
    let peak = persistent + (rows.len() * size_of::<usize>()) as u128;
    let mut short = MemoryBudget::with_cap(Some(peak as u64 + 7));
    { let mut scope = short.scope(); scope.charge_persistent(1, 8, "resident values").unwrap(); scope.commit(); }
    let (err, _, bytes) = measure(|| nullable.drop_missing(&mut short));
    assert!(matches!(err, Err(VolasError::Memory(message)) if message.contains("drop missing series bytes")));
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
    let planned = plan_cast_unbuilt(target, Some(input.dtype()), input.len()).unwrap();
    assert_eq!(planned, target.action(&input).unwrap());
    let mut budget = MemoryBudget::with_cap(Some(planned.persistent_bytes() as u64));
    let out = input.astype_in_budget(target, &mut budget).unwrap();
    assert!(matches!(out.view(), ColumnView::I64(values, _) if values.as_slice() == [1, 2]));
    assert_eq!(budget.committed(), planned.persistent_bytes());

    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(plan_cast_unbuilt(ingest, Some(DType::Bool), 2), Err(VolasError::DType(_))));
}
