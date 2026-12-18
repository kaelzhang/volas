use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_time::{aggregate_period, AggSpec, CombineOp, FormingBar, FormingEdit, TimeError, TimeFrame};

fn text(ticks: &[i64], values: Vec<String>) -> DataFrame {
    DataFrame::new(vec!["label".into()], vec![Column::str(values)], Some(
        Index::new(None, IndexKind::Datetime(ticks.to_vec().into(), Tz::Utc)).unwrap(),
    )).unwrap()
}

#[test]
fn restore_checks_grid_schema_period_and_complete_record() {
    let interval = TimeFrame::Sec1;
    let spec = AggSpec::new(CombineOp::Replace, [("label".into(), CombineOp::Keep)]);
    let source = text(&[1, 2], vec!["first".into(), "last".into()]);
    let display = aggregate_period(&source, &spec, interval, &Tz::Utc).unwrap();
    let mut owner = MemoryBudget::host_default();
    let forming = FormingBar::from_bars(source, interval, spec, &mut owner).unwrap();
    let mut budget = MemoryBudget::host_default();
    let workspace = owner.workspace("period record");
    let mut record = workspace.vec(0).unwrap();
    forming.encode_state(&mut record, &workspace).unwrap();

    let off_grid = text(&[1], vec!["first".into()]);
    assert!(matches!(FormingBar::restore(&off_grid, record.as_slice(), &mut budget),
        Err(TimeError::LabelOffGrid { interval: TimeFrame::Sec1, .. })));
    let underflow = text(&[i64::MIN + 1], vec!["first".into()]);
    assert!(matches!(FormingBar::restore(&underflow, record.as_slice(), &mut budget),
        Err(TimeError::Core(VolasError::Overflow(_)))));
    let wrong_period = text(&[1_000_000_000], vec!["first".into()]);
    assert!(FormingBar::restore(&wrong_period, record.as_slice(), &mut budget).is_err());
    let empty = text(&[], Vec::new());
    assert!(FormingBar::restore(&empty, record.as_slice(), &mut budget).is_err());
    let renamed = display.rename_in_budget(
        &[("label".into(), "other".into())].into_iter().collect(), &mut owner,
    ).unwrap();
    assert!(FormingBar::restore(&renamed, record.as_slice(), &mut budget).is_err());
    let wrong_dtype = DataFrame::new(
        display.names().to_vec(), vec![Column::i64(vec![1])], Some((**display.index()).clone()),
    ).unwrap();
    assert!(matches!(
        FormingBar::restore(&wrong_dtype, record.as_slice(), &mut budget),
        Err(TimeError::Core(VolasError::DType(_))),
    ));
    let wrong_index = DataFrame::new(display.names().to_vec(), display.columns().to_vec(), None).unwrap();
    assert!(matches!(
        FormingBar::restore(&wrong_index, record.as_slice(), &mut budget),
        Err(TimeError::Core(VolasError::DType(_))),
    ));
    assert!(FormingBar::restore(&display, &record.as_slice()[..record.len() - 1], &mut budget).is_err());
    let mut trailing = record.as_slice().to_vec();
    trailing.push(0);
    assert!(FormingBar::restore(&display, &trailing, &mut budget).is_err());
    assert_eq!(budget.committed(), 0);

    let restored = FormingBar::restore(&display, record.as_slice(), &mut budget).unwrap();
    assert_eq!(restored.spec().op_for("label"), CombineOp::Keep);
    assert!(restored.bars().unwrap().equals(forming.bars().unwrap()));
    drop(restored);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn empty_seed_round_trip_keeps_raw_count_dtype_and_validates_overrides() {
    let raw = text(&[], Vec::new());
    let interval = TimeFrame::Sec1;
    let spec = AggSpec::new(CombineOp::Replace, [("label".into(), CombineOp::Count)]);
    let mut source = MemoryBudget::host_default();
    let holder = FormingBar::seeded(interval, spec, &raw, &mut source).unwrap();
    let mut display = raw.try_clone_in_budget(&mut source).unwrap();
    holder.type_empty_display(&mut display).unwrap();
    let workspace = source.workspace("period record");
    let mut record = workspace.vec(0).unwrap();
    holder.encode_state(&mut record, &workspace).unwrap();

    let mut serving = MemoryBudget::host_default();
    let mut holder = FormingBar::restore(&display, record.as_slice(), &mut serving).unwrap();
    let fine = text(&[1, 2], vec!["".into(), "data".into()]);
    let mut scope = serving.scope();
    let next = holder.prepare(
        FormingEdit::Append { fine: &fine, tz: &Tz::Utc, index_name: None },
        |_, _| Ok(()), &mut scope,
    ).unwrap();
    assert!(!next.replaces_last());
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [2]);
    next.land();
    scope.commit();
    assert!(holder.bars().unwrap().equals(&fine));
}

#[test]
fn text_periods_share_a_cap_and_retry_after_another_period_drops() {
    let mut budget = MemoryBudget::with_cap(Some(768 * 1024));
    let mut holders = Vec::new();
    for i in 0..16 {
        let result = FormingBar::from_bars(
            text(&[0], vec!["a".repeat(12_000)]), TimeFrame::Sec1,
            AggSpec::new(CombineOp::Replace, []), &mut budget,
        );
        match result {
            Ok(period) => holders.push(period),
            Err(volas_time::TimeError::Core(VolasError::Memory(_))) => break,
            Err(err) => panic!("period {i}: {err}"),
        }
    }
    assert!(holders.len() >= 2);
    let mut active = holders.pop().unwrap();
    let held = budget.committed();
    let filler = budget.workspace("held allocation").reserve(1, budget.remaining()).unwrap();
    let correction = text(&[0], vec![String::new()]);
    assert!(matches!(active.fold_bar(&correction, 0, &mut budget), Err(volas_time::TimeError::Core(VolasError::Memory(_)))));
    assert_eq!(active.bars().unwrap().columns()[0].str_at(0).unwrap().len(), 12_000);
    assert_eq!(budget.committed(), budget.limit());
    drop(filler);
    assert_eq!(budget.committed(), held);
    drop(holders);
    let row = active.rollover(&text(&[1_000_000_000], vec![String::new()]), 0, &mut budget).unwrap();
    assert_eq!(row.columns()[0].str_at(0), Some(""));
    drop((row, active));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn override_insertion_order_produces_one_canonical_record() {
    let interval = TimeFrame::Sec1;
    let raw = DataFrame::new(
        vec!["a".into(), "b".into()], vec![Column::i64(vec![3, 4]), Column::i64(vec![5, 6])],
        Some(Index::new(None, IndexKind::Datetime(vec![1, 2].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let entries = [("a".to_owned(), CombineOp::Keep), ("b".to_owned(), CombineOp::Sum)];
    let mut budget = MemoryBudget::host_default();
    let forward = FormingBar::from_bars(
        raw.try_clone().unwrap(), interval, AggSpec::new(CombineOp::Replace, entries.clone()), &mut budget,
    ).unwrap();
    let reverse = FormingBar::from_bars(
        raw.try_clone().unwrap(), interval, AggSpec::new(CombineOp::Replace, entries.into_iter().rev()), &mut budget,
    ).unwrap();
    let workspace = budget.workspace("period record");
    let mut left = workspace.vec(0).unwrap();
    let mut right = workspace.vec(0).unwrap();
    forward.encode_state(&mut left, &workspace).unwrap();
    reverse.encode_state(&mut right, &workspace).unwrap();
    assert_eq!(left.as_slice(), right.as_slice());
    let display = aggregate_period(&raw, forward.spec(), interval, &Tz::Utc).unwrap();
    let restored = FormingBar::restore(&display, left.as_slice(), &mut budget).unwrap();
    let projected = restored.projected(&display.select(&["b".into()]).unwrap(), &mut budget).unwrap();
    assert_eq!(projected.spec().op_for("b"), CombineOp::Sum);
    assert_eq!(projected.spec().override_names().collect::<Vec<_>>(), ["b"]);
}
