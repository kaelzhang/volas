mod support;
use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{
    aggregate_period, AggSpec, CombineOp, FormingBar, FormingEdit, TimeError, TimeFrame,
};

fn text(ticks: &[i64], values: Vec<String>) -> DataFrame {
    DataFrame::new(
        vec!["label".into()],
        vec![Column::str(values)],
        Some(Index::new(None, IndexKind::Datetime(ticks.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn restore_checks_grid_schema_period_and_complete_record() {
    let interval = TimeFrame::Sec1;
    let spec = AggSpec::new(CombineOp::Replace, [("label".into(), CombineOp::Keep)]);
    let source = text(&[1, 2], vec!["first".into(), "last".into()]);
    let display = aggregate_period(&source, &spec, interval, &Tz::Utc).unwrap();
    let mut owner = MemoryBudget::tracked();
    let forming = FormingBar::from_bars(source, interval, spec, &mut owner).unwrap();
    let budget = ar7_tracked_budget();
    let mut rec_res = owner.try_reserve(0, "period record").unwrap();
    let mut record = Vec::new();
    forming.encode_state_funded(&mut record, &mut rec_res).unwrap();

    let off_grid = text(&[1], vec!["first".into()]);
    assert!(matches!(
        FormingBar::restore_funded(&off_grid, &record, &budget),
        Err(TimeError::LabelOffGrid {
            interval: TimeFrame::Sec1,
            ..
        })
    ));
    let underflow = text(&[i64::MIN + 1], vec!["first".into()]);
    assert!(matches!(
        FormingBar::restore_funded(&underflow, &record, &budget),
        Err(TimeError::Core(VolasError::Overflow(_)))
    ));
    let wrong_period = text(&[1_000_000_000], vec!["first".into()]);
    assert!(FormingBar::restore_funded(&wrong_period, &record, &budget).is_err());
    let empty = text(&[], Vec::new());
    assert!(FormingBar::restore_funded(&empty, &record, &budget).is_err());
    let renamed = display
        .rename_funded(&[("label".into(), "other".into())].into_iter().collect(), &owner)
        .unwrap();
    assert!(FormingBar::restore_funded(&renamed, &record, &budget).is_err());
    let wrong_dtype = DataFrame::new(
        display.names().to_vec(),
        vec![Column::i64(vec![1])],
        Some((**display.index()).clone()),
    )
    .unwrap();
    assert!(matches!(
        FormingBar::restore_funded(&wrong_dtype, &record, &budget),
        Err(TimeError::Core(VolasError::DType(_))),
    ));
    let wrong_index =
        DataFrame::new(display.names().to_vec(), display.columns().to_vec(), None).unwrap();
    assert!(matches!(
        FormingBar::restore_funded(&wrong_index, &record, &budget),
        Err(TimeError::Core(VolasError::DType(_))),
    ));
    assert!(FormingBar::restore_funded(&display, &record[..record.len() - 1], &budget).is_err());
    let mut trailing = record.clone();
    trailing.push(0);
    assert!(FormingBar::restore_funded(&display, &trailing, &budget).is_err());
    assert_eq!(budget.report().reserved_bytes, 0);

    let restored = FormingBar::restore_funded(&display, &record, &budget).unwrap();
    assert_eq!(restored.spec().op_for("label"), CombineOp::Keep);
    assert!(restored.bars().unwrap().equals(forming.bars().unwrap()));
    assert!(budget.report().reserved_bytes > 0);
    drop(restored);
    assert_ar7_reclaimed(&budget, 1);
    drop((record, rec_res, forming, renamed));
    assert_ar7_reclaimed(&owner, 1);
}

#[test]
fn empty_seed_round_trip_keeps_raw_count_dtype_and_validates_overrides() {
    let raw = text(&[], Vec::new());
    let interval = TimeFrame::Sec1;
    let spec = AggSpec::new(CombineOp::Replace, [("label".into(), CombineOp::Count)]);
    let mut source = MemoryBudget::tracked();
    let holder = FormingBar::seeded(interval, spec, &raw, &mut source).unwrap();
    let mut display = raw.try_clone_funded(&source).unwrap();
    holder.type_empty_display(&mut display, &mut source).unwrap();
    let mut rec_res = source.try_reserve(0, "period record").unwrap();
    let mut record = Vec::new();
    holder.encode_state_funded(&mut record, &mut rec_res).unwrap();

    let mut serving = MemoryBudget::tracked();
    let mut holder = FormingBar::restore_funded(&display, &record, &serving).unwrap();
    let fine = text(&[1, 2], vec!["".into(), "data".into()]);
    let next = holder
        .prepare(
            FormingEdit::Append {
                fine: &fine,
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut serving,
        )
        .unwrap();
    assert!(!next.replaces_last());
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [2]);
    next.land();
    assert!(holder.bars().unwrap().equals(&fine));
    drop((record, rec_res));
}

#[test]
fn text_periods_share_a_cap_and_retry_after_another_period_drops() {
    let mut budget = ar7_capped_budget_with_quantum(768 * 1024, 4096);
    let mut holders = Vec::new();
    for i in 0..16 {
        let result = FormingBar::from_bars(
            text(&[0], vec!["a".repeat(12_000)]),
            TimeFrame::Sec1,
            AggSpec::new(CombineOp::Replace, []),
            &mut budget,
        );
        match result {
            Ok(period) => holders.push(period),
            Err(volas_time::TimeError::Core(VolasError::Memory(_))) => break,
            Err(err) => panic!("period {i}: {err}"),
        }
    }
    assert!(holders.len() >= 2);
    let mut active = holders.pop().unwrap();
    let held = budget.report().reserved_bytes;
    let remaining = budget.limit() - held;
    let filler = budget
        .try_reserve(u128::from(remaining), "held allocation")
        .unwrap();
    let correction = text(&[0], vec![String::new()]);
    assert!(matches!(
        active.fold_bar(&correction, 0, &mut budget),
        Err(volas_time::TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(
        active.bars().unwrap().columns()[0].str_at(0).unwrap().len(),
        12_000
    );
    assert_eq!(budget.report().reserved_bytes, budget.limit());
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    drop(filler);
    assert_eq!(budget.report().reserved_bytes, held);
    drop(holders);
    let row = active
        .rollover(&text(&[1_000_000_000], vec![String::new()]), 0, &mut budget)
        .unwrap();
    assert_eq!(row.columns()[0].str_at(0), Some(""));
    drop((row, active));
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn override_insertion_order_produces_one_canonical_record() {
    let interval = TimeFrame::Sec1;
    let raw = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::i64(vec![3, 4]), Column::i64(vec![5, 6])],
        Some(Index::new(None, IndexKind::Datetime(vec![1, 2].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let entries = [
        ("a".to_owned(), CombineOp::Keep),
        ("b".to_owned(), CombineOp::Sum),
    ];
    let mut budget = MemoryBudget::tracked();
    let forward = FormingBar::from_bars(
        raw.try_clone().unwrap(),
        interval,
        AggSpec::new(CombineOp::Replace, entries.clone()),
        &mut budget,
    )
    .unwrap();
    let reverse = FormingBar::from_bars(
        raw.try_clone().unwrap(),
        interval,
        AggSpec::new(CombineOp::Replace, entries.into_iter().rev()),
        &mut budget,
    )
    .unwrap();
    let mut rec_res = budget.try_reserve(0, "period record").unwrap();
    let mut left = Vec::new();
    let mut right = Vec::new();
    forward.encode_state_funded(&mut left, &mut rec_res).unwrap();
    reverse.encode_state_funded(&mut right, &mut rec_res).unwrap();
    assert_eq!(left, right);
    let display = aggregate_period(&raw, forward.spec(), interval, &Tz::Utc).unwrap();
    let restored = FormingBar::restore_funded(&display, &left, &budget).unwrap();
    let projected_disp = display
        .project_funded(&["b".into()], 0, display.height(), &budget)
        .unwrap();
    let projected = restored.projected(&projected_disp, &mut budget).unwrap();
    assert_eq!(projected.spec().op_for("b"), CombineOp::Sum);
    assert_eq!(projected.spec().override_names().collect::<Vec<_>>(), ["b"]);
    drop((left, right, rec_res, forward, reverse, restored, projected, projected_disp));
    assert_ar7_reclaimed(&budget, 1);
}
