use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};
use volas_directive::{execute, parse, LiveFrame, RowSelection, ServiceError};
use volas_time::{AggSpec, TimeFrame};

fn rows(close: Vec<f64>, volume: Vec<i64>) -> DataFrame {
    DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(close), Column::i64(volume)],
        None,
    ).unwrap()
}

fn install(live: &mut LiveFrame, name: &str, expr: &str, budget: &mut MemoryBudget) {
    live.install_computed(name, (*parse(expr).unwrap()).clone(), Default::default(), budget)
        .unwrap();
}

#[test]
fn ordinary_cache_install_rejects_a_binding_change_without_publishing() {
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let mut live = LiveFrame::new_in_budget(rows(vec![2.0, 4.0], vec![1, 2]), &mut budget).unwrap();
    install(&mut live, "signal", "ma:2@close", &mut budget);
    let prior = live.frame().series("signal").unwrap();
    let committed = budget_handle.committed();

    let replacement = parse("ma:3@close").unwrap();
    let error = live.install_computed("signal", (*replacement).clone(), Default::default(), &mut budget);
    assert!(matches!(error, Err(ServiceError::Core(VolasError::Value(_)))));
    assert_eq!(budget_handle.committed(), committed);
    assert_eq!(live.frame().column("signal").unwrap(), prior.data());

    live.append_rows(&rows(vec![8.0], vec![3]), &mut budget).unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    assert_eq!(live.frame().column("signal").unwrap().get_f64(2).to_bits(), 6.0f64.to_bits());
    assert_eq!(prior.data().get_f64(1).to_bits(), 3.0f64.to_bits());
}

#[test]
fn refresh_rolls_back_the_first_cache_when_the_second_cache_fails() {
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let mut live = LiveFrame::new_in_budget(rows(vec![2.0, 4.0, 8.0], vec![1, 2, 3]), &mut budget).unwrap();
    install(&mut live, "signal", "ema:2@close", &mut budget);
    install(&mut live, "total", "volume + 1", &mut budget);
    let old_view = live.frame().series("signal").unwrap();

    live.append_rows(&rows(vec![16.0], vec![i64::MAX]), &mut budget).unwrap();
    // A separate refresh demonstrates that the first cache can publish on this input.
    let mut probe = live.try_clone(&mut budget).unwrap();
    assert!(probe.refresh_cached(Some("signal"), &mut budget).unwrap().changed);
    drop(probe);
    let previous: Vec<_> = live.frame().columns().to_vec();
    let committed = budget_handle.committed();

    assert!(matches!(live.refresh_cached(None, &mut budget), Err(ServiceError::Core(VolasError::PrecisionLoss(_)))));
    assert_eq!(budget_handle.committed(), committed);
    for (actual, expected) in live.frame().columns().iter().zip(&previous) {
        assert!(actual.equals(expected));
        for row in 0..actual.len() {
            assert_eq!(actual.is_valid(row), expected.is_valid(row));
        }
    }
    assert_eq!(old_view.data().len(), 3);
    assert!(live.has_stale_computed());

    live.write_cells(&[CellWrite { col: 1, rows: vec![3], values: Column::i64(vec![4]) }], &mut budget).unwrap();
    assert!(live.refresh_cached(None, &mut budget).unwrap().changed);
    for (name, expression) in [("signal", "ema:2@close"), ("total", "volume + 1")] {
        let expected = execute(live.frame(), &parse(expression).unwrap(), Default::default()).unwrap();
        assert!(live.frame().column(name).unwrap().equals(&expected));
    }
    assert!(!live.refresh_cached(None, &mut budget).unwrap().changed);
    assert!(old_view.data().equals(&live.frame().column("signal").unwrap().slice_in_budget(0, 3, &mut budget).unwrap()));
}

#[test]
fn failed_series_materialization_publishes_neither_new_nor_stale_cache_entries() {
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let mut live = LiveFrame::new_in_budget(rows(vec![2.0, 4.0], vec![1, 2]), &mut budget).unwrap();
    let refused = "materializer refused the result";
    let request = "ema:2";
    let before = budget_handle.committed();
    let result = live.with_series(
        request, Default::default(), &mut budget, |error| error.to_string(),
        |series, _| {
            assert!(series.data().is_valid(1));
            Err::<(), _>(refused.to_owned())
        },
    );
    assert_eq!(result.unwrap_err(), refused);
    assert!(!live.frame().has_column(request));
    assert_eq!(budget_handle.committed(), before);

    install(&mut live, request, request, &mut budget);
    live.append_rows(&rows(vec![8.0], vec![3]), &mut budget).unwrap();
    let stale = live.frame().column(request).unwrap().clone();
    let before = budget_handle.committed();
    let result = live.with_series(
        request, Default::default(), &mut budget, |error| error.to_string(),
        |series, _| {
            assert!(series.data().is_valid(2));
            Err::<(), _>(refused.to_owned())
        },
    );
    assert_eq!(result.unwrap_err(), refused);
    assert_eq!(live.frame().column(request).unwrap(), &stale);
    assert_eq!(budget_handle.committed(), before);
    assert!(live.refresh_cached(None, &mut budget).unwrap().changed);
}

#[test]
fn bounded_compaction_and_equivalent_contiguous_selections_continue_the_same_history() {
    let mut budget = MemoryBudget::tracked();
    let request = "ema:2";
    let all = (1..=24).map(f64::from).collect::<Vec<_>>();
    let data = |start: usize, end: usize| rows(all[start..end].to_vec(), vec![1; end - start]);
    let mut live = LiveFrame::bounded(data(0, 4), 3, &[request], Default::default(), &mut budget).unwrap();
    for start in (4..24).step_by(2) {
        live.append_rows(&data(start, start + 2), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
    }
    assert!(live.origin() > 0);
    let len = live.visible_view().height();
    assert_eq!(len, 3);
    let reference = execute(&data(0, 24), &parse(request).unwrap(), Default::default()).unwrap();
    for selection in [
        RowSelection::Contiguous(1..3),
        RowSelection::Strided(volas_core::index::RowStride::new(1, 2, 1)),
        RowSelection::Positions(&[1, 2]),
    ] {
        let selected = live.select_rows(selection, &mut budget).unwrap();
        assert_eq!(selected.origin(), 22);
        assert!(selected.frame().column(request).unwrap().equals(&reference.slice_in_budget(22, 24, &mut budget).unwrap()));
    }
    let disjoint = live.select_rows(RowSelection::Positions(&[0, 2]), &mut budget).unwrap();
    assert_eq!(disjoint.origin(), 0);
    assert!(!disjoint.frame().has_column(request));
}

#[test]
fn failed_append_keeps_the_forming_period_and_display_in_sync() {
    let fine = |seconds: &[i64], volumes: &[i64]| {
        let labels = seconds.iter().map(|second| second * 1_000_000_000).collect::<Vec<_>>();
        let index = Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap();
        DataFrame::new(
            vec!["volume".into()], vec![Column::i64(volumes.to_vec())], Some(index),
        ).unwrap()
    };
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let base = LiveFrame::new_in_budget(fine(&[0, 20], &[1, 2]), &mut budget).unwrap();
    let mut live = base.cumulate(TimeFrame::Min1, AggSpec::ohlcv(), &mut budget).unwrap();
    let old_view = live.frame().series("volume").unwrap();
    let debit = budget_handle.committed();
    assert!(live.append_rows(&fine(&[30, 70], &[i64::MAX, 1]), &mut budget).is_err());
    assert_eq!(budget_handle.committed(), debit);
    assert_eq!(live.forming_bar().unwrap().last_ts(), Some(20_000_000_000));
    assert_eq!(live.frame().column("volume").unwrap(), old_view.data());

    live.append_rows(&fine(&[30, 70], &[4, 1]), &mut budget).unwrap();
    let reference = LiveFrame::new_in_budget(fine(&[0, 20, 30, 70], &[1, 2, 4, 1]), &mut budget)
        .unwrap().cumulate(TimeFrame::Min1, AggSpec::ohlcv(), &mut budget).unwrap();
    assert!(live.frame().equals(reference.frame()));
    assert_eq!(live.forming_bar().unwrap().last_ts(), reference.forming_bar().unwrap().last_ts());
    assert_eq!(old_view.data(), &Column::i64(vec![3]));
}

#[test]
fn missing_directive_operands_keep_the_column_name() {
    let frame = rows(vec![2.0, 4.0], vec![1, 2]);
    let ast = parse("atr:2").unwrap();
    assert!(matches!(
        execute(&frame, &ast, Default::default()),
        Err(ServiceError::MissingInput { column }) if column == "high"
    ));
    assert!(matches!(frame.column("missing"), Err(VolasError::ColumnNotFound(column)) if column == "missing"));
}

#[test]
fn forming_frame_derivations_admit_their_storage_on_the_supplied_budget() {
    use volas_directive::FrameEdit;

    let data = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![8.0, 9.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut owner = MemoryBudget::tracked();
    let source = LiveFrame::new_in_budget(data, &mut owner).unwrap()
        .cumulate(TimeFrame::Min1, AggSpec::ohlcv(), &mut owner).unwrap();
    let budget_handle = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut budget = budget_handle.open_budget();
    let renamed = [("close".to_owned(), "open".to_owned())];
    let check = |result: Result<LiveFrame, ServiceError>| {
        assert!(matches!(result, Err(ServiceError::Core(VolasError::Memory(_)))));
    };
    check(source.slice_rows(0, 2, &mut budget));
    check(source.slice_rows(0, 1, &mut budget));
    check(source.project_columns(&["close"], &mut budget));
    check(source.edit(FrameEdit::RenameColumns(&renamed), &mut budget));
    check(source.edit(FrameEdit::Rezone(Tz::Utc), &mut budget));
    assert_eq!(budget_handle.committed(), 0);
    assert_eq!(source.forming_bar().unwrap().last_ts(), Some(60_000_000_000));
}
