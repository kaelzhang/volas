use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::{bind_live_frame, parse, LiveFrame, ServiceError};

fn close_frame(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

#[test]
fn refresh_cached_updates_stale_column_to_expected_value() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let parsed = parse("ma:2@close").unwrap();
    let ast = bind_live_frame(&live, &parsed).unwrap();
    live.install_computed(
        "ma:2@close",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::unbounded(),
    )
    .unwrap();
    assert!(!live.has_stale_computed());

    live.append_rows(&close_frame(&[40.0]), &mut volas_core::MemoryBudget::unbounded()).unwrap();
    assert!(live.has_stale_computed());

    live.refresh_cached(None, &mut MemoryBudget::unbounded())
        .unwrap();
    assert!(!live.has_stale_computed());

    let col = live.frame().column("ma:2@close").unwrap();
    assert!(!col.is_valid(0));
    assert_eq!(col.get_f64(1).to_bits(), 15.0_f64.to_bits());
    assert_eq!(col.get_f64(2).to_bits(), 25.0_f64.to_bits());
    assert_eq!(col.get_f64(3).to_bits(), 35.0_f64.to_bits());
}

#[test]
fn refresh_cached_under_tiny_budget_errors_and_leaves_column_unchanged() {
    let mut live = LiveFrame::new(close_frame(&[10.0, 20.0, 30.0])).unwrap();
    let parsed = parse("ma:2@close").unwrap();
    let ast = bind_live_frame(&live, &parsed).unwrap();
    live.install_computed(
        "ma:2@close",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::unbounded(),
    )
    .unwrap();

    live.append_rows(&close_frame(&[40.0]), &mut volas_core::MemoryBudget::unbounded()).unwrap();
    assert!(live.has_stale_computed());

    let before = live.frame().column("ma:2@close").unwrap().clone();
    let tiny_handle = volas_core::BudgetLedgerHandle::with_cap(1);
    let mut tiny = tiny_handle.open_budget();
    let err = live.refresh_cached(None, &mut tiny).unwrap_err();
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Memory error under 1-byte budget, got: {err:?}"
    );
    assert_eq!(tiny_handle.committed(), 0);
    assert!(live.has_stale_computed());
    assert_eq!(*live.frame().column("ma:2@close").unwrap(), before);
}

#[test]
fn refresh_prices_the_source_only_on_a_ledger_that_does_not_hold_it() {
    let rows = |start: usize, end: usize| {
        let mut ballast = Vec::with_capacity(16_384);
        ballast.resize(end - start, 0.0);
        DataFrame::new(
            vec!["close".into(), "unused".into()],
            vec![Column::f64((start..end).map(|row| (row + 1) as f64).collect()), Column::f64(ballast)],
            None,
        ).unwrap()
    };
    let name = "ema:3";
    let owner_handle = volas_core::BudgetLedgerHandle::with_cap(1 << 20);
    let mut owner = owner_handle.open_budget();
    let mut frame = LiveFrame::new(rows(0, 64)).unwrap();
    let node = bind_live_frame(&frame, &parse(name).unwrap()).unwrap();
    frame.install_computed(name, node, Default::default(), &mut owner).unwrap();
    frame.append_rows(&rows(64, 68), &mut owner).unwrap();
    let before = frame.encode_continuation(&mut owner).unwrap().as_bytes().to_vec();
    let old_credit = owner_handle.committed();
    let old_values = frame.frame().column(name).unwrap().clone();
    assert!(old_credit >= 16_384 * size_of::<f64>() as u128);

    let foreign_handle = volas_core::BudgetLedgerHandle::with_cap(8192);
    let mut foreign = foreign_handle.open_budget();
    assert!(matches!(frame.refresh_cached(Some(name), &mut foreign), Err(ServiceError::Core(VolasError::Memory(_)))));
    assert_eq!(foreign_handle.committed(), 0);
    assert_eq!(owner_handle.committed(), old_credit);
    assert_eq!(frame.encode_continuation(&mut owner).unwrap().as_bytes(), before);
    assert!(frame.frame().column(name).unwrap().equals(&old_values));

    let held = owner_handle.limit() - owner_handle.committed() - 8192;
    let ballast = {
        let mut ballast_scope = owner.scope();
        let res = {
            let mut sink = ballast_scope.sink("retained refresh fixture");
            sink.reserve(1, held).unwrap()
        };
        ballast_scope.commit();
        res
    };
    frame.refresh_cached(Some(name), &mut owner).unwrap();
    let column = frame.frame().column(name).unwrap();
    for (row, expected) in (64..68).zip([64.0_f64, 65.0, 66.0, 67.0]) {
        assert!(column.is_valid(row));
        assert_eq!(column.get_f64(row).to_bits(), expected.to_bits());
    }
    assert!(!frame.has_stale_computed());
    drop(ballast);
    drop(old_values);
    drop(frame);
    assert_eq!(owner_handle.committed(), 0);
}
