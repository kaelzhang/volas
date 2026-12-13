use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::{bind_live_frame, parse, LiveFrame};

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
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert!(!live.has_stale_computed());

    live.append_rows(&close_frame(&[40.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(live.has_stale_computed());

    live.refresh_cached(None, &mut MemoryBudget::host_default())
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
        &mut MemoryBudget::host_default(),
    )
    .unwrap();

    live.append_rows(&close_frame(&[40.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(live.has_stale_computed());

    let before = live.frame().column("ma:2@close").unwrap().clone();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = live.refresh_cached(None, &mut tiny).unwrap_err();
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error under 1-byte budget, got: {err:?}"
    );
    assert_eq!(tiny.committed(), 0);
    assert!(live.has_stale_computed());
    assert_eq!(*live.frame().column("ma:2@close").unwrap(), before);
}
