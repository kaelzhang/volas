//! Boundary tests for bounded-window compaction, lookback preservation, and rollback.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, VolasError};
use volas_directive::{execute, parse, LiveFrame, ServiceError};

fn prices(start: usize, end: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((start..end).map(|i| 10.0 + i as f64).collect())],
        None,
    )
    .unwrap()
}

#[test]
fn bounded_window_compaction_matches_full_batch_across_appends() {
    let mut budget = MemoryBudget::tracked();
    let exprs = ["ema:5", "ma:4", "rsi:4"];
    let mut live = LiveFrame::bounded(
        prices(0, 8),
        4,
        &exprs,
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    for start in (8..60).step_by(4) {
        live.append_rows(&prices(start, start + 4), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
    }
    assert!(live.origin() > 0);
    let view = live.visible_view();
    let len = view.height();
    let start = view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
    assert_eq!(len, 4);
    let full = prices(0, 60);
    for expr in exprs {
        let expected = execute(&full, &parse(expr).unwrap(), Default::default()).unwrap();
        let actual = live.frame().column(expr).unwrap();
        for offset in 0..len {
            let abs_row = live.origin() + start + offset;
            assert_eq!(actual.is_valid(start + offset), expected.is_valid(abs_row), "{expr}");
            if expected.is_valid(abs_row) {
                assert_eq!(
                    actual.get_f64(start + offset).to_bits(),
                    expected.get_f64(abs_row).to_bits(),
                    "{expr} row {abs_row}"
                );
            }
        }
    }
}

#[test]
fn bounded_compaction_refusal_leaves_origin_rows_and_budget_unchanged() {
    let mut owner = MemoryBudget::tracked();
    let mut live = LiveFrame::bounded(
        prices(0, 6),
        4,
        &["ema:3"],
        IndicatorOptions::default(),
        &mut owner,
    )
    .unwrap();
    let prev_origin = live.origin();
    let prev_height = live.height();
    let mut tiny = MemoryBudget::with_cap_and_quantum(1, 1);
    let err = live.append_rows(&prices(6, 20), &mut tiny).unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))));
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);
    assert_eq!(live.origin(), prev_origin);
    assert_eq!(live.height(), prev_height);
}
