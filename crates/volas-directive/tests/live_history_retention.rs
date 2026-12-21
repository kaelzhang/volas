//! Boundary tests for history retention across contiguous slices, drops, and refreshes.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame};

fn prices(start: usize, end: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((start..end).map(|i| 10.0 + i as f64 * 0.5).collect())],
        None,
    )
    .unwrap()
}

#[test]
fn contiguous_slice_retains_history_for_subsequent_appends_and_refresh() {
    let mut budget = MemoryBudget::tracked();
    let expr = "ema:5";
    let mut live = LiveFrame::new_in_budget(prices(0, 20), &mut budget).unwrap();
    let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
    live.install_computed(expr, ast, IndicatorOptions::default(), &mut budget)
        .unwrap();

    let mut sliced = live.slice_rows(15, 20, &mut budget).unwrap();
    assert_eq!(sliced.origin(), 15);
    sliced.append_rows(&prices(20, 25), &mut budget).unwrap();
    sliced.refresh_cached(None, &mut budget).unwrap();

    let expected = execute(&prices(0, 25), &parse(expr).unwrap(), Default::default()).unwrap();
    let actual = sliced.frame().column(expr).unwrap();
    for i in 0..10 {
        assert_eq!(
            actual.get_f64(i).to_bits(),
            expected.get_f64(15 + i).to_bits(),
            "row {}",
            15 + i
        );
    }
}
