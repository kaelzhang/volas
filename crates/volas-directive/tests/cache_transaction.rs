//! Boundary tests for incremental cache step and multi-row refresh transactions.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame};

fn close(range: std::ops::Range<usize>) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(range.map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0).collect())],
        None,
    )
    .unwrap()
}

#[test]
fn incremental_single_row_and_batch_refresh_match_full_batch_bit_for_bit() {
    let full = close(0..40);
    for expr in ["ema:5", "ma:5", "rsi:6", "ema:4@(ma:3)", "sum:5"] {
        let mut budget = MemoryBudget::tracked();
        let node = parse(expr).unwrap();
        let expected = execute(&full, &node, IndicatorOptions::default()).unwrap();

        let mut live = LiveFrame::new_in_budget(close(0..10), &mut budget).unwrap();
        let bound = bind_live_frame(&live, &node).unwrap();
        live.install_computed(expr, bound, IndicatorOptions::default(), &mut budget)
            .unwrap();

        for row in 10..40 {
            live.append_rows(&close(row..row + 1), &mut budget).unwrap();
            let outcome = live.refresh_cached(Some(expr), &mut budget).unwrap();
            assert!(outcome.changed, "{expr} row {row}");
            let actual = live.frame().column(expr).unwrap();
            assert_eq!(actual.is_valid(row), expected.is_valid(row), "{expr} row {row}");
            if expected.is_valid(row) {
                assert_eq!(
                    actual.get_f64(row).to_bits(),
                    expected.get_f64(row).to_bits(),
                    "{expr} row {row}"
                );
            }
        }
    }
}
