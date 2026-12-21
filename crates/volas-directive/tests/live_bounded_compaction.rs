//! Boundary tests for bounded-frame compaction under repeated appends and replacements.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind};
use volas_directive::{execute, parse, LiveFrame};

fn labelled(range: std::ops::Range<usize>) -> DataFrame {
    let len = range.len();
    let start = range.start as i64;
    let index = Index::new(None, IndexKind::Range { start, len }).unwrap();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(range.map(|i| 50.0 + i as f64).collect())],
        Some(index),
    )
    .unwrap()
}

#[test]
fn bounded_compaction_and_tail_replacement_preserve_exact_indicator_values() {
    let mut budget = MemoryBudget::tracked();
    let expr = "ema:4";
    let mut live = LiveFrame::bounded(
        labelled(0..6),
        3,
        &[expr],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    for row in 6..30 {
        live.append_rows(&labelled(row..row + 1), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
    }
    assert!(live.origin() > 0);
    live.append_folded(
        &DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![999.0])],
            Some(Index::new(None, IndexKind::Range { start: 29, len: 1 }).unwrap()),
        )
        .unwrap(),
        true,
        &mut budget,
    )
    .unwrap();
    live.refresh_cached(None, &mut budget).unwrap();

    let mut all_vals: Vec<f64> = (0..30).map(|i| 50.0 + i as f64).collect();
    all_vals[29] = 999.0;
    let full = DataFrame::new(vec!["close".into()], vec![Column::f64(all_vals)], None).unwrap();
    let expected = execute(&full, &parse(expr).unwrap(), Default::default()).unwrap();
    let actual = live.frame().column(expr).unwrap();
    let last = actual.len() - 1;
    assert_eq!(actual.get_f64(last).to_bits(), expected.get_f64(29).to_bits());
}

#[test]
fn bounded_stream_with_chained_comparison_refreshes_across_compaction() {
    let mut budget = MemoryBudget::tracked();
    let directives = ["ma:30", "ema:20", "atr:14", "rsi:14", "macd", "ma:30>ema:20"];
    let bar = |i: usize| {
        let idx = Index::new(None, IndexKind::Range { start: i as i64, len: 1 }).unwrap();
        let base = 100.0 + (i as f64) * 0.5;
        DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
            vec![
                Column::f64(vec![base]),
                Column::f64(vec![base + 2.0]),
                Column::f64(vec![base - 1.0]),
                Column::f64(vec![base + 0.5]),
                Column::f64(vec![1000.0 + i as f64]),
            ],
            Some(idx),
        )
        .unwrap()
    };

    let mut live = LiveFrame::bounded(
        bar(0),
        127,
        &directives,
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    for d in &directives {
        let ast = volas_directive::bind_live_frame(&live, &parse(d).unwrap()).unwrap();
        live.install_computed(d, ast, IndicatorOptions::default(), &mut budget)
            .unwrap();
    }

    for i in 1..400 {
        live.append_rows(&bar(i), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget)
            .unwrap_or_else(|err| panic!("refresh failed at row {i}: {err:?}"));
    }
    assert!(live.origin() > 0);

    let full = DataFrame::new(
        vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
        vec![
            Column::f64((0..400).map(|i| 100.0 + (i as f64) * 0.5).collect()),
            Column::f64((0..400).map(|i| 102.0 + (i as f64) * 0.5).collect()),
            Column::f64((0..400).map(|i| 99.0 + (i as f64) * 0.5).collect()),
            Column::f64((0..400).map(|i| 100.5 + (i as f64) * 0.5).collect()),
            Column::f64((0..400).map(|i| 1000.0 + i as f64).collect()),
        ],
        None,
    )
    .unwrap();
    let view = live.visible_view();
    let vis_start = view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0);
    let vis_end = vis_start + view.height();
    let abs_start = live.origin() + vis_start;
    let abs_end = live.origin() + vis_end;
    for d in &directives {
        let expected = execute(&full, &parse(d).unwrap(), Default::default()).unwrap();
        let actual = live.frame().column(d).unwrap().slice_in_ar7_budget(vis_start, vis_end, &budget).unwrap();
        let expected_vis = expected.slice_in_ar7_budget(abs_start, abs_end, &budget).unwrap();
        assert!(actual.equals(&expected_vis), "mismatch on {d}");
    }
}
