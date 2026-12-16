//! Continuation, bounded retention, dtype rebinding and replay publication.

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DType, DataFrame, MemoryBudget, Validity, VolasError};
use volas_directive::live::LiveFrame;
use volas_directive::{bind_live_frame, execute, parse};

fn opt_f64_column(vals: &[Option<f64>]) -> Column {
    let data: Vec<f64> = vals.iter().map(|v| v.unwrap_or(0.0)).collect();
    let mask = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
    Column::f64_with(data, mask).unwrap()
}

fn close_frame(vals: &[Option<f64>]) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![opt_f64_column(vals)], None).unwrap()
}

fn assert_cols_bit_equal(actual: &Column, expected: &Column, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype mismatch");
    for row in 0..actual.len() {
        assert_eq!(
            actual.is_valid(row),
            expected.is_valid(row),
            "{label}: validity mismatch at row {row}"
        );
        if actual.is_valid(row) {
            match actual.dtype() {
                DType::Bool => {
                    let a = actual.as_bool().unwrap()[row];
                    let b = expected.as_bool().unwrap()[row];
                    assert_eq!(a, b, "{label}: bool mismatch at row {row}");
                }
                _ => {
                    let a = actual.get_f64(row);
                    let b = expected.get_f64(row);
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "{label}: value mismatch at row {row}: actual={a:?} expected={b:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn bounded_rebind_state_boundary_with_lead_resume_and_head_mutation_rejection() {
    let mut budget = MemoryBudget::host_default();
    let opts = IndicatorOptions::default();
    let vals: Vec<i64> = (0..36).map(|i| 100 + (i % 9) * 5).collect();
    let full_i64 = DataFrame::new(vec!["close".into()], vec![Column::i64(vals.clone())], None).unwrap();

    // 1. lead > 0: ["ema:3", "ma:10"] and 2. resume >= 1: ["ema:5@(ma:3)"]
    for decls in [&["ema:3", "ma:10"][..], &["ema:5@(ma:3)"][..]] {
        let mut bounded = LiveFrame::bounded(full_i64.slice_data(0, 12).unwrap(), 4, decls, opts, &mut budget).unwrap();
        for i in 12..vals.len() {
            bounded.append_rows(&full_i64.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
            bounded.refresh_cached(None, &mut budget).unwrap();
        }
        assert!(bounded.origin() > 0);
        let vis_start = bounded.logical_range().0;
        let mut vis_f64: Vec<f64> = vals[bounded.origin() + vis_start..bounded.origin() + bounded.height()]
            .iter()
            .map(|&v| v as f64)
            .collect();
        *vis_f64.last_mut().unwrap() += 3.5;
        bounded.assign_column_with_tf("close", Column::f64(vis_f64), None, &mut budget).unwrap();
        bounded.refresh_cached(None, &mut budget).unwrap();

        let mut oracle_vals: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
        *oracle_vals.last_mut().unwrap() += 3.5;
        let oracle_df = DataFrame::new(vec!["close".into()], vec![Column::f64(oracle_vals)], None).unwrap();
        let (o, h) = (bounded.origin(), bounded.height());
        for expr in decls {
            let oracle = execute(&oracle_df, &parse(expr).unwrap(), opts).unwrap();
            assert_cols_bit_equal(
                &bounded.frame().column(expr).unwrap().slice(vis_start, h).unwrap(),
                &oracle.slice(o + vis_start, o + h).unwrap(),
                expr,
            );
        }
    }

    // 3. Head mutation on compacted frame with resume >= 1 must reject rebind.
    let mut compacted = LiveFrame::new(full_i64.clone()).unwrap();
    let ast = bind_live_frame(&compacted, &parse("ema:5@(ma:3)").unwrap()).unwrap();
    compacted.install_computed("ema:5@(ma:3)", ast, opts, &mut budget).unwrap();
    compacted.compact_to(12, &mut budget).unwrap();
    let mut mutated: Vec<f64> = vals[compacted.origin()..].iter().map(|&v| v as f64).collect();
    mutated[0] += 999.0;
    compacted.assign_column_with_tf("close", Column::f64(mutated), None, &mut budget).unwrap();
    assert!(matches!(compacted.refresh_cached(None, &mut budget), Err(VolasError::Shape(_))));
}

#[test]
fn bounded_gapped_non_recursive_ma_rebinds_after_widening() {
    let mut budget = MemoryBudget::host_default();
    let opts = IndicatorOptions::default();
    let mut vals: Vec<Option<i64>> = vec![Some(10), Some(20), Some(30), Some(40)];
    vals.extend(std::iter::repeat_n(None, 20));
    vals.extend([Some(50), Some(60), Some(70), Some(80)]);
    let full_i64 = DataFrame::new(vec!["close".into()], vec![Column::i64_from_options(vals.clone())], None).unwrap();
    let mut bounded = LiveFrame::bounded(full_i64.slice_data(0, 6).unwrap(), 4, &["ma:3"], opts, &mut budget).unwrap();
    for i in 6..vals.len() {
        bounded.append_rows(&full_i64.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
        bounded.refresh_cached(None, &mut budget).unwrap();
    }
    assert!(bounded.origin() > 0);
    let vis_start = bounded.logical_range().0;
    let mut vis_f64: Vec<Option<f64>> = vals[bounded.origin() + vis_start..bounded.origin() + bounded.height()]
        .iter()
        .map(|v| v.map(|x| x as f64))
        .collect();
    *vis_f64.last_mut().unwrap() = Some(85.5);
    bounded.assign_column_with_tf("close", opt_f64_column(&vis_f64), None, &mut budget).unwrap();
    bounded.refresh_cached(None, &mut budget).unwrap();

    let mut oracle_vals: Vec<Option<f64>> = vals.iter().map(|v| v.map(|x| x as f64)).collect();
    *oracle_vals.last_mut().unwrap() = Some(85.5);
    let oracle_df = close_frame(&oracle_vals);
    let oracle = execute(&oracle_df, &parse("ma:3").unwrap(), opts).unwrap();
    assert_cols_bit_equal(
        &bounded.frame().column("ma:3").unwrap().slice(vis_start, bounded.height()).unwrap(),
        &oracle.slice(bounded.origin() + vis_start, bounded.origin() + bounded.height()).unwrap(),
        "bounded gapped ma:3 after i64->f64",
    );
}


#[test]
fn exact_dtype_changes_across_a_cut_keep_the_recursive_boundary_usable() {
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();
    let name = "ema:5";
    let mut live = LiveFrame::bounded(close_frame(&[Some(100.0); 30]), 6, &[name], options, &mut budget)
        .unwrap();
    let (_, visible) = live.logical_range();
    live.assign_column_with_tf("close", Column::i64(vec![100; visible]), None, &mut budget).unwrap();
    let before = live.origin();
    for _ in 0..13 {
        let row = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![100])], None).unwrap();
        live.append_rows(&row, &mut budget).unwrap();
    }
    assert!(live.origin() > before);
    let (first, visible) = live.logical_range();
    live.assign_column_with_tf("close", Column::i32(vec![100; visible]), None, &mut budget).unwrap();
    let continuation = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let node = bind_live_frame(&live, &parse(name).unwrap()).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    let mut restore_budget = MemoryBudget::host_default();
    let mut restored = LiveFrame::with_window(
        live.frame().try_clone().unwrap(), live.window().unwrap().clone(),
    ).unwrap().with_continuation(
        continuation,
        |_| Ok((node.clone(), reach)),
        |_, _| true,
        volas_core::materialization::MemoryReservation::untracked(),
        &mut restore_budget,
    ).unwrap();
    for (frame, budget) in [(&mut live, &mut budget), (&mut restored, &mut restore_budget)] {
        frame.refresh_cached(Some(name), budget).unwrap();
        let column = frame.frame().column(name).unwrap();
        for row in first..frame.height() {
            assert!(column.is_valid(row));
            assert_eq!(column.get_f64(row).to_bits(), 100.0_f64.to_bits());
        }
        assert_eq!(frame.frame().column("close").unwrap().dtype(), DType::I32);
    }
}

#[test]
fn sliding_window_exact_int_true_origin_period_and_positions_rules() {
    let mut budget = MemoryBudget::host_default();
    let near_2_60 = (1i64 << 60) + 1;
    let inexact = (1i64 << 53) + 1;
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
        // 1. I64 min/max near 2^60 raises PrecisionLoss consistently in batch & live.
        let vals = vec![10, 20, near_2_60, 30, 40, 50];
        let df = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![Column::i64(vals.clone()), Column::i64(vals.clone()), Column::i64(vals)],
            None,
        ).unwrap();
        for expr in ["llv:3", "hhv:3", "donchian.lower:3", "donchian.upper:3", "minmax.min:3", "minmax.max:3"] {
            let parsed = parse(expr).unwrap();
            let batch_err = execute(&df, &parsed, options).unwrap_err();
            assert!(matches!(batch_err, VolasError::PrecisionLoss(_)), "{expr}: {batch_err:?}");
            let mut live = LiveFrame::new(df.clone()).unwrap();
            let ast = bind_live_frame(&live, &parsed).unwrap();
            let install_err = live.install_computed(expr, ast, options, &mut budget).unwrap_err();
            assert_eq!(install_err.to_string(), batch_err.to_string(), "{expr} ({clock:?})");
        }
        // 2. True-origin error row after compaction on bounded frame.
        let init = DataFrame::new(vec!["low".into()], vec![Column::i64(vec![1, 2, 3, 4, 5, 6])], None).unwrap();
        let mut bounded = LiveFrame::bounded(init, 2, &["llv:3"], options, &mut budget).unwrap();
        for i in 7..=16 {
            let row = DataFrame::new(vec!["low".into()], vec![Column::i64(vec![i])], None).unwrap();
            bounded.append_rows(&row, &mut budget).unwrap();
        }
        bounded.refresh_cached(None, &mut budget).unwrap();
        assert!(bounded.origin() > 0);
        let bad_row = bounded.origin() + bounded.height();
        let bad = DataFrame::new(vec!["low".into()], vec![Column::i64(vec![inexact])], None).unwrap();
        bounded.append_rows(&bad, &mut budget).unwrap();
        let err = bounded.refresh_cached(None, &mut budget).unwrap_err();
        assert!(matches!(err, VolasError::PrecisionLoss(_)), "{err:?}");
        assert!(err.to_string().contains(&format!("row {bad_row}")), "expected row {bad_row}, got {err}");
    }
    // 3. Period > 2^53 does not panic or truncate: either errors cleanly or produces all-NA on short input.
    let huge = format!("median:{}", (1u64 << 53) + 1);
    if let Ok(ast) = parse(&huge) {
        if let Ok(col) = execute(&close_frame(&[Some(1.0), Some(2.0)]), &ast, Default::default()) {
            assert_eq!(col.len(), 2);
            assert!(!col.is_valid(0) && !col.is_valid(1));
        }
    }
    // 4. Clock::Positions tail validation across bounded compaction with NA gaps.
    let pos_opts = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let series: Vec<Option<f64>> = (0..30).map(|i| (i % 3 != 1).then_some(10.0 + i as f64)).collect();
    let full = DataFrame::new(
        vec!["close".into(), "low".into()],
        vec![opt_f64_column(&series), opt_f64_column(&series)],
        None,
    ).unwrap();
    let mut live = LiveFrame::bounded(full.slice_data(0, 6).unwrap(), 4, &["llv:3", "median:3"], pos_opts, &mut budget).unwrap();
    for i in 6..series.len() {
        live.append_rows(&full.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
    }
    let origin = live.origin();
    let height = live.height();
    for expr in ["llv:3", "median:3"] {
        let oracle = execute(&full, &parse(expr).unwrap(), pos_opts).unwrap();
        assert_cols_bit_equal(live.frame().column(expr).unwrap(), &oracle.slice(origin, origin + height).unwrap(), expr);
    }
}

#[test]
fn mavp_positions_clock_long_na_gap_bounded_and_sliced() {
    let mut budget = MemoryBudget::host_default();
    let opts = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let n = 40;
    let close: Vec<Option<f64>> = (0..n).map(|i| if (10..22).contains(&i) { None } else { Some(50.0 + i as f64 * 1.25) }).collect();
    let per: Vec<Option<f64>> = (0..n).map(|i| Some(if i % 2 == 0 { 2.0 } else { 4.0 })).collect();
    let full = DataFrame::new(
        vec!["close".into(), "per".into()],
        vec![opt_f64_column(&close), opt_f64_column(&per)],
        None,
    ).unwrap();
    let expr = "mavp:2,4,0@close,per";
    let oracle = execute(&full, &parse(expr).unwrap(), opts).unwrap();

    // Bounded compaction across long NA gap.
    let mut bounded = LiveFrame::bounded(full.slice_data(0, 6).unwrap(), 4, &[expr], opts, &mut budget).unwrap();
    for i in 6..n {
        bounded.append_rows(&full.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
        bounded.refresh_cached(None, &mut budget).unwrap();
    }
    assert!(bounded.origin() > 0);
    assert_cols_bit_equal(
        bounded.frame().columns().last().unwrap(),
        &oracle.slice(bounded.origin(), bounded.origin() + bounded.height()).unwrap(),
        "bounded mavp Positions",
    );

    // Unbounded slice across long NA gap + append + refresh.
    let mut parent = LiveFrame::new(full.slice_data(0, 26).unwrap()).unwrap();
    let ast = bind_live_frame(&parent, &parse(expr).unwrap()).unwrap();
    parent.install_computed(expr, ast, opts, &mut budget).unwrap();
    let mut sliced = parent.slice_rows(20, 26, &mut budget).unwrap();
    sliced.append_rows(&full.slice_data(26, n).unwrap(), &mut budget).unwrap();
    sliced.refresh_cached(None, &mut budget).unwrap();
    assert_cols_bit_equal(
        sliced.frame().column(expr).unwrap(),
        &oracle.slice(20, n).unwrap(),
        "sliced mavp Positions",
    );
}

#[test]
fn gap_free_nested_pivot_bounded_compaction_matches_batch() {
    let mut budget = MemoryBudget::host_default();
    let opts = IndicatorOptions::default();
    let mut high = vec![10.0, 20.0, 10.0, 25.0, 10.0, 30.0, 10.0];
    for i in 0..25 {
        high.push(31.0 + i as f64);
    }
    high.push(20.0);
    let full = DataFrame::new(vec!["high".into()], vec![Column::f64(high.clone())], None).unwrap();
    for expr in ["ma:3@(pivothigh:1,1)", "median:3@(pivothigh:1,1)"] {
        let oracle = execute(&full, &parse(expr).unwrap(), opts).unwrap();
        let mut bounded = LiveFrame::bounded(full.slice_data(0, 6).unwrap(), 4, &[expr], opts, &mut budget).unwrap();
        for i in 6..high.len() {
            bounded.append_rows(&full.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
            bounded.refresh_cached(None, &mut budget).unwrap();
        }
        assert!(bounded.origin() > 0, "{expr}: must compact");
        assert_cols_bit_equal(
            bounded.frame().column(expr).unwrap(),
            &oracle.slice(bounded.origin(), bounded.origin() + bounded.height()).unwrap(),
            expr,
        );
    }
}

#[test]
fn native_boolean_inputs_keep_integer_order_and_validity_in_batch_and_cache() {
    let n = 1_i64 << 53;
    let source = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![
            Column::i64_from_options(vec![Some(n), Some(n), Some(n + 1), None, Some(n)]),
            Column::i64_from_options(vec![Some(n), Some(n + 1), Some(n), None, Some(n + 1)]),
        ],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    for (name, expected) in [
        ("style.bullish", [Some(false), Some(true), Some(false), None, Some(true)]),
        ("style.bearish", [Some(false), Some(false), Some(true), None, Some(false)]),
        ("repeat:1@close", [Some(true), Some(true), Some(true), None, Some(true)]),
        ("increase:1", [None, Some(true), Some(false), None, Some(true)]),
    ] {
        let parsed = parse(name).unwrap();
        let batch = execute(&source, &parsed, options).unwrap();
        let mut live = LiveFrame::new(source.slice_data(0, 3).unwrap()).unwrap();
        let bound = bind_live_frame(&live, &parsed).unwrap();
        live.install_computed(name, bound, options, &mut budget).unwrap();
        live.append_rows(&source.slice_data(3, 5).unwrap(), &mut budget).unwrap();
        live.refresh_cached(Some(name), &mut budget).unwrap();
        for column in [&batch, live.frame().column(name).unwrap()] {
            assert_eq!(column.dtype(), DType::Bool, "{name}");
            assert_eq!(column.len(), expected.len(), "{name}");
            for (row, want) in expected.into_iter().enumerate() {
                assert_eq!(column.is_valid(row), want.is_some(), "{name} at {row}");
                if let Some(want) = want {
                    assert_eq!(column.as_bool().unwrap()[row], want, "{name} at {row}");
                }
            }
        }
    }
}
