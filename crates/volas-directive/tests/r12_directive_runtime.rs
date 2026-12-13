//! Regression tests for `volas-directive` runtime continuation and window bounds.

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DataFrame, MemoryBudget, Validity, VolasError};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame, Render};

fn opt_f64_column(vals: &[Option<f64>]) -> Column {
    let data: Vec<f64> = vals.iter().map(|v| v.unwrap_or(0.0)).collect();
    let mask = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
    Column::f64_with(data, mask).unwrap()
}

fn close_frame(vals: &[Option<f64>]) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![opt_f64_column(vals)], None).unwrap()
}

fn hlc_frame(
    high: &[Option<f64>],
    low: &[Option<f64>],
    close: &[Option<f64>],
) -> DataFrame {
    DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            opt_f64_column(high),
            opt_f64_column(low),
            opt_f64_column(close),
        ],
        None,
    )
    .unwrap()
}

fn assert_cols_bit_equal(actual: &Column, expected: &Column, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for row in 0..actual.len() {
        assert_eq!(
            actual.is_valid(row),
            expected.is_valid(row),
            "{label}: validity mismatch at row {row}"
        );
        if actual.is_valid(row) {
            let a = actual.get_f64(row);
            let b = expected.get_f64(row);
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{label}: value mismatch at row {row}: actual={a:?} expected={b:?}"
            );
        }
    }
}

/// `adxr` on a `LiveFrame` with NA rows must not panic on single-row or
/// multi-row appends and must match batch execution bit-for-bit.
#[test]
fn adxr_on_live_frame_with_na_rows_does_not_panic_and_matches_batch() {
    let all_high: Vec<Option<f64>> = vec![
        Some(12.0), None, Some(14.0), Some(13.5), None, Some(16.0), Some(15.5),
        Some(17.0), None, Some(18.0), Some(17.5), Some(19.0), None, Some(20.0),
        Some(19.5), Some(21.0), Some(22.0), None, Some(23.0), Some(22.5),
    ];
    let all_low: Vec<Option<f64>> = all_high
        .iter()
        .map(|h| h.map(|v| v - 2.0))
        .collect();
    let all_close: Vec<Option<f64>> = all_high
        .iter()
        .map(|h| h.map(|v| v - 0.5))
        .collect();

    let full = hlc_frame(&all_high, &all_low, &all_close);
    let options = IndicatorOptions::default();
    let parsed = parse("adxr:3").unwrap();
    let expected = execute(&full, &parsed, options).unwrap();

    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(hlc_frame(&all_high[..8], &all_low[..8], &all_close[..8])).unwrap();
    let ast = bind_live_frame(&live, &parsed).unwrap();
    live.install_computed("adxr:3", ast, options, &mut budget).unwrap();

    // Single-row appends (including NA rows) exercising scalar ring advance.
    for row in 8..15 {
        let step = hlc_frame(&all_high[row..row + 1], &all_low[row..row + 1], &all_close[row..row + 1]);
        live.append_rows(&step, &mut budget).unwrap();
        live.refresh_cached(Some("adxr:3"), &mut budget).unwrap();
    }
    // Multi-row append exercising batch tail resume.
    let tail = hlc_frame(&all_high[15..], &all_low[15..], &all_close[15..]);
    live.append_rows(&tail, &mut budget).unwrap();
    live.refresh_cached(Some("adxr:3"), &mut budget).unwrap();

    let actual = live.frame().column("adxr:3").unwrap();
    assert_cols_bit_equal(actual, &expected, "adxr:3 with NA rows");
}

/// `LiveFrame::install_computed` must enforce window bound/kept/identity
/// checks on bounded frames and pass `frame.retained_start()` instead of `0`.
#[test]
fn install_computed_enforces_window_bounds_identity_and_retained_start() {
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();

    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20, 30, 40, 50, 60])],
        None,
    )
    .unwrap();
    // Bounded frame: window=3, lookback derived from mom:2 => lookback=2, capacity=5.
    let mut live = LiveFrame::bounded(base, 3, &["mom:2"], options, &mut budget).unwrap();

    // 1. Out-of-bound History::Window directive (reads 6 > 2) must be rejected.
    let too_far = bind_live_frame(&live, &parse("mom:6").unwrap()).unwrap();
    assert!(matches!(
        live.install_computed("mom:6", too_far, options, &mut budget),
        Err(VolasError::Value(_))
    ));

    // 2. Non-window history classes (Recursive, Accumulating, Counted) must be rejected.
    for expr in ["ema:3", "ma:3", "increase:2"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        assert!(
            matches!(
                live.install_computed(expr, ast, options, &mut budget),
                Err(VolasError::Value(_))
            ),
            "{expr} must be rejected by install_computed on a bounded frame"
        );
    }

    // 3. Directive colliding with a data column identity must be rejected.
    let close_ast = bind_live_frame(&live, &parse("close").unwrap()).unwrap();
    assert!(matches!(
        live.install_computed("close", close_ast, options, &mut budget),
        Err(VolasError::Value(_))
    ));

    // 4. Preserves `retained_start()`: an expired row before `retained_start()` holding
    //    an unrepresentable i64 (> 2^53) must not break installing an in-bound window directive.
    let bad = (1_i64 << 53) + 1;
    let mut frame_with_bad = LiveFrame::bounded(
        DataFrame::new(
            vec!["close".into()],
            vec![Column::i64(vec![10, 20, 30, 40, 50, 60])],
            None,
        )
        .unwrap(),
        3,
        &["mom:2"],
        options,
        &mut budget,
    )
    .unwrap();
    frame_with_bad
        .set_data_column("close", Column::i64(vec![bad, 20, 30, 40, 50, 60]), 0)
        .unwrap();
    assert!(frame_with_bad.retained_start() > 0);
    let in_bound = bind_live_frame(&frame_with_bad, &parse("mom:1").unwrap()).unwrap();
    frame_with_bad
        .install_computed("mom:1", in_bound, options, &mut budget)
        .expect("in-bound install_computed must use frame.retained_start() rather than 0");
    let (start, len) = frame_with_bad.logical_range();
    let col = frame_with_bad
        .frame()
        .column("mom:1")
        .unwrap()
        .slice(start, start + len)
        .unwrap();
    for row in 0..len {
        assert!(col.is_valid(row), "visible row {row} must be valid");
        assert_eq!(col.get_f64(row), 10.0);
    }
}

/// Bounded-frame lazy refresh under observation clock with NA rows in the
/// retained margin must not restart blindly and drop values; it must match batch.
#[test]
fn bounded_lazy_refresh_under_observation_clock_with_na_matches_batch() {
    let options = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let all: Vec<Option<f64>> = vec![
        Some(10.0),
        Some(20.0),
        Some(30.0),
        None,
        None,
        Some(40.0),
        Some(50.0),
        Some(60.0),
        Some(70.0),
    ];
    let full = close_frame(&all);

    for expr in ["ma:3", "hhv:3@close"] {
        let parsed = parse(expr).unwrap();
        let expected = execute(&full, &parsed, options).unwrap();

        let mut budget = MemoryBudget::host_default();
        // window=4, lookback=2 => capacity=6, bound=12; height=9 leaves retained_start=3
        // where rows 3 and 4 are NA while rows 0..3 hold valid observations.
        let mut live = LiveFrame::bounded(
            close_frame(&all[..3]),
            4,
            &[expr],
            options,
            &mut budget,
        )
        .unwrap();
        // Append remaining rows lazily without intermediate refreshes.
        live.append_rows(&close_frame(&all[3..]), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();

        let (vis_start, vis_len) = live.logical_range();
        let abs_start = live.origin() + vis_start;
        let actual = live
            .frame()
            .column(expr)
            .unwrap()
            .slice(vis_start, vis_start + vis_len)
            .unwrap();
        let expected_vis = expected.slice(abs_start, abs_start + vis_len).unwrap();
        assert_cols_bit_equal(&actual, &expected_vis, expr);
    }
}

/// Stateless `History::Window` indicators (`median`, `minmax`, `rank`,
/// `quantile`, `sem`, `dev`, `mode`, `rci`, `skew`, `kurt`) must carry bounded
/// observation-window state across long NA runs on bounded frames and match batch.
#[test]
fn stateless_history_window_indicators_survive_long_na_runs_on_bounded_frames() {
    let options = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let mut all: Vec<Option<f64>> = vec![
        Some(10.0),
        Some(22.0),
        Some(15.0),
        Some(30.0),
        Some(18.0),
    ];
    // Long NA run exceeding several bounded-frame compactions.
    all.extend(std::iter::repeat_n(None, 24));
    // Valid observations resuming after the long NA run.
    all.extend([Some(25.0), Some(12.0), Some(35.0), Some(28.0), Some(19.0)]);

    let full = close_frame(&all);
    let directives = [
        "median:4",
        "minmax.min:4",
        "minmax.max:4",
        "rank:4",
        "quantile:4,0.25",
        "sem:4",
        "dev:4",
        "mode:4",
        "rci:4",
        "skew:4",
        "kurt:4",
    ];

    for expr in directives {
        let parsed = parse(expr).unwrap();
        let expected = execute(&full, &parsed, options).unwrap();

        let mut budget = MemoryBudget::host_default();
        let mut live = LiveFrame::bounded(
            close_frame(&all[..5]),
            4,
            &[expr],
            options,
            &mut budget,
        )
        .unwrap();

        // Stream the long NA run and subsequent valid observations in small chunks so
        // compaction runs repeatedly while the window holds only NA rows.
        for chunk in all[5..].chunks(3) {
            live.append_rows(&close_frame(chunk), &mut budget).unwrap();
            live.refresh_cached(None, &mut budget).unwrap();
        }
        assert!(
            live.origin() > 0,
            "{expr}: bounded frame must have compacted across the long NA run"
        );

        let (vis_start, vis_len) = live.logical_range();
        let abs_start = live.origin() + vis_start;
        let actual = live
            .frame()
            .column(expr)
            .unwrap()
            .slice(vis_start, vis_start + vis_len)
            .unwrap();
        let expected_vis = expected.slice(abs_start, abs_start + vis_len).unwrap();
        assert_cols_bit_equal(&actual, &expected_vis, expr);
    }
}

/// `refresh_prefix` (via `stage_prefix_in`) and `try_resume_tail` (via
/// `StateBuffer::try_from_in`) must enforce a tight caller `MemoryBudget`.
#[test]
fn refresh_prefix_and_try_resume_tail_enforce_caller_budget() {
    let options = IndicatorOptions::default();
    let mut host = MemoryBudget::host_default();

    // Part A: `try_resume_tail` multi-row tail resume enforces tight caller budget.
    let base: Vec<Option<f64>> = (0..64).map(|i| Some(100.0 + (i % 11) as f64)).collect();
    let tail: Vec<Option<f64>> = (0..32).map(|i| Some(120.0 + i as f64)).collect();
    let mut live = LiveFrame::new(close_frame(&base)).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:5").unwrap()).unwrap();
    live.install_computed("ema:5", ast, options, &mut host).unwrap();
    live.append_rows(&close_frame(&tail), &mut host).unwrap();
    assert!(live.has_stale_computed());

    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = live
        .refresh_cached(Some("ema:5"), &mut tight)
        .expect_err("try_resume_tail must obey tight caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused refresh must roll back budget");
    assert!(live.has_stale_computed());

    let mut ample = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    live.refresh_cached(Some("ema:5"), &mut ample).unwrap();
    assert!(!live.has_stale_computed());

    // Part B: `refresh_prefix` (during cold observation on a bounded frame with a failing
    // tail row) enforces a tight caller budget when staging prefixes.
    let bad = (1_i64 << 53) + 1;
    let init = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20])],
        None,
    )
    .unwrap();
    let mut bounded = LiveFrame::bounded(init, 3, &["ema:3"], options, &mut host).unwrap();
    let failing = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![30, 40, bad, 50])],
        None,
    )
    .unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    assert!(matches!(
        bounded.append_rows(&failing, &mut tiny),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tiny.committed(), 0);
}

/// `Render` is re-exported at crate root and `Reach` lives in `lookback`.
#[test]
fn render_export_and_lookback_reach_are_accessible() {
    let ast = parse("ma:5").unwrap();
    fn render_any(r: &impl Render) -> String {
        r.render()
    }
    assert_eq!(render_any(ast.as_ref()), "ma:5");
    let reach: volas_directive::lookback::Reach = volas_directive::lookback::reach(&ast);
    assert_eq!(reach.lookback, 4);
}

#[test]
fn obs_window_interior_slice_continues_after_append() {
    let mut budget = MemoryBudget::host_default();
    let vals: Vec<f64> = (0..2060).map(|i| 100.0 + (i as f64 * 0.07).sin()).collect();
    let idx = |a: usize, b: usize| {
        volas_core::Index::new(
            None,
            volas_core::IndexKind::Int64((a..b).map(|i| i as i64).collect()),
        )
        .unwrap()
    };
    let df = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![Column::f64(vals[..2053].to_vec()), Column::f64(vals[..2053].to_vec())],
        Some(idx(0, 2053)),
    )
    .unwrap();
    let mut parent = LiveFrame::new(df).unwrap();
    parent.materialize_refresh("dev:5").unwrap();
    for (s, e) in [(17, 41), (1152, 1157)] {
        let mut mid = parent.slice_rows(s, e, &mut budget).unwrap();
        let next = DataFrame::new(
            vec!["open".into(), "close".into()],
            vec![Column::f64(vec![vals[e]]), Column::f64(vec![vals[e]])],
            Some(idx(e, e + 1)),
        )
        .unwrap();
        mid.append_rows(&next, &mut budget).unwrap();
        mid.refresh_cached(None, &mut budget).unwrap();
        assert_eq!(mid.height(), e - s + 1);
    }
}
