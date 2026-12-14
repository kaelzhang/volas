//! Continuation, bounded retention, dtype rebinding and replay publication.

#[path = "support/session.rs"]
mod session;

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DType, DataFrame, MemoryBudget, Validity, VolasError};
use volas_directive::live::{
    CachePublication, Checkpoint, ComputedContinuation, History, LiveContinuation, LiveFrame, Reach,
};
use volas_directive::{bind_live_frame, execute, parse, Render};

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

    for row in 8..15 {
        let step = hlc_frame(&all_high[row..row + 1], &all_low[row..row + 1], &all_close[row..row + 1]);
        live.append_rows(&step, &mut budget).unwrap();
        live.refresh_cached(Some("adxr:3"), &mut budget).unwrap();
    }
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
        .set_data_column_in("close", Column::i64(vec![bad, 20, 30, 40, 50, 60]), 0, &mut volas_core::MemoryBudget::host_default())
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

/// `PreparedCache::prepare_in` / `LiveFrame::bounded` must reject `PrecisionLoss`
/// when NA gaps in the retained margin make retained-window restart inexact.
#[test]
fn prepare_in_and_bounded_reject_precision_loss_when_retained_margin_has_na_gaps() {
    let options = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let bad = (1_i64 << 53) + 1;
    let close = Column::i64_from_options([Some(bad), Some(10), None, None, Some(20), Some(30)]);
    let other = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let df = DataFrame::new(vec!["close".into(), "other".into()], vec![close, other], None).unwrap();

    // Independent oracle: full batch execution rejects row 0 via PrecisionLoss.
    let batch_err = execute(&df, &parse("mom:2@close").unwrap(), options).unwrap_err();
    assert!(
        matches!(batch_err, VolasError::PrecisionLoss(_)),
        "expected batch PrecisionLoss, got {batch_err:?}"
    );

    // 1. LiveFrame::install_computed (PreparedCache::prepare_in) must also reject.
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::bounded(df.clone(), 2, &["mom:2@other"], options, &mut budget).unwrap();
    let ast = bind_live_frame(&live, &parse("mom:2@close").unwrap()).unwrap();
    let install_err = live
        .install_computed("mom:2", ast, options, &mut budget)
        .expect_err("install_computed must not swallow PrecisionLoss when retained margin has NA gaps");
    assert!(
        matches!(install_err, VolasError::PrecisionLoss(_)),
        "expected PrecisionLoss, got {install_err:?}"
    );

    // 2. LiveFrame::bounded declaring mom:2@close directly must also reject.
    let Err(bounded_err) = LiveFrame::bounded(df, 2, &["mom:2@close"], options, &mut budget) else {
        panic!("bounded must not swallow PrecisionLoss when retained margin has NA gaps");
    };
    assert!(
        matches!(bounded_err, VolasError::PrecisionLoss(_)),
        "expected PrecisionLoss, got {bounded_err:?}"
    );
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
        let mut live = LiveFrame::bounded(
            close_frame(&all[..3]),
            4,
            &[expr],
            options,
            &mut budget,
        )
        .unwrap();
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

/// Bounded frame refresh after long NA compaction must preserve exact continuation
/// for accumulating, counted, stateful window, observation-tail window, and chained
/// directives, matching the unbounded batch oracle bit-for-bit.
#[test]
fn bounded_frame_refresh_after_long_na_compaction_matches_batch() {
    let options = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let mut all_close: Vec<Option<f64>> = vec![
        Some(10.0),
        Some(22.0),
        Some(15.0),
        Some(30.0),
        Some(18.0),
    ];
    all_close.extend(std::iter::repeat_n(None, 24));
    all_close.extend([Some(25.0), Some(12.0), Some(35.0), Some(28.0), Some(19.0)]);
    let all_high: Vec<Option<f64>> = all_close.iter().map(|v| v.map(|x| x + 2.0)).collect();
    let all_low: Vec<Option<f64>> = all_close.iter().map(|v| v.map(|x| x - 2.0)).collect();

    let full = hlc_frame(&all_high, &all_low, &all_close);
    let directives = [
        "ma:3",
        "sum:3",
        "mom:3",
        "increase:3",
        "hhv:3",
        "llv:3",
        "donchian.lower:3",
        "donchian.upper:3",
        "midpoint:3",
        "median:3+1",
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
            hlc_frame(&all_high[..5], &all_low[..5], &all_close[..5]),
            4,
            &[expr],
            options,
            &mut budget,
        )
        .unwrap();

        for chunk_start in (5..all_close.len()).step_by(3) {
            let chunk_end = (chunk_start + 3).min(all_close.len());
            let chunk = hlc_frame(
                &all_high[chunk_start..chunk_end],
                &all_low[chunk_start..chunk_end],
                &all_close[chunk_start..chunk_end],
            );
            live.append_rows(&chunk, &mut budget).unwrap();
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

/// Recursive cached columns (`ema:3`, `rsi:3`) must refresh cleanly after a data
/// column changes dtype (`int64 -> float64`) on both unbounded and bounded
/// compacted frames, matching the full-history batch oracle bit-for-bit.
#[test]
fn recursive_cached_columns_refresh_after_dtype_change_unbounded_and_bounded() {
    let options = IndicatorOptions::default();

    for expr in ["ema:3", "rsi:3"] {
        let parsed = parse(expr).unwrap();

        // 1. Unbounded frame: int64 -> float64 dtype change on close.
        let i64_vals: Vec<i64> = vec![10, 12, 11, 15, 14, 18, 20, 19];
        let f64_vals: Vec<f64> = i64_vals.iter().map(|&v| v as f64).collect();
        let mut budget = MemoryBudget::host_default();
        let mut unbounded = LiveFrame::new(
            DataFrame::new(vec!["close".into()], vec![Column::i64(i64_vals)], None).unwrap(),
        )
        .unwrap();
        let ast = bind_live_frame(&unbounded, &parsed).unwrap();
        unbounded.install_computed(expr, ast, options, &mut budget).unwrap();
        unbounded
            .set_data_column_in("close", Column::f64(f64_vals.clone()), 0, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        unbounded.refresh_cached(None, &mut budget).unwrap();

        let oracle_unbounded = execute(
            &DataFrame::new(vec!["close".into()], vec![Column::f64(f64_vals)], None).unwrap(),
            &parsed,
            options,
        )
        .unwrap();
        assert_cols_bit_equal(
            unbounded.frame().column(expr).unwrap(),
            &oracle_unbounded,
            &format!("unbounded {expr} after i64->f64"),
        );

        // 2. Bounded compacted frame: append int64 past compaction, then replace
        //    the held close column with float64 (lossless on margin, updated on visible).
        let init_i64: Vec<i64> = (1..=20).map(|i| 10 + (i % 7) * 3).collect();
        let mut bounded = LiveFrame::bounded(
            DataFrame::new(vec!["close".into()], vec![Column::i64(init_i64[..4].to_vec())], None)
                .unwrap(),
            3,
            &[expr],
            options,
            &mut budget,
        )
        .unwrap();
        for &v in &init_i64[4..] {
            let row = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![v])], None).unwrap();
            bounded.append_rows(&row, &mut budget).unwrap();
        }
        bounded.refresh_cached(None, &mut budget).unwrap();
        assert!(bounded.origin() > 0, "{expr}: bounded frame must have compacted");

        let origin = bounded.origin();
        let height = bounded.height();
        let mut new_held: Vec<f64> = init_i64[origin..origin + height]
            .iter()
            .map(|&v| v as f64)
            .collect();
        // Modify the last visible row to ensure recomputation is genuinely exercised.
        *new_held.last_mut().unwrap() += 5.5;
        bounded
            .set_data_column_in("close", Column::f64(new_held.clone()), height - 1, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        bounded.refresh_cached(None, &mut budget).unwrap();

        let mut full_f64: Vec<f64> = init_i64.iter().map(|&v| v as f64).collect();
        *full_f64.last_mut().unwrap() += 5.5;
        let oracle_bounded = execute(
            &DataFrame::new(vec!["close".into()], vec![Column::f64(full_f64)], None).unwrap(),
            &parsed,
            options,
        )
        .unwrap();
        let (vis_start, vis_len) = bounded.logical_range();
        let abs_start = bounded.origin() + vis_start;
        assert_cols_bit_equal(
            &bounded
                .frame()
                .column(expr)
                .unwrap()
                .slice(vis_start, vis_start + vis_len)
                .unwrap(),
            &oracle_bounded.slice(abs_start, abs_start + vis_len).unwrap(),
            &format!("bounded compacted {expr} after i64->f64"),
        );
    }
}

/// `refresh_prefix` (via `stage_prefix_in`) and `try_resume_tail` must enforce
/// a tight caller `MemoryBudget` without bypassing to a host budget.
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

    // Part B: `refresh_prefix` during cold observation on a bounded frame with a
    // failing tail row must honor the caller budget. Choose a budget that admits
    // the 4-row append itself, then verify that with a tight budget `observe_warmup`
    // does not bypass the caller budget to publish the valid prefix, while with an
    // ample budget it publishes the valid prefix `[0..4)`.
    let bad = (1_i64 << 53) + 1;
    let init = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20])],
        None,
    )
    .unwrap();
    let failing = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![30, 40, bad, 50])],
        None,
    )
    .unwrap();

    // Control: ample budget publishes valid prefix up to row 4 (before `bad`).
    let mut control = LiveFrame::bounded(init.clone(), 4, &["ema:3"], options, &mut host).unwrap();
    control.append_rows(&failing, &mut host).unwrap();
    assert!(
        control.computed_first_present("ema:3").is_some(),
        "ample budget must observe and publish the valid prefix before the failing row"
    );

    // Find the minimum cap where `append_rows` succeeds (so `plan_append_in_window`
    // passes and execution reaches `observe_warmup` -> `refresh_prefix`).
    let mut lo = 0_u64;
    let mut hi = 64 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe_budget = MemoryBudget::with_cap(Some(mid));
        let mut probe = LiveFrame::bounded(init.clone(), 4, &["ema:3"], options, &mut host).unwrap();
        if probe.append_rows(&failing, &mut probe_budget).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let mut tight_append = MemoryBudget::with_cap(Some(lo));
    let mut bounded = LiveFrame::bounded(init, 4, &["ema:3"], options, &mut host).unwrap();
    bounded.append_rows(&failing, &mut tight_append).unwrap();
    assert!(
        bounded.computed_first_present("ema:3").is_none(),
        "tight budget that only covers append_rows must prevent refresh_prefix from bypassing to host_default"
    );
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
fn window_stat_interior_slice_continues_after_append() {
    let mut budget = MemoryBudget::host_default();
    let vals: Vec<f64> = (0..2060).map(|i| 100.0 + (i as f64 * 0.07).sin()).collect();
    let idx = |a: usize, b: usize| {
        volas_core::Index::new(
            None,
            volas_core::IndexKind::Int64((a..b).map(|i| i as i64).collect()),
        )
        .unwrap()
    };
    let full_df = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![Column::f64(vals.clone()), Column::f64(vals.clone())],
        Some(idx(0, vals.len())),
    )
    .unwrap();
    let expected = execute(&full_df, &parse("dev:5").unwrap(), IndicatorOptions::default()).unwrap();

    let df = DataFrame::new(
        vec!["open".into(), "close".into()],
        vec![Column::f64(vals[..2053].to_vec()), Column::f64(vals[..2053].to_vec())],
        Some(idx(0, 2053)),
    )
    .unwrap();
    let mut parent = LiveFrame::new(df).unwrap();
    parent.materialize_refresh("dev:5", &mut budget).unwrap();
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
        assert_cols_bit_equal(
            mid.frame().column("dev:5").unwrap(),
            &expected.slice(s, e + 1).unwrap(),
            &format!("dev:5 interior slice [{s}..{e}] + 1"),
        );
    }
}

fn rebind_checkpoint(
    live: &LiveFrame,
    key: std::sync::Arc<str>,
    point: Checkpoint,
) -> Checkpoint {
    let b = point.binding();
    let bound = live
        .checkpoint_binding(key, b.options, b.history_start, b.covered.end)
        .unwrap();
    match point.state {
        Some(words) => Checkpoint::with_state_in(bound, words, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        None => Checkpoint::with_raw_in(bound, point.raw, &mut volas_core::MemoryBudget::host_default()).unwrap(),
    }
}

fn cached_replay_frame() -> (LiveFrame, volas_directive::types::Ast) {
    const NAME: &str = "ema:3";
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=8).map(f64::from).collect())],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let parsed = parse(NAME).unwrap();
    let node = bind_live_frame(&live, &parsed).unwrap();
    let options = IndicatorOptions::default();
    let (_, state, before, anchors) =
        session::execute_for_live_cache(live.frame(), &node, options).unwrap();
    let binding_key = volas_directive::exec::checkpoint_key(&node, |name| {
        live.frame().column(name).ok().map(Column::dtype)
    })
    .unwrap();
    let point = rebind_checkpoint(
        &live,
        binding_key.clone(),
        session::capture(live.frame(), &node, 3, options)
            .unwrap()
            .unwrap(),
    );
    let pending = rebind_checkpoint(
        &live,
        binding_key.clone(),
        session::capture(live.frame(), &node, 2, options)
            .unwrap()
            .unwrap(),
    );
    let source_binding = Some(
        live.checkpoint_binding(
            binding_key.clone(),
            options,
            live.origin(),
            live.origin() + live.frame().height(),
        )
        .unwrap(),
    );
    live.publish_computed_in(
        NAME,
        CachePublication::Install {
            values: Column::f64(vec![-10.0; 8]),
            directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [state, before],
            anchors,
            options,
            binding_key,
            source_binding,
        },
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    live.set_computed_checkpoint(NAME, Ok(point), &mut volas_core::MemoryBudget::host_default()).unwrap();
    live.set_computed_pending(NAME, Some(pending), &mut volas_core::MemoryBudget::host_default()).unwrap();
    (live, node)
}

#[test]
fn declined_replay_publication_returns_memory_error_and_leaves_frame_unchanged() {
    const NAME: &str = "ema:3";
    let (mut live, node) = cached_replay_frame();
    let before = live.continuation().unwrap();
    let values = live.frame().column(NAME).unwrap().clone();
    let mut budget = MemoryBudget::with_cap(Some(0));
    let error = live
        .replay_cached(NAME, &node, (3, 8, 0), Some(4), &mut budget)
        .unwrap_err();
    assert!(matches!(error, VolasError::Memory(_)), "got {error:?}");
    assert_eq!(budget.committed(), 0);
    assert_eq!(live.continuation().unwrap(), before);
    assert_eq!(*live.frame().column(NAME).unwrap(), values);
    assert!(live.has_computed_pending(NAME, 1));
    assert!(!live.has_computed_pending(NAME, 4));
}

#[test]
fn declined_replay_cannot_publish_anchors_from_its_lead() {
    const NAME: &str = "ema:3";
    let mut inner =
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 8])], None).unwrap();
    let temp_live = LiveFrame::new(inner.clone()).unwrap();
    let node = bind_live_frame(&temp_live, &parse(NAME).unwrap()).unwrap();
    inner.set_column(NAME, Column::f64(vec![-10.0; 8])).unwrap();
    let source = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 608])], None).unwrap(),
    )
    .unwrap();
    let source_history = source.continuation().unwrap().source_history;
    let binding_key = volas_directive::exec::checkpoint_key(&node, |name| {
        source.frame().column(name).ok().map(Column::dtype)
    })
    .unwrap();
    let continuation = LiveContinuation {
        origin: 600,
        stale_by_write: true,
        lead_rows: 600,
        source_history,
        lead: vec![("close".into(), Column::f64(vec![1.0; 600]))],
        computed: vec![ComputedContinuation {
            name: NAME.into(),
            options: IndicatorOptions::default(),
            binding_key,
            valid_rows: 0,
            since: 0,
            first_present: None,
            state: None,
            state_before_last: None,
            checkpoint: None,
            lost: None,
        }],
    };
    let bind = |_: &str| -> volas_core::Result<(volas_directive::types::Ast, Reach)> {
        Ok((
            node.clone(),
            Reach {
                lookback: 2,
                resume: 0,
                continuation: 2,
                history: History::Recursive,
            },
        ))
    };
    let mut live = LiveFrame::new(inner)
        .unwrap()
        .with_continuation(continuation, bind, |_, _| true)
        .unwrap();
    let before = live.continuation().unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    let error = live
        .replay_cached(NAME, &node, (0, 8, 0), Some(603), &mut budget)
        .unwrap_err();
    assert!(matches!(error, VolasError::Memory(_)), "got {error:?}");
    assert!(error.to_string().contains("checkpoint replay publication"));
    assert_eq!(live.continuation().unwrap(), before);
    assert!(live.computed_anchors_ref(NAME).unwrap().nearest(599).is_none());
    assert!(!live.has_computed_pending(NAME, 603));
    assert_eq!(live.frame().column(NAME).unwrap().as_f64().unwrap(), &[-10.0; 8]);

    live.replay_cached(NAME, &node, (0, 8, 0), Some(603), &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(live.frame().column(NAME).unwrap().as_f64().unwrap(), &[1.0; 8]);
    assert_eq!(live.computed_anchors_ref(NAME).unwrap().nearest(599).unwrap().at, 511);
    assert!(live.has_computed_pending(NAME, 603));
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
fn hot_single_row_refresh_fits_a_tracked_near_capacity_frame() {
    let options = IndicatorOptions::default();
    let expression = "ema:5 + 1";
    let data = close_frame(&(0..4097).map(|row| Some(f64::from(50 + row % 31))).collect::<Vec<_>>());
    let node = parse(expression).unwrap();
    let expected = execute(&data, &node, options).unwrap();
    let mut setup = MemoryBudget::host_default();
    let mut seed = LiveFrame::new(data.slice_data(0, 4096).unwrap()).unwrap();
    seed.install_computed(expression, (*node).clone(), options, &mut setup).unwrap();
    seed.append_rows(&data.slice_data(4096, 4097).unwrap(), &mut setup).unwrap();
    let retained = seed.retained_bytes();
    let cap = u64::try_from(retained + 32 * 1024).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let mut tracked = seed.try_clone(&mut budget).unwrap();
    drop(seed);
    tracked.refresh_cached(Some(expression), &mut budget).unwrap();
    assert_cols_bit_equal(tracked.frame().column(expression).unwrap(), &expected, expression);
    assert_eq!(budget.committed(), tracked.retained_bytes());
    drop(tracked);
    assert_eq!(budget.committed(), 0);
}
