//! Host-memory admission for anchor and state-word capture across batch recursive
//! kernels, unseeded warm-up anchors, one-pass fallback, chains, explicit prefix
//! anchors, and anchor replay.

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use volas_core::{Checkpoint, Column, DataFrame, VolasError};
use volas_directive::exec::{
    execute, execute_for_cache, execute_with_states_and_anchors, initial_state,
};
use volas_directive::{checkpoint_at, parse};

const RSS_LIMIT_BYTES: u64 = 384 * 1024 * 1024;

fn zero_col_frame(height: usize) -> DataFrame {
    DataFrame::from_columns(Vec::new(), Vec::new(), height).unwrap()
}

fn child_rss_bytes(pid: u32) -> u64 {
    Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .map_or(0, |kb| kb.saturating_mul(1024))
}

fn run_in_subprocess(child_test: &str) {
    let exe = std::env::current_exe().expect("test binary path");
    let mut child = Command::new(exe)
        .args(["--exact", child_test, "--nocapture"])
        .env("VOLAS_ANCHOR_ADMISSION_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child test");
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut killed_reason = None;
    loop {
        if child.try_wait().expect("poll child").is_some() {
            break;
        }
        let rss = child_rss_bytes(child.id());
        if rss > RSS_LIMIT_BYTES {
            let _ = child.kill();
            killed_reason = Some(format!("exceeded RSS ceiling ({rss} > {RSS_LIMIT_BYTES} bytes)"));
            break;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            killed_reason = Some("timed out".to_string());
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().expect("collect child output");
    if let Some(reason) = killed_reason {
        panic!(
            "child {child_test} killed: {reason}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
    assert!(
        output.status.success(),
        "child {child_test} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn assert_memory_error<T>(result: volas_core::Result<T>, context: &str) {
    match result {
        Err(VolasError::Memory(message)) => {
            assert!(
                message.contains("cannot reserve") && message.contains("physical memory"),
                "{context}: unexpected memory error message: {message}"
            );
        }
        Err(other) => panic!("{context}: expected VolasError::Memory, got {other:?}"),
        Ok(_) => panic!("{context}: expected VolasError::Memory, got Ok"),
    }
}

fn t3_over_host_period(rows: usize) -> usize {
    let marks = (rows / volas_core::dataframe::ANCHOR_SPACING).max(1) as u128;
    let host = u128::from(volas_core::host_memory());
    let needed = usize::try_from(host / (48 * marks) + 50_000).unwrap();
    needed.max(410_000)
}

fn ema_stage_over_host_period(rows: usize) -> usize {
    let marks = (rows / volas_core::dataframe::ANCHOR_SPACING).max(1) as u128;
    let host = u128::from(volas_core::host_memory());
    let needed = usize::try_from(host / (8 * marks) + 100_000).unwrap();
    needed.max(2_400_000)
}

fn smi_over_host_period(rows: usize) -> usize {
    let marks = (rows / volas_core::dataframe::ANCHOR_SPACING).max(1) as u128;
    let host = u128::from(volas_core::host_memory());
    let needed = usize::try_from(host / (32 * marks) + 50_000).unwrap();
    needed.max(700_000)
}

fn unseeded_period_for_slots(slots: u128, lookback_mul: u128, min_period: usize) -> usize {
    // Sum of unseeded anchor words over 0..lookback_mul*P at spacing 512 is
    // ~ slots * (lookback_mul * P)^2 / 512 words = 8 * slots * (lookback_mul * P)^2 / 512 bytes.
    let host = u128::from(volas_core::host_memory());
    let num = host.saturating_mul(64) / (slots * lookback_mul * lookback_mul);
    let root = (num as f64).sqrt().ceil() as usize;
    root.saturating_add(50_000).max(min_period)
}

#[test]
fn batch_wide_kernel_anchors_refuse_before_capture_allocation() {
    if std::env::var_os("VOLAS_ANCHOR_ADMISSION_CHILD").is_none() {
        run_in_subprocess("batch_wide_kernel_anchors_refuse_before_capture_allocation");
        return;
    }
    let rows_5m = 5_000_000;
    let t3_p = t3_over_host_period(rows_5m);
    let ema_p = ema_stage_over_host_period(rows_5m);
    let df_5m = zero_col_frame(rows_5m);
    let exprs_5m = [
        format!("apo:2,{t3_p},8@(1)"),
        format!("ppo:2,{t3_p},8@(1)"),
        format!("macdext:2,1,{t3_p},8@(1)"),
        format!("apo:2,{ema_p},1@(1)"),
        format!("stochrsi.k:2,{ema_p}@(1)"),
        format!("stoch.k:2,{t3_p},8,2,0@(1),(1),(1)"),
    ];
    for expr in &exprs_5m {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&df_5m, &node), expr);
        assert_memory_error(execute_with_states_and_anchors(&df_5m, &node), expr);
    }

    let rows_3m = 3_000_000;
    let smi_p = smi_over_host_period(rows_3m);
    let df_3m = zero_col_frame(rows_3m);
    let smi = format!("stoch_momentum:1,{smi_p}@(1),(1),(1)");
    let smi_node = parse(&smi).unwrap();
    assert_memory_error(execute_for_cache(&df_3m, &smi_node), &smi);
    assert_memory_error(execute_with_states_and_anchors(&df_3m, &smi_node), &smi);
}

#[test]
fn unseeded_warmup_anchors_batch_and_nan_stalled_refuse_before_capture() {
    if std::env::var_os("VOLAS_ANCHOR_ADMISSION_CHILD").is_none() {
        run_in_subprocess("unseeded_warmup_anchors_batch_and_nan_stalled_refuse_before_capture");
        return;
    }
    // Clean recursive warm-up: unseeded anchor tails grow quadratically past host RAM.
    let ema_p = unseeded_period_for_slots(1, 1, 3_000_000);
    let df = zero_col_frame(2 * ema_p + 5);
    let expr = format!("ema:{ema_p}@(1)");
    let node = parse(&expr).unwrap();
    assert_memory_error(execute_for_cache(&df, &node), &expr);
    assert_memory_error(execute_with_states_and_anchors(&df, &node), &expr);

    // Missing-row stall: a moderate period stalled just before seeding by a long NaN run
    // forces every subsequent mark to stay unseeded at full warm-up width.
    let host = u128::from(volas_core::host_memory());
    let stall_rows: usize = 10_000_000;
    let stall_marks = (stall_rows / volas_core::dataframe::ANCHOR_SPACING) as u128;
    let stall_period = usize::try_from(host / (16 * stall_marks) + 100_000)
        .unwrap()
        .max(1_000_000)
        .min(stall_rows / 4);
    let mut close = vec![f64::NAN; stall_rows];
    for slot in &mut close[..stall_period - 1] {
        *slot = 100.0;
    }
    for slot in &mut close[stall_rows - 16..] {
        *slot = 101.0;
    }
    let stalled = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
    let stall_expr = format!("ema:{stall_period}");
    let stall_node = parse(&stall_expr).unwrap();
    assert_memory_error(execute_for_cache(&stalled, &stall_node), &stall_expr);
}

#[test]
fn one_pass_fallback_unseeded_anchors_refuse_before_capture() {
    if std::env::var_os("VOLAS_ANCHOR_ADMISSION_CHILD").is_none() {
        run_in_subprocess("one_pass_fallback_unseeded_anchors_refuse_before_capture");
        return;
    }
    // `adx` uses the one-pass fallback (3 input slots, lookback = 2*P - 1).
    let adx_p = unseeded_period_for_slots(3, 2, 1_000_000);
    let df = zero_col_frame(4 * adx_p + 5);
    let expr = format!("adx:{adx_p}@(1),(1),(1)");
    let node = parse(&expr).unwrap();
    assert_memory_error(execute_for_cache(&df, &node), &expr);
    assert_memory_error(execute_with_states_and_anchors(&df, &node), &expr);
}

#[test]
fn chained_anchor_rings_and_explicit_mavp_anchors_refuse_before_capture() {
    if std::env::var_os("VOLAS_ANCHOR_ADMISSION_CHILD").is_none() {
        run_in_subprocess("chained_anchor_rings_and_explicit_mavp_anchors_refuse_before_capture");
        return;
    }
    // Chained directive: output ring per mark is end.min(warm_span), overflowing host RAM
    // across 512-spaced anchors even though each node's own seeded state is tiny.
    let rows_5m = 5_000_000;
    let host = u128::from(volas_core::host_memory());
    let marks_5m = (rows_5m / volas_core::dataframe::ANCHOR_SPACING) as u128;
    let chain_p = usize::try_from(host / (16 * marks_5m) + 100_000)
        .unwrap()
        .max(1_000_000);
    let df_5m = zero_col_frame(rows_5m);
    let chain_expr = format!("ema:{chain_p}@(1) + 1");
    let chain_node = parse(&chain_expr).unwrap();
    assert_memory_error(execute_for_cache(&df_5m, &chain_node), &chain_expr);
    assert_memory_error(execute_with_states_and_anchors(&df_5m, &chain_node), &chain_expr);

    // Explicit anchor capture for recursive `mavp` seals the full period bank at every mark.
    let mavp_rows = 10_000_000;
    let df_10m = zero_col_frame(mavp_rows);
    let mavp_expr = "mavp:2,100000,8@(1),(2)";
    let mavp_node = parse(mavp_expr).unwrap();
    assert_memory_error(execute_with_states_and_anchors(&df_10m, &mavp_node), mavp_expr);
}

#[test]
fn raw_warmup_and_lazy_checkpoint_anchor_replay_refuse_over_memory_anchors() {
    if std::env::var_os("VOLAS_ANCHOR_ADMISSION_CHILD").is_none() {
        run_in_subprocess("raw_warmup_and_lazy_checkpoint_anchor_replay_refuse_over_memory_anchors");
        return;
    }
    let rows = 5_000_000;
    let t3_p = t3_over_host_period(rows);
    let expr = format!("apo:2,{t3_p},8@(1)");
    let node = parse(&expr).unwrap();
    let reach = volas_directive::lookback::reach(&node);

    // Raw warm-up checkpoint covering 10 rows followed by a 5M-row tail triggers
    // `replay_raw_anchors` with 9,765 wide T3 anchor marks.
    let mut tail = zero_col_frame(rows - 10).with_origin(10).unwrap();
    tail.set_computed_column(
        &expr,
        Column::f64(vec![f64::NAN; rows - 10]),
        Arc::new((*node).clone()),
        reach,
    )
    .unwrap();
    let mut carried = tail.continuation().unwrap();
    carried.computed[0].since = 0;
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw(9, 10, Vec::new()));
    let base = DataFrame::new(tail.names().to_vec(), tail.columns().to_vec(), None).unwrap();
    let raw_frame = base
        .with_continuation(
            carried,
            |_| Ok((Arc::new((*node).clone()), reach)),
            |_, _| true,
        )
        .unwrap();
    assert_memory_error(
        checkpoint_at(&raw_frame, &expr, rows - 2),
        "raw warm-up anchor replay with wide T3 anchors",
    );

    // Unanchored frame starting at row 0 triggers `Replayed::at`'s periodic anchor loop.
    let mut unanchored = zero_col_frame(rows);
    unanchored
        .set_computed_column(
            &expr,
            Column::f64(vec![f64::NAN; rows]),
            Arc::new((*node).clone()),
            reach,
        )
        .unwrap();
    assert_memory_error(
        checkpoint_at(&unanchored, &expr, rows - 2),
        "lazy periodic anchor replay with wide T3 anchors",
    );
}

#[test]
fn small_recursive_anchors_and_non_anchored_exec_stay_exact() {
    let n = 1600;
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.13).sin() * 5.0).collect();
    let high: Vec<f64> = close.iter().map(|&c| c + 1.5).collect();
    let low: Vec<f64> = close.iter().map(|&c| c - 1.5).collect();
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(high), Column::f64(low), Column::f64(close)],
        None,
    )
    .unwrap();
    for expr in [
        "ema:600",
        "adx:300",
        "apo:2,100,8",
        "stochrsi.k:2,600",
        "stoch_momentum:2,100",
        "ema:600 + 1",
    ] {
        let node = parse(expr).unwrap();
        let plain = execute(&df, &node).unwrap().to_f64_vec().unwrap();
        let (cached, after, before, anchors) = execute_for_cache(&df, &node).unwrap();
        let got = cached.to_f64_vec().unwrap();
        assert!(
            got.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
            "{expr}: cached values must match plain execute"
        );
        assert_eq!(
            anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(),
            vec![511, 1023, 1535],
            "{expr}: anchors must preserve the 512-row grid"
        );
        let bits = |words: &[f64]| words.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
        for cp in &anchors {
            assert_eq!(
                cp.state.as_deref().map(bits),
                initial_state(&df, &node, cp.at + 1).as_deref().map(bits),
                "{expr}: anchor at {} must match initial_state",
                cp.at
            );
        }
        assert_eq!(after.as_deref().map(bits), initial_state(&df, &node, n).as_deref().map(bits), "{expr}: after state");
        assert_eq!(before.as_deref().map(bits), initial_state(&df, &node, n - 1).as_deref().map(bits), "{expr}: before state");
    }
}
