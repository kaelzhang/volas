//! Host-memory admission for anchor and state-word capture across batch recursive
//! kernels, unseeded warm-up anchors, one-pass fallback, chains, explicit prefix
//! anchors, and anchor replay.

use crate::checkpoint_fixtures as checkpoints;

use crate::session_fixtures as session;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::exec::{
    execute,
};
use session::execute_for_cache;
use session::capture;
use volas_directive::live::{CachePublication, Checkpoint, LiveFrame, StateBuffer, ANCHOR_SPACING};
use volas_directive::parse;

fn state_words(df: &DataFrame, node: &volas_directive::Ast, end: usize) -> Option<Vec<f64>> {
    capture(df, node, end, Default::default())
        .unwrap()
        .and_then(|cp| cp.state.map(|s| s.to_vec()))
}

const RSS_LIMIT_BYTES: u64 = 384 * 1024 * 1024;

fn zero_col_frame(height: usize) -> DataFrame {
    DataFrame::from_columns(Vec::new(), Vec::new(), height).unwrap()
}

#[test]
fn cached_ema_does_not_store_a_snapshot_before_its_seed() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // The first 512-row boundary is one row before the EMA can seed.
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0; 1028])],
            None,
        )
        .unwrap();
        let ema = parse("ema:513").unwrap();
        let (_, _, _, anchors) = execute_for_cache(&df, &ema, Default::default()).unwrap();
        assert_eq!(
            anchors.iter().map(|point| point.at).collect::<Vec<_>>(),
            [1023]
        );
    });
}

#[test]
fn resident_smoothing_captures_only_the_requested_endpoint() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use volas_directive::resume_cache_in;

        let df = LiveFrame::new(
            DataFrame::new(
                vec!["close".into()],
                vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0])],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let node = parse("ema:3").unwrap();
        let state = |end| state_words(df.frame(), &node, end).unwrap();
        let base = StateBuffer::try_from_in(&state(3), &mut MemoryBudget::host_default()).unwrap();
        for mark in [4, 6] {
            let result = resume_cache_in(
                &df,
                &node,
                &base,
                3..6,
                0,
                Some(mark),
                Default::default(),
                base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .unwrap();
            assert_eq!(result.output.as_f64().unwrap(), &[6.0, 8.0, 10.0]);
            assert_eq!(
                StateBuffer::resident_bytes([Some(&result.final_state), Some(&result.before_last)]),
                result.final_state.allocated_bytes(),
                "the previous state is a projection of the same live session",
            );
            assert_eq!(
                result
                    .before_last
                    .snapshot(0, &mut volas_core::MemoryBudget::host_default())
                    .unwrap()
                    .as_ref(),
                state(5).as_slice()
            );
            assert_eq!(
                result
                    .final_state
                    .snapshot(0, &mut volas_core::MemoryBudget::host_default())
                    .unwrap()
                    .as_ref(),
                state(6).as_slice()
            );
            assert_eq!(result.marked.unwrap(), state(mark));
        }
    });
}

/// A frame caching `name` over closes 2, 4, 6 with the close 8 appended after it.
fn cached_after_append(name: &str) -> LiveFrame {
    let frame = |closes: Vec<f64>| {
        DataFrame::new(vec!["close".into()], vec![Column::f64(closes)], None).unwrap()
    };
    let mut df = LiveFrame::new(frame(vec![2.0, 4.0, 6.0])).unwrap();
    let node = volas_directive::bind_frame(
        &parse(name).unwrap(),
        &|column| df.frame().has_column(column),
    )
    .unwrap();
    let (values, state, before, _) =
        session::execute_for_live_cache(df.frame(), &node, Default::default())
            .unwrap();
    let proof = checkpoints::binding(&df, &node, 0, df.height());
    df.publish_computed_in(
        name,
        CachePublication::Install {
            values,
            directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [state, before],
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: proof.key.clone(),
            source_binding: Some(proof),
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    df.append_rows(&frame(vec![8.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    df
}

#[test]
fn resident_smoothing_refuses_foreign_binding_and_checkpoint_position() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use crate::owner_cases::advance_cached_session;
        use volas_directive::{resume_cache_in, exec::uses_resume_cache};

        let ema = parse("ema:3").unwrap();
        let smma = parse("smma:3").unwrap();
        let rsi = parse("rsi:2").unwrap();
        let other = parse("close + 1").unwrap();
        assert!(!uses_resume_cache(&other, Default::default()));
        let mut df = cached_after_append("ema:3");
        // Debug text compares NaN words by their spelling.
        let continuation = format!("{:?}", df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap());
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &ema, (4, 0)).unwrap(),
            None
        );
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &smma, (3, 0)).unwrap(),
            None
        );
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &other, (3, 0)).unwrap(),
            None
        );
        assert_eq!(format!("{:?}", df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap()), continuation);
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &ema, (3, 0)).unwrap(),
            Some(6.0)
        );
        assert!(!df.has_stale_computed());
        let base =
            StateBuffer::try_from_in(&state_words(&df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), &ema, 3).unwrap(), &mut MemoryBudget::host_default()).unwrap();
        assert!(
            resume_cache_in(&df, &other, &base, 3..4, 0, None, Default::default(), base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
                .unwrap()
                .is_none()
        );
        assert!(
            resume_cache_in(&df, &rsi, &base, 3..4, 0, None, Default::default(), base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
                .unwrap()
                .is_none()
        );
        assert!(
            resume_cache_in(&df, &ema, &base, 3..3, 0, None, Default::default(), base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
                .unwrap()
                .is_none()
        );
        assert!(
            resume_cache_in(&df, &ema, &base, 3..4, 0, Some(3), Default::default(), base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
                .unwrap()
                .is_none()
        );
    });
}

#[test]
fn a_resident_step_reuses_its_staged_slot() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use crate::owner_cases::advance_cached_session;

        // EMA(3) seeds at the mean 4 of 2, 4, 6; with weight 1/2 the price 8
        // moves it to 6. An identical bar preserves the source proof. A changed
        // bar uses the session's last-row record and the original seed.
        let ema = parse("ema:3").unwrap();
        let mut df = cached_after_append("ema:3");
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &ema, (3, 0)).unwrap(),
            Some(6.0)
        );
        let proof = df.computed_state_binding("ema:3", false).unwrap().clone();
        let replacement =
            DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap();
        df.append_folded(&replacement, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &ema, (3, 0)).unwrap(),
            None
        );
        assert_eq!(df.frame().column("ema:3").unwrap().get_f64(3), 6.0);
        assert_eq!(df.computed_state_binding("ema:3", false), Some(&proof));

        let replacement =
            DataFrame::new(vec!["close".into()], vec![Column::f64(vec![10.0])], None).unwrap();
        df.append_folded(&replacement, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(
            advance_cached_session(&mut df, None, "ema:3", &ema, (3, 0)).unwrap(),
            Some(7.0)
        );
        assert_eq!(df.frame().column("ema:3").unwrap().get_f64(3), 7.0);
    });
}

#[test]
fn a_resident_block_passes_a_missing_close_without_advancing() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        use volas_directive::resume_cache_in;

        // From the seed 4 of 2, 4, 6: the close 8 moves EMA(3) to 6, the missing
        // close leaves it there and yields NA, and the close 12 moves it to 9.
        let valid =
            volas_core::Validity::from_valid_iter(6, [true, true, true, true, false, true]).unwrap();
        let df = LiveFrame::new(
            DataFrame::new(
                vec!["close".into()],
                vec![Column::f64_with(vec![2.0, 4.0, 6.0, 8.0, 0.0, 12.0], valid).unwrap()],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let ema = parse("ema:3").unwrap();
        let base =
            StateBuffer::try_from_in(&state_words(&df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), &ema, 3).unwrap(), &mut MemoryBudget::host_default()).unwrap();
        let result = resume_cache_in(&df, &ema, &base, 3..6, 0, None, Default::default(), base.allocated_bytes(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .unwrap();
        let values = result.output.as_f64().unwrap();
        assert_eq!(values[0], 6.0);
        assert!(!result.output.is_valid(1));
        assert_eq!(values[2], 9.0);
    });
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

fn run_in_subprocess(child_test: &str, case: usize) {
    let exe = std::env::current_exe().expect("test binary path");
    let mut child = Command::new(exe)
        .args(["--exact", &format!("{}::{child_test}", module_path!().split_once("::").unwrap().1), "--nocapture"])
        .env("VOLAS_ANCHOR_ADMISSION_CHILD", case.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child test");
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut killed_reason = None;
    let mut peak = 0;
    loop {
        if child.try_wait().expect("poll child").is_some() {
            break;
        }
        let rss = child_rss_bytes(child.id());
        peak = peak.max(rss);
        if rss > RSS_LIMIT_BYTES {
            let _ = child.kill();
            killed_reason = Some(format!(
                "exceeded RSS ceiling ({rss} > {RSS_LIMIT_BYTES} bytes)"
            ));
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
            "child {child_test}[{case}] killed: {reason}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
    assert!(
        output.status.success(),
        "child {child_test}[{case}] failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    println!("{child_test}[{case}] sampled peak RSS={peak} bytes");
}

fn child_case(name: &str, cases: usize) -> Option<usize> {
    if let Ok(case) = std::env::var("VOLAS_ANCHOR_ADMISSION_CHILD") {
        return Some(case.parse().unwrap());
    }
    for case in 0..cases {
        run_in_subprocess(name, case);
    }
    None
}

fn assert_same_values(actual: &Column, expected: &Column, context: &str) {
    let actual = actual.as_f64().unwrap();
    let expected = expected.as_f64().unwrap();
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{context}: row {row}");
    }
}

fn check_cache(df: &DataFrame, expr: &str, explicit: bool) {
    let node = parse(expr).unwrap();
    let result = if explicit {
        crate::owner_cases::PeriodicCapture::new(df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default())
    } else {
        execute_for_cache(df, &node, Default::default())
    };
    match result {
        Err(VolasError::Memory(message)) => assert!(
            message.contains("cannot reserve") && message.contains("physical memory"),
            "{expr}: unexpected memory error: {message}"
        ),
        Err(other) => panic!("{expr}: {other:?}"),
        Ok((actual, after, before, anchors)) => {
            drop((after, before, anchors));
            assert_same_values(
                &actual,
                &execute(df, &node, Default::default()).unwrap(),
                expr,
            );
        }
    }
}

fn t3_over_host_period(rows: usize) -> usize {
    let marks = (rows / ANCHOR_SPACING).max(1) as u128;
    let host = u128::from(volas_core::host_memory());
    let needed = usize::try_from(host / (48 * marks) + 50_000).unwrap();
    needed.max(410_000)
}

fn ema_stage_over_host_period(rows: usize) -> usize {
    let marks = (rows / ANCHOR_SPACING).max(1) as u128;
    let host = u128::from(volas_core::host_memory());
    let needed = usize::try_from(host / (8 * marks) + 100_000).unwrap();
    needed.max(2_400_000)
}

fn smi_over_host_period(rows: usize) -> usize {
    let marks = (rows / ANCHOR_SPACING).max(1) as u128;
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
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let Some(case) = child_case(
            "batch_wide_kernel_anchors_refuse_before_capture_allocation",
            14,
        ) else {
            return;
        };
        let rows_5m = 5_000_000;
        let t3_p = t3_over_host_period(rows_5m);
        let ema_p = ema_stage_over_host_period(rows_5m);
        let rows_3m = 3_000_000;
        let smi_p = smi_over_host_period(rows_3m);
        let exprs = [
            (rows_5m, format!("apo:2,{t3_p},8@(1)")),
            (rows_5m, format!("ppo:2,{t3_p},8@(1)")),
            (rows_5m, format!("macdext:2,1,{t3_p},8@(1)")),
            (rows_5m, format!("apo:2,{ema_p},1@(1)")),
            (rows_5m, format!("stochrsi.k:2,{ema_p}@(1)")),
            (rows_5m, format!("stoch.k:2,{t3_p},8,2,0@(1),(1),(1)")),
            (rows_3m, format!("stoch_momentum:1,{smi_p}@(1),(1),(1)")),
        ];
        let (rows, expr) = &exprs[case / 2];
        check_cache(&zero_col_frame(*rows), expr, case % 2 == 1);
    });
}

#[test]
fn unseeded_warmup_anchors_batch_and_nan_stalled_refuse_before_capture() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let Some(case) = child_case(
            "unseeded_warmup_anchors_batch_and_nan_stalled_refuse_before_capture",
            3,
        ) else {
            return;
        };
        if case < 2 {
            let ema_p = unseeded_period_for_slots(1, 1, 3_000_000);
            let df = zero_col_frame(2 * ema_p + 5);
            check_cache(&df, &format!("ema:{ema_p}@(1)"), case == 1);
            return;
        }

        // Missing rows stall the seed until the final sixteen bars.
        let host = u128::from(volas_core::host_memory());
        let stall_rows: usize = 10_000_000;
        let stall_marks = (stall_rows / ANCHOR_SPACING) as u128;
        let stall_period = usize::try_from(host / (16 * stall_marks) + 100_000)
            .unwrap()
            .max(1_000_000)
            .min(stall_rows / 4);
        let mut close = vec![f64::NAN; stall_rows];
        close[..stall_period - 1].fill(100.0);
        close[stall_rows - 16..].fill(101.0);
        let stalled = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
        check_cache(&stalled, &format!("ema:{stall_period}"), false);
    });
}

#[test]
fn one_pass_fallback_unseeded_anchors_refuse_before_capture() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let Some(case) = child_case(
            "one_pass_fallback_unseeded_anchors_refuse_before_capture",
            2,
        ) else {
            return;
        };
        let adx_p = unseeded_period_for_slots(3, 2, 1_000_000);
        let df = zero_col_frame(4 * adx_p + 5);
        check_cache(&df, &format!("adx:{adx_p}@(1),(1),(1)"), case == 1);
    });
}

#[test]
fn chained_anchor_rings_and_explicit_mavp_anchors_refuse_before_capture() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let Some(case) = child_case(
            "chained_anchor_rings_and_explicit_mavp_anchors_refuse_before_capture",
            3,
        ) else {
            return;
        };
        if case < 2 {
            let rows_5m = 5_000_000;
            let host = u128::from(volas_core::host_memory());
            let marks_5m = (rows_5m / ANCHOR_SPACING) as u128;
            let chain_p = usize::try_from(host / (16 * marks_5m) + 100_000)
                .unwrap()
                .max(1_000_000);
            check_cache(
                &zero_col_frame(rows_5m),
                &format!("ema:{chain_p}@(1) + 1"),
                case == 1,
            );
            return;
        }

        // Only period 2 is selected. The explicit capture fits the watchdog
        // budget, while a cap below the output alone still refuses before capture.
        let rows = 10_000_000;
        let df = zero_col_frame(rows);
        let node = parse("mavp:2,100000,8@(1),(2)").unwrap();
        let output_floor = (rows * size_of::<f64>()) as u64;
        let mut budget = volas_core::MemoryBudget::with_cap(Some(output_floor - 1));
        let result = crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut budget);
        assert!(matches!(result, Err(VolasError::Memory(message))
            if message.contains("cannot reserve") && message.contains("memory budget")));
        assert_eq!(budget.committed(), 0);

        let mut budget = volas_core::MemoryBudget::with_cap(Some(RSS_LIMIT_BYTES));
        let (values, after, before, _) =
            crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut budget).unwrap();
        assert_eq!(values.len(), rows);
        assert!(!values.is_valid(6 * (100_000 - 1) - 1));
        assert!(values.is_valid(rows - 1));
        assert!((values.get_f64(rows - 1) - 1.0).abs() < 1e-12);
        assert!(after.is_some() && before.is_some());
    });
}

#[test]
fn raw_warmup_and_lazy_checkpoint_anchor_replay_refuse_over_memory_anchors() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let Some(case) = child_case(
            "raw_warmup_and_lazy_checkpoint_anchor_replay_refuse_over_memory_anchors",
            2,
        ) else {
            return;
        };
        let rows = 5_000_000;
        let t3_p = t3_over_host_period(rows);
        let expr = format!("apo:2,{t3_p},8@(1)");
        let node = parse(&expr).unwrap();
        let reach = volas_directive::lookback::reach(&node);

        // Both an unanchored frame and a frame with a short raw warm-up checkpoint
        // need to replay from the history's start.
        let full = LiveFrame::new(zero_col_frame(rows)).unwrap();
        let point_binding = checkpoints::binding(&full, &node, 0, 10);
        let mut frame = checkpoints::retained(&full, case * 10);
        let height = frame.height();
        checkpoints::install_words(
            &mut frame,
            &expr,
            &node,
            Column::f64(vec![f64::NAN; height]),
            [None, None],
            Vec::new(),
        );
        if case == 1 {
            let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
            carried.computed[0].since = 0;
            carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
            carried.computed[0].checkpoint =
                Some(Checkpoint::with_raw_in(point_binding, Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());
            let base = LiveFrame::new(
                DataFrame::new(
                    frame.frame().names().to_vec(),
                    frame.frame().columns().to_vec(),
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            frame = base
                .with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
                .unwrap();
        }
        let last = rows - 1 - frame.origin();
        match frame.slice_rows(last, last + 1, &mut volas_core::MemoryBudget::host_default()) {
            Err(VolasError::Memory(message)) => assert!(
                message.contains("cannot reserve") && message.contains("physical memory"),
                "{expr}: {message}"
            ),
            Ok(tail) => {
                let checkpoint = tail.computed_checkpoint(&expr).expect("the retained boundary");
                assert_eq!(checkpoint.at, rows - 2);
                let standalone = Checkpoint::with_state_in(
                    checkpoints::standalone_binding(full.frame(), &node, 0, checkpoint.at + 1),
                    checkpoint.state.clone().unwrap(), &mut volas_core::MemoryBudget::host_default())
                .unwrap();
                let (actual, _) = crate::owner_cases::CarriedReplay::new(full.frame(), &node, &standalone).through(full.height(), 0, &mut volas_core::MemoryBudget::host_default())
                    .unwrap()
                    .unwrap();
                let expected = execute(&zero_col_frame(rows), &node, Default::default())
                    .unwrap()
                    .slice(rows - 1, rows)
                    .unwrap();
                assert_same_values(&actual, &expected, &expr);
            }
            Err(other) => panic!("{expr}: {other:?}"),
        }
    });
}

#[test]
fn small_recursive_anchors_and_non_anchored_exec_stay_exact() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let df = finite_anchor_frame(6000);
        let n = df.height();
        for expr in [
            "ema:600",
            "adx:300",
            "apo:2,100,8",
            "stochrsi.k:2,600",
            "stoch_momentum:2,100",
            "ema:600 + 1",
        ] {
            let node = parse(expr).unwrap();
            let plain = execute(&df, &node, Default::default())
                .unwrap()
                .to_f64_vec()
                .unwrap();
            measure_anchor_capture(&df, &node, expr);
            let (cached, after, before, anchors) =
                execute_for_cache(&df, &node, Default::default()).unwrap();
            let terminal = state_words(&df, &node, n).unwrap();
            let spacing = ANCHOR_SPACING.max(terminal.len());
            let first = (volas_directive::lookback::lookback(&node) + 1).div_ceil(spacing) * spacing;
            let got = cached.to_f64_vec().unwrap();
            assert!(
                got.iter()
                    .zip(&plain)
                    .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
                "{expr}: cached values must match plain execute"
            );
            assert_eq!(
                anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(),
                (first..n)
                    .step_by(spacing)
                    .map(|end| end - 1)
                    .collect::<Vec<_>>(),
                "{expr}: seeded anchors on the adaptive grid"
            );
            let bits = |words: &[f64]| words.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
            for cp in &anchors {
                assert_eq!(
                    cp.state.as_deref().map(bits),
                    state_words(&df, &node, cp.at + 1).as_deref().map(bits),
                    "{expr}: anchor at {} must match initial_state",
                    cp.at
                );
            }
            assert_eq!(
                after.as_deref().map(bits),
                Some(bits(&terminal)),
                "{expr}: after state"
            );
            assert_eq!(
                before.as_deref().map(bits),
                state_words(&df, &node, n - 1).as_deref().map(bits),
                "{expr}: before state"
            );
        }
    });
}

fn finite_anchor_frame(rows: usize) -> DataFrame {
    let close: Vec<f64> = (0..rows)
        .map(|i| 100.0 + (i as f64 * 0.13).sin() * 5.0)
        .collect();
    let high: Vec<f64> = close.iter().map(|&c| c + 1.5).collect();
    let low: Vec<f64> = close.iter().map(|&c| c - 1.5).collect();
    DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(high), Column::f64(low), Column::f64(close)],
        None,
    )
    .unwrap()
}

fn assert_capture_precision(expr: &str) {
    for rows in [6000, 400_000] {
        let df = finite_anchor_frame(rows);
        let node = parse(expr).unwrap();
        let ((_, after, before, points), plan, measured) = measure_anchor_capture(&df, &node, expr);
        assert!(
            after.is_some() && before.is_some() && !points.is_empty(),
            "{expr}"
        );
        assert!(
            plan * 10 <= measured.peak as u128 * 11,
            "{expr}: plan {plan} exceeds 110% of measured peak {}",
            measured.peak
        );
    }
}

#[test]
fn checkpoint_plan_tracks_adx_fallback_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_capture_precision("adx:300");
    });
}

#[test]
fn checkpoint_plan_tracks_apo_pair_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_capture_precision("apo:2,100,8");
    });
}

#[test]
fn checkpoint_plan_tracks_stochrsi_k_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_capture_precision("stochrsi.k:2,600");
    });
}

#[test]
fn checkpoint_plan_tracks_stochastic_momentum_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_capture_precision("stoch_momentum:2,100");
    });
}

#[test]
fn checkpoint_plan_tracks_ema_chain_peak() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_capture_precision("ema:600 + 1");
    });
}

#[derive(Clone, Copy, Default)]
struct MeasuredHeap {
    live: isize,
    peak: usize,
    largest: usize,
}

thread_local! {
    static MEASURED_HEAP: std::cell::Cell<Option<MeasuredHeap>> = const { std::cell::Cell::new(None) };
}

struct MeasuringAllocator;

// SAFETY: all operations delegate to System with their original layouts.
// Measurement uses a thread-local scalar and never allocates.
unsafe impl std::alloc::GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        use std::alloc::System;
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            MEASURED_HEAP.with(|cell| {
                if let Some(mut usage) = cell.get() {
                    usage.live += layout.size() as isize;
                    usage.peak = usage.peak.max(usage.live.max(0) as usize);
                    usage.largest = usage.largest.max(layout.size());
                    cell.set(Some(usage));
                }
            });
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: std::alloc::Layout) {
        use std::alloc::System;
        MEASURED_HEAP.with(|cell| {
            if let Some(mut usage) = cell.get() {
                usage.live -= layout.size() as isize;
                cell.set(Some(usage));
            }
        });
        unsafe { System.dealloc(pointer, layout) };
    }
}

static ALLOCATOR: MeasuringAllocator = MeasuringAllocator;

#[test]
fn ema_200000_plan_covers_co_resident_allocations() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        for rows in [400_005, 401_025] {
            let frame = DataFrame::new(
                vec!["close".into()],
                vec![Column::f64(vec![1.0; rows])],
                None,
            )
            .unwrap();
            let node = parse("ema:200000").unwrap();
            let (result, peak, usage) = measure_anchor_capture(&frame, &node, "ema:200000");
            let (column, state, before, points) = result;
            assert_eq!(column.len(), rows);
            assert!(state.is_some() && before.is_some());
            assert_eq!(
                points.iter().map(|point| point.at).collect::<Vec<_>>(),
                (200_192..rows)
                    .step_by(512)
                    .map(|end| end - 1)
                    .collect::<Vec<_>>()
            );
            assert!(
                usage.largest < usage.peak,
                "co-resident allocations must exceed any single allocation"
            );
            let marks_bytes = (points.len() * std::mem::size_of::<usize>()) as u128;
            assert!(
                peak - usage.peak as u128 <= marks_bytes + 512,
                "admission exceeds the marks and fixed header allowance"
            );
        }
    });
}

type Capture = volas_directive::exec::WithCheckpoints;

fn measure_anchor_capture(
    frame: &DataFrame,
    node: &volas_directive::types::Ast,
    expr: &str,
) -> (Capture, u128, MeasuredHeap) {
    use volas_core::MemoryBudget;
    use volas_directive::exec::DirectiveExecPlan;

    let peak = DirectiveExecPlan::periodic_capture_peak(frame, node, &mut MemoryBudget::host_default());
    let mut one_short = MemoryBudget::with_cap(Some(u64::try_from(peak).unwrap() - 1));
    assert!(matches!(
        crate::owner_cases::PeriodicCapture::new(frame, node, Default::default()).run(&mut one_short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(one_short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(peak as u64));
    MEASURED_HEAP.set(Some(MeasuredHeap::default()));
    let result = crate::owner_cases::PeriodicCapture::new(frame, node, Default::default()).run(&mut exact);
    let usage = MEASURED_HEAP.replace(None).unwrap();
    println!(
        "{expr} rows={} plan_peak={peak} max_single_allocation={} measured_live_peak={}",
        frame.height(),
        usage.largest,
        usage.peak
    );
    assert!(
        usage.peak as u128 <= peak,
        "{expr}: measured peak {} exceeds the plan {peak}",
        usage.peak
    );
    (result.unwrap(), peak, usage)
}
