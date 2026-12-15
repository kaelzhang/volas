//! Host-memory admission for cached directive execution, anchor allocation,
//! chain evaluation, prefix checkpoints, raw-checkpoint anchor replay, and resume.

#[path = "support/checkpoints.rs"]
mod checkpoints;

#[path = "support/session.rs"]
mod session;

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use volas_core::{Column, DataFrame, VolasError};
use volas_directive::exec::{
    execute, execute_resume, execute_with_states_and_anchors_in,
};
use session::execute_for_cache;
use session::capture;
use volas_directive::live::{Checkpoint, LiveFrame};
use volas_directive::{checkpoint_at_in, parse};

const HUGE_ROWS: usize = (1usize << 53) - 10;
const HUGE_ANCHOR_ROWS: usize = 1usize << 40;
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
        .env("VOLAS_CACHED_EXEC_CHILD", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child test");
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut killed_reason = None;
    loop {
        if let Some(_status) = child.try_wait().expect("poll child") {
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

#[test]
fn cached_exec_recursive_and_marks_refuse_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess("cached_exec_recursive_and_marks_refuse_huge_zero_col_frame");
        return;
    }
    let huge = zero_col_frame(HUGE_ROWS);
    for expr in [
        "ema:5@(1)",
        "ma:5@(ema:5@(1))",
        "crsi:3,2,10@(1)",
        "mama:0.5,0.05@(1)",
        "sar:0.02,0.2@(1),(1)",
        "mavp:2,10,1@(1),(2)",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&huge, &node, Default::default()), expr);
        assert_memory_error(execute_with_states_and_anchors_in(&huge, &node, Default::default(), &mut volas_core::MemoryBudget::host_default()), expr);
    }

    // 2^40 rows: marks alone would be 16 GiB (below 128 GiB RAM), while output is 8 TiB.
    // Admission must reject before building the marks vector.
    let anchor_heavy = zero_col_frame(HUGE_ANCHOR_ROWS);
    for expr in ["rsi:5@(1)", "ema:5@(1)", "ma:5@(ema:5@(1))"] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&anchor_heavy, &node, Default::default()), expr);
    }
}

#[test]
fn cached_exec_nonrecursive_and_formulas_propagate_memory_error() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess("cached_exec_nonrecursive_and_formulas_propagate_memory_error");
        return;
    }
    let huge = zero_col_frame(HUGE_ROWS);
    for expr in [
        "ma:5@(1)",
        "sum:5@(1)",
        "wma:5@(1)",
        "trima:5@(1)",
        "boll.upper:5@(1)",
        "maxindex:5@(1)",
        "beta:5@(1),(1)",
        "correl:5@(1),(1)",
        "avgprice@(1),(1),(1),(1)",
        "bop@(1),(1),(1),(1)",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&huge, &node, Default::default()), expr);
        assert_memory_error(execute_with_states_and_anchors_in(&huge, &node, Default::default(), &mut volas_core::MemoryBudget::host_default()), expr);
        assert_memory_error(execute(&huge, &node, Default::default()), expr);
    }
}

#[test]
fn chain_capture_and_resume_refuse_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess("chain_capture_and_resume_refuse_huge_zero_col_frame");
        return;
    }
    let small = zero_col_frame(20);
    let huge = zero_col_frame(HUGE_ROWS);

    for expr in ["ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)", "ma:5@(ema:5@(1))"] {
        let node = parse(expr).unwrap();
        let state = session::capture(&huge, &node, small.height(), Default::default()).unwrap().expect("small state");
        assert!(
            matches!(execute_resume(&huge, &node, &state, 20..huge.height(), 0, Default::default(), &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))),
            "{expr}: resume over huge zero-column frame must decline without aborting"
        );
    }

    let chain = parse("ma:5@(ema:5@(1))").unwrap();
    assert!(matches!(capture(&huge, &chain, huge.height(), Default::default()), Err(VolasError::Memory(_))));
    assert!(matches!(execute_with_states_and_anchors_in(&huge, &chain, Default::default(), &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));
}

#[test]
fn raw_warmup_checkpoint_anchor_replay_refuses_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess("raw_warmup_checkpoint_anchor_replay_refuses_huge_zero_col_frame");
        return;
    }
    let expr = "ema:5@(1)";
    let node = parse(expr).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    let origin = (1usize << 53) - 20;
    let small = zero_col_frame(10);
    let col = execute(&small, &node, Default::default()).unwrap();
    let mut cached = LiveFrame::new(small.clone()).unwrap();
    checkpoints::install_words(&mut cached, expr, &node, col.clone(), [None, None], Vec::new());
    let mut carried = cached.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.origin = origin;
    carried.computed[0].since = 0;
    carried.computed[0].valid_rows = 10;
    carried.computed[0].state = None;
    carried.computed[0].state_before_last = None;
    let full = LiveFrame::new(zero_col_frame(origin + 10)).unwrap();
    carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(checkpoints::binding(&full, &node, 0, origin), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());

    let base = LiveFrame::new(DataFrame::new(vec![expr.to_string()], vec![col.clone()], None).unwrap()).unwrap();
    let malformed = base.with_continuation(
        carried.clone(),
        |_| Ok(((*node).clone(), reach)),
        |_, _| true,
        volas_core::materialization::MemoryReservation::untracked(),
        &mut volas_core::MemoryBudget::host_default(),
    );
    assert!(matches!(malformed, Err(VolasError::Value(message)) if message.contains("checkpoint.raw")));

    // A valid, still-warming record fits its raw extent and resident storage.
    // Replaying it would materialize the literal operand and output together.
    let over_work = usize::try_from(volas_core::host_memory()).unwrap() / 24 + 16;
    let node = parse(&format!("ema:{}@(1)", over_work + 8)).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    carried.origin = over_work;
    let full = LiveFrame::new(zero_col_frame(over_work + 10)).unwrap();
    carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    let binding = checkpoints::binding(&full, &node, 0, over_work);
    carried.computed[0].binding_key = binding.key.clone();
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(
        binding, Vec::new(), &mut volas_core::MemoryBudget::host_default(),
    ).unwrap());
    let base2 = LiveFrame::new(DataFrame::new(vec![expr.to_string()], vec![col], None).unwrap()).unwrap();
    let frame = base2
        .with_continuation(
            carried,
            |_| Ok(((*node).clone(), reach)),
            |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
        )
        .expect("zero-column raw checkpoint within single-column budget");
    assert_memory_error(
        checkpoint_at_in(&frame, expr, over_work + 5, &mut volas_core::MemoryBudget::host_default()),
        "raw anchor replay over working-set budget must refuse without aborting",
    );
}

#[test]
fn combined_output_and_operand_budget_refuses_half_host_height() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess("combined_output_and_operand_budget_refuses_half_host_height");
        return;
    }
    let host = usize::try_from(volas_core::host_memory()).unwrap();
    // Each single f64 buffer is ~half host RAM, so output + literal operand exceeds host RAM.
    let half_host_rows = (host / 16) + 2;
    let df = zero_col_frame(half_host_rows);
    for expr in [
        "ema:5@(1)",
        "ma:5@(1)",
        "avgprice@(1),(1),(1),(1)",
        "ma:5@(ema:5@(1))",
        "1 + 1",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&df, &node, Default::default()), expr);
        assert_memory_error(execute(&df, &node, Default::default()), expr);
    }
}

#[test]
fn ordinary_zero_column_and_typed_directives_keep_exact_behavior() {
    let df = zero_col_frame(12);
    for expr in [
        "ema:5@(1)",
        "ma:5@(1)",
        "avgprice@(1),(1),(1),(1)",
        "ma:5@(ema:5@(1))",
        "mavp:2,6,1@(1),(2)",
        "style.bullish@(1),(1)",
        "~(1 == 1)",
        "1 + 1",
    ] {
        let node = parse(expr).unwrap();
        let (cached, _, _, _) = execute_for_cache(&df, &node, Default::default()).unwrap();
        let plain = execute(&df, &node, Default::default()).unwrap();
        assert_eq!(cached.len(), 12, "{expr}");
        assert_eq!(cached.dtype(), plain.dtype(), "{expr}");
    }

    // Existing f64 and non-f64 columns, passthrough, and missing-column errors remain intact.
    let typed = DataFrame::new(
        vec!["close".into(), "i".into()],
        vec![Column::f64(vec![1.0; 12]), Column::i64(vec![2; 12])],
        None,
    )
    .unwrap();
    assert_eq!(execute(&typed, &parse("close").unwrap(), Default::default()).unwrap().len(), 12);
    assert_eq!(execute_for_cache(&typed, &parse("ema:5@close").unwrap(), Default::default()).unwrap().0.len(), 12);
    assert_eq!(execute_for_cache(&typed, &parse("ema:5@i").unwrap(), Default::default()).unwrap().0.len(), 12);
    assert!(matches!(
        execute_for_cache(&df, &parse("ema:5").unwrap(), Default::default()),
        Err(VolasError::Directive(message)) if message == "column \"close\" not found"
    ));
    assert!(matches!(
        execute(&df, &parse("close").unwrap(), Default::default()),
        Err(VolasError::Directive(_))
    ));
}
