//! Host-memory admission for kernel snapshot capture arenas.

use volas_core::Column;

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::pass::KernelPass;
use crate::raw::indicators::{stoch_momentum_pass_with, MaStage, RecursivePpo};

const RSS_LIMIT_BYTES: u64 = 384 * 1024 * 1024;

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
        .env("VOLAS_COMPUTE_ANCHOR_CHILD", "1")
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

#[test]
fn wide_stage_marked_pass_past_host_memory_declines_without_aborting() {
    if std::env::var_os("VOLAS_COMPUTE_ANCHOR_CHILD").is_none() {
        run_in_subprocess(
            "pass::anchor_admission_tests::wide_stage_marked_pass_past_host_memory_declines_without_aborting",
        );
        return;
    }
    let host = u128::from(volas_core::host_memory());
    let period: usize = 200_000;
    let stage = MaStage::new(period, 8).expect("valid T3 stage");
    let state_bytes = (stage.state_len() as u128) * 8;
    let mark_count = usize::try_from(host / state_bytes + 64).expect("mark count fits usize");
    // Data only needs to cover the T3 seed (6 * (period - 1) + 1 = 1_199_995) plus terminal rows.
    let len = stage.lookback() + 16;
    assert!(mark_count < len - 2, "marks must lie inside the input");
    let data = vec![100.0; len];
    let marks: Vec<usize> = (1..=mark_count).collect();
    assert!(
        KernelPass::run_marked(&marks, |s| Column::f64(stage.pass(&data, 0, s).unwrap_or_default())).is_none(),
        "marked pass exceeding host memory must decline cleanly instead of aborting"
    );
    assert!(
        matches!(
            KernelPass::try_run_marked(&marks, 0, |s| Column::f64(stage.pass(&data, 0, s).unwrap_or_default())),
            Err(volas_core::VolasError::Memory(msg)) if msg.contains("physical memory")
        ),
        "fallible marked pass exceeding host memory must return VolasError::Memory"
    );

    let ppo = RecursivePpo::new(2, period, 8).expect("valid T3 recursive PPO");
    assert!(
        matches!(
            KernelPass::try_run_marked(&marks, 0, |s| Column::f64(ppo.pass(&data, 0, true, s))),
            Err(volas_core::VolasError::Memory(_))
        ),
        "recursive PPO must propagate child stage memory error"
    );

    let smi_period = period * 2;
    let smi_stage = MaStage::ema(smi_period);
    let smi_mark_count = usize::try_from(host / ((smi_stage.state_len() as u128) * 8) + 64).unwrap();
    let smi_len = smi_mark_count.max(smi_period) + 16;
    let smi_marks: Vec<usize> = (1..=smi_mark_count).collect();
    let smi_data = vec![100.0; smi_len];
    assert!(
        matches!(
            KernelPass::try_run_marked(&smi_marks, 0, |s| {
                Column::f64(stoch_momentum_pass_with(&smi_data, &smi_data, &smi_data, 1, smi_period, Some(2), true, s))
            }),
            Err(volas_core::VolasError::Memory(_))
        ),
        "stoch_momentum must propagate child stage memory error"
    );
}
