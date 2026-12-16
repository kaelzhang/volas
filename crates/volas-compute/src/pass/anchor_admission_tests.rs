//! Host-memory admission for kernel snapshot capture arenas.

use volas_core::Column;

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::raw::indicators::{MaStage, RecursivePpo};
use crate::{IndicatorCodec, IndicatorKernel, IndicatorOptions};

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
    let stage = MaStage::new(period, 0).expect("valid SMA stage");
    let sma_codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), IndicatorOptions::default()).unwrap();
    let state_bytes = (sma_codec.state_words_for_prefix(period).unwrap() as u128) * 8;
    let mark_count = usize::try_from(host / state_bytes + 64).expect("mark count fits usize");
    let len = period + mark_count + 16;
    let data = vec![100.0; len];
    let marks: Vec<usize> = (period..period + mark_count).collect();
    let host_ws = volas_core::MemoryBudget::host_default().workspace("anchor admission test");
    let col = Column::f64(data);
    assert!(
        matches!(
            sma_codec.capture_pass(&[&col], 0, 0..len, &marks, &host_ws),
            Err(volas_core::VolasError::Memory(_))
        ),
        "fallible marked pass exceeding host memory must return VolasError::Memory"
    );

    let ppo = RecursivePpo::new(2, period, 6).expect("valid KAMA recursive PPO");
    let ppo_codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(ppo), IndicatorOptions::default()).unwrap();
    let ppo_state_bytes = (ppo_codec.state_words_for_prefix(period + 1).unwrap() as u128) * 8;
    let ppo_mark_count = usize::try_from(host / ppo_state_bytes + 64).expect("mark count fits usize");
    let ppo_marks: Vec<usize> = (period..period + ppo_mark_count.min(mark_count + 16)).collect();
    assert!(
        matches!(
            ppo_codec.capture_pass(&[&col], 0, 0..len, &ppo_marks, &host_ws),
            Err(volas_core::VolasError::Memory(_))
        ),
        "recursive PPO must propagate child stage memory error"
    );

    let smi_codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::StochasticMomentum { period: 1, smoothing: period * 2, signal: Some(2) },
        crate::IndicatorOptions::default(),
    ).expect("valid SMI codec");
    let smi_cols = [Column::f64(vec![100.0; 16]), Column::f64(vec![100.0; 16]), Column::f64(vec![100.0; 16])];
    let smi_refs: Vec<&Column> = smi_cols.iter().collect();
    let smi_marks: Vec<usize> = (1..=16).collect();
    let mut plan = volas_core::MaterializationPlan::new("tiny smi workspace", 16);
    let slot = plan.push_workspace(0, 128);
    let mut budget = volas_core::MemoryBudget::with_cap(Some(1024));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let tiny_ws = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    assert!(
        matches!(
            smi_codec.capture_pass(&smi_refs, 0, 0..16, &smi_marks, &tiny_ws),
            Err(volas_core::VolasError::Memory(_))
        ),
        "stoch_momentum must propagate memory error when marks exceed workspace"
    );
}
