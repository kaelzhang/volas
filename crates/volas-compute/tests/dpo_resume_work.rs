//! DPO resume tests: resuming before the first full window and resuming overflowing
//! sums in linear work via IndicatorCodec.

use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};
#[cfg(volas_test_work)]
use volas_numeric::exact::work::measure_work;

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("dpo resume", 256);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).expect("admit workspace");
    let ws = admitted.workspace(slot).expect("workspace");
    admitted.finish(); _s.commit();
    ws
}

#[test]
fn dpo_can_resume_before_its_first_full_window() {
    let options = IndicatorOptions::default();
    assert!(IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 0 }, options).is_err());

    let prices = Column::f64(vec![2.0, 4.0, 6.0]);
    let head = prices.slice(0, 2).unwrap();
    let ws = workspace(1 << 20);
    let codec = IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 3 }, options)
        .expect("dpo codec");

    let captured = codec
        .capture(&[&head], 5, 0..2, &ws)
        .expect("capture pre-window");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let budget = MemoryBudget::with_cap(None);
    let mut state = codec
        .restore(&words, &budget.workspace("indicator checkpoint"))
        .expect("decode pre-window");
    let StepOutcome::Value(Some(value)) = codec
        .advance_row(&mut state, 7, &[Some(6.0)], Clock::Observations, &ws)
        .expect("advance_row")
    else {
        panic!("expected finite DPO value at first full window");
    };
    assert_eq!(value.to_bits(), (-2.0_f64).to_bits());
}

#[cfg(volas_test_work)]
#[test]
fn remainder_dpo_resumes_overflowing_sums_without_rescanning() {
    const N: usize = 192;
    const W: usize = 32;
    let close = Column::f64(vec![f64::MAX; N]);
    let head = close.slice(0, W).unwrap();
    let ws = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::DetrendedPrice { period: W },
        IndicatorOptions::default(),
    )
    .expect("dpo codec");

    let captured = codec.capture(&[&head], 0, 0..W, &ws).expect("capture");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let budget = MemoryBudget::with_cap(None);
    let mut state = codec.restore(&words, &budget.workspace("indicator checkpoint")).expect("decode");
    let ((), used) = measure_work(8 * N, || {
        for row in W..N {
            let StepOutcome::Value(Some(value)) = codec
                .advance_row(&mut state, row, &[Some(f64::MAX)], Clock::Observations, &ws)
                .expect("advance_row")
            else {
                panic!("expected DPO value at row {row}");
            };
            assert_eq!(value.to_bits(), 0.0_f64.to_bits());
        }
    });
    eprintln!("DPO resume: {used}");
}
