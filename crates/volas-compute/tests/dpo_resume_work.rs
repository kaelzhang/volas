//! DPO resume tests: resuming before the first full window and resuming overflowing
//! sums in linear work via IndicatorCodec.

use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::MemoryBudget;
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};

fn budget_with(bytes: u128) -> MemoryBudget {
    u64::try_from(bytes).map_or_else(|_| MemoryBudget::tracked(), MemoryBudget::with_cap)
}

#[test]
fn dpo_can_resume_before_its_first_full_window() {
    let options = IndicatorOptions::default();
    assert!(IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 0 }, options).is_err());

    let prices = Column::f64(vec![2.0, 4.0, 6.0]);
    let head = prices.slice_in_budget(0, 2, &mut MemoryBudget::tracked()).unwrap();
    let mut ws_budget = budget_with(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("dpo resume");
    let codec = IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 3 }, options)
        .expect("dpo codec");

    let captured = codec
        .capture(&[&head], 5, 0..2, &mut ws)
        .expect("capture pre-window");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let mut budget = MemoryBudget::tracked();
    let mut state = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        let state = codec.restore(&words, &mut sink).expect("decode pre-window");
        drop(sink);
        scope.commit();
        state
    };
    let StepOutcome::Value(Some(value)) = codec
        .advance_row(&mut state, 7, &[Some(6.0)], Clock::Observations, &mut ws)
        .expect("advance_row")
    else {
        panic!("expected finite DPO value at first full window");
    };
    assert_eq!(value.to_bits(), (-2.0_f64).to_bits());
    drop(ws);
    ws_scope.commit();
}

#[cfg(volas_test_work)]
#[test]
fn dpo_resumes_overflowing_sums_without_rescanning() {
    const N: usize = 192;
    const W: usize = 32;
    let close = Column::f64(vec![f64::MAX; N]);
    let head = close.slice_in_budget(0, W, &mut MemoryBudget::tracked()).unwrap();
    let mut ws_budget = budget_with(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("dpo resume");
    let codec = IndicatorCodec::new(
        IndicatorKernel::DetrendedPrice { period: W },
        IndicatorOptions::default(),
    )
    .expect("dpo codec");

    let captured = codec.capture(&[&head], 0, 0..W, &mut ws).expect("capture");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let (budget_h, mut budget) = volas_core::test_support::tracked_budget();
    let mut state = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        let state = codec.restore(&words, &mut sink).expect("decode");
        drop(sink);
        scope.commit();
        state
    };
    for row in W..N {
        let StepOutcome::Value(Some(value)) = codec
            .advance_row(&mut state, row, &[Some(f64::MAX)], Clock::Observations, &mut ws)
            .expect("advance_row")
        else {
            panic!("expected DPO value at row {row}");
        };
        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
    }
    drop(state);
    assert_eq!(budget_h.report().committed_bytes, 0);
    drop(ws);
    ws_scope.commit();
}
