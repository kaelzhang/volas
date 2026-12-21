//! DPO resume tests: resuming before the first full window and resuming overflowing
//! sums in linear work via IndicatorCodec.

use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::budget::MemoryBudget;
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
    let head = prices.take(&[0, 1]).unwrap();
    let ws_budget = budget_with(1 << 20);
    let mut ws = ws_budget.try_reserve(0, "dpo resume").unwrap();
    let codec = IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 3 }, options)
        .expect("dpo codec");

    let captured = codec
        .capture(&[&head], 5, 0..2, &mut ws)
        .expect("capture pre-window");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let budget = MemoryBudget::tracked();
    let mut state = {
        let mut res = budget.try_reserve(0, "indicator checkpoint").unwrap();
        codec.restore(&words, &mut res).expect("decode pre-window")
    };
    let StepOutcome::Value(Some(value)) = codec
        .advance_row(&mut state, 7, &[Some(6.0)], Clock::Observations, &mut ws)
        .expect("advance_row")
    else {
        panic!("expected finite DPO value at first full window");
    };
    assert_eq!(value.to_bits(), (-2.0_f64).to_bits());
    drop(state);
    drop(captured);
    drop(ws);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[cfg(volas_test_work)]
#[test]
fn dpo_resumes_overflowing_sums_without_rescanning() {
    const N: usize = 192;
    const W: usize = 32;
    let close = Column::f64(vec![f64::MAX; N]);
    let head = close.take(&(0..W).collect::<Vec<_>>()).unwrap();
    let ws_budget = budget_with(1 << 20);
    let mut ws = ws_budget.try_reserve(0, "dpo resume").unwrap();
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

    let budget = volas_core::test_support::ar7_tracked_budget();
    let mut state = {
        let mut res = budget.try_reserve(0, "indicator checkpoint").unwrap();
        codec.restore(&words, &mut res).expect("decode")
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
    assert_eq!(budget.report().reserved_bytes, 0);
    drop(captured);
    drop(ws);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}
