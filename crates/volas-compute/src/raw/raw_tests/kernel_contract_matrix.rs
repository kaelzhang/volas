//! Checkpoint fixtures and contracts that use production one-row transitions.

use crate::raw::indicators::{MaStage, RecursivePpo};
use volas_numeric::SpillBudget;

pub(crate) fn capture_average_steps(
    stage: &MaStage, rows: usize, origin: usize, term: impl Fn(usize) -> f64, spill: &SpillBudget,
) -> Option<Vec<f64>> {
    try_state_after(stage.initial(rows, origin)?, rows, |row, before, after| {
        stage.step(origin + row, |absolute| term(absolute - origin), before, after, spill)
    }).expect("test average workspace")
}

pub(crate) fn capture_ppo_steps(ppo: RecursivePpo, prices: &[f64], origin: usize) -> Option<Vec<f64>> {
    origin.checked_add(prices.len())?;
    if ppo.stages().0.iter().any(|stage| stage.initial(prices.len(), origin).is_none()) {
        return None;
    }
    let spill = SpillBudget::new(1 << 20);
    try_state_after(vec![0.0; ppo.state_len()], prices.len(), |row, before, after| {
        ppo.step(prices[row], origin + row, before, after, &spill)
    }).expect("test PPO workspace")
}

#[test]
fn moving_average_checkpoints_reject_wrong_width_and_resume_the_seeded_value() {
    use crate::{IndicatorCodec, IndicatorKernel, resume::StepOutcome};
    use volas_core::{Column, MemoryBudget, VolasError};

    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("moving-average checkpoint");
    let prices = Column::f64(vec![8.0; 128]);
    for kind in [0, 1, 3, 4, 6, 7, 8] {
        let stage = MaStage::new(4, kind).unwrap();
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), Default::default()).unwrap();
        let state = codec.capture(&[&prices], 0, 0..127, &workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        for cut in [1, words.len() - 1] {
            assert!(matches!(codec.restore(&words[..cut], &workspace), Err(VolasError::Value(_))));
            let mut sentinel = vec![42.0; cut];
            assert!(codec.write_words(&state, &mut sentinel).is_err());
            assert_eq!(sentinel, vec![42.0; cut]);
        }
        let mut restored = codec.restore(&words, &workspace).unwrap();
        let got = codec.advance_row(&mut restored, 127, &[Some(8.0)], codec.clock(), &workspace).unwrap();
        let StepOutcome::Value(Some(value)) = got else { panic!("unseeded average {kind}"); };
        assert!((value - 8.0).abs() < 1e-12, "average {kind} on a constant sequence");
    }
}

#[test]
fn small_finite_average_divisors_weights_and_checkpoint_values() {
    use crate::raw::exact_average::average_factors;
    use crate::raw::indicators::FiniteKind;
    use crate::{IndicatorCodec, IndicatorKernel, resume::StepOutcome};
    use volas_core::{Column, MemoryBudget};

    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("exact finite averages");
    let price = Column::f64(vec![1.0, 2.0, 4.0]);
    // Independent formulas for periods 2 and 3:
    // SMA is the uniform mean, WMA uses 1,2 or 1,2,3 and
    // TRIMA uses 1,1 or 1,2,1.
    for (kind, matype, factors, expected) in [
        (FiniteKind::Sma, 0, [[2, 1], [3, 1]], [3.0, 7.0 / 3.0]),
        (FiniteKind::Wma, 2, [[1, 3], [2, 3]], [10.0 / 3.0, 17.0 / 6.0]),
        (FiniteKind::Trima, 5, [[1, 2], [2, 2]], [3.0, 9.0 / 4.0]),
    ] {
        for (i, period) in [2, 3].into_iter().enumerate() {
            assert_eq!(average_factors(kind, period), factors[i]);
            let stage = MaStage::new(period, matype).unwrap();
            let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), Default::default()).unwrap();
            let mut budget = MemoryBudget::with_cap(None);
            let column = codec.column(&[&price], 0, &mut budget).unwrap();
            assert_eq!(column.get_f64(2), expected[i]);
            let mut state = codec.capture(&[&price], 0, 0..2, &workspace).unwrap();
            assert_eq!(
                codec.advance_row(&mut state, 2, &[Some(4.0)], codec.clock(), &workspace).unwrap(),
                StepOutcome::Value(Some(expected[i])),
            );
        }
    }
}

#[test]
fn stochastic_proof_counts_stage_participation_even_for_dense_bars() {
    use crate::{IndicatorKernel, IndicatorOptions};
    use volas_core::{Column, MemoryBudget, NanPolicy};

    let high = Column::f64(vec![f64::INFINITY; 5]);
    let low = Column::f64(vec![1.0; 5]);
    let kernel = IndicatorKernel::Stochastic {
        period: 3,
        stages: [Some(MaStage::new(3, 0).unwrap()), None],
        rsi_period: None,
    };
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    assert_eq!(
        kernel.earliest_exact_row(&[&high, &low, &high], 0..5, 4, options, &mut budget).unwrap(),
        usize::MAX,
    );
    assert_eq!(budget.committed(), 0);
}

/// Raw continuation fixture with the caller's prior input tail staged beside
/// the real moving-average checkpoint.
pub(crate) fn initial_with_retained_prices(stage: &MaStage, rows: usize, origin: usize) -> Option<Vec<f64>> {
    if rows < stage.reach() { return None; }
    let mut state = stage.initial(rows, origin)?;
    state.resize(stage.chained_len(), 0.0);
    Some(state)
}

pub(crate) fn step_with_retained_prices(
    stage: &MaStage, row: usize, newest: f64, state: &[f64], output: &mut [f64], spill: &SpillBudget,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    if state.len() != stage.chained_len() || output.len() != state.len() {
        return Ok(None);
    }
    let (own, tail) = state.split_at(stage.state_len());
    let (next, retained) = output.split_at_mut(stage.state_len());
    let value = stage.step(row, |index| {
        if index == row { newest } else { tail[tail.len() - (row - index)] }
    }, own, next, spill)?;
    if value.is_some() {
        crate::guard::ring_push(tail, newest, retained);
    }
    Ok(value)
}

pub(crate) fn step_from_shared_prices(
    stage: &MaStage, own: &[f64], prices: &[f64], output: &mut [f64], spill: &SpillBudget,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    if stage.kind().finite().is_some() || prices.is_empty() || own.len() != output.len()
        || own.len().checked_add(prices.len()) != Some(stage.state_len())
    {
        return Ok(None);
    }
    let mut state = own.to_vec();
    state.push(0.0);
    state.extend_from_slice(&prices[..prices.len() - 1]);
    let mut next = vec![0.0; state.len()];
    let value = stage.step(0, |_| prices[prices.len() - 1], &state, &mut next, spill)?;
    if value.is_some() { output.copy_from_slice(&next[..own.len()]); }
    Ok(value)
}

#[test]
fn a_recursive_average_accepts_shared_prices_through_the_production_step() {
    let prices: Vec<f64> = (0..90).map(|i| 50.0 + 7.0 * (i as f64 * 0.61).sin() + (i % 5) as f64).collect();
    let spill = SpillBudget::new(1 << 20);
    for matype in [1, 3, 4, 6, 7, 8] {
        let stage = MaStage::new(4, matype).unwrap();
        let held = stage.lookback() + 2;
        let own = stage.state_len() - held;
        let mut full = stage.initial(prices.len(), 0).unwrap();
        let mut candidate = full.clone();
        let mut previous = vec![0.0; own];
        let mut next = previous.clone();
        let mut inputs = vec![0.0; held];
        let mut ema = prices[..4].iter().sum::<f64>() / 4.0;
        for (row, &price) in prices.iter().enumerate() {
            let reference = stage.step(row, |i| prices[i], &full, &mut candidate, &spill).unwrap().unwrap();
            std::mem::swap(&mut full, &mut candidate);
            inputs.rotate_left(1);
            inputs[held - 1] = price;
            let actual = step_from_shared_prices(&stage, &previous, &inputs, &mut next, &spill).unwrap().unwrap();
            std::mem::swap(&mut previous, &mut next);
            assert!(actual.to_bits() == reference.to_bits() || actual.is_nan() && reference.is_nan());
            assert_eq!(previous, full[..own], "matype {matype} row {row}");
            if matype == 1 && row >= 3 {
                if row > 3 { ema += (price - ema) * 0.4; }
                assert_eq!(actual, ema);
            }
        }
        assert_eq!(step_from_shared_prices(&stage, &previous[1..], &inputs, &mut next, &spill).unwrap(), None);
        assert_eq!(step_from_shared_prices(&stage, &previous, &inputs[1..], &mut next, &spill).unwrap(), None);
    }
    let finite = MaStage::new(4, 0).unwrap();
    assert_eq!(step_from_shared_prices(&finite, &[], &[], &mut [], &spill).unwrap(), None);
}

fn try_state_after<E>(
    init: Vec<f64>,
    n: usize,
    mut step: impl FnMut(usize, &[f64], &mut [f64]) -> Result<Option<f64>, E>,
) -> Result<Option<Vec<f64>>, E> {
    let mut prev = init;
    let mut next = prev.clone();
    for row in 0..n {
        if step(row, &prev, &mut next)?.is_none() { return Ok(None); }
        std::mem::swap(&mut prev, &mut next);
    }
    Ok(Some(prev))
}
