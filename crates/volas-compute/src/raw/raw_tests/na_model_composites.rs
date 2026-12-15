use crate::ring::{RingBuffer, RingLayout, RingRow, RingSeed};
use crate::{
    indicators, raw::indicators as raw, write_ring_state, IndicatorCodec, IndicatorKernel,
};
use volas_core::materialization::{AdmittedWorkspace, StateWorkspace};
use volas_core::{Column, MaterializationPlan, MemoryBudget, NanPolicy, Scalar, Validity, VolasError};
use crate::{Clock, IndicatorOptions};

fn samples(values: &[f64], present: &[bool]) -> Column {
    let validity = Validity::from_valid_iter(values.len(), present.iter().copied()).unwrap();
    Column::f64_with(values.to_vec(), validity).unwrap()
}

fn raise() -> IndicatorOptions {
    IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() }
}

fn exact(column: &Column, row: usize, value: Option<f64>) {
    assert_eq!(column.is_valid(row), value.is_some(), "validity at row {row}");
    if let Some(value) = value {
        let actual = column.get_f64(row);
        assert!(actual.to_bits() == value.to_bits() || (actual.is_nan() && value.is_nan()),
            "row {row}: {actual:?} versus {value:?}");
    }
}

fn admits_workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("composite indicator test", 128);
    let scratch = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish(); _s.commit();
    workspace
}

#[test]
fn keltner_skips_a_gap_in_either_stage() {
    let close = Column::f64(vec![10.0, 12.0, 14.0, 16.0, 18.0]);
    let high = samples(&[f64::NAN, 13.0, f64::NAN, 17.0, 19.0], &[false, true, false, true, true]);
    let low = Column::f64(vec![f64::NAN, 11.0, 13.0, 15.0, 17.0]);
    let mut budget = MemoryBudget::host_default();
    let band = indicators::keltner_band(&close, &high, &low, 2, 2, 1.0, true, raise(), &mut budget).unwrap();
    let compact = indicators::keltner_band(
        &Column::f64(vec![12.0, 16.0, 18.0]),
        &Column::f64(vec![13.0, 17.0, 19.0]),
        &Column::f64(vec![11.0, 15.0, 17.0]),
        2, 2, 1.0, true, raise(), &mut budget,
    ).unwrap();
    for (row, value) in [None, None, None, None, Some(compact.get_f64(2))].into_iter().enumerate() {
        exact(&band, row, value);
    }
    let mut thin = MemoryBudget::with_cap(Some(0));
    assert!(matches!(
        indicators::keltner_band(&close, &high, &low, 2, 2, 1.0, true, raise(), &mut thin),
        Err(VolasError::Memory(_))
    ));
    let high = Column::f64(vec![f64::NAN, 13.0, f64::NAN, 17.0, 19.0]);
    assert!(matches!(
        indicators::keltner_band(&close, &high, &low, 2, 2, 1.0, true, raise(), &mut thin),
        Err(VolasError::Value(_))
    ));
    assert_eq!(thin.committed(), 0);
}

#[test]
fn true_range_and_channel_do_not_advance_at_a_missing_close() {
    let close = samples(&[10.0, f64::NAN, 14.0, 16.0], &[true, false, true, true]);
    let high = Column::f64(vec![11.0, 13.0, 15.0, 17.0]);
    let low = Column::f64(vec![9.0, 11.0, 13.0, 15.0]);
    let band = indicators::keltner_band(&close, &high, &low, 2, 2, 1.0, true, raise(),
        &mut MemoryBudget::host_default()).unwrap();
    exact(&band, 1, None);
    exact(&band, 2, None);
    let compact = indicators::keltner_band(
        &Column::f64(vec![10.0, 14.0, 16.0]),
        &Column::f64(vec![11.0, 15.0, 17.0]),
        &Column::f64(vec![9.0, 13.0, 15.0]),
        2, 2, 1.0, true, raise(), &mut MemoryBudget::host_default(),
    ).unwrap();
    exact(&band, 3, Some(compact.get_f64(2)));
}

#[test]
fn finite_ppo_and_bias_project_the_subnormal_mean_before_it_rounds() {
    let unit = f64::from_bits(1);
    let close = Column::f64(vec![unit, 2.0 * unit, 3.0 * unit, 4.0 * unit, 5.0 * unit]);
    let normal = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    for matype in [0, 2, 5] {
        let fast = raw::MaStage::new(1, matype).unwrap();
        let slow = raw::MaStage::new(2, matype).unwrap();
        let composition = raw::FiniteComposition::percentage(fast, slow).unwrap();
        let codec = IndicatorCodec::new(IndicatorKernel::FiniteComposition(composition), options).unwrap();
        let ppo = codec.column(&[&close], 70, &mut budget).unwrap();
        let scaled = codec.column(&[&normal], 70, &mut budget).unwrap();
        exact(&ppo, 0, None);
        for row in 1..close.len() {
            if matype != 2 {
                exact(&ppo, row, Some(scaled.get_f64(row)));
            } else {
                let expected = scaled.get_f64(row);
                let actual = ppo.get_f64(row);
                assert!(actual.is_finite() && (actual - expected).abs() <= expected.abs() * 4.0 * f64::EPSILON);
            }
        }
    }
    let a = raw::MaStage::new(1, 0).unwrap();
    let b = raw::MaStage::new(2, 0).unwrap();
    let composition = raw::FiniteComposition::percentage(a, b).unwrap();
    let codec = IndicatorCodec::new(IndicatorKernel::FiniteComposition(composition), options).unwrap();
    let bias = codec.column(&[&close], 70, &mut budget).unwrap();
    exact(&bias, 1, Some((0.5 / 1.5) * 100.0));
}

#[test]
fn percentage_checkpoint_preflight_and_borrowed_step_share_the_full_projection() {
    let options = raise();
    let unit = f64::from_bits(1);
    let close = Column::f64(vec![unit, 2.0 * unit, 3.0 * unit]);
    let first = raw::MaStage::new(1, 0).unwrap();
    let second = raw::MaStage::new(2, 0).unwrap();
    let math = raw::FiniteComposition::percentage(first, second).unwrap();
    let codec = IndicatorCodec::new(IndicatorKernel::FiniteComposition(math), options).unwrap();
    let workspace = admits_workspace(1 << 22);
    let pass = codec.capture_pass(&[&close], 0, 0..3, &[], &workspace).unwrap();
    assert_eq!(codec.inspect_words(pass.after.len(), |index| pass.after[index]).unwrap().next_row, 3);
    let wrong_policy = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
    let wrong_codec = IndicatorCodec::new(
        IndicatorKernel::FiniteComposition(raw::FiniteComposition::percentage(first, second).unwrap()),
        wrong_policy,
    ).unwrap();
    assert!(wrong_codec.inspect_words(pass.after.len(), |index| pass.after[index]).is_err());
    let mut seeds = [RingSeed::default(); 1];
    codec.seed_ring(&pass.after, &mut seeds).unwrap();
    assert_eq!(seeds[0].tails[0].unwrap().get(0), Some(Some(2.0 * unit)));
    let mut layouts = [RingLayout::default()];
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit("percentage test endpoints", 0, required * 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();
    let mut ring = RingBuffer::open(
        &layouts,
        &seeds,
        pass.after.len(),
        |snapshot, out| write_ring_state(snapshot, 0..1, out),
        &mut reservation,
    )
    .unwrap()
    .unwrap();
    let resident = ring.allocated_bytes();
    let next_words = codec.state_words_for_prefix(usize::MAX).unwrap();
    let result = {
        let mut s = ring.step(RingRow::Last, next_words);
        let outcome = codec
            .advance_scalar_ring(&mut s, 0, 3, &[Some(4.0 * unit)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &workspace, resident)
            .unwrap();
        assert!(s.prepare());
        super::unwrap_step(outcome)
    };
    assert!(ring.commit_staged());
    assert_eq!(result, Some((0.5 / 3.5) * 100.0));
}

#[test]
fn macdext_signal_raises_on_a_nan_generated_by_the_actual_legs() {
    let close = Column::f64(vec![f64::INFINITY, f64::INFINITY]);
    let mut budget = MemoryBudget::host_default();
    let options = raise();
    let fast = raw::MaStage::new(1, 0).unwrap();
    let slow = raw::MaStage::new(2, 1).unwrap();
    let main = IndicatorKernel::MovingAverageDifference { fast, slow, signal: None, histogram: false };
    let line = IndicatorCodec::new(main, options).unwrap().column(&[&close], 0, &mut budget).unwrap();
    exact(&line, 0, None);
    exact(&line, 1, Some(f64::NAN));
    let committed = budget.committed();
    let signal = IndicatorKernel::MovingAverageDifference { fast, slow, signal: Some(slow), histogram: false };
    let codec = IndicatorCodec::new(signal, options).unwrap();
    assert!(matches!(codec.column(&[&close], 0, &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), committed);
}

#[test]
fn stochastic_warms_up_on_joint_observations() {
    let high = Column::f64(vec![10.0, 6.0, 7.0]);
    let low = Column::f64(vec![0.0, 1.0, 2.0]);
    let close = samples(&[f64::NAN, f64::NAN, 7.0], &[true, false, true]);
    assert!(matches!(indicators::stoch_fastk(&high, &low, &close, 3, raise(), &mut MemoryBudget::host_default()),
        Err(VolasError::Value(_))));
    let result = indicators::stoch_fastk(&high, &low, &close, 3, IndicatorOptions::default(),
        &mut MemoryBudget::host_default()).unwrap();
    exact(&result, 0, None);
    exact(&result, 1, None);
    exact(&result, 2, None);
    let complete = Column::f64(vec![0.0, 0.0, 7.0]);
    let full = indicators::stoch_fastk(&high, &low, &complete, 3, raise(), &mut MemoryBudget::host_default()).unwrap();
    exact(&full, 2, Some(70.0));
    let close = samples(&[0.0, 0.0, f64::NAN], &[true, true, true]);
    assert!(matches!(indicators::stoch_fastk(&high, &low, &close, 3, raise(), &mut MemoryBudget::with_cap(Some(0))),
        Err(VolasError::Value(_))));
}

#[test]
fn stochastic_smoothing_checks_a_generated_nan_in_its_own_input() {
    let high = Column::f64(vec![f64::INFINITY]);
    let low = Column::f64(vec![1.0]);
    let close = Column::f64(vec![f64::INFINITY]);
    let stage = raw::MaStage::new(1, 0).unwrap();
    let mut budget = MemoryBudget::host_default();
    let k = indicators::stoch_fastk(&high, &low, &close, 1, raise(), &mut budget).unwrap();
    exact(&k, 0, Some(f64::NAN));
    let committed = budget.committed();
    let kernel = IndicatorKernel::Stochastic { period: 1, stages: [Some(stage), None], rsi_period: None };
    let codec = IndicatorCodec::new(kernel, raise()).unwrap();
    assert!(matches!(codec.column(&[&high, &low, &close], 0, &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), committed);
}

#[test]
fn typed_t3_and_recursive_ppo_preserve_dense_finite_projection_bits() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let ws = crate::raw::codec_test_support::workspace();
    for scale in [1.0, f64::from_bits(1), f64::MAX / 32.0] {
        let data: Vec<_> = (0..90).map(|i| f64::from(i % 11 + 1) * scale).collect();
        let source = Column::f64(data.clone());
        for factor in [0.7, 0.9] {
            let actual = indicators::t3(&source, 3, factor, options, &mut budget).unwrap();
            if (volas_numeric::ieee::BAND_FLOOR..=volas_numeric::ieee::BAND_LIMIT).contains(&scale) {
                for (row, wanted) in raw::t3_pass(&data, 3, factor, &ws).unwrap().into_iter().enumerate() {
                    exact(&actual, row, (row >= 12).then_some(wanted));
                }
            } else {
                let codec = IndicatorCodec::new(
                    IndicatorKernel::Tillson { period: 3, vfactor: factor },
                    options,
                ).unwrap();
                let pass = codec.capture_pass(&[&source], 0, 0..data.len(), &[], &ws).unwrap();
                for row in 0..data.len() {
                    exact(&actual, row, pass.values.is_valid(row).then(|| pass.values.get_f64(row)));
                }
            }
        }
        for matype in [1, 3, 4, 6, 7, 8] {
            let kernel = raw::RecursivePpo::new(2, 4, matype).unwrap();
            let warmup = kernel.stages().0.into_iter().map(|stage| stage.lookback()).max().unwrap();
            let codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(kernel), options).unwrap();
            let actual = codec.column(&[&source], 0, &mut budget).unwrap();
            for (row, wanted) in kernel.pass(&data, 0, false, &ws).unwrap().into_iter().enumerate() {
                exact(&actual, row, (row >= warmup).then_some(wanted));
            }
        }
    }
}

#[test]
fn adaptive_averages_match_finite_arithmetic_and_hold_on_a_gap() {
    let data: Vec<_> = (0..70).map(|i| 20.0 + 0.5 * f64::from((i * 7) % 19)).collect();
    let source = Column::f64(data.clone());
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let ws = crate::raw::codec_test_support::workspace();
    let kama = indicators::kama(&source, 4, 0, options, &mut budget).unwrap();
    for (row, wanted) in raw::kama_pass(&data, 4, &ws).unwrap().into_iter().enumerate() {
        exact(&kama, row, (row >= 4).then_some(wanted));
    }
    let mut with_gap = data.clone();
    with_gap.insert(35, f64::NAN);
    let mut present = vec![true; with_gap.len()];
    present[35] = false;
    let source = samples(&with_gap, &present);
    let (mama, fama) = indicators::mama(&source, 0.5, 0.05, options, &mut budget).unwrap();
    let (want_mama, want_fama) = indicators::mama(&Column::f64(data.clone()), 0.5, 0.05, options, &mut budget).unwrap();
    exact(&mama, 35, None);
    exact(&fama, 35, None);
    for row in 32..data.len() {
        let physical = row + usize::from(row >= 35);
        exact(&mama, physical, Some(want_mama.get_f64(row)));
        exact(&fama, physical, Some(want_fama.get_f64(row)));
    }
}

#[test]
fn rsi_hilbert_and_directional_validate_their_actual_inputs_before_budget() {
    let price = Column::f64(vec![1.0, 2.0, f64::NAN]);
    let high = Column::f64(vec![2.0, 3.0, 4.0]);
    let low = Column::f64(vec![0.0, 1.0, 2.0]);
    let mut thin = MemoryBudget::with_cap(Some(0));
    assert!(matches!(indicators::rsi(&price, 2, raise(), &mut thin), Err(VolasError::Value(_))));
    assert!(matches!(indicators::ht_dcperiod(&price, raise(), &mut thin), Err(VolasError::Value(_))));
    assert!(matches!(indicators::adx(&high, &low, &price, 1, raise(), &mut thin), Err(VolasError::Value(_))));
    let mut budget = MemoryBudget::host_default();
    let adx = indicators::adx(&high, &low, &price, 1, IndicatorOptions::default(), &mut budget).unwrap();
    exact(&adx, 2, Some(100.0));
    let prior_nan = Column::f64(vec![1.0, f64::NAN, 3.0]);
    assert!(matches!(indicators::adx(&high, &low, &prior_nan, 1, raise(), &mut thin), Err(VolasError::Value(_))));
    let dense = Column::f64(vec![1.0, 2.0, 3.0]);
    assert!(matches!(indicators::rsi(&dense, 2, raise(), &mut thin), Err(VolasError::Memory(_))));
    assert!(matches!(indicators::ht_dcperiod(&dense, raise(), &mut thin), Err(VolasError::Memory(_))));
    assert_eq!(thin.committed(), 0);
}

#[test]
fn money_flow_and_obv_reject_nan_in_every_input_slot() {
    let price = Column::f64(vec![3.0, 3.0, 4.0]);
    let volume = Column::f64(vec![5.0, f64::NAN, 7.0]);
    let low = Column::f64(vec![1.0, 3.0, 2.0]);
    let high = Column::f64(vec![3.0, 3.0, 4.0]);
    let mut budget = MemoryBudget::host_default();
    assert!(matches!(indicators::obv(&price, &volume, raise(), &mut budget), Err(VolasError::Value(_))));
    assert!(matches!(indicators::ad(&high, &low, &price, &volume, raise(), &mut budget), Err(VolasError::Value(_))));
    let obv_prop = indicators::obv(&price, &volume, IndicatorOptions::default(), &mut budget).unwrap();
    let ad_prop = indicators::ad(&high, &low, &price, &volume, IndicatorOptions::default(), &mut budget).unwrap();
    for line in [&obv_prop, &ad_prop] {
        exact(line, 0, Some(5.0));
        assert!(line.is_valid(1) && line.get_f64(1).is_nan());
        assert!(line.is_valid(2) && line.get_f64(2).is_nan());
    }
    let clean_volume = Column::f64(vec![5.0, 6.0, 7.0]);
    let mut thin = MemoryBudget::with_cap(Some(0));
    assert!(matches!(indicators::obv(&price, &clean_volume, raise(), &mut thin), Err(VolasError::Memory(_))));
    assert!(matches!(indicators::ad(&high, &low, &price, &clean_volume, raise(), &mut thin), Err(VolasError::Memory(_))));
    let tail_nan = Column::f64(vec![5.0, 6.0, f64::NAN]);
    assert!(matches!(indicators::ad(&high, &low, &price, &tail_nan, raise(), &mut thin), Err(VolasError::Value(_))));
    assert!(matches!(indicators::obv(&price, &tail_nan, raise(), &mut thin), Err(VolasError::Value(_))));
    assert_eq!(thin.committed(), 0);
}

#[test]
fn indexed_precheck_validates_only_the_current_bound_checkpoint() {
    let data: Vec<_> = (0..72).map(|row| 20.0 + f64::from(row % 9)).collect();
    let high = Column::f64(data.iter().map(|value| value + 1.0).collect());
    let low = Column::f64(data.iter().map(|value| value - 1.0).collect());
    let volume = Column::f64(vec![2.0; data.len()]);
    let close = Column::f64(data);
    let ohlc = [&high, &low, &close];
    let traded = [&close, &volume];
    let price = [&close];
    let cases: [(IndicatorKernel, &[&Column]); 7] = [
        (IndicatorKernel::Directional { line: raw::DirectionalLine::Adxr, period: 4 }, &ohlc),
        (IndicatorKernel::Hilbert { line: raw::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: false }, &price),
        (IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::Obv), &traded),
        (IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::Pvt), &traded),
        (IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::Nvi), &traded),
        (IndicatorKernel::GainLoss(crate::metadata::GainLossCodec::rsi(4)), &price),
        (IndicatorKernel::Volatility(raw::VolatilityCodec::atr(4)), &ohlc),
    ];
    let storage = admits_workspace(1 << 22);
    for (kernel, columns) in cases {
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        let full = codec.capture_pass(columns, 11, 0..close.len(), &[], &storage).unwrap();
        let words = full.after;
        let strided: Vec<_> = words.iter().flat_map(|word| [*word, f64::NAN]).collect();
        let cursor = codec.inspect_words(words.len(), |i| strided[2 * i]).unwrap();
        assert_eq!(cursor.next_row, 11 + close.len());
        assert!(codec.inspect_words(words.len() - 1, |_| panic!("wrong width")).is_err());
        let other = IndicatorCodec::new(kernel, raise()).unwrap();
        assert!(other.inspect_words(words.len(), |i| strided[2 * i]).is_err());
    }
}

fn check_borrowed_columns(kernel: IndicatorKernel, inputs: &[&Column], options: IndicatorOptions) {
    let codec = IndicatorCodec::new(kernel, options).unwrap();
    let storage = admits_workspace(1 << 22);
    let origin = 71;
    let len = inputs[0].len();
    let width = codec.state_words_for_prefix(usize::MAX).unwrap();
    let full = codec.capture_pass(inputs, origin, 0..len, &[], &storage).unwrap();
    let column = codec.column(inputs, origin, &mut MemoryBudget::host_default()).unwrap();
    let mut current = vec![0.0; width];
    let mut candidate = vec![0.0; width];
    codec.write_words(&codec.start(origin, &storage).unwrap(), &mut current).unwrap();
    for row in 0..len {
        let values: Vec<_> = inputs.iter().map(|input| input.is_valid(row).then(|| input.get_f64(row))).collect();
        let mut indexed = vec![0.0; current.len() * 2];
        for (slot, word) in indexed.iter_mut().step_by(2).zip(&current) {
            *slot = *word;
        }
        assert_eq!(codec.inspect_words(width, |i| indexed[2 * i]).unwrap().next_row, origin + row);
        let expected = codec.capture(inputs, origin, 0..row + 1, &storage).unwrap();
        let result = super::unwrap_step(
            codec.advance_scalar_words(&current, &mut candidate, origin + row, &values.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), options.recursive_clock, &storage).unwrap(),
        );
        let mut expected_words = vec![0.0; width];
        codec.write_words(&expected, &mut expected_words).unwrap();
        assert!(candidate.iter().zip(expected_words).all(|(a, b)| a.to_bits() == b.to_bits()), "endpoint after row {row}");
        exact(&full.values, row, result);
        exact(&column, row, result);
        std::mem::swap(&mut current, &mut candidate);
    }
    assert!(current.iter().zip(full.after).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn joint_channel_observations_match_owned_indexed_and_borrowed_endpoints() {
    let close = samples(&[10.0, 12.0, 14.0, 16.0, 18.0], &[true, false, true, true, true]);
    let high = samples(&[f64::NAN, 13.0, 15.0, 17.0, 19.0], &[false, true, true, false, true]);
    let low = Column::f64(vec![f64::NAN, 11.0, 13.0, 15.0, 17.0]);
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..raise() };
        for volatility in [raw::VolatilityCodec::keltner(2, 2, 1.0, true), raw::VolatilityCodec::width(2, 2, 1.0)] {
            check_borrowed_columns(IndicatorKernel::Volatility(volatility), &[&high, &low, &close], options);
        }
    }
    let codec = IndicatorCodec::new(IndicatorKernel::Volatility(raw::VolatilityCodec::width(2, 2, 1.0)), raise()).unwrap();
    let storage = admits_workspace(1 << 20);
    let state = codec.capture(&[&high, &low, &close], 0, 0..1, &storage).unwrap();
    let mut current = vec![0.0; state.word_len()];
    let mut candidate = vec![12.0; state.word_len()];
    codec.write_words(&state, &mut current).unwrap();
    assert_eq!(codec.advance_scalar_words(&current, &mut candidate, 1, &[Some(f64::NAN), Some(11.0), None].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
        Clock::Observations, &storage).unwrap(), crate::resume::StepOutcome::Value(None));
    assert_eq!(codec.inspect_words(candidate.len(), |i| candidate[i]).unwrap().last_observation, None);
    candidate.fill(12.0);
    assert!(matches!(
        codec.advance_scalar_words(&current, &mut candidate, 1, &[Some(f64::NAN), Some(11.0), Some(12.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &storage),
        Err(VolasError::Value(_))
    ));
    assert!(candidate.iter().all(|word| *word == 12.0));
}

#[test]
fn volatility_checkpoints_preserve_an_actual_infinite_range_after_a_finite_bar() {
    let close = Column::f64(vec![10.0, 12.0, 14.0, 16.0, 18.0]);
    let high = Column::f64(vec![11.0, 13.0, 15.0, 17.0, 19.0]);
    let low = Column::f64(vec![9.0, 11.0, 13.0, f64::NEG_INFINITY, 17.0]);
    let kernel = IndicatorKernel::Volatility(raw::VolatilityCodec::keltner(2, 2, 1.0, false));
    let codec = IndicatorCodec::new(kernel.clone(), raise()).unwrap();
    let column = codec.column(&[&high, &low, &close], 0, &mut MemoryBudget::host_default()).unwrap();
    for (row, expected) in [None, None, Some(10.0), Some(f64::NEG_INFINITY), Some(f64::NEG_INFINITY)].into_iter().enumerate() {
        exact(&column, row, expected);
    }
    check_borrowed_columns(kernel, &[&high, &low, &close], raise());
    for volatility in [raw::VolatilityCodec::atr(2), raw::VolatilityCodec::supertrend(2, 1.0, false)] {
        check_borrowed_columns(IndicatorKernel::Volatility(volatility), &[&high, &low, &close], raise());
    }
}

#[test]
fn gain_loss_hilbert_direction_and_volume_keep_the_same_current_words() {
    let prices: Vec<_> = (0..70).map(|i| 8.0 + f64::from((i * 7) % 13)).collect();
    let price = Column::f64(prices.clone());
    let high = Column::f64(prices.iter().map(|v| v + 1.0).collect());
    let low = Column::f64(prices.iter().map(|v| v - 1.0).collect());
    let volume = Column::f64(prices.iter().rev().map(|v| v * 2.0).collect());
    let options = raise();
    for kernel in [
        IndicatorKernel::GainLoss(crate::metadata::GainLossCodec::rsi(3)),
        IndicatorKernel::GainLoss(crate::metadata::GainLossCodec::cmo(1)),
        IndicatorKernel::Hilbert { line: raw::HilbertLine::Sine, second: true },
        IndicatorKernel::Hilbert { line: raw::HilbertLine::TrendMode, second: false },
        IndicatorKernel::MovingAverage(raw::MaStage::new(3, 7).unwrap()),
        IndicatorKernel::MovingAverageDifference {
            fast: raw::MaStage::new(2, 1).unwrap(),
            slow: raw::MaStage::new(4, 4).unwrap(),
            signal: Some(raw::MaStage::new(3, 7).unwrap()),
            histogram: true,
        },
        IndicatorKernel::Tillson { period: 3, vfactor: 0.9 },
    ] {
        check_borrowed_columns(kernel, &[&price], options);
    }
    for line in [raw::DirectionalLine::Dx, raw::DirectionalLine::Adx] {
        check_borrowed_columns(IndicatorKernel::Directional { line, period: 3 }, &[&high, &low, &price], options);
    }
    for kind in [raw::CumulativeVolume::Obv, raw::CumulativeVolume::Pvt, raw::CumulativeVolume::Nvi, raw::CumulativeVolume::Pvi] {
        check_borrowed_columns(IndicatorKernel::CumulativeVolume(kind), &[&price, &volume], options);
    }
    for kind in [raw::CumulativeVolume::Ad, raw::CumulativeVolume::AdOsc { fast: 2, slow: 3 }] {
        check_borrowed_columns(IndicatorKernel::CumulativeVolume(kind), &[&high, &low, &price, &volume], options);
    }
    check_borrowed_columns(IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::Wad), &[&high, &low, &price], options);
}

#[test]
fn moving_average_signals_keep_finite_results_through_intermediate_overflow() {
    let mut apo = vec![-1.75e308; 25];
    apo.extend([1.75e308; 8]);
    let mut macd = vec![-1.7e308; 12];
    macd.extend([1.7e308, -1.7e308, 100.0]);
    let dma = vec![-1.7e308, -1.7e308, -1.7e308, -1.7e308, 1.7e308, f64::MIN_POSITIVE];
    let ma = |period, kind| raw::MaStage::new(period, kind).unwrap();
    let storage = admits_workspace(1 << 22);
    for (data, fast, slow, signal, row, expected) in [
        (apo, ma(3, 3), ma(6, 3), None, 27, 4.0096574344023345e307_f64),
        (macd, ma(1, 1), ma(10, 1), Some(ma(2, 1)), 13, 2.8099173553719006e307),
        (dma, ma(1, 0), ma(3, 0), Some(ma(2, 0)), 4, 1.1333333333333334e308),
    ] {
        let source = Column::f64(data);
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: false },
            IndicatorOptions::default()).unwrap();
        let result = codec.column(&[&source], 0, &mut MemoryBudget::host_default()).unwrap();
        let prefix = codec.capture_pass(&[&source], 0, 0..row, &[], &storage).unwrap();
        let mut restored = codec.restore(&prefix.after, &storage).unwrap();
        let continued = super::unwrap_step(
            codec.advance_row(&mut restored, row, &[Some(source.get_f64(row))], Clock::Observations, &storage).unwrap(),
        );
        assert!(result.is_valid(row));
        exact(&result, row, continued);
        let actual = continued.unwrap();
        assert!(actual.is_finite() && (actual / expected - 1.0).abs() <= 1e-12, "row {row}, {actual} vs {expected}");
    }
}

#[test]
fn cumulative_borrowed_step_respects_internal_raise_and_workspace_before_writing() {
    let flow = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::AdOsc { fast: 2, slow: 3 }), raise()).unwrap();
    let storage = admits_workspace(1 << 20);
    let mut state = flow.start(0, &storage).unwrap();
    flow.advance_row(&mut state, 0, &[Some(2.0), Some(0.0), Some(2.0), Some(f64::INFINITY)],
        Clock::Observations, &storage).unwrap();
    let mut current = vec![0.0; state.word_len()];
    let mut candidate = vec![12.0; state.word_len()];
    flow.write_words(&state, &mut current).unwrap();
    assert!(matches!(
        flow.advance_scalar_words(&current, &mut candidate, 1, &[Some(2.0), Some(0.0), Some(0.0), Some(f64::INFINITY)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
            Clock::Observations, &storage),
        Err(VolasError::Value(_))
    ));
    assert!(candidate.iter().all(|word| *word == 12.0));

    let ad = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(raw::CumulativeVolume::Ad), raise()).unwrap();
    let state = ad.start(0, &storage).unwrap();
    let mut current = vec![0.0; state.word_len()];
    let mut candidate = vec![12.0; state.word_len()];
    ad.write_words(&state, &mut current).unwrap();
    let prices = [Some(f64::MAX), Some(-f64::MAX), Some(f64::MAX / 2.0), Some(1.0)];
    assert!(matches!(
        ad.advance_scalar_words(&current, &mut candidate, 0, &prices.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &admits_workspace(0)),
        Err(VolasError::Memory(_))
    ));
    assert!(candidate.iter().all(|word| *word == 12.0));
    assert_eq!(ad.advance_scalar_words(&current, &mut candidate, 0, &prices.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &storage).unwrap(), crate::resume::StepOutcome::Value(Some(0.5)));
}

#[test]
fn mixed_difference_retains_the_finite_leg_residual() {
    let data = Column::f64(vec![1.0_f64.next_up(), 1.0]);
    let fast = raw::MaStage::new(2, 1).unwrap();
    let slow = raw::MaStage::new(2, 0).unwrap();
    let kernel = IndicatorKernel::MovingAverageDifference { fast, slow, signal: None, histogram: false };
    let codec = IndicatorCodec::new(kernel, raise()).unwrap();
    let line = codec.column(&[&data], 0, &mut MemoryBudget::host_default()).unwrap();
    exact(&line, 0, None);
    exact(&line, 1, Some(-f64::EPSILON * 0.5));
}

#[test]
fn borrowed_mixed_signal_rolls_back_all_stages_on_internal_raise() {
    let fast = raw::MaStage::new(1, 0).unwrap();
    let slow = raw::MaStage::new(2, 1).unwrap();
    let signal = raw::MaStage::new(2, 0).unwrap();
    let options = raise();
    let kernel = IndicatorKernel::MovingAverageDifference { fast, slow, signal: Some(signal), histogram: false };
    let codec = IndicatorCodec::new(kernel, options).unwrap();
    let storage = admits_workspace(1 << 22);
    let prefix = Column::f64(vec![1.0, 2.0]);
    let full = Column::f64(vec![1.0, 2.0, 3.0]);
    let pass = codec.capture_pass(&[&prefix], 0, 0..2, &[], &storage).unwrap();
    let expected = codec.capture_pass(&[&full], 0, 0..3, &[], &storage).unwrap();
    let nodes = codec.ring_node_count().unwrap();
    assert_eq!(nodes, 3);
    let mut layouts = vec![RingLayout::default(); nodes];
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit("signal endpoints", 0, required * 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();
    let mut seeds = vec![RingSeed::default(); nodes];
    codec.seed_ring(&pass.after, &mut seeds).unwrap();
    let mut ring = RingBuffer::open(
        &layouts,
        &seeds,
        pass.after.len(),
        |snapshot, out| write_ring_state(snapshot, 0..3, out),
        &mut reservation,
    )
    .unwrap()
    .unwrap();
    let snapshot_words = |r: &RingBuffer| {
        let mut out = vec![0.0; r.snapshot_len(RingRow::Last)];
        r.write_snapshot(RingRow::Last, &mut out).unwrap();
        out
    };
    let before = snapshot_words(&ring);
    let attempt = |ring: &mut RingBuffer, price| -> volas_core::Result<Option<f64>> {
        let resident = ring.allocated_bytes();
        let next_words = codec.state_words_for_prefix(usize::MAX)?;
        let outcome = {
            let mut s = ring.step(RingRow::Last, next_words);
            let outcome = codec.advance_scalar_ring(&mut s, 0, 2, &[Some(price)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &storage, resident)?;
            assert!(s.prepare());
            outcome
        };
        assert!(ring.commit_staged());
        Ok(super::unwrap_step(outcome))
    };
    assert!(matches!(attempt(&mut ring, f64::INFINITY), Err(VolasError::Value(_))));
    assert_eq!(snapshot_words(&ring), before);
    let result = attempt(&mut ring, 3.0).unwrap();
    assert_eq!(result, Some(expected.values.get_f64(2)));
}

#[test]
fn stochastic_warmup_and_skipped_close_restore_each_stage_at_every_split() {
    let high = Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0, 13.0, 12.0, 11.0]);
    let low = Column::f64(vec![2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 3.0]);
    let close = samples(&[f64::NAN, 7.0, 8.0, 9.0, 10.0, 9.0, 8.0, 7.0],
        &[true, true, false, true, true, true, true, true]);
    let homes = [&high, &low, &close];
    let storage = admits_workspace(1 << 22);
    for kernel in [
        IndicatorKernel::Stochastic {
            period: 3,
            stages: [Some(raw::MaStage::new(2, 0).unwrap()), Some(raw::MaStage::new(2, 1).unwrap())],
            rsi_period: None,
        },
        IndicatorKernel::StochasticMomentum { period: 3, smoothing: 2, signal: Some(2) },
    ] {
        let strict = IndicatorCodec::new(kernel.clone(), raise()).unwrap();
        assert!(matches!(strict.column(&homes, 80, &mut MemoryBudget::host_default()), Err(VolasError::Value(_))));
        let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
        let expected = codec.column(&homes, 80, &mut MemoryBudget::host_default()).unwrap();
        for split in 0..close.len() {
            let pass = codec.capture_pass(&homes, 80, 0..split, &[], &storage).unwrap();
            let mut restored = codec.restore(&pass.after, &storage).unwrap();
            let mut seeds = vec![RingSeed::default(); codec.ring_node_count().unwrap()];
            let seeded = codec.seed_ring(&pass.after, &mut seeds);
            assert_eq!(seeded.is_ok(), pass.after.len() == codec.ring_state_words().unwrap());
            for row in split..close.len() {
                let inputs = homes.map(|column| column.is_valid(row).then(|| column.get_f64(row)));
                let value = super::unwrap_step(
                    codec.advance_row(&mut restored, 80 + row, &inputs, Clock::Observations, &storage).unwrap(),
                );
                exact(&expected, row, value);
            }
        }
    }
}

#[test]
fn macd_observes_both_seeds_and_projects_at_the_slow_boundary() {
    let close = samples(&[1.0, 10.0, 0.0, 100.0, 1000.0], &[true, true, false, true, true]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let main = indicators::macd(&close, 2, 3, options, &mut budget).unwrap();
    exact(&main, 2, None);
    exact(&main, 3, Some(31.5));
    exact(&main, 4, Some(171.0));

    let signal = indicators::macd_signal(&close, 3, 2, 2, options, &mut budget).unwrap();
    let histogram = indicators::macd_histogram(&close, 2, 3, 2, options, &mut budget).unwrap();
    exact(&signal, 3, None);
    exact(&signal, 4, Some(101.25));
    exact(&histogram, 4, Some(69.75));
    check_borrowed_columns(IndicatorKernel::Macd { fast: 2, slow: 3, signal: Some(2), histogram: true },
        &[&close], options);
}

#[test]
fn true_range_uses_the_previous_close_on_its_window_clock() {
    let close = samples(&[10.0, 0.0, 14.0, f64::NAN], &[true, false, true, true]);
    let high = Column::f64(vec![f64::NAN, 15.0, 16.0, 18.0]);
    let low = Column::f64(vec![f64::NAN, 13.0, 15.0, 17.0]);
    let inputs = [&high, &low, &close];
    for (clock, at_gap, after_gap) in [(Clock::Positions, Some(5.0), None), (Clock::Observations, None, Some(6.0))] {
        let options = IndicatorOptions { window_clock: clock, ..raise() };
        let actual = indicators::tr(&high, &low, &close, options, &mut MemoryBudget::host_default()).unwrap();
        for (row, expected) in [None, at_gap, after_gap, Some(4.0)].into_iter().enumerate() {
            exact(&actual, row, expected);
        }
        check_borrowed_columns(IndicatorKernel::TrueRange, &inputs, options);
    }
}

#[test]
fn candle_registry_and_increase_keep_column_validity() {
    use indicators::CandleColumnPattern;
    let (pattern, reach) = indicators::candle_column_pattern("morningstar").unwrap();
    let CandleColumnPattern::Penetration { f, default } = pattern else {
        panic!("morningstar has a penetration parameter");
    };
    assert_eq!((reach, default), (12, 0.3));
    assert!(indicators::candle_column_pattern("missing pattern").is_none());
    let input = Column::f64(vec![1.0; 15]);
    let mut budget = MemoryBudget::host_default();
    let from_registry = f(&input, &input, &input, &input, default, 0, raise(), &mut budget).unwrap();
    let direct = indicators::cdl_morningstar(&input, &input, &input, &input, default, 0, raise(), &mut budget).unwrap();
    for row in 0..input.len() {
        exact(&from_registry, row, direct.is_valid(row).then(|| direct.get_f64(row)));
    }

    let base = 1_i64 << 53;
    let validity = Validity::from_valid_iter(6, [true, true, true, false, true, true]).unwrap();
    let values = Column::i64_with(vec![base, base + 1, base + 2, 0, base + 3, base + 2], validity).unwrap();
    let output = indicators::increase(&values, 2, 1, IndicatorOptions::default(), &mut budget).unwrap();
    assert_eq!(output.as_bool().unwrap(), &[false, false, true, false, true, false]);
    assert_eq!((0..6).map(|row| output.is_valid(row)).collect::<Vec<_>>(),
        [false, false, true, false, true, true]);
    let pos_opts = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let pos_out = indicators::increase(&values, 2, 1, pos_opts, &mut budget).unwrap();
    assert_eq!(pos_out.as_bool().unwrap(), &[false, false, true, false, false, false]);
    assert_eq!((0..6).map(|row| pos_out.is_valid(row)).collect::<Vec<_>>(),
        [false, false, true, false, false, true]);
}

#[test]
fn typed_windows_retain_absolute_indices_and_derived_statistic_warmup() {
    use indicators::LinregLine;

    let close = Column::f64(vec![1.0, 2.0, 4.0, 8.0, 8.0]);
    let volume = Column::f64(vec![1.0, 2.0, 3.0, 0.0, 0.0]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let extrema = indicators::maxindex(&close, 2, 70, options, &mut budget).unwrap();
    exact(&extrema, 0, None);
    exact(&extrema, 2, Some(72.0));
    exact(&extrema, 4, Some(74.0));

    let vwma = indicators::vwma(&close, &volume, 2, 70, options, &mut budget).unwrap();
    exact(&vwma, 1, Some(5.0 / 3.0));
    exact(&vwma, 3, Some(4.0));
    exact(&vwma, 4, Some(f64::NAN));

    let hv = indicators::hv(&close, 2, 1.0, 70, options, &mut budget).unwrap();
    exact(&hv, 1, None);
    exact(&hv, 2, Some(0.0));

    let linear = Column::f64(vec![5.0, 7.0, 9.0, 11.0]);
    let forecast = indicators::tsf(&linear, 3, 70, options, &mut budget).unwrap();
    exact(&forecast, 1, None);
    exact(&forecast, 2, Some(11.0));
    let reg = IndicatorCodec::new(IndicatorKernel::LinearRegression { period: 3, line: LinregLine::Forecast }, options).unwrap();
    let storage = admits_workspace(1 << 21);
    let prefix = reg.capture_pass(&[&linear], 70, 0..3, &[], &storage).unwrap();
    let mut restored = reg.restore(&prefix.after, &storage).unwrap();
    let next = reg.advance_scalar_row(&mut restored, 73, &[Scalar::I32(11)], Clock::Observations, &storage).unwrap();
    assert_eq!(next, crate::resume::StepOutcome::Value(Some(13.0)));
}


#[test]
fn recursive_ppo_matches_contiguous_extremes_after_a_gap_and_restore() {
    let options = IndicatorOptions { window_clock: Clock::Observations, ..IndicatorOptions::default() };
    let storage = admits_workspace(1 << 23);
    let mut budget = MemoryBudget::host_default();
    for scale in [f64::from_bits(1), f64::MAX / 32.0] {
        let data: Vec<_> = (0..90).map(|i| f64::from(i % 11 + 1) * scale).collect();
        let dense = Column::f64(data.clone());
        let mut sparse = data;
        sparse.insert(32, 0.0);
        let mut valid = [true; 91];
        valid[32] = false;
        let sparse = samples(&sparse, &valid);
        for matype in [1, 3, 4, 6, 7, 8] {
            let kernel = raw::RecursivePpo::new(2, 4, matype).unwrap();
            let codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(kernel), options).unwrap();
            let baseline = codec.column(&[&dense], 0, &mut budget).unwrap();
            let state = codec.capture(&[&sparse], 0, 0..33, &storage).unwrap();
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut words).unwrap();
            let mut resumed = codec.restore(&words, &storage).unwrap();
            for row in 33..sparse.len() {
                let actual = super::unwrap_step(
                    codec.advance_row(
                        &mut resumed, row, &[Some(sparse.get_f64(row))], Clock::Observations, &storage,
                    ).unwrap(),
                );
                assert_eq!(actual.map(f64::to_bits), baseline.is_valid(row - 1).then(|| baseline.get_f64(row - 1).to_bits()),
                    "type {matype}, scale {scale}, row {row}");
            }
        }
    }
}

#[test]
fn mixed_average_difference_retains_residual_through_the_sma_signal() {
    let fast = raw::MaStage::new(2, 1).unwrap();
    let slow = raw::MaStage::new(3, 0).unwrap();
    let signal = Some(raw::MaStage::new(2, 0).unwrap());
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: false }, raise(),
    ).unwrap();
    let storage = admits_workspace(1 << 22);
    let input = Column::f64(vec![0.0, 0.0, 3.0, 5.0]);
    let expected = 7.0_f64 / 6.0; // The two exact differences are 1 and 4/3.
    let pass = codec.capture_pass(&[&input], 0, 0..4, &[3], &storage).unwrap();
    let dense = codec.column(&[&input], 0, &mut MemoryBudget::host_default()).unwrap();
    let prefix = codec.capture(&[&input], 0, 0..3, &storage).unwrap();
    let mut words = vec![0.0; prefix.word_len()];
    codec.write_words(&prefix, &mut words).unwrap();
    let mut state = codec.restore(&words, &storage).unwrap();
    exact(&pass.values, 3, Some(expected));
    exact(&dense, 3, Some(expected));
    assert_eq!(
        super::unwrap_step(codec.advance_row(&mut state, 3, &[Some(5.0)], Clock::Observations, &storage).unwrap())
            .map(f64::to_bits),
        Some(expected.to_bits()),
    );
}

#[test]
fn mixed_average_difference_preserves_weighted_and_triangular_signal_remainders() {
    let fast = raw::MaStage::new(2, 1).unwrap();
    let slow = raw::MaStage::new(3, 0).unwrap();
    let storage = admits_workspace(1 << 22);
    let input = Column::f64(vec![0.0, 0.0, 3.0, 5.0, 7.0]);
    // The unrounded input differences are 1, 4/3, and 1.
    for (kind, period, row, expected) in [(2, 2, 3, 11.0 / 9.0), (5, 3, 4, 7.0 / 6.0)] {
        let signal = raw::MaStage::new(period, kind);
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: false }, raise(),
        ).unwrap();
        let pass = codec.capture_pass(&[&input], 0, 0..row + 1, &[row], &storage).unwrap();
        let dense = codec.column(&[&input], 0, &mut MemoryBudget::host_default()).unwrap();
        let mut state = codec.restore(pass.points.at(row).unwrap(), &storage).unwrap();
        exact(&pass.values, row, Some(expected));
        exact(&dense, row, Some(expected));
        assert_eq!(
            super::unwrap_step(codec.advance_row(&mut state, row, &[Some(input.get_f64(row))], Clock::Observations, &storage).unwrap())
                .map(f64::to_bits),
            Some(expected.to_bits()),
        );
    }
}

#[test]
fn mixed_signal_rounds_after_accumulating_below_the_subnormal_unit() {
    let quantum = f64::from_bits(1);
    let input = Column::f64(vec![0.0, quantum, 3.0 * quantum]);
    let fast = raw::MaStage::new(1, 0).unwrap();
    let slow = raw::MaStage::new(2, 1).unwrap();
    let signal = raw::MaStage::new(2, 0);
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: false }, raise(),
    ).unwrap();
    let storage = admits_workspace(1 << 22);
    let pass = codec.capture_pass(&[&input], 0, 0..3, &[2], &storage).unwrap();
    let mut state = codec.restore(pass.points.at(2).unwrap(), &storage).unwrap();
    // 1/2 and about 5/6 of a quantum average to above the rounding midpoint.
    exact(&pass.values, 2, Some(quantum));
    let resumed = super::unwrap_step(
        codec.advance_row(&mut state, 2, &[Some(3.0 * quantum)], Clock::Observations, &storage).unwrap(),
    );
    assert_eq!(resumed.map(f64::to_bits), Some(quantum.to_bits()));
}

#[test]
fn mixed_kama_signal_keeps_wide_differences_across_a_checkpoint() {
    let storage = admits_workspace(1 << 22);
    let fast = raw::MaStage::new(1, 0).unwrap();
    let slow = raw::MaStage::new(3, 0).unwrap();
    let signal = raw::MaStage::new(4, 6);
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference { fast, slow, signal, histogram: false }, raise(),
    ).unwrap();
    let mut prices = vec![0.0; 5];
    prices.extend([-f64::MAX, -f64::MAX, f64::MAX]);
    let low = 2.0_f64.powi(-1012);
    let step = f64::from_bits(1 << 12);
    prices.extend((0..40).map(|i| low + f64::from(i % 2) * step));
    let scaled = Column::f64(prices.iter().map(|price| price * 0.25).collect());
    let prices = Column::f64(prices);
    let pass = codec.capture_pass(&[&prices], 0, 0..prices.len(), &[8], &storage).unwrap();
    let expected = codec.column(&[&scaled], 0, &mut MemoryBudget::host_default()).unwrap();
    let mut state = codec.restore(pass.points.at(8).unwrap(), &storage).unwrap();
    for row in 8..prices.len() {
        let observed = super::unwrap_step(
            codec.advance_row(&mut state, row, &[Some(prices.get_f64(row))], Clock::Observations, &storage).unwrap(),
        );
        exact(&pass.values, row, observed);
        if expected.is_valid(row) {
            assert_eq!(observed.unwrap().to_bits(), (4.0 * expected.get_f64(row)).to_bits());
        }
    }
}

#[test]
fn increase_treats_valid_nan_comparison_as_false_not_na() {
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();

    let values = Column::f64(vec![1.0, 2.0, f64::NAN]);
    let out = indicators::increase(&values, 1, 1, options, &mut budget).unwrap();
    let actual: Vec<Option<bool>> = (0..out.len())
        .map(|row| out.is_valid(row).then(|| out.as_bool().unwrap()[row]))
        .collect();
    assert_eq!(actual, vec![None, Some(true), Some(false)]);

    let kleene = Column::f64(vec![1.0, f64::NAN, 2.0, 3.0]);
    let out = indicators::increase(&kleene, 2, 1, options, &mut budget).unwrap();
    let actual: Vec<Option<bool>> = (0..out.len())
        .map(|row| out.is_valid(row).then(|| out.as_bool().unwrap()[row]))
        .collect();
    assert_eq!(actual, vec![None, Some(false), Some(false), Some(false)]);
}

#[test]
fn mass_index_batch_matches_codec_under_position_window_clock() {
    let high_values: Vec<f64> = (0..20).map(|i| 10.0 + i as f64).collect();
    let low_values: Vec<f64> = (0..20).map(|i| 8.0 + 0.5 * i as f64).collect();
    let present: Vec<bool> = (0..20).map(|i| i != 17).collect();
    let high = samples(&high_values, &present);
    let low = samples(&low_values, &present);
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let mut budget = MemoryBudget::host_default();

    let batch = indicators::mass_index(&high, &low, 2, 0, options, &mut budget).unwrap();
    let codec = IndicatorCodec::new(IndicatorKernel::MassIndex { period: 2 }, options)
        .unwrap()
        .column(&[&high, &low], 0, &mut budget)
        .unwrap();
    assert_eq!(batch.len(), codec.len());
    for row in 0..batch.len() {
        exact(&batch, row, codec.is_valid(row).then(|| codec.get_f64(row)));
    }
    assert!(!batch.is_valid(18));
}

#[test]
fn cdp_and_pivot_points_follow_observation_clock_by_default() {
    let high = samples(&[10.0, 11.0, 0.0, 12.0], &[true, true, false, true]);
    let low = samples(&[8.0, 9.0, 0.0, 10.0], &[true, true, false, true]);
    let close = samples(&[9.0, 10.0, 0.0, 11.0], &[true, true, false, true]);
    let mut budget = MemoryBudget::host_default();

    let observed = IndicatorOptions::default();
    let cdp_obs = indicators::cdp(&high, &low, &close, indicators::CdpLine::Cdp, observed, &mut budget).unwrap();
    let pp_obs = indicators::pivot_points(&high, &low, &close, indicators::PivotLine::Pp, observed, &mut budget).unwrap();
    for (row, expected) in [None, Some(9.0), None, Some(10.0)].into_iter().enumerate() {
        exact(&cdp_obs, row, expected);
        exact(&pp_obs, row, expected);
    }

    // Under Clock::Positions, prior-bar levels read row - 1 directly (matching shift(1)).
    let positioned = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let cdp_pos = indicators::cdp(&high, &low, &close, indicators::CdpLine::Cdp, positioned, &mut budget).unwrap();
    let pp_pos = indicators::pivot_points(&high, &low, &close, indicators::PivotLine::Pp, positioned, &mut budget).unwrap();
    for (row, expected) in [None, Some(9.0), Some(10.0), None].into_iter().enumerate() {
        exact(&cdp_pos, row, expected);
        exact(&pp_pos, row, expected);
    }

    // Under NanPolicy::Raise, reading a prior NaN reports the offending input row (matching batch_absolute_rows).
    let nan_high = Column::f64(vec![f64::NAN, 11.0]);
    let ok_low = Column::f64(vec![8.0, 9.0]);
    let ok_close = Column::f64(vec![9.0, 10.0]);
    let err = indicators::cdp(&nan_high, &ok_low, &ok_close, indicators::CdpLine::Cdp, raise(), &mut budget).unwrap_err();
    assert!(matches!(&err, VolasError::Value(msg) if msg.ends_with("at row 0")), "{err}");
}

#[test]
fn efi_honors_recursive_clock_positions_across_na_gap() {
    let close = samples(&[0.0, 1.0, 4.0, 9.0, 0.0, 18.0], &[true, true, true, true, false, true]);
    let volume = samples(&[1.0, 1.0, 1.0, 1.0, 0.0, 1.0], &[true, true, true, true, false, true]);
    let mut budget = MemoryBudget::host_default();

    let observed = IndicatorOptions::default();
    let efi_obs = indicators::efi(&close, &volume, 3, observed, &mut budget).unwrap();
    exact(&efi_obs, 3, Some(3.0));
    exact(&efi_obs, 4, None);
    exact(&efi_obs, 5, Some(6.0));

    let positioned = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let efi_pos = indicators::efi(&close, &volume, 3, positioned, &mut budget).unwrap();
    exact(&efi_pos, 3, Some(3.0));
    exact(&efi_pos, 4, None);
    exact(&efi_pos, 5, Some(7.0));
}

#[path = "na_model_composites/codec_contracts.rs"]
mod codec_contracts;
