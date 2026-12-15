use volas_compute::{indicators, kernels, window};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, ReductionOptions, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};
use window::{WindowMetric, WindowRequest};

fn samples(values: &[f64], present: &[bool]) -> Column {
    Column::f64_with(values.to_vec(), Validity::from_valid_iter(values.len(), present.iter().copied()).unwrap()).unwrap()
}

fn assert_f64(output: &Column, expected: &[Option<f64>]) {
    let payload = output.as_f64().unwrap();
    assert_eq!(payload.len(), expected.len());
    for (row, expect) in expected.iter().enumerate() {
        assert_eq!(output.is_valid(row), expect.is_some(), "validity at row {row}");
        if let Some(want) = *expect {
            let got = payload[row];
            assert!(
                (want.is_nan() && got.is_nan())
                    || got.to_bits() == want.to_bits()
                    || (got.is_finite() && want.is_finite() && (got - want).abs() <= 4.0 * f64::EPSILON * want.abs()),
                "payload at row {row}: {got} vs {want}",
            );
        }
    }
}

#[test]
fn first_observation_ewm_displays_its_estimate_in_the_gap() {
    let data = samples(&[1.0, f64::NAN, 3.0, 4.0], &[true, false, true, true]);
    for (clock, expected, technical_expected) in [
        (Clock::Observations, [Some(1.0), Some(1.0), Some(2.0), Some(3.0)], [None, Some(2.0), Some(3.0)]),
        (Clock::Positions, [Some(1.0), Some(1.0), Some(2.5), Some(3.25)], [None, Some(7.0 / 3.0), Some(19.0 / 6.0)]),
    ] {
        let actual = window::ewm_mean(
            &data, 0.5, false, clock, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default(),
        ).unwrap();
        assert_f64(&actual, &expected);
        let options = IndicatorOptions { recursive_clock: clock, ..IndicatorOptions::default() };
        let technical = kernels::ewma_with_init(&data, 2, 1.0, options, &mut MemoryBudget::host_default()).unwrap();
        let [gap, resumed, next] = technical_expected;
        assert_f64(&technical, &[Some(1.0), gap, resumed, next]);
    }
}

#[test]
fn periodic_ema_and_wilder_seed_with_the_period_mean_and_continue_after_a_gap() {
    let data = samples(&[1.0, 3.0, 5.0, f64::INFINITY, 9.0], &[true, true, true, false, true]);
    for (clock, ema, wilder) in [
        (Clock::Observations, 6.0, 5.0),
        (Clock::Positions, 7.0, 39.0 / 7.0),
    ] {
        let options = IndicatorOptions { recursive_clock: clock, ..IndicatorOptions::default() };
        let mut budget = MemoryBudget::host_default();
        let actual = kernels::ema_seeded(&data, 3, options, &mut budget).unwrap();
        assert_f64(&actual, &[None, None, Some(3.0), None, Some(ema)]);
        let actual = kernels::wilder(&data, 3, options, &mut budget).unwrap();
        assert_f64(&actual, &[None, None, Some(3.0), None, Some(wilder)]);
    }
}

#[test]
fn recursive_nan_policy_keeps_poison_separate_from_gap_and_seed() {
    let data = Column::f64(vec![1.0, f64::NAN, 3.0, 4.0]);
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();
    let actual = kernels::ema_seeded(&data, 2, options, &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(f64::NAN), Some(f64::NAN), Some(f64::NAN)]);
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
    let actual = kernels::ema_seeded(&data, 2, omit, &mut budget).unwrap();
    assert_f64(&actual, &[None, None, Some(2.0), Some(10.0 / 3.0)]);
    let actual = window::ewm_mean(&data, 0.5, false, Clock::Observations, 1, NanPolicy::Propagate, &mut budget).unwrap();
    assert_f64(&actual, &[Some(1.0), Some(f64::NAN), Some(f64::NAN), Some(f64::NAN)]);
    let committed = budget.committed();
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..options };
    assert!(matches!(kernels::ema_seeded(&data, 2, raise, &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), committed);
}

#[test]
fn rolling_and_technical_windows_use_their_respective_clock_and_bollinger_shares_it() {
    let data = samples(&[1.0, 2.0, f64::NAN, 4.0, 5.0], &[true, true, false, true, true]);
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();
    let positions = IndicatorOptions { window_clock: Clock::Positions, ..options };
    let expected_positions = [None, Some(1.5), None, None, Some(4.5)];
    let expected_observations = [None, Some(1.5), None, Some(3.0), Some(4.5)];
    let rolling = window::mean(&data, 2, 2, ReductionOptions::default(), &mut budget).unwrap();
    assert_f64(&rolling, &expected_positions);
    for (opts, expected) in [(options, expected_observations), (positions, expected_positions)] {
        assert_f64(&kernels::sma(&data, 2, 0, opts, &mut budget).unwrap(), &expected);
        assert_f64(&kernels::sma(&data, 2, 0, opts, &mut budget).unwrap(), &expected);
        let observation = opts.window_clock == Clock::Observations;
        let upper = indicators::boll_upper(&data, 2, 2.0, 0, opts, &mut budget).unwrap();
        let lower = indicators::boll_lower(&data, 2, 2.0, 0, opts, &mut budget).unwrap();
        let width = indicators::bbw(&data, 2, 0, opts, &mut budget).unwrap();
        assert_f64(&upper, &[None, Some(2.5), None, observation.then_some(5.0), Some(5.5)]);
        assert_f64(&lower, &[None, Some(0.5), None, observation.then_some(1.0), Some(3.5)]);
        assert_f64(&width, &[None, Some(4.0 / 3.0), None, observation.then_some(4.0 / 3.0), Some(4.0 / 9.0)]);
    }
}

#[test]
fn lowered_minimum_reads_present_slots_at_a_missing_label_and_center_keeps_labels() {
    let data = samples(&[1.0, 2.0, f64::NAN, 4.0, 5.0], &[true, true, false, true, true]);
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::host_default();
    let trailing = window::mean(&data, 2, 1, options, &mut budget).unwrap();
    assert_f64(&trailing, &[Some(1.0), Some(1.5), Some(2.0), Some(4.0), Some(4.5)]);
    let centred = WindowRequest::Trailing { window: 3, min_periods: 1, center: true, metric: WindowMetric::Mean, options }
        .run(&data, None, &mut budget).unwrap();
    assert_f64(&centred, &[Some(1.5), Some(1.5), Some(3.0), Some(4.5), Some(4.5)]);
    let expanding = window::mean(&data, usize::MAX, 1, options, &mut budget).unwrap();
    assert_f64(&expanding, &[Some(1.0), Some(1.5), Some(1.5), Some(7.0 / 3.0), Some(3.0)]);
}

#[test]
fn count_uses_validity_for_nan_and_both_infinity_signs() {
    let data = samples(
        &[1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY, 0.0],
        &[true, true, true, true, false],
    );
    let actual = window::count(&data, 2, 1, false, &mut MemoryBudget::host_default()).unwrap();
    assert!(actual.validity().bitmap().is_none());
    assert_eq!(actual.as_i64().unwrap(), &[1, 2, 2, 2, 1]);
}

#[test]
fn ddof_counts_only_joint_participants() {
    let x = samples(&[1.0, 2.0, f64::NAN, 4.0], &[true, true, false, true]);
    let y = samples(&[2.0, f64::NAN, 6.0, 8.0], &[true, false, true, true]);
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::host_default();
    let actual = window::var(&x, 2, 1, 1, options, &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(0.5), None, None]);
    let actual = window::cov(&x, &y, 4, 1, 1, options, &mut budget).unwrap();
    assert_f64(&actual, &[None, None, None, Some(9.0)]);
}

#[test]
fn finite_windows_recover_as_nan_and_infinities_leave() {
    let data = Column::f64(vec![1.0, 2.0, f64::NAN, 4.0, 5.0]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let actual = kernels::sma(&data, 2, 0, options, &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(1.5), Some(f64::NAN), Some(f64::NAN), Some(4.5)]);
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
    let actual = kernels::sma(&data, 2, 0, omit, &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(1.5), None, Some(3.0), Some(4.5)]);
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..options };
    assert!(matches!(kernels::sma(&data, 2, 0, raise, &mut budget), Err(VolasError::Value(_))));
    let committed = budget.committed();
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    assert!(matches!(window::mean(&data, 2, 2, raise, &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), committed);

    for (first, second, middle) in [
        (1.0, f64::INFINITY, f64::INFINITY),
        (f64::INFINITY, f64::NEG_INFINITY, f64::NAN),
    ] {
        let data = Column::f64(vec![first, second, 3.0, 4.0]);
        let actual = kernels::sma(&data, 2, 0, options, &mut budget).unwrap();
        assert_f64(&actual, &[None, Some(middle), Some(second), Some(3.5)]);
    }
}

#[test]
fn exact_finite_overflow_is_a_valid_projection_and_does_not_poison_the_next_window() {
    let data = Column::f64(vec![f64::MAX, f64::MAX, -f64::MAX, 1.0]);
    let mut budget = MemoryBudget::host_default();
    let actual = window::sum(&data, 2, 2, ReductionOptions::default(), &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(f64::INFINITY), Some(0.0), Some(-f64::MAX)]);
    let actual = kernels::sma(&data, 2, 0, IndicatorOptions::default(), &mut budget).unwrap();
    assert_f64(&actual, &[None, Some(f64::MAX), Some(0.0), Some(-f64::MAX / 2.0)]);
}

#[test]
fn invalid_period_and_operand_errors_precede_budget_and_pair_masks_hide_unused_values() {
    let unreadable = Column::str(vec!["x".into()]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(Some(0));
    assert!(matches!(kernels::ema_seeded(&unreadable, 0, options, &mut budget), Err(VolasError::Value(_))));
    assert!(matches!(kernels::ema_seeded(&unreadable, 2, options, &mut budget), Err(VolasError::DType(_))));
    assert_eq!(budget.committed(), 0);

    let x = Column::f64(vec![1.0, f64::NAN, 4.0]);
    let y = samples(&[2.0, f64::NAN, 8.0], &[true, false, true]);
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let request = WindowRequest::Trailing { window: 3, min_periods: 2, center: false, metric: WindowMetric::Cov(1), options };
    assert!(matches!(request.run(&x, None, &mut budget), Err(VolasError::Value(_))));
    assert!(matches!(request.run(&x, Some(&Column::f64(vec![2.0])), &mut budget), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), 0);
    assert_f64(&request.run(&x, Some(&y), &mut MemoryBudget::host_default()).unwrap(), &[None, None, Some(9.0)]);
}

fn admitted_math(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("indicator test workspace", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    workspace
}

fn exact_row(column: &Column, row: usize, result: Option<f64>) {
    assert_eq!(column.is_valid(row), result.is_some(), "validity at row {row}");
    if let Some(value) = result {
        let expected = column.get_f64(row);
        if expected.is_nan() { assert!(value.is_nan()); }
        else { assert_eq!(expected.to_bits(), value.to_bits(), "value at row {row}"); }
    }
}

#[test]
fn smoothing_capture_restores_every_warmup_ready_and_poison_endpoint() {
    use volas_compute::metadata::SmoothingCodec;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let input = [Some(1.0), None, Some(3.0), Some(5.0), None, Some(9.0), Some(f64::NAN), Some(7.0)];
    let source = samples(&input.map(|x| x.unwrap_or(f64::NAN)), &input.map(|x| x.is_some()));
    let workspace = admitted_math(1 << 20);
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { recursive_clock: clock, ..IndicatorOptions::default() };
        for kernel in [SmoothingCodec::ema(3), SmoothingCodec::wilder(3)] {
            let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(kernel), options).unwrap();
            let marks: Vec<_> = (1..=source.len()).collect();
            let origin = 410;
            let full = codec.capture_pass(&[&source], origin, 0..source.len(), &marks, &workspace).unwrap();
            for split in 0..=source.len() {
                let prefix = codec.capture(&[&source], origin, 0..split, &workspace).unwrap();
                let mut words = vec![0.0; prefix.word_len()];
                codec.write_words(&prefix, &mut words).unwrap();
                if split != 0 {
                    assert_eq!(words.as_slice(), full.points.at(origin + split).unwrap());
                }
                let mut live = codec.restore(&words, &workspace).unwrap();
                assert_eq!(live.cursor().next_row, origin + split);
                for (row, &value) in input.iter().enumerate().skip(split) {
                    let volas_compute::resume::StepOutcome::Value(got) =
                        codec.advance_row(&mut live, origin + row, &[value], clock, &workspace).unwrap()
                    else { panic!("unexpected step outcome"); };
                    exact_row(&full.values, row, got);
                }
                codec.write_words(&live, &mut words).unwrap();
                assert_eq!(words, full.after);
            }
        }
    }
}

#[test]
fn sparse_position_checkpoint_uses_the_last_actual_observation() {
    use volas_compute::metadata::SmoothingCodec;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let workspace = admitted_math(1 << 20);
    let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(3)), IndicatorOptions::default()).unwrap();
    let mut state = codec.start(100, &workspace).unwrap();
    for (row, value) in [(100, 1.0), (102, 3.0), (105, 5.0)] {
        codec.advance_row(&mut state, row, &[Some(value)], Clock::Positions, &workspace).unwrap();
    }
    assert_eq!(
        codec.advance_row(&mut state, 107, &[None], Clock::Positions, &workspace).unwrap(),
        volas_compute::resume::StepOutcome::Value(None),
    );
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let mut state = codec.restore(&words, &workspace).unwrap();
    assert_eq!(state.cursor().last_observation, Some(105));
    assert_eq!(state.cursor().next_row, 108);
    let volas_compute::resume::StepOutcome::Value(Some(result)) =
        codec.advance_row(&mut state, 110, &[Some(9.0)], Clock::Positions, &workspace).unwrap()
    else { panic!("expected value"); };
    let expected = (3.0 * 0.5_f64.powi(5) + 9.0 * 0.5) / (0.5_f64.powi(5) + 0.5);
    assert_eq!(result.to_bits(), expected.to_bits());
}

#[test]
fn every_generic_ma_uses_the_same_state_before_and_after_dropping_the_prefix() {
    use volas_compute::metadata::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let values: Vec<_> = (0..56).map(|row| Some(20.0 + f64::from(row % 11) * 0.125)).collect();
    let source = Column::f64(values.iter().copied().flatten().collect());
    let workspace = admitted_math(1 << 24);
    let origin = 220;
    for matype in 0..=8 {
        for clock in [Clock::Observations, Clock::Positions] {
            let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
            let stage = MaStage::new(3, matype).unwrap();
            let kernel = IndicatorKernel::MovingAverage(stage);
            if clock == Clock::Positions && !kernel.supports_recursive_position_clock() {
                assert!(matches!(IndicatorCodec::new(kernel, options), Err(VolasError::Value(_))));
                continue;
            }
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            let full = indicators::generic_ma(&source, 3, matype, origin, options, &mut MemoryBudget::host_default()).unwrap();
            for split in 0..=source.len() {
                let state = codec.capture(&[&source], origin, 0..split, &workspace).unwrap();
                let mut words = vec![0.0; state.word_len()];
                codec.write_words(&state, &mut words).unwrap();
                let mut live = codec.restore(&words, &workspace).unwrap();
                for (row, &value) in values.iter().enumerate().skip(split) {
                    let volas_compute::resume::StepOutcome::Value(got) =
                        codec.advance_row(&mut live, origin + row, &[value], clock, &workspace).unwrap()
                    else { panic!("unexpected step outcome"); };
                    exact_row(&full, row, got);
                }
            }
        }
    }
}

#[test]
fn mavp_restores_phases_that_the_selector_has_never_used() {
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};

    let workspace = admitted_math(1 << 24);
    let values = [1.0, 4.0, 2.0, 8.0, 5.0, 6.0, 9.0, 3.0, 7.0, 10.0, 2.0, 8.0, 6.0, 4.0];
    let prices = samples(&values, &std::array::from_fn::<_, 14, _>(|row| row != 3));
    let periods = Column::f64(vec![2.0, 2.0, 2.0, f64::NAN, 2.0, 2.0, 2.0, f64::INFINITY, 4.8,
        f64::NEG_INFINITY, 4.0, f64::NAN, 4.0, 2.0]);
    for matype in [0, 1, 2, 3, 5, 8] {
        for clock in [Clock::Observations, Clock::Positions] {
            let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
            let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: 2, max_period: 4, matype: volas_compute::resume::MaKind::from_matype(matype).unwrap() }, options).unwrap();
            let origin = 710;
            let full = codec.capture_pass(&[&prices, &periods], origin, 0..values.len(), &[], &workspace).unwrap();
            for split in 0..=values.len() {
                let prefix = codec.capture(&[&prices, &periods], origin, 0..split, &workspace).unwrap();
                let mut words = vec![0.0; prefix.word_len()];
                codec.write_words(&prefix, &mut words).unwrap();
                let mut state = codec.restore(&words, &workspace).unwrap();
                for (row, &price) in values.iter().enumerate().skip(split) {
                    let input = [prices.is_valid(row).then_some(price), Some(periods.get_f64(row))];
                    let StepOutcome::Value(got) = codec.advance_row(&mut state, origin + row, &input, clock, &workspace).unwrap() else {
                        panic!("unexpected rescale decline at row {row}");
                    };
                    exact_row(&full.values, row, got);
                }
            }
            exact_row(&full.values, 3, None);
            if matches!(matype, 0 | 2 | 5) {
                let expected = if matype == 2 { 9.0 } else { 8.5 };
                exact_row(&full.values, 9, Some(expected));
                exact_row(&full.values, 11, Some(f64::NAN));
            }
            let selected = indicators::generic_ma(&prices, 4, matype, origin, options, &mut MemoryBudget::host_default()).unwrap();
            if full.values.is_valid(7) {
                exact_row(&selected, 7, Some(full.values.get_f64(7)));
            }
        }
    }
}

#[test]
fn short_mavp_records_share_only_jointly_observed_prices() {
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 100_000, matype: volas_compute::resume::MaKind::from_matype(3).unwrap() }, options,
    ).unwrap();
    let workspace = admitted_math(codec.peak_state_bytes_for_prefix(10).unwrap() + 4096);
    let prices = Column::f64(vec![5.0; 10]);
    let selectors = Column::f64(vec![2.0; 10]);
    let pass = codec.capture_pass(&[&prices, &selectors], 40, 0..10, &[1, 3, 10], &workspace).unwrap();
    assert_eq!(pass.after.len(), 19);
    assert_eq!(pass.before.len(), 18);
    assert_eq!(pass.points.iter().map(|(end, words)| (end, words.len())).collect::<Vec<_>>(),
        [(41, 10), (43, 12), (50, 19)]);
    assert_eq!(pass.values.null_count(), 10);

    let selectors = samples(&[2.0; 3], &[false, false, true]);
    let prices = Column::f64(vec![2.0, 4.0, 6.0]);
    let state = codec.capture(&[&prices, &selectors], 73, 0..3, &workspace).unwrap();
    let mut record = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut record).unwrap();
    let restored = codec.restore(&record, &workspace).unwrap();
    assert_eq!(restored.cursor().last_observation, Some(75));
    assert_eq!(restored.cursor().next_row, 76);
    let mut words = vec![0.0; restored.word_len()];
    codec.write_words(&restored, &mut words).unwrap();
    assert_eq!(words, record);
}

#[test]
fn indexed_checkpoint_preflight_refuses_wrong_binding_counts_or_mask_without_a_write() {
    use volas_compute::metadata::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
    use volas_compute::ring::RingSeed;

    let workspace = admitted_math(1 << 20);
    let thin = admitted_math(128);
    let codec_for = |period| IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()), IndicatorOptions::default(),
    ).unwrap();
    let codec = codec_for(33);
    let data = samples(&[2.0; 34], &[true; 34]);
    let state = codec.capture(&[&data], 50, 0..34, &workspace).unwrap();
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let mut strided = vec![f64::NAN; words.len() * 2];
    for (i, word) in words.iter().enumerate() { strided[2 * i] = *word; }
    assert_eq!(codec.inspect_words(words.len(), |i| strided[2 * i]).unwrap(), state.cursor());
    assert!(codec.restore(&words, &thin).is_err());
    let mut untouched = vec![17.0; words.len()];
    assert!(codec_for(32).write_words(&state, &mut untouched).is_err());
    assert!(untouched.iter().all(|&word| word == 17.0));
    assert!(codec.capture_pass(&[&data], 50, 1..34, &[1, 34], &workspace).is_err());
    assert!(codec.capture_pass(&[&data], 50, 0..34, &[34, 34], &workspace).is_err());

    let mut seeds = [RingSeed::default(); 1];
    codec.seed_ring(&words, &mut seeds).unwrap();
    assert_eq!(seeds[0].positions, &(51..84).map(|row| row as f64).collect::<Vec<_>>());
    assert_eq!(seeds[0].tails[0].unwrap().get(32), Some(Some(2.0)));
    let mut bad = words.clone();
    *bad.last_mut().unwrap() = 3.0;
    assert!(codec.inspect_words(bad.len(), |i| bad[i]).is_err());
    assert!(codec.seed_ring(&bad, &mut seeds).is_err());
    assert_eq!(seeds[0].tails[0].unwrap().get(32), Some(Some(2.0)));
    let mut old = words.clone();
    old[0] = 0.0;
    assert!(codec.restore(&old, &workspace).is_err());
}

#[test]
fn row_policy_checks_joint_operands_and_leaves_the_checkpoint_unchanged_on_raise() {
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
    use volas_core::Reduction;

    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 2, reduction: Reduction::Cov { ddof: 0 } }, options).unwrap();
    let workspace = admitted_math(1 << 20);
    let mut state = codec.start(100, &workspace).unwrap();
    assert_eq!(codec.advance_row(&mut state, 100, &[Some(f64::NAN), None], Clock::Observations, &workspace).unwrap(), StepOutcome::Value(None));
    let mut before = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut before).unwrap();
    assert!(codec.advance_row(&mut state, 101, &[Some(f64::NAN), Some(2.0)], Clock::Observations, &workspace).is_err());
    let mut after = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut after).unwrap();
    assert_eq!(before, after);
    assert_eq!(state.cursor().next_row, 101);
}

#[test]
fn borrowed_bitmap_ring_keeps_both_endpoints_and_bounds_dense_step_traffic() {
    use volas_compute::metadata::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome, write_ring_state};
    use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
    use volas_core::materialization::StateWorkspace;

    fn encode(snapshot: RingSnapshot<'_>, output: &mut [f64]) -> volas_core::Result<()> {
        write_ring_state(snapshot, 0..1, output)
    }

    let workspace = admitted_math(1 << 21);
    let period = 65;
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()), options).unwrap();
    let input = samples(&[2.0; 68], &std::array::from_fn::<_, 68, _>(|row| row != 3));
    let full = codec.capture_pass(&[&input], 0, 0..input.len(), &[], &workspace).unwrap();
    let mut layouts = [RingLayout::default()];
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit("test endpoints", 0, required * 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();
    let mut seeds = [RingSeed::default()];
    codec.seed_ring(&full.after, &mut seeds).unwrap();
    let mut ring = RingBuffer::open(&layouts, &seeds, full.after.len(), encode, &mut reservation)
        .unwrap()
        .unwrap();

    let snapshot_words = |ring: &RingBuffer| {
        let mut words = vec![0.0; ring.snapshot_len(RingRow::Last)];
        ring.write_snapshot(RingRow::Last, &mut words).unwrap();
        words
    };
    let step = |ring: &mut RingBuffer, row, input: Option<f64>, reject| -> volas_core::Result<Option<f64>> {
        let resident = ring.allocated_bytes();
        let next_words = codec.state_words_for_prefix(usize::MAX)?;
        let outcome = {
            let mut s = ring.step(RingRow::Last, next_words);
            let outcome = codec.advance_scalar_ring(&mut s, 0, row, &[input].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Positions, &workspace, resident)?;
            if reject {
                return Err(VolasError::Value("candidate refused".into()));
            }
            assert!(s.prepare());
            outcome
        };
        assert!(ring.commit_staged());
        match outcome {
            StepOutcome::Value(v) => Ok(v),
            StepOutcome::RescaleDeclined => Err(VolasError::Value("rescale declined".into())),
        }
    };

    assert_eq!(step(&mut ring, 68, Some(2.0), false).unwrap(), Some(2.0));
    let before = snapshot_words(&ring);
    assert!(step(&mut ring, 69, None, true).is_err());
    assert_eq!(snapshot_words(&ring), before);
    #[cfg(volas_test_work)]
    let (published, traffic) = volas_compute::ring::measure_ring_traffic(|| step(&mut ring, 69, None, false));
    #[cfg(not(volas_test_work))]
    let published = step(&mut ring, 69, None, false);
    assert_eq!(published.unwrap(), None);
    #[cfg(volas_test_work)]
    assert!(traffic[0] + traffic[1] < 3 * period, "ring step touched {traffic:?} words");
    let after = snapshot_words(&ring);
    let mut result = [RingSeed::default()];
    codec.seed_ring(&after, &mut result).unwrap();
    assert_eq!(result[0].tails[0].unwrap().get(period - 1), Some(None));
    assert_eq!(result[0].positions.last().copied(), Some(69.0));
}

#[test]
fn atr_raise_checks_the_first_complete_bar_and_skips_an_incomplete_one() {
    use volas_compute::metadata::VolatilityCodec;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};

    let high = Column::f64(vec![f64::NAN, 6.0, 7.0, 9.0]);
    let low = Column::f64(vec![f64::NAN, 2.0, 4.0, 6.0]);
    let close = Column::f64(vec![3.0, 5.0, 6.0, 8.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let workspace = admitted_math(1 << 20);
    let codec = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(2)), options).unwrap();
    assert!(matches!(codec.capture_pass(&[&high, &low, &close], 700, 0..4, &[1, 2, 3], &workspace),
        Err(VolasError::Value(_))));
    let high = samples(&[f64::NAN, 6.0, 7.0, 9.0], &[false, true, true, true]);
    let pass = codec.capture_pass(&[&high, &low, &close], 700, 0..4, &[1, 2, 3], &workspace).unwrap();
    assert_f64(&pass.values, &[None, None, None, Some(3.0)]);
    let batch = indicators::atr(&high, &low, &close, 2, options, &mut MemoryBudget::host_default()).unwrap();
    let expected = [None, None, None, Some(3.0)];
    for (row, value) in expected.into_iter().enumerate() { exact_row(&batch, row, value); }
    for split in 1..4 {
        let prior = pass.points.at(700 + split).unwrap();
        let mut live = codec.restore(prior, &workspace).unwrap();
        for row in split..4 {
            let inputs = [&high, &low, &close].map(|input| Some(input.get_f64(row)));
            let StepOutcome::Value(got) = codec.advance_row(&mut live, 700 + row, &inputs, Clock::Observations, &workspace).unwrap() else {
                panic!("unexpected rescale decline at row {row}");
            };
            exact_row(&pass.values, row, got);
        }
    }
}

#[test]
fn kernel_pass_accounts_for_shared_payload_capacity_and_snapshot_storage() {
    use volas_compute::resume::{KernelPass, KernelPoints};

    let mut values = Vec::with_capacity(128);
    values.extend([1.0, 2.0, 3.0]);
    let owner = std::sync::Arc::new(values);
    let full = volas_core::Buffer::from_shared_range(owner.clone(), 0..3).unwrap();
    let view = volas_core::Buffer::from_shared_range(owner, 1..2).unwrap();
    let column = Column::from_f64_buffer(full, Validity::dense()).unwrap();
    let view = Column::from_f64_buffer(view, Validity::dense()).unwrap();
    let ws = MemoryBudget::host_default().workspace("kernel pass test");
    let mut points = KernelPoints::try_with_workspace(1, 3, ws).unwrap();
    points.try_capture(2, 3, |words| words.copy_from_slice(&[1.0, 2.0, 3.0])).unwrap();
    let pass = KernelPass { values: view, before: Vec::with_capacity(2), after: Vec::with_capacity(3), points };
    let bytes = pass.allocated_bytes();
    assert_eq!(bytes, column.allocated_bytes() + 40 + pass.points.allocated_bytes());
    assert!(bytes >= 128 * 8);
}

#[test]
fn rolling_min_compares_original_i64_before_converting_only_the_result() {
    let source = Column::i64(vec![(1 << 54) + 1, 1]);
    let actual = window::min(&source, 2, 2, ReductionOptions::default(), &mut MemoryBudget::host_default()).unwrap();
    assert_f64(&actual, &[None, Some(1.0)]);
}

#[test]
fn bollinger_and_finite_composition_restore_gap_and_exact_recovery() {
    use volas_compute::metadata::{BollLine, FiniteComposition, MaStage};
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let values = [Some(-f64::MAX), Some(f64::MAX), None, Some(3.0), Some(f64::NAN), Some(3.0), Some(5.0)];
    let source = samples(&values.map(|v| v.unwrap_or(f64::NAN)), &values.map(|v| v.is_some()));
    let workspace = admitted_math(1 << 20);
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
        let fast = MaStage::new(2, 0).unwrap();
        let slow = MaStage::new(3, 0).unwrap();
        for kernel in [
            IndicatorKernel::Bollinger { period: 2, times: 1.0, line: BollLine::Upper },
            IndicatorKernel::FiniteComposition(FiniteComposition::difference(fast, slow, None, false).unwrap()),
        ] {
            let is_band = matches!(&kernel, IndicatorKernel::Bollinger { .. });
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            let origin = 20;
            let pass = codec.capture_pass(&[&source], origin, 0..source.len(), &[], &workspace).unwrap();
            if is_band {
                exact_row(&pass.values, 1, Some(f64::MAX));
                exact_row(&pass.values, 6, Some(5.0));
            }
            for split in 0..=source.len() {
                let before = codec.capture(&[&source], origin, 0..split, &workspace).unwrap();
                let mut words = vec![0.0; before.word_len()];
                codec.write_words(&before, &mut words).unwrap();
                let mut restored = codec.restore(&words, &workspace).unwrap();
                for (row, &value) in values.iter().enumerate().skip(split) {
                    let volas_compute::resume::StepOutcome::Value(got) =
                        codec.advance_row(&mut restored, origin + row, &[value], clock, &workspace).unwrap()
                    else { panic!("unexpected step outcome"); };
                    exact_row(&pass.values, row, got);
                }
            }
        }
    }
}

#[test]
fn rolling_rank_follows_nan_policy() {
    let data = samples(&[1.0, f64::NAN, 3.0, f64::INFINITY, 99.0], &[true, true, true, true, false]);
    let mut budget = MemoryBudget::host_default();
    let prop = ReductionOptions { nan_policy: NanPolicy::Propagate, ..ReductionOptions::default() };
    let rank = window::rank(&data, 3, 1, volas_core::RankMethod::Max, true, false, prop, &mut budget).unwrap();
    assert_f64(&rank, &[Some(1.0), Some(f64::NAN), Some(2.0), Some(2.0), None]);
    let percent = window::rank(&data, 3, 1, volas_core::RankMethod::Max, true, true, prop, &mut budget).unwrap();
    assert_f64(&percent, &[Some(1.0), Some(f64::NAN), Some(1.0), Some(1.0), None]);

    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    let rank_omit = window::rank(&data, 3, 1, volas_core::RankMethod::Max, true, false, omit, &mut budget).unwrap();
    assert_f64(&rank_omit, &[Some(1.0), None, Some(2.0), Some(2.0), None]);
    let percent_omit = window::rank(&data, 3, 1, volas_core::RankMethod::Max, true, true, omit, &mut budget).unwrap();
    assert_f64(&percent_omit, &[Some(1.0), None, Some(1.0), Some(1.0), None]);

    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let err = window::rank(&data, 3, 1, volas_core::RankMethod::Max, true, false, raise, &mut budget).unwrap_err();
    assert!(matches!(err, volas_core::VolasError::Value(_)));

    let req = WindowRequest::Trailing {
        window: 3,
        min_periods: 3,
        center: false,
        metric: WindowMetric::Rank { method: volas_core::RankMethod::Max, ascending: true, pct: true },
        options: ReductionOptions::default(),
    };
    let obs_omit = IndicatorOptions { window_clock: Clock::Observations, nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let out = req.run_with_options(&data, None, 0, obs_omit, &mut budget).unwrap();
    assert_f64(&out, &[None, None, None, Some(1.0), None]);
    let obs_raise = IndicatorOptions { window_clock: Clock::Observations, nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    assert!(matches!(req.run_with_options(&data, None, 0, obs_raise, &mut budget), Err(volas_core::VolasError::Value(_))));
}

#[test]
fn empty_window_sum_requires_min_count_zero_for_identity() {
    let data = samples(&[0.0, 0.0, 1.0], &[false, false, true]);
    let mut budget = MemoryBudget::host_default();
    let default_sum = window::sum(&data, 2, 0, ReductionOptions::default(), &mut budget).unwrap();
    assert_f64(&default_sum, &[None, None, Some(1.0)]);
    let zero_min = ReductionOptions { min_count: 0, ..ReductionOptions::default() };
    let identity_sum = window::sum(&data, 2, 0, zero_min, &mut budget).unwrap();
    assert_f64(&identity_sum, &[Some(0.0), Some(0.0), Some(1.0)]);
}

#[test]
fn infinity_in_dispersion_windows_is_valid_and_expires() {
    let source = Column::f64(vec![1.0, f64::INFINITY, 2.0, f64::NEG_INFINITY, 3.0, 4.0, 5.0, 6.0]);
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let mut budget = MemoryBudget::host_default();
    for (metric, want) in [
        (WindowMetric::Sem(1), (5.0_f64 / 12.0).sqrt()),
        (WindowMetric::Skew, 0.0),
        (WindowMetric::Kurt, -1.2),
        (WindowMetric::Dev, 1.0),
    ] {
        let result = WindowRequest::Trailing { window: 4, min_periods: 4, center: false, metric, options }
            .run(&source, None, &mut budget).unwrap();
        for row in 0..3 { exact_row(&result, row, None); }
        for row in 3..7 {
            assert!(result.is_valid(row) && result.get_f64(row).is_nan());
        }
        assert!(result.is_valid(7) && (result.get_f64(7) - want).abs() <= 2e-15);
    }
}

#[test]
fn ema_and_ewm_keep_an_infinity_until_the_opposite_sign_participates() {
    for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
        let source = samples(&[1.0, 1.0, 1.0, infinity, 2.0, 0.0, -infinity, 4.0],
            &[true, true, true, true, true, false, true, true]);
        for clock in [Clock::Observations, Clock::Positions] {
            let options = IndicatorOptions { recursive_clock: clock, nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
            let mut budget = MemoryBudget::host_default();
            let seeded = kernels::ema_seeded(&source, 3, options, &mut budget).unwrap();
            assert_f64(&seeded, &[None, None, Some(1.0), Some(infinity), Some(infinity), None,
                Some(f64::NAN), Some(f64::NAN)]);
            let wilder = kernels::wilder(&source, 3, options, &mut budget).unwrap();
            assert_f64(&wilder, &[None, None, Some(1.0), Some(infinity), Some(infinity), None,
                Some(f64::NAN), Some(f64::NAN)]);
            let explicit = kernels::ewma_with_init(&source, 2, 1.0, options, &mut budget).unwrap();
            assert_f64(&explicit, &[Some(1.0), Some(1.0), Some(1.0), Some(infinity), Some(infinity), None,
                Some(f64::NAN), Some(f64::NAN)]);
            let display = window::ewm_mean(&source, 0.5, false, clock, 1, NanPolicy::Raise, &mut budget).unwrap();
            assert_f64(&display, &[Some(1.0), Some(1.0), Some(1.0), Some(infinity), Some(infinity), Some(infinity),
                Some(f64::NAN), Some(f64::NAN)]);
        }
    }
}

#[test]
fn ewm_omit_handles_valid_nan_as_a_gap_and_raise_leaves_the_budget_unchanged() {
    let data = Column::f64(vec![1.0, f64::NAN, 3.0, 4.0]);
    let mut budget = MemoryBudget::host_default();
    for (clock, expected) in [
        (Clock::Observations, [Some(1.0), Some(1.0), Some(2.0), Some(3.0)]),
        (Clock::Positions, [Some(1.0), Some(1.0), Some(2.5), Some(3.25)]),
    ] {
        let output = window::ewm_mean(&data, 0.5, false, clock, 1, NanPolicy::Omit, &mut budget).unwrap();
        assert_f64(&output, &expected);
        let committed = budget.committed();
        assert!(matches!(window::ewm_mean(&data, 0.5, false, clock, 1, NanPolicy::Raise, &mut budget), Err(VolasError::Value(_))));
        assert_eq!(budget.committed(), committed);
    }
}

#[test]
fn positional_sma_distinguishes_an_absent_value_from_a_participating_nan() {
    let data = samples(&[1.0, 2.0, 999.0, 4.0, f64::NAN, 6.0, 7.0], &[true, true, false, true, true, true, true]);
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let actual = kernels::sma(&data, 2, 0, options, &mut MemoryBudget::host_default()).unwrap();
    assert_f64(&actual, &[None, Some(1.5), None, None, Some(f64::NAN), Some(f64::NAN), Some(6.5)]);
}

#[test]
fn rolling_count_applies_min_count_to_valid_rows_and_coverage_to_min_periods() {
    let data = samples(&[9.0, f64::NAN, 9.0, f64::INFINITY, 4.0], &[false, true, false, true, true]);
    let options = ReductionOptions { min_count: 2, nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let mut budget = MemoryBudget::host_default();
    let output = WindowRequest::Trailing { window: 3, min_periods: 3, center: false, metric: WindowMetric::Count, options }
        .run(&data, None, &mut budget).unwrap();
    assert_eq!((0..output.len()).map(|i| output.is_valid(i)).collect::<Vec<_>>(), [false, false, false, true, true]);
    assert_eq!(&output.as_i64().unwrap()[3..], &[2, 2]);

    let count = window::count(&data, 1, 1, false, &mut budget).unwrap();
    assert_eq!(count.as_i64().unwrap(), &[0, 1, 0, 1, 1]);
    assert_eq!(count.null_count(), 0);

    let strict = ReductionOptions { skipna: false, min_count: 1, ..ReductionOptions::default() };
    let sum = window::sum(&data, 2, 1, strict, &mut budget).unwrap();
    assert_f64(&sum, &[None, None, None, None, Some(f64::INFINITY)]);
}

#[test]
fn dense_moving_averages_and_bands_match_the_gapped_path_bit_for_bit() {
    let values = [19.75, 21.5, 20.125, 20.875, 24.5, 22.75, 21.25, 26.0, 24.25, 27.5, 29.75, 29.125];
    let dense = Column::f64(values.to_vec());
    let gapped = samples(&[&[0.0][..], &values[..]].concat(), &[&[false][..], &[true; 12][..]].concat());
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();
    let mut compare = |calculate: &mut dyn FnMut(&Column, usize, &mut MemoryBudget) -> volas_core::Result<Column>| {
        let plain = calculate(&dense, 1, &mut budget).unwrap();
        let with_gap = calculate(&gapped, 1, &mut budget).unwrap();
        for row in 0..values.len() {
            exact_row(&plain, row, with_gap.is_valid(row + 1).then(|| with_gap.get_f64(row + 1)));
        }
    };
    for matype in [0, 1, 2, 3, 4, 5] {
        compare(&mut |column, origin, budget| indicators::generic_ma(column, 3, matype, origin, options, budget));
    }
    compare(&mut |column, origin, budget| indicators::boll_upper(column, 4, 2.0, origin, options, budget));
    compare(&mut |column, origin, budget| indicators::boll_lower(column, 4, 2.0, origin, options, budget));
    compare(&mut |column, origin, budget| indicators::bbw(column, 4, origin, options, budget));
    compare(&mut |column, _, budget| kernels::ema_cascade::<3>(column, 3, options, budget));
    compare(&mut |column, _, budget| indicators::macd(column, 2, 4, options, budget));
}

#[test]
fn dense_window_reductions_match_sliding_after_an_absent_prefix_expires() {
    let values = [1.25, 4.75, 2.125, 7.0, 6.5, 3.625, 8.75, 11.0];
    let other = [8.5, 6.25, 4.125, 10.0, 17.5, 7.625, 6.75, 12.0];
    let dense = Column::f64(values.to_vec());
    let dense_other = Column::f64(other.to_vec());
    let gap = |data: &[f64]| samples(&[&[0.0][..], data].concat(), &[&[false][..], &[true; 8][..]].concat());
    let sparse = gap(&values);
    let sparse_other = gap(&other);
    let mut budget = MemoryBudget::host_default();
    for metric in [WindowMetric::Sum, WindowMetric::Mean, WindowMetric::Min, WindowMetric::Max,
        WindowMetric::Var(1), WindowMetric::Std(1), WindowMetric::Sem(1), WindowMetric::Skew,
        WindowMetric::Kurt, WindowMetric::Cov(1), WindowMetric::Corr]
    {
        let paired = matches!(metric, WindowMetric::Cov(_) | WindowMetric::Corr);
        for center in [false, true] {
            let request = WindowRequest::Trailing {
                window: 4, min_periods: 4, center, metric, options: ReductionOptions::default(),
            };
            let plain = request.run(&dense, paired.then_some(&dense_other), &mut budget).unwrap();
            let with_gap = request.run(&sparse, paired.then_some(&sparse_other), &mut budget).unwrap();
            for row in 0..values.len() {
                exact_row(&plain, row, with_gap.is_valid(row + 1).then(|| with_gap.get_f64(row + 1)));
            }
        }
    }
}

#[test]
fn owned_stage_banks_keep_all_checkpoint_words_on_a_derived_nan_raise() {
    use volas_compute::metadata::RecursivePpo;
    use volas_compute::resume::StepOutcome;
    use volas_compute::{IndicatorCodec, IndicatorKernel};

    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let workspace = admitted_math(1 << 24);
    for (kernel, paired) in [
        (IndicatorKernel::RecursivePpo(RecursivePpo::new(1, 2, 3).unwrap()), false),
        (IndicatorKernel::Mavp { min_period: 1, max_period: 2, matype: volas_compute::resume::MaKind::from_matype(3).unwrap() }, true),
    ] {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let mut state = codec.start(20, &workspace).unwrap();
        let advance = |state: &mut volas_compute::IndicatorState, row, value| {
            let values = [Some(value), Some(1.0)];
            codec.advance_row(state, row, &values[..1 + usize::from(paired)], Clock::Observations, &workspace)
        };
        assert_eq!(advance(&mut state, 20, 1.0).unwrap(), StepOutcome::Value(None));
        assert_eq!(advance(&mut state, 21, f64::INFINITY).unwrap(), StepOutcome::Value(None));
        let mut before = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut before).unwrap();
        let cursor = state.cursor();
        assert!(matches!(advance(&mut state, 22, f64::NEG_INFINITY), Err(VolasError::Value(_))));
        assert_eq!(state.cursor(), cursor);
        let mut after = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut after).unwrap();
        assert!(before.iter().zip(after).all(|(old, new)| old.to_bits() == new.to_bits()));
        assert!(advance(&mut state, 22, 3.0).is_ok());
    }
}

#[test]
fn rolling_reduction_checkpoint_restores_extrema_and_high_moments() {
    use volas_compute::{IndicatorCodec, IndicatorKernel};
    use volas_core::Reduction;

    let workspace = admitted_math(1 << 24);
    for (reduction, expected, next) in [
        (Reduction::Min, 1.0, 2.0),
        (Reduction::Max, 4.0, 5.0),
        (Reduction::Skew, 0.0, 0.0),
        (Reduction::Kurt, -1.2, -1.2),
    ] {
        let codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 4, reduction }, IndicatorOptions::default()).unwrap();
        let source = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
        let state = codec.capture(&[&source], 80, 0..4, &workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let prefix = codec.capture_pass(&[&source], 80, 0..4, &[], &workspace).unwrap();
        for row in 0..3 { exact_row(&prefix.values, row, None); }
        assert!(prefix.values.is_valid(3) && (prefix.values.get_f64(3) - expected).abs() <= 2e-15);
        let mut live = codec.restore(&words, &workspace).unwrap();
        let volas_compute::resume::StepOutcome::Value(Some(added)) =
            codec.advance_row(&mut live, 84, &[Some(5.0)], Clock::Observations, &workspace).unwrap()
        else { panic!("expected value"); };
        assert!((added - next).abs() <= 2e-15);
    }
}

#[test]
fn dense_float32_contiguous_windows_keep_the_sliding_result_bits() {
    let data = Column::f32(vec![1.0, f32::EPSILON, 2.0, 3.0, 4.0]);
    let gapped = Column::f32_with(vec![0.0, 1.0, f32::EPSILON, 2.0, 3.0, 4.0],
        Validity::from_valid_iter(6, [false, true, true, true, true, true]).unwrap()).unwrap();
    let mut budget = MemoryBudget::host_default();
    for metric in [WindowMetric::Sum, WindowMetric::Mean, WindowMetric::Var(0)] {
        let request = WindowRequest::Trailing {
            window: 3, min_periods: 3, center: false, metric, options: ReductionOptions::default(),
        };
        let dense = request.run(&data, None, &mut budget).unwrap();
        let sparse = request.run(&gapped, None, &mut budget).unwrap();
        for row in 0..data.len() {
            exact_row(&dense, row, sparse.is_valid(row + 1).then(|| sparse.get_f64(row + 1)));
        }
    }
}

#[test]
fn pairwise_windows_require_two_columns_before_reserving() {
    let source = Column::f64(vec![1.0, 2.0]);
    let mut budget = MemoryBudget::with_cap(Some(0));
    for metric in [WindowMetric::Cov(1), WindowMetric::Corr] {
        let request = WindowRequest::Trailing {
            window: 2, min_periods: 2, center: false, metric, options: ReductionOptions::default(),
        };
        assert!(matches!(request.peak_bytes(&source, None), Err(VolasError::Value(_))));
        assert!(matches!(request.run(&source, None, &mut budget), Err(VolasError::Value(_))));
        assert_eq!(budget.committed(), 0);
    }
}


#[test]
fn extent_quote_bounds_the_value_based_window_quote() {
    let dense = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
    let sparse = samples(&[1.0, 2.0, 3.0, 4.0], &[true, false, true, true]);
    for (metric, paired) in [(WindowMetric::Median, false), (WindowMetric::Skew, false), (WindowMetric::Cov(1), true)] {
        let request = WindowRequest::Trailing {
            window: 3, min_periods: 2, center: true, metric, options: ReductionOptions::default(),
        };
        let bound = request.peak_bytes_for_extent(4, DType::F64, paired.then_some(DType::F64)).unwrap();
        assert!(bound >= request.peak_bytes(&dense, paired.then_some(&sparse)).unwrap());
        assert!(bound >= request.peak_bytes(&sparse, paired.then_some(&dense)).unwrap());
    }
}

#[test]
fn higher_moments_agree_after_gaps_at_extreme_magnitudes() {
    let values = [1.113_234_005, -2.123_543_189, 0.123_521_283, 3.683_231_452, -8.412_549_176, 2.818_245_614, -1.251_230_097, 0.733_758_112];
    for exponent in [-550, 0, 530] {
        let data = values.map(|x| volas_numeric::ieee::shift(x, exponent));
        let dense = Column::f64(data.to_vec());
        let sparse = samples(&[&[0.0][..], &data[..]].concat(), &[&[false][..], &[true; 8][..]].concat());
        for metric in [WindowMetric::Skew, WindowMetric::Kurt, WindowMetric::Std(1)] {
            let request = WindowRequest::Trailing {
                window: 4, min_periods: 4, center: false, metric, options: ReductionOptions::default(),
            };
            let mut budget = MemoryBudget::host_default();
            let dense = request.run(&dense, None, &mut budget).unwrap();
            let sparse = request.run(&sparse, None, &mut budget).unwrap();
            for row in 3..data.len() {
                assert!(dense.is_valid(row) && sparse.is_valid(row + 1));
                assert_eq!(dense.get_f64(row).to_bits(), sparse.get_f64(row + 1).to_bits(), "exponent {exponent}, row {row}");
            }
        }
    }
}

#[test]
fn higher_moments_keep_result_bits_across_window_sizes_and_ieee_states() {
    let values = [1.113_234_005, -2.123_543_189, 0.123_521_283, 3.683_231_452, -8.412_549_176, 2.818_245_614, -1.251_230_097, 0.733_758_112];
    for exponent in [-550, 0, 530] {
        for replacements in [None, Some([f64::NAN, f64::INFINITY]), Some([f64::INFINITY, f64::NEG_INFINITY])] {
            let mut data = (0..320).map(|i| volas_numeric::ieee::shift(values[i % values.len()], exponent)).collect::<Vec<_>>();
            if let Some([first, second]) = replacements {
                data[41] = first;
                data[48] = second;
            }
            let dense = Column::f64(data.clone());
            data.insert(0, 0.0);
            let sparse = samples(&data, &(0..data.len()).map(|row| row != 0).collect::<Vec<_>>());
            for window in [3, 4, 5, 11, 64, 257] {
                for metric in [WindowMetric::Skew, WindowMetric::Kurt, WindowMetric::Std(1)] {
                    for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit, NanPolicy::Raise] {
                        let request = WindowRequest::Trailing { window, min_periods: window, center: false,
                            metric, options: ReductionOptions { nan_policy, ..ReductionOptions::default() } };
                        let mut budget = MemoryBudget::host_default();
                        if nan_policy == NanPolicy::Raise && replacements.is_some_and(|values| values.iter().any(|value| value.is_nan())) {
                            assert!(matches!(request.run(&dense, None, &mut budget), Err(VolasError::Value(_))));
                            assert!(matches!(request.run(&sparse, None, &mut budget), Err(VolasError::Value(_))));
                            assert_eq!(budget.committed(), 0);
                            continue;
                        }
                        let contiguous = request.run(&dense, None, &mut budget).unwrap();
                        let gapped = request.run(&sparse, None, &mut budget).unwrap();
                        for row in 0..contiguous.len() {
                            assert_eq!(gapped.is_valid(row + 1), contiguous.is_valid(row), "window {window}, row {row}");
                            if contiguous.is_valid(row) {
                                exact_row(&gapped, row + 1, Some(contiguous.get_f64(row)));
                            }
                        }
                    }
                }
            }
        }
    }
}
