use std::sync::Arc;

use volas_compute::pass::KernelPass;
use volas_compute::raw::indicators::{MaStage, RecursivePpo, SmoothingCodec, VolatilityCodec};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, IndicatorState, write_ring_state};
use volas_core::dataframe::{CachePublication, CacheStates, History, Reach, RingLayout, RingSeed, RingSnapshot, StateBuffer};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{
    Clock, Column, DType, DataFrame, IndicatorOptions, MaterializationPlan, MemoryBudget,
    NanPolicy, Result, Scalar, VolasError,
};

const CACHE: &str = "average";

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("borrowed indicator test", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let storage = admitted.workspace(slot).unwrap();
    admitted.finish();
    storage
}

fn state_words(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<f64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words
}

fn assert_words(got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len());
    for (index, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        assert_eq!(got.to_bits(), expected.to_bits(), "word {index}");
    }
}

fn assert_value(got: Option<f64>, expected: Option<f64>) {
    assert_eq!(got.is_some(), expected.is_some());
    if let (Some(got), Some(expected)) = (got, expected) {
        if expected.is_nan() { assert!(got.is_nan()); }
        else { assert_eq!(got.to_bits(), expected.to_bits()); }
    }
}

#[test]
fn borrowed_words_match_owned_seed_gap_and_poison_and_preserve_rejected_candidate() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let kernels = [
        IndicatorKernel::Smoothing(SmoothingCodec::ema(3)),
        IndicatorKernel::Smoothing(SmoothingCodec::wilder(3)),
        IndicatorKernel::MovingAverage(MaStage::new(3, 3).unwrap()),
        IndicatorKernel::MovingAverage(MaStage::new(3, 7).unwrap()),
        IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 1).unwrap()),
    ];
    for kernel in kernels {
        let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
        assert_eq!(codec.ring_node_count().unwrap(), 0);
        let mut owned = codec.start(50, &storage).unwrap();
        let mut current = state_words(&codec, &owned);
        let mut candidate = vec![42.0; current.len()];
        for (row, value) in [
            (50, Some(1.0)), (51, None), (52, Some(2.0)), (54, Some(3.0)),
            (55, Some(6.0)), (56, Some(4.0)), (58, Some(7.0)), (59, Some(f64::NAN)),
            (60, Some(8.0)), (61, None),
        ] {
            let prior = current.clone();
            let got = codec.advance_words(&current, &mut candidate, row, &[value], Clock::Positions, &storage).unwrap();
            let expected = owned.advance(row, value, Clock::Positions).unwrap();
            assert_value(got, expected);
            assert_words(&candidate, &state_words(&codec, &owned));
            assert_words(&current, &prior);
            std::mem::swap(&mut current, &mut candidate);
        }
        let retry = candidate.clone();
        assert!(codec.advance_words(&current, &mut candidate, 61, &[Some(9.0)], Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);
        assert!(codec.advance_words(&current, &mut candidate, 62, &[], Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);
        current[0] = -1.0;
        assert!(codec.advance_words(&current, &mut candidate, 62, &[Some(9.0)], Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);

        let raise = IndicatorCodec::new(kernel, IndicatorOptions { nan_policy: NanPolicy::Raise, ..options }).unwrap();
        let current = state_words(&raise, &raise.start(50, &storage).unwrap());
        assert!(raise.advance_words(&current, &mut candidate, 50, &[Some(f64::NAN)], Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);
    }
}

#[test]
fn borrowed_volatility_skips_incomplete_bars_and_admits_seed_scratch_before_writing() {
    let storage = workspace(1 << 20);
    let thin = workspace(1);
    let options = IndicatorOptions { recursive_clock: Clock::Positions, nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(2)), options).unwrap();
    let mut owned = codec.start(100, &storage).unwrap();
    let mut current = state_words(&codec, &owned);
    let mut candidate = vec![13.0; current.len()];
    for (row, bar) in [
        (100, [Some(f64::NAN), None, Some(3.0)]),
        (101, [Some(6.0), Some(2.0), Some(5.0)]),
        (102, [Some(7.0), Some(4.0), Some(6.0)]),
        (103, [Some(f64::NAN), None, Some(4.0)]),
        (105, [Some(9.0), Some(6.0), Some(8.0)]),
    ] {
        if row == 105 {
            let untouched = candidate.clone();
            assert!(matches!(
                codec.advance_words(&current, &mut candidate, row, &bar, Clock::Positions, &thin),
                Err(VolasError::Memory(_))
            ));
            assert_words(&candidate, &untouched);
        }
        let expected = codec.advance_row(&mut owned, row, &bar, Clock::Positions, &storage).unwrap();
        let value = codec.advance_words(&current, &mut candidate, row, &bar, Clock::Positions, &storage).unwrap();
        assert_value(value, expected);
        assert_words(&candidate, &state_words(&codec, &owned));
        std::mem::swap(&mut current, &mut candidate);
    }
}

fn install(price: &Column, options: IndicatorOptions, pass: KernelPass) -> DataFrame {
    let mut frame = DataFrame::new(vec!["price".into()], vec![price.clone()], None).unwrap();
    let key: Arc<str> = Arc::from("average(price)");
    let binding = frame.checkpoint_binding(Arc::clone(&key), options, 0, frame.height()).unwrap();
    let states = StateBuffer::word_pair_in_budget([Some(pass.after), (price.len() > 1).then_some(pass.before)], 0,
        &mut MemoryBudget::host_default()).unwrap();
    frame.publish_computed(CACHE, CachePublication::Install {
        values: pass.values,
        directive: Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states,
        anchors: Vec::new(),
        options,
        binding_key: key,
        source_binding: Some(binding),
    }).unwrap();
    frame
}

fn append(frame: &mut DataFrame, value: f64) {
    let next = DataFrame::new(vec!["price".into()], vec![Column::f64(vec![value])], None).unwrap();
    frame.append(&next).unwrap();
}

fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    let count = snapshot.len();
    write_ring_state(snapshot, 0..count, words).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn step(frame: &mut DataFrame, workspace: &AdmittedWorkspace, codec: &IndicatorCodec,
    layouts: &[RingLayout], row: usize, values: &[Option<f64>], clock: Clock, reject: bool,
) -> Result<Option<Scalar>> {
    frame.advance_computed_in(CACHE, workspace, |df, session| {
        let value = session.step_ring_words_in(df, layouts, codec.ring_state_words()?,
            |words, seeds| codec.seed_ring(words, seeds).ok(), encode,
            |_, ring, storage, resident| {
                let next = codec.advance_ring(ring, 0, row, values, clock, storage.unwrap(), resident)?;
                Ok(Some(next.map_or(Scalar::NA(DType::F64), Scalar::F64)))
            })?;
        assert!(value.is_some(), "cache step must publish NA or a value");
        if reject { Err(VolasError::Value("refused candidate".into())) } else { Ok(()) }
    })
}

fn publish_compact(
    frame: &mut DataFrame, options: IndicatorOptions, codec: &IndicatorCodec, storage: &AdmittedWorkspace,
    row: usize, slots: &[Scalar], previous: &[f64],
) -> Result<Option<Scalar>> {
    let mut compact = codec.restore(previous, storage)?;
    let absolute = compact.cursor().next_row;
    let value = codec.advance_scalar_row(&mut compact, absolute, slots, codec.clock(), storage)?;
    let next = state_words(codec, &compact);
    assert!(next.len() <= codec.state_words_for_prefix(row + 1).unwrap());
    let tail = match value {
        Some(value) => Column::f64(vec![value]),
        None => Column::f64_with(vec![0.0], volas_core::Validity::from_valid_iter(1, [false])?)?,
    };
    let binding = frame.checkpoint_binding(Arc::from("average(price)"), options, frame.origin(), frame.origin() + row + 1)?;
    frame.publish_computed(CACHE, CachePublication::Rows {
        from: row, tail: &tail, continues: true,
        states: CacheStates::Words([Some(next), Some(previous.to_vec())]),
        anchors: Vec::new(), pending: None, source_binding: Some(binding),
    })?;
    tail.numeric_scalar_at(0).map(Some)
}

fn assert_scalar(got: Result<Option<Scalar>>, expected: Option<f64>) {
    match got.unwrap().expect("cache row") {
        Scalar::F64(value) => assert_value(Some(value), expected),
        Scalar::NA(DType::F64) => assert_eq!(expected, None),
        other => panic!("unexpected cache scalar {other:?}"),
    }
}

fn layouts(codec: &IndicatorCodec) -> Vec<RingLayout> {
    let mut layouts = vec![RingLayout::default(); codec.ring_node_count().unwrap()];
    codec.ring_layouts(&mut layouts).unwrap();
    layouts
}

#[test]
fn cache_word_step_retries_the_same_committed_activity() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions::default();
    let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(2)), options).unwrap();
    let price = Column::f64(vec![2.0, 4.0]);
    let pass = codec.capture_pass(&[&price], 0, 0..2, &[], &storage).unwrap();
    let mut frame = install(&price, options, pass);
    let prior = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
    append(&mut frame, 6.0);
    let advance = |frame: &mut DataFrame, reject| {
        frame.advance_computed_in(CACHE, &storage, |df, session| {
            session.step_words_in(df, |_, current, origin, candidate, workspace, resident| {
                assert_words(current, &prior);
                let workspace = workspace.unwrap().with_resident(resident);
                let value = codec.advance_words(current, candidate, origin + 2, &[Some(6.0)],
                    Clock::Observations, &workspace)?;
                Ok(Some(value.map_or(Scalar::NA(DType::F64), Scalar::F64)))
            })?;
            if reject { Err(VolasError::Value("refused candidate".into())) } else { Ok(()) }
        })
    };
    assert!(advance(&mut frame, true).is_err());
    assert_words(&frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap(), &prior);
    assert_scalar(advance(&mut frame, false), Some(5.0));
}

#[test]
fn mixed_banks_roll_back_all_nodes_and_restore_an_unselected_stage() {
    let storage = workspace(1 << 22);
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
        let kernels = [
            (IndicatorKernel::Mavp { min_period: 1, max_period: 4, matype: 1 }, 4, true),
            (IndicatorKernel::Mavp { min_period: 2, max_period: 4, matype: 1 }, 3, true),
            (IndicatorKernel::RecursivePpo(RecursivePpo::new(1, 4, 3).unwrap()), 2, false),
        ];
        for (kernel, count, mavp) in kernels {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            let layouts = layouts(&codec);
            assert_eq!(layouts.len(), count);
            assert_eq!(layouts[0].slots, if count == 3 { 0 } else { 1 });
            assert!(layouts[1..].iter().all(|layout| layout.reach == 0 && layout.slots == 0));
            let price = Column::f64(vec![5.0, 4.0, 3.0, 8.0, 6.0]);
            let periods = Column::f64(vec![2.0; price.len()]);
            let mut inputs = vec![&price];
            if mavp { inputs.push(&periods); }
            let pass = codec.capture_pass(&inputs, 0, 0..price.len(), &[], &storage).unwrap();
            let mut owned = codec.restore(&pass.after, &storage).unwrap();
            let mut frame = install(&price, options, pass);
            for (i, row) in [
                [Some(10.0), Some(f64::INFINITY)],
                [None, Some(f64::NAN)],
                [Some(2.0), Some(f64::NEG_INFINITY)],
                [Some(9.0), Some(3.7)],
                [Some(2.0), Some(f64::NAN)],
                [Some(3.0), Some(4.0)],
            ].into_iter().enumerate() {
                let absolute = price.len() + i;
                let values = &row[..if mavp { 2 } else { 1 }];
                let before = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
                append(&mut frame, row[0].unwrap_or(0.0));
                if i == 2 {
                    assert!(step(&mut frame, &storage, &codec, &layouts, absolute, values, clock, true).is_err());
                    assert_words(&frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap(), &before);
                }
                let expected = codec.advance_row(&mut owned, absolute, values, clock, &storage).unwrap();
                assert_scalar(step(&mut frame, &storage, &codec, &layouts, absolute, values, clock, false), expected);
                let continuation = frame.continuation().unwrap();
                let endpoint = &continuation.computed[0];
                assert_words(&endpoint.state_before_last.as_ref().unwrap().words, &before);
                let words = &endpoint.state.as_ref().unwrap().words;
                assert_words(words, &state_words(&codec, &owned));
                owned = codec.restore(words, &storage).unwrap();
            }
        }
    }
}

#[test]
fn borrowed_extrema_stage_only_edited_words_and_retry_from_committed_endpoints() {
    use volas_core::Reduction;

    let storage = workspace(1 << 24);
    let options = IndicatorOptions::default();
    let clock = Clock::Observations;
    let period = 2048;
    for (kernel, direction, returns_index) in [
        (IndicatorKernel::WindowReduction { period, reduction: Reduction::Min }, 1.0, false),
        (IndicatorKernel::WindowReduction { period, reduction: Reduction::Max }, -1.0, false),
        (IndicatorKernel::ExtremeIndex { period, maximum: false }, 1.0, true),
        (IndicatorKernel::ExtremeIndex { period, maximum: true }, -1.0, true),
    ] {
        let value_at = |row: usize| direction * (row as f64 - 1.0);
        let price = Column::f64((0..period).map(value_at).collect());
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let pass = codec.capture_pass(&[&price], 0, 0..period, &[], &storage).unwrap();
        let mut owned = codec.restore(&pass.after, &storage).unwrap();
        let mut frame = install(&price, options, pass);
        let layouts = layouts(&codec);

        let endpoints = |frame: &DataFrame| {
            let continuation = frame.continuation().unwrap();
            let endpoint = &continuation.computed[0];
            [endpoint.state.as_ref().unwrap().words.to_vec(),
                endpoint.state_before_last.as_ref().unwrap().words.to_vec()]
        };
        for row in period..period + 2 {
            let price = value_at(row);
            append(&mut frame, price);
            let values = [Some(price)];
            let mut advance = || step(&mut frame, &storage, &codec, &layouts, row, &values, clock, false);
            let result = if row == period {
                advance()
            } else {
                #[cfg(debug_assertions)]
                {
                    let (result, traffic) = volas_core::dataframe::measure_ring_traffic(advance);
                    assert!(traffic[0] + traffic[1] < period, "extrema step touched {traffic:?} words");
                    result
                }
                #[cfg(not(debug_assertions))]
                advance()
            };
            let oldest = row + 1 - period;
            let expected = Some(if returns_index { oldest as f64 } else { value_at(oldest) + 0.0 });
            assert_scalar(result, expected);
            assert_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap(), expected);
            assert_words(&endpoints(&frame)[0], &state_words(&codec, &owned));
        }

        let before = endpoints(&frame);
        let row = period + 2;
        let winner = -5.0 * direction;
        let values = [Some(winner)];
        append(&mut frame, winner);
        assert!(matches!(step(&mut frame, &storage, &codec, &layouts, row, &values, clock, true),
            Err(VolasError::Value(message)) if message == "refused candidate"));
        let rejected = endpoints(&frame);
        assert_words(&rejected[0], &before[0]);
        assert_words(&rejected[1], &before[1]);

        let expected = Some(if returns_index { row as f64 } else { winner });
        assert_scalar(step(&mut frame, &storage, &codec, &layouts, row, &values, clock, false), expected);
        assert_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap(), expected);
        let committed = endpoints(&frame);
        assert_words(&committed[0], &state_words(&codec, &owned));
        assert_words(&committed[1], &before[0]);

        let price = value_at(row);
        let replacement = DataFrame::new(vec!["price".into()], vec![Column::f64(vec![price])], None).unwrap();
        frame.replace_last_row(&replacement, 0).unwrap();
        let values = [Some(price)];
        let oldest = row + 1 - period;
        let expected = Some(if returns_index { oldest as f64 } else { value_at(oldest) });
        assert_scalar(step(&mut frame, &storage, &codec, &layouts, row, &values, clock, false), expected);
        let mut owned = codec.restore(&before[0], &storage).unwrap();
        assert_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap(), expected);
        let replaced = endpoints(&frame);
        assert_words(&replaced[0], &state_words(&codec, &owned));
        assert_words(&replaced[1], &before[0]);
    }
}

#[test]
fn position_jump_and_exact_weighted_recovery_touch_a_bounded_number_of_ring_words() {
    let storage = workspace(1 << 24);
    let clock = Clock::Positions;
    let options = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
    let period = 2048;
    for matype in [0, 2, 5] {
        let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: period, max_period: period, matype }, options).unwrap();
        let price = Column::f64(vec![f64::MAX; period]);
        let periods = Column::f64(vec![period as f64; period]);
        let pass = codec.capture_pass(&[&price, &periods], 0, 0..period, &[], &storage).unwrap();
        let mut frame = install(&price, options, pass);
        let layouts = layouts(&codec);
        let values = [Some(f64::MAX), Some(period as f64)];

        append(&mut frame, f64::MAX);
        assert_scalar(step(&mut frame, &storage, &codec, &layouts, period, &values, clock, false), Some(f64::MAX));
        for (row, expected) in [(period + 1, Some(f64::MAX)), (period + 2, Some(f64::MAX)), (period + period / 2, None)] {
            append(&mut frame, f64::MAX);
            let advance = || step(&mut frame, &storage, &codec, &layouts, row, &values, clock, false);
            #[cfg(debug_assertions)]
            let (result, traffic) = volas_core::dataframe::measure_ring_traffic(advance);
            #[cfg(not(debug_assertions))]
            let result = {
                let mut advance = advance;
                advance()
            };
            assert_scalar(result, expected);
            #[cfg(debug_assertions)]
            assert!(traffic[0] + traffic[1] < period, "ring step at {row} touched {traffic:?} words");
        }
        let words = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
        let mut seeds = [RingSeed::default()];
        codec.seed_ring(&words, &mut seeds).unwrap();
        let restart = period + period / 2;
        assert_eq!(seeds[0].positions, &[restart as f64]);
        let mut restored = codec.restore(&words, &storage).unwrap();
        for row in restart + 1..restart + period - 1 {
            assert_eq!(codec.advance_row(&mut restored, row, &values, clock, &storage).unwrap(), None);
        }
        assert_value(codec.advance_row(&mut restored, restart + period - 1, &values, clock, &storage).unwrap(),
            Some(f64::MAX));
    }
}

#[test]
fn directional_rating_borrows_its_lag_with_bounded_traffic_and_keeps_both_snapshots() {
    use volas_compute::raw::indicators::DirectionalLine;
    use volas_core::Validity;

    let storage = workspace(1 << 22);
    for clock in [Clock::Positions, Clock::Observations] {
        let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, nan_policy: NanPolicy::Raise };
        for (period, origin, end, start, gap) in [
            (1, 0, 8, 3, Some(5)),
            (3, 71, 70, 1, None),
            (257, 0, 776, 771, Some(773)),
        ] {
            let codec = IndicatorCodec::new(IndicatorKernel::Directional { line: DirectionalLine::Adxr, period }, options).unwrap();
            let prices: Vec<_> = (0..end).map(|row| 8.0 + ((row * 7) % 13) as f64).collect();
            let high = Column::f64(prices.iter().map(|v| v + 1.0).collect());
            let low = Column::f64(prices.iter().map(|v| v - 1.0).collect());
            let close = Column::f64_with(prices.clone(), Validity::from_valid_iter(end, (0..end).map(|row| Some(row) != gap)).unwrap()).unwrap();
            let inputs = [&high, &low, &close];
            let column = codec.column(&inputs, origin, &mut MemoryBudget::host_default()).unwrap();
            let full = codec.capture_pass(&inputs, origin, 0..end, &[], &storage).unwrap();
            let pass = codec.capture_pass(&inputs, origin, 0..start, &[], &storage).unwrap();
            for row in 0..start {
                let expected = full.values.is_valid(row).then(|| full.values.get_f64(row));
                assert_value(pass.values.is_valid(row).then(|| pass.values.get_f64(row)), expected);
                assert_value(column.is_valid(row).then(|| column.get_f64(row)), expected);
            }
            let empty = state_words(&codec, &codec.start(origin, &storage).unwrap());
            assert_eq!(codec.inspect_words(empty.len(), |i| empty[i]).unwrap().next_row, origin);
            let mut owned = codec.restore(&pass.after, &storage).unwrap();
            let mut frame = install(&Column::f64(prices[..start].to_vec()), options, pass);
            let layout = layouts(&codec);
            let mut previous = state_words(&codec, &owned);
            #[cfg(debug_assertions)]
            let mut opened = false;
            for (row, &price) in prices.iter().enumerate().skip(start) {
                let values = inputs.map(|input| input.is_valid(row).then(|| input.get_f64(row)));
                append(&mut frame, price);
                let expected = codec.advance_row(&mut owned, origin + row, &values, clock, &storage).unwrap();
                let ready = previous.len() == codec.ring_state_words().unwrap();
                let advance = || {
                    if ready {
                        return step(&mut frame, &storage, &codec, &layout, origin + row, &values, clock, false);
                    }
                    let slots = values.map(|value| value.map_or(Scalar::NA(DType::F64), Scalar::F64));
                    publish_compact(&mut frame, options, &codec, &storage, row, &slots, &previous)
                };
                #[cfg(debug_assertions)]
                let (result, [reads, writes]) = volas_core::dataframe::measure_ring_traffic(advance);
                #[cfg(not(debug_assertions))]
                let result = { let mut advance = advance; advance() };
                assert_scalar(result, expected);
                assert_value(column.is_valid(row).then(|| column.get_f64(row)), expected);
                assert_value(full.values.is_valid(row).then(|| full.values.get_f64(row)), expected);
                #[cfg(debug_assertions)]
                {
                    if opened || !ready {
                        assert!(reads < 100 && writes < 100, "period {period}, row {row}, {reads} reads and {writes} writes");
                    } else {
                        let opening = 4 * codec.ring_state_words().unwrap() + 100;
                        assert!(reads < opening && writes < opening, "opening period {period}, {reads} reads and {writes} writes");
                    }
                    opened |= ready;
                }
                let continuation = frame.continuation().unwrap();
                let endpoint = &continuation.computed[0];
                let current = endpoint.state.as_ref().unwrap().words.to_vec();
                assert_words(&current, &state_words(&codec, &owned));
                assert_words(&endpoint.state_before_last.as_ref().unwrap().words.to_vec(), &previous);
                let strided: Vec<_> = current.iter().flat_map(|word| [*word, f64::NAN]).collect();
                assert_eq!(codec.inspect_words(current.len(), |i| strided[2 * i]).unwrap().next_row, origin + row + 1);
                previous = current;
            }
            let mut seed = [RingSeed::default(); 2];
            assert_words(&previous, &full.after);
            codec.seed_ring(&previous, &mut seed).unwrap();
            let count = seed[1].positions.len();
            assert_eq!(count, period);
            let last = layout[0].kernel_words + 2 + period + count - 1;
            let mut forged = previous;
            forged[last] = -1.0;
            assert!(codec.inspect_words(forged.len(), |i| forged[i]).is_err());
        }
    }
}

#[test]
fn restored_weighted_bank_recovers_after_extremes_and_nan_leave() {
    let storage = workspace(1 << 21);
    let tiny = f64::from_bits(1);
    let values = [f64::MAX, f64::MAX, -f64::MAX, -tiny, tiny, tiny, tiny, f64::NAN, tiny, tiny, tiny];
    let clock = Clock::Observations;
    let options = IndicatorOptions::default();
    for matype in [0, 2, 5] {
        let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype }, options).unwrap();
        let reference = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(3, matype).unwrap()), options).unwrap();
        let price = Column::f64(values.to_vec());
        let expected = reference.capture_pass(&[&price], 0, 0..values.len(), &[], &storage).unwrap().values;
        let price = Column::f64(values[..2].to_vec());
        let periods = Column::f64(vec![2.0; 2]);
        let pass = codec.capture_pass(&[&price, &periods], 0, 0..2, &[], &storage).unwrap();
        let mut frame = install(&price, options, pass);
        let layouts = layouts(&codec);
        for (row, &price) in values.iter().enumerate().skip(2) {
            append(&mut frame, price);
            let selected = [Some(price), Some(3.0)];
            assert_scalar(step(&mut frame, &storage, &codec, &layouts, row, &selected, clock, false),
                expected.is_valid(row).then(|| expected.get_f64(row)));
            let words = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
            let state = codec.restore(&words, &storage).unwrap();
            assert_words(&words, &state_words(&codec, &state));
        }
        assert_eq!(expected.get_f64(values.len() - 1).to_bits(), tiny.to_bits());
    }
}

#[test]
fn borrowed_kama_bank_recovers_overflowing_price_changes_without_scanning_its_tail() {
    let storage = workspace(1 << 24);
    let clock = Clock::Positions;
    let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
    let period = 2048;
    let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: period, max_period: period, matype: 6 }, options).unwrap();
    let prices: Vec<_> = (0..period + 4).map(|i| match i % 4 {
        0 => f64::MAX,
        1 => -f64::MAX,
        2 => 0.0,
        _ => 1.0,
    }).collect();
    let expected = volas_compute::raw::indicators::kama(&prices, period, 0);
    let price = Column::f64(prices[..period].to_vec());
    let periods = Column::f64(vec![period as f64; period]);
    let pass = codec.capture_pass(&[&price, &periods], 0, 0..period, &[], &storage).unwrap();
    let layouts = layouts(&codec);
    assert_eq!(layouts[0].reach, period + 1);
    let mut frame = install(&price, options, pass);
    append(&mut frame, prices[period]);
    assert_scalar(step(&mut frame, &storage, &codec, &layouts, period,
        &[Some(prices[period]), Some(period as f64)], clock, false), Some(expected[period]));

    for row in period + 1..prices.len() {
        append(&mut frame, prices[row]);
        let values = [Some(prices[row]), Some(period as f64)];
        let advance = || step(&mut frame, &storage, &codec, &layouts, row, &values, clock, false);
        #[cfg(debug_assertions)]
        let (result, traffic) = volas_core::dataframe::measure_ring_traffic(advance);
        #[cfg(not(debug_assertions))]
        let result = {
            let mut advance = advance;
            advance()
        };
        assert_scalar(result, Some(expected[row]));
        #[cfg(debug_assertions)]
        assert!(traffic[0] + traffic[1] < period, "KAMA step at {row} touched {traffic:?} words");
        let words = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
        codec.restore(&words, &storage).unwrap();
    }
}

#[test]
fn native_slots_defer_true_range_close_and_reject_only_on_use() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::TrueRange, options).unwrap();
    let too_wide = Scalar::I64(i64::MAX);
    let mut owned = codec.start(0, &storage).unwrap();
    let mut current = state_words(&codec, &owned);
    let mut candidate = vec![42.0; current.len()];
    let first = [too_wide, Scalar::F64(f64::NAN), too_wide];
    assert_eq!(codec.advance_scalar_row(&mut owned, 0, &first, Clock::Observations, &storage).unwrap(), None);
    assert_eq!(codec.advance_scalar_words(&current, &mut candidate, 0, &first, Clock::Observations, &storage).unwrap(), None);
    assert_words(&candidate, &state_words(&codec, &owned));
    std::mem::swap(&mut current, &mut candidate);

    let unchanged = candidate.clone();
    let used = [Scalar::I32(15), Scalar::F32(11.0), Scalar::F64(12.0)];
    assert!(matches!(codec.advance_scalar_words(&current, &mut candidate, 1, &used,
        Clock::Observations, &storage), Err(VolasError::Overflow(_))));
    assert_words(&candidate, &unchanged);
    assert!(matches!(codec.advance_scalar_row(&mut owned, 1, &used, Clock::Observations, &storage),
        Err(VolasError::Overflow(_))));
    assert_words(&current, &state_words(&codec, &owned));

    let skipped = [Scalar::NA(DType::I64), used[1], used[2]];
    assert_eq!(codec.advance_scalar_words(&current, &mut candidate, 1, &skipped,
        Clock::Observations, &storage).unwrap(), None);
    let mut restored = codec.restore(&candidate, &storage).unwrap();
    assert!(matches!(codec.advance_scalar_row(&mut restored, 2, &used, Clock::Observations, &storage),
        Err(VolasError::Overflow(_))));
    let mut restored = codec.start(0, &storage).unwrap();
    assert_eq!(codec.advance_scalar_row(&mut restored, 0, &used, Clock::Observations, &storage).unwrap(), None);
    assert_eq!(codec.advance_scalar_row(&mut restored, 2, &used, Clock::Observations, &storage).unwrap(), Some(4.0));
}

#[test]
fn borrowed_pipeline_keeps_native_operand_reads_and_snapshot_layouts() {
    use volas_compute::indicators::{KdjLine, Momentum};
    use volas_core::Validity;

    let valid = Validity::from_valid_iter(7, [true, true, false, true, true, true, true]).unwrap();
    let source = Column::i64_with(vec![1, 2, 0, 4, 7, 5, 2], valid).unwrap();
    let high = Column::f64(vec![5.0, 6.0, 7.0, 8.0, 11.0, 9.0, 6.0]);
    let low = Column::f64(vec![0.0, 0.0, 1.0, 2.0, 5.0, 3.0, 0.0]);
    let source_only = [&source];
    let bars = [&high, &low, &source];
    let cases: [(IndicatorKernel, &[&Column]); 3] = [
        (IndicatorKernel::Kdj { period_rsv: 3, period_k: 2, period_d: 2, init: 50.0, line: KdjLine::J }, &bars),
        (IndicatorKernel::ConnorsRsi { rsi_len: 1, streak_len: 1, rank_len: 2 }, &source_only),
        (IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom }, &source_only),
    ];
    let storage = workspace(1 << 22);
    for clock in [Clock::Positions, Clock::Observations] {
        for (kernel, inputs) in &cases {
            let options = IndicatorOptions { window_clock: clock, recursive_clock: clock, ..IndicatorOptions::default() };
            let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
            let full = codec.capture_pass(inputs, 0, 0..source.len(), &[], &storage).unwrap();
            let pass = codec.capture_pass(inputs, 0, 0..1, &[], &storage).unwrap();
            let mut frame = install(&Column::f64(vec![1.0]), options, pass);
            let layout = layouts(&codec);
            for row in 1..source.len() {
                append(&mut frame, row as f64);
                let slots: Vec<_> = inputs.iter().map(|input| {
                    if !input.is_valid(row) { Scalar::NA(input.dtype()) }
                    else if let Some(values) = input.as_i64() { Scalar::I64(values[row]) }
                    else { Scalar::F64(input.get_f64(row)) }
                }).collect();
                let previous = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
                let result = if previous.len() != codec.ring_state_words().unwrap() {
                    publish_compact(&mut frame, options, &codec, &storage, row, &slots, &previous)
                } else {
                    frame.advance_computed_in(CACHE, &storage, |df, session| {
                    session.step_ring_words_in(df, &layout, codec.max_state_words()?,
                        |words, seeds| codec.seed_ring(words, seeds).ok(), encode,
                        |_, ring, storage, resident| {
                            let value = codec.advance_scalar_ring(ring, 0, row, &slots,
                                clock, storage.unwrap(), resident)?;
                            Ok(Some(value.map_or(Scalar::NA(DType::F64), Scalar::F64)))
                        })?;
                    Ok(())
                    })
                };
                assert_scalar(result, full.values.is_valid(row).then(|| full.values.get_f64(row)));
                let borrowed = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
                let owned = codec.capture(inputs, 0, 0..row + 1, &storage).unwrap();
                assert_words(&borrowed, &state_words(&codec, &owned));
            }
        }
    }
}

#[test]
fn borrowed_lag_only_converts_the_selected_endpoints() {
    use volas_compute::indicators::Momentum;

    let storage = workspace(1 << 20);
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom }, options).unwrap();
    let prices = Column::i64(vec![1, i64::MAX, 3]);
    let complete = codec.column(&[&prices], 0, &mut MemoryBudget::host_default()).unwrap();
    assert!(!complete.is_valid(1));
    assert_eq!(complete.get_f64(2), 2.0);
    let source = Column::f64(vec![1.0]);
    let pass = codec.capture_pass(&[&source], 0, 0..1, &[], &storage).unwrap();
    let mut frame = install(&source, options, pass);
    let layout = layouts(&codec);

    for (row, input, expected) in [(1, i64::MAX, None), (2, 3, Some(2.0)), (3, 4, None)] {
        let before = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
        append(&mut frame, row as f64);
        let result = if before.len() != codec.ring_state_words().unwrap() {
            publish_compact(&mut frame, options, &codec, &storage, row, &[Scalar::I64(input)], &before)
        } else {
            frame.advance_computed_in(CACHE, &storage, |df, session| {
            session.step_ring_words_in(df, &layout, codec.max_state_words()?,
                |words, seeds| codec.seed_ring(words, seeds).ok(), encode,
                |_, ring, storage, resident| {
                    let next = codec.advance_scalar_ring(ring, 0, row, &[Scalar::I64(input)],
                        Clock::Positions, storage.unwrap(), resident)?;
                    Ok(Some(next.map_or(Scalar::NA(DType::F64), Scalar::F64)))
                })?;
            Ok(())
            })
        };
        if row == 3 {
            assert!(matches!(result, Err(VolasError::Overflow(_))));
            assert_words(&frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap(), &before);
        } else {
            assert_scalar(result, expected);
        }
    }
}

#[test]
fn observation_windows_replay_their_complete_history_after_a_head_cut() {
    use volas_compute::raw::indicators::{self as raw, Momentum};
    use volas_core::{Reduction, Validity};

    let storage = workspace(1 << 22);
    let options = IndicatorOptions::default();
    let keep = |row| !matches!(row, 2 | 4 | 9 | 10 | 12 | 16 | 21);
    let rows = 30;
    let data = [0, 4, -2, 1].map(|offset| (0..rows).map(|i| {
        6.0 * (20 + offset + (i % 5) as i32 + if offset == 1 { (i % 3) as i32 } else { 0 }) as f64
    }).collect::<Vec<_>>());
    let compact = data.each_ref().map(|values| values.iter().copied().enumerate()
        .filter_map(|(row, value)| keep(row).then_some(value)).collect::<Vec<_>>());
    let columns = data.clone().map(|values| Column::f64_with(values,
        Validity::from_valid_iter(rows, (0..rows).map(keep)).unwrap()).unwrap());
    let [open, high, low, close] = columns.each_ref();
    let [o, h, l, c] = compact.each_ref().map(Vec::as_slice);
    let bars = [open, high, low, close];
    let hlc = [high, low, close];
    let price = [close];
    let cases = [
        (IndicatorKernel::CommodityChannel { period: 4 }, hlc.as_slice(), raw::cci(h, l, c, 4, 0), 3),
        (IndicatorKernel::RelativeVigor { period: 4, signal: false }, bars.as_slice(), raw::relative_vigor(o, h, l, c, 4, 0), 6),
        (IndicatorKernel::RelativeVigor { period: 4, signal: true }, bars.as_slice(), raw::relative_vigor_signal(o, h, l, c, 4, 0), 9),
        (IndicatorKernel::WindowReduction { period: 4, reduction: Reduction::Max }, price.as_slice(), raw::hhv(c, 4), 3),
        (IndicatorKernel::LaggedMomentum { period: 3, metric: Momentum::Change }, price.as_slice(), raw::change(c, 4), 3),
    ];
    for (kernel, inputs, expected, warmup) in cases {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let layout = layouts(&codec);
        let cut = 11;
        let column = codec.column(inputs, 0, &mut MemoryBudget::host_default()).unwrap();
        let pass = codec.capture_pass(inputs, 0, 0..cut, &[], &storage).unwrap();
        let mut owned = codec.restore(&pass.after, &storage).unwrap();
        let mut frame = install(&Column::f64(data[3][..cut].to_vec()), options, pass);
        let mut observed = 0;
        for (row, &price) in data[3].iter().enumerate() {
            let expected = keep(row).then(|| {
                let i = observed;
                observed += 1;
                (i >= warmup).then_some(expected[i])
            }).flatten();
            assert_value(column.is_valid(row).then(|| column.get_f64(row)), expected);
            if row < cut { continue; }
            append(&mut frame, price);
            let values = inputs.iter().map(|input| input.is_valid(row).then(|| input.get_f64(row))).collect::<Vec<_>>();
            let actual = codec.advance_row(&mut owned, row, &values, Clock::Observations, &storage).unwrap();
            assert_value(actual, expected);
            assert_scalar(step(&mut frame, &storage, &codec, &layout, row, &values, Clock::Observations, false), expected);
            let words = frame.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
            assert_words(&words, &state_words(&codec, &owned));
        }
    }
}

#[cfg(debug_assertions)]
#[test]
fn borrowed_high_low_window_traffic_is_independent_of_period() {
    let storage = workspace(1 << 25);
    let options = IndicatorOptions::default();
    let clock = Clock::Observations;
    let mut small_window_traffic = Vec::new();
    for period in [32, 4096] {
        let high = Column::f64((0..period).map(|row| 10_000.0 - row as f64).collect());
        let low = Column::f64((0..period).map(|row| row as f64).collect());
        let close = Column::f64(vec![5_000.0; period]);
        let codec = IndicatorCodec::new(IndicatorKernel::WilliamsR { period }, options).unwrap();
        let pass = codec.capture_pass(&[&high, &low, &close], 0, 0..period, &[], &storage).unwrap();
        let mut owned = codec.restore(&pass.after, &storage).unwrap();
        let mut frame = install(&close, options, pass);
        let layouts = layouts(&codec);
        for row in period..period + 4 {
            append(&mut frame, 5_000.0);
            let prices = [Some(10_000.0 - row as f64), Some(row as f64), Some(5_000.0)];
            let (result, traffic) = volas_core::dataframe::measure_ring_traffic(|| {
                step(&mut frame, &storage, &codec, &layouts, row, &prices, clock, false)
            });
            let expected = codec.advance_row(&mut owned, row, &prices, clock, &storage).unwrap();
            assert_scalar(result, expected);
            if row != period {
                if period == 32 {
                    small_window_traffic.push(traffic);
                } else {
                    assert_eq!(traffic, small_window_traffic[row - period - 1], "row {row}");
                }
            }
        }
    }
}
