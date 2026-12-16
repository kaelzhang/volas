use volas_compute::indicators;
use volas_compute::metadata::{
    DirectionalLine, KdjLine, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{
    IndicatorCodec, IndicatorKernel, IndicatorState, KernelPass, StepOutcome, write_ring_state,
};
use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
use volas_core::materialization::{AdmittedWorkspace, StateWorkspace};
use volas_core::{Column, DType, MaterializationPlan, MemoryBudget, NanPolicy, Result, Scalar, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("borrowed indicator test", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let storage = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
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
        if expected.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
}

fn unwrap_value(outcome: StepOutcome) -> Option<f64> {
    match outcome {
        StepOutcome::Value(v) => v,
        StepOutcome::RescaleDeclined => panic!("unexpected rescale decline"),
    }
}

#[test]
fn borrowed_words_match_owned_seed_gap_and_poison_and_preserve_rejected_candidate() {
    let storage = workspace(1 << 20);
    let positioned = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let kernels = [
        IndicatorKernel::Smoothing(SmoothingCodec::ema(3)),
        IndicatorKernel::Smoothing(SmoothingCodec::wilder(3)),
        IndicatorKernel::MovingAverage(MaStage::new(3, 3).unwrap()),
        IndicatorKernel::MovingAverage(MaStage::new(3, 7).unwrap()),
        IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 1).unwrap()),
    ];
    for kernel in kernels {
        let clock = if kernel.supports_recursive_position_clock() {
            Clock::Positions
        } else {
            assert!(matches!(IndicatorCodec::new(kernel.clone(), positioned), Err(VolasError::Value(_))));
            Clock::Observations
        };
        let options = IndicatorOptions { recursive_clock: clock, ..IndicatorOptions::default() };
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
            let got = unwrap_value(
                codec.advance_scalar_words(&current, &mut candidate, row, &[value].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), clock, &storage).unwrap(),
            );
            let expected = unwrap_value(
                codec.advance_row(&mut owned, row, &[value], clock, &storage).unwrap(),
            );
            assert_value(got, expected);
            assert_words(&candidate, &state_words(&codec, &owned));
            assert_words(&current, &prior);
            std::mem::swap(&mut current, &mut candidate);
        }
        let retry = candidate.clone();
        assert!(codec.advance_scalar_words(&current, &mut candidate, 61, &[Some(9.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), clock, &storage).is_err());
        assert_words(&candidate, &retry);
        assert!(codec.advance_scalar_words(&current, &mut candidate, 62, &[], clock, &storage).is_err());
        assert_words(&candidate, &retry);
        current[0] = -1.0;
        assert!(codec.advance_scalar_words(&current, &mut candidate, 62, &[Some(9.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);

        let raise = IndicatorCodec::new(kernel, IndicatorOptions { nan_policy: NanPolicy::Raise, ..options }).unwrap();
        let current = state_words(&raise, &raise.start(50, &storage).unwrap());
        assert!(raise.advance_scalar_words(&current, &mut candidate, 50, &[Some(f64::NAN)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Positions, &storage).is_err());
        assert_words(&candidate, &retry);
    }
}

#[test]
fn borrowed_volatility_skips_incomplete_bars_and_admits_seed_scratch_before_writing() {
    let storage = workspace(1 << 20);
    let thin = workspace(1);
    let options = IndicatorOptions {
        recursive_clock: Clock::Positions,
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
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
                codec.advance_scalar_words(&current, &mut candidate, row, &bar.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Positions, &thin),
                Err(VolasError::Memory(_))
            ));
            assert_words(&candidate, &untouched);
        }
        let expected = unwrap_value(
            codec.advance_row(&mut owned, row, &bar, Clock::Positions, &storage).unwrap(),
        );
        let value = unwrap_value(
            codec.advance_scalar_words(&current, &mut candidate, row, &bar.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Positions, &storage).unwrap(),
        );
        assert_value(value, expected);
        assert_words(&candidate, &state_words(&codec, &owned));
        std::mem::swap(&mut current, &mut candidate);
    }
}

fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> Result<()> {
    let count = snapshot.len();
    write_ring_state(snapshot, 0..count, words)
}

struct RingHarness {
    after: Vec<f64>,
    before: Option<Vec<f64>>,
    ring: Option<RingBuffer>,
    state_ws: StateWorkspace,
}

impl RingHarness {
    fn install(pass: KernelPass, has_before: bool) -> Self {
        Self {
            after: pass.after,
            before: has_before.then_some(pass.before),
            ring: None,
            state_ws: StateWorkspace::admit("ring harness", 0, 1 << 24, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        }
    }

    fn words(&self) -> Vec<f64> {
        if let Some(ring) = &self.ring {
            let mut out = vec![0.0; ring.snapshot_len(RingRow::Last)];
            ring.write_snapshot(RingRow::Last, &mut out).unwrap();
            out
        } else {
            self.after.clone()
        }
    }

    fn endpoints(&self) -> [Vec<f64>; 2] {
        if let Some(ring) = &self.ring {
            let mut last = vec![0.0; ring.snapshot_len(RingRow::Last)];
            ring.write_snapshot(RingRow::Last, &mut last).unwrap();
            let prev = if ring.has_previous() {
                let mut prev = vec![0.0; ring.snapshot_len(RingRow::Previous)];
                ring.write_snapshot(RingRow::Previous, &mut prev).unwrap();
                prev
            } else {
                self.before.clone().unwrap_or_default()
            };
            [last, prev]
        } else {
            [self.after.clone(), self.before.clone().unwrap_or_default()]
        }
    }

    fn ensure_ring(&mut self, codec: &IndicatorCodec, layouts: &[RingLayout]) -> Result<&mut RingBuffer> {
        if self.ring.is_none() {
            let required = RingBuffer::required_bytes(layouts)?;
            let mut reservation = self.state_ws.claim(1, required)?;
            let mut seeds = vec![RingSeed::default(); layouts.len()];
            codec.seed_ring(&self.after, &mut seeds)?;
            self.ring = RingBuffer::open(layouts, &seeds, self.after.len(), encode, &mut reservation)?;
        }
        Ok(self.ring.as_mut().expect("opened ring"))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_ring_from(
        &mut self,
        from: RingRow,
        workspace: &AdmittedWorkspace,
        codec: &IndicatorCodec,
        layouts: &[RingLayout],
        row: usize,
        values: &[Option<f64>],
        clock: Clock,
        reject: bool,
    ) -> Result<Option<Scalar>> {
        let next_words = codec.ring_state_words()?;
        let ring = self.ensure_ring(codec, layouts)?;
        let resident = ring.allocated_bytes();
        let outcome = {
            let mut s = ring.step(from, next_words);
            let outcome = codec.advance_scalar_ring(&mut s, 0, row, &(values).iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), clock, workspace, resident)?;
            if reject {
                return Err(VolasError::Value("refused candidate".into()));
            }
            assert!(s.prepare());
            outcome
        };
        assert!(ring.commit_staged());
        let val = unwrap_value(outcome);
        Ok(Some(val.map_or(Scalar::NA(DType::F64), Scalar::F64)))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_scalar_ring(
        &mut self,
        workspace: &AdmittedWorkspace,
        codec: &IndicatorCodec,
        layouts: &[RingLayout],
        row: usize,
        slots: &[Scalar],
        clock: Clock,
    ) -> Result<Option<Scalar>> {
        let next_words = codec.state_words_for_prefix(usize::MAX)?;
        let ring = self.ensure_ring(codec, layouts)?;
        let resident = ring.allocated_bytes();
        let outcome = {
            let mut s = ring.step(RingRow::Last, next_words);
            let outcome = codec.advance_scalar_ring(&mut s, 0, row, slots, clock, workspace, resident)?;
            assert!(s.prepare());
            outcome
        };
        assert!(ring.commit_staged());
        let val = unwrap_value(outcome);
        Ok(Some(val.map_or(Scalar::NA(DType::F64), Scalar::F64)))
    }

    fn publish_compact(
        &mut self,
        codec: &IndicatorCodec,
        storage: &AdmittedWorkspace,
        row: usize,
        slots: &[Scalar],
        previous: &[f64],
    ) -> Result<Option<Scalar>> {
        self.ring = None;
        let mut compact = codec.restore(previous, storage)?;
        let absolute = compact.cursor().next_row;
        let value = unwrap_value(codec.advance_scalar_row(&mut compact, absolute, slots, codec.clock(), storage)?);
        let next = state_words(codec, &compact);
        assert!(next.len() <= codec.state_words_for_prefix(row + 1).unwrap());
        self.before = Some(previous.to_vec());
        self.after = next;
        Ok(Some(value.map_or(Scalar::NA(DType::F64), Scalar::F64)))
    }
}

#[allow(clippy::too_many_arguments)]
fn step(
    harness: &mut RingHarness,
    workspace: &AdmittedWorkspace,
    codec: &IndicatorCodec,
    layouts: &[RingLayout],
    row: usize,
    values: &[Option<f64>],
    clock: Clock,
    reject: bool,
) -> Result<Option<Scalar>> {
    harness.step_ring_from(RingRow::Last, workspace, codec, layouts, row, values, clock, reject)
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
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    layouts
}

#[test]
fn cache_word_step_retries_the_same_committed_activity() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions::default();
    let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(2)), options).unwrap();
    let price = Column::f64(vec![2.0, 4.0]);
    let pass = codec.capture_pass(&[&price], 0, 0..2, &[], &storage).unwrap();
    let mut harness = RingHarness::install(pass, true);
    let prior = harness.words();
    let advance = |harness: &mut RingHarness, reject| -> Result<Option<Scalar>> {
        assert_words(&harness.after, &prior);
        let mut candidate = vec![0.0; harness.after.len()];
        let outcome = codec.advance_scalar_words(&harness.after, &mut candidate, 2, &[Some(6.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &storage)?;
        if reject {
            return Err(VolasError::Value("refused candidate".into()));
        }
        harness.before = Some(std::mem::replace(&mut harness.after, candidate));
        let val = unwrap_value(outcome);
        Ok(Some(val.map_or(Scalar::NA(DType::F64), Scalar::F64)))
    };
    assert!(advance(&mut harness, true).is_err());
    assert_words(&harness.words(), &prior);
    assert_scalar(advance(&mut harness, false), Some(5.0));
}

#[test]
fn mixed_banks_roll_back_all_nodes_and_restore_an_unselected_stage() {
    let storage = workspace(1 << 22);
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
        let kernels = [
            (IndicatorKernel::Mavp { min_period: 1, max_period: 4, matype: volas_compute::resume::MaKind::from_matype(1).unwrap() }, 4, true),
            (IndicatorKernel::Mavp { min_period: 2, max_period: 4, matype: volas_compute::resume::MaKind::from_matype(1).unwrap() }, 3, true),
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
            let mut harness = RingHarness::install(pass, true);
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
                let before = harness.words();
                if i == 2 {
                    assert!(step(&mut harness, &storage, &codec, &layouts, absolute, values, clock, true).is_err());
                    assert_words(&harness.words(), &before);
                }
                let expected = unwrap_value(
                    codec.advance_row(&mut owned, absolute, values, clock, &storage).unwrap(),
                );
                assert_scalar(step(&mut harness, &storage, &codec, &layouts, absolute, values, clock, false), expected);
                let [words, prev_words] = harness.endpoints();
                assert_words(&prev_words, &before);
                assert_words(&words, &state_words(&codec, &owned));
                owned = codec.restore(&words, &storage).unwrap();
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
        let mut harness = RingHarness::install(pass, true);
        let layouts = layouts(&codec);

        for row in period..period + 2 {
            let price = value_at(row);
            let values = [Some(price)];
            let mut advance = || step(&mut harness, &storage, &codec, &layouts, row, &values, clock, false);
            let result = if row == period {
                advance()
            } else {
                #[cfg(volas_test_work)]
                {
                    let (result, traffic) = volas_compute::ring::measure_ring_traffic(advance);
                    assert!(traffic[0] + traffic[1] < period, "extrema step touched {traffic:?} words");
                    result
                }
                #[cfg(not(volas_test_work))]
                advance()
            };
            let oldest = row + 1 - period;
            let expected = Some(if returns_index { oldest as f64 } else { value_at(oldest) + 0.0 });
            assert_scalar(result, expected);
            assert_value(
                unwrap_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap()),
                expected,
            );
            assert_words(&harness.endpoints()[0], &state_words(&codec, &owned));
        }

        let before = harness.endpoints();
        let row = period + 2;
        let winner = -5.0 * direction;
        let values = [Some(winner)];
        assert!(matches!(
            step(&mut harness, &storage, &codec, &layouts, row, &values, clock, true),
            Err(VolasError::Value(message)) if message == "refused candidate"
        ));
        let rejected = harness.endpoints();
        assert_words(&rejected[0], &before[0]);
        assert_words(&rejected[1], &before[1]);

        let expected = Some(if returns_index { row as f64 } else { winner });
        assert_scalar(step(&mut harness, &storage, &codec, &layouts, row, &values, clock, false), expected);
        assert_value(
            unwrap_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap()),
            expected,
        );
        let committed = harness.endpoints();
        assert_words(&committed[0], &state_words(&codec, &owned));
        assert_words(&committed[1], &before[0]);

        let price = value_at(row);
        let values = [Some(price)];
        let oldest = row + 1 - period;
        let expected = Some(if returns_index { oldest as f64 } else { value_at(oldest) });
        assert_scalar(
            harness.step_ring_from(RingRow::Previous, &storage, &codec, &layouts, row, &values, clock, false),
            expected,
        );
        let mut owned = codec.restore(&before[0], &storage).unwrap();
        assert_value(
            unwrap_value(codec.advance_row(&mut owned, row, &values, clock, &storage).unwrap()),
            expected,
        );
        let replaced = harness.endpoints();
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
        let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: period, max_period: period, matype: volas_compute::resume::MaKind::from_matype(matype).unwrap() }, options).unwrap();
        let price = Column::f64(vec![f64::MAX; period]);
        let periods = Column::f64(vec![period as f64; period]);
        let pass = codec.capture_pass(&[&price, &periods], 0, 0..period, &[], &storage).unwrap();
        let mut harness = RingHarness::install(pass, true);
        let layouts = layouts(&codec);
        let values = [Some(f64::MAX), Some(period as f64)];

        assert_scalar(step(&mut harness, &storage, &codec, &layouts, period, &values, clock, false), Some(f64::MAX));
        for (row, expected) in [(period + 1, Some(f64::MAX)), (period + 2, Some(f64::MAX)), (period + period / 2, None)] {
            let advance = || step(&mut harness, &storage, &codec, &layouts, row, &values, clock, false);
            #[cfg(volas_test_work)]
            let (result, traffic) = volas_compute::ring::measure_ring_traffic(advance);
            #[cfg(not(volas_test_work))]
            let result = {
                let mut advance = advance;
                advance()
            };
            assert_scalar(result, expected);
            #[cfg(volas_test_work)]
            assert!(traffic[0] + traffic[1] < period, "ring step at {row} touched {traffic:?} words");
        }
        let words = harness.words();
        let mut seeds = [RingSeed::default()];
        codec.seed_ring(&words, &mut seeds).unwrap();
        let restart = period + period / 2;
        assert_eq!(seeds[0].positions, &[restart as f64]);
        let mut restored = codec.restore(&words, &storage).unwrap();
        for row in restart + 1..restart + period - 1 {
            assert_eq!(codec.advance_row(&mut restored, row, &values, clock, &storage).unwrap(), StepOutcome::Value(None));
        }
        assert_value(
            unwrap_value(codec.advance_row(&mut restored, restart + period - 1, &values, clock, &storage).unwrap()),
            Some(f64::MAX),
        );
    }
}

#[test]
fn directional_rating_borrows_its_lag_with_bounded_traffic_and_keeps_both_snapshots() {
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
            let mut harness = RingHarness::install(pass, start > 1);
            let layout = layouts(&codec);
            let mut previous = state_words(&codec, &owned);
            #[cfg(volas_test_work)]
            let mut opened = false;
            for (row, _) in prices.iter().enumerate().skip(start) {
                let values = inputs.map(|input| input.is_valid(row).then(|| input.get_f64(row)));
                let expected = unwrap_value(
                    codec.advance_row(&mut owned, origin + row, &values, clock, &storage).unwrap(),
                );
                let ready = previous.len() == codec.ring_state_words().unwrap();
                let advance = || {
                    if ready {
                        return step(&mut harness, &storage, &codec, &layout, origin + row, &values, clock, false);
                    }
                    let slots = values.map(|value| value.map_or(Scalar::NA(DType::F64), Scalar::F64));
                    harness.publish_compact(&codec, &storage, row, &slots, &previous)
                };
                #[cfg(volas_test_work)]
                let (result, [reads, writes]) = volas_compute::ring::measure_ring_traffic(advance);
                #[cfg(not(volas_test_work))]
                let result = { let mut advance = advance; advance() };
                assert_scalar(result, expected);
                assert_value(column.is_valid(row).then(|| column.get_f64(row)), expected);
                assert_value(full.values.is_valid(row).then(|| full.values.get_f64(row)), expected);
                #[cfg(volas_test_work)]
                {
                    if opened || !ready {
                        assert!(reads < 100 && writes < 100, "period {period}, row {row}, {reads} reads and {writes} writes");
                    } else {
                        let opening = 4 * codec.ring_state_words().unwrap() + 100;
                        assert!(reads < opening && writes < opening, "opening period {period}, {reads} reads and {writes} writes");
                    }
                    opened |= ready;
                }
                let [current, prev_words] = harness.endpoints();
                assert_words(&current, &state_words(&codec, &owned));
                assert_words(&prev_words, &previous);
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
        let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: volas_compute::resume::MaKind::from_matype(matype).unwrap() }, options).unwrap();
        let reference = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(3, matype).unwrap()), options).unwrap();
        let price = Column::f64(values.to_vec());
        let expected = reference.capture_pass(&[&price], 0, 0..values.len(), &[], &storage).unwrap().values;
        let price = Column::f64(values[..2].to_vec());
        let periods = Column::f64(vec![2.0; 2]);
        let pass = codec.capture_pass(&[&price, &periods], 0, 0..2, &[], &storage).unwrap();
        let mut harness = RingHarness::install(pass, true);
        let layouts = layouts(&codec);
        for (row, &price) in values.iter().enumerate().skip(2) {
            let selected = [Some(price), Some(3.0)];
            assert_scalar(
                step(&mut harness, &storage, &codec, &layouts, row, &selected, clock, false),
                expected.is_valid(row).then(|| expected.get_f64(row)),
            );
            let words = harness.words();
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
    let codec = IndicatorCodec::new(IndicatorKernel::Mavp { min_period: period, max_period: period, matype: volas_compute::resume::MaKind::from_matype(6).unwrap() }, options).unwrap();
    let prices: Vec<_> = (0..period + 4).map(|i| match i % 4 {
        0 => f64::MAX,
        1 => -f64::MAX,
        2 => 0.0,
        _ => 1.0,
    }).collect();
    let full_prices = Column::f64(prices.clone());
    let expected = indicators::kama(
        &full_prices,
        period,
        0,
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let price = Column::f64(prices[..period].to_vec());
    let periods = Column::f64(vec![period as f64; period]);
    let pass = codec.capture_pass(&[&price, &periods], 0, 0..period, &[], &storage).unwrap();
    let layouts = layouts(&codec);
    assert_eq!(layouts[0].reach, period + 1);
    let mut harness = RingHarness::install(pass, true);
    assert_scalar(
        step(&mut harness, &storage, &codec, &layouts, period, &[Some(prices[period]), Some(period as f64)], clock, false),
        Some(expected.get_f64(period)),
    );

    for (offset, &price) in prices[period + 1..].iter().enumerate() {
        let row = period + 1 + offset;
        let values = [Some(price), Some(period as f64)];
        let advance = || step(&mut harness, &storage, &codec, &layouts, row, &values, clock, false);
        #[cfg(volas_test_work)]
        let (result, traffic) = volas_compute::ring::measure_ring_traffic(advance);
        #[cfg(not(volas_test_work))]
        let result = {
            let mut advance = advance;
            advance()
        };
        assert_scalar(result, Some(expected.get_f64(row)));
        #[cfg(volas_test_work)]
        assert!(traffic[0] + traffic[1] < period, "KAMA step at {row} touched {traffic:?} words");
        let words = harness.words();
        codec.restore(&words, &storage).unwrap();
    }
}

#[test]
fn true_range_preflights_native_slots_before_warmup_or_nan_handling() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::TrueRange, options).unwrap();
    let too_wide = Scalar::I64(i64::MAX);
    let mut owned = codec.start(0, &storage).unwrap();
    let mut current = state_words(&codec, &owned);
    let mut candidate = vec![42.0; current.len()];
    let untouched = candidate.clone();
    let invalid = [too_wide, Scalar::F64(f64::NAN), too_wide];
    for outcome in [
        codec.advance_scalar_row(&mut owned, 0, &invalid, Clock::Observations, &storage),
        codec.advance_scalar_words(&current, &mut candidate, 0, &invalid, Clock::Observations, &storage),
    ] {
        assert!(matches!(outcome, Err(VolasError::PrecisionLoss(message)) if message.ends_with("at row 0")));
    }
    assert_words(&current, &state_words(&codec, &owned));
    assert_words(&candidate, &untouched);

    let used = [Scalar::I32(15), Scalar::F32(11.0), Scalar::F64(12.0)];
    assert_eq!(codec.advance_scalar_row(&mut owned, 0, &used, Clock::Observations, &storage).unwrap(), StepOutcome::Value(None));
    assert_eq!(codec.advance_scalar_words(&current, &mut candidate, 0, &used, Clock::Observations, &storage).unwrap(), StepOutcome::Value(None));
    assert_words(&candidate, &state_words(&codec, &owned));
    std::mem::swap(&mut current, &mut candidate);

    let unchanged = candidate.clone();
    let invalid_close = [used[0], used[1], too_wide];
    for outcome in [
        codec.advance_scalar_words(&current, &mut candidate, 1, &invalid_close, Clock::Observations, &storage),
        codec.advance_scalar_row(&mut owned, 1, &invalid_close, Clock::Observations, &storage),
    ] {
        assert!(matches!(outcome, Err(VolasError::PrecisionLoss(message)) if message.ends_with("at row 1")));
    }
    assert_words(&candidate, &unchanged);
    assert_words(&current, &state_words(&codec, &owned));

    let skipped = [Scalar::NA(DType::I64), used[1], used[2]];
    assert_eq!(
        codec.advance_scalar_words(&current, &mut candidate, 1, &skipped, Clock::Observations, &storage).unwrap(),
        StepOutcome::Value(None),
    );
    let mut restored = codec.restore(&candidate, &storage).unwrap();
    assert_eq!(
        codec.advance_scalar_row(&mut restored, 2, &used, Clock::Observations, &storage).unwrap(),
        StepOutcome::Value(Some(4.0)),
    );
    assert_eq!(
        codec.advance_scalar_row(&mut owned, 2, &used, Clock::Observations, &storage).unwrap(),
        StepOutcome::Value(Some(4.0)),
    );
}

#[test]
fn borrowed_pipeline_keeps_native_operand_reads_and_snapshot_layouts() {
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
            let recursive_clock = if clock == Clock::Positions && !kernel.supports_recursive_position_clock() {
                let rejected = IndicatorOptions { window_clock: clock, recursive_clock: clock, ..IndicatorOptions::default() };
                assert!(matches!(IndicatorCodec::new(kernel.clone(), rejected), Err(VolasError::Value(_))));
                Clock::Observations
            } else {
                clock
            };
            let options = IndicatorOptions { window_clock: clock, recursive_clock, ..IndicatorOptions::default() };
            let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
            let full = codec.capture_pass(inputs, 0, 0..source.len(), &[], &storage).unwrap();
            let pass = codec.capture_pass(inputs, 0, 0..1, &[], &storage).unwrap();
            let mut harness = RingHarness::install(pass, false);
            let layout = layouts(&codec);
            for row in 1..source.len() {
                let slots: Vec<_> = inputs.iter().map(|input| {
                    if !input.is_valid(row) { Scalar::NA(input.dtype()) }
                    else if let Some(values) = input.as_i64() { Scalar::I64(values[row]) }
                    else { Scalar::F64(input.get_f64(row)) }
                }).collect();
                let previous = harness.words();
                let result = if previous.len() != codec.ring_state_words().unwrap() {
                    harness.publish_compact(&codec, &storage, row, &slots, &previous)
                } else {
                    harness.step_scalar_ring(&storage, &codec, &layout, row, &slots, clock)
                };
                assert_scalar(result, full.values.is_valid(row).then(|| full.values.get_f64(row)));
                let borrowed = harness.words();
                let owned = codec.capture(inputs, 0, 0..row + 1, &storage).unwrap();
                assert_words(&borrowed, &state_words(&codec, &owned));
            }
        }
    }
}

#[test]
fn borrowed_lag_preflights_positions_outside_its_endpoint_reads() {
    let storage = workspace(1 << 20);
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom }, options).unwrap();
    let prices = Column::i64(vec![1, i64::MAX, 3]);
    let error = codec.column(&[&prices], 0, &mut MemoryBudget::host_default()).unwrap_err();
    assert!(matches!(&error, VolasError::PrecisionLoss(message) if message.contains("row 1")));
    let admissible = Column::i64(vec![1, 2, 3]);
    let complete = codec.column(&[&admissible], 0, &mut MemoryBudget::host_default()).unwrap();
    assert!(!complete.is_valid(1));
    assert_eq!(complete.get_f64(2), 2.0);
    let source = Column::f64(vec![1.0]);
    let pass = codec.capture_pass(&[&source], 0, 0..1, &[], &storage).unwrap();
    let mut harness = RingHarness::install(pass, false);
    let layout = layouts(&codec);

    for (row, input, expected) in [(1, 2, None), (2, 3, Some(2.0)), (3, 4, Some(2.0))] {
        let before = harness.words();
        let publish = |harness: &mut RingHarness, input| {
            let slots = [Scalar::I64(input)];
            if before.len() != codec.ring_state_words().unwrap() {
                harness.publish_compact(&codec, &storage, row, &slots, &before)
            } else {
                harness.step_scalar_ring(&storage, &codec, &layout, row, &slots, Clock::Positions)
            }
        };
        assert!(matches!(publish(&mut harness, i64::MAX), Err(VolasError::PrecisionLoss(message))
            if message.ends_with(&format!("at row {row}"))));
        assert_words(&harness.words(), &before);
        assert_scalar(publish(&mut harness, input), expected);
    }
}

#[test]
fn observation_windows_replay_their_complete_history_after_a_head_cut() {
    use volas_core::{Reduction, Validity};

    let storage = workspace(1 << 22);
    let options = IndicatorOptions::default();
    let keep = |row| !matches!(row, 2 | 4 | 9 | 10 | 12 | 16 | 21);
    let rows = 30;
    let data = [0, 4, -2, 1].map(|offset| (0..rows).map(|i| {
        6.0 * (20 + offset + (i % 5) as i32 + if offset == 1 { (i % 3) as i32 } else { 0 }) as f64
    }).collect::<Vec<_>>());
    let compact_cols = data.each_ref().map(|values| {
        Column::f64(
            values
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(row, value)| keep(row).then_some(value))
                .collect(),
        )
    });
    let columns = data.clone().map(|values| Column::f64_with(values,
        Validity::from_valid_iter(rows, (0..rows).map(keep)).unwrap()).unwrap());
    let [open, high, low, close] = columns.each_ref();
    let [co, ch, cl, cc] = compact_cols.each_ref();
    let bars = [open, high, low, close];
    let hlc = [high, low, close];
    let price = [close];
    let c_bars = [co, ch, cl, cc];
    let c_hlc = [ch, cl, cc];
    let c_price = [cc];
    let cases = [
        (IndicatorKernel::CommodityChannel { period: 4 }, hlc.as_slice(), c_hlc.as_slice(), 3),
        (IndicatorKernel::RelativeVigor { period: 4, signal: false }, bars.as_slice(), c_bars.as_slice(), 6),
        (IndicatorKernel::RelativeVigor { period: 4, signal: true }, bars.as_slice(), c_bars.as_slice(), 9),
        (IndicatorKernel::WindowReduction { period: 4, reduction: Reduction::Max }, price.as_slice(), c_price.as_slice(), 3),
        (IndicatorKernel::LaggedMomentum { period: 3, metric: Momentum::Change }, price.as_slice(), c_price.as_slice(), 3),
    ];
    for (kernel, inputs, compact_inputs, warmup) in cases {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let expected_col = codec.column(compact_inputs, 0, &mut MemoryBudget::host_default()).unwrap();
        let layout = layouts(&codec);
        let cut = 11;
        let column = codec.column(inputs, 0, &mut MemoryBudget::host_default()).unwrap();
        let pass = codec.capture_pass(inputs, 0, 0..cut, &[], &storage).unwrap();
        let mut owned = codec.restore(&pass.after, &storage).unwrap();
        let mut harness = RingHarness::install(pass, true);
        let mut observed = 0;
        for row in 0..rows {
            let expected = keep(row).then(|| {
                let i = observed;
                observed += 1;
                (i >= warmup).then(|| expected_col.get_f64(i))
            }).flatten();
            assert_value(column.is_valid(row).then(|| column.get_f64(row)), expected);
            if row < cut { continue; }
            let values = inputs.iter().map(|input| input.is_valid(row).then(|| input.get_f64(row))).collect::<Vec<_>>();
            let actual = unwrap_value(
                codec.advance_row(&mut owned, row, &values, Clock::Observations, &storage).unwrap(),
            );
            assert_value(actual, expected);
            assert_scalar(step(&mut harness, &storage, &codec, &layout, row, &values, Clock::Observations, false), expected);
            let words = harness.words();
            assert_words(&words, &state_words(&codec, &owned));
        }
    }
}

#[cfg(volas_test_work)]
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
        let mut harness = RingHarness::install(pass, true);
        let layouts = layouts(&codec);
        for row in period..period + 4 {
            let prices = [Some(10_000.0 - row as f64), Some(row as f64), Some(5_000.0)];
            let (result, traffic) = volas_compute::ring::measure_ring_traffic(|| {
                step(&mut harness, &storage, &codec, &layouts, row, &prices, clock, false)
            });
            let expected = unwrap_value(
                codec.advance_row(&mut owned, row, &prices, clock, &storage).unwrap(),
            );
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
