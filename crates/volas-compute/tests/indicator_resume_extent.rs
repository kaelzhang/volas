use volas_compute::indicators;
use volas_compute::metadata::{DirectionalLine, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DType, MaterializationPlan, MemoryBudget, Reduction, Scalar, VolasError};
use volas_compute::Clock;

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test indicator state", 100);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let storage = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    storage
}

#[test]
fn huge_adxr_has_no_lag_allocation_before_the_first_adx() {
    let columns = [3.0, 1.0, 2.0].map(|x| Column::f64(vec![x; 10]));
    let inputs = columns.each_ref();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 100_000_000 },
        Default::default(),
    ).unwrap();
    assert_eq!(codec.peak_state_bytes_for_prefix(11).unwrap(), 0);
    let batch = codec.column(&inputs, 0, &mut MemoryBudget::with_cap(Some(4096))).unwrap();
    let pass = codec.capture_pass(&inputs, 0, 0..10, &[2, 4, 6], &workspace(4096)).unwrap();
    assert_eq!(pass.points.len(), 3);
    assert!(pass.after.len() < 100);
    for row in 0..10 {
        assert_eq!(batch.numeric_scalar_at(row).unwrap(), Scalar::NA(DType::F64));
        assert_eq!(pass.values.numeric_scalar_at(row).unwrap(), Scalar::NA(DType::F64));
    }
    let storage = workspace(0);
    let mut state = codec.restore(&pass.after, &storage).unwrap();
    assert_eq!(codec.advance_row(&mut state, 10, &[Some(3.0), Some(1.0), Some(2.0)],
        Clock::Observations, &storage).unwrap(), StepOutcome::Value(None));
    assert_eq!(state.cursor().next_row, 11);
}

#[test]
fn sparse_rating_never_reserves_an_unreached_lag() {
    let rows = 400;
    let close = Column::f64_with(vec![2.0; rows],
        volas_core::Validity::from_valid_iter(rows, std::iter::repeat_n(false, rows)).unwrap()).unwrap();
    let high = Column::f64(vec![3.0; rows]);
    let low = Column::f64(vec![1.0; rows]);
    let codec = IndicatorCodec::new(IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 100 },
        Default::default()).unwrap();
    let storage = workspace(0);
    let state = codec.capture(&[&high, &low, &close], 0, 0..rows, &storage).unwrap();
    assert_eq!(state.word_len(), codec.state_words_for_prefix(0).unwrap());
    assert_eq!(state.cursor().next_row, rows);
}

#[test]
fn rating_state_grows_only_after_adx_and_resumes_across_warmup() {
    let columns = [3.0, 1.0, 2.0].map(|x| Column::f64(vec![x; 15]));
    let inputs = columns.each_ref();
    let codec = IndicatorCodec::new(IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 3 },
        Default::default()).unwrap();
    let storage = workspace(16_384);
    let pass = codec.capture_pass(&inputs, 20, 0..15, &[5, 6, 7, 8, 9], &storage).unwrap();
    let marks: Vec<_> = pass.points.iter().map(|(_, words)| words).collect();
    assert!(marks[0].len() < marks[1].len());
    assert!(marks[1].len() < marks[2].len());
    assert!(marks[2].len() < marks[3].len());
    assert_eq!(marks[3].len(), marks[4].len());
    let mut state = codec.restore(marks[0], &workspace(0)).unwrap();
    for local in 5..15 {
        let storage = workspace(codec.peak_state_bytes_for_prefix(local + 1).unwrap());
        let value = codec.advance_row(&mut state, 20 + local, &[Some(3.0), Some(1.0), Some(2.0)],
            Clock::Observations, &storage).unwrap();
        assert_eq!(value, StepOutcome::Value(pass.values.is_valid(local).then(|| pass.values.get_f64(local))));
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        state = codec.restore(&words, &storage).unwrap();
    }
}

#[test]
fn a_short_window_restores_with_its_retained_extent() {
    let price = Column::f64((0..20).map(f64::from).collect());
    for kernel in [
        IndicatorKernel::MovingAverage(MaStage::new(100_000_000, 0).unwrap()),
        IndicatorKernel::WindowReduction { period: 100_000_000, reduction: Reduction::Max },
    ] {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let cap = codec.peak_state_bytes_for_prefix(price.len()).unwrap();
        assert!(cap < 1024);
        let storage = workspace(cap);
        let state = codec.capture(&[&price], 0, 0..price.len(), &storage).unwrap();
        let mut words = vec![0.0; state.word_len()];
        assert_eq!(words.len(), codec.state_words_for_prefix(price.len()).unwrap());
        assert!(words.len() < 160);
        codec.write_words(&state, &mut words).unwrap();
        let mut state = codec.restore(&words, &storage).unwrap();
        let next_bytes = codec.peak_state_bytes_for_prefix(21).unwrap();
        // A restored extent is still live while the next extent is staged.
        // The fresh-prefix quote alone cannot fund that transaction.
        let advance = |state: &mut _, bytes| {
            codec.advance_row(state, 20, &[Some(20.0)], codec.clock(), &workspace(bytes))
        };
        assert!(matches!(advance(&mut state, next_bytes), Err(VolasError::Memory(_))));
        let mut after_refusal = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut after_refusal).unwrap();
        assert_eq!(after_refusal.iter().map(|word| word.to_bits()).collect::<Vec<_>>(),
            words.iter().map(|word| word.to_bits()).collect::<Vec<_>>());
        assert!(matches!(advance(&mut state, cap + next_bytes - 1), Err(VolasError::Memory(_))));
        assert_eq!(advance(&mut state, cap + next_bytes).unwrap(), StepOutcome::Value(None));
    }
}

#[test]
fn flow_state_reads_first_price_without_its_volume() {
    let high = Column::f64(vec![3.0, 4.0, 3.0]);
    let low = Column::f64(vec![1.0, 2.0, 1.0]);
    let close = Column::f64(vec![2.0, 3.0, 2.0]);
    let wide_volume = Column::i64(vec![i64::MAX, 10, 10]);
    let volume = Column::f64(vec![f64::NAN, 10.0, 10.0]);
    let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Raise, ..Default::default() };
    let storage = workspace(1 << 16);
    let mfi = [&high, &low, &close, &volume];
    let vr = [&close, &volume];
    for (kernel, inputs, value) in [
        (IndicatorKernel::MoneyFlowIndex { period: 2 }, mfi.as_slice(), 60.0),
        (IndicatorKernel::VolumeRatio { period: 2 }, vr.as_slice(), 100.0),
    ] {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let mut wide = inputs.to_vec();
        *wide.last_mut().unwrap() = &wide_volume;
        let error = codec.capture_pass(&wide, 0, 0..3, &[1], &storage)
            .err().expect("the whole input column must fit the arithmetic domain");
        assert!(matches!(error, volas_core::VolasError::PrecisionLoss(message)
            if message.ends_with(" at row 0")));
        let output = codec.capture_pass(inputs, 0, 0..3, &[1], &storage).unwrap();
        assert_eq!(output.values.null_count(), 2);
        assert_eq!(output.values.get_f64(2).to_bits(), f64::to_bits(value));
    }
}

#[test]
fn five_typed_indicators_restore_from_every_anchor_and_match_their_original_kernels() {
    let n = 48;
    let close: Vec<_> = (0..n).map(|i| 20.0 + (i * 13 % 17) as f64 * 0.125).collect();
    let high: Vec<_> = close.iter().enumerate().map(|(i, x)| x + 1.0 + (i % 3) as f64 * 0.25).collect();
    let low: Vec<_> = close.iter().map(|x| x - 0.75).collect();
    let volume: Vec<_> = (0..n).map(|i| (i * 3 % 19) as f64 + 100.0).collect();
    let columns = [&high, &low, &close, &volume].map(|values| Column::f64(values.clone()));
    let side = [&columns[2], &columns[3]];
    let columns = columns.each_ref();
    let period = 5;
    let marks = [4, 12, 29];
    let storage = workspace(1 << 20);
    let opts = volas_compute::IndicatorOptions::default();
    let mut ref_budget = MemoryBudget::with_cap(Some(1 << 20));
    let expected_cases = [
        (
            IndicatorKernel::MassIndex { period },
            &columns[..2],
            indicators::mass_index(columns[0], columns[1], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::ChaikinMoneyFlow { period },
            &columns[..],
            indicators::cmf(columns[0], columns[1], columns[2], columns[3], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::VolumeRatio { period },
            &side[..],
            indicators::vr(side[0], side[1], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::Coppock { period, long: 4, short: 2 },
            &columns[2..3],
            indicators::coppock(columns[2], period, 4, 2, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::MoneyFlowIndex { period },
            &columns[..],
            indicators::mfi(columns[0], columns[1], columns[2], columns[3], period, 0, opts, &mut ref_budget).unwrap(),
        ),
    ];
    for (kernel, inputs, expected) in expected_cases {
        let mut budget = MemoryBudget::with_cap(Some(1 << 20));
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let batch = codec.column(inputs, 0, &mut budget).unwrap();
        let pass = codec.capture_pass(inputs, 0, 0..n, &marks, &storage).unwrap();
        assert_eq!(pass.points.len(), marks.len());
        for row in 0..n {
            assert_eq!(batch.is_valid(row), pass.values.is_valid(row), "row {row}");
            assert_eq!(batch.is_valid(row), expected.is_valid(row), "row {row}");
            if expected.is_valid(row) {
                let exp = expected.get_f64(row);
                if exp.is_nan() {
                    assert!(batch.get_f64(row).is_nan(), "row {row}");
                    assert!(pass.values.get_f64(row).is_nan(), "row {row}");
                } else {
                    assert_eq!(batch.get_f64(row).to_bits(), exp.to_bits(), "row {row}");
                    assert_eq!(pass.values.get_f64(row).to_bits(), exp.to_bits(), "row {row}");
                }
            }
        }
        for (end, words) in pass.points.iter() {
            let mut live = codec.restore(words, &storage).unwrap();
            let mut row = [None; 4];
            for (value, column) in row.iter_mut().zip(inputs) { *value = Some(column.get_f64(end)); }
            let value = codec.advance_row(&mut live, end, &row[..inputs.len()], codec.clock(), &storage).unwrap();
            let StepOutcome::Value(val) = value else {
                panic!("unexpected rescale decline at row {end}");
            };
            assert_eq!(val.map(f64::to_bits), batch.is_valid(end).then(|| batch.get_f64(end).to_bits()));
        }
    }
}


mod retained_mavp_checkpoint {
    use volas_compute::resume::MavpSource;
    use volas_compute::{IndicatorCodec, IndicatorKernel};
    use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
    use volas_core::{Column, MemoryBudget};
    use volas_compute::IndicatorOptions;

    fn budget() -> MemoryBudget {
        MemoryBudget::host_default()
    }

    fn ample_workspace() -> AdmittedWorkspace {
        let mut plan = MaterializationPlan::new("resume window test", 1);
        let slot = plan.push_workspace(0, 0);
        let mut b = MemoryBudget::with_cap(Some(64 * 1024 * 1024));
        let mut scope = b.scope();
        let (admitted, ws) = plan.admit_with_conditional_workspace(&mut scope, slot).unwrap();
        admitted.finish();
        scope.commit();
        ws
    }

    #[test]
    fn mavp_covered_decode_state_admits_retained_prefix_memory() {
        let b = budget();
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: volas_compute::resume::MaKind::from_matype(1).unwrap() },
            IndicatorOptions::default(),
        )
        .unwrap();
        let n = 600;
        let prices = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
        let selectors = Column::f64(vec![2.0; n]);
        let source = MavpSource::new(&prices, &selectors, 0..n, 500).unwrap();
        let ws = ample_workspace();
        let pass = codec.capture_mavp_pass(&source, 0..n, &[], &ws).unwrap();
        let original = source.with_keep_from(0).unwrap();
        let base = codec.quote_mavp(&original, 0..n, &[], &ws).unwrap();
        assert_eq!(pass.after.len(), base.after_words + 3 * 500);
        let decoded = codec.restore_mavp(&pass.after, &source, &b.workspace("indicator checkpoint"));
        assert!(
            decoded.is_ok(),
            "MAVP covered checkpoint must decode under host budget: {:?}",
            decoded.err()
        );
    }
}

#[test]
fn activated_mavp_keeps_fixed_checkpoint_and_resident_capacity() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_compute::IndicatorOptions;

    let room = workspace(1 << 20);
    for clock in [Clock::Observations, Clock::Positions] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp { min_period: 2, max_period: 2, matype: MaKind::from_matype(1).unwrap() },
            IndicatorOptions { window_clock: clock, recursive_clock: clock, ..Default::default() },
        ).unwrap();
        let initial_price = Column::f64(vec![]);
        let initial = MavpSource::new(&initial_price, &initial_price, 0..0, 0 ).unwrap();
        let pass = codec.capture_mavp_pass(&initial, 0..0, &[], &room).unwrap();
        let mut state = codec.restore_mavp(&pass.after, &initial, &room).unwrap();
        let mut plateau = None;
        for row in 0_usize..128 {
            let start = (row + 1).saturating_sub(3);
            let price = Column::f64((start..=row).map(|i| 100.0 + i as f64).collect());
            let periods = Column::f64(vec![2.0; row + 1 - start]);
            let source = MavpSource::new(&price, &periods, start..row + 1, start ).unwrap();
            let value = codec.advance_mavp(&mut state, &source, &room).unwrap();
            assert_eq!(value, (row > 0).then_some(99.5 + row as f64));
            let quote = codec.quote_mavp_retention(&state, &source).unwrap();
            let extent = (quote.words, quote.peak_state_bytes, quote.retained_price_bytes);
            if row > 1 {
                assert_eq!(extent, *plateau.get_or_insert(extent));
                assert_eq!(quote.retained_price_bytes, 0);
            }
            if row % 7 == 0 {
                let mut record = vec![0.0; state.word_len()];
                codec.write_words(&state, &mut record).unwrap();
                if row > 1 {
                    // Removing the only active lane leaves a dormant period
                    // whose displaced prices are absent from the record.
                    let missing_lane = &record[..31 + 2 * 5];
                    assert!(matches!(codec.restore_mavp(missing_lane, &source, &room), Err(VolasError::Value(_))));
                }
                state = codec.restore_mavp(&record, &source, &room).unwrap();
            }
        }
    }
}

#[test]
fn dormant_finite_mavp_reads_the_original_trailing_observations_after_eviction() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_compute::IndicatorOptions;
    use volas_core::Validity;

    let room = workspace(1 << 20);
    let price = Column::f64_with(
        vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 0.0, 108.0, 109.0, 110.0],
        Validity::from_valid_iter(11, (0..11).map(|i| i != 7)).unwrap(),
    ).unwrap();
    let periods = Column::f64((0..11).map(|i| if i < 9 { 2.0 } else { 3.0 }).collect());
    for clock in [Clock::Observations, Clock::Positions] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(0).unwrap() },
            IndicatorOptions { window_clock: clock, ..Default::default() },
        ).unwrap();
        let source = MavpSource::new(&price, &periods, 0..11, 9 ).unwrap();
        let initial = codec.capture_mavp_pass(&source, 0..9, &[], &room).unwrap();
        let mut state = codec.restore_mavp(&initial.after, &source, &room).unwrap();
        let tail_price = Column::f64(vec![109.0, 110.0]);
        let tail_periods = Column::f64(vec![3.0; 2]);
        let tail = MavpSource::new(&tail_price, &tail_periods, 9..11, 9 ).unwrap();
        let quote = codec.quote_mavp_retention(&state, &tail).unwrap();
        let observations = if clock == Clock::Observations { 2 } else { 1 };
        // The retained entries encode absolute row coordinates and payload in three words.
        let no_retention = source.with_keep_from(0).unwrap();
        let uncompressed = codec.quote_mavp(&no_retention, 0..9, &[], &room).unwrap();
        assert_eq!(quote.words, uncompressed.after_words + observations * 3);
        let expected = if clock == Clock::Observations { Some((106.0 + 108.0 + 109.0) / 3.0) } else { None };
        assert_eq!(codec.advance_mavp(&mut state, &tail, &room).unwrap(), expected);
        assert_eq!(codec.advance_mavp(&mut state, &tail, &room).unwrap(), Some(109.0));
    }
}

#[test]
fn visible_observations_displace_evicted_prices_before_a_finite_period_is_selected() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_core::Validity;

    let room = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(0).unwrap() },
        volas_compute::IndicatorOptions { window_clock: Clock::Observations, ..Default::default() },
    ).unwrap();
    let prices = Column::f64_with(
        vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 0.0, 107.0, 108.0],
        Validity::from_valid_iter(9, (0..9).map(|row| row != 6)).unwrap(),
    ).unwrap();
    let selectors = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0]);
    let source = MavpSource::new(&prices, &selectors, 0..9, 5 ).unwrap();
    let no_eviction = MavpSource::new(&prices, &selectors, 0..9, 0 ).unwrap();
    let marks = [5, 6, 7, 8];
    let evicted = codec.capture_mavp_pass(&source, 0..8, &marks, &room).unwrap();
    let original = codec.capture_mavp_pass(&no_eviction, 0..8, &marks, &room).unwrap();
    // Period 3 needs two earlier observations. At the marks, respectively zero,
    // one, one and two of those observations remain visible.
    for (end, retained) in [(5, 2), (6, 1), (7, 1), (8, 0)] {
        let words = evicted.points.at(end).unwrap();
        assert_eq!(words.len(), original.points.at(end).unwrap().len() + 3 * retained);
        assert_eq!(codec.restore_mavp(words, &source, &room).unwrap().cursor().next_row, end);
    }
    let mut state = codec.restore_mavp(&evicted.after, &source, &room).unwrap();
    let tail_prices = prices.slice(5, 9).unwrap();
    let tail_selectors = selectors.slice(5, 9).unwrap();
    let tail = MavpSource::new(&tail_prices, &tail_selectors, 5..9, 5 ).unwrap();
    assert_eq!(
        codec.advance_mavp(&mut state, &tail, &room).unwrap(),
        Some((105.0 + 107.0 + 108.0) / 3.0)
    );
}

#[cfg(volas_test_work)]
#[test]
fn sparse_mavp_counts_visible_observations_once_across_the_whole_pass() {
    use volas_compute::resume::{work::measure_mavp_source_reads, MaKind, MavpSource};

    let storage = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 30, matype: MaKind::from_matype(0).unwrap() },
        Default::default(),
    ).unwrap();
    for spacing in [16, 64, 256] {
        let rows = 29 * spacing + 1;
        let prices = Column::f64_with(
            (0..rows).map(|row| (row / spacing + 1) as f64).collect(),
            volas_core::Validity::from_valid_iter(rows, (0..rows).map(|row| row % spacing == 0)).unwrap(),
        ).unwrap();
        let selectors = Column::f64(vec![30.0; rows]);
        let marks = [spacing, 13 * spacing, rows];
        let source = MavpSource::new(&prices, &selectors, 0..rows, 1 ).unwrap();
        let (quote, quote_reads) = measure_mavp_source_reads(|| codec.quote_mavp(&source, 0..rows, &marks, &storage));
        let quote = quote.unwrap();
        assert_eq!(quote_reads, rows);
        let (pass, reads) = measure_mavp_source_reads(|| codec.capture_mavp_pass(&source, 0..rows, &marks, &storage));
        let pass = pass.unwrap();
        assert!(reads <= 4 * rows + 8, "{reads} reads for {rows} rows");
        assert_eq!(pass.after.len(), quote.after_words);
        assert_eq!(pass.before.len(), quote.before_words);
        assert_eq!(pass.points.iter().map(|(_, record)| record.len()).sum::<usize>(), quote.point_words);
        assert_eq!(quote.after_retained_prices, 0);
        assert_eq!((0..rows).filter(|&row| pass.values.is_valid(row)).collect::<Vec<_>>(), [rows - 1]);
        // The thirty participating prices are the consecutive integers 1 through 30.
        assert_eq!(pass.values.get_f64(rows - 1).to_bits(), 15.5_f64.to_bits());
    }
}

#[cfg(volas_test_work)]
#[test]
fn mavp_carries_exact_remaining_observations_across_advancing_cuts_and_restore() {
    use volas_compute::resume::{work::measure_mavp_source_reads, MaKind, MavpSource};

    const ROWS: usize = 80;
    let storage = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 6, matype: MaKind::from_matype(0).unwrap() },
        Default::default(),
    ).unwrap();
    let prices = Column::f64((0..ROWS).map(|row| row as f64).collect());
    let period_at = |row| match row {
        37..=39 => row - 34,
        40.. => 6,
        _ => 2,
    };
    // Select each smaller period before the last dormant period is first used.
    let selectors = Column::f64((0..ROWS).map(|row| period_at(row) as f64).collect());
    let source = MavpSource::new(&prices, &selectors, 0..ROWS, 9 ).unwrap();
    let pass = codec.capture_mavp_pass(&source, 0..12, &[8, 10], &storage).unwrap();
    let mut state = codec.restore_mavp(&pass.after, &source, &storage).unwrap();
    let ((), reads) = measure_mavp_source_reads(|| {
        for row in 12..ROWS {
            let cut = source.with_keep_from(row - 2).unwrap();
            let quote = codec.quote_mavp_step(&state, &cut).unwrap();
            let output = codec.advance_mavp(&mut state, &cut, &storage).unwrap().unwrap();
            let period = period_at(row);
            // Consecutive prices average to the midpoint of the two ends.
            assert_eq!(output.to_bits(), (row as f64 - (period - 1) as f64 / 2.0).to_bits());
            assert_eq!(state.word_len(), quote.words);
            assert_eq!(codec.mavp_retained_prices(&state).unwrap(), if row < 40 { 2 } else { 0 });
            if row == 24 || row == 41 {
                let mut record = vec![0.0; state.word_len()];
                codec.write_words(&state, &mut record).unwrap();
                let first_required = if row < 40 { row - 2 } else { row + 1 };
                assert_eq!(codec.mavp_retained_to(record.len(), |i| record[i]).unwrap(), first_required);
                state = codec.restore_mavp(&record, &cut, &storage).unwrap();
            }
        }
    });
    assert!(reads <= 10 * (ROWS - 12), "{reads} source reads");
}

#[cfg(volas_test_work)]
#[test]
fn covered_integer_mavp_validates_each_physical_operand_once_per_bound_source() {
    use volas_compute::resume::{MaKind, MavpSource, work::measure_f64_input_rows};

    const ROWS: usize = 48;
    const MARK: usize = 24;
    const ORIGIN: usize = 500;
    let price = |row| (3 * row + 2) as i64;
    let present = |row| row % 4 != 1;
    let period = |row| if row < 36 { 2 } else { 4 };
    let prices = Column::i64_from_options((0..ROWS).map(|row| present(row).then(|| price(row))));
    let selectors = Column::i64((0..ROWS).map(|row| period(row) as i64).collect());
    let budget = MemoryBudget::host_default();
    let workspace = budget.workspace("covered integer operands");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 4, matype: MaKind::from_matype(0).unwrap() },
        Default::default(),
    ).unwrap();
    let expected = |row| {
        let values = (0..=row).rev().filter(|&i| present(i)).take(period(row)).map(price);
        let (sum, count) = values.fold((0, 0), |(sum, count), value| (sum + value, count + 1));
        (present(row) && (0..=row).filter(|&i| present(i)).count() >= 4)
            .then(|| (sum as f64 / count as f64).to_bits())
    };
    let ((), visited) = measure_f64_input_rows(|| {
        let source = MavpSource::new(&prices, &selectors, ORIGIN..ORIGIN + ROWS, ORIGIN).unwrap();
        let quote = codec.quote_mavp(&source, ORIGIN..ORIGIN + MARK, &[], &workspace).unwrap();
        let prefix = codec.capture_mavp_pass(&source, ORIGIN..ORIGIN + MARK, &[], &workspace).unwrap();
        assert_eq!(quote.after_words, prefix.after.len());
        for row in 0..MARK {
            assert_eq!(prefix.values.is_valid(row).then(|| prefix.values.get_f64(row).to_bits()), expected(row));
        }
        let mut state = codec.restore_mavp(&prefix.after, &source, &workspace).unwrap();
        let eviction = source.with_keep_from(ORIGIN + MARK - 2).unwrap();
        codec.retain_mavp_prefix(&mut state, &eviction, &workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let mut state = codec.restore_mavp(&words, &eviction, &workspace).unwrap();
        for row in MARK..ROWS {
            let quote = codec.quote_mavp_step(&state, &eviction).unwrap();
            let actual = codec.advance_mavp(&mut state, &eviction, &workspace).unwrap();
            assert_eq!(actual.map(f64::to_bits), expected(row), "row {row}");
            assert_eq!(state.word_len(), quote.words);
        }
    });
    assert_eq!(visited, 2 * ROWS);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_covered_mavp_checkpoint_must_match_the_visible_observation_count() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_core::VolasError;

    let prices = Column::i64_from_options((0..13).map(|row| {
        (!matches!(row, 6..=8)).then_some(10 * (row + 1))
    }));
    let selectors = Column::i64((0..13).map(|i| if i == 12 { 6 } else { 2 }).collect());
    let source = MavpSource::new(&prices, &selectors, 0..13, 6).unwrap();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 6, matype: MaKind::from_matype(0).unwrap() },
        Default::default(),
    ).unwrap();
    let budget = MemoryBudget::host_default();
    let workspace = budget.workspace("covered MAVP observation count");
    let pass = codec.capture_mavp_pass(&source, 0..12, &[], &workspace).unwrap();

    let mut clean = codec.restore_mavp(&pass.after, &source, &workspace).unwrap();
    let output = codec.advance_mavp(&mut clean, &source, &workspace).unwrap();
    // Six preceding complete samples including the entering row.
    assert_eq!(output.map(f64::to_bits), Some((570.0_f64 / 6.0).to_bits()));

    let mut state = codec.restore_mavp(&pass.after, &source, &workspace).unwrap();
    let changed_prices = Column::i64_from_options((0..13).map(|row| {
        (!matches!(row, 6..=9)).then_some(10 * (row + 1))
    }));
    let replacement = MavpSource::new(&changed_prices, &selectors, 0..13, 10).unwrap();
    assert!(matches!(codec.retain_mavp_prefix(&mut state, &replacement, &workspace), Err(VolasError::Value(_))));
    let mut unchanged = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut unchanged).unwrap();
    assert!(unchanged.iter().zip(&pass.after).all(|(a, b)| a.to_bits() == b.to_bits()));

    let mut forged = pass.after;
    // The finite period-six lane needs two evicted observations when the
    // three visible prices participate. Claim five visible and remove both.
    assert_eq!(&forged[37..41], &[2.0, 0.0, 3.0, 0.0]);
    forged[37] = 0.0;
    forged[39] = 5.0;
    forged.drain(41..47);
    assert!(codec.inspect_words(forged.len(), |i| forged[i]).is_ok());
    assert!(matches!(codec.restore_mavp(&forged, &source, &workspace), Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), 0);
}
