//! Covered MAVP retention, eviction, and observation-count unit tests.

use crate::resume::mavp::covered::MavpSource;
use crate::resume::MaKind;
use crate::{Clock, IndicatorCodec, IndicatorKernel, IndicatorOptions};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, MemoryBudget, Validity, VolasError};

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let cap = u64::try_from(bytes).ok();
    MemoryBudget::with_cap(cap).workspace("test indicator state")
}

#[test]
fn mavp_covered_decode_state_admits_retained_prefix_memory() {
    let b = MemoryBudget::host_default();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(1).unwrap() },
        IndicatorOptions::default(),
    )
    .unwrap();
    let n = 600;
    let prices = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let selectors = Column::f64(vec![2.0; n]);
    let source = MavpSource::new(&prices, &selectors, 0..n, 500).unwrap();
    let ws = MemoryBudget::with_cap(Some(64 * 1024 * 1024)).workspace("resume window test");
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

#[test]
fn activated_mavp_keeps_fixed_checkpoint_and_resident_capacity() {
    let room = workspace(1 << 20);
    for clock in [Clock::Observations, Clock::Positions] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp { min_period: 2, max_period: 2, matype: MaKind::from_matype(1).unwrap() },
            IndicatorOptions { window_clock: clock, recursive_clock: clock, ..Default::default() },
        ).unwrap();
        let initial_price = Column::f64(vec![]);
        let initial = MavpSource::new(&initial_price, &initial_price, 0..0, 0).unwrap();
        let pass = codec.capture_mavp_pass(&initial, 0..0, &[], &room).unwrap();
        let mut state = codec.restore_mavp(&pass.after, &initial, &room).unwrap();
        let mut plateau = None;
        for row in 0_usize..128 {
            let start = (row + 1).saturating_sub(3);
            let price = Column::f64((start..=row).map(|i| 100.0 + i as f64).collect());
            let periods = Column::f64(vec![2.0; row + 1 - start]);
            let source = MavpSource::new(&price, &periods, start..row + 1, start).unwrap();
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
        let source = MavpSource::new(&price, &periods, 0..11, 9).unwrap();
        let initial = codec.capture_mavp_pass(&source, 0..9, &[], &room).unwrap();
        let mut state = codec.restore_mavp(&initial.after, &source, &room).unwrap();
        let tail_price = Column::f64(vec![109.0, 110.0]);
        let tail_periods = Column::f64(vec![3.0; 2]);
        let tail = MavpSource::new(&tail_price, &tail_periods, 9..11, 9).unwrap();
        let quote = codec.quote_mavp_retention(&state, &tail).unwrap();
        let observations = if clock == Clock::Observations { 2 } else { 1 };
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
    let room = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(0).unwrap() },
        IndicatorOptions { window_clock: Clock::Observations, ..Default::default() },
    ).unwrap();
    let prices = Column::f64_with(
        vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 0.0, 107.0, 108.0],
        Validity::from_valid_iter(9, (0..9).map(|row| row != 6)).unwrap(),
    ).unwrap();
    let selectors = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0]);
    let source = MavpSource::new(&prices, &selectors, 0..9, 5).unwrap();
    let no_eviction = MavpSource::new(&prices, &selectors, 0..9, 0).unwrap();
    let marks = [5, 6, 7, 8];
    let evicted = codec.capture_mavp_pass(&source, 0..8, &marks, &room).unwrap();
    let original = codec.capture_mavp_pass(&no_eviction, 0..8, &marks, &room).unwrap();
    for (end, retained) in [(5, 2), (6, 1), (7, 1), (8, 0)] {
        let words = evicted.points.at(end).unwrap();
        assert_eq!(words.len(), original.points.at(end).unwrap().len() + 3 * retained);
        assert_eq!(codec.restore_mavp(words, &source, &room).unwrap().cursor().next_row, end);
    }
    let mut state = codec.restore_mavp(&evicted.after, &source, &room).unwrap();
    let tail_prices = prices.slice(5, 9).unwrap();
    let tail_selectors = selectors.slice(5, 9).unwrap();
    let tail = MavpSource::new(&tail_prices, &tail_selectors, 5..9, 5).unwrap();
    assert_eq!(
        codec.advance_mavp(&mut state, &tail, &room).unwrap(),
        Some((105.0 + 107.0 + 108.0) / 3.0)
    );
}

#[cfg(volas_test_work)]
#[test]
fn sparse_mavp_counts_visible_observations_once_across_the_whole_pass() {
    use crate::resume::work::measure_mavp_source_reads;

    let storage = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 30, matype: MaKind::from_matype(0).unwrap() },
        Default::default(),
    ).unwrap();
    for spacing in [16, 64, 256] {
        let rows = 29 * spacing + 1;
        let prices = Column::f64_with(
            (0..rows).map(|row| (row / spacing + 1) as f64).collect(),
            Validity::from_valid_iter(rows, (0..rows).map(|row| row % spacing == 0)).unwrap(),
        ).unwrap();
        let selectors = Column::f64(vec![30.0; rows]);
        let marks = [spacing, 13 * spacing, rows];
        let source = MavpSource::new(&prices, &selectors, 0..rows, 1).unwrap();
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
        assert_eq!(pass.values.get_f64(rows - 1).to_bits(), 15.5_f64.to_bits());
    }
}

#[cfg(volas_test_work)]
#[test]
fn mavp_carries_exact_remaining_observations_across_advancing_cuts_and_restore() {
    use crate::resume::work::measure_mavp_source_reads;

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
    let selectors = Column::f64((0..ROWS).map(|row| period_at(row) as f64).collect());
    let source = MavpSource::new(&prices, &selectors, 0..ROWS, 9).unwrap();
    let pass = codec.capture_mavp_pass(&source, 0..12, &[8, 10], &storage).unwrap();
    let mut state = codec.restore_mavp(&pass.after, &source, &storage).unwrap();
    let ((), reads) = measure_mavp_source_reads(|| {
        for row in 12..ROWS {
            let cut = source.with_keep_from(row - 2).unwrap();
            let quote = codec.quote_mavp_step(&state, &cut).unwrap();
            let output = codec.advance_mavp(&mut state, &cut, &storage).unwrap().unwrap();
            let period = period_at(row);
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
    use crate::resume::work::measure_f64_input_rows;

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
    drop(pass.values);
    drop(pass.before);
    drop(pass.points);
    assert_eq!(&forged[37..41], &[2.0, 0.0, 3.0, 0.0]);
    forged[37] = 0.0;
    forged[39] = 5.0;
    forged.drain(41..47);
    assert!(codec.inspect_words(forged.len(), |i| forged[i]).is_ok());
    assert!(matches!(codec.restore_mavp(&forged, &source, &workspace), Err(VolasError::Value(_))));
    drop(clean);
    drop(state);
    assert_eq!(budget.committed(), 0);
}
