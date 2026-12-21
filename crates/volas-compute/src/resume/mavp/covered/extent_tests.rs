//! Covered MAVP retention, eviction, and observation-count unit tests.

use crate::resume::mavp::covered::MavpSource;
use crate::resume::MaKind;
use crate::{CaptureRequest, Clock, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorOptions};
use volas_core::materialization::AllocSink;
use volas_core::{Column, MemoryBudget, PhysicalRow, Result, Validity, VolasError};

pub(crate) struct MavpPassFixture {
    pub(crate) values: Column,
    pub(crate) after: Vec<f64>,
    pub(crate) points: Vec<(usize, Vec<f64>)>,
}

impl MavpPassFixture {
    pub(crate) fn point_at(&self, end: usize) -> Option<&[f64]> {
        self.points.iter().find(|(e, _)| *e == end).map(|(_, w)| w.as_slice())
    }
}

pub(crate) fn capture_mavp_test(
    codec: &IndicatorCodec,
    source: &MavpSource,
    rows: std::ops::Range<usize>,
    marks: &[usize],
    ws: &mut AllocSink<'_, '_>,
) -> Result<MavpPassFixture> {
    let phys_marks: Vec<PhysicalRow> = marks.iter().copied().map(PhysicalRow).collect();
    let cols = [&source.prices, &source.selectors];
    let plan = codec.prepare_capture(CaptureRequest {
        input: IndicatorInput { columns: &cols, origin: PhysicalRow(source.coverage.start) },
        rows: PhysicalRow(rows.start)..PhysicalRow(rows.end),
        marks: &phys_marks,
        initial: None,
    })?;
    let mut cap = plan.capture(ws)?;
    if source.keep_from > source.coverage.start {
        codec.retain_mavp_prefix(&mut cap.end, source, ws)?;
    }
    let mut after = vec![0.0; cap.end.word_len()];
    codec.write_words(&cap.end, &mut after)?;
    let mut points = Vec::with_capacity(cap.marks.len());
    for (end, mut st) in cap.marks.into_parts().0 {
        if source.keep_from > source.coverage.start {
            codec.retain_mavp_prefix(&mut st, source, ws)?;
        }
        let mut words = vec![0.0; st.word_len()];
        codec.write_words(&st, &mut words)?;
        points.push((end, words));
    }
    Ok(MavpPassFixture { values: cap.values, after, points })
}

fn with_sink<R>(bytes: u128, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
    let mut budget = match u64::try_from(bytes) {
        Ok(cap) => MemoryBudget::with_cap(cap),
        Err(_) => MemoryBudget::tracked(),
    };
    let mut scope = budget.scope();
    let mut sink = scope.sink("test indicator state");
    f(&mut sink)
}

#[test]
fn mavp_covered_decode_state_admits_retained_prefix_memory() {
    let mut b = MemoryBudget::tracked();
    let mut b_scope = b.scope();
    let mut b_sink = b_scope.sink("indicator checkpoint");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(1).unwrap() },
        IndicatorOptions::default(),
    )
    .unwrap();
    let n = 600;
    let prices = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let selectors = Column::f64(vec![2.0; n]);
    let source = MavpSource::new(&prices, &selectors, 0..n, 500).unwrap();
    let mut ws_budget = MemoryBudget::with_cap(64 * 1024 * 1024);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("resume window test");
    let pass = capture_mavp_test(&codec, &source, 0..n, &[], &mut ws).unwrap();
    let original = source.with_keep_from(0).unwrap();
    let base = capture_mavp_test(&codec, &original, 0..n, &[], &mut ws).unwrap();
    assert_eq!(pass.after.len(), base.after.len() + 3 * 500);
    let decoded = codec.restore_mavp(&pass.after, &source, &mut b_sink);
    assert!(
        decoded.is_ok(),
        "MAVP covered checkpoint must decode under host budget: {:?}",
        decoded.err()
    );
}

#[test]
fn activated_mavp_keeps_fixed_checkpoint_and_resident_capacity() {
    with_sink(1 << 20, |room| {
        for clock in [Clock::Observations, Clock::Positions] {
            let codec = IndicatorCodec::new(
                IndicatorKernel::Mavp { min_period: 2, max_period: 2, matype: MaKind::from_matype(1).unwrap() },
                IndicatorOptions { window_clock: clock, recursive_clock: clock, ..Default::default() },
            ).unwrap();
            let initial_price = Column::f64(vec![]);
            let initial = MavpSource::new(&initial_price, &initial_price, 0..0, 0).unwrap();
            let pass = capture_mavp_test(&codec, &initial, 0..0, &[], room).unwrap();
            let mut state = codec.restore_mavp(&pass.after, &initial, room).unwrap();
            let mut plateau = None;
            for row in 0_usize..128 {
                let start = (row + 1).saturating_sub(3);
                let price = Column::f64((start..=row).map(|i| 100.0 + i as f64).collect());
                let periods = Column::f64(vec![2.0; row + 1 - start]);
                let source = MavpSource::new(&price, &periods, start..row + 1, start).unwrap();
                let value = codec.advance_mavp(&mut state, &source, room).unwrap();
                assert_eq!(value, (row > 0).then_some(99.5 + row as f64));
                let extent = state.word_len();
                if row > 1 {
                    assert_eq!(extent, *plateau.get_or_insert(extent));
                    assert_eq!(codec.mavp_retained_prices(&state).unwrap(), 0);
                }
                if row % 7 == 0 {
                    let mut record = vec![0.0; state.word_len()];
                    codec.write_words(&state, &mut record).unwrap();
                    if row > 1 {
                        let missing_lane = &record[..31 + 2 * 5];
                        assert!(matches!(codec.restore_mavp(missing_lane, &source, room), Err(VolasError::Value(_))));
                    }
                    state = codec.restore_mavp(&record, &source, room).unwrap();
                }
            }
        }
    });
}

#[test]
fn dormant_finite_mavp_reads_the_original_trailing_observations_after_eviction() {
    with_sink(1 << 20, |room| {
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
            let initial = capture_mavp_test(&codec, &source, 0..9, &[], room).unwrap();
            let mut state = codec.restore_mavp(&initial.after, &source, room).unwrap();
            let tail_price = Column::f64(vec![109.0, 110.0]);
            let tail_periods = Column::f64(vec![3.0; 2]);
            let tail = MavpSource::new(&tail_price, &tail_periods, 9..11, 9).unwrap();
            let observations = if clock == Clock::Observations { 2 } else { 1 };
            let no_retention = source.with_keep_from(0).unwrap();
            let uncompressed = capture_mavp_test(&codec, &no_retention, 0..9, &[], room).unwrap();
            assert_eq!(state.word_len(), uncompressed.after.len() + observations * 3);
            let expected = if clock == Clock::Observations { Some((106.0 + 108.0 + 109.0) / 3.0) } else { None };
            assert_eq!(codec.advance_mavp(&mut state, &tail, room).unwrap(), expected);
            assert_eq!(codec.advance_mavp(&mut state, &tail, room).unwrap(), Some(109.0));
        }
    });
}

#[test]
fn visible_observations_displace_evicted_prices_before_a_finite_period_is_selected() {
    with_sink(1 << 20, |room| {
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
        let evicted = capture_mavp_test(&codec, &source, 0..8, &marks, room).unwrap();
        let original = capture_mavp_test(&codec, &no_eviction, 0..8, &marks, room).unwrap();
        for (end, retained) in [(5, 2), (6, 1), (7, 1), (8, 0)] {
            let words = evicted.point_at(end).unwrap();
            assert_eq!(words.len(), original.point_at(end).unwrap().len() + 3 * retained);
            assert_eq!(codec.restore_mavp(words, &source, room).unwrap().cursor().next_row, end);
        }
        let mut state = codec.restore_mavp(&evicted.after, &source, room).unwrap();
        let mut slice_budget = MemoryBudget::tracked();
        let mut slice_scope = slice_budget.scope();
        let mut slice_sink = slice_scope.sink("mavp test slice");
        let tail_prices = prices.slice_in(5, 9, &mut slice_sink).unwrap();
        let tail_selectors = selectors.slice_in(5, 9, &mut slice_sink).unwrap();
        drop(slice_sink);
        slice_scope.commit();
        let tail = MavpSource::new(&tail_prices, &tail_selectors, 5..9, 5).unwrap();
        assert_eq!(
            codec.advance_mavp(&mut state, &tail, room).unwrap(),
            Some((105.0 + 107.0 + 108.0) / 3.0)
        );
    });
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
    let (handle, mut budget) = volas_core::test_support::tracked_budget();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("covered MAVP observation count");
    let pass = capture_mavp_test(&codec, &source, 0..12, &[], &mut workspace).unwrap();

    let mut clean = codec.restore_mavp(&pass.after, &source, &mut workspace).unwrap();
    let output = codec.advance_mavp(&mut clean, &source, &mut workspace).unwrap();
    assert_eq!(output.map(f64::to_bits), Some((570.0_f64 / 6.0).to_bits()));

    let mut state = codec.restore_mavp(&pass.after, &source, &mut workspace).unwrap();
    let changed_prices = Column::i64_from_options((0..13).map(|row| {
        (!matches!(row, 6..=9)).then_some(10 * (row + 1))
    }));
    let replacement = MavpSource::new(&changed_prices, &selectors, 0..13, 10).unwrap();
    assert!(matches!(codec.retain_mavp_prefix(&mut state, &replacement, &mut workspace), Err(VolasError::Value(_))));
    let mut unchanged = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut unchanged).unwrap();
    assert!(unchanged.iter().zip(&pass.after).all(|(a, b)| a.to_bits() == b.to_bits()));

    let mut forged = pass.after;
    drop(pass.values);
    drop(pass.points);
    assert_eq!(&forged[37..41], &[2.0, 0.0, 3.0, 0.0]);
    forged[37] = 0.0;
    forged[39] = 5.0;
    forged.drain(41..47);
    assert!(codec.inspect_words(forged.len(), |i| forged[i]).is_ok());
    assert!(matches!(codec.restore_mavp(&forged, &source, &mut workspace), Err(VolasError::Value(_))));
    drop(clean);
    drop(state);
    drop(workspace);
    drop(scope);
    assert_eq!(handle.committed(), 0);
}
