//! Selective MAVP activity over a history whose raw operands the caller can supply.

use std::ops::Range;

mod codec;

use super::{parameters, Observation};
use crate::resume::pipeline::{self, Update};
use crate::resume::{
    capacity_error, invalid_state, read_integer, write_integer, AdmittedWorkspace, Clock, Column,
    IndicatorCodec, IndicatorCursor, IndicatorOptions, MaStage, NanPolicy, Result, RowInput,
    StageSpec, StageSpecs, StageState, Words, HEADER,
};

const SCHEMA: f64 = crate::resume::wire::SCHEMA_MAVP_COVERED;
const RECORD: usize = HEADER + 8;
const OBSERVATION_WORDS: usize = 3;

/// Raw MAVP operands in a common absolute coordinate space. Rows before
/// `keep_from` may be discarded by the caller after the resulting state is
/// published. Compute retains their jointly participating prices once.
pub struct MavpSource<'a> {
    pub prices: &'a Column,
    pub selectors: &'a Column,
    pub coverage: Range<usize>,
    pub keep_from: usize,
}

impl MavpSource<'_> {
    fn validate(&self) -> Result<()> {
        self.prices.require_numeric()?;
        self.selectors.require_numeric()?;
        if self.coverage.start > self.coverage.end
            || self.keep_from < self.coverage.start
            || self.keep_from > self.coverage.end
            || self.coverage.len() != self.prices.len()
            || self.prices.len() != self.selectors.len()
        {
            return Err(invalid_state());
        }
        Ok(())
    }

    fn observation(&self, row: usize, policy: NanPolicy) -> Result<Option<[f64; 2]>> {
        if !self.coverage.contains(&row) {
            return Err(invalid_state());
        }
        RowInput::Columns {
            inputs: &[self.prices, self.selectors],
            row: row - self.coverage.start,
        }
        .read([0, 1], policy)
        .map_err(|error| crate::missing::input_error_at_row(error, row))
    }
}

/// Per-prefix cost of a covered MAVP pass. Point and endpoint widths are exact.
/// The activity bound includes simultaneous candidate updates and allocation growth.
pub struct MavpQuote {
    pub after_words: usize,
    pub before_words: usize,
    pub point_words: usize,
    pub peak_state_bytes: u128,
    pub retained_price_bytes: u128,
}

/// Storage for one covered successor checkpoint.
pub struct MavpStepQuote {
    pub words: usize,
    pub peak_state_bytes: u128,
    pub retained_price_bytes: u128,
}

struct Lane {
    index: usize,
    state: StageState,
}

pub(in crate::resume) struct Covered {
    count: usize,
    run: usize,
    retained_to: usize,
    prefix: Vec<Observation>,
    lanes: Vec<Lane>,
    candidates: Vec<Update>,
}

impl Covered {
    fn new(start: usize) -> Self {
        Self {
            count: 0,
            run: 0,
            retained_to: start,
            prefix: Vec::new(),
            lanes: Vec::new(),
            candidates: Vec::new(),
        }
    }

    fn price(inputs: [f64; 2]) -> f64 {
        let [price, selector] = inputs;
        if selector.is_nan() {
            f64::NAN
        } else {
            price
        }
    }

    fn selection(specs: StageSpecs, operands: [f64; 2]) -> Option<usize> {
        let (min, max, _) = parameters(specs);
        crate::raw::indicators::mavp_period(operands[1], min, max).map(|period| period - min)
    }

    fn reserve<T>(
        items: &mut Vec<T>,
        needed: usize,
        workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> Result<()> {
        if needed > items.capacity() {
            let capacity = grown_capacity(items.capacity(), needed);
            workspace.reserve(items, capacity - items.len(), resident)?;
        }
        Ok(())
    }

    fn resident(&self) -> u128 {
        self.prefix.capacity() as u128 * size_of::<Observation>() as u128
            + self.lanes.capacity() as u128 * size_of::<Lane>() as u128
            + self.candidates.capacity() as u128 * size_of::<Update>() as u128
            + self
                .lanes
                .iter()
                .map(|lane| match &lane.state {
                    StageState::Window(window) => window.allocated_bytes(),
                    _ => 0,
                })
                .sum::<u128>()
    }

    fn retention(
        &self,
        source: &MavpSource<'_>,
        end: usize,
        policy: NanPolicy,
    ) -> Result<(usize, usize)> {
        if source.coverage.start > self.retained_to || end > source.coverage.end {
            return Err(invalid_state());
        }
        let end = source.keep_from.min(end).max(self.retained_to);
        let count = (self.retained_to..end).try_fold(self.prefix.len(), |count, row| {
            source
                .observation(row, policy)
                .map(|price| count + usize::from(price.is_some()))
        })?;
        Ok((end, count))
    }

    fn retain(&mut self, source: &MavpSource<'_>, end: usize, policy: NanPolicy) {
        for row in self.retained_to..end {
            if let Some(input) = source
                .observation(row, policy)
                .expect("preflight admitted retained prices")
            {
                self.prefix.push(Observation {
                    row,
                    value: Self::price(input),
                });
            }
        }
        self.retained_to = end;
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        specs: StageSpecs,
        cursor: IndicatorCursor,
        row: usize,
        source: &MavpSource<'_>,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Option<f64>)> {
        if row != cursor.next_row || source.coverage.start > self.retained_to {
            return Err(invalid_state());
        }
        let input = source.observation(row, options.nan_policy)?;
        let next = cursor.candidate(row, input.is_some())?;
        let price = input.map(Self::price);
        let count = self.count + usize::from(input.is_some());
        let run = if input.is_some() { self.run + 1 } else { 0 };
        let ready = ready(specs, options, count, run);
        let selection = input
            .filter(|_| ready)
            .and_then(|values| Self::selection(specs, values));
        let rows = next.range().len();
        let resident = self.resident();
        let mut new_lane = None;
        if let Some(index) = selection {
            if let Err(at) = self.lanes.binary_search_by_key(&index, |lane| lane.index) {
                let spec = specs.at(index);
                let workspace = workspace.with_resident(resident);
                let lane = self.replay(specs, index, cursor, source, options, &workspace, rows)?;
                new_lane = Some((
                    at,
                    Lane { index, state: lane },
                    spec.for_prefix(rows).live_bytes(),
                ));
            }
        }
        let new_bytes = new_lane.as_ref().map_or(0, |(_, _, bytes)| *bytes);
        let (retain, needed) = self.retention(source, next.next_row, options.nan_policy)?;
        Self::reserve(&mut self.prefix, needed, workspace, resident + new_bytes)?;
        let needed = self.lanes.len() + usize::from(new_lane.is_some());
        let resident = self.resident() + new_bytes;
        Self::reserve(&mut self.lanes, needed, workspace, resident)?;
        let resident = self.resident() + new_bytes;
        Self::reserve(&mut self.candidates, self.lanes.len(), workspace, resident)?;

        // Stage previews can reject generated NaNs. No mathematical state is
        // published until all previews and the retained prefix have succeeded.
        self.candidates.clear();
        let mut resident = self.resident() + new_bytes;
        let mut output = None;
        for lane in &mut self.lanes {
            let spec = specs.at(lane.index);
            let (candidate, projection) =
                pipeline::preview(&lane.state, spec, cursor, row, &[price], options, workspace, resident)
                    .map_err(crate::resume::StepError::into_volas_error)?;
            if let (Update::Window(spec, _), StageState::Window(window)) =
                (&candidate, &mut lane.state)
            {
                let needed = spec.for_prefix(rows);
                if window.needs_extent(needed) {
                    resident -= window.allocated_bytes();
                    window.reserve_extent(needed, &workspace.with_resident(resident))?;
                    resident += window.allocated_bytes();
                }
            }
            if selection == Some(lane.index) {
                output = projection;
            }
            self.candidates.push(candidate);
        }
        if let Some((_, lane, _)) = &mut new_lane {
            let spec = specs.at(lane.index);
            output =
                lane.state
                    .advance(spec, cursor, row, price, options.recursive_clock, options, workspace)?;
        }

        self.retain(source, retain, options.nan_policy);
        for (lane, candidate) in self.lanes.iter_mut().zip(self.candidates.drain(..)) {
            candidate.commit(&mut lane.state);
        }
        if let Some((at, lane, _)) = new_lane {
            self.lanes.insert(at, lane);
        }
        self.count = count;
        self.run = run;
        let value = if ready && input.is_some_and(|values| values[1].is_nan()) {
            Some(f64::NAN)
        } else {
            output.map(|value| value.value)
        };
        Ok((next, value))
    }

    #[allow(clippy::too_many_arguments)]
    fn replay(
        &self,
        specs: StageSpecs,
        index: usize,
        cursor: IndicatorCursor,
        source: &MavpSource<'_>,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
        rows: usize,
    ) -> Result<StageState> {
        let spec = specs.at(index);
        let mut state = spec.for_prefix(rows).start(workspace)?;
        let skip = alignment(specs, index);
        let mut count = 0usize;
        let mut prior = IndicatorCursor::new(cursor.history_start);
        let mut retained = self.prefix.iter().peekable();
        for row in cursor.range() {
            let price = if row < self.retained_to {
                retained
                    .next_if(|seen| seen.row == row)
                    .map(|seen| seen.value)
            } else {
                source
                    .observation(row, options.nan_policy)?
                    .map(Self::price)
            };
            if count >= skip {
                state.advance(spec, prior, row, price, options.recursive_clock, options, workspace)?;
            }
            count += usize::from(price.is_some());
            prior = prior.candidate(row, price.is_some())?;
        }
        Ok(state)
    }

    pub(in crate::resume) fn word_len(&self, specs: StageSpecs, cursor: IndicatorCursor) -> usize {
        record_words(
            specs,
            cursor.range().len(),
            self.prefix.len(),
            self.lanes.iter().map(|lane| lane.index),
        )
        .expect("admitted MAVP record")
    }

    pub(in crate::resume) fn write(
        &self,
        specs: StageSpecs,
        binding: &[f64; super::super::BINDING],
        cursor: IndicatorCursor,
        words: &mut [f64],
    ) {
        words[..super::super::BINDING].copy_from_slice(binding);
        words[0] = SCHEMA;
        cursor.write(&mut words[super::super::BINDING..HEADER]);
        for (value, slot) in [self.count, self.run, self.retained_to, self.prefix.len()]
            .into_iter()
            .zip(words[HEADER..RECORD].chunks_exact_mut(2))
        {
            write_integer(value, slot);
        }
        let mut tail = &mut words[RECORD..];
        for observation in &self.prefix {
            write_integer(observation.row, &mut tail[..2]);
            tail[2] = observation.value;
            tail = &mut tail[OBSERVATION_WORDS..];
        }
        for lane in &self.lanes {
            let spec = specs.at(lane.index).for_prefix(cursor.range().len());
            let width = spec.word_len().expect("admitted stage width");
            write_integer(lane.index, &mut tail[..2]);
            lane.state.write(spec, &mut tail[2..2 + width]);
            tail = &mut tail[2 + width..];
        }
    }

    pub(in crate::resume) fn is_record(words: Words<'_>) -> bool {
        words.len != 0 && words.get(0).to_bits() == SCHEMA.to_bits()
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_prefix(
        codec: &IndicatorCodec,
        words: Words<'_>,
        cursor: IndicatorCursor,
        count: usize,
        run: usize,
        retained_to: usize,
        kept: usize,
        mut on_obs: impl FnMut(Observation),
    ) -> Result<()> {
        let mut previous = None;
        for i in 0..kept {
            let seen = read_observation(words, i).ok_or_else(invalid_state)?;
            if !(cursor.history_start..retained_to).contains(&seen.row)
                || previous.is_some_and(|row| row >= seen.row)
                || cursor.last_observation.is_none_or(|row| seen.row > row)
                || (codec.options.nan_policy != NanPolicy::Propagate && seen.value.is_nan())
            {
                return Err(invalid_state());
            }
            previous = Some(seen.row);
            on_obs(seen);
        }
        if (cursor.last_observation.is_some_and(|row| row < retained_to)
            && (count != kept || previous != cursor.last_observation))
            || run > count
        {
            return Err(invalid_state());
        }
        Ok(())
    }

    fn walk_lanes(
        specs: StageSpecs,
        cursor: IndicatorCursor,
        words: Words<'_>,
        kept: usize,
        count: usize,
        mut on_lane: impl FnMut(usize, StageSpec, Words<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut offset = RECORD + kept * OBSERVATION_WORDS;
        let mut previous = None;
        let (_, max, kind) = parameters(specs);
        let max_lookback = MaStage::from_kind(max, kind).ok_or_else(invalid_state)?.lookback();
        if offset < words.len && count <= max_lookback {
            return Err(invalid_state());
        }
        while offset < words.len {
            let (index, spec, width) = read_lane(specs, cursor, words, offset)?;
            if previous.is_some_and(|old| index <= old) {
                return Err(invalid_state());
            }
            on_lane(index, spec, words.sub(offset + 2, width))?;
            previous = Some(index);
            offset += 2 + width;
        }
        Ok(())
    }

    pub(in crate::resume) fn decode_peak_bytes(
        codec: &IndicatorCodec,
        specs: StageSpecs,
        words: Words<'_>,
    ) -> Result<u128> {
        let (cursor, count, _, _, kept) = read_header(codec, words)?;
        let prefix_bytes = (kept as u128).saturating_mul(size_of::<Observation>() as u128);
        let mut peak = prefix_bytes;
        let mut cap = 0usize;
        let mut len = 0usize;
        let mut lane_live = 0u128;
        Self::walk_lanes(specs, cursor, words, kept, count, |_, spec, _| {
            let needed = len + 1;
            if needed > cap {
                let next_cap = grown_capacity(cap, needed);
                let vec_peak = (cap as u128 + next_cap as u128) * size_of::<Lane>() as u128;
                peak = peak.max(prefix_bytes + lane_live + vec_peak);
                cap = next_cap;
            }
            lane_live += spec.live_bytes();
            peak = peak.max(prefix_bytes + lane_live + cap as u128 * size_of::<Lane>() as u128);
            len += 1;
            Ok(())
        })?;
        Ok(peak)
    }

    pub(in crate::resume) fn inspect(
        codec: &IndicatorCodec,
        specs: StageSpecs,
        words: Words<'_>,
    ) -> Result<(IndicatorCursor, usize)> {
        let (cursor, count, run, retained_to, kept) = read_header(codec, words)?;
        Self::walk_prefix(codec, words, cursor, count, run, retained_to, kept, |_| {})?;
        Self::walk_lanes(specs, cursor, words, kept, count, |_, spec, lane| {
            spec.inspect(lane, cursor).then_some(()).ok_or_else(invalid_state)
        })?;
        Ok((cursor, retained_to))
    }

    pub(in crate::resume) fn decode(
        codec: &IndicatorCodec,
        specs: StageSpecs,
        words: Words<'_>,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Self)> {
        let (cursor, count, run, retained_to, kept) = read_header(codec, words)?;
        let mut state = Self::new(cursor.history_start);
        state.count = count;
        state.run = run;
        state.retained_to = retained_to;
        state.prefix = workspace.alloc_vec(kept, 0)?;
        Self::walk_prefix(codec, words, cursor, count, run, retained_to, kept, |seen| {
            state.prefix.push(seen);
        })?;
        Self::walk_lanes(specs, cursor, words, kept, count, |index, spec, lane| {
            let resident = state.resident();
            let needed = state.lanes.len() + 1;
            Self::reserve(&mut state.lanes, needed, workspace, resident)?;
            let activity = spec.decode(lane, cursor, &workspace.with_resident(state.resident()))?;
            state.lanes.push(Lane { index, state: activity });
            Ok(())
        })?;
        Ok((cursor, state))
    }
}

pub(in crate::resume) fn alignment(specs: StageSpecs, index: usize) -> usize {
    let (min, max, kind) = parameters(specs);
    if kind.is_finite() {
        return 0;
    }
    let lookback = |period| {
        MaStage::from_kind(period, kind)
            .expect("validated MAVP period")
            .lookback()
    };
    lookback(max) - lookback(min + index)
}

fn ready(specs: StageSpecs, options: IndicatorOptions, count: usize, run: usize) -> bool {
    let (_, max, kind) = parameters(specs);
    let lookback = MaStage::from_kind(max, kind)
        .expect("validated MAVP period")
        .lookback();
    let rows = if kind.is_finite() && options.window_clock == Clock::Positions {
        run
    } else {
        count
    };
    rows > lookback
}

fn record_words(
    specs: StageSpecs,
    rows: usize,
    retained: usize,
    mut lanes: impl Iterator<Item = usize>,
) -> Result<usize> {
    let base = retained
        .checked_mul(OBSERVATION_WORDS)
        .and_then(|words| RECORD.checked_add(words))
        .ok_or_else(capacity_error)?;
    lanes.try_fold(base, |sum, index| {
        sum.checked_add(specs.at(index).for_prefix(rows).word_len()?)
            .and_then(|words| words.checked_add(2))
            .ok_or_else(capacity_error)
    })
}

fn read_header(
    codec: &IndicatorCodec,
    words: Words<'_>,
) -> Result<(IndicatorCursor, usize, usize, usize, usize)> {
    use crate::resume::BINDING;
    if words.len < RECORD
        || !Covered::is_record(words)
        || codec
            .binding
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, word)| word.to_bits() != words.get(i).to_bits())
    {
        return Err(invalid_state());
    }
    let cursor = IndicatorCursor::read(&words.array::<7>(BINDING)).ok_or_else(invalid_state)?;
    let [count, run, retained_to, kept] =
        std::array::from_fn(|i| read_integer(&words.array::<2>(HEADER + 2 * i)));
    let (Some(count), Some(run), Some(retained_to), Some(kept)) = (count, run, retained_to, kept)
    else {
        return Err(invalid_state());
    };
    let observed_span = cursor
        .last_observation
        .map_or(0, |row| row + 1 - cursor.history_start);
    if count > observed_span
        || (count == 0) != cursor.last_observation.is_none()
        || run > count
        || (run != 0)
            != cursor
                .last_observation
                .is_some_and(|row| row + 1 == cursor.next_row)
        || !(cursor.history_start..=cursor.next_row).contains(&retained_to)
        || kept > count
        || kept > retained_to - cursor.history_start
        || kept > (words.len - RECORD) / OBSERVATION_WORDS
        || count - kept > cursor.next_row - retained_to
    {
        return Err(invalid_state());
    }
    Ok((cursor, count, run, retained_to, kept))
}

fn read_observation(words: Words<'_>, i: usize) -> Option<Observation> {
    let offset = RECORD + OBSERVATION_WORDS * i;
    Some(Observation {
        row: read_integer(&words.array::<2>(offset))?,
        value: words.get(offset + 2),
    })
}

fn read_lane(
    specs: StageSpecs,
    cursor: IndicatorCursor,
    words: Words<'_>,
    offset: usize,
) -> Result<(usize, StageSpec, usize)> {
    if words.len - offset < 2 {
        return Err(invalid_state());
    }
    let index = read_integer(&words.array::<2>(offset))
        .filter(|&index| index < specs.len())
        .ok_or_else(invalid_state)?;
    let spec = specs.at(index).for_prefix(cursor.range().len());
    let width = spec.word_len()?;
    if width > words.len - offset - 2 {
        return Err(invalid_state());
    }
    Ok((index, spec, width))
}

fn activity_bytes(
    specs: StageSpecs,
    rows: usize,
    lanes: impl Iterator<Item = usize> + Clone,
) -> u128 {
    3 * lanes.clone().count() as u128 * (size_of::<Lane>() + size_of::<Update>()) as u128
        + lanes
            .map(|index| specs.at(index).for_prefix(rows).live_bytes())
            .sum::<u128>()
}

fn grown_capacity(current: usize, needed: usize) -> usize {
    current.saturating_mul(2).max(needed)
}

fn retained_price_bytes(rows: usize) -> u128 {
    3 * rows as u128 * size_of::<Observation>() as u128
}

fn quote_scratch_words(specs: StageSpecs, rows: usize) -> usize {
    let (_, max, kind) = parameters(specs);
    let warm = MaStage::from_kind(max, kind)
        .expect("validated MAVP period")
        .lookback();
    rows.saturating_sub(warm).min(specs.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resume::{IndicatorKernel, MaterializationPlan, MemoryBudget};

    fn workspace(bytes: u128) -> AdmittedWorkspace {
        let mut plan = MaterializationPlan::new("covered MAVP test", 1);
        let slot = plan.push_workspace(0, bytes);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut storage = plan.admit(&mut _s).unwrap();
        let workspace = storage.workspace(slot).unwrap();
        storage.finish(); _s.commit();
        workspace
    }

    fn codec(max_period: usize, matype: usize, options: IndicatorOptions) -> IndicatorCodec {
        IndicatorCodec::new(
            IndicatorKernel::Mavp {
                min_period: 2,
                max_period,
                matype: crate::raw::indicators::MaKind::from_matype(matype).unwrap(),
            },
            options,
        )
        .unwrap()
    }

    #[test]
    fn covered_width_prices_the_periods_that_were_selected() {
        let workspace = workspace(1 << 20);
        let prices = Column::f64((0..3_200).map(|row| 100.0 + (row as f64).sin()).collect());
        let selectors = Column::f64(
            (0..3_200)
                .map(|row| if row % 2 == 0 { 3.0 } else { 7.0 })
                .collect(),
        );
        let source = MavpSource {
            prices: &prices,
            selectors: &selectors,
            coverage: 100..3_300,
            keep_from: 100,
        };
        let widths = [10, 3_000].map(|max| {
            let codec = codec(max, 1, IndicatorOptions::default());
            let marks = [102, 3_099, 3_101, 3_300];
            let quote = codec
                .quote_mavp(&source, source.coverage.clone(), &marks, &workspace)
                .unwrap();
            let pass = codec
                .capture_mavp_pass(&source, source.coverage.clone(), &marks, &workspace)
                .unwrap();
            assert_eq!(pass.after.len(), quote.after_words);
            assert_eq!(pass.before.len(), quote.before_words);
            assert_eq!(
                pass.points
                    .iter()
                    .map(|(_, words)| words.len())
                    .sum::<usize>(),
                quote.point_words
            );
            for (_, words) in pass.points.iter() {
                codec.restore(words, &workspace).unwrap();
            }
            (quote.after_words, quote.before_words)
        });
        assert_eq!(widths[0], widths[1]);
        assert!(widths[0].0 <= 122);
    }

    #[test]
    fn first_selection_replays_retained_and_covered_prices_after_restore() {
        let workspace = workspace(1 << 21);
        let prices: Vec<_> = (0..91).map(|row| 30.0 + (row as f64).cos()).collect();
        let selectors: Vec<_> = (0..91)
            .map(|row| if row < 90 { 2.0 } else { 5.0 })
            .collect();
        let origin = 710;
        let end = origin + prices.len();
        for clock in [Clock::Observations, Clock::Positions] {
            let options = IndicatorOptions {
                recursive_clock: clock,
                window_clock: clock,
                ..Default::default()
            };
            for matype in [0, 1, 2, 3, 4, 5, 6, 7, 8] {
                if clock == Clock::Positions && matype == 7 {
                    let k = IndicatorKernel::Mavp {
                        min_period: 2,
                        max_period: 8,
                        matype: crate::raw::indicators::MaKind::from_matype(matype).unwrap(),
                    };
                    assert!(matches!(IndicatorCodec::new(k, options), Err(volas_core::VolasError::Value(_))));
                    continue;
                }
                let codec = codec(8, matype, options);
                let (full_price, full_selector) = (Column::f64(prices.clone()), Column::f64(selectors.clone()));
                let source = MavpSource { prices: &full_price, selectors: &full_selector, coverage: origin..end, keep_from: origin };
                let full = codec.capture_mavp_pass(&source, origin..end, &[], &workspace).unwrap();
                let prefix = codec.capture_mavp_pass(&source, origin..end - 1, &[], &workspace).unwrap();
                let mut state = codec.restore(&prefix.after, &workspace).unwrap();
                let dropping = MavpSource { keep_from: origin + 55, ..source };
                codec.retain_mavp_prefix(&mut state, &dropping, &workspace).unwrap();
                let mut record = vec![0.0; state.word_len()];
                codec.write_words(&state, &mut record).unwrap();
                assert_eq!(record.len() - prefix.after.len(), 55 * OBSERVATION_WORDS);
                let mut state = codec.restore(&record, &workspace).unwrap();
                let (tail_price, tail_selector) = (Column::f64(prices[55..].to_vec()), Column::f64(selectors[55..].to_vec()));
                let tail = MavpSource { prices: &tail_price, selectors: &tail_selector, coverage: origin + 55..end, keep_from: origin + 55 };
                let quote = codec.quote_mavp_step(&state, &tail).unwrap();
                let stepped = codec.advance_mavp(&mut state, &tail, &workspace).unwrap();
                assert_eq!(stepped.map(f64::to_bits), Some(full.values.get_f64(prices.len() - 1).to_bits()), "type {matype}");
                assert_eq!(state.word_len(), quote.words);
            }
        }
    }
}
