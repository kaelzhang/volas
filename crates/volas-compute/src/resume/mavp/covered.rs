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
const RECORD: usize = HEADER + 10;
const OBSERVATION_WORDS: usize = 3;

/// Raw MAVP operands in a common absolute coordinate space. Rows before
/// `keep_from` may be discarded by the caller after the resulting state is
/// published. Compute retains their jointly participating prices once.
#[derive(Clone)]
pub struct MavpSource {
    prices: Column,
    selectors: Column,
    coverage: Range<usize>,
    keep_from: usize,
}

impl MavpSource {
    /// Bind the immutable covered operands and admit their precision once.
    pub fn new(prices: &Column, selectors: &Column, coverage: Range<usize>, keep_from: usize) -> Result<Self> {
        if coverage.start > coverage.end
            || !(coverage.start..=coverage.end).contains(&keep_from)
            || coverage.len() != prices.len()
            || prices.len() != selectors.len()
        {
            return Err(invalid_state());
        }
        crate::missing::validate_inputs_at(
            &[prices, selectors], &(0..prices.len()), coverage.start,
            crate::missing::KernelClock::Pointwise, NanPolicy::Propagate,
        )?;
        Ok(Self { prices: prices.clone(), selectors: selectors.clone(), coverage, keep_from })
    }

    /// The absolute rows of the admitted operands.
    pub fn coverage(&self) -> Range<usize> {
        self.coverage.clone()
    }

    /// Change the requested eviction boundary within the admitted coverage.
    pub fn with_keep_from(&self, keep_from: usize) -> Result<Self> {
        if !(self.coverage.start..=self.coverage.end).contains(&keep_from) {
            return Err(invalid_state());
        }
        Ok(Self { keep_from, ..self.clone() })
    }

    fn observation(&self, row: usize, policy: NanPolicy) -> Result<Option<[f64; 2]>> {
        #[cfg(volas_test_work)]
        crate::resume::work::count_mavp_source_read();
        if !self.coverage.contains(&row) {
            return Err(invalid_state());
        }
        RowInput::Columns {
            inputs: &[&self.prices, &self.selectors],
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
    pub after_retained_prices: usize,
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

#[derive(Clone, Copy)]
enum History {
    DormantRecursive,
    FiniteObservations(usize),
    FinitePositions(usize),
    Complete,
}

impl History {
    fn for_lanes(specs: StageSpecs, options: IndicatorOptions, lanes: usize) -> Self {
        if lanes == specs.len() { return Self::Complete; }
        let (_, max, kind) = parameters(specs);
        if !kind.is_finite() { return Self::DormantRecursive; }
        let lookback = MaStage::from_kind(max, kind).expect("validated MAVP period").lookback();
        match options.window_clock {
            Clock::Observations => Self::FiniteObservations(lookback),
            Clock::Positions => Self::FinitePositions(lookback),
        }
    }
}

/// Number of evicted observations that can still enter a dormant finite seed.
fn evicted_lookback(trailing: usize, visible: usize) -> usize {
    trailing.saturating_sub(visible)
}

fn positional_cutoff(end: usize, trailing: usize) -> usize {
    end.saturating_sub(trailing)
}

struct Retention {
    end: usize,
    visible: usize,
    discard: usize,
    append: Range<usize>,
    count: usize,
    release: bool,
}

struct Successor {
    cursor: IndicatorCursor,
    price: Option<f64>,
    count: usize,
    run: usize,
    selection: Option<usize>,
    insert: Option<(usize, usize)>,
    selector_nan: bool,
}

pub(in crate::resume) struct Covered {
    count: usize,
    run: usize,
    retained_to: usize,
    visible: usize,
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
            visible: 0,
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

    fn stage_growth<T>(
        items: &Vec<T>,
        needed: usize,
        workspace: &AdmittedWorkspace,
        resident: u128,
    ) -> Result<Option<Vec<T>>> {
        let Some(capacity) = replacement_capacity(items.capacity(), needed) else {
            return Ok(None);
        };
        std::alloc::Layout::array::<T>(capacity).map_err(|_| capacity_error())?;
        workspace.alloc_vec(capacity, resident).map(Some)
    }

    fn install_growth<T>(items: &mut Vec<T>, replacement: Option<Vec<T>>) {
        if let Some(mut replacement) = replacement {
            replacement.append(items);
            *items = replacement;
        }
    }

    fn prefix_peak(&self, retained: usize) -> u128 {
        let capacity = self.prefix.capacity();
        let replacement = replacement_capacity(capacity, retained).unwrap_or(0);
        (capacity as u128 + replacement as u128) * size_of::<Observation>() as u128
    }

    fn resident(&self) -> u128 {
        self.prefix_peak(0)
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
        source: &MavpSource,
        cursor: IndicatorCursor,
        policy: NanPolicy,
        history: History,
        entering: bool,
    ) -> Result<Retention> {
        let cursor_end = cursor.next_row;
        if source.coverage.start > self.retained_to || cursor_end > source.coverage.end {
            return Err(invalid_state());
        }
        let end = source.keep_from.min(cursor_end).max(self.retained_to);
        if matches!(history, History::Complete) {
            return Ok(Retention {
                end: cursor_end, visible: 0, discard: self.prefix.len(), append: end..end,
                count: 0, release: true,
            });
        }
        let mut visible = self.visible.checked_add(usize::from(entering)).ok_or_else(invalid_state)?;
        let mut append = self.retained_to..end;
        for row in append.clone() {
            visible = visible.checked_sub(usize::from(source.observation(row, policy)?.is_some()))
                .ok_or_else(invalid_state)?;
        }

        let mut discard = 0;
        let mut added = 0;
        match history {
            History::Complete => unreachable!("released covered history"),
            History::FinitePositions(trailing) => {
                let first = positional_cutoff(cursor_end, trailing);
                discard = self.prefix.partition_point(|seen| seen.row < first);
                append.start = append.start.max(first.min(end));
            }
            History::FiniteObservations(trailing) => {
                let needed = evicted_lookback(trailing, visible);
                let mut first = end;
                for row in append.clone().rev() {
                    if added == needed { break; }
                    if source.observation(row, policy)?.is_some() {
                        first = row;
                        added += 1;
                    }
                }
                append.start = first;
                discard = self.prefix.len().saturating_sub(needed - added);
            }
            History::DormantRecursive => {}
        }
        if !matches!(history, History::FiniteObservations(_)) {
            for row in append.clone() {
                added += usize::from(source.observation(row, policy)?.is_some());
            }
        }
        Ok(Retention { end, visible, discard, append, count: self.prefix.len() - discard + added, release: false })
    }

    fn install_retention(
        &mut self, source: &MavpSource, plan: Retention, policy: NanPolicy,
        replacement: Option<Vec<Observation>>,
    ) {
        if plan.release {
            self.prefix = Vec::new();
        } else {
            if let Some(mut next) = replacement {
                next.extend_from_slice(&self.prefix[plan.discard..]);
                self.prefix = next;
            } else if plan.discard != 0 {
                self.prefix.drain(..plan.discard);
            }
            for row in plan.append {
                if let Some(input) = source.observation(row, policy).expect("admitted retained price") {
                    self.prefix.push(Observation { row, value: Self::price(input) });
                }
            }
        }
        debug_assert_eq!(self.prefix.len(), plan.count);
        self.retained_to = plan.end;
        self.visible = plan.visible;
    }

    fn successor(
        &self, specs: StageSpecs, cursor: IndicatorCursor, source: &MavpSource,
        options: IndicatorOptions,
    ) -> Result<Successor> {
        if source.coverage.start > self.retained_to {
            return Err(invalid_state());
        }
        let row = cursor.next_row;
        let input = source.observation(row, options.nan_policy)?;
        let cursor = cursor.candidate(row, input.is_some())?;
        let count = self.count + usize::from(input.is_some());
        let run = if input.is_some() { self.run + 1 } else { 0 };
        let ready = ready(specs, options, count, run);
        let selection = input.filter(|_| ready).and_then(|values| Self::selection(specs, values));
        let insert = selection.and_then(|index| {
            self.lanes.binary_search_by_key(&index, |lane| lane.index).err().map(|slot| (slot, index))
        });
        let selector_nan = ready && input.is_some_and(|values| values[1].is_nan());
        Ok(Successor { cursor, price: input.map(Self::price), count, run, selection, insert, selector_nan })
    }

    fn advance(
        &mut self,
        specs: StageSpecs,
        cursor: IndicatorCursor,
        source: &MavpSource,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Option<f64>)> {
        let step = self.successor(specs, cursor, source, options)?;
        let row = cursor.next_row;
        let rows = step.cursor.range().len();
        let resident = self.resident();
        let mut new_lane = if let Some((at, index)) = step.insert {
            let spec = specs.at(index);
            let storage = workspace.with_role("MAVP lane replay").with_resident(resident);
            let lane = self.replay(specs, index, cursor, source, options, &storage, rows)?;
            let bytes = match &lane {
                StageState::Window(window) => window.allocated_bytes(),
                _ => spec.for_prefix(rows).live_bytes(),
            };
            Some((at, Lane { index, state: lane }, bytes))
        } else {
            None
        };
        let new_bytes = new_lane.as_ref().map_or(0, |(_, _, bytes)| *bytes);
        let lane_count = self.lanes.len() + usize::from(new_lane.is_some());
        let history = History::for_lanes(specs, options, lane_count);
        let retain = self.retention(source, step.cursor, options.nan_policy, history, step.price.is_some())?;
        let mut resident = resident + new_bytes;
        let next_prefix = Self::stage_growth(
            &self.prefix, retain.count, &workspace.with_role("MAVP retained observations"), resident,
        )?;
        resident += capacity_bytes(next_prefix.as_ref());
        let next_lanes = Self::stage_growth(
            &self.lanes, lane_count, &workspace.with_role("MAVP lane directory"), resident,
        )?;
        resident += capacity_bytes(next_lanes.as_ref());
        let mut next_candidates =
            Self::stage_growth(&self.candidates, self.lanes.len(), workspace, resident)?;
        resident += capacity_bytes(next_candidates.as_ref());

        let candidates = next_candidates.as_mut().unwrap_or(&mut self.candidates);
        candidates.resize_with(self.lanes.len(), || Update::Hold);
        let projected = (|| -> volas_core::Result<_> {
            let mut output = None;
            for (lane, candidate) in self.lanes.iter().zip(&mut *candidates) {
                #[cfg(volas_test_work)]
                {
                    volas_numeric::exact::work::count_work(1);
                    if step.selection != Some(lane.index) {
                        crate::resume::work::count_unselected_mavp_work();
                    }
                }
                let spec = specs.at(lane.index);
                let projection = pipeline::preview(candidate, &lane.state, spec, cursor, row, &[step.price], options, workspace, resident)
                    .map_err(crate::resume::StepError::into_volas_error)?;
                resident += candidate.allocated_bytes();
                if step.selection == Some(lane.index) {
                    output = projection;
                }
            }
            if let Some((_, lane, _)) = &mut new_lane {
                #[cfg(volas_test_work)]
                volas_numeric::exact::work::count_work(1);
                let spec = specs.at(lane.index);
                let storage = workspace.with_resident(resident - new_bytes);
                output = lane.state.advance(spec, cursor, row, step.price, options.recursive_clock, options, &storage)?;
            }
            Ok(output)
        })();
        let output = match projected {
            Ok(output) => output,
            Err(error) => {
                candidates.clear();
                return Err(error);
            }
        };

        for (lane, candidate) in self.lanes.iter_mut().zip(&mut *candidates) {
            candidate.commit(&mut lane.state);
        }
        candidates.clear();
        if let Some(candidates) = next_candidates {
            self.candidates = candidates;
        }
        self.install_retention(source, retain, options.nan_policy, next_prefix);
        Self::install_growth(&mut self.lanes, next_lanes);
        if let Some((at, lane, _)) = new_lane {
            self.lanes.insert(at, lane);
        }
        self.count = step.count;
        self.run = step.run;
        let value = if step.selector_nan {
            Some(f64::NAN)
        } else {
            output.map(|value| value.value)
        };
        Ok((step.cursor, value))
    }

    #[allow(clippy::too_many_arguments)]
    fn replay(
        &self,
        specs: StageSpecs,
        index: usize,
        cursor: IndicatorCursor,
        source: &MavpSource,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
        rows: usize,
    ) -> Result<StageState> {
        let spec = specs.at(index);
        let mut state = spec.for_prefix(rows).start(workspace)?;
        let skip = alignment(specs, index);
        let mut count = 0usize;
        let first = match History::for_lanes(specs, options, self.lanes.len()) {
            History::FinitePositions(trailing) => positional_cutoff(cursor.next_row, trailing).max(cursor.history_start),
            History::FiniteObservations(trailing) => {
                let mut remaining = trailing;
                let mut first = cursor.next_row;
                for row in (self.retained_to..cursor.next_row).rev() {
                    if remaining == 0 { break; }
                    if source.observation(row, options.nan_policy)?.is_some() {
                        first = row;
                        remaining -= 1;
                    }
                }
                if remaining == 0 { first } else {
                    self.prefix.get(self.prefix.len().saturating_sub(remaining))
                        .map_or(first, |seen| seen.row)
                }
            }
            _ => cursor.history_start,
        };
        let mut prior = IndicatorCursor { next_row: first, ..IndicatorCursor::new(cursor.history_start) };
        let mut retained = self.prefix.iter().skip_while(|seen| seen.row < first).peekable();
        for row in first..cursor.next_row {
            #[cfg(volas_test_work)]
            volas_numeric::exact::work::count_work(1);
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
        for (value, slot) in [self.count, self.run, self.retained_to, self.prefix.len(), self.visible]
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
        visible: usize,
        history: History,
        mut on_obs: impl FnMut(Observation),
    ) -> Result<()> {
        let mut previous = None;
        let finite_run_start = match history {
            History::FinitePositions(trailing) => {
                positional_cutoff(cursor.next_row, run.min(trailing)).max(cursor.history_start)
            }
            _ => retained_to,
        };
        let mut retained_run = 0;
        for i in 0..kept {
            let seen = read_observation(words, i).ok_or_else(invalid_state)?;
            if !(cursor.history_start..retained_to).contains(&seen.row)
                || matches!(history, History::FinitePositions(trailing) if seen.row < positional_cutoff(cursor.next_row, trailing))
                || previous.is_some_and(|row| row >= seen.row)
                || cursor.last_observation.is_none_or(|row| seen.row > row)
                || (codec.options.nan_policy != NanPolicy::Propagate && seen.value.is_nan())
            {
                return Err(invalid_state());
            }
            previous = Some(seen.row);
            retained_run += usize::from(seen.row >= finite_run_start);
            on_obs(seen);
        }
        let invalid_history = match history {
            History::Complete => kept != 0 || visible != 0 || retained_to != cursor.next_row,
            History::DormantRecursive => kept + visible != count
                || (visible == 0 && previous != cursor.last_observation),
            History::FiniteObservations(trailing) => {
                kept != evicted_lookback(trailing.min(count), visible)
                    || (trailing != 0 && visible == 0 && previous != cursor.last_observation)
            }
            History::FinitePositions(trailing) => kept > trailing
                || retained_run != retained_to.saturating_sub(finite_run_start)
                || cursor.last_observation.is_some_and(|row| {
                    (positional_cutoff(cursor.next_row, trailing)..retained_to).contains(&row)
                        && previous != Some(row)
                }),
        };
        if invalid_history || run > count {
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
    ) -> Result<usize> {
        let mut offset = RECORD + kept * OBSERVATION_WORDS;
        let mut lane_count = 0;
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
            lane_count += 1;
        }
        Ok(lane_count)
    }

    pub(in crate::resume) fn inspect(
        codec: &IndicatorCodec,
        specs: StageSpecs,
        words: Words<'_>,
    ) -> Result<(IndicatorCursor, usize)> {
        let (cursor, count, run, retained_to, kept, visible) = read_header(codec, words)?;
        let lane_count = Self::walk_lanes(specs, cursor, words, kept, count, |_, spec, lane| {
            spec.inspect(lane, cursor).then_some(()).ok_or_else(invalid_state)
        })?;
        let history = History::for_lanes(specs, codec.options, lane_count);
        Self::walk_prefix(codec, words, cursor, count, run, retained_to, kept, visible, history, |_| {})?;
        Ok((cursor, retained_to))
    }

    fn validate_visible(
        source: Option<&MavpSource>, cursor: IndicatorCursor, retained_to: usize,
        visible: usize, policy: NanPolicy,
    ) -> Result<()> {
        if retained_to == cursor.next_row {
            return Ok(());
        }
        let source = source.ok_or_else(invalid_state)?;
        if source.coverage.start > retained_to || source.coverage.end < cursor.next_row {
            return Err(invalid_state());
        }
        let mut count = 0;
        let mut last = None;
        for row in retained_to..cursor.next_row {
            if source.observation(row, policy)?.is_some() {
                count += 1;
                last = Some(row);
            }
        }
        if count != visible || last != cursor.last_observation.filter(|&row| row >= retained_to) {
            return Err(invalid_state());
        }
        Ok(())
    }

    pub(in crate::resume) fn decode(
        codec: &IndicatorCodec,
        specs: StageSpecs,
        words: Words<'_>,
        source: Option<&MavpSource>,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Self)> {
        Self::inspect(codec, specs, words)?;
        let (cursor, count, run, retained_to, kept, visible) = read_header(codec, words)?;
        Self::validate_visible(source, cursor, retained_to, visible, codec.options.nan_policy)?;
        let mut state = Self::new(cursor.history_start);
        state.count = count;
        state.run = run;
        state.retained_to = retained_to;
        state.visible = visible;
        state.prefix = workspace.alloc_vec(kept, 0)?;
        for i in 0..kept {
            state.prefix.push(read_observation(words, i).ok_or_else(invalid_state)?);
        }
        Self::walk_lanes(specs, cursor, words, kept, count, |index, spec, lane| {
            let resident = state.resident();
            let needed = state.lanes.len() + 1;
            let replacement = Self::stage_growth(&state.lanes, needed, workspace, resident)?;
            Self::install_growth(&mut state.lanes, replacement);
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
) -> Result<(IndicatorCursor, usize, usize, usize, usize, usize)> {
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
    let [count, run, retained_to, kept, visible] =
        std::array::from_fn(|i| read_integer(&words.array::<2>(HEADER + 2 * i)));
    let (Some(count), Some(run), Some(retained_to), Some(kept), Some(visible)) = (count, run, retained_to, kept, visible)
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
        || visible > cursor.last_observation.map_or(0, |last| (last + 1).saturating_sub(retained_to))
        || (visible == 0) != cursor.last_observation.is_none_or(|last| last < retained_to)
        || kept.checked_add(visible).is_none_or(|known| known > count)
        || kept > retained_to - cursor.history_start
        || kept > (words.len - RECORD) / OBSERVATION_WORDS
    {
        return Err(invalid_state());
    }
    Ok((cursor, count, run, retained_to, kept, visible))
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

fn capacity_bytes<T>(buffer: Option<&Vec<T>>) -> u128 {
    buffer.map_or(0, |items| items.capacity() as u128 * size_of::<T>() as u128)
}

fn grown_capacity(current: usize, needed: usize) -> usize {
    current.saturating_mul(2).max(needed)
}

fn replacement_capacity(current: usize, needed: usize) -> Option<usize> {
    (needed > current).then(|| grown_capacity(current, needed))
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
    use crate::resume::IndicatorKernel;
    use volas_core::{MaterializationPlan, MemoryBudget};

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
    fn first_selected_period_rolls_back_when_the_directory_allocation_is_refused() {
        let prices = Column::f64(vec![10.0, 20.0, 30.0, 40.0]);
        let selectors = Column::f64(vec![2.0, 2.0, f64::NAN, 2.0]);
        let source = MavpSource::new(&prices, &selectors, 0..4, 3 ).unwrap();
        let codec = codec(3, 0, IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() });
        let budget = MemoryBudget::with_cap(Some(1 << 20));
        let workspace = budget.workspace("MAVP first selection");
        let prefix = codec.capture_mavp_pass(&source, 0..3, &[], &workspace).unwrap();
        let mut state = codec.restore_mavp(&prefix.after, &source, &workspace).unwrap();
        let cursor = state.cursor();
        let credit = budget.committed();
        let mut output = Vec::with_capacity(2);
        output.push(-0.0_f64);
        let (result, fired) = crate::test_allocation::refuse_next_layout(
            size_of::<Lane>(), align_of::<Lane>(),
            || codec.advance_mavp(&mut state, &source, &workspace),
        );
        if let Ok(Some(value)) = &result {
            output.push(*value);
        }
        assert!(fired, "the first period must reserve the directory after preparing its state");
        assert!(matches!(result, Err(volas_core::VolasError::Memory(message))
            if message == "cannot reserve 1 MAVP lane directory"));
        assert_eq!(state.cursor(), cursor);
        assert_eq!(budget.committed(), credit);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].to_bits(), (-0.0f64).to_bits());
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        assert!(words.iter().map(|word| word.to_bits()).eq(prefix.after.iter().map(|word| word.to_bits())));

        assert_eq!(codec.advance_mavp(&mut state, &source, &workspace).unwrap(), Some(30.0));
        let full = codec.capture_mavp_pass(&source, 0..4, &[], &workspace).unwrap();
        words.resize(state.word_len(), 0.0);
        codec.write_words(&state, &mut words).unwrap();
        assert!(words.iter().map(|word| word.to_bits()).eq(full.after.iter().map(|word| word.to_bits())));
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
        let source = MavpSource::new(&prices, &selectors, 100..3_300, 100).unwrap();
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
                codec.restore_mavp(words, &source, &workspace).unwrap();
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
                let source = MavpSource::new(&full_price, &full_selector, origin..end, origin ).unwrap();
                let full = codec.capture_mavp_pass(&source, origin..end, &[], &workspace).unwrap();
                let prefix = codec.capture_mavp_pass(&source, origin..end - 1, &[], &workspace).unwrap();
                let mut state = codec.restore_mavp(&prefix.after, &source, &workspace).unwrap();
                let dropping = source.with_keep_from(origin + 55).unwrap();
                codec.retain_mavp_prefix(&mut state, &dropping, &workspace).unwrap();
                let mut record = vec![0.0; state.word_len()];
                codec.write_words(&state, &mut record).unwrap();
                let kind = crate::raw::indicators::MaKind::from_matype(matype).unwrap();
                // The 35 visible complete inputs already cover the longest
                // finite period's seven preceding observations under either clock.
                let expected = if kind.is_finite() { 0 } else { 55 };
                assert_eq!(record.len() - prefix.after.len(), expected * OBSERVATION_WORDS);
                let (tail_price, tail_selector) = (Column::f64(prices[55..].to_vec()), Column::f64(selectors[55..].to_vec()));
                let tail = MavpSource::new(&tail_price, &tail_selector, origin + 55..end, origin + 55 ).unwrap();
                let mut state = codec.restore_mavp(&record, &tail, &workspace).unwrap();
                let quote = codec.quote_mavp_step(&state, &tail).unwrap();
                let stepped = codec.advance_mavp(&mut state, &tail, &workspace).unwrap();
                assert_eq!(stepped.map(f64::to_bits), Some(full.values.get_f64(prices.len() - 1).to_bits()), "type {matype}");
                assert_eq!(state.word_len(), quote.words);
            }
        }
    }
}
