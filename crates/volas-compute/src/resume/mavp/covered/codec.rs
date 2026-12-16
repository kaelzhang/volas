//! `IndicatorCodec` entrypoints for covered MAVP quoting, capture, advancement,
//! and prefix retention.

use std::ops::Range;

use volas_core::{BufferKind, DType, MaterializationPlan, ValiditySpec};

use super::{
    activity_bytes, evicted_lookback, positional_cutoff, quote_scratch_words, read_header, ready, record_words, retained_price_bytes,
    Covered, History, MavpQuote, MavpSource, MavpStepQuote, RECORD,
};
use crate::resume::{
    capacity_error, invalid_state, AdmittedWorkspace, Body, Column, IndicatorCodec,
    IndicatorCursor, IndicatorState, KernelPass, KernelPoints,
    Result, StageSpecs, Words,
};

impl IndicatorCodec {
    fn mavp_specs(&self) -> Result<StageSpecs> {
        self.kernel
            .stage_specs()
            .filter(|specs| matches!(specs, StageSpecs::Mavp { .. }))
            .ok_or_else(invalid_state)
    }

    /// Static checkpoint retention capability of this codec.
    pub fn retention_policy(&self) -> crate::resume::RetentionPolicy {
        self.kernel.retention_policy()
    }

    /// Scratch bytes needed when pricing a fresh capture pass over `rows` with prefix length `prefix`.
    pub fn planning_scratch_bytes(&self, rows: usize, prefix: usize) -> Result<u128> {
        match self.retention_policy() {
            crate::resume::RetentionPolicy::CoveredPrefix => self.mavp_quote_scratch_bytes(rows),
            crate::resume::RetentionPolicy::Fixed => self.peak_state_bytes_for_prefix(prefix),
        }
    }

    /// Exclusive raw-input prefix end still required to resume a validated checkpoint,
    /// or `None` when the codec's checkpoints are self-contained.
    pub fn retained_prefix_end(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<Option<usize>> {
        match self.retention_policy() {
            crate::resume::RetentionPolicy::CoveredPrefix => self.mavp_retained_to(len, word_at).map(Some),
            crate::resume::RetentionPolicy::Fixed => Ok(None),
        }
    }

    /// First raw row still required to resume a validated covered record.
    pub fn mavp_retained_to(&self, len: usize, word_at: impl Fn(usize) -> f64) -> Result<usize> {
        let words = Words {
            at: &word_at,
            start: 0,
            len,
        };
        let (_, retained_to) = Covered::inspect(self, self.mavp_specs()?, words)?;
        Ok(retained_to)
    }

    /// Validate a covered record whose caller will replay with no old operand rows.
    pub fn inspect_packed_mavp(
        &self, len: usize, word_at: impl Fn(usize) -> f64, max_prices: usize,
    ) -> Result<IndicatorCursor> {
        let words = Words { at: &word_at, start: 0, len };
        let (cursor, _, _, retained_to, kept, _) = read_header(self, words)?;
        if retained_to != cursor.next_row || kept > max_prices {
            return Err(invalid_state());
        }
        Covered::inspect(self, self.mavp_specs()?, words).map(|(cursor, _)| cursor)
    }

    /// Displaced prices still needed by dormant lanes in this activity.
    pub fn mavp_retained_prices(&self, state: &IndicatorState) -> Result<usize> {
        self.require_state(state)?;
        match &state.body {
            Body::MavpCovered(activity) => Ok(activity.prefix.len()),
            _ => Err(invalid_state()),
        }
    }

    /// Scratch for the selector scan, admitted separately from captured activity.
    pub fn mavp_quote_scratch_bytes(&self, rows: usize) -> Result<u128> {
        Ok(quote_scratch_words(self.mavp_specs()?, rows) as u128 * size_of::<usize>() as u128)
    }

    /// Price a fresh covered pass, using absolute endpoint marks.
    pub fn quote_mavp(
        &self,
        source: &MavpSource,
        rows: Range<usize>,
        marks: &[usize],
        workspace: &AdmittedWorkspace,
    ) -> Result<MavpQuote> {
        let specs = self.mavp_specs()?;
        if rows.start < source.coverage.start
            || rows.end > source.coverage.end
            || rows.start > rows.end
            || marks.windows(2).any(|pair| pair[0] >= pair[1])
            || marks
                .iter()
                .any(|&mark| mark <= rows.start || mark > rows.end)
        {
            return Err(invalid_state());
        }
        let mut lanes = workspace.alloc_vec(quote_scratch_words(specs, rows.len()), 0)?;
        let mut marks = marks.iter().copied().peekable();
        let mut quote = MavpQuote {
            after_words: RECORD,
            before_words: RECORD,
            point_words: 0,
            peak_state_bytes: 0,
            retained_price_bytes: 0,
            after_retained_prices: 0,
        };
        let mut retained = 0;
        let mut visible = 0;
        let mut peak_retained = 0;
        let mut finite_first = rows.start;
        let mut count = 0;
        let mut run = 0;
        for row in rows.clone() {
            if let Some(input) = source.observation(row, self.options.nan_policy)? {
                count += 1;
                run += 1;
                retained += usize::from(row < source.keep_from);
                visible += usize::from(row >= source.keep_from);
                if ready(specs, self.options, count, run) {
                    if let Some(index) = Covered::selection(specs, input) {
                        if let Err(at) = lanes.binary_search(&index) {
                            lanes.insert(at, index);
                        }
                    }
                }
            } else {
                run = 0;
            }
            match History::for_lanes(specs, self.options, lanes.len()) {
                History::Complete => retained = 0,
                History::FiniteObservations(trailing) => {
                    retained = retained.min(evicted_lookback(trailing, visible));
                }
                History::FinitePositions(trailing) => {
                    let end = positional_cutoff(row + 1, trailing).min(source.keep_from);
                    for expired in finite_first..end {
                        retained -= usize::from(source.observation(expired, self.options.nan_policy)?.is_some());
                    }
                    finite_first = finite_first.max(end);
                }
                History::DormantRecursive => {}
            }
            peak_retained = peak_retained.max(retained);
            let prefix = row + 1 - rows.start;
            let mark = marks.next_if_eq(&(row + 1)).is_some();
            if mark || rows.end - row <= 2 {
                let width = record_words(specs, prefix, retained, lanes.iter().copied())?;
                if mark {
                    quote.point_words = quote
                        .point_words
                        .checked_add(width)
                        .ok_or_else(capacity_error)?;
                }
                if row + 1 == rows.end {
                    quote.after_words = width;
                } else if rows.end - row == 2 {
                    quote.before_words = width;
                }
            }
        }
        quote.peak_state_bytes = activity_bytes(specs, rows.len(), lanes.into_iter())
            + self.mavp_quote_scratch_bytes(rows.len())?;
        quote.retained_price_bytes = retained_price_bytes(peak_retained);
        quote.after_retained_prices = retained;
        Ok(quote)
    }

    /// Capture values and state words with dormant periods recoverable from
    /// covered raw inputs and the separately priced retained prefix.
    pub fn capture_mavp_pass(
        &self,
        source: &MavpSource,
        rows: Range<usize>,
        marks: &[usize],
        workspace: &AdmittedWorkspace,
    ) -> Result<KernelPass> {
        let specs = self.mavp_specs()?;
        let quote = self.quote_mavp(source, rows.clone(), marks, workspace)?;
        let points =
            KernelPoints::uniform_capture_bytes(marks.len(), 0) + quote.point_words as u128 * 8;
        let terminals = (quote.after_words as u128 + quote.before_words as u128) * 8;
        let column = BufferKind::FixedColumn {
            dtype: DType::F64,
            rows: rows.len(),
            spare: 0,
            validity: ValiditySpec::Bitmap { rows: rows.len() },
        };
        let output_bytes =
            column.bytes() + column.vec_column_owner_bytes().expect("fixed F64 output");
        let activity = quote.peak_state_bytes + quote.retained_price_bytes;
        workspace.check(rows.len(), output_bytes + points + terminals + activity)?;
        let (plan, slot) = MaterializationPlan::single("MAVP values", rows.len(), column);
        let mut storage = plan.admit_in_workspace(workspace, points + terminals + activity)?;
        let mut values = storage.alloc_vec(slot, rows.len())?;
        let mut validity = storage.alloc_validity_builder(slot, rows.len())?;
        let mut points = KernelPoints::try_with_workspace(
            marks.len(),
            quote.point_words,
            workspace.with_resident(output_bytes + terminals + activity),
        )?;
        let row_storage = workspace.with_resident(
            output_bytes
                + terminals
                + KernelPoints::uniform_capture_bytes(marks.len(), 0)
                + quote.point_words as u128 * 8,
        );
        let mut state = Covered::new(rows.start);
        let mut cursor = IndicatorCursor::new(rows.start);
        let mut before = workspace.alloc_vec(quote.before_words, output_bytes)?;
        before.resize(quote.before_words, 0.0);
        let mut after = workspace.alloc_vec(
            quote.after_words,
            output_bytes + quote.before_words as u128 * 8,
        )?;
        after.resize(quote.after_words, 0.0);
        if rows.is_empty() {
            state.write(specs, &self.binding, cursor, &mut before);
        }
        let mut requested = marks.iter().copied().peekable();
        for row in rows.clone() {
            if row + 1 == rows.end {
                state.write(specs, &self.binding, cursor, &mut before);
            }
            let (next, value) =
                state.advance(specs, cursor, source, self.options, &row_storage)?;
            cursor = next;
            values.push(value.unwrap_or_default());
            validity.extend([value.is_some()]);
            if requested.next_if_eq(&cursor.next_row).is_some() {
                let width = state.word_len(specs, cursor);
                points.try_capture(cursor.next_row, width, |words| {
                    state.write(specs, &self.binding, cursor, words);
                })?;
            }
        }
        state.write(specs, &self.binding, cursor, &mut after);
        let values = Column::f64_with(values, validity.finish())?;
        storage.finish();
        Ok(KernelPass {
            values,
            before,
            after,
            points,
        })
    }

    /// Restore covered activity and verify its visible participation against the raw operands.
    pub fn restore_mavp(
        &self, words: &[f64], source: &MavpSource, workspace: &AdmittedWorkspace,
    ) -> Result<IndicatorState> {
        let at = |i| words[i];
        let reader = Words { at: &at, start: 0, len: words.len() };
        let (cursor, activity) = Covered::decode(self, self.mavp_specs()?, reader, Some(source), workspace)?;
        Ok(self.assemble(cursor, Body::MavpCovered(activity)))
    }

    /// Advance a covered checkpoint from the absolute row at its cursor.
    /// The supplied raw operands must cover every previously unretained row.
    pub fn advance_mavp(
        &self,
        state: &mut IndicatorState,
        source: &MavpSource,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        self.require_state(state)?;
        let specs = self.mavp_specs()?;
        let Body::MavpCovered(activity) = &mut state.body else {
            return Err(invalid_state());
        };
        let (cursor, value) = activity.advance(
            specs,
            state.cursor,
            source,
            self.options,
            workspace,
        )?;
        state.cursor = cursor;
        Ok(value)
    }

    /// Quote the successor at the current cursor, including any dormant period
    /// first selected there and newly covered rows that are about to be dropped.
    pub fn quote_mavp_step(
        &self,
        state: &IndicatorState,
        source: &MavpSource,
    ) -> Result<MavpStepQuote> {
        self.require_state(state)?;
        let specs = self.mavp_specs()?;
        let Body::MavpCovered(activity) = &state.body else {
            return Err(invalid_state());
        };
        let step = activity.successor(specs, state.cursor, source, self.options)?;
        let rows = step.cursor.range().len();
        let new_lane = step.insert.map(|(_, index)| index);
        let history = History::for_lanes(specs, self.options, activity.lanes.len() + usize::from(new_lane.is_some()));
        let retained = activity.retention(source, step.cursor, self.options.nan_policy, history, step.price.is_some())?.count;
        let lanes = || activity.lanes.iter().map(|lane| lane.index).chain(new_lane);
        let words = record_words(specs, rows, retained, lanes())?;
        let current_prefix = activity.prefix_peak(0);
        let peak_state_bytes =
            activity.resident() - current_prefix + activity_bytes(specs, rows, lanes());
        Ok(MavpStepQuote {
            words,
            peak_state_bytes,
            retained_price_bytes: activity.prefix_peak(retained),
        })
    }

    /// Price eviction at the current cursor, without selecting or advancing a lane.
    pub fn quote_mavp_retention(
        &self,
        state: &IndicatorState,
        source: &MavpSource,
    ) -> Result<MavpStepQuote> {
        self.require_state(state)?;
        let specs = self.mavp_specs()?;
        let Body::MavpCovered(activity) = &state.body else {
            return Err(invalid_state());
        };
        let history = History::for_lanes(specs, self.options, activity.lanes.len());
        let retained =
            activity.retention(source, state.cursor, self.options.nan_policy, history, false)?.count;
        let current_prefix = activity.prefix_peak(0);
        let words = record_words(
            specs,
            state.cursor.range().len(),
            retained,
            activity.lanes.iter().map(|lane| lane.index),
        )?;
        Ok(MavpStepQuote {
            words,
            peak_state_bytes: activity.resident() - current_prefix,
            retained_price_bytes: activity.prefix_peak(retained),
        })
    }

    /// Preserve the prices needed to replay dormant stages before raw eviction.
    /// The cursor and the mathematical stages retain their current endpoints.
    pub fn retain_mavp_prefix(
        &self,
        state: &mut IndicatorState,
        source: &MavpSource,
        workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        self.require_state(state)?;
        let specs = self.mavp_specs()?;
        let Body::MavpCovered(activity) = &mut state.body else {
            return Err(invalid_state());
        };
        Covered::validate_visible(Some(source), state.cursor, activity.retained_to, activity.visible, self.options.nan_policy)?;
        let history = History::for_lanes(specs, self.options, activity.lanes.len());
        let retention = activity.retention(source, state.cursor, self.options.nan_policy, history, false)?;
        let replacement = Covered::stage_growth(&activity.prefix, retention.count, workspace, activity.resident())?;
        activity.install_retention(source, retention, self.options.nan_policy, replacement);
        Ok(())
    }
}
