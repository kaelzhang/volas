//! Shared warm-up activity for the MAVP stage bank.

use volas_numeric::state_words::decode_unsigned;
use super::{
    capacity_error, invalid_state, read_integer, wire, write_integer,
    AdmittedWorkspace, Body, Clock, Column, IndicatorCursor, IndicatorOptions, MaStage, NanPolicy,
    Result, Stage, StageSpecs, StageState, StepResult, Words, BINDING,
};
use crate::raw::smoothing::{ema_blend_plain, ema_k};
use std::ops::Range;

pub(super) mod covered;
pub use covered::{MavpQuote, MavpSource, MavpStepQuote};

// The schema word binds MA type, clocks, NaN policy and the row layout.
// Four pairs bind the period bounds and the absolute physical span.
const HEADER: usize = 9;
const SCHEMA: u32 = wire::SCHEMA_MAVP_WARMUP_BASE;

#[derive(Clone, Copy)]
struct Observation {
    row: usize,
    value: f64,
}

#[derive(Default)]
pub(super) struct Warmup {
    observations: Vec<Observation>,
}

fn parameters(specs: StageSpecs) -> (usize, usize, crate::raw::indicators::MaKind) {
    let StageSpecs::Mavp {
        min_period,
        max_period,
        matype,
    } = specs
    else {
        unreachable!("MAVP bank")
    };
    (min_period, max_period, matype)
}

// Install the bank at the endpoint whose next row can produce its first value.
pub(super) fn warmup_rows(specs: StageSpecs) -> usize {
    let (_, max, matype) = parameters(specs);
    MaStage::from_kind(max, matype)
        .expect("validated MAVP bank")
        .lookback()
        .max(1)
}

pub(super) fn can_seed_early(specs: StageSpecs, options: IndicatorOptions) -> bool {
    // An infinity can generate a derived NaN in a smaller cascade during the warm-up.
    options.nan_policy == NanPolicy::Raise && parameters(specs).2.is_cascade()
}

fn schema(matype: crate::raw::indicators::MaKind, options: IndicatorOptions, sparse: bool) -> u32 {
    SCHEMA + (matype.to_matype() as u32 * 12 + wire::options_code(options)) * 2 + u32::from(sparse)
}

fn write_header(
    specs: StageSpecs,
    options: IndicatorOptions,
    cursor: IndicatorCursor,
    sparse: bool,
    words: &mut [f64],
) {
    let (min, max, matype) = parameters(specs);
    words[0] = f64::from(schema(matype, options, sparse));
    write_integer(min, &mut words[1..3]);
    write_integer(max, &mut words[3..5]);
    write_integer(cursor.history_start, &mut words[5..7]);
    write_integer(cursor.next_row, &mut words[7..HEADER]);
}

/// Dense EMA activity for a capture with every bar present. Periods share one
/// chronological seed sum and the recurrence advances independent lanes.
pub(super) struct DenseEma<'a> {
    specs: StageSpecs,
    prices: &'a [f64],
    selectors: &'a [f64],
    position: usize,
    origin: usize,
    seeds: Vec<f64>,
    values: Vec<f64>,
    factors: Vec<f64>,
}

fn positive_plain(value: f64) -> bool {
    // Headroom for the complete SMA seed and for ordinary EMA arithmetic.
    let lower = f64::from_bits((1023 - 800) << 52);
    let upper = f64::from_bits((1023 + 900) << 52);
    (lower..=upper).contains(&value)
}

impl<'a> DenseEma<'a> {
    pub(super) fn new(
        specs: StageSpecs,
        inputs: &[&'a Column],
        origin: usize,
        rows: Range<usize>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<Self>> {
        let (min, max, kind) = parameters(specs);
        if !kind.is_ema()
            || min < 2
            || max < 3
            || rows.len() < max
            || inputs.iter().any(|col| col.validity().has_nulls())
        {
            return Ok(None);
        }
        let (Some(prices), Some(selectors)) = (inputs[0].as_f64(), inputs[1].as_f64()) else {
            return Ok(None);
        };
        let absolute = origin + rows.start;
        let prices = &prices[rows.clone()];
        let selectors = &selectors[rows];
        if prices.iter().any(|&price| !positive_plain(price))
            || selectors.iter().any(|selector| selector.is_nan())
        {
            return Ok(None);
        }
        let count = max - min + 1;
        let mut values = workspace.alloc_vec(count, 0)?;
        values.resize(count, 0.0);
        let mut factors = workspace.alloc_vec(count, values.capacity() as u128 * 8)?;
        factors.extend((min..=max).map(ema_k));
        let mut seeds =
            workspace.alloc_vec(count, (values.capacity() + factors.capacity()) as u128 * 8)?;
        seeds.resize(count, 0.0);
        Ok(Some(Self {
            specs,
            prices,
            selectors,
            position: 0,
            origin: absolute,
            values,
            factors,
            seeds,
        }))
    }

    pub(super) fn step(&mut self) -> Option<f64> {
        let price = self.prices[self.position];
        let selector = self.selectors[self.position];
        let (min, max, _) = parameters(self.specs);
        self.position += 1;
        let count = self.position;
        if count == max {
            for (lane, (sum, value)) in self.seeds.iter_mut().zip(&mut self.values).enumerate() {
                let period = min + lane;
                *value = (*sum + price) / period as f64;
            }
        } else if count == max - 1 {
            for (lane, sum) in self.seeds.iter_mut().enumerate() {
                *sum = self.prices[max - min - lane..count].iter().sum();
            }
        } else if count > max {
            for (previous, &factor) in self.values.iter_mut().zip(&self.factors) {
                *previous = ema_blend_plain(*previous, price, factor);
            }
        }
        (count >= max).then(|| self.values[(selector as usize).clamp(min, max) - min])
    }

    pub(super) fn cursor(&self) -> IndicatorCursor {
        let next_row = self.origin + self.position;
        IndicatorCursor {
            history_start: self.origin,
            next_row,
            last_observation: (self.position != 0).then(|| next_row - 1),
        }
    }

    pub(super) fn word_len(&self) -> usize {
        if self.position < warmup_rows(self.specs) {
            HEADER + self.position
        } else {
            super::HEADER + self.values.len() * Stage::WORDS
        }
    }

    pub(super) fn write(
        &self,
        binding: &[f64; BINDING],
        options: IndicatorOptions,
        words: &mut [f64],
    ) {
        let cursor = self.cursor();
        if self.position < warmup_rows(self.specs) {
            write_header(self.specs, options, cursor, false, words);
            words[HEADER..].copy_from_slice(&self.prices[..self.position]);
            return;
        }
        words[..BINDING].copy_from_slice(binding);
        cursor.write(&mut words[BINDING..super::HEADER]);
        for (index, record) in words[super::HEADER..]
            .chunks_exact_mut(Stage::WORDS)
            .enumerate()
        {
            self.stage(index).write(record);
        }
    }

    fn stage(&self, index: usize) -> Stage {
        let (min, max, _) = parameters(self.specs);
        let period = min + index;
        Stage::dense_ema(
            period,
            self.origin + self.position - 1,
            self.position - (max - period),
            self.seeds[index],
            self.values[index],
        )
    }

    pub(super) fn into_bank(self, workspace: &AdmittedWorkspace) -> Result<Body> {
        let resident =
            (self.values.capacity() + self.factors.capacity() + self.seeds.capacity()) as u128 * 8;
        let mut bank = self
            .specs
            .start_bank(usize::MAX, &workspace.with_resident(resident))?;
        let Body::Bank { stages, .. } = &mut bank else {
            unreachable!("EMA stage bank")
        };
        for (index, stage) in stages.iter_mut().enumerate() {
            let StageState::Smooth(cascade) = stage else {
                unreachable!("EMA stage")
            };
            cascade[0] = self.stage(index);
        }
        Ok(bank)
    }
}

impl Warmup {
    pub(super) fn max_words(rows: usize) -> Result<usize> {
        rows.checked_mul(3)
            .and_then(|words| words.checked_add(HEADER))
            .filter(|&words| words <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(capacity_error)
    }

    pub(super) fn peak_bytes(rows: usize) -> u128 {
        // During a geometric growth the old and new observation buffers can coexist.
        3 * rows as u128 * size_of::<Observation>() as u128
    }

    pub(super) fn is_record(words: Words<'_>) -> bool {
        words.len != 0 && (f64::from(SCHEMA)..f64::from(SCHEMA + 216)).contains(&words.get(0))
    }

    pub(super) fn read_header<'a>(
        specs: StageSpecs,
        options: IndicatorOptions,
        words: Words<'a>,
    ) -> Result<(usize, usize, bool, Words<'a>, usize)> {
        let (min, max, matype) = parameters(specs);
        let invalid = invalid_state;
        if words.len < HEADER
            || read_integer(&words.array::<2>(1)) != Some(min)
            || read_integer(&words.array::<2>(3)) != Some(max)
        {
            return Err(invalid());
        }
        let tag = words.get(0);
        let sparse = tag == f64::from(schema(matype, options, true));
        if !sparse && tag != f64::from(schema(matype, options, false)) {
            return Err(invalid());
        }
        let history_start = read_integer(&words.array::<2>(5)).ok_or_else(invalid)?;
        let next_row = read_integer(&words.array::<2>(7)).ok_or_else(invalid)?;
        let span = next_row.checked_sub(history_start).ok_or_else(invalid)?;
        let body = words.sub(HEADER, words.len - HEADER);
        let stride = if sparse { 3 } else { 1 };
        let count = body.len / stride;
        if !body.len.is_multiple_of(stride)
            || count >= warmup_rows(specs)
            || count > span
            || sparse == (count == span)
        {
            return Err(invalid());
        }
        Ok((history_start, next_row, sparse, body, count))
    }

    fn walk_observations(
        specs: StageSpecs,
        options: IndicatorOptions,
        body: Words<'_>,
        rows: std::ops::Range<usize>,
        sparse: bool,
        count: usize,
        mut on_obs: impl FnMut(Observation),
    ) -> Result<IndicatorCursor> {
        let mut last_observation = None;
        for i in 0..count {
            let seen = observation(body, rows.start, sparse, i).ok_or_else(invalid_state)?;
            if !rows.contains(&seen.row)
                || last_observation.is_some_and(|last| last >= seen.row)
                || (needs_position(specs) && decode_unsigned(seen.row as f64) != Some(seen.row))
                || (seen.value.is_nan() && options.nan_policy != NanPolicy::Propagate)
                || (seen.value.is_infinite() && can_seed_early(specs, options))
            {
                return Err(invalid_state());
            }
            last_observation = Some(seen.row);
            on_obs(seen);
        }
        Ok(IndicatorCursor {
            history_start: rows.start,
            next_row: rows.end,
            last_observation,
        })
    }

    pub(super) fn inspect(
        specs: StageSpecs,
        options: IndicatorOptions,
        words: Words<'_>,
    ) -> Result<(IndicatorCursor, Words<'_>)> {
        let (history_start, next_row, sparse, body, count) =
            Self::read_header(specs, options, words)?;
        let cursor = Self::walk_observations(
            specs, options, body, history_start..next_row, sparse, count, |_| {},
        )?;
        Ok((cursor, body))
    }

    pub(super) fn decode(
        specs: StageSpecs,
        options: IndicatorOptions,
        words: Words<'_>,
        workspace: &AdmittedWorkspace,
    ) -> Result<(IndicatorCursor, Self)> {
        let (history_start, next_row, sparse, body, count) =
            Self::read_header(specs, options, words)?;
        let mut observations = workspace.alloc_vec(count, 0)?;
        let cursor = Self::walk_observations(
            specs, options, body, history_start..next_row, sparse, count,
            |seen| observations.push(seen),
        )?;
        Ok((cursor, Self { observations }))
    }

    pub(super) fn word_len(&self, cursor: IndicatorCursor) -> usize {
        HEADER + self.observations.len() * if self.sparse(cursor) { 3 } else { 1 }
    }

    fn sparse(&self, cursor: IndicatorCursor) -> bool {
        self.observations.len() != cursor.range().len()
    }

    pub(super) fn write(
        &self,
        specs: StageSpecs,
        options: IndicatorOptions,
        cursor: IndicatorCursor,
        words: &mut [f64],
    ) {
        let sparse = self.sparse(cursor);
        write_header(specs, options, cursor, sparse, words);
        if sparse {
            for (seen, slot) in self
                .observations
                .iter()
                .zip(words[HEADER..].chunks_exact_mut(3))
            {
                write_integer(seen.row, &mut slot[..2]);
                slot[2] = seen.value;
            }
        } else {
            for (seen, slot) in self.observations.iter().zip(&mut words[HEADER..]) {
                *slot = seen.value;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self,
        specs: StageSpecs,
        cursor: IndicatorCursor,
        next: IndicatorCursor,
        values: &[Option<f64>],
        observed: bool,
        clock: Clock,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> StepResult<(Option<Body>, Option<f64>)> {
        let row = next.next_row - 1;
        let position = needs_position(specs);
        if position
            && (observed || options.window_clock == Clock::Positions)
            && decode_unsigned(row as f64) != Some(row)
        {
            return Err(invalid_state().into());
        }
        if !observed {
            return Ok((None, None));
        }
        let value = if values[1].is_some_and(f64::is_nan) {
            f64::NAN
        } else {
            values[0].expect("joint MAVP observation")
        };
        let limit = warmup_rows(specs);
        let resident = self.observations.capacity() as u128 * size_of::<Observation>() as u128;
        if self.observations.len() + 1 == limit
            || (value.is_infinite() && can_seed_early(specs, options))
        {
        let (min, max, matype) = parameters(specs);
        let finite = matype.is_finite();
        let gaps = if options.window_clock == Clock::Positions {
            if finite {
                max
            } else {
                usize::from(min == 1)
            }
        } else {
            0
        };
            let mut bank = specs.start_bank(usize::MAX, &workspace.with_resident(resident))?;
            let aligned = !(value.is_infinite() && can_seed_early(specs, options));
            let mut prior = IndicatorCursor::new(cursor.history_start);
            for (count, seen) in self.observations.iter().enumerate() {
                replay_gaps(&mut bank, specs, &mut prior, seen.row, gaps, clock, options, workspace)?;
                warm_bank(
                    &mut bank, specs, prior, seen.row, count, seen.value, clock, options, aligned, workspace,
                )?;
                prior = prior.candidate(seen.row, true)?;
            }
            replay_gaps(&mut bank, specs, &mut prior, row, gaps, clock, options, workspace)?;
            let output = if self.observations.len()
                < MaStage::from_kind(max, matype).expect("MAVP stage").lookback()
            {
                warm_bank(
                    &mut bank,
                    specs,
                    cursor,
                    row,
                    self.observations.len(),
                    value,
                    clock,
                    options,
                    aligned,
                    workspace,
                )?;
                None
            } else {
                bank.advance_bank(
                    specs,
                    values,
                    true,
                    row,
                    clock,
                    options,
                    cursor,
                    workspace,
                )?
            };
            return Ok((Some(bank), output));
        }

        if self.observations.len() == self.observations.capacity() {
            let capacity = self
                .observations
                .len()
                .saturating_mul(2)
                .max(1)
                .min(limit - 1);
            let additional = capacity - self.observations.len();
            workspace.reserve(&mut self.observations, additional, resident)?;
        }
        self.observations.push(Observation { row, value });
        Ok((None, None))
    }
}

#[allow(clippy::too_many_arguments)]
fn warm_bank(
    bank: &mut Body,
    specs: StageSpecs,
    cursor: IndicatorCursor,
    row: usize,
    count: usize,
    price: f64,
    clock: Clock,
    options: IndicatorOptions,
    aligned: bool,
    workspace: &AdmittedWorkspace,
) -> Result<()> {
    let Body::Bank { stages, .. } = bank else {
        unreachable!("MAVP warm-up bank");
    };
    for (index, stage) in stages.iter_mut().enumerate() {
        if !aligned || count >= covered::alignment(specs, index) {
            stage.advance(specs.at(index), cursor, row, Some(price), clock, options, workspace)?;
        }
    }
    Ok(())
}

fn observation(
    body: Words<'_>,
    history_start: usize,
    sparse: bool,
    i: usize,
) -> Option<Observation> {
    if sparse {
        Some(Observation {
            row: read_integer(&body.array::<2>(i * 3))?,
            value: body.get(i * 3 + 2),
        })
    } else {
        Some(Observation {
            row: history_start.checked_add(i)?,
            value: body.get(i),
        })
    }
}

fn needs_position(specs: StageSpecs) -> bool {
    let (min, _, matype) = parameters(specs);
    min == 1 || matype.is_windowed()
}

#[allow(clippy::too_many_arguments)]
fn replay_gaps(
    bank: &mut Body,
    specs: StageSpecs,
    prior: &mut IndicatorCursor,
    until: usize,
    gap_limit: usize,
    clock: Clock,
    options: IndicatorOptions,
    workspace: &AdmittedWorkspace,
) -> StepResult<()> {
    for row in prior.next_row.max(until.saturating_sub(gap_limit))..until {
        bank.advance_bank(
            specs,
            &[None, None],
            false,
            row,
            clock,
            options,
            *prior,
            workspace,
        )?;
        *prior = prior.candidate(row, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    use volas_core::{MaterializationPlan, MemoryBudget};

    #[test]
    fn dense_ema_captures_the_same_words_as_each_owned_transition() {
        let options = IndicatorOptions::default();
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp {
                min_period: 2,
                max_period: 5,
                matype: crate::raw::indicators::MaKind::Recursive(crate::raw::indicators::RecursiveKind::Ema),
            },
            options,
        )
        .unwrap();
        let mut plan = MaterializationPlan::new("EMA bank comparison", 10);
        let slot = plan.push_workspace(0, 64 * 1024);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();

        let prices = [2.0, 2.5, 2.7, 4.5, 2.3, 3.8, 2.9, 4.9];
        let selectors = [3.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 3.0];
        let data = Column::f64(prices.to_vec());
        let periods = Column::f64(selectors.to_vec());
        let start = 23;
        let rows = 0..prices.len();
        let marks = (1..=prices.len()).collect::<Vec<_>>();
        let captured = codec
            .capture_pass(&[&data, &periods], start, rows.clone(), &marks, &workspace)
            .unwrap();
        let mut owned = codec.start(start, &workspace).unwrap();
        for (row, (end, record)) in rows.zip(captured.points.iter()) {
            let super::super::StepOutcome::Value(value) = codec
                .advance_row(
                    &mut owned,
                    start + row,
                    &[Some(prices[row]), Some(selectors[row])],
                    codec.clock(),
                    &workspace,
                )
                .unwrap()
            else {
                panic!("unexpected rescale decline");
            };
            assert_eq!(captured.values.is_valid(row), value.is_some());
            if let Some(value) = value {
                assert_eq!(captured.values.get_f64(row).to_bits(), value.to_bits());
            }
            let mut words = vec![0.0; owned.word_len()];
            codec.write_words(&owned, &mut words).unwrap();
            assert_eq!(end, start + row + 1);
            let bits = |words: &[f64]| words.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(record), bits(&words), "row {row}");
        }
        let mut restored = codec.restore(&captured.after, &workspace).unwrap();
        let mut captured = codec
            .capture(&[&data, &periods], start, 0..prices.len(), &workspace)
            .unwrap();
        for (offset, price) in [5.1, -2.4, 10.1].into_iter().enumerate() {
            let step = |state: &mut super::super::IndicatorState| {
                let super::super::StepOutcome::Value(value) = codec
                    .advance_row(
                        state,
                        start + prices.len() + offset,
                        &[Some(price), Some(5.0)],
                        codec.clock(),
                        &workspace,
                    )
                    .unwrap()
                else {
                    panic!("unexpected rescale decline");
                };
                value.map(f64::to_bits)
            };
            let expected = step(&mut owned);
            assert_eq!(step(&mut restored), expected);
            assert_eq!(step(&mut captured), expected);
        }
    }

    #[test]
    fn mavp_warmup_and_covered_decode_validate_single_pass() {
        use volas_core::VolasError;

        let options = IndicatorOptions {
            nan_policy: NanPolicy::Raise,
            ..IndicatorOptions::default()
        };
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp {
                min_period: 2,
                max_period: 5,
                matype: crate::raw::indicators::MaKind::Recursive(crate::raw::indicators::RecursiveKind::Ema),
            },
            options,
        )
        .unwrap();
        let mut plan = MaterializationPlan::new("MAVP decode validation", 16);
        let slot = plan.push_workspace(0, 64 * 1024);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();

        // Warmup record (fewer than max_period - 1 rows).
        let mut state = codec.start(10, &workspace).unwrap();
        for (i, price) in [10.0, 11.0, 12.0].into_iter().enumerate() {
            codec
                .advance_row(
                    &mut state,
                    10 + i,
                    &[Some(price), Some(3.0)],
                    codec.clock(),
                    &workspace,
                )
                .unwrap();
        }
        let mut warmup_words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut warmup_words).unwrap();
        let budget = MemoryBudget::host_default();
        assert!(codec.restore(&warmup_words, &budget.workspace("indicator checkpoint")).is_ok());

        // Corrupt warmup record: NaN observation under Raise policy.
        let mut bad_warmup = warmup_words.clone();
        bad_warmup[HEADER] = f64::NAN;
        assert!(matches!(
            codec.restore(&bad_warmup, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // Covered record.
        let prices = Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
        let selectors = Column::f64(vec![2.0, 2.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
        let source = MavpSource {
            prices: &prices,
            selectors: &selectors,
            coverage: 0..7,
            keep_from: 3,
        };
        let pass = codec
            .capture_mavp_pass(&source, 0..7, &[], &workspace)
            .unwrap();
        assert!(codec.restore(&pass.after, &budget.workspace("indicator checkpoint")).is_ok());

        // Corrupt covered record: truncate trailing lane word.
        let mut bad_covered = pass.after.clone();
        bad_covered.pop();
        assert!(matches!(
            codec.restore(&bad_covered, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));
    }
}
