//! Directional Wilder activity and the ADXR output lag.

use volas_core::dataframe::{RingLayout, RingNode, RingSeed, RingStep, RingTail};

use super::activity::RowInput;
use super::{
    AdmittedWorkspace, BINDING, Clock, HEADER, IndicatorCodec, IndicatorCursor, IndicatorOptions,
    Result, Words, capacity_error, invalid_state, read_integer, read_position, write_integer,
};
use crate::raw::indicators::{DirectionalLine, DirectionalStage};

pub(super) struct Direction {
    core: DirectionalStage,
    lag: Vec<(usize, f64)>,
    period: usize,
    scan_lag_bound: usize,
    next: usize,
}

const COUNT: usize = 2;

impl Direction {
    fn capacity(line: DirectionalLine, period: usize) -> usize {
        if matches!(line, DirectionalLine::Adxr) { period } else { 0 }
    }

    pub(super) fn sizes(line: DirectionalLine, period: usize, rows: usize) -> Result<(usize, u128)> {
        let count = Self::reachable(line, period, rows);
        let words = if Self::capacity(line, period) == 0 {
            DirectionalStage::WORDS
        } else {
            DirectionalStage::WORDS.checked_add(lag_words(count)?).ok_or_else(capacity_error)?
        };
        Ok((words, Self::lag_bytes(count)))
    }

    pub(super) fn admits_width(period: usize, words: usize) -> bool {
        let Some(payload) = words.checked_sub(DirectionalStage::WORDS + COUNT) else { return false; };
        let count = (payload as u128 * 32 / 65) as usize;
        count <= period && lag_words(count).ok() == Some(payload + COUNT)
    }

    fn reachable(line: DirectionalLine, period: usize, rows: usize) -> usize {
        // One initial bar, then one period of Wilder observations and the
        // ADX seed. The first lag value is written on physical row 2 * period.
        rows.saturating_sub(period.saturating_mul(2).saturating_sub(1))
            .min(Self::capacity(line, period))
    }

    fn lag_bytes(count: usize) -> u128 { count as u128 * size_of::<(usize, f64)>() as u128 }

    pub(super) fn new(line: DirectionalLine, period: usize, rows: usize) -> Self {
        Self {
            core: DirectionalStage::new(line, period),
            lag: Vec::new(),
            period: Self::capacity(line, period),
            scan_lag_bound: Self::reachable(line, period, rows),
            next: 0,
        }
    }

    pub(super) fn restore(
        line: DirectionalLine, period: usize, words: Words<'_>, cursor: IndicatorCursor,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let core = read_core(line, period, words, cursor).expect("validated directional activity");
        let period = Self::capacity(line, period);
        let count = if period == 0 { 0 } else { core.rating_endpoint().0 };
        let mut lag = workspace.alloc_vec(count, 0)?;
        for i in 0..count {
            let at = DirectionalStage::WORDS + COUNT;
            let row = read_position(words.get(at + i)).expect("validated rating position");
            lag.push((row, words.get(at + count + i)));
        }
        Ok(Self { core, lag, period, scan_lag_bound: 0, next: 0 })
    }

    pub(super) fn advance(
        &mut self, absolute: usize, input: RowInput<'_>, options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        workspace.check(1, Self::lag_bytes(self.lag.capacity()))?;
        let mut core = self.core;
        let (observed, mut value) = core.advance(absolute, input, options)?;
        if let Some(adx) = value.filter(|_| self.period != 0) {
            if read_position(absolute as f64) != Some(absolute) { return Err(invalid_state()); }
            if self.lag.len() < self.period {
                if self.lag.len() == self.lag.capacity() {
                    let needed = self.lag.len() + 1;
                    let admitted = workspace.remaining_bytes().unwrap_or(0) as u128
                        / Self::lag_bytes(1);
                    let admitted = usize::try_from(admitted).unwrap_or(usize::MAX);
                    let capacity = self.lag.capacity().saturating_mul(2)
                        .min(self.scan_lag_bound).min(admitted).max(needed);
                    let additional = capacity - self.lag.len();
                    workspace.reserve(&mut self.lag, additional, 0)?;
                }
                self.lag.push((absolute, adx));
            } else {
                self.lag[self.next] = (absolute, adx);
                self.next = (self.next + 1) % self.period;
            }
            value = (self.lag.len() == self.period).then(|| self.lag[self.next])
                .and_then(|prior| rating(prior, absolute, adx, self.period, options.window_clock));
        }
        self.core = core;
        Ok((observed, value))
    }

    pub(super) fn word_len(&self) -> usize {
        DirectionalStage::WORDS + if self.period == 0 { 0 } else {
            lag_words(self.lag.len()).expect("admitted rating lag")
        }
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        let (core, lag) = words.split_at_mut(DirectionalStage::WORDS);
        self.core.write(core);
        let count = self.lag.len();
        if self.period != 0 {
            write_lag(lag, count, |i| self.lag[(self.next + i) % count]);
        }
    }

    pub(super) fn inspect(
        line: DirectionalLine, period: usize, words: Words<'_>, cursor: IndicatorCursor,
    ) -> bool {
        if words.len < DirectionalStage::WORDS { return false; }
        let Some(core) = read_core(line, period, words, cursor) else { return false; };
        if !matches!(line, DirectionalLine::Adxr) { return words.len == DirectionalStage::WORDS; }

        let (count, latest) = core.rating_endpoint();
        if count > Self::reachable(line, period, cursor.range().len()) { return false; }
        let lag = words.sub(DirectionalStage::WORDS, words.len - DirectionalStage::WORDS);
        if lag_words(count).ok() != Some(lag.len) || read_integer(&lag.array::<COUNT>(0)) != Some(count) {
            return false;
        }
        if count != 0 && lag.get(COUNT + 2 * count - 1).to_bits() != latest.to_bits() {
            return false;
        }
        let mut prior = None;
        for i in 0..count {
            let Some(row) = read_position(lag.get(COUNT + i)) else { return false; };
            if !cursor.range().contains(&row)
                || prior.is_some_and(|previous| row <= previous)
                || cursor.last_observation.is_none_or(|last| row > last)
            {
                return false;
            }
            prior = Some(row);
        }
        (0..count.div_ceil(32)).all(|i| {
            lag.get(COUNT + 2 * count + i).to_bits() == full_bitmap(count - i * 32).to_bits()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance_words(
        line: DirectionalLine, period: usize, cursor: IndicatorCursor, absolute: usize,
        input: RowInput<'_>, options: IndicatorOptions, current: Words<'_>, next: &mut [f64],
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        let mut core = read_core(line, period, current, cursor).expect("validated directional activity");
        let result = core.advance(absolute, input, options)?;
        workspace.check(1, 0)?;
        core.write(next);
        Ok(result)
    }

    pub(super) fn rating_layouts(period: usize, rows: usize) -> [RingLayout; 2] {
        [
            RingLayout { reach: 0, slots: 0, kernel_words: HEADER + DirectionalStage::WORDS },
            RingLayout { reach: Self::reachable(DirectionalLine::Adxr, period, rows), slots: 1, kernel_words: 0 },
        ]
    }

    pub(super) fn seed_rating<'a>(words: &'a [f64], out: &mut [RingSeed<'a>]) -> Result<()> {
        let (kernel, lag) = words.split_at(HEADER + DirectionalStage::WORDS);
        let count = read_integer(&lag[..COUNT]).ok_or_else(invalid_state)?;
        let mut tails = [None; 8];
        tails[0] = Some(RingTail::from_snapshot(&lag[COUNT + count..COUNT + 2 * count],
            &lag[COUNT + 2 * count..])?);
        out[0] = RingSeed { kernel, ..RingSeed::default() };
        out[1] = RingSeed { tails, positions: &lag[COUNT..COUNT + count], ..RingSeed::default() };
        Ok(())
    }

    pub(super) fn snapshot_rating(core: RingNode<'_>, lag: RingNode<'_>, period: usize, words: &mut [f64]) -> Result<()> {
        let [core_layout, lag_layout] = Self::rating_layouts(period, usize::MAX);
        if core.layout != core_layout || lag.layout.slots != lag_layout.slots
            || lag.layout.kernel_words != lag_layout.kernel_words || lag.layout.reach > lag_layout.reach
            || core.kernel.len() != core_layout.kernel_words || core.count != 0
            || words.len() != core.kernel.len().checked_add(lag_words(lag.count)?).ok_or_else(capacity_error)?
            || lag.positions.len() != lag.count || lag.count > lag.layout.reach
        {
            return Err(invalid_state());
        }
        let values = lag.tails[0].ok_or_else(invalid_state)?;
        if (0..lag.count).any(|i| values.get(i).flatten().is_none() || read_position(lag.positions[i]).is_none()) {
            return Err(invalid_state());
        }
        let (kernel, payload) = words.split_at_mut(core.kernel.len());
        kernel.copy_from_slice(core.kernel);
        write_lag(payload, lag.count, |i| {
            (lag.positions[i] as usize, values.get(i).flatten().expect("validated rating value"))
        });
        Ok(())
    }

    pub(super) fn advance_rating(
        codec: &IndicatorCodec, ring: &mut RingStep<'_>, index: usize, period: usize,
        absolute: usize, input: RowInput<'_>, options: IndicatorOptions,
    ) -> Result<Option<f64>> {
        let tail = index.checked_add(1).ok_or_else(invalid_state)?;
        let [layout, _] = Self::rating_layouts(period, usize::MAX);
        if ring.kernel_len(index) != Some(layout.kernel_words) || ring.kernel_len(tail) != Some(0) {
            return Err(invalid_state());
        }
        ring.hold_row(index)?;
        let core = ring.operands(index).ok_or_else(invalid_state)?;
        let (header, current) = core.prev_kernel.split_at(HEADER);
        if header[..BINDING].iter().zip(codec.binding).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(invalid_state());
        }
        let cursor = IndicatorCursor::read(&header[BINDING..]).ok_or_else(invalid_state)?;
        cursor.candidate(absolute, false)?;
        let at = |i| current[i];
        let mut stage = read_core(DirectionalLine::Adxr, period, Words { at: &at, start: 0, len: current.len() }, cursor)
            .ok_or_else(invalid_state)?;
        let (observed, value) = stage.advance(absolute, input, options)?;
        cursor.candidate(absolute, observed)?.write(&mut core.next_kernel[BINDING..HEADER]);
        stage.write(&mut core.next_kernel[HEADER..]);
        let Some(adx) = value else {
            ring.hold_row(tail)?;
            return Ok(None);
        };
        let mut values = [None; 8];
        values[0] = Some(adx);
        ring.push_row(tail, absolute, values)?;
        let back = period - 1;
        Ok(ring.tail_position(tail, back).and_then(|row| {
            ring.tail_value(tail, 0, back).flatten().and_then(|value| {
                rating((row, value), absolute, adx, period, options.window_clock)
            })
        }))
    }
}

fn lag_words(period: usize) -> Result<usize> {
    period.checked_mul(2).and_then(|words| words.checked_add(COUNT + period.div_ceil(32)))
        .ok_or_else(capacity_error)
}

fn full_bitmap(count: usize) -> f64 {
    let unset = 32 - count.min(32);
    f64::from(u32::MAX.checked_shr(unset as u32).unwrap_or(0))
}

fn write_lag(words: &mut [f64], count: usize, mut get: impl FnMut(usize) -> (usize, f64)) {
    words.fill(0.0);
    write_integer(count, &mut words[..COUNT]);
    for i in 0..count {
        let (row, value) = get(i);
        words[COUNT + i] = row as f64;
        words[COUNT + count + i] = value;
    }
    for (i, word) in words[COUNT + 2 * count..].iter_mut().enumerate() {
        *word = full_bitmap(count.saturating_sub(i * 32));
    }
}

fn read_core(line: DirectionalLine, period: usize, words: Words<'_>, cursor: IndicatorCursor) -> Option<DirectionalStage> {
    DirectionalStage::read(line, period, words.sub(0, DirectionalStage::WORDS), cursor)
}

fn rating(prior: (usize, f64), row: usize, value: f64, period: usize, clock: Clock) -> Option<f64> {
    (clock == Clock::Observations || row - prior.0 == period - 1).then_some((value + prior.1) / 2.0)
}
