//! Directional Wilder activity and the ADXR output lag.

use volas_numeric::state_words::decode_unsigned;
use crate::ring::{RingLayout, RingNode, RingSeed, RingStep, RingTail};

use super::activity::RowInput;
use super::{
    capacity_error, invalid_state, read_integer, write_integer, AdmittedWorkspace,
    Clock, IndicatorCodec, IndicatorCursor, IndicatorOptions, Result, Words, BINDING, HEADER,
};
use crate::column_kernel::directional::DirectionalStage;
use crate::raw::indicators::DirectionalLine;

pub(super) struct Direction {
    core: DirectionalStage,
    lag: Vec<(usize, f64)>,
    period: usize,
    scan_lag_bound: usize,
    next: usize,
}

const COUNT: usize = 2;

struct ParsedDirection<'a> {
    core: DirectionalStage,
    capacity: usize,
    lag: Option<(Words<'a>, usize)>,
}

impl Direction {
    fn capacity(line: DirectionalLine, period: usize) -> usize {
        if matches!(line, DirectionalLine::Adxr) {
            period
        } else {
            0
        }
    }

    pub(super) fn sizes(
        line: DirectionalLine,
        period: usize,
        rows: usize,
    ) -> Result<(usize, u128)> {
        let count = Self::reachable(line, period, rows);
        let words = if Self::capacity(line, period) == 0 {
            DirectionalStage::WORDS
        } else {
            DirectionalStage::WORDS
                .checked_add(lag_words(count)?)
                .ok_or_else(capacity_error)?
        };
        Ok((words, Self::lag_bytes(count)))
    }

    pub(super) fn admits_width(period: usize, words: usize) -> bool {
        let Some(payload) = words.checked_sub(DirectionalStage::WORDS + COUNT) else {
            return false;
        };
        let count = (payload as u128 * 32 / 65) as usize;
        count <= period && lag_words(count).ok() == Some(payload + COUNT)
    }

    fn reachable(line: DirectionalLine, period: usize, rows: usize) -> usize {
        // One initial bar, then one period of Wilder observations and the
        // ADX seed. The first lag value is written on physical row 2 * period.
        rows.saturating_sub(period.saturating_mul(2).saturating_sub(1))
            .min(Self::capacity(line, period))
    }

    fn lag_bytes(count: usize) -> u128 {
        count as u128 * size_of::<(usize, f64)>() as u128
    }

    pub(super) fn new(line: DirectionalLine, period: usize, rows: usize) -> Self {
        Self {
            core: DirectionalStage::new(line, period),
            lag: Vec::new(),
            period: Self::capacity(line, period),
            scan_lag_bound: Self::reachable(line, period, rows),
            next: 0,
        }
    }

    fn parse_header<'a>(
        line: DirectionalLine,
        period: usize,
        words: Words<'a>,
        cursor: IndicatorCursor,
    ) -> Result<ParsedDirection<'a>> {
        if words.len < DirectionalStage::WORDS {
            return Err(invalid_state());
        }
        let core = read_core(line, period, words, cursor).ok_or_else(invalid_state)?;
        let capacity = Self::capacity(line, period);
        if capacity == 0 {
            if words.len != DirectionalStage::WORDS {
                return Err(invalid_state());
            }
            return Ok(ParsedDirection { core, capacity: 0, lag: None });
        }
        let (count, latest) = core.rating_endpoint();
        if count > Self::reachable(line, period, cursor.range().len()) {
            return Err(invalid_state());
        }
        let lag_view = words.sub(DirectionalStage::WORDS, words.len - DirectionalStage::WORDS);
        let used = lag_words(count)?;
        if lag_view.len < used
            || !Self::admits_width(period, words.len)
            || read_integer(&lag_view.array::<COUNT>(0)) != Some(count)
        {
            return Err(invalid_state());
        }
        if count != 0 && lag_view.get(COUNT + 2 * count - 1).to_bits() != latest.to_bits() {
            return Err(invalid_state());
        }
        if !(0..count.div_ceil(32)).all(|i| {
            lag_view.get(COUNT + 2 * count + i).to_bits() == full_bitmap(count - i * 32).to_bits()
        }) {
            return Err(invalid_state());
        }
        if !lag_view.sub(used, lag_view.len - used).is_zero() {
            return Err(invalid_state());
        }
        Ok(ParsedDirection { core, capacity, lag: Some((lag_view, count)) })
    }

    fn walk_lag(
        lag_view: Words<'_>,
        count: usize,
        cursor: IndicatorCursor,
        mut on_entry: impl FnMut(usize, f64),
    ) -> Result<()> {
        let mut prior = None;
        for i in 0..count {
            let row = decode_unsigned(lag_view.get(COUNT + i)).ok_or_else(invalid_state)?;
            if !cursor.range().contains(&row)
                || prior.is_some_and(|previous| row <= previous)
                || cursor.last_observation.is_none_or(|last| row > last)
            {
                return Err(invalid_state());
            }
            prior = Some(row);
            on_entry(row, lag_view.get(COUNT + count + i));
        }
        Ok(())
    }

    pub(super) fn decode(
        line: DirectionalLine,
        period: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let parsed = Self::parse_header(line, period, words, cursor)?;
        let Some((lag_view, count)) = parsed.lag else {
            return Ok(Self {
                core: parsed.core,
                lag: Vec::new(),
                period: 0,
                scan_lag_bound: 0,
                next: 0,
            });
        };
        let mut lag = workspace.alloc_vec(count, 0)?;
        Self::walk_lag(lag_view, count, cursor, |row, value| lag.push((row, value)))?;
        Ok(Self {
            core: parsed.core,
            lag,
            period: parsed.capacity,
            scan_lag_bound: 0,
            next: 0,
        })
    }

    pub(super) fn advance(
        &mut self,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        workspace.check(1, Self::lag_bytes(self.lag.capacity()))?;
        let mut core = self.core;
        let (observed, mut value) = core.advance(absolute, input, options)?;
        if let Some(adx) = value.filter(|_| self.period != 0) {
            if decode_unsigned(absolute as f64) != Some(absolute) {
                return Err(invalid_state());
            }
            if self.lag.len() < self.period {
                if self.lag.len() == self.lag.capacity() {
                    let needed = self.lag.len() + 1;
                    let admitted =
                        workspace.remaining_for(1, 0)? / Self::lag_bytes(1);
                    let admitted = usize::try_from(admitted).unwrap_or(usize::MAX);
                    let capacity = self
                        .lag
                        .capacity()
                        .saturating_mul(2)
                        .min(self.scan_lag_bound)
                        .min(admitted)
                        .max(needed);
                    let additional = capacity - self.lag.len();
                    workspace.reserve(&mut self.lag, additional, 0)?;
                }
                self.lag.push((absolute, adx));
            } else {
                self.lag[self.next] = (absolute, adx);
                self.next = (self.next + 1) % self.period;
            }
            value = (self.lag.len() == self.period)
                .then(|| self.lag[self.next])
                .and_then(|prior| rating(prior, absolute, adx, self.period, options.window_clock));
        }
        self.core = core;
        Ok((observed, value))
    }

    pub(super) fn word_len(&self) -> usize {
        DirectionalStage::WORDS
            + if self.period == 0 {
                0
            } else {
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
        line: DirectionalLine,
        period: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> bool {
        let Ok(parsed) = Self::parse_header(line, period, words, cursor) else {
            return false;
        };
        let Some((lag_view, count)) = parsed.lag else {
            return true;
        };
        Self::walk_lag(lag_view, count, cursor, |_, _| {}).is_ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance_words(
        line: DirectionalLine,
        period: usize,
        cursor: IndicatorCursor,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        current: Words<'_>,
        next: &mut [f64],
        workspace: &AdmittedWorkspace,
    ) -> Result<(bool, Option<f64>)> {
        let mut core = read_core(line, period, current, cursor).ok_or_else(invalid_state)?;
        let result = core.advance(absolute, input, options)?;
        workspace.check(1, 0)?;
        core.write(next);
        Ok(result)
    }

    pub(super) fn rating_layouts(period: usize, rows: usize) -> [RingLayout; 2] {
        [
            RingLayout {
                reach: 0,
                slots: 0,
                kernel_words: HEADER + DirectionalStage::WORDS,
            },
            RingLayout {
                reach: Self::reachable(DirectionalLine::Adxr, period, rows),
                slots: 1,
                kernel_words: 0,
            },
        ]
    }

    pub(super) fn seed_rating<'a>(words: &'a [f64], out: &mut [RingSeed<'a>]) -> Result<()> {
        let (kernel, lag) = words.split_at(HEADER + DirectionalStage::WORDS);
        let count = read_integer(&lag[..COUNT]).ok_or_else(invalid_state)?;
        let used = lag_words(count)?;
        if lag.len() < used {
            return Err(invalid_state());
        }
        let mut tails = [None; 8];
        tails[0] = Some(RingTail::from_snapshot(
            &lag[COUNT + count..COUNT + 2 * count],
            &lag[COUNT + 2 * count..used],
        )?);
        out[0] = RingSeed {
            kernel,
            ..RingSeed::default()
        };
        out[1] = RingSeed {
            tails,
            positions: &lag[COUNT..COUNT + count],
            ..RingSeed::default()
        };
        Ok(())
    }

    pub(super) fn snapshot_rating(
        core: RingNode<'_>,
        lag: RingNode<'_>,
        period: usize,
        words: &mut [f64],
    ) -> Result<()> {
        let [core_layout, lag_layout] = Self::rating_layouts(period, usize::MAX);
        if core.layout != core_layout
            || lag.layout.slots != lag_layout.slots
            || lag.layout.kernel_words != lag_layout.kernel_words
            || lag.layout.reach > lag_layout.reach
            || core.kernel.len() != core_layout.kernel_words
            || core.count != 0
            || lag.positions.len() != lag.count
            || lag.count > lag.layout.reach
        {
            return Err(invalid_state());
        }
        let Some(payload_len) = words.len().checked_sub(core.kernel.len()) else {
            return Err(invalid_state());
        };
        let min_payload = lag_words(lag.count)?;
        if payload_len < min_payload
            || !Self::admits_width(period, DirectionalStage::WORDS + payload_len)
        {
            return Err(invalid_state());
        }
        let values = lag.tails[0].ok_or_else(invalid_state)?;
        if (0..lag.count)
            .any(|i| values.get(i).flatten().is_none() || decode_unsigned(lag.positions[i]).is_none())
        {
            return Err(invalid_state());
        }
        let (kernel, payload) = words.split_at_mut(core.kernel.len());
        kernel.copy_from_slice(core.kernel);
        write_lag(payload, lag.count, |i| {
            (
                lag.positions[i] as usize,
                values.get(i).flatten().expect("validated rating value"),
            )
        });
        Ok(())
    }

    pub(super) fn advance_rating(
        codec: &IndicatorCodec,
        ring: &mut RingStep<'_>,
        index: usize,
        period: usize,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<Option<f64>> {
        let tail = index.checked_add(1).ok_or_else(invalid_state)?;
        let [layout, _] = Self::rating_layouts(period, usize::MAX);
        if ring.kernel_len(index) != Some(layout.kernel_words) || ring.kernel_len(tail) != Some(0) {
            return Err(invalid_state());
        }
        ring.hold_row(index)?;
        let core = ring.operands(index).ok_or_else(invalid_state)?;
        let (header, current) = core.prev_kernel.split_at(HEADER);
        if header[..BINDING]
            .iter()
            .zip(codec.binding)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(invalid_state());
        }
        let cursor = IndicatorCursor::read(&header[BINDING..]).ok_or_else(invalid_state)?;
        cursor.candidate(absolute, false)?;
        let at = |i| current[i];
        let mut stage = read_core(
            DirectionalLine::Adxr,
            period,
            Words {
                at: &at,
                start: 0,
                len: current.len(),
            },
            cursor,
        )
        .ok_or_else(invalid_state)?;
        let (observed, value) = stage.advance(absolute, input, options)?;
        cursor
            .candidate(absolute, observed)?
            .write(&mut core.next_kernel[BINDING..HEADER]);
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
            ring.tail_value(tail, 0, back)
                .flatten()
                .and_then(|value| rating((row, value), absolute, adx, period, options.window_clock))
        }))
    }
}

fn lag_words(period: usize) -> Result<usize> {
    period
        .checked_mul(2)
        .and_then(|words| words.checked_add(COUNT + period.div_ceil(32)))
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
    let bitmap_words = count.div_ceil(32);
    for (i, word) in words[COUNT + 2 * count..COUNT + 2 * count + bitmap_words]
        .iter_mut()
        .enumerate()
    {
        *word = full_bitmap(count.saturating_sub(i * 32));
    }
}

fn read_core(
    line: DirectionalLine,
    period: usize,
    words: Words<'_>,
    cursor: IndicatorCursor,
) -> Option<DirectionalStage> {
    DirectionalStage::read(line, period, words.sub(0, DirectionalStage::WORDS), cursor)
}

fn rating(prior: (usize, f64), row: usize, value: f64, period: usize, clock: Clock) -> Option<f64> {
    (clock == Clock::Observations || row - prior.0 == period - 1).then_some((value + prior.1) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resume::IndicatorKernel;
    use volas_core::{MaterializationPlan, MemoryBudget, VolasError};

    fn make_workspace(bytes: u128) -> AdmittedWorkspace {
        let mut plan = MaterializationPlan::new("direction decode test", 16);
        let slot = plan.push_workspace(0, bytes);
        let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();
        workspace
    }

    fn capture_directional_words(
        line: DirectionalLine,
        period: usize,
        rows: usize,
    ) -> (IndicatorCodec, Vec<f64>) {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Directional { line, period },
            IndicatorOptions::default(),
        )
        .unwrap();
        let workspace = make_workspace(64 * 1024);
        let mut state = codec.start(0, &workspace).unwrap();
        for row in 0..rows {
            let base = 100.0 + row as f64;
            let values = [Some(base + 2.0), Some(base - 1.0), Some(base + 0.5)];
            codec
                .advance_row(&mut state, row, &values, codec.clock(), &workspace)
                .unwrap();
        }
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        (codec, words)
    }

    #[test]
    fn directional_decode_rejects_corrupt_core_without_panicking() {
        let (codec, mut words) = capture_directional_words(DirectionalLine::Adx, 3, 8);
        words[HEADER] = f64::NAN;
        let budget = MemoryBudget::host_default();
        let err = codec.restore(&words, &budget.workspace("indicator checkpoint")).err();
        assert!(matches!(err, Some(VolasError::Value(_))));
    }

    #[test]
    fn adxr_decode_rejects_corrupt_lag_payloads_without_panicking() {
        let (codec, valid) = capture_directional_words(DirectionalLine::Adxr, 3, 12);
        let lag_start = HEADER + DirectionalStage::WORDS;
        let count = read_integer(&valid[lag_start..lag_start + COUNT]).unwrap();
        assert!(
            count >= 2,
            "need populated ADXR lag for regression coverage"
        );

        // 1. Invalid rating position word must return Err instead of panicking in .expect.
        let mut bad_pos = valid.clone();
        bad_pos[lag_start + COUNT] = -1.0;
        let budget = MemoryBudget::host_default();
        assert!(matches!(
            codec.restore(&bad_pos, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // 2. Truncated lag payload (admits_width passes for count=0) must not OOB panic.
        let mut truncated = valid[..lag_start + COUNT].to_vec();
        write_integer(0, &mut truncated[lag_start..lag_start + COUNT]);
        assert!(matches!(
            codec.restore(&truncated, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // 3. Mismatched lag count header.
        let mut bad_count = valid.clone();
        write_integer(count - 1, &mut bad_count[lag_start..lag_start + COUNT]);
        assert!(matches!(
            codec.restore(&bad_count, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // 4. Non-monotonic rating positions.
        let mut non_mono = valid.clone();
        non_mono[lag_start + COUNT + 1] = non_mono[lag_start + COUNT];
        assert!(matches!(
            codec.restore(&non_mono, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // 5. Latest ADX value mismatch.
        let mut bad_latest = valid.clone();
        bad_latest[lag_start + COUNT + 2 * count - 1] += 1.0;
        assert!(matches!(
            codec.restore(&bad_latest, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // 6. Corrupt validity bitmap word.
        let mut bad_bitmap = valid.clone();
        *bad_bitmap.last_mut().unwrap() = 0.0;
        assert!(matches!(
            codec.restore(&bad_bitmap, &budget.workspace("indicator checkpoint")),
            Err(VolasError::Value(_))
        ));

        // Sanity: valid checkpoint still decodes cleanly.
        assert!(codec.restore(&valid, &budget.workspace("indicator checkpoint")).is_ok());
    }
}
