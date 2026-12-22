//! Directional Wilder activity and the ADXR output lag.

use volas_core::budget::{try_alloc_exact_vec, MemoryReservation, OwnerDescriptor};
use volas_numeric::state_words::decode_unsigned;

use crate::buf::{drop_vec, HeldVec};
use super::activity::RowInput;
use super::directional::DirectionalStage;
use super::{
    capacity_error, invalid_state, read_integer, write_integer,
    Clock, IndicatorCursor, IndicatorOptions, Result, Words,
};
use crate::raw::indicators::DirectionalLine;

pub(super) struct Direction {
    core: DirectionalStage,
    lag: Option<HeldVec<(usize, f64)>>,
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
    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(lag) = &self.lag {
            lag.collect_owner(out)?;
        }
        Ok(())
    }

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
            lag: None,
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
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let parsed = Self::parse_header(line, period, words, cursor)?;
        let Some((lag_view, count)) = parsed.lag else {
            return Ok(Self {
                core: parsed.core,
                lag: None,
                period: 0,
                scan_lag_bound: 0,
                next: 0,
            });
        };
        let mut lag = try_alloc_exact_vec(count, res, "ADXR lag")?;
        if let Err(err) = Self::walk_lag(lag_view, count, cursor, |row, value| {
            lag.push((row, value));
        }) {
            drop_vec(lag, res);
            return Err(err);
        }
        let lag = HeldVec::try_from_vec_carved(lag, res, "ADXR lag")?;
        Ok(Self {
            core: parsed.core,
            lag: Some(lag),
            period: parsed.capacity,
            scan_lag_bound: parsed.capacity,
            next: 0,
        })
    }

    pub(super) fn advance(
        &mut self,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        res: &mut MemoryReservation,
    ) -> Result<(bool, Option<f64>)> {
        let mut core = self.core;
        let (observed, mut value) = core.advance(absolute, input, options)?;
        if let Some(adx) = value.filter(|_| self.period != 0) {
            if decode_unsigned(absolute as f64) != Some(absolute) {
                return Err(invalid_state());
            }
            let lag = match &mut self.lag {
                Some(lag) => lag,
                None => self.lag.insert(HeldVec::try_alloc(1, res, "ADXR lag")?),
            };
            if lag.len() < self.period {
                if lag.len() == lag.capacity() {
                    let needed = lag.len() + 1;
                    let bound = if self.scan_lag_bound == 0 { self.period } else { self.scan_lag_bound };
                    let capacity = lag
                        .capacity()
                        .saturating_mul(2)
                        .min(bound)
                        .max(needed);
                    lag.try_grow(capacity, res, "ADXR lag")?;
                }
                lag.try_push((absolute, adx), res, "ADXR lag")?;
            } else {
                lag.as_mut_slice()[self.next] = (absolute, adx);
                self.next = (self.next + 1) % self.period;
            }
            value = (lag.len() == self.period)
                .then(|| lag.as_slice()[self.next])
                .and_then(|prior| rating(prior, absolute, adx, self.period, options.window_clock));
        }
        self.core = core;
        Ok((observed, value))
    }

    pub(super) fn word_len(&self) -> usize {
        let count = self.lag.as_ref().map_or(0, HeldVec::len);
        DirectionalStage::WORDS
            + if self.period == 0 {
                0
            } else {
                lag_words(count).expect("admitted rating lag")
            }
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        let (core, lag_words_out) = words.split_at_mut(DirectionalStage::WORDS);
        self.core.write(core);
        let lag = self.lag.as_ref().map_or(&[][..], HeldVec::as_slice);
        let count = lag.len();
        if self.period != 0 {
            write_lag(lag_words_out, count, |i| lag[(self.next + i) % count]);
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
    use volas_core::budget::{MemoryBudget, MemoryReservation};
    use volas_core::VolasError;

    fn with_res<R>(bytes: u128, f: impl FnOnce(&mut MemoryReservation) -> R) -> R {
        let budget = match u64::try_from(bytes) {
            Ok(cap) => MemoryBudget::with_cap_and_quantum(cap, 64),
            Err(_) => MemoryBudget::tracked(),
        };
        let mut res = budget.try_reserve(0, "direction decode test").unwrap();
        f(&mut res)
    }

    fn capture_directional_words(
        line: DirectionalLine,
        period: usize,
        rows: usize,
    ) -> (crate::IndicatorCodec, Vec<f64>) {
        let codec = crate::IndicatorCodec::new(
            IndicatorKernel::Directional { line, period },
            IndicatorOptions::default(),
        )
        .unwrap();
        let words = with_res(64 * 1024, |res| {
            let mut state = codec.start(0, res).unwrap();
            for row in 0..rows {
                let base = 100.0 + row as f64;
                let values = [Some(base + 2.0), Some(base - 1.0), Some(base + 0.5)];
                codec
                    .advance_row(&mut state, row, &values, codec.clock(), res)
                    .unwrap();
            }
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut words).unwrap();
            words
        });
        (codec, words)
    }

    #[test]
    fn directional_decode_rejects_corrupt_core_without_panicking() {
        let (codec, mut words) = capture_directional_words(DirectionalLine::Adx, 3, 8);
        words[super::super::HEADER] = f64::NAN;
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "indicator checkpoint").unwrap();
        let err = codec.restore(&words, &mut res).err();
        assert!(matches!(err, Some(VolasError::Value(_))));
    }

    #[test]
    fn adxr_decode_rejects_corrupt_lag_payloads_without_panicking() {
        let (codec, valid) = capture_directional_words(DirectionalLine::Adxr, 3, 12);
        let lag_start = super::super::HEADER + DirectionalStage::WORDS;
        let count = read_integer(&valid[lag_start..lag_start + COUNT]).unwrap();
        assert!(
            count >= 2,
            "need populated ADXR lag for regression coverage"
        );

        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "indicator checkpoint").unwrap();

        // 1. Invalid rating position word must return Err instead of panicking in .expect.
        let mut bad_pos = valid.clone();
        bad_pos[lag_start + COUNT] = -1.0;
        assert!(matches!(
            codec.restore(&bad_pos, &mut res),
            Err(VolasError::Value(_))
        ));

        // 2. Truncated lag payload (admits_width passes for count=0) must not OOB panic.
        let mut truncated = valid[..lag_start + COUNT].to_vec();
        write_integer(0, &mut truncated[lag_start..lag_start + COUNT]);
        assert!(matches!(
            codec.restore(&truncated, &mut res),
            Err(VolasError::Value(_))
        ));

        // 3. Mismatched lag count header.
        let mut bad_count = valid.clone();
        write_integer(count - 1, &mut bad_count[lag_start..lag_start + COUNT]);
        assert!(matches!(
            codec.restore(&bad_count, &mut res),
            Err(VolasError::Value(_))
        ));

        // 4. Non-monotonic rating positions.
        let mut non_mono = valid.clone();
        non_mono[lag_start + COUNT + 1] = non_mono[lag_start + COUNT];
        assert!(matches!(
            codec.restore(&non_mono, &mut res),
            Err(VolasError::Value(_))
        ));

        // 5. Latest ADX value mismatch.
        let mut bad_latest = valid.clone();
        bad_latest[lag_start + COUNT + 2 * count - 1] += 1.0;
        assert!(matches!(
            codec.restore(&bad_latest, &mut res),
            Err(VolasError::Value(_))
        ));

        // 6. Corrupt validity bitmap word.
        let mut bad_bitmap = valid.clone();
        *bad_bitmap.last_mut().unwrap() = 0.0;
        assert!(matches!(
            codec.restore(&bad_bitmap, &mut res),
            Err(VolasError::Value(_))
        ));

        // Sanity: valid checkpoint still decodes cleanly.
        assert!(codec.restore(&valid, &mut res).is_ok());
    }
}
