//! Directional Wilder activity and the ADXR output lag.

use super::activity::RowInput;
use super::{
    AdmittedWorkspace, Clock, IndicatorCursor, IndicatorOptions, Result, Words, capacity_error,
    read_integer, write_integer,
};
use crate::raw::indicators::{DirectionalLine, DirectionalStage};

pub(super) struct Direction {
    core: DirectionalStage,
    lag: Vec<[f64; 3]>,
    count: usize,
    next: usize,
}

const RATING_HEADER: usize = 4;

impl Direction {
    fn capacity(line: DirectionalLine, period: usize) -> usize {
        if matches!(line, DirectionalLine::Adxr) {
            period
        } else {
            0
        }
    }

    pub(super) fn sizes(line: DirectionalLine, period: usize) -> Result<(usize, u128)> {
        let lag = Self::capacity(line, period);
        let words = if lag == 0 {
            DirectionalStage::WORDS
        } else {
            lag.checked_mul(3)
                .and_then(|n| n.checked_add(DirectionalStage::WORDS + RATING_HEADER))
                .ok_or_else(capacity_error)?
        };
        Ok((words, lag as u128 * size_of::<[f64; 3]>() as u128))
    }

    pub(super) fn new(
        line: DirectionalLine,
        period: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let capacity = Self::capacity(line, period);
        let mut lag = workspace.alloc_vec(capacity, 0)?;
        lag.resize(capacity, [0.0; 3]);
        Ok(Self {
            core: DirectionalStage::new(line, period),
            lag,
            count: 0,
            next: 0,
        })
    }

    pub(super) fn advance(
        &mut self,
        absolute: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let (observed, mut value) = self.core.advance(absolute, input, options)?;
        if let Some(adx) = value.filter(|_| !self.lag.is_empty()) {
            let first = (self.next + 1) % self.lag.len();
            self.count = self.count.saturating_add(1).min(self.lag.len());
            let entry = lag_entry(absolute, adx);
            let prior = if first == self.next {
                entry
            } else {
                self.lag[first]
            };
            self.lag[self.next] = entry;
            self.next = first;
            value = rating(
                prior,
                absolute,
                adx,
                self.count,
                self.lag.len(),
                options.window_clock,
            );
        }
        Ok((observed, value))
    }

    pub(super) fn write(&self, words: &mut [f64]) {
        let (core, lag) = words.split_at_mut(DirectionalStage::WORDS);
        self.core.write(core);
        if lag.is_empty() {
            return;
        }
        write_integer(self.count, &mut lag[..2]);
        write_integer(self.next, &mut lag[2..4]);
        for (entry, words) in self
            .lag
            .iter()
            .zip(lag[RATING_HEADER..].chunks_exact_mut(3))
        {
            words.copy_from_slice(entry);
        }
    }

    pub(super) fn inspect(
        line: DirectionalLine,
        period: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> bool {
        if DirectionalStage::read(line, period, words.sub(0, DirectionalStage::WORDS), cursor)
            .is_none()
        {
            return false;
        }
        let capacity = Self::capacity(line, period);
        if capacity == 0 {
            return true;
        }
        let lag = words.sub(DirectionalStage::WORDS, words.len - DirectionalStage::WORDS);
        let Some((count, next)) = lag_indices(lag) else {
            return false;
        };
        if count > capacity || next >= capacity || (count < capacity && next != count) {
            return false;
        }
        let mut prior = None;
        for i in 0..count {
            let slot = if count == capacity {
                (i + next) % capacity
            } else {
                i
            };
            let Some(row) = read_integer(&lag.array::<2>(RATING_HEADER + slot * 3)) else {
                return false;
            };
            if !cursor.range().contains(&row)
                || prior.is_some_and(|previous| row <= previous)
                || cursor.last_observation.is_none_or(|last| row > last)
            {
                return false;
            }
            prior = Some(row);
        }
        lag.sub(RATING_HEADER + count * 3, (capacity - count) * 3)
            .is_zero()
    }

    pub(super) fn read(
        &mut self,
        line: DirectionalLine,
        period: usize,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) {
        self.core =
            DirectionalStage::read(line, period, words.sub(0, DirectionalStage::WORDS), cursor)
                .expect("validated directional activity");
        if self.lag.is_empty() {
            return;
        }
        let lag = words.sub(DirectionalStage::WORDS, words.len - DirectionalStage::WORDS);
        (self.count, self.next) = lag_indices(lag).expect("validated rating lag");
        for (i, slot) in self.lag.iter_mut().enumerate() {
            *slot = lag.array(RATING_HEADER + i * 3);
        }
    }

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
        let mut core = DirectionalStage::read(
            line,
            period,
            current.sub(0, DirectionalStage::WORDS),
            cursor,
        )
        .expect("validated directional activity");
        let (observed, mut value) = core.advance(absolute, input, options)?;
        workspace.check(1, 0)?;
        current.copy(next);
        core.write(&mut next[..DirectionalStage::WORDS]);
        if let Some(adx) = value.filter(|_| matches!(line, DirectionalLine::Adxr)) {
            let lag = current.sub(
                DirectionalStage::WORDS,
                current.len - DirectionalStage::WORDS,
            );
            let (count, slot) = lag_indices(lag).expect("validated rating lag");
            let count = count.saturating_add(1).min(period);
            let first = (slot + 1) % period;
            let lag = &mut next[DirectionalStage::WORDS..];
            write_integer(count, &mut lag[..2]);
            write_integer(first, &mut lag[2..4]);
            let offset = RATING_HEADER + slot * 3;
            lag[offset..offset + 3].copy_from_slice(&lag_entry(absolute, adx));
            let offset = RATING_HEADER + first * 3;
            let prior = lag[offset..offset + 3]
                .try_into()
                .expect("rating lag entry");
            value = rating(prior, absolute, adx, count, period, options.window_clock);
        }
        Ok((observed, value))
    }
}

fn lag_indices(words: Words<'_>) -> Option<(usize, usize)> {
    Some((
        read_integer(&words.array::<2>(0))?,
        read_integer(&words.array::<2>(2))?,
    ))
}

fn lag_entry(row: usize, value: f64) -> [f64; 3] {
    let mut entry = [0.0, 0.0, value];
    write_integer(row, &mut entry[..2]);
    entry
}

fn rating(
    prior: [f64; 3],
    row: usize,
    value: f64,
    count: usize,
    period: usize,
    clock: Clock,
) -> Option<f64> {
    if count != period {
        return None;
    }
    let prior_row = read_integer(&prior[..2]).expect("rating lag position");
    (clock == Clock::Observations || row - prior_row == period - 1)
        .then_some((value + prior[2]) / 2.0)
}
