use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, NanPolicy, Result, VolasError};

use volas_numeric::scale::ScalePower;

use super::{ScaledState, Wide, adx_next, di_read, dm_values, dx_read, smoothing, wilder_advance, wilder_seed_bar};
use crate::resume::{IndicatorCodec, IndicatorCursor, IndicatorKernel, Words, read_integer, read_optional_row, read_u32, write_integer, write_optional_row};
use crate::resume::activity::{Deferred, RowInput};

/// The requested projection of Wilder's directional activity.
#[derive(Clone, Copy)]
pub enum DirectionalLine {
    PlusMovement,
    MinusMovement,
    PlusIndicator,
    MinusIndicator,
    Dx,
    Adx,
    Adxr,
}

impl DirectionalLine {
    pub(crate) fn movement(self) -> bool {
        matches!(self, Self::PlusMovement | Self::MinusMovement)
    }

    pub(crate) fn tag(self) -> usize {
        match self {
            Self::PlusMovement => 0,
            Self::MinusMovement => 1,
            Self::PlusIndicator => 2,
            Self::MinusIndicator => 3,
            Self::Dx => 4,
            Self::Adx => 5,
            Self::Adxr => 6,
        }
    }

    pub(crate) fn column(
        self, inputs: &[&Column], span: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
    ) -> Result<Column> {
        IndicatorCodec::new(IndicatorKernel::Directional { line: self, period: span }, options)?.column(inputs, 0, budget)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DirectionalStage {
    line: DirectionalLine,
    period: usize,
    seen: usize,
    previous: Option<usize>,
    sums: ScaledState<3>,
    dx: f64,
    adx: f64,
    adx_seen: usize,
    previous_dx: Option<usize>,
    extremes: Option<(usize, [f64; 2])>,
    close: Option<(usize, Deferred)>,
    poisoned: bool,
}

impl DirectionalStage {
    const SUMS: usize = 23;
    pub(crate) const WORDS: usize = Self::SUMS + ScaledState::<3>::WORDS;

    pub(crate) fn new(line: DirectionalLine, period: usize) -> Self {
        Self {
            line, period, seen: 0, previous: None, sums: ScaledState::plain([0.0; 3]),
            dx: 0.0, adx: 0.0, adx_seen: 0, previous_dx: None, extremes: None, close: None, poisoned: false,
        }
    }

    pub(crate) fn advance(
        &mut self, row: usize, input: RowInput<'_>, options: IndicatorOptions,
    ) -> Result<(bool, Option<f64>)> {
        let extremes = input.read([0, 1], options.nan_policy)?;
        let adjacent = |prior: usize| options.window_clock == Clock::Observations || prior.checked_add(1) == Some(row);
        let reads = if let (Some([high, low]), Some((_, [prior_high, prior_low]))) =
            (extremes, self.extremes.filter(|(prior, _)| adjacent(*prior)))
        {
            if self.line.movement() {
                Some([high, prior_high, low, prior_low, 0.0])
            } else if let Some((_, close)) = self.close.filter(|(prior, _)| adjacent(*prior)) {
                let close = close.read(options.nan_policy)?;
                Some([high, prior_high, low, prior_low, close])
            } else {
                None
            }
        } else {
            None
        };
        let mut next = *self;
        let mut rejected = false;
        let result = reads.and_then(|reads| next.advance_math(row, reads, options, &mut rejected));
        if rejected { return Err(VolasError::Value("NaN in the directional index".into())); }
        if extremes.is_some() || options.window_clock == Clock::Positions {
            next.extremes = extremes.map(|extremes| (row, extremes));
        }
        if !self.line.movement() {
            let close = input.deferred(2, options.nan_policy);
            if close.is_some() || options.window_clock == Clock::Positions {
                next.close = close.map(|close| (row, close));
            }
        }
        *self = next;
        Ok((reads.is_some(), result))
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        words.fill(0.0);
        write_integer(self.seen, &mut words[..2]);
        write_optional_row(self.previous, &mut words[2..5]);
        words[5..7].copy_from_slice(&[self.dx, self.adx]);
        write_integer(self.adx_seen, &mut words[7..9]);
        write_optional_row(self.previous_dx, &mut words[9..12]);
        write_optional_row(self.extremes.map(|(row, _)| row), &mut words[12..15]);
        if let Some((_, extremes)) = self.extremes { words[15..17].copy_from_slice(&extremes); }
        write_optional_row(self.close.map(|(row, _)| row), &mut words[17..20]);
        if let Some((_, close)) = self.close { close.write(&mut words[20..22]); }
        words[22] = f64::from(u8::from(self.poisoned));
        self.sums.write_state(&mut words[Self::SUMS..Self::WORDS]);
    }

    pub(crate) fn read(
        line: DirectionalLine, period: usize, words: Words<'_>, cursor: IndicatorCursor,
    ) -> Option<Self> {
        let seen = read_integer(&words.array::<2>(0))?;
        let previous = read_optional_row(&words.array::<3>(2))?;
        let previous_dx = read_optional_row(&words.array::<3>(9))?;
        let extremes_row = read_optional_row(&words.array::<3>(12))?;
        let close_row = read_optional_row(&words.array::<3>(17))?;
        let adx_seen = read_integer(&words.array::<2>(7))?;
        let poisoned = match read_u32(words.get(22))? { 0 => false, 1 => true, _ => return None };
        let close = if let Some(row) = close_row {
            if line.movement() { return None; }
            Some((row, Deferred::restore(words.array::<2>(20))?))
        } else {
            if !words.sub(20, 2).is_zero() { return None; }
            None
        };
        let extremes = extremes_row.map(|row| (row, words.array::<2>(15)));
        if previous != cursor.last_observation || (seen == 0) != previous.is_none()
            || seen > previous.map_or(0, |row| row - cursor.history_start + 1)
            || [previous_dx, extremes_row, close_row].into_iter().flatten().any(|row| !cursor.range().contains(&row))
            || adx_seen > seen || previous_dx.is_some() && adx_seen == 0
            || (extremes.is_none() && !words.sub(15, 2).is_zero())
        {
            return None;
        }
        let sums = ScaledState::from_nonneg_state_in::<false>(&words.array::<{ ScaledState::<3>::WORDS }>(Self::SUMS))?;
        let scale = sums.scale();
        if (scale != ScalePower::LOWERED && !scale.is_decay())
            || (seen == 0 && (poisoned || adx_seen != 0 || !words.sub(Self::SUMS, ScaledState::<3>::WORDS).is_zero()))
        {
            return None;
        }
        Some(Self {
            line, period, seen, previous, sums, dx: words.get(5), adx: words.get(6),
            adx_seen, previous_dx, extremes, close, poisoned,
        })
    }

    fn advance_math(&mut self, row: usize, reads: [f64; 5], options: IndicatorOptions, rejected: &mut bool) -> Option<f64> {
        use DirectionalLine::*;
        let period = self.period;
        self.seen = self.seen.saturating_add(1);
        let seen = self.seen;
        let elapsed = self.previous.replace(row).map_or(1, |last| row - last);
        let movement = matches!(self.line, PlusMovement | MinusMovement);
        let warmup = if movement { wilder_seed_bar(period).expect("positive period") } else { period };
        self.poisoned |= reads.iter().any(|value| value.is_nan());
        let plus_movement = matches!(self.line, PlusMovement);
        let poisoned = self.poisoned;
        let terms = |units: f64| {
            let [high, prior_high, low, prior_low, prior_close] = reads.map(|value| value * units);
            let [mut plus, mut minus] = dm_values::<false>([high, prior_high, low, prior_low]);
            if movement {
                if plus_movement { minus = 0.0; } else { plus = 0.0; }
            }
            let tr = if movement { 0.0 } else { super::super::tr_value([high, low, prior_close]) };
            if poisoned { [f64::NAN; 3] } else { [plus, minus, tr] }
        };
        let seeding = if movement { seen <= warmup } else { seen < warmup };
        if period == 1 { self.sums = ScaledState::plain([0.0; 3]); }
        wilder_advance(&mut self.sums, terms(1.0), terms, |sum, term| {
            if seeding { sum + term }
            else if period > 1 && options.recursive_clock == Clock::Positions && elapsed > 1 {
                let alpha = 1.0 / period as f64;
                let old = (1.0 - alpha).powf(elapsed as f64);
                ((Wide::of(sum) * old + Wide::of(term)) / (old + alpha)).value()
            } else {
                smoothing::wilder_sum(sum, period as f64, term)
            }
        });
        if seen < warmup { return None; }
        match self.line {
            PlusMovement => Some(self.sums.values()[0]),
            MinusMovement => Some(self.sums.values()[1]),
            PlusIndicator => Some(di_read::<0>(self.sums, period, reads[0])),
            MinusIndicator => Some(di_read::<1>(self.sums, period, reads[0])),
            Dx => {
                self.dx = dx_read(self.sums, reads[0]).unwrap_or(self.dx);
                Some(self.dx)
            }
            Adx | Adxr => {
                let dx = dx_read(self.sums, reads[0]);
                if dx.is_some_and(f64::is_nan) {
                    if options.nan_policy == NanPolicy::Raise {
                        *rejected = true;
                        return None;
                    }
                    if options.nan_policy == NanPolicy::Omit { return None; }
                }
                self.adx_seen = self.adx_seen.saturating_add(1);
                let first = period;
                let elapsed = if dx.is_some() {
                    self.previous_dx.replace(row).map_or(1, |last| row - last)
                } else {
                    1
                };
                if self.adx_seen <= first {
                    self.adx += dx.unwrap_or(0.0);
                    if self.adx_seen < first { return None; }
                    self.adx /= period as f64;
                } else if period > 1 && options.recursive_clock == Clock::Positions && elapsed > 1 {
                    let alpha = 1.0 / period as f64;
                    let old = (1.0 - alpha).powf(elapsed as f64);
                    self.adx = (self.adx * old + dx.expect("elapsed DX observation") * alpha) / (old + alpha);
                } else {
                    self.adx = adx_next(self.adx, smoothing::Wilder::new(period), dx);
                }
                Some(self.adx)
            }
        }
    }
}
