//! The observation-window activity for Kaufman's adaptive moving average.

use super::{Numerator, Words, read_integer, read_u32, write_integer};
use volas_numeric::scale::{Magnitude, ScalePower};
use volas_numeric::wide::Wide;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Changes {
    direct: Numerator,
    fitted: Numerator,
    overflow: usize,
}

impl Changes {
    fn update(&mut self, old: f64, new: f64, scale: f64, entering: bool) {
        if !old.is_finite() || !new.is_finite() { return; }
        let sign = if entering { 1.0 } else { -1.0 };
        let delta = (new - old).abs();
        if delta.is_infinite() {
            if entering { self.overflow += 1; } else { self.overflow -= 1; }
        } else {
            self.direct.add_product(sign * delta, 1);
        }
        self.fitted.add_product(sign * (new * scale - old * scale).abs(), 1);
    }

    fn alpha(self, start: f64, newest: f64, scale: f64) -> f64 {
        let direct = if self.overflow == 0 { self.direct.mean([1, 1]) } else { f64::INFINITY };
        let distance = (newest - start).abs();
        let (sum, distance) = if direct.is_finite() && distance.is_finite() {
            (direct, distance)
        } else {
            (self.fitted.mean([1, 1]), (newest * scale - start * scale).abs())
        };
        let efficiency = if sum <= distance { 1.0 } else { distance / sum };
        let slow = 2.0 / 31.0;
        let smoothing = efficiency * (2.0 / 3.0 - slow) + slow;
        smoothing * smoothing
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Kama {
    changes: Changes,
    average: Option<f64>,
    units: ScalePower,
    poisoned: bool,
}

impl Kama {
    pub(super) const WORDS: usize = 4 + ScalePower::WORDS + 2 * Numerator::WORDS;

    pub(super) fn scale(span: usize) -> f64 { volas_numeric::algebra::fit(2usize.saturating_mul(span - 1)) }

    pub(super) fn advance(&mut self, span: usize, remaining: usize, expired: usize, newest: f64,
        elapsed: usize, old: impl Fn(usize) -> f64) {
        let scale = Self::scale(span);
        if expired == 1 {
            self.changes.update(old(0), old(1), scale, false);
        }
        if remaining != 0 {
            let previous = old(expired + remaining - 1);
            self.changes.update(previous, newest, scale, true);
            self.poisoned |= !newest.is_finite();
            if !self.poisoned && remaining + 1 == span {
                let elapsed = if self.average.is_some() { elapsed } else { 1 };
                let previous = self.average.unwrap_or(previous);
                let alpha = self.changes.alpha(old(expired), newest, scale);
                let units = self.units.for_step(Magnitude::of(previous), Magnitude::of(newest));
                let previous = units.convert(previous, self.units);
                let input = units.input(newest);
                let value = if elapsed == 1 {
                    crate::raw::smoothing::ema_blend(previous, input, alpha)
                } else {
                    let old = (1.0 - alpha).powf(elapsed as f64);
                    ((Wide::of(previous) * old + Wide::of(input) * alpha) / (old + alpha)).value()
                };
                self.average = Some(value);
                self.units = units;
            }
        } else {
            self.poisoned = !newest.is_finite();
        }
        if self.poisoned {
            self.average = None;
            self.units = ScalePower::PLAIN;
        }
    }

    pub(super) fn project(self) -> Wide { self.units.to_wide(self.average.unwrap_or(f64::NAN)) }

    pub(super) fn write(self, words: &mut [f64]) {
        words[0] = if self.poisoned { 2.0 } else if self.average.is_some() { 1.0 } else { 0.0 };
        words[1] = self.average.unwrap_or(0.0);
        write_integer(self.changes.overflow, &mut words[2..4]);
        let (units, changes) = words[4..].split_at_mut(ScalePower::WORDS);
        units.copy_from_slice(&self.units.encode());
        let (direct, fitted) = changes.split_at_mut(Numerator::WORDS);
        self.changes.direct.write(direct);
        self.changes.fitted.write(fitted);
    }

    pub(super) fn read(words: Words<'_>) -> Option<Self> {
        let tag = read_u32(words.get(0))?;
        let value = words.get(1);
        let average = match tag {
            0 | 2 if value.to_bits() == 0 => None,
            1 if value.is_finite() => Some(value),
            _ => return None,
        };
        let overflow = read_integer(&words.array::<2>(2))?;
        let units = ScalePower::decode(&words.array::<{ ScalePower::WORDS }>(4))?;
        if (!units.is_decay() && units != ScalePower::LOWERED) || (average.is_none() && !units.is_plain()) {
            return None;
        }
        let offset = 4 + ScalePower::WORDS;
        let direct = Numerator::read(words.sub(offset, Numerator::WORDS))?;
        let fitted = Numerator::read(words.sub(offset + Numerator::WORDS, Numerator::WORDS))?;
        Some(Self { changes: Changes { direct, fitted, overflow }, average, units, poisoned: tag == 2 })
    }

    pub(super) fn inspect(self, span: usize, values: impl Iterator<Item = Option<f64>>) -> bool {
        let mut changes = Changes::default();
        let mut previous = None;
        let mut invalid = false;
        let mut len = 0;
        let scale = Self::scale(span);
        for value in values {
            let Some(value) = value else { return false; };
            if let Some(previous) = previous {
                changes.update(previous, value, scale, true);
            }
            previous = Some(value);
            invalid |= !value.is_finite();
            len += 1;
        }
        changes == self.changes
            && (!invalid || self.poisoned)
            && (!self.poisoned || len > 0)
            && (self.average.is_some() == (len == span && !self.poisoned))
    }
}
