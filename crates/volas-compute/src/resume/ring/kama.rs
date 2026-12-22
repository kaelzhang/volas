//! The observation-window activity for Kaufman's adaptive moving average.

use super::{
    ExactMath, Numerator, Sample, Window, WindowKind, WindowSpec, Words, capacity_error,
    invalid_state, read_integer, read_u32, write_integer,
};
use crate::raw::indicators::{
    kama_sc, kama_sc_for, kama_sc_wide_values, kama_step_scaled, kama_step_wide,
};
use crate::resume::pipeline::Projection;
use volas_core::budget::MemoryReservation;
use volas_core::Result;
use volas_numeric::scale::ScalePower;
use volas_numeric::state_words::decode_unsigned;
use volas_numeric::wide::Wide;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Changes {
    direct: Numerator,
    fitted: Numerator,
    overflow: usize,
    inf_edges: usize,
    nan_edges: usize,
}

impl Changes {
    fn update_nonfinite(&mut self, old: f64, new: f64, entering: bool) {
        let count = if (new - old).abs().is_nan() { &mut self.nan_edges } else { &mut self.inf_edges };
        if entering { *count += 1; } else { *count -= 1; }
    }

    fn update(&mut self, old: f64, new: f64, scale: f64, entering: bool) {
        if !old.is_finite() || !new.is_finite() {
            self.update_nonfinite(old, new, entering);
            return;
        }
        let sign = if entering { 1.0 } else { -1.0 };
        let delta = (new - old).abs();
        if delta.is_infinite() {
            if entering { self.overflow += 1; } else { self.overflow -= 1; }
        } else {
            self.direct.add_product(sign * delta, 1);
        }
        self.fitted.add_product(sign * (new * scale - old * scale).abs(), 1);
    }

    /// Remove the expiring edge before adding the newest edge. Price and
    /// wider signal inputs supply the same two edges in their native units.
    fn slide<T: Copy>(
        &mut self, remaining: usize, expired: usize, newest: T, old: &impl Fn(usize) -> T,
        update: impl Fn(&mut Self, T, T, bool),
    ) -> Option<T> {
        if expired == 1 { update(self, old(0), old(1), false); }
        if remaining == 0 { return None; }
        let previous = old(expired + remaining - 1);
        update(self, previous, newest, true);
        Some(previous)
    }

    fn alpha(self, start: f64, newest: f64, scale: f64) -> f64 {
        if self.nan_edges != 0 { return f64::NAN; }
        if self.inf_edges != 0 { return kama_sc(newest - start, f64::INFINITY); }
        let direct = if self.overflow == 0 { self.direct.mean([1, 1]) } else { f64::INFINITY };
        kama_sc_for::<false>(newest, start, direct, || {
            kama_sc(newest * scale - start * scale, self.fitted.mean([1, 1]))
        })
    }
}

fn difference(new: Wide, old: Wide) -> Wide {
    let rounded = new.value() - old.value();
    if rounded.is_finite() { Wide::of(rounded) } else { new.combine(old, |a, b| a - b) }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Kama {
    changes: Changes,
    average: Option<f64>,
    units: ScalePower,
    poisoned: bool,
    extended: Option<Wide>,
}

impl Kama {
    pub(super) const WORDS: usize = 8 + ScalePower::WORDS + 2 * Numerator::WORDS + 3;

    pub(super) fn scale(span: usize) -> f64 { volas_numeric::algebra::fit(2usize.saturating_mul(span - 1)) }

    pub(super) fn advance(&mut self, span: usize, remaining: usize, expired: usize, newest: f64,
        elapsed: usize, old: impl Fn(usize) -> f64) {
        let scale = Self::scale(span);
        let previous = self.changes.slide(remaining, expired, newest, &old, |changes, a, b, entering| {
            changes.update(a, b, scale, entering);
        });
        if let Some(previous) = previous {
            self.poisoned |= newest.is_nan();
            if !self.poisoned && remaining + 1 == span {
                let elapsed = if self.average.is_some() { elapsed } else { 1 };
                let previous = self.average.unwrap_or(previous);
                let alpha = self.changes.alpha(old(expired), newest, scale);
                let (value, units) = kama_step_scaled(previous, self.units, newest, alpha, elapsed);
                if value.is_nan() {
                    self.poisoned = true;
                } else {
                    self.average = Some(value);
                    self.units = if value.is_finite() { units } else { ScalePower::PLAIN };
                }
            }
        } else {
            self.poisoned = newest.is_nan();
        }
        if self.poisoned {
            self.average = None;
            self.units = ScalePower::PLAIN;
        }
    }

    pub(super) fn project(self) -> Wide { self.units.to_wide(self.average.unwrap_or(f64::NAN)) }

    pub(super) fn advance_signal(&mut self, span: usize, remaining: usize, expired: usize, newest: [Wide; 2],
        elapsed: usize, old: impl Fn(usize) -> [Wide; 2]) {
        let update = |changes: &mut Changes, old: [Wide; 2], new: [Wide; 2], entering: bool| {
            if new[0].is_finite() && old[0].is_finite() {
                let sign = if entering { 1.0 } else { -1.0 };
                changes.direct.add_wide_product(difference(new[0], old[0]).abs() * sign, 1);
            } else {
                changes.update_nonfinite(old[0].value(), new[0].value(), entering);
            }
        };
        self.poisoned |= newest[0].is_nan();
        if let Some(previous) = self.changes.slide(remaining, expired, newest, &old, update) {
            if !self.poisoned && remaining + 1 == span {
                let start = old(expired)[0];
                let alpha = if self.changes.nan_edges != 0 {
                    f64::NAN
                } else if self.changes.inf_edges != 0 {
                    kama_sc(newest[0].value() - start.value(), f64::INFINITY)
                } else {
                    let volatility = self.changes.direct.mean([1, 1]);
                    kama_sc_for::<false>(newest[0].value(), start.value(), volatility, || {
                        kama_sc_wide_values(
                            difference(newest[0], start).abs(),
                            crate::raw::indicators::wide_window_sum(self.changes.direct),
                        )
                    })
                };
                let prior = self.extended.unwrap_or(previous[0]);
                let (_, next, units) = kama_step_wide(
                    prior.at(-self.units.exponent()),
                    prior.value().is_finite(),
                    self.units,
                    |scale| prior.at(-scale.exponent()),
                    newest[0],
                    alpha,
                    if self.extended.is_some() { elapsed } else { 1 },
                );
                if next.is_nan() {
                    self.poisoned = true;
                } else {
                    self.units = if next.is_finite() { units } else { ScalePower::PLAIN };
                    self.extended = Some(next);
                }
            }
        }
        if self.poisoned {
            self.extended = None;
            self.units = ScalePower::PLAIN;
        }
    }

    pub(super) fn project_signal(self) -> Projection {
        let Some(wide) = self.extended else { return Projection::value(f64::NAN); };
        Projection::wide(wide.value(), wide)
    }

    pub(super) fn write(self, words: &mut [f64]) {
        words[0] = if self.poisoned { 2.0 } else if self.extended.is_some() { 3.0 } else if self.average.is_some() { 1.0 } else { 0.0 };
        words[1] = self.average.unwrap_or(0.0);
        write_integer(self.changes.overflow, &mut words[2..4]);
        write_integer(self.changes.inf_edges, &mut words[4..6]);
        write_integer(self.changes.nan_edges, &mut words[6..8]);
        let (units, changes) = words[8..].split_at_mut(ScalePower::WORDS);
        units.copy_from_slice(&self.units.encode());
        let (direct, rest) = changes.split_at_mut(Numerator::WORDS);
        let (fitted, extended) = rest.split_at_mut(Numerator::WORDS);
        self.changes.direct.write(direct);
        self.changes.fitted.write(fitted);
        extended.fill(0.0);
        if let Some(value) = self.extended {
            extended.copy_from_slice(&value.state_words());
        }
    }

    pub(super) fn read(words: Words<'_>) -> Option<Self> {
        let tag = read_u32(words.get(0))?;
        let value = words.get(1);
        let average = match tag {
            0 | 2 | 3 if value.to_bits() == 0 => None,
            1 if !value.is_nan() => Some(value),
            _ => return None,
        };
        let overflow = read_integer(&words.array::<2>(2))?;
        let inf_edges = read_integer(&words.array::<2>(4))?;
        let nan_edges = read_integer(&words.array::<2>(6))?;
        let units = ScalePower::decode(&words.array::<{ ScalePower::WORDS }>(8))?;
        if (!units.is_decay() && units != ScalePower::LOWERED)
            || (average.is_none() && tag != 3 && !units.is_plain())
            || (average.is_some_and(|v| !v.is_finite()) && !units.is_plain())
        {
            return None;
        }
        let offset = 8 + ScalePower::WORDS;
        let direct = Numerator::read(words.sub(offset, Numerator::WORDS))?;
        let fitted = Numerator::read(words.sub(offset + Numerator::WORDS, Numerator::WORDS))?;
        let rest = words.sub(offset + 2 * Numerator::WORDS, 3);
        let extended = if tag == 3 {
            let value = Wide::from_state_words(rest.array(0))?;
            if value.is_nan()
                || (!value.is_finite() && !units.is_plain())
                || (value.is_finite() && !value.at(-units.exponent()).is_finite())
            {
                return None;
            }
            Some(value)
        } else {
            if !rest.is_zero() { return None; }
            None
        };
        Some(Self {
            changes: Changes { direct, fitted, overflow, inf_edges, nan_edges },
            average,
            units,
            poisoned: tag == 2,
            extended,
        })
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
            invalid |= value.is_nan();
            len += 1;
        }
        changes == self.changes
            && (!invalid || self.poisoned)
            && (!self.poisoned || len > 0)
            && (self.average.is_some() == (len == span && !self.poisoned))
            && self.extended.is_none()
    }

    pub(super) fn inspect_signal(self, span: usize, values: impl Iterator<Item = Option<[Wide; 2]>>) -> bool {
        let mut changes = Changes::default();
        let mut prior: Option<[Wide; 2]> = None;
        let mut invalid = false;
        let mut len = 0;
        for value in values {
            let Some(value) = value else { return false; };
            if !value[1].is_zero() { return false; }
            if let Some(old) = prior {
                if old[0].is_finite() && value[0].is_finite() {
                    changes.direct.add_wide_product(difference(value[0], old[0]).abs(), 1);
                } else {
                    changes.update_nonfinite(old[0].value(), value[0].value(), true);
                }
            }
            prior = Some(value);
            invalid |= value[0].is_nan();
            len += 1;
        }
        changes == self.changes
            && self.average.is_none()
            && (!invalid || self.poisoned)
            && (!self.poisoned || len > 0)
            && (self.extended.is_some() == (len == span && !self.poisoned))
    }
}

impl Window {
    /// Build a `WindowKind::Kama` checkpoint window directly from a dense `kama`
    /// scalar and the trailing `total_observed.min(period + 1)` finite prices
    /// starting at absolute row `first_row`, admitting all buffers under `res` (AR7).
    pub(in crate::resume) fn seed_kama_window(
        period: usize,
        first_row: usize,
        total_observed: usize,
        prices: &[f64],
        kama: Option<f64>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let span = period.checked_add(1).ok_or_else(capacity_error)?;
        if period == 0 || prices.len() != total_observed.min(span) {
            return Err(invalid_state());
        }
        if !prices.is_empty() {
            let last_row = first_row
                .checked_add(prices.len() - 1)
                .ok_or_else(invalid_state)?;
            if decode_unsigned(last_row as f64) != Some(last_row) {
                return Err(invalid_state());
            }
        }
        let spec = WindowSpec::new(span, 1, WindowKind::Kama).for_prefix(total_observed);
        let mut window = Self::new(spec, None, res)?;
        let scale = Kama::scale(span);
        let mut changes = Changes::default();
        let mut poisoned = false;
        let mut flat = 0usize;
        let mut prev_sample: Option<Sample> = None;
        for (offset, &price) in prices.iter().enumerate() {
            if offset > 0 {
                changes.update(prices[offset - 1], price, scale, true);
            }
            poisoned |= price.is_nan();
            let sample = Sample::new(first_row + offset, &[Some(price)]);
            window.rows.push(sample);
            window.math.account(sample, spec, true);
            flat = if prev_sample.is_some_and(|prior| spec.same(prior, sample)) {
                flat + 1
            } else {
                1
            };
            prev_sample = Some(sample);
        }
        window.math.len = prices.len();
        window.math.seen = total_observed;
        window.math.flat = flat;
        let average = if !poisoned && prices.len() == span {
            match kama {
                Some(value) if !value.is_nan() => Some(value),
                _ => {
                    poisoned = true;
                    None
                }
            }
        } else {
            None
        };
        window.math.exact = ExactMath::Kama(Kama {
            changes,
            average,
            units: ScalePower::PLAIN,
            poisoned,
            extended: None,
        });
        Ok(window)
    }
}
