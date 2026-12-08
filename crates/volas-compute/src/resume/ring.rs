//! The typed finite state and its borrowed-ring projection.

use std::collections::VecDeque;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Clock, Reduction, Result};
use volas_numeric::exact::{Csum, comoment, shifted_terms, spread, square_terms};
use volas_numeric::wide::Wide;

use super::{
    IndicatorCursor, Words, capacity_error,
    invalid_state, read_integer, read_position, read_u32, write_integer,
};
use crate::missing::WindowClass as Class;
use crate::raw::indicators::{BollLine, FiniteComposition, PowerSums};

use super::exact_average::Numerator;

mod codec;
mod extrema;
mod kama;
use kama::Kama;
pub use codec::write_ring_state;

const COUNTS: usize = 14;
const SUMS: usize = 8;
const SUMMARY: usize = COUNTS + 3 * SUMS;

pub(super) fn bank_sizes(first: usize, last: usize, kind: usize) -> Result<(u128, u128)> {
    let count = (last - first + 1) as u128;
    let identity = u128::from(first == 1);
    let (first_span, last_span, extra) = if kind == 6 {
        if last == 1 { return bank_sizes(1, 1, 0); }
        let last_span = last.checked_add(1).ok_or_else(capacity_error)?;
        (first.max(2) + 1, last_span, Kama::WORDS)
    } else {
        (first.max(2), last, numerators(kind) * Numerator::WORDS)
    };
    let windows = count - identity;
    let spans = windows.checked_mul(first_span as u128 + last_span as u128)
        .ok_or_else(capacity_error)? / 2 + identity;
    let bitmap_prefix = |period: usize| {
        let blocks = (period / 32) as u128;
        blocks * (blocks + 1) * 16 + (period % 32) as u128 * (blocks + 1)
    };
    let bitmap = if windows == 0 { identity }
        else { bitmap_prefix(last_span) - bitmap_prefix(first_span - 1) + identity };
    let words = spans.checked_mul(2)
        .and_then(|words| words.checked_add(bitmap + count * SUMMARY as u128 + windows * extra as u128))
        .ok_or_else(capacity_error)?;
    let bytes = spans.checked_mul(size_of::<Sample>() as u128).ok_or_else(capacity_error)?;
    Ok((words, bytes))
}

pub(super) fn reduction_parameters(reduction: Reduction) -> Option<(usize, usize)> {
    Some(match reduction {
        Reduction::Sum => (0, 0),
        Reduction::Mean => (1, 0),
        Reduction::Min => (2, 0),
        Reduction::Max => (3, 0),
        Reduction::Var { ddof } => (4, ddof),
        Reduction::Std { ddof } => (5, ddof),
        Reduction::Sem { ddof } => (6, ddof),
        Reduction::Skew => (7, 0),
        Reduction::Kurt => (8, 0),
        Reduction::Corr => (9, 0),
        Reduction::Cov { ddof } => (10, ddof),
        _ => return None,
    })
}

fn numerators(kind: usize) -> usize {
    match kind { 0 => 1, 2 => 2, 5 => 4, _ => unreachable!("finite average") }
}

#[derive(Clone, Copy)]
pub(super) enum WindowKind {
    Average(usize),
    Kama,
    Boll(f64, BollLine),
    Reduction(Reduction),
    Composition,
    Extrema,
    PartialExtrema,
    ConnorsRank,
    ExtremeIndex(bool),
    Correlation,
    StandardDeviation { multiplier: f64, ddof: usize },
    LaggedPair,
    CenterOfGravity,
    LinearRegression(crate::raw::indicators::LinregLine),
    VolumeWeightedAverage,
}

#[derive(Clone, Copy)]
pub(super) struct WindowSpec {
    pub(super) period: usize,
    slots: usize,
    pub(super) kind: WindowKind,
    exact_width: usize,
}

#[derive(Clone, Copy)]
struct Sample {
    row: usize,
    values: [Option<f64>; 8],
}

impl Sample {
    fn new(row: usize, values: &[Option<f64>]) -> Self {
        let mut payload = [None; 8];
        payload[..values.len()].copy_from_slice(values);
        Self { row, values: payload }
    }

    fn class(self, slots: usize) -> Class {
        Class::joint(self.values[..slots].iter().copied().map(Class::value))
    }
}

#[derive(Clone, Copy)]
struct Math {
    len: usize,
    seen: usize,
    gaps: usize,
    nans: usize,
    positive: usize,
    negative: usize,
    flat: usize,
    sums: [Csum; SUMS],
    exact: [Numerator; 4],
    kama: Kama,
}

impl Default for Math {
    fn default() -> Self {
        Self { len: 0, seen: 0, gaps: 0, nans: 0, positive: 0, negative: 0, flat: 0, sums: [Csum::default(); SUMS], exact: [Numerator::default(); 4], kama: Kama::default() }
    }
}

impl Math {
    fn account(&mut self, sample: Sample, spec: WindowSpec, entering: bool) {
        let update = |count: &mut usize| {
            if entering { *count += 1; } else { *count -= 1; }
        };
        match sample.class(spec.slots) {
            Class::Gap => update(&mut self.gaps),
            Class::Nan => update(&mut self.nans),
            Class::Positive => update(&mut self.positive),
            Class::Negative => update(&mut self.negative),
            Class::Mixed => { update(&mut self.positive); update(&mut self.negative); }
            Class::Finite if spec.kind.has_extrema_queue() || matches!(spec.kind, WindowKind::LaggedPair) => {}
            Class::Finite if matches!(spec.kind, WindowKind::VolumeWeightedAverage) => {
                let price = sample.values[0].expect("finite price");
                let volume = sample.values[1].expect("finite volume");
                let sign = if entering { 1.0 } else { -1.0 };
                self.sums[2].add(sign * volume);
                let product = volas_numeric::algebra::checked_product(price, volume);
                if product.is_finite() {
                    self.sums[4].add(sign * product);
                } else {
                    self.sums[6].add(sign);
                }
            }
            Class::Finite if spec.signal_mean() => {
                let sign = if entering { 1.0 } else { -1.0 };
                self.exact[0].add_product(sign * sample.values[0].expect("finite signal"), 1);
                self.exact[0].add_product(sign * sample.values[1].expect("finite residual"), 1);
            }
            Class::Finite => {
                let sign = if entering { 1.0 } else { -1.0 };
                let x = sample.values[0].expect("finite input");
                self.sums[0].add(sign * x);
                if spec.exact_width != 0 { self.exact[0].add_product(sign * x, 1); }
                if !matches!(spec.kind, WindowKind::Average(_) | WindowKind::Extrema | WindowKind::PartialExtrema | WindowKind::ConnorsRank | WindowKind::ExtremeIndex(_) | WindowKind::CenterOfGravity | WindowKind::LinearRegression(_) | WindowKind::Kama | WindowKind::Boll(..) | WindowKind::Reduction(Reduction::Sum | Reduction::Mean | Reduction::Min | Reduction::Max | Reduction::Skew | Reduction::Kurt) | WindowKind::Composition) {
                    let [_, square, residual] = square_terms(x);
                    self.sums[1].add(sign * square);
                    self.sums[5].add(sign * residual);
                }
                if spec.slots == 2 {
                    let y = sample.values[1].expect("finite pair");
                    self.sums[2].add(sign * y);
                    if matches!(spec.kind, WindowKind::Correlation) {
                        let [_, square, residual] = square_terms(y);
                        let product = x * y;
                        self.sums[3].add(sign * square);
                        self.sums[6].add(sign * residual);
                        self.sums[4].add(sign * product);
                        self.sums[7].add(sign * x.mul_add(y, -product));
                    } else {
                        self.sums[3].add_prod(sign * y, y);
                        self.sums[4].add_prod(sign * x, y);
                    }
                }

            }
        }
    }

    fn write(self, spec: WindowSpec, words: &mut [f64]) {
        for (count, target) in [self.len, self.seen, self.gaps, self.nans, self.positive, self.negative, self.flat]
            .into_iter().zip(words[..COUNTS].chunks_exact_mut(2))
        {
            write_integer(count, target);
        }
        for (sum, target) in self.sums.into_iter().zip(words[COUNTS..SUMMARY].chunks_exact_mut(3)) {
            let (hi, lo) = sum.words();
            target.copy_from_slice(&[hi, lo, f64::from(u8::from(sum.is_exact()))]);
        }
        for (sum, words) in self.exact.into_iter().zip(words[SUMMARY..SUMMARY + spec.exact_width].chunks_exact_mut(Numerator::WORDS)) {
            sum.write(words);
        }
        if matches!(spec.kind, WindowKind::Kama) {
            self.kama.write(&mut words[SUMMARY..SUMMARY + Kama::WORDS]);
        }
    }

    fn read(spec: WindowSpec, words: Words<'_>) -> Option<Self> {
        let len = read_integer(&words.array::<2>(0))?;
        let seen = read_integer(&words.array::<2>(2))?;
        let gaps = read_integer(&words.array::<2>(4))?;
        let nans = read_integer(&words.array::<2>(6))?;
        let positive = read_integer(&words.array::<2>(8))?;
        let negative = read_integer(&words.array::<2>(10))?;
        let flat = read_integer(&words.array::<2>(12))?;
        let mut sums = [Csum::default(); SUMS];
        for (i, sum) in sums.iter_mut().enumerate() {
            let [hi, lo, exact] = words.array::<3>(COUNTS + 3 * i);
            let exact = match read_u32(exact)? { 0 => false, 1 if hi.is_finite() && lo.is_finite() => true, _ => return None };
            *sum = Csum::from_parts(hi, lo, exact);
        }
        let mut exact = [Numerator::default(); 4];
        for (i, sum) in exact.iter_mut().take(spec.exact_width / Numerator::WORDS).enumerate() {
            *sum = Numerator::read(words.sub(SUMMARY + i * Numerator::WORDS, Numerator::WORDS))?;
        }
        let kama = if matches!(spec.kind, WindowKind::Kama) {
            Kama::read(words.sub(SUMMARY, Kama::WORDS))?
        } else { Kama::default() };
        (len <= seen && gaps.checked_add(nans)? <= len && positive <= len && negative <= len && flat <= len)
            .then_some(Self { len, seen, gaps, nans, positive, negative, flat, sums, exact, kama })
    }

    fn from_slice(spec: WindowSpec, words: &[f64]) -> Option<Self> {
        if words.len() < spec.math_width(None) { return None; }
        let at = |i| words[i];
        Self::read(spec, Words { at: &at, start: 0, len: words.len() })
    }
}

#[derive(Clone, Copy)]
pub(super) struct WindowUpdate {
    math: Math,
    expired: usize,
    newest: Sample,
}

pub(super) struct Window {
    rows: VecDeque<Sample>,
    math: Math,
    auxiliary: Vec<f64>,
    composition: Vec<f64>,
    candidate: Vec<f64>,
    width: usize,
}

impl WindowSpec {
    pub(super) fn new(period: usize, slots: usize, kind: WindowKind) -> Self {
        Self { period, slots, kind, exact_width: 0 }
    }

    pub(super) fn bank_average(mut self) -> Self {
        if let WindowKind::Average(kind) = self.kind {
            if self.period > 1 { self.exact_width = numerators(kind) * Numerator::WORDS; }
        }
        self
    }

    fn signal_mean(self) -> bool {
        self.slots == 2 && matches!(self.kind, WindowKind::Average(0))
    }

    pub(super) fn clock(self, clock: Clock) -> Clock {
        if matches!(self.kind, WindowKind::Kama) { Clock::Observations } else { clock }
    }

    fn auxiliary_offset(self) -> usize {
        let adaptive = if matches!(self.kind, WindowKind::Kama) { Kama::WORDS } else { 0 };
        SUMMARY + self.exact_width + adaptive
    }

    fn auxiliary_width(self) -> usize {
        match self.kind {
            kind if kind.has_extrema_pair() => extrema::words(self.period).saturating_mul(2),
            kind if kind.extreme_minimum().is_some() => extrema::words(self.period),
            WindowKind::Reduction(Reduction::Skew) => PowerSums::word_len(false),
            WindowKind::Reduction(Reduction::Kurt) => PowerSums::word_len(true),
            _ => 0,
        }
    }

    fn math_width(self, composition: Option<&FiniteComposition>) -> usize {
        self.auxiliary_offset().saturating_add(self.auxiliary_width())
            .saturating_add(composition.map_or(0, FiniteComposition::state_words))
    }

    fn advance_auxiliary(
        self, auxiliary: &mut [f64], old: Math, expired: usize, newest: Sample,
        get: impl Fn(usize) -> Sample,
    ) -> Result<()> {
        if self.kind.has_extrema_queue() {
            let first = if old.len == expired { newest.row } else { get(expired).row };
            if let Some(minimum) = self.kind.extreme_minimum() {
                return extrema::QueueWords::Slice(auxiliary)
                    .advance(self.period, minimum, first, newest.row, newest.values[0]);
            }
            let (high, low) = auxiliary.split_at_mut(extrema::words(self.period));
            extrema::QueueWords::Slice(high)
                .advance(self.period, false, first, newest.row, newest.values[0])?;
            return extrema::QueueWords::Slice(low)
                .advance(self.period, true, first, newest.row, newest.values[1]);
        }
        match self.kind {
            WindowKind::Reduction(reduction @ (Reduction::Skew | Reduction::Kurt)) => {
                let kurtosis = reduction == Reduction::Kurt;
                let mut powers = if expired == old.len { PowerSums::default() } else {
                    let at = |i| auxiliary[i];
                    PowerSums::read(Words { at: &at, start: 0, len: auxiliary.len() }, kurtosis)
                        .expect("validated running powers")
                };
                if expired != old.len {
                    for i in 0..expired {
                        if let Some(value) = get(i).values[0].filter(|x| x.is_finite()) {
                            powers.update(value, false, kurtosis);
                        }
                    }
                }
                if let Some(value) = newest.values[0].filter(|x| x.is_finite()) {
                    powers.update(value, true, kurtosis);
                }
                powers.write(auxiliary, kurtosis);
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn word_len(self, composition: Option<&FiniteComposition>) -> Result<usize> {
        self.period.checked_add(self.period.div_ceil(32))
            .and_then(|span| span.checked_mul(self.slots))
            .and_then(|tails| tails.checked_add(self.period))
            .and_then(|tails| tails.checked_add(self.math_width(composition)))
            .ok_or_else(capacity_error)
    }

    pub(super) fn live_bytes(self, composition: Option<&FiniteComposition>) -> u128 {
        self.period as u128 * size_of::<Sample>() as u128
            + self.auxiliary_width() as u128 * size_of::<f64>() as u128
            + composition.map_or(0, |kernel| kernel.state_words() as u128 * 16)
    }

    fn payload(self, math_width: usize, slot: usize) -> usize {
        math_width + self.period + slot * (self.period + self.period.div_ceil(32))
    }

    fn expire(self, math: Math, absolute: usize, clock: Clock, get: impl Fn(usize) -> Sample) -> usize {
        if clock == Clock::Observations { return usize::from(math.len == self.period); }
        let left = (absolute + 1).saturating_sub(self.period);
        if math.len == 0 || get(0).row >= left { return 0; }
        if get(math.len - 1).row < left { return math.len; }
        (1..math.len).take_while(|&i| get(i).row < left).count() + 1
    }

    fn advance(self, mut math: Math, cursor: IndicatorCursor, newest: Sample, clock: Clock, recursive_clock: Clock,
        get: impl Fn(usize) -> Sample, push: bool) -> (Math, usize) {
        if !push { return (math, 0); }
        // A skipped position prevents every window overlapping it from yielding a
        // value. Restart the consecutive suffix in constant time.
        let restart = matches!(self.kind, WindowKind::Average(_) | WindowKind::Extrema) && clock == Clock::Positions
            && previous_position(math, &get).is_some_and(|last| last + 1 != newest.row);
        let expired = if restart { math.len } else { self.expire(math, newest.row, clock, &get) };
        let remaining = math.len - expired;
        let is_adjacent = clock == Clock::Observations || newest.row == cursor.next_row;
        let old = math;
        let last_equal = remaining > 0 && is_adjacent && self.same(get(math.len - 1), newest);
        if expired == math.len {
            let seen = math.seen;
            math = Math { seen, ..Math::default() };
        } else {
            if matches!(self.kind, WindowKind::Average(2) | WindowKind::CenterOfGravity) && expired == 1 {
                let out = get(0).values[0].filter(|value| value.is_finite()).unwrap_or(0.0);
                let mut removed = math.sums[0];
                removed.sub(out);
                math.sums[7].sub_sum(&removed);
                math.sums[7].sub(out);
                if self.exact_width != 0 {
                    let total = math.exact[0];
                    math.exact[1].sub(total);
                }
            }
            if matches!(self.kind, WindowKind::Average(2) | WindowKind::CenterOfGravity) && expired > 1 {
                math.sums[7] = Csum::from_parts(0.0, 0.0, false);
                if self.exact_width != 0 {
                    math.exact[1] = Numerator::default();
                    for i in 0..remaining {
                        if let Some(value) = get(expired + i).values[0].filter(|v| v.is_finite()) {
                            math.exact[1].add_product(value, i + 1);
                        }
                    }
                }
            }
            for i in 0..expired { math.account(get(i), self, false); }
        }
        if matches!(self.kind, WindowKind::LinearRegression(_)) && remaining != 0 {
            math.sums[7].add_sum(&old.sums[0]);
            for i in 0..expired {
                if let Some(value) = get(i).values[0].filter(|value| value.is_finite()) {
                    math.sums[7].sub_prod((old.len - i) as f64, value);
                }
            }
        }
        math.len = remaining + 1;
        math.seen += 1;
        math.flat = if last_equal { math.flat.min(remaining) + 1 } else { 1 };
        math.account(newest, self, true);
        if matches!(self.kind, WindowKind::Average(2) | WindowKind::CenterOfGravity) {
            if let Some(value) = newest.values[0].filter(|value| value.is_finite()) {
                math.sums[7].add_prod(value, math.len as f64);
                if self.exact_width != 0 { math.exact[1].add_product(value, math.len); }
            }
        } else if matches!(self.kind, WindowKind::Average(5)) {
            self.advance_triangle(&mut math, newest, expired, get);
        } else if matches!(self.kind, WindowKind::Boll(..)) {
            let position = if clock == Clock::Observations { cursor.history_start + math.seen - 1 } else { newest.row };
            let reanchor = remaining == 0 || position % self.period == 0;
            let k = if reanchor { newest.values[0].unwrap_or(f64::NAN) } else { old.sums[4].words().0 };
            math.sums[4] = Csum::from_parts(k, 0.0, k.is_finite());
            let square = |sample: Sample| sample.values[0].filter(|value| value.is_finite())
                .map_or(0.0, |x| shifted_terms(x, k)[1]);
            if !reanchor {
                math.sums[1].add(square(newest));
                for i in 0..expired { math.sums[1].sub(square(get(i))); }
            }
            if k.is_finite() && (reanchor || !math.sums[1].is_exact() || !math.sums[0].is_exact()) {
                let values = (expired..old.len).map(&get).chain(std::iter::once(newest))
                    .filter_map(|row| row.values[0]).filter(|x| x.is_finite());
                let [sum, squares] = Csum::of_rows(values.map(|x| shifted_terms(x, k)));
                math.sums[0] = sum;
                math.sums[1] = squares;
            }
        } else if matches!(self.kind, WindowKind::Kama) {
            let elapsed = if recursive_clock == Clock::Positions {
                if remaining == 0 { 1 } else { newest.row - get(remaining + expired - 1).row }
            } else {
                1
            };
            math.kama.advance(self.period, remaining, expired, newest.values[0].expect("observed KAMA price"),
                elapsed, |i| get(i).values[0].expect("retained KAMA price"));
        }
        (math, expired)
    }

    fn same(self, previous: Sample, current: Sample) -> bool {
        if matches!(self.kind, WindowKind::Boll(..)) {
            previous.values[0].map(f64::to_bits) == current.values[0].map(f64::to_bits)
        } else {
            previous.values == current.values
        }
    }

    fn advance_triangle(self, math: &mut Math, newest: Sample, expired: usize, get: impl Fn(usize) -> Sample) {
        let half = self.period.div_ceil(2);
        let suffix = self.period - (half - 1);
        let value = |sample: Sample| sample.values[0].filter(|x| x.is_finite()).unwrap_or(0.0);
        let incoming = value(newest);
        let [left, right, weighted] = &mut math.sums[5..8] else { unreachable!() };
        let [_, exact_weighted, exact_left, exact_right] = &mut math.exact;
        if expired == 1 && math.len == self.period {
            // A shift lowers the first half's weights by one and raises the
            // decreasing tail's weights by one. The arriving row has weight one.
            let outgoing = value(get(0));
            let middle = value(get(half));
            let leaving_right = if half > 1 { value(get(suffix)) } else { 0.0 };
            weighted.sub_sum(left);
            weighted.add_sum(right);
            weighted.add(incoming);
            left.sub(outgoing);
            left.add(middle);
            if half > 1 {
                right.sub(leaving_right);
                right.add(incoming);
            }
            if self.exact_width != 0 {
                exact_weighted.sub(*exact_left);
                exact_weighted.add(*exact_right);
                exact_weighted.add_product(incoming, 1);
                exact_left.add_product(-outgoing, 1);
                exact_left.add_product(middle, 1);
                if half > 1 {
                    exact_right.add_product(-leaving_right, 1);
                    exact_right.add_product(incoming, 1);
                }
            }
        } else {
            // The prefix uses the same weights it will have in the first full
            // window. Even completing warm-up only adds the entering value.
            if expired != 0 && math.len > 1 {
                // Only possible when switching a live window between clocks.
                // Reindex the remaining prefix before resuming normal advances.
                *left = Csum::default();
                *right = Csum::default();
                *weighted = Csum::default();
                *exact_left = Numerator::default();
                *exact_right = Numerator::default();
                *exact_weighted = Numerator::default();
            }
            let mut append = |i: usize, x: f64| {
                let weight = (i + 1).min(self.period - i);
                if i < half { left.add(x); }
                if i >= suffix { right.add(x); }
                weighted.add_prod(x, weight as f64);
                if self.exact_width != 0 {
                    if i < half { exact_left.add_product(x, 1); }
                    if i >= suffix { exact_right.add_product(x, 1); }
                    exact_weighted.add_product(x, weight);
                }
            };
            if expired != 0 && math.len > 1 {
                for i in 0..math.len - 1 { append(i, value(get(expired + i))); }
            }
            append(math.len - 1, incoming);
        }
    }

    fn projection(
        self, math: Math, newest: Sample, clock: Clock, history_start: usize, auxiliary: &[f64], get: impl Fn(usize) -> Sample,
    ) -> Option<super::pipeline::Projection> {
        use super::pipeline::Projection;
        if matches!(self.kind, WindowKind::LaggedPair) {
            if math.len == 0 || (clock == Clock::Observations && math.len != self.period) {
                return None;
            }
            let prior = get(0);
            if clock == Clock::Positions && newest.row - prior.row != self.period - 1 {
                return None;
            }
            return Some(Projection::lagged(Self::deferred(newest)?, Self::deferred(prior)?));
        }
        if self.kind.has_extrema_pair() {
            let (high, low) = auxiliary.split_at(extrema::words(self.period));
            return extrema::project_pair(self, math, newest, clock, history_start, get(0).row,
                || (extrema::front(|i| high[i]), extrema::front(|i| low[i])));
        }
        self.project(math, newest, clock, auxiliary, get).map(|value| {
            if matches!(self.kind, WindowKind::Kama) {
                Projection::wide(value, math.kama.project())
            } else {
                Projection::average(value, self.exact_average(math, newest))
            }
        })
    }

    fn deferred(sample: Sample) -> Option<super::activity::Deferred> {
        super::activity::Deferred::restore([sample.values[0]?, sample.values[1]?])
    }

    fn exact_average(self, math: Math, newest: Sample) -> Option<(Numerator, [usize; 2])> {
        if !matches!(self.kind, WindowKind::Average(_)) || math.len != self.period
            || math.gaps + math.nans + math.positive + math.negative != 0
        {
            return None;
        }
        if self.period == 1 {
            let mut numerator = Numerator::default();
            numerator.add_product(newest.values[0]?, 1);
            return Some((numerator, [1; 2]));
        }
        if self.exact_width == 0 { return None; }
        let half = self.period.div_ceil(2);
        match self.kind {
            WindowKind::Average(0) => Some((math.exact[0], [self.period, 1])),
            WindowKind::Average(2) => Some((math.exact[1], [half, self.period + usize::from(self.period % 2 == 0)])),
            WindowKind::Average(5) => Some((math.exact[1], [half, self.period / 2 + 1])),
            _ => None,
        }
    }

    fn full_window(self, math: Math, newest: Sample, clock: Clock, first: impl FnOnce() -> usize) -> bool {
        newest.values[..self.slots].iter().all(Option::is_some) && math.len == self.period && math.gaps == 0
            && (clock != Clock::Positions || newest.row - first() == self.period - 1)
    }

    fn project(self, math: Math, newest: Sample, clock: Clock, auxiliary: &[f64], get: impl Fn(usize) -> Sample) -> Option<f64> {
        if self.kind.extreme_minimum().is_some() {
            return extrema::project(self, math, newest, clock, || get(0).row, |i| auxiliary[i]);
        }
        if !self.full_window(math, newest, clock, || get(0).row) {
            return None;
        }
        if let WindowKind::Reduction(reduction) = self.kind {
            let minimum = match reduction {
                Reduction::Cov { ddof } | Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => ddof.saturating_add(1),
                Reduction::Corr => 2,
                Reduction::Skew => 3,
                Reduction::Kurt => 4,
                _ => 1,
            };
            if math.len < minimum { return None; }
        }
        if matches!(self.kind, WindowKind::StandardDeviation { ddof, .. } if math.len <= ddof) {
            return None;
        }
        if math.nans != 0 { return Some(f64::NAN); }
        let rows = || (0..math.len).map(|i| get(i).values[0].expect("full window"));
        let count = math.len as f64;
        let nonfinite = math.positive != 0 || math.negative != 0;
        let sum = || {
            if math.positive != 0 && math.negative != 0 { return f64::NAN; }
            if math.positive != 0 { return f64::INFINITY; }
            if math.negative != 0 { return f64::NEG_INFINITY; }
            if math.sums[0].is_exact() { math.sums[0].value() } else {
                crate::raw::indicators::exact_linear_window(rows().map(|value| (value, 1)), [1, 1])
            }
        };
        let mean = || {
            if nonfinite { return sum(); }
            if self.signal_mean() { return math.exact[0].mean([math.len, 1]); }
            if math.sums[0].is_exact() { math.sums[0].mean(count) }
            else if self.exact_width != 0 { math.exact[0].mean([math.len, 1]) }
            else { crate::raw::indicators::exact_linear_window(rows().map(|value| (value, 1)), [math.len, 1]) }
        };
        Some(match self.kind {
            WindowKind::Extrema | WindowKind::PartialExtrema | WindowKind::LaggedPair => {
                unreachable!("window projects a pair")
            }

            WindowKind::ConnorsRank => {
                let current = newest.values[0]?;
                let previous = get(math.len - 2).values[0]?;
                let ratio = current / previous;
                let rank_len = math.len - 2;
                let below = (0..rank_len).filter(|&i| {
                    let base = get(i).values[0].expect("full rank window");
                    let price = get(i + 1).values[0].expect("full rank window");
                    crate::raw::indicators::ratio_below(price, base, price / base, current, previous, ratio)
                }).count();
                below as f64 / rank_len as f64 * 100.0
            }
            WindowKind::ExtremeIndex(_) => unreachable!("extreme indices project through their queue"),
            WindowKind::StandardDeviation { multiplier, ddof } => {
                if nonfinite { return Some(f64::NAN); }
                if math.flat == self.period { return Some(0.0); }
                let sums = [math.sums[1], math.sums[5]];
                let x = math.sums[0];
                let moment = comoment(count, x.words(), x.words(), &sums);
                if volas_numeric::ieee::trusted(moment) && sums.iter().all(Csum::is_exact) && x.is_exact() {
                    let deviation = (moment / (count * (math.len - ddof) as f64)).sqrt() * multiplier;
                    if deviation.is_finite() { return Some(deviation); }
                }
                let shifted = crate::raw::indicators::exact_window_moment(rows(), math.len).1;
                let length = Wide::of(count) * (math.len - ddof) as f64;
                ((shifted / length).sqrt() * multiplier).value()
            }
            WindowKind::Correlation => {
                if nonfinite { return Some(f64::NAN); }
                let pairs = (0..math.len).map(|i| {
                    let values = get(i).values;
                    (values[0].expect("full pair"), values[1].expect("full pair"))
                });
                let x = math.sums[0].words();
                let y = math.sums[2].words();
                let centered = [
                    comoment(count, x, x, &[math.sums[1], math.sums[5]]),
                    comoment(count, y, y, &[math.sums[3], math.sums[6]]),
                    comoment(count, x, y, &[math.sums[4], math.sums[7]]),
                ];
                let moments = if centered[..2].iter().copied().all(volas_numeric::ieee::trusted)
                    && centered[2].is_finite() && math.sums.iter().all(Csum::is_exact)
                {
                    centered.map(Wide::of)
                } else {
                    crate::raw::indicators::exact_pair_moments::<false>(pairs, math.len)
                };
                if moments[0].is_zero() || moments[1].is_zero() { 0.0 }
                else { volas_numeric::moments::correlation_wide(moments) }
            }
            WindowKind::VolumeWeightedAverage => {
                let term = math.sums[4];
                let volume = math.sums[2];
                if !nonfinite && math.sums[6].value() == 0.0 && term.is_exact() && volume.is_exact() {
                    let denominator = volume.value();
                    let quotient = term.value() / denominator;
                    if quotient.is_finite() { return Some(quotient); }
                    if denominator == 0.0 { return Some(f64::NAN); }
                }
                let pairs = || (0..math.len).map(|i| {
                    let prices = get(i).values;
                    (Wide::of(prices[0].expect("full price window")), Wide::of(prices[1].expect("full volume window")))
                });
                let denominator = volas_numeric::wide::wide_mean(pairs().map(|(_, volume)| volume), 1);
                if denominator.is_zero() { return Some(f64::NAN); }
                let numerator = volas_numeric::wide::wide_mean(pairs().map(|(price, volume)| price * volume), 1);
                (numerator / denominator).value()
            }
            WindowKind::LinearRegression(line) => {
                if nonfinite { return Some(f64::NAN); }
                crate::raw::indicators::linreg_borrowed(
                    rows(), self.period, line, get(0).values[0]?, &math.sums[0], &math.sums[7],
                )
            }
            WindowKind::CenterOfGravity => {
                let total = math.sums[0];
                let weighted = math.sums[7];
                if total.is_exact() && weighted.is_exact() && !nonfinite {
                    let (high, low) = total.words();
                    let mut reverse = Csum::default();
                    reverse.add_prod(high, count + 1.0);
                    reverse.add_prod(low, count + 1.0);
                    reverse.sub_sum(&weighted);
                    if reverse.is_exact() {
                        let denominator = total.value();
                        return Some(if denominator == 0.0 { f64::NAN } else { -reverse.value() / denominator });
                    }
                }
                let sum = |weighted: bool| volas_numeric::wide::wide_mean(
                    rows().enumerate().map(|(i, price)| Wide::of(price) * if weighted {
                        (math.len - i) as f64
                    } else {
                        1.0
                    }),
                    1,
                );
                let denominator = sum(false);
                if denominator.is_zero() { f64::NAN } else { -(sum(true) / denominator).value() }
            }
            WindowKind::Average(0) => mean(),
            WindowKind::Kama => math.kama.project().value(),
            WindowKind::Average(2 | 5) => {
                let kind = if matches!(self.kind, WindowKind::Average(2) | WindowKind::CenterOfGravity) { 2 } else { 5 };
                let half = self.period.div_ceil(2);
                let factors = if kind == 2 {
                    [half, self.period + usize::from(self.period % 2 == 0)]
                } else { [half, self.period / 2 + 1] };
                if nonfinite {
                    sum()
                } else if math.sums[7].is_exact() {
                    math.sums[7].mean(factors[0] as f64 * factors[1] as f64)
                } else if self.exact_width != 0 {
                    math.exact[1].mean(factors)
                } else {
                    let weights = |i: usize| if kind == 2 { i + 1 }
                        else { (i + 1).min(self.period - i).min(half) };
                    crate::raw::indicators::exact_linear_window(
                        rows().enumerate().map(|(i, value)| (value, weights(i))), factors,
                    )
                }
            }
            WindowKind::Boll(times, line) => {
                let flat = math.flat == self.period;
                let (mean, std) = if nonfinite {
                    (sum(), f64::NAN)
                } else if flat {
                    (newest.values[0].unwrap(), 0.0)
                } else {
                    let (mean, centered) = spread(count, &math.sums[0], math.sums[4].words().0, &math.sums[1]);
                    if math.sums[..2].iter().all(Csum::is_exact) && volas_numeric::ieee::trusted(centered) {
                        (mean, (centered / count).sqrt())
                    } else {
                        let (mean, moment) = crate::raw::indicators::exact_window_moment(rows(), math.len);
                        (mean.value(), (moment.sqrt() / Wide::of(count)).value())
                    }
                };
                crate::raw::indicators::project_bollinger(mean, std, times, line, rows(), self.period, flat)
            }
            WindowKind::Reduction(reduction) => match reduction {
                Reduction::Sum => sum(),
                Reduction::Mean => mean(),
                Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof } => {
                    if nonfinite { return Some(f64::NAN); }
                    let finish = |variance: f64, _: usize| match reduction {
                        Reduction::Var { .. } => variance,
                        Reduction::Sem { .. } => (variance / count).sqrt(),
                        _ => variance.sqrt(),
                    };
                    if math.flat == self.period { return Some(finish(0.0, math.len)); }
                    let x = math.sums[0].words();
                    let squares = [math.sums[1], math.sums[5]];
                    let moment = comoment(count, x, x, &squares);
                    if volas_numeric::ieee::trusted(moment) && squares.iter().all(Csum::is_exact) && math.sums[0].is_exact() {
                        finish(moment / (count * (math.len - ddof) as f64), math.len)
                    } else {
                        let moment = crate::raw::indicators::exact_window_moment(rows(), math.len).1;
                        let degree = if matches!(reduction, Reduction::Var { .. }) { 2 } else { 1 };
                        volas_numeric::window::variance_from_moment(moment, math.len, ddof, degree, &finish)
                    }
                }
                Reduction::Cov { ddof } => {
                    if ddof >= math.len { return None; }
                    if nonfinite { f64::NAN } else {
                        let centered = comoment(count, math.sums[0].words(), math.sums[2].words(), &math.sums[4..5]);
                        if centered.is_finite() && [0, 2, 4].iter().all(|&i| math.sums[i].is_exact()) {
                            (centered / count) / (math.len - ddof) as f64
                        } else {
                            let pairs = (0..math.len).map(|i| {
                                let values = get(i).values;
                                (values[0].unwrap(), values[1].unwrap())
                            });
                            let [_, _, xy] = crate::raw::indicators::exact_pair_moments::<false>(pairs, math.len);
                            (xy / Wide::of(count) / Wide::of((math.len - ddof) as f64)).value()
                        }
                    }
                }
                Reduction::Corr => {
                    if math.len < 2 { return None; }
                    if nonfinite { f64::NAN } else {
                        let x = math.sums[0].words();
                        let y = math.sums[2].words();
                        let centered = [
                            comoment(count, x, x, &[math.sums[1], math.sums[5]]),
                            comoment(count, y, y, &math.sums[3..4]),
                            comoment(count, x, y, &math.sums[4..5]),
                        ];
                        if centered.iter().all(|value| value.is_finite()) && math.sums[..6].iter().all(Csum::is_exact) {
                            volas_numeric::moments::correlation_wide(centered.map(Wide::of))
                        } else {
                            let pairs = (0..math.len).map(|i| {
                                let values = get(i).values;
                                (values[0].unwrap(), values[1].unwrap())
                            });
                            volas_numeric::moments::correlation_wide(
                                crate::raw::indicators::exact_pair_moments::<true>(pairs, math.len),
                            )
                        }
                    }
                }
                Reduction::Skew | Reduction::Kurt => {
                    let kurt = reduction == Reduction::Kurt;
                    if math.len < if kurt { 4 } else { 3 } { return None; }
                    if nonfinite { f64::NAN } else {
                        let at = |i| auxiliary[i];
                        PowerSums::read(Words { at: &at, start: 0, len: auxiliary.len() }, kurt)
                            .expect("validated running powers").project(math.len, kurt)
                    }
                }
                _ => unreachable!("validated reduction"),
            },
            WindowKind::Composition => unreachable!("compositions project their own accumulator"),
            WindowKind::Average(_) => unreachable!("finite moving average type"),
        })
    }

    fn step_composition(self, composition: &FiniteComposition, cursor: IndicatorCursor, clock: Clock,
        previous: &[f64], next: &mut [f64], math: Math, old: Math, newest: Sample,
        get: impl Fn(usize) -> Sample) -> Result<Option<f64>> {
        let row = if clock == Clock::Positions { newest.row - cursor.history_start } else { old.seen };
        let sparse = clock == Clock::Positions && previous_position(old, &get).is_some_and(|row| row + 1 != newest.row);
        let at = |slot: usize, i: usize| {
            if i == row { return Some(newest.values[slot].unwrap_or(f64::NAN)); }
            let lag = row - i;
            let value = if clock == Clock::Observations {
                old.len.checked_sub(lag).map(|i| get(i).values[slot]).flatten()
            } else {
                let position = cursor.history_start + i;
                let mut left = 0;
                let mut right = old.len;
                while left < right {
                    let mid = left + (right - left) / 2;
                    if get(mid).row < position { left = mid + 1; } else { right = mid; }
                }
                (left < old.len && get(left).row == position).then(|| get(left).values[slot]).flatten()
            };
            Some(value.unwrap_or(f64::NAN))
        };
        let projected = if !sparse && old.seen != 0 {
            composition.step(row, at, previous, next)?
        } else { None };
        let projected = match projected {
            Some(value) => value,
            None => composition.seed(row, at, next)?.ok_or_else(invalid_state)?,
        };
        let full = math.len == self.period && math.gaps == 0
            && (clock == Clock::Observations || self.period == 1
                || newest.row - get(old.len - (self.period - 1)).row == self.period - 1);
        if !full { return Ok(None); }
        if math.nans != 0 { return Ok(Some(f64::NAN)); }
        if math.positive != 0 || math.negative != 0 {
            return Ok(Some(composition.project_infinities(row, at).unwrap_or(f64::NAN)));
        }
        Ok(Some(projected))
    }

    pub(super) fn inspect(self, words: Words<'_>, cursor: IndicatorCursor, composition: Option<&FiniteComposition>) -> bool {
        let Some(math) = Math::read(self, words) else { return false; };
        let Some(physical) = cursor.next_row.checked_sub(cursor.history_start) else { return false; };
        if math.len > self.period || math.seen > physical || (math.len == 0 && math.seen != 0) { return false; }
        let width = self.math_width(composition);
        let positions = words.sub(width, self.period);
        let mut last = None;
        for i in 0..math.len {
            let Some(row) = read_position(positions.get(i)) else { return false; };
            if !cursor.range().contains(&row) || last.is_some_and(|prior| prior >= row) { return false; }
            last = Some(row);
        }
        if !positions.sub(math.len, self.period - math.len).is_zero() { return false; }
        for slot in 0..self.slots {
            let base = self.payload(width, slot);
            let validity = words.sub(base + self.period, self.period.div_ceil(32));
            for i in 0..validity.len {
                let Some(bits) = read_u32(validity.get(i)) else { return false; };
                let used = math.len.saturating_sub(i * 32).min(32);
                if used < 32 && bits >> used != 0 { return false; }
            }
            for i in 0..self.period {
                let bits = validity.get(i / 32) as u32;
                if bits & (1 << (i % 32)) == 0 && words.get(base + i).to_bits() != 0 { return false; }
            }
        }
        let mut classes = [0; 4];
        let mut exact = [Numerator::default(); 4];
        let mut latest = None;
        let mut flat = 0;
        let mut prev = None;
        for i in 0..math.len {
            let sample = self.read_sample(words, width, i);
            if matches!(self.kind, WindowKind::LaggedPair)
                && (sample.values[0].is_some() || sample.values[1].is_some())
                && Self::deferred(sample).is_none()
            {
                return false;
            }
            let class = sample.class(self.slots);
            if self.exact_width != 0 && matches!(class, Class::Finite) {
                self.inspect_numerators(&mut exact, sample.values[0].unwrap(), i);
                if self.signal_mean() {
                    exact[0].add_product(sample.values[1].unwrap(), 1);
                }
            }
            match class {
                Class::Gap => classes[0] += 1,
                Class::Nan => classes[1] += 1,
                Class::Positive => classes[2] += 1,
                Class::Negative => classes[3] += 1,
                Class::Mixed => { classes[2] += 1; classes[3] += 1; }
                Class::Finite => {}
            }
            if !matches!(class, Class::Gap) { latest = Some(sample.row); }
            flat = if prev.is_some_and(|previous| self.same(previous, sample)) { flat + 1 } else { 1 };
            prev = Some(sample);
        }
        if classes != [math.gaps, math.nans, math.positive, math.negative]
            || exact != math.exact
            || math.flat > flat || (math.len > 0 && math.flat == 0)
            || latest.is_some_and(|latest| Some(latest) != cursor.last_observation)
            || cursor.last_observation.zip(last).is_some_and(|(observed, last)| observed > last)
            || (latest.is_none() && math.len != 0
                && cursor.last_observation.is_some_and(|observed| observed >= positions.get(0) as usize))
            || (math.len == 0 && cursor.last_observation.is_some())
        {
            return false;
        }
        let auxiliary = words.sub(self.auxiliary_offset(), self.auxiliary_width());
        match self.kind {
            kind if kind.has_extrema_pair() => {
                let get = |i| self.read_sample(words, width, i);
                let queue = extrema::words(self.period);
                if !extrema::inspect(auxiliary.sub(0, queue), self.period, false, math.len, 0, get)
                    || !extrema::inspect(auxiliary.sub(queue, queue), self.period, true, math.len, 1, get)
                {
                    return false;
                }
            }
            kind if kind.extreme_minimum().is_some() => {
                let get = |i| self.read_sample(words, width, i);
                if !extrema::inspect(auxiliary, self.period, kind.extreme_minimum().expect("extreme window"), math.len, 0, get) {
                    return false;
                }
            }
            WindowKind::Reduction(reduction @ (Reduction::Skew | Reduction::Kurt)) => {
                let kurtosis = reduction == Reduction::Kurt;
                let Some(current) = PowerSums::read(auxiliary, kurtosis) else { return false; };
                let mut expected = PowerSums::default();
                for value in (0..math.len).filter_map(|i| self.read_sample(words, width, i).values[0])
                    .filter(|x| x.is_finite())
                {
                    expected.update(value, true, kurtosis);
                }
                if current != expected { return false; }
            }
            _ => {}
        }
        if matches!(self.kind, WindowKind::Kama)
            && !math.kama.inspect(self.period, (0..math.len).map(|i| self.read_sample(words, width, i).values[0]))
        {
            return false;
        }
        if let Some(composition) = composition {
            let mut live = [0.0; FiniteComposition::MAX_WORDS];
            let live = &mut live[..composition.state_words()];
            words.sub(SUMMARY, live.len()).copy(live);
            if math.seen == 0 { return super::zero(live); }
            if !composition.admits(live) { return false; }
        }
        true
    }

    fn inspect_numerators(self, exact: &mut [Numerator; 4], value: f64, index: usize) {
        exact[0].add_product(value, 1);
        match self.kind {
            WindowKind::Average(2) => exact[1].add_product(value, index + 1),
            WindowKind::Average(5) => {
                let half = self.period.div_ceil(2);
                exact[1].add_product(value, (index + 1).min(self.period - index));
                if index < half { exact[2].add_product(value, 1); }
                if index >= self.period - (half - 1) { exact[3].add_product(value, 1); }
            }
            _ => {}
        }
    }

    fn read_sample(self, words: Words<'_>, width: usize, i: usize) -> Sample {
        let row = read_position(words.get(width + i)).expect("validated ring position");
        let mut sample = Sample::new(row, &[]);
        for (slot, target) in sample.values[..self.slots].iter_mut().enumerate() {
            let base = self.payload(width, slot);
            let bits = words.get(base + self.period + i / 32) as u32;
            if bits & (1 << (i % 32)) != 0 { *target = Some(words.get(base + i)); }
        }
        sample
    }
}

fn previous_position(math: Math, get: impl Fn(usize) -> Sample) -> Option<usize> {
    math.len.checked_sub(1).map(|i| get(i).row)
}

impl Window {
    pub(super) fn new(spec: WindowSpec, composition: Option<&FiniteComposition>, workspace: &AdmittedWorkspace) -> Result<Self> {
        let mut rows = VecDeque::new();
        rows.try_reserve_exact(spec.period).map_err(|_| capacity_error())?;
        let width = composition.map_or(0, FiniteComposition::state_words);
        let resident = rows.capacity() as u128 * size_of::<Sample>() as u128;
        let mut auxiliary = workspace.alloc_vec(spec.auxiliary_width(), resident)?;
        auxiliary.resize(spec.auxiliary_width(), 0.0);
        let resident = resident + auxiliary.capacity() as u128 * size_of::<f64>() as u128;
        let mut composition = workspace.alloc_vec(width, resident)?;
        let mut candidate = workspace.alloc_vec(width, resident + composition.capacity() as u128 * 8)?;
        composition.resize(width, 0.0);
        candidate.resize(width, 0.0);
        Ok(Self { rows, math: Math::default(), auxiliary, composition, candidate, width })
    }

    pub(super) fn preview(
        &self, spec: WindowSpec, cursor: IndicatorCursor, absolute: usize, values: &[Option<f64>],
        clock: Clock, recursive_clock: Clock,
    ) -> Result<Option<WindowUpdate>> {
        let clock = spec.clock(clock);
        if clock == Clock::Observations && values.iter().any(Option::is_none) { return Ok(None); }
        if read_position(absolute as f64) != Some(absolute) { return Err(invalid_state()); }
        let newest = Sample::new(absolute, values);
        let (math, expired) = spec.advance(self.math, cursor, newest, clock, recursive_clock, |i| self.rows[i], true);
        Ok(Some(WindowUpdate { math, expired, newest }))
    }

    pub(super) fn project_update(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
    ) -> Option<super::pipeline::Projection> {
        let WindowUpdate { math, expired, newest } = *update;
        spec.projection(math, newest, spec.clock(clock), history_start, &self.auxiliary, |i| {
            if i == math.len - 1 { newest } else { self.rows[expired + i] }
        })
    }

    pub(super) fn project_pending(
        &self, spec: WindowSpec, update: &WindowUpdate, clock: Clock, history_start: usize,
    ) -> Option<super::pipeline::Projection> {
        if !spec.kind.has_extrema_pair() {
            return self.project_update(spec, update, clock, history_start);
        }
        let WindowUpdate { math, expired, newest } = *update;
        let first = self.rows.get(expired).map_or(newest.row, |row| row.row);
        let (high, low) = self.auxiliary.split_at(extrema::words(spec.period));
        extrema::project_pair(spec, math, newest, spec.clock(clock), history_start, first, || {
            let high = extrema::preview_front(high, spec.period, first, newest.values[0].unwrap(), false);
            let low = extrema::preview_front(low, spec.period, first, newest.values[1].unwrap(), true);
            (high, low)
        })
    }

    pub(super) fn commit_pending(&mut self, spec: WindowSpec, update: WindowUpdate) {
        spec.advance_auxiliary(&mut self.auxiliary, self.math, update.expired, update.newest, |i| self.rows[i])
            .expect("owned auxiliary storage is already reserved");
        self.commit(update);
    }

    pub(super) fn commit(&mut self, WindowUpdate { math, expired, newest }: WindowUpdate) {
        if expired == self.rows.len() {
            self.rows.clear();
        } else if expired == 1 {
            self.rows.pop_front();
        } else if expired > 1 {
            drop(self.rows.drain(..expired));
        }
        self.rows.push_back(newest);
        self.math = math;
    }

    pub(super) fn advance(&mut self, spec: WindowSpec, kernel: Option<&FiniteComposition>, cursor: IndicatorCursor,
        absolute: usize, values: &[Option<f64>], clock: Clock, recursive_clock: Clock) -> Result<Option<f64>> {
        let Some(update) = self.preview(spec, cursor, absolute, values, clock, recursive_clock)? else { return Ok(None); };
        let value = if let Some(kernel) = kernel {
            spec.step_composition(kernel, cursor, spec.clock(clock), &self.composition, &mut self.candidate,
                update.math, self.math, update.newest, |i| self.rows[i])?
        } else {
            spec.advance_auxiliary(&mut self.auxiliary, self.math, update.expired, update.newest, |i| self.rows[i])?;
            self.project_update(spec, &update, clock, cursor.history_start).map(|output| output.value)
        };
        self.commit(update);
        std::mem::swap(&mut self.composition, &mut self.candidate);
        Ok(value)
    }

    pub(super) fn write(&self, spec: WindowSpec, words: &mut [f64]) {
        let width = spec.math_width(None) + self.width;
        self.math.write(spec, words);
        words[spec.auxiliary_offset()..spec.math_width(None)].copy_from_slice(&self.auxiliary);
        words[spec.math_width(None)..width].copy_from_slice(&self.composition);
        write_payload(spec, |i| self.rows[i], self.rows.len(), &mut words[width..]);
    }

    pub(super) fn read(&mut self, spec: WindowSpec, words: Words<'_>) {
        self.math = Math::read(spec, words).expect("validated window activity");
        let summary = spec.math_width(None);
        words.sub(spec.auxiliary_offset(), spec.auxiliary_width()).copy(&mut self.auxiliary);
        words.sub(summary, self.width).copy(&mut self.composition);
        self.rows.extend((0..self.math.len).map(|i| spec.read_sample(words, summary + self.width, i)));
    }
}

fn write_payload(spec: WindowSpec, get: impl Fn(usize) -> Sample, count: usize, words: &mut [f64]) {
    words.fill(0.0);
    for i in 0..count {
        let sample = get(i);
        words[i] = sample.row as f64;
        for (slot, value) in sample.values[..spec.slots].iter().enumerate() {
            if let Some(value) = value {
                let base = spec.payload(0, slot);
                words[base + i] = *value;
                let word = &mut words[base + spec.period + i / 32];
                *word = f64::from((*word as u32) | (1 << (i % 32)));
            }
        }
    }
}
