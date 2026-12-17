//! Integer-weighted compositions keep one numerator until final projection.
//!
//! The sparse polynomial is Q(z) = (1 - z)^d K(z), where z delays the
//! source by one row. We carry the contributions for the first d forward
//! differences of K on its original support. On each new row the lower
//! differences add the next old difference, while the highest reads only
//! the nonzero coefficients of Q. Incoming values update all d terms.

use super::{cascade::trima_windows, generic::FiniteKind, MaStage};
use volas_core::Result;
use volas_numeric::{exact::Csum, wide::{Wide, WideSum},
};

mod coefficients;
mod polynomial;
mod trima;

use coefficients::{Coeff, Divisor, Dyadic, Uint, SUM_BITS, SUM_WORDS};
use polynomial::{Kernel, Polynomial};
pub(super) use trima::TrimaNumerator;

pub(crate) fn add_terms(
    sum: &mut WideSum, terms: impl IntoIterator<Item = (f64, f64)>,
) -> Option<()> {
    for (value, weight) in terms {
        if !value.is_finite() {
            return None;
        }
        sum.add_float_product(Wide::of(value), Wide::of(weight));
    }
    Some(())
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn project_with(
    terms: impl Iterator<Item = (f64, f64)> + Clone, divisor: f64, complete: bool,
) -> f64 {
    let mut bounded = Csum::default();
    for (value, weight) in terms.clone() {
        if !complete && !value.is_finite() {
            return terms.fold(0.0, |sum, (value, weight)| sum + value * weight) / divisor;
        }
        bounded.add_prod(value, weight);
        if !bounded.is_exact() { break; }
    }
    if bounded.is_exact() {
        return bounded.mean(divisor);
    }
    let mut numerator = WideSum::default();
    match add_terms(&mut numerator, terms.clone()) {
        Some(()) => numerator.divided_by(Wide::of(divisor)),
        None => terms.fold(0.0, |sum, (value, weight)| sum + value * weight) / divisor,
    }
}
}

const ORDER: usize = 4;
pub(crate) fn mixed_average_difference(
    fast: (f64, Option<(crate::raw::exact_average::Numerator, [usize; 2])>),
    slow: (f64, Option<(crate::raw::exact_average::Numerator, [usize; 2])>),
) -> (f64, Wide, Wide) {
    let remainder_bits = (-1074 - volas_numeric::moments::FixedNumerator::BINARY_UNITS) as usize;
    let integer = |(rounded, exact): (f64, Option<(crate::raw::exact_average::Numerator, [usize; 2])>)| {
        if let Some((numerator, factors)) = exact {
            let signed = numerator.signed_int();
            let mut divisor = Divisor::from_word(factors[0] as u64);
            divisor.mul_word(factors[1] as u64);
            Some((Dyadic::new(signed.magnitude.shifted(0), signed.negative), divisor))
        } else if rounded.is_finite() {
            let mut numerator = Dyadic::ZERO;
            coefficients::add_product(&mut numerator, rounded, &Coeff::ONE, remainder_bits);
            Some((numerator, Divisor::ONE))
        } else {
            None
        }
    };
    let (Some((a, a_divisor)), Some((b, b_divisor))) = (integer(fast), integer(slow)) else {
        let value = fast.0 - slow.0;
        return (value, Wide::of(0.0), Wide::of(value));
    };
    let mut numerator = a.scaled(&b_divisor.shifted(0), false);
    numerator.add(&b.scaled(&a_divisor.shifted(0), true));
    let divisor = a_divisor.mul(&b_divisor);
    let rounded = coefficients::project(&numerator, &divisor, remainder_bits);
    let project_wide = |numerator: Dyadic| {
        coefficients::project_wide(&numerator, &divisor, remainder_bits)
    };
    let wide = if rounded.is_infinite() { project_wide(numerator) } else { Wide::of(rounded) };
    let residual = if rounded.is_finite() {
        coefficients::add_product(&mut numerator, -rounded, &Coeff::new(divisor, false), remainder_bits);
        project_wide(numerator)
    } else if wide.is_finite() {
        let (significand, power) = wide.parts();
        coefficients::add_product(&mut numerator, -significand, &Coeff::new(divisor, false), remainder_bits + power as usize);
        project_wide(numerator)
    } else {
        Wide::of(0.0)
    };
    (rounded, residual, wide)
}

pub(crate) fn wide_window_sum(numerator: crate::raw::exact_average::Numerator) -> Wide {
    numerator.wide()
}

/// Recover an integer-weighted window's exact quotient without heap storage.
pub(crate) fn exact_linear_window(
    rows: impl Iterator<Item = (f64, usize)>, factors: [usize; 2],
) -> f64 {
    let mut sum = Dyadic::ZERO;
    let mut special = 0.0;
    for (value, weight) in rows {
        if value.is_finite() {
            coefficients::add_product(&mut sum, value, &Coeff::new(Uint::from_word(weight as u64), false), 0);
        } else if weight != 0 {
            special += value;
        }
    }
    if !special.is_finite() { return special; }
    let mut divisor = Divisor::from_word(factors[0] as u64);
    divisor.mul_word(factors[1] as u64);
    coefficients::project(&sum, &divisor, 0)
}


// A product of two prices occupies at most 4196 bits in squared subnormal
// units. The centered numerator multiplies by the count twice.
const HEADER: usize = 5;
const WIDE_WORDS: usize = 1 + 2 * SUM_WORDS;
// The fixed wide bound is kept on the stack even on promotion.
#[allow(clippy::large_enum_variant)]
enum Sums {
    Narrow([Csum; ORDER]),
    Wide([Dyadic; ORDER]),
}

struct Checkpoint {
    sums: Sums,
    bad: usize,
    end: usize,
}

impl Checkpoint {
    fn empty() -> Self {
        Self { sums: Sums::Narrow([Csum::default(); ORDER]), bad: 0, end: 0 }
    }

    #[cold]
    fn promote(&mut self, narrow: [Csum; ORDER]) {
        count_work(0, 1, 0);
        self.sums = Sums::Wide(narrow.map(coefficients::from_sum));
    }

    #[inline(always)]
    fn accumulate(&mut self, index: usize, value: f64, weight: &Coeff) {
        if value == 0.0 || *weight == Coeff::ZERO { return; }
        if let Sums::Narrow(sums) = &mut self.sums {
            if let Some(weight) = weight.narrow() {
                let mut next = sums[index];
                if weight == 1.0 {
                    next.add(value);
                } else if weight == -1.0 {
                    next.sub(value);
                } else {
                    next.add_prod(value, weight);
                }
                if next.is_exact() && next.is_finite() { sums[index] = next; return; }
            }
            let exact = *sums;
            self.promote(exact);
        }
        if let Sums::Wide(sums) = &mut self.sums {
            coefficients::add_product(&mut sums[index], value, weight, 0);
        }
    }

    fn shift(&mut self, order: usize) {
        // Each future difference uses the old value at the next order.
        for i in 0..order - 1 {
            if let Sums::Narrow(sums) = &mut self.sums {
                let mut next = sums[i];
                next.add_sum(&sums[i + 1]);
                if next.is_exact() && next.is_finite() { sums[i] = next; continue; }
                let exact = *sums;
                self.promote(exact);
            }
            if let Sums::Wide(sums) = &mut self.sums {
                let higher = sums[i + 1];
                sums[i].add(&higher);
            }
        }
    }

    #[cold]
    fn demote(&mut self, order: usize) {
        if let Sums::Wide(sums) = &self.sums {
            let mut narrow = [Csum::default(); ORDER];
            for (target, sum) in narrow[..order].iter_mut().zip(sums) {
                let Some(sum) = coefficients::try_csum(sum) else { return; };
                // The next difference shift adds two retained sums before
                // applying the boundary terms.
                if sum.words().0.abs() > f64::MAX / 2.0 { return; }
                *target = sum;
            }
            self.sums = Sums::Narrow(narrow);
        }
    }

    #[inline(always)]
    fn project(&self, composition: &LinearComposition, row: usize) -> f64 {
        if self.bad != 0 || row < composition.lookback { return f64::NAN; }
        match &self.sums {
            Sums::Narrow(sums) => {
                let sum = sums[0];
                if let Some(divisor) = composition.narrow_divisor {
                    let (hi, lo) = sum.words();
                    if lo == 0.0 { return if hi == 0.0 { 0.0 } else { hi / divisor }; }
                    if let Some(value) = certify_quotient(hi, lo, divisor) { return value; }
                }
                coefficients::project(&coefficients::from_sum(sum), &composition.divisor, 0)
            }
            Sums::Wide(sums) => coefficients::project(&sums[0], &composition.divisor, 0),
        }
    }

    fn wide_mean(&self, composition: &LinearComposition) -> Wide {
        let exact = match &self.sums {
            Sums::Narrow(sums) => coefficients::from_sum(sums[0]),
            Sums::Wide(sums) => sums[0],
        };
        coefficients::project_wide(&exact, &composition.divisor, 0)
    }

    fn matches(&self, expected: &Self, order: usize) -> bool {
        let exact = |state: &Self, index: usize| match &state.sums {
            Sums::Narrow(sums) => coefficients::from_sum(sums[index]),
            Sums::Wide(sums) => sums[index],
        };
        self.end == expected.end && self.bad == expected.bad
            && (0..order).all(|index| exact(self, index) == exact(expected, index))
    }

    fn write(&self, next: &mut [f64], order: usize) {
        let active = match &self.sums {
            Sums::Narrow(_) => HEADER + order * Csum::STATE,
            Sums::Wide(_) => next.len(),
        };
        count_work(0, 0, active);
        let (header, words) = next.split_at_mut(HEADER);
        crate::state_words::write_integer(self.end, &mut header[1..3]);
        crate::state_words::write_integer(self.bad, &mut header[3..]);
        match &self.sums {
            Sums::Narrow(sums) => {
                header[0] = 1.0;
                let (active, padding) = words.split_at_mut(order * Csum::STATE);
                for (out, sum) in active.chunks_exact_mut(Csum::STATE).zip(sums) {
                    out.copy_from_slice(&sum.state());
                }
                padding.fill(0.0);
            }
            Sums::Wide(sums) => {
                header[0] = 2.0;
                for (out, sum) in words.chunks_exact_mut(WIDE_WORDS).zip(sums) {
                    out[0] = f64::from(u8::from(sum.negative));
                    for (limbs, &word) in out[1..].chunks_exact_mut(2).zip(&sum.magnitude.0) {
                        limbs.copy_from_slice(&volas_numeric::state_words::encode_u64(word));
                    }
                }
            }
        }
    }

    fn read(state: &[f64], order: usize, lookback: usize) -> Option<Self> {
        if state.len() != HEADER + order * WIDE_WORDS { return None; }
        let (header, words) = state.split_at(HEADER);
        let end = crate::state_words::read_integer(&header[1..3])?;
        let bad = crate::state_words::read_integer(&header[3..])?;
        if bad > (lookback + 1).min(end) { return None; }
        let sums = match header[0] {
            0.0 if end == 0 && crate::state_words::zero(state) => return Some(Self::empty()),
            1.0 if end != 0 => {
                let (active, padding) = words.split_at(order * Csum::STATE);
                if !crate::state_words::zero(padding) { return None; }
                let mut sums = [Csum::default(); ORDER];
                for (sum, words) in sums[..order].iter_mut().zip(active.chunks_exact(Csum::STATE)) {
                    let decoded = Csum::from_state(words)?.canonical();
                    if !decoded.is_exact() { return None; }
                    *sum = decoded;
                }
                Sums::Narrow(sums)
            }
            2.0 if end != 0 => {
                let mut sums = [Dyadic::ZERO; ORDER];
                for (sum, words) in sums.iter_mut().zip(words.chunks_exact(WIDE_WORDS)) {
                    let sign = crate::state_words::read_u32(words[0]).filter(|&sign| sign <= 1)?;
                    let mut magnitude = Uint::ZERO;
                    for (word, limbs) in magnitude.0.iter_mut().zip(words[1..].chunks_exact(2)) {
                        *word = volas_numeric::state_words::decode_u64(limbs.try_into().ok()?)?;
                    }
                    if magnitude.bits() > SUM_BITS || (sign == 1 && magnitude == Uint::ZERO) { return None; }
                    *sum = Dyadic::new(magnitude, sign == 1);
                }
                Sums::Wide(sums)
            }
            _ => return None,
        };
        Some(Self { sums, bad, end })
    }
}

// Certify both rounding midpoints of a candidate using exact products and
// additions. A midpoint tie chooses the even significand.
#[inline(always)]
fn certify_quotient(hi: f64, lo: f64, divisor: f64) -> Option<f64> {
    let candidate = volas_numeric::ieee::mean_of_ordinary_words((hi, lo), divisor);
    if !candidate.is_normal() || candidate.abs() == f64::MAX { return None; }
    let mut remainder = Csum::from_parts(hi, lo, true);
    remainder.sub_prod(candidate, divisor);
    if !remainder.is_exact() { return None; }
    let residual = remainder.value();
    if residual == 0.0 { return Some(candidate); }
    let (neighbor, sign) = if residual > 0.0 { (candidate.next_up(), 1.0) } else { (candidate.next_down(), -1.0) };
    let half = (neighbor - candidate).abs() * 0.5;
    if half == 0.0 { return None; }
    remainder.sub_prod(sign * half, divisor);
    let distance = sign * remainder.value();
    (remainder.is_exact() && (distance < 0.0 || (distance == 0.0 && candidate.to_bits() & 1 == 0)))
        .then_some(candidate)
}

/// Exact finite convolution and the checkpoint layout used to continue it.
/// The raw source callback uses slots in source order and absolute row positions.
#[derive(Clone)]
pub struct FiniteComposition {
    parameters: [usize; 9],
    first: Box<LinearComposition>,
    base: Option<Box<LinearComposition>>,
}

#[derive(Clone)]
struct LinearComposition {
    numerator: Polynomial,
    divisor: Divisor,
    narrow_divisor: Option<f64>,
    incoming: [Coeff; ORDER],
    order: usize,
    lookback: usize,
    sources: usize,
}

impl FiniteComposition {
    fn new(kernel: Kernel, sources: usize, parameters: [usize; 9]) -> Option<Self> {
        Some(Self {
            parameters,
            first: Box::new(LinearComposition::new(kernel, sources)?),
            base: None,
        })
    }

    /// Two finite averages and their percentage difference. A one-row fast
    /// average supplies the original value for BIAS.
    pub fn percentage(fast: MaStage, slow: MaStage) -> Option<Self> {
        let (fast_kind, fast_period) = fast.finite_parts()?;
        let (slow_kind, slow_period) = slow.finite_parts()?;
        let mut composition = Self::new(Kernel::average(fast_kind, fast_period)?, 1, [
            6, fast_period, fast.parameters().1, slow_period, slow.parameters().1, 0, 0, 0, 0,
        ])?;
        composition.base = Some(Box::new(LinearComposition::new(Kernel::average(slow_kind, slow_period)?, 1)?));
        Some(composition)
    }

    /// Compose the two averages and, when supplied, a signal or histogram.
    pub fn difference(fast: MaStage, slow: MaStage, smooth: Option<MaStage>, histogram: bool) -> Option<Self> {
        let (fp, fm) = fast.parameters();
        let (sp, sm) = slow.parameters();
        let (op, om) = smooth.map_or((0, 0), MaStage::parameters);
        Self::new(Self::difference_kernel(fast, slow, smooth, histogram)?, 1,
            [1, fp, fm, sp, sm, op, om, usize::from(histogram), 0])
    }

    #[inline(never)]
    fn difference_kernel(fast: MaStage, slow: MaStage, smooth: Option<MaStage>, histogram: bool) -> Option<Kernel> {
        let stage = |stage: MaStage| {
            let (kind, period) = stage.finite_parts()?;
            Kernel::average(kind, period)
        };
        let mut legs = stage(fast)?;
        legs.combine_with(&mut stage(slow)?, true)?;
        let mut outer = match smooth {
            Some(smooth) => stage(smooth)?,
            None => Kernel::identity(),
        };
        if histogram {
            let mut identity = Kernel::identity();
            identity.combine_with(&mut outer, true)?;
            legs.convolve_with(&identity)?;
        } else {
            legs.convolve_with(&outer)?;
        }
        Some(legs)
    }

    /// The exact finite Hull moving average.
    pub fn hma(period: usize) -> Option<Self> {
        if period == 1 {
            return Self::new(Kernel::identity(), 1, [2, 1, 1, 1, 0, 0, 0, 0, 0]);
        }
        let (half, full, outer) = (period / 2, period, (period as f64).sqrt().round() as usize);
        let wma = |period| Kernel::average(FiniteKind::Wma, period);
        let mut fast = wma(half)?;
        for tap in fast.numerator.taps_mut() {
            tap.weight.magnitude.mul_word(2);
        }
        Self::new(fast.combine(wma(full)?, true)?.convolve(wma(outer)?)?, 1, [2, half, full, outer, 0, 0, 0, 0, 0])
    }

    /// Average of four finite simple moving averages.
    pub fn bbi([a, b, c, d]: [usize; 4]) -> Option<Self> {
        let sma = |period| Kernel::average(FiniteKind::Sma, period);
        let mut combined = sma(a)?.combine(sma(b)?, false)?.combine(sma(c)?, false)?.combine(sma(d)?, false)?;
        combined.divisor.mul_word(4);
        Self::new(combined, 1, [3, a, b, c, d, 0, 0, 0, 0])
    }

    /// DKX over the open, high, low and close slots in standard OHLC order.
    pub fn dkx(outer: Option<usize>) -> Option<Self> {
        let mut kernel = Kernel::average(FiniteKind::Wma, 20)?;
        if let Some(outer) = outer {
            kernel = kernel.convolve(Kernel::average(FiniteKind::Sma, outer)?)?;
        }
        kernel.divisor.mul_word(6);
        Self::new(kernel, 4, [4, outer.unwrap_or(0), 0, 0, 0, 0, 0, 0, 0])
    }

    pub(crate) fn parameters(&self) -> [usize; 9] { self.parameters }
    pub(crate) fn inputs(&self) -> usize { self.first.sources }
    pub(crate) const MAX_WORDS: usize = 2 * (HEADER + ORDER * WIDE_WORDS);

    /// Number of rows before the first full window.
    pub fn lookback(&self) -> usize {
        self.first.lookback.max(self.base.as_ref().map_or(0, |base| base.lookback))
    }

    /// Fixed checkpoint width in f64 words, including space for promotion.
    pub fn state_words(&self) -> usize {
        self.first.state_words() + self.base.as_deref().map_or(0, LinearComposition::state_words)
    }
}

impl LinearComposition {
    fn new(mut kernel: Kernel, sources: usize) -> Option<Self> {
        kernel.reduce();
        kernel.lookback.checked_add(kernel.order)?;
        let incoming = std::array::from_fn(|i| {
            if i < kernel.order { kernel.numerator.coefficient(i, kernel.order - i) } else { Coeff::ZERO }
        });
        Some(Self {
            numerator: kernel.numerator, divisor: kernel.divisor, narrow_divisor: kernel.divisor.narrow(),
            incoming, order: kernel.order, lookback: kernel.lookback, sources,
        })
    }

    fn state_words(&self) -> usize { HEADER + self.order * WIDE_WORDS }

    fn read(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<[f64; 4]> {
        count_work(self.sources, 0, 0);
        let mut values = [0.0; 4];
        for (slot, value) in values[..self.sources].iter_mut().enumerate() {
            *value = at(slot, row)?;
        }
        Some(values)
    }

    #[inline(always)]
    fn add(&self, state: &mut Checkpoint, j: usize, values: [f64; 4], weight: &Coeff) {
        if self.sources == 4 {
            // Read the four original dyadics from standard [O, H, L, C] slots
            // in DKX's accumulation order: C, C, C, L, O, H.
            state.accumulate(j, values[3], weight);
            state.accumulate(j, values[3], weight);
            state.accumulate(j, values[3], weight);
            state.accumulate(j, values[2], weight);
            state.accumulate(j, values[0], weight);
            state.accumulate(j, values[1], weight);
        } else {
            state.accumulate(j, values[0], weight);
        }
    }

    #[cold]
    fn demote(&self, state: &mut Checkpoint, incoming: [f64; 4]) {
        // Cancellation can make an endpoint fit even while the incoming
        // term forces its next update to promote. Require room for the
        // incoming contribution as well as the retained differences.
        let magnitude = if self.sources == 1 {
            incoming[0].abs()
        } else {
            3.0 * incoming[3].abs() + incoming[2].abs() + incoming[0].abs() + incoming[1].abs()
        };
        if self.incoming[..self.order].iter().all(|weight| {
            weight.narrow().is_some_and(|weight| magnitude * weight.abs() <= f64::MAX / 2.0)
        }) {
            state.demote(self.order);
        }
    }

    #[cold]
    #[inline(never)]
    fn cold(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<(Checkpoint, f64)> {
        let mut state = Checkpoint::empty();
        if self.order == 0 {
            let value = Self::identity_row(row, at, &mut state)?;
            return Some((state, value));
        }
        state.end = row.checked_add(1)?;
        let first = row.saturating_sub(self.lookback);
        let mut incoming = [0.0; 4];
        for source_row in first..=row {
            let values = self.read(source_row, at)?;
            incoming = values;
            if values.iter().all(|x| x.is_finite()) {
                let lag = row - source_row;
                for j in 0..self.order {
                    let weight = self.numerator.coefficient(lag + j, self.order - j);
                    self.add(&mut state, j, values, &weight);
                }
            } else {
                state.bad += 1;
            }
        }
        if row >= self.lookback && matches!(state.sums, Sums::Wide(_)) {
            self.demote(&mut state, incoming);
        }
        let value = state.project(self, row);
        Some((state, value))
    }

    fn identity_row(row: usize, at: &impl Fn(usize, usize) -> Option<f64>, state: &mut Checkpoint) -> Option<f64> {
        let value = at(0, row)?;
        state.end = row.checked_add(1)?;
        state.bad = usize::from(!value.is_finite());
        Some(value)
    }

    fn advance(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>, state: &mut Checkpoint) -> Option<f64> {
        if self.order == 0 {
            return Self::identity_row(row, at, state);
        }
        volas_numeric::fma_dispatch! {
            fn advance_projection[A: Fn(usize, usize) -> Option<f64>]::[A](
                composition: &LinearComposition, row: usize, at: &A, state: &mut Checkpoint,
            ) -> Option<f64> {
                state.end = row.checked_add(1)?;
                state.shift(composition.order);
                let incoming = composition.read(row, at)?;
                if incoming.iter().all(|x| x.is_finite()) {
                    for (j, weight) in composition.incoming[..composition.order].iter().enumerate() {
                        composition.add(state, j, incoming, weight);
                    }
                } else {
                    state.bad += 1;
                }
                let leaving_lag = composition.lookback + 1;
                let mut counted_leaving = false;
                for tap in composition.numerator.taps().iter().skip_while(|tap| tap.lag < composition.order) {
                    let lag = tap.lag - composition.order + 1;
                    let Some(source_row) = row.checked_sub(lag) else { break; };
                    let values = composition.read(source_row, at)?;
                    let finite = values.iter().all(|x| x.is_finite());
                    if finite {
                        composition.add(state, composition.order - 1, values, &tap.weight);
                    }
                    if lag == leaving_lag {
                        state.bad = state.bad.checked_sub(usize::from(!finite))?;
                        counted_leaving = true;
                    }
                }
                if let Some(leaving) = row.checked_sub(leaving_lag).filter(|_| !counted_leaving) {
                    let finite = composition.read(leaving, at)?.iter().all(|x| x.is_finite());
                    state.bad = state.bad.checked_sub(usize::from(!finite))?;
                }
                if row >= composition.lookback && matches!(state.sums, Sums::Wide(_)) {
                    composition.demote(state, incoming);
                }
                (state.bad <= (composition.lookback + 1).min(state.end)).then(|| state.project(composition, row))
            }
        }
        advance_projection(self, row, at, state)
    }

    /// Project IEEE infinities using the nonzero coefficients of this window.
    /// Finite contributions do not alter an infinite result.
    fn project_infinities(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<f64> {
        let first = row.checked_sub(self.lookback)?;
        let mut signs = 0;
        for i in first..=row {
            let coefficient = self.numerator.coefficient(row - i, self.order);
            if coefficient == Coeff::ZERO { continue; }
            for slot in 0..self.sources {
                let value = at(slot, i)?;
                if value.is_nan() { return Some(f64::NAN); }
                if value.is_infinite() {
                    signs |= if value.is_sign_negative() != coefficient.negative { 2 } else { 1 };
                }
            }
        }
        match signs {
            0 => self.cold(row, at).map(|(_, value)| value),
            1 => Some(f64::INFINITY),
            2 => Some(f64::NEG_INFINITY),
            _ => Some(f64::NAN),
        }
    }
}

impl FiniteComposition {
    fn positive_stage_class(row: usize, period: usize, input: &impl Fn(usize) -> Option<f64>) -> Option<f64> {
        let first = row.checked_sub(period - 1)?;
        let (mut pos, mut neg) = (false, false);
        for i in first..=row {
            let value = input(i)?;
            if value.is_nan() { return Some(f64::NAN); }
            if value.is_infinite() {
                if value.is_sign_negative() { neg = true; } else { pos = true; }
            }
        }
        Some(match (pos, neg) {
            (false, false) => 0.0,
            (true, false) => f64::INFINITY,
            (false, true) => f64::NEG_INFINITY,
            (true, true) => f64::NAN,
        })
    }

    pub(crate) fn project_infinities(&self, row: usize, at: impl Fn(usize, usize) -> Option<f64>) -> Option<f64> {
        let source = |i| at(0, i);
        let staged = match self.parameters[0] {
            1 => {
                let [_, fp, _, sp, _, op, _, histogram, _] = self.parameters;
                let diff = |t| {
                    let f = Self::positive_stage_class(t, fp, &source)?;
                    let s = Self::positive_stage_class(t, sp, &source)?;
                    Some(f - s)
                };
                if op == 0 {
                    Some(diff(row)?)
                } else {
                    let sig = Self::positive_stage_class(row, op, &diff)?;
                    Some(if histogram != 0 { diff(row)? - sig } else { sig })
                }
            }
            2 if self.parameters[2] > 1 => {
                let [_, half, full, outer, ..] = self.parameters;
                let diff = |t| {
                    let f = Self::positive_stage_class(t, half, &source)?;
                    let s = Self::positive_stage_class(t, full, &source)?;
                    Some(2.0 * f - s)
                };
                Some(Self::positive_stage_class(row, outer, &diff)?)
            }
            _ => None,
        };
        if let Some(value) = staged {
            return if value.is_finite() {
                self.first.cold(row, &at).map(|(_, v)| v)
            } else {
                Some(value)
            };
        }
        let fast = self.first.project_infinities(row, &at)?;
        match &self.base {
            Some(base) => Some(super::percent_oscillator::<false>(fast, base.project_infinities(row, &at)?)),
            None => Some(fast),
        }
    }

    fn cold(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<(Checkpoint, Option<Checkpoint>, f64)> {
        let (first, fast) = self.first.cold(row, at)?;
        if let Some(base) = &self.base {
            let (second, slow) = base.cold(row, at)?;
            let value = self.percentage_value(base, &first, &second, fast, slow);
            Some((first, Some(second), value))
        } else {
            Some((first, None, fast))
        }
    }

    fn percentage_value(
        &self, base: &LinearComposition, first: &Checkpoint, second: &Checkpoint, fast: f64, slow: f64,
    ) -> f64 {
        let threshold = volas_numeric::ieee::MOMENT_LOWEST;
        if !fast.is_nan() && !slow.is_nan()
            && (fast.is_infinite() || slow.is_infinite() || fast.abs() < threshold || slow.abs() < threshold)
        {
            let fast = first.wide_mean(&self.first);
            let slow = second.wide_mean(base);
            if slow.is_zero() { return 0.0; }
            return ((fast.combine(slow, |a, b| a - b) / slow) * Wide::of(100.0)).value();
        }
        super::percent_oscillator::<false>(fast, slow)
    }

    fn write(&self, first: &Checkpoint, second: Option<&Checkpoint>, words: &mut [f64]) {
        let (first_words, base_words) = words.split_at_mut(self.first.state_words());
        first.write(first_words, self.first.order);
        if let Some(base) = &self.base {
            second.expect("percentage has both activities").write(base_words, base.order);
        }
    }

    /// Rebuild the state through `row` from the original support.
    pub fn seed(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, next: &mut [f64],
    ) -> Result<Option<f64>> {
        if next.len() != self.state_words() { return Ok(None); }
        let Some((first, base, value)) = self.cold(row, &at) else { return Ok(None); };
        self.write(&first, base.as_ref(), next);
        Ok(Some(value))
    }

    /// Advance an admitted state ending at the preceding row. A refusal leaves `next` untouched.
    pub(crate) fn step(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, previous: &[f64], next: &mut [f64],
    ) -> Result<Option<f64>> {
        Ok(self.step_at(row, at, previous, next, false))
    }

    fn step_at(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, previous: &[f64], next: &mut [f64], rebased: bool,
    ) -> Option<f64> {
        if next.len() != self.state_words() || previous.len() != next.len() { return None; }
        let (first_words, base_words) = previous.split_at(self.first.state_words());
        let mut state = Checkpoint::read(first_words, self.first.order, self.first.lookback)?;
        let end = state.end;
        let offset = end.checked_sub(row)?;
        if offset != 0 && (!rebased || row <= self.lookback()) { return None; }
        let read = |slot, source: usize| at(slot, source.checked_sub(offset)?);
        let fast = self.first.advance(end, &read, &mut state)?;
        let (value, second) = if let Some(base) = &self.base {
            let mut second = Checkpoint::read(base_words, base.order, base.lookback)?;
            if second.end != end { return None; }
            let slow = base.advance(end, &read, &mut second)?;
            (self.percentage_value(base, &state, &second, fast, slow), Some(second))
        } else {
            (fast, None)
        };
        self.write(&state, second.as_ref(), next);
        Some(value)
    }

    pub(crate) fn series(
        &self,
        rows: usize,
        at: impl Fn(usize, usize) -> Option<f64>,
        workspace: &volas_core::materialization::AdmittedWorkspace,
    ) -> volas_core::Result<Vec<f64>> {
        let mut values = crate::pass::alloc_filled(workspace, rows, f64::NAN, 0)?;
        let mut state = Checkpoint::empty();
        let mut second = self.base.as_ref().map(|_| Checkpoint::empty());
        for (row, out) in values.iter_mut().enumerate() {
            let Some(fast) = self.first.advance(row, &at, &mut state) else {
                return Err(volas_core::VolasError::Value("finite composition source is incomplete".into()));
            };
            *out = match (&self.base, &mut second) {
                (Some(base), Some(second)) => {
                    let Some(slow) = base.advance(row, &at, second) else {
                        return Err(volas_core::VolasError::Value("finite composition source is incomplete".into()));
                    };
                    self.percentage_value(base, &state, second, fast, slow)
                }
                _ => fast,
            };
        }
        Ok(values)
    }

    /// Verify each carried branch against the original terms in its clock.
    #[doc(hidden)]
    pub fn admits(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, state: &[f64],
    ) -> bool {
        if state.len() != self.state_words() { return false; }
        let matches = |composition: &LinearComposition, words| {
            let Some(current) = Checkpoint::read(words, composition.order, composition.lookback) else { return false; };
            composition.cold(row, &at).is_some_and(|(expected, _)| current.matches(&expected, composition.order))
        };
        let (first, base) = state.split_at(self.first.state_words());
        matches(&self.first, first) && self.base.as_deref().is_none_or(|composition| matches(composition, base))
    }


}

#[inline]
fn count_work(reads: usize, rebuilds: usize, copies: usize) {
    #[cfg(test)]
    work_counter::record(reads, rebuilds, copies);
    #[cfg(volas_test_work)]
    if reads != 0 {
        volas_numeric::exact::work::count_projection_reads(reads);
    }
    #[cfg(not(any(test, volas_test_work)))]
    let _ = (reads, rebuilds, copies);
    #[cfg(all(not(test), volas_test_work))]
    let _ = (rebuilds, copies);
}

#[cfg(test)]
pub(crate) mod work_counter {
    thread_local! {
        static WORK: std::cell::Cell<Option<[usize; 3]>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn record(reads: usize, rebuilds: usize, copies: usize) {
        WORK.with(|work| {
            if let Some([r, b, c]) = work.get() {
                work.set(Some([r + reads, b + rebuilds, c + copies]));
            }
        });
    }

    /// Measure scalar reads, exact-state promotions, and checkpoint words copied.
    pub(crate) fn measure_finite_composition_work<T>(f: impl FnOnce() -> T) -> (T, [usize; 3]) {
        struct Restore(Option<[usize; 3]>);
        impl Drop for Restore {
            fn drop(&mut self) { WORK.set(self.0); }
        }
        let _restore = Restore(WORK.replace(Some([0; 3])));
        let result = f();
        (result, WORK.get().unwrap())
    }
}
