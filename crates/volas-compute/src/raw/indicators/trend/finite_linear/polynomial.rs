//! Sparse difference polynomials for composing finite moving averages.

use super::{FiniteKind, trima_windows};
use super::coefficients::{Coeff, Divisor, Uint};

// Each lifted MA has at most four taps. Two legs share lag zero, so their
// difference has at most seven. The lifted identity has at most three taps
// and shares lag zero with the signal, leaving at most six histogram taps.
const TAPS: usize = 7 * 6;

#[derive(Clone, Copy)]
pub(super) struct Tap {
    pub(super) lag: usize,
    pub(super) weight: Coeff,
}

impl Tap {
    const ZERO: Self = Self { lag: 0, weight: Coeff::ZERO };
}

#[derive(Clone)]
pub(super) struct Polynomial {
    taps: [Tap; TAPS],
    len: usize,
}

impl Polynomial {
    fn empty() -> Self { Self { taps: [Tap::ZERO; TAPS], len: 0 } }

    pub(super) fn taps(&self) -> &[Tap] { &self.taps[..self.len] }

    pub(super) fn taps_mut(&mut self) -> &mut [Tap] { &mut self.taps[..self.len] }

    fn add(&mut self, lag: usize, weight: Coeff) {
        if weight == Coeff::ZERO { return; }
        match self.taps().binary_search_by_key(&lag, |tap| tap.lag) {
            Ok(i) => {
                self.taps[i].weight.add(&weight);
                if self.taps[i].weight == Coeff::ZERO {
                    self.taps.copy_within(i + 1..self.len, i);
                    self.len -= 1;
                }
            }
            Err(i) => {
                self.taps.copy_within(i..self.len, i + 1);
                self.taps[i] = Tap { lag, weight };
                self.len += 1;
            }
        }
    }

    fn accumulate(&mut self, other: &Self, factor: Coeff) {
        for tap in other.taps() {
            self.add(tap.lag, tap.weight.scaled(&factor.magnitude, factor.negative));
        }
    }

    fn times(&self, other: &Self) -> Option<Self> {
        let mut result = Self::empty();
        for a in self.taps() {
            for b in other.taps() {
                result.add(a.lag.checked_add(b.lag)?, a.weight.scaled(&b.weight.magnitude, b.weight.negative));
            }
        }
        Some(result)
    }

    fn difference(lag: usize) -> Self {
        let mut polynomial = Self::empty();
        polynomial.add(0, Coeff::ONE);
        polynomial.add(lag, Coeff::new(Uint::ONE, true));
        polynomial
    }

    // Divide by (1-z) only when the antiderivative is also sparse. In
    // particular, equal-normalization legs can cancel a pole of a signal.
    fn sparse_integral(&self) -> Option<Self> {
        let mut total = Coeff::ZERO;
        let mut result = Self::empty();
        for pair in self.taps().windows(2) {
            total.add(&pair[0].weight);
            if total != Coeff::ZERO {
                if result.len + (pair[1].lag - pair[0].lag).min(TAPS) > self.len { return None; }
                for lag in pair[0].lag..pair[1].lag {
                    result.add(lag, total);
                }
            }
        }
        if let Some(tap) = self.taps().last() { total.add(&tap.weight); }
        (total == Coeff::ZERO).then_some(result)
    }

    // The coefficient at lag l of Q(z)/(1-z)^order. For cold capture we
    // also evaluate its successive forward differences (lower orders).
    pub(super) fn coefficient(&self, lag: usize, order: usize) -> Coeff {
        let mut result = Coeff::ZERO;
        for tap in self.taps().iter().take_while(|tap| tap.lag <= lag) {
            let distance = (lag - tap.lag) as u64;
            let mut binomial = Divisor::ONE;
            for j in 1..order as u64 {
                // Each factor is <= usize::MAX because lag is at most
                // lookback + derivative and lookback + order was checked.
                binomial.mul_word(distance + j);
                binomial.div_word(j);
            }
            result.add(&tap.weight.scaled(&binomial, false));
        }
        result
    }
}

pub(super) struct Kernel {
    pub(super) numerator: Polynomial,
    pub(super) divisor: Divisor,
    pub(super) order: usize,
    pub(super) lookback: usize,
}

impl Kernel {
    pub(super) fn identity() -> Self {
        let mut numerator = Polynomial::empty();
        numerator.add(0, Coeff::ONE);
        Self { numerator, divisor: Divisor::ONE, order: 0, lookback: 0 }
    }

    pub(super) fn average(kind: FiniteKind, period: usize) -> Option<Self> {
        let lookback = period.checked_sub(1)?;
        let n = Divisor::from_word(period as u64);
        match kind {
            FiniteKind::Sma => Some(Self::sma(period)),
            FiniteKind::Wma => {
                let n1 = Divisor::from_word(period.checked_add(1)? as u64);
                let mut numerator = Polynomial::empty();
                numerator.add(0, Coeff::new(n, false));
                numerator.add(1, Coeff::new(n1, true));
                numerator.add(period + 1, Coeff::ONE);
                let mut divisor = n.mul(&n1);
                divisor.div_word(2);
                Some(Self { numerator, divisor, order: 2, lookback })
            }
            FiniteKind::Trima => Self::trima(period),
        }
    }

    fn sma(period: usize) -> Self {
        Self {
            numerator: Polynomial::difference(period),
            divisor: Divisor::from_word(period as u64),
            order: 1,
            lookback: period - 1,
        }
    }

    #[inline(never)]
    fn trima(period: usize) -> Option<Self> {
        let (a, b) = trima_windows(period);
        let mut inner = Self::sma(a);
        inner.convolve_with(&Self::sma(b))?;
        Some(inner)
    }

    fn lift(&mut self, order: usize) -> Option<()> {
        let diff = Polynomial::difference(1);
        for _ in self.order..order {
            self.numerator = self.numerator.times(&diff)?;
        }
        self.order = order;
        Some(())
    }

    pub(super) fn combine_with(&mut self, other: &mut Self, subtract: bool) -> Option<()> {
        let order = self.order.max(other.order);
        self.lift(order)?;
        other.lift(order)?;
        let gcd = self.divisor.gcd(other.divisor);
        let lhs = other.divisor.divided(gcd);
        let rhs = self.divisor.divided(gcd);
        let mut numerator = Polynomial::empty();
        numerator.accumulate(&self.numerator, Coeff::new(lhs, false));
        numerator.accumulate(&other.numerator, Coeff::new(rhs, subtract));
        self.numerator = numerator;
        self.divisor = self.divisor.mul(&lhs);
        self.lookback = self.lookback.max(other.lookback);
        Some(())
    }

    pub(super) fn combine(mut self, mut other: Self, subtract: bool) -> Option<Self> {
        self.combine_with(&mut other, subtract)?;
        Some(self)
    }

    pub(super) fn convolve_with(&mut self, other: &Self) -> Option<()> {
        self.lookback = self.lookback.checked_add(other.lookback)?;
        self.numerator = self.numerator.times(&other.numerator)?;
        self.divisor = self.divisor.mul(&other.divisor);
        self.order += other.order;
        Some(())
    }

    pub(super) fn convolve(mut self, other: Self) -> Option<Self> {
        self.convolve_with(&other)?;
        Some(self)
    }

    pub(super) fn reduce(&mut self) {
        let mut common = self.divisor;
        for tap in self.numerator.taps() {
            if common == Uint::ONE { break; }
            common = common.gcd(tap.weight.magnitude);
        }
        self.divisor = self.divisor.divided(common);
        for tap in self.numerator.taps_mut() {
            tap.weight.magnitude = tap.weight.magnitude.divided(common);
        }
        while self.order > 1 {
            let Some(integral) = self.numerator.sparse_integral() else { break; };
            self.numerator = integral;
            self.order -= 1;
        }
    }
}
