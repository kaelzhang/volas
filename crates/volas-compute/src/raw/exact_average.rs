//! Reversible integer numerators for sliding averages of finite binary64 values.
//! Delegates exact fixed-limb arithmetic to `volas_numeric::moments::FixedNumerator`
//! and keeps only indicator-specific state-word framing, `average_factors`, and `RollingNumerator`.

use crate::state_words::Words;
use volas_numeric::moments::{FIXED_NUMERATOR_LIMBS, FixedNumerator};
use volas_numeric::quotient::fixed::FixedInt;
use volas_numeric::wide::Wide;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Numerator(FixedNumerator);

impl Numerator {
    pub(crate) const WORDS: usize = 2 * FIXED_NUMERATOR_LIMBS;

    pub(crate) fn try_expansion<'a>(
        &self, budget: &'a volas_numeric::SpillBudget,
    ) -> Result<volas_numeric::wide::WideExpansion<'a>, volas_numeric::SpillExhausted> {
        self.0.try_expansion(budget)
    }

    pub(crate) fn csum(self) -> volas_numeric::exact::Csum {
        self.0.csum()
    }

    pub(crate) fn matches_sum(&self, sum: volas_numeric::exact::Csum) -> bool {
        self.0.matches_sum(sum)
    }

    pub(crate) fn add_product(&mut self, value: f64, weight: usize) {
        self.0.add_product(value, weight);
    }

    pub(crate) fn add_wide_product(&mut self, value: Wide, weight: usize) {
        self.0.add_wide_product(value, weight);
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.0.add(other.0);
    }

    pub(crate) fn sub(&mut self, other: Self) {
        self.0.sub(other.0);
    }

    pub(crate) fn write(self, words: &mut [f64]) {
        let mut buf = [0u8; FixedNumerator::ENCODED_LEN];
        let ok = self.0.encode(&mut buf);
        debug_assert!(ok);
        for (chunk, pair) in buf.chunks_exact(8).zip(words.chunks_exact_mut(2)) {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte limb"));
            pair.copy_from_slice(&volas_numeric::state_words::encode_u64(word));
        }
    }

    pub(crate) fn read(words: Words<'_>) -> Option<Self> {
        let mut buf = [0u8; FixedNumerator::ENCODED_LEN];
        for (i, chunk) in buf.chunks_exact_mut(8).enumerate() {
            let word = volas_numeric::state_words::decode_u64(words.array(2 * i))?;
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        FixedNumerator::decode(&buf).map(Self)
    }

    pub(crate) fn signed_int(&self) -> FixedInt<FIXED_NUMERATOR_LIMBS> {
        self.0.signed_int()
    }

    pub(crate) fn wide(self) -> Wide {
        self.0.wide()
    }

    /// Divide in subnormal units and round once, including halfway cases.
    pub(crate) fn mean(self, factors: [usize; 2]) -> f64 {
        self.0.divide(factors[0] as u128 * factors[1] as u128)
    }

    pub(crate) fn divide(self, divisor: u128) -> f64 {
        self.0.divide(divisor)
    }
}

/// The exact finite leg of a contiguous oscillator. It advances directly
/// over the borrowed input alongside the original rounded batch values.
use crate::raw::indicators::FiniteKind;

/// Exact divisor factors for a complete finite moving-average window.
pub(crate) fn average_factors(kind: FiniteKind, period: usize) -> [usize; 2] {
    let half = period.div_ceil(2);
    match kind {
        FiniteKind::Sma => [period, 1],
        FiniteKind::Wma => [half, period + usize::from(period.is_multiple_of(2))],
        FiniteKind::Trima => [half, period / 2 + 1],
    }
}


pub(crate) struct RollingNumerator<'a> {
    source: &'a [f64],
    period: usize,
    kind: FiniteKind,
    total: Numerator,
    weighted: Numerator,
    left: Numerator,
    right: Numerator,
}

impl<'a> RollingNumerator<'a> {
    pub(crate) fn new(source: &'a [f64], period: usize, kind: Option<FiniteKind>) -> Option<Self> {
        kind.map(|kind| Self {
            source,
            period,
            kind,
            total: Numerator::default(),
            weighted: Numerator::default(),
            left: Numerator::default(),
            right: Numerator::default(),
        })
    }

    pub(crate) fn advance(&mut self, row: usize) -> Option<(Numerator, [usize; 2])> {
        let period = self.period;
        let half = period.div_ceil(2);
        let suffix = period - (half - 1);
        let incoming = self.source[row];
        if row >= period {
            let start = row - period;
            let outgoing = self.source[start];
            match self.kind {
                FiniteKind::Sma => {}
                FiniteKind::Wma => {
                    self.weighted.sub(self.total);
                    self.weighted.add_product(incoming, period);
                }
                FiniteKind::Trima => {
                    self.weighted.sub(self.left);
                    self.weighted.add(self.right);
                    self.weighted.add_product(incoming, 1);
                    self.left.add_product(-outgoing, 1);
                    self.left.add_product(self.source[start + half], 1);
                    if half > 1 {
                        self.right.add_product(-self.source[start + suffix], 1);
                        self.right.add_product(incoming, 1);
                    }
                }
            }
            self.total.add_product(-outgoing, 1);
        } else if self.kind == FiniteKind::Wma {
            self.weighted.add_product(incoming, row + 1);
        } else if self.kind == FiniteKind::Trima {
            self.weighted
                .add_product(incoming, (row + 1).min(period - row).min(half));
            if row < half {
                self.left.add_product(incoming, 1);
            }
            if row >= suffix {
                self.right.add_product(incoming, 1);
            }
        }
        self.total.add_product(incoming, 1);
        if row + 1 < period {
            return None;
        }
        let numerator = match self.kind {
            FiniteKind::Sma => self.total,
            FiniteKind::Wma | FiniteKind::Trima => self.weighted,
        };
        Some((numerator, average_factors(self.kind, period)))
    }
}
