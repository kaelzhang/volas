//! Exact sums, compensated centers, and running moments.
//!
//! A sliding kernel keeps running sums — add the entering row, subtract the leaving
//! one — for ever. Two things go wrong with a plain `f64` accumulator, and this module
//! owns the fix for both:
//!
//! - **Rounding is kept for good.** Every add rounds, and the error stays in the sum
//!   after the row has left: after `1e20` enters and leaves, the window `[1, 2]` reads
//!   `0`, not `3`. A window's sum here is **exact**: its value is the correctly rounded
//!   exact sum of the window's terms — what `math.fsum` returns — however the window
//!   was reached.
//! - **A value depends on the whole history.** A running sum's words are a function of
//!   every row it has slid over — but its *value* is not: an exact sum is the window's
//!   own, so every value read from it (`value`, `mean`, the centred moments) is a
//!   function of the window's terms alone, whatever the words. A first-moment slide is
//!   therefore re-summed only where its compensation could not hold the sum. A
//!   **re-anchor** — recomputing the sums from the window's own rows at each row whose
//!   absolute position is a multiple of the window length `W` — is where a shifted
//!   second moment changes its shift (see "second moments" below), and guarded slides re-anchor there on every kernel; either way
//!   a re-anchoring costs `O(W)` once per `W` rows, amortized `O(1)` per row.
//!
//! **How a sum stays exact.** A [`Csum`] is two words, `sum + comp`, updated by
//! error-free transformations: each add splits `sum + x` into its rounded value and
//! its exact rounding error (TwoSum), and the error joins `comp`. The only add that can
//! round is that last one, `comp + e`, and it is **checked** — `(c − comp == e) && (c −
//! e == comp)` holds exactly when `c = comp + e` is exact (one of the two differences
//! is computed exactly by Sterbenz / Fast2Sum, so it equals the other operand only if
//! nothing was lost). So, by induction, while [`Csum::is_exact`] holds, `sum + comp` is
//! the exact sum of every term added and subtracted, and [`Csum::value`] rounds that
//! real number once: the correctly rounded window sum. When a check fails — terms whose
//! magnitudes differ by more than `comp` can hold beside `sum` (`1e35`, `1e20` and
//! `1.3` in one window), or an overflow — the sum is marked inexact, and the kernel
//! **re-anchors at that row**, as at a scheduled anchor: [`Csum::of`] re-sums the
//! window, and when even the fast form cannot hold that sum exactly it falls back to
//! an [`Exact`] expansion (Shewchuk's partials, `fsum`'s algorithm), which never
//! rounds. Its value is rounded once, correctly (with `fsum`'s half-even fix-up), and
//! kept as a canonical pair `(hi, lo)`: `hi` the correctly rounded sum and `lo` the
//! remainder, so the next row's reading and mean depend only on the exact sum. A sum
//! that still needs more than two words stays marked inexact, so every row re-sums
//! its window — `O(W)` per row — until the extreme term has left; ordinary data never
//! takes that path.
//!
//! Every value read is therefore a function of the window's terms alone: the batch
//! kernel, a resume from carried state, the live one-row step and a bounded series read
//! the same bits. When an add in the exact re-sum overflows, each expansion
//! word keeps its own binary exponent so later cancellation can expose even
//! a subnormal term.
//!
//! The absolute position is the row's place in the original series. A contiguous
//! slice keeps its rows' positions, so it anchors where the full series does. A carried
//! state holds its next row's position, so a resume anchors where a full computation
//! does — every path of a kernel does the same arithmetic on the same rows.

mod bounded;
mod center;
pub use bounded::SliceSum;
pub use center::{Center, Compensated, ExactDeviation, StepWeights};

#[cfg(any(test, feature = "test-work"))]
#[doc(hidden)]
pub mod work;

use crate::ieee::{compensated_add, mean_of_words, shift, shift_wide_exp, two_prod, two_sum};
use crate::partials::Partials;
use crate::wide::{
    Wide, expansion_power, grow_product, grow_wide, normalized_wide_words,
    quotient_at_midpoint, quotient_estimate, rounded_wide_words, wide_csum_words,
};

/// An exact sum of any number of `f64` terms: a nonoverlapping expansion (Shewchuk's
/// partials, the algorithm of Python's `math.fsum`), grown by error-free additions so
/// it never rounds. Non-finite terms are summed apart, IEEE-style (`fsum`'s rule:
/// NaN, or ±inf, or NaN for both infinities). Where an add overflows (where `fsum`
/// raises) each word retains a separate exponent.
#[derive(Clone, Debug, Default)]
pub struct Exact {
    /// Nonoverlapping words, increasing in magnitude.
    partials: Partials,
    /// The sum of the non-finite terms (`0` when there are none).
    special: f64,
    /// Present after a product or an overflowing addition, even if it sums to zero.
    wide: Option<Box<Partials<Wide>>>,
}

impl Exact {
    /// Correctly rounded sum of the terms already added.
    pub fn total(&self) -> f64 {
        if self.special != 0.0 || self.wide.is_some() {
            self.csum_words().0
        } else {
            Self::round(&self.partials).0
        }
    }

    /// Sum rounded directly to float32, including ties broken by a residual
    /// beyond the precision of the float64 result.
    pub fn total_f32(&self) -> f32 {
        if self.special != 0.0 {
            return self.special as f32;
        }
        let (hi, rest, power) = if let Some(words) = &self.wide {
            let power = expansion_power(words);
            let (hi, rest) = normalized_wide_words(words, power);
            (hi, rest, power)
        } else {
            let (hi, _, rest) = Self::round(&self.partials);
            (hi, rest, 0)
        };
        // Every float32 midpoint has an even float64 significand. Give an
        // inexact even result an odd significand on the side of the residual,
        // before restoring the exponent could erase that residual's sign.
        let odd = if hi.to_bits() & 1 == 0 && rest != 0.0 {
            if rest > 0.0 { hi.next_up() } else { hi.next_down() }
        } else {
            hi
        };
        shift_wide_exp(odd, power) as f32
    }

    /// Rounded sum with an extended exponent, including totals beyond `f64::MAX`.
    pub fn total_wide(&self) -> Wide {
        if self.special != 0.0 {
            return Wide::of(self.special);
        }
        match &self.wide {
            Some(partials) => rounded_wide_words(partials),
            None => Wide::of(Self::round(&self.partials).0),
        }
    }

    /// Divide the exact sum by the sample size, rounding the quotient once.
    /// A zero count returns NaN.
    pub fn mean(self, count: usize) -> f64 {
        self.divided_by(Wide::of(count as f64))
    }

    /// Correctly rounded sum of a slice in input order.
    pub fn sum_slice(xs: &[f64]) -> f64 {
        Self::of_slice(xs).total()
    }

    /// Correctly rounded mean of a slice, or NaN when empty.
    pub fn mean_slice(xs: &[f64]) -> f64 {
        Self::of_slice(xs).mean(xs.len())
    }

    /// Correctly rounded dot product of equal-length slices.
    pub fn dot_slice(xs: &[f64], ys: &[f64]) -> f64 {
        assert_eq!(xs.len(), ys.len());
        let mut sum = Self::default();
        for (&x, &y) in xs.iter().zip(ys) {
            sum.add_product(x, y);
        }
        sum.total()
    }

    fn of_slice(xs: &[f64]) -> Self {
        let mut sum = Self::default();
        for &x in xs {
            sum.add(x);
        }
        sum
    }

    pub(crate) fn from_wide_partials(partials: Partials<Wide>) -> Self {
        Self { wide: Some(Box::new(partials)), ..Self::default() }
    }

    #[cfg(test)]
    pub(crate) fn partials_spilled(&self) -> bool {
        self.partials.len() > crate::partials::INLINE
    }

    #[cfg(test)]
    pub(crate) fn partials_len(&self) -> usize {
        self.partials.len()
    }

    /// Add `x` exactly.
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.special += x;
            return;
        }
        if let Some(partials) = &mut self.wide {
            grow_wide(partials, Wide::of(x));
        } else if let Err(words) = self.grow(x) {
            let mut partials = Box::<Partials<Wide>>::default();
            for w in words {
                grow_wide(&mut partials, Wide::of(w));
            }
            self.wide = Some(partials);
        }
    }

    /// Add a product of finite floats without rounding its significand or
    /// restricting its exponent to the float64 range.
    #[cold]
    pub fn add_product(&mut self, a: f64, b: f64) {
        self.add_wide_product(Wide::of(a), Wide::of(b));
    }

    /// Add a product of significands with separate binary exponents.
    #[cold]
    pub fn add_wide_product(&mut self, a: Wide, b: Wide) {
        if a.is_finite() && b.is_finite() {
            grow_product(self.wide_terms(), a, b);
        } else {
            self.add(a.parts().0 * b.parts().0);
        }
    }

    fn wide_terms(&mut self) -> &mut Partials<Wide> {
        self.wide.get_or_insert_with(|| {
            let mut terms = Box::<Partials<Wide>>::default();
            for &word in self.partials.iter().filter(|&&word| word != 0.0) {
                terms.push(Wide::of(word));
            }
            terms
        })
    }

    /// Divide by a positive finite wide value and round the exact quotient to
    /// float64, including at the subnormal and overflow boundaries. An
    /// invalid divisor yields NaN.
    #[cold]
    #[inline(never)]
    pub fn divided_by(mut self, divisor: Wide) -> f64 {
        let sig = divisor.parts().0;
        if !sig.is_finite() || sig <= 0.0 {
            return f64::NAN;
        }
        self.divide_expansions(&[divisor])
    }

    /// Divide by an exact, positive expansion, or return None when the
    /// divisor is zero, negative or non-finite.
    #[cold]
    #[inline(never)]
    pub fn divided_by_exact(mut self, mut divisor: Self) -> Option<f64> {
        if divisor.special != 0.0 {
            return None;
        }
        let divisor = divisor.wide_terms();
        (divisor.last()?.parts().0 > 0.0).then(|| self.divide_expansions(divisor))
    }

    #[cold]
    #[inline(never)]
    fn divide_expansions(&mut self, divisor: &[Wide]) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        let terms = self.wide_terms();
        let Some(top) = terms.last() else { return 0.0 };
        let estimate = quotient_estimate(terms, top.parts().1, divisor);
        let mut residual = Vec::new();
        let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
        debug_assert!(
            rounded.is_infinite() || rounded == estimate
                || quotient_at_midpoint(terms, divisor, rounded, &mut residual) == rounded
        );
        rounded
    }

    /// Grow the expansion by `x` (Shewchuk's `GROW-EXPANSION`, as `fsum`). If an add
    /// overflows, the expansion is left empty and `Err` holds finite words whose exact
    /// sum is the old total plus `x`.
    fn grow(&mut self, mut x: f64) -> Result<(), Vec<f64>> {
        let mut i = 0;
        let partials: &mut [f64] = &mut self.partials;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            if !hi.is_finite() {
                return Err(self.take_overflowing_words(i, j, x, y));
            }
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        self.partials.truncate(i);
        self.partials.push(x);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn take_overflowing_words(&mut self, written: usize, current: usize, x: f64, y: f64) -> Vec<f64> {
        let mut words = self.partials[..written].to_vec();
        words.extend([x, y]);
        words.extend_from_slice(&self.partials[current + 1..]);
        self.partials.clear();
        words
    }

    /// `fsum`'s final rounding of the expansion `p` (round-half-even included):
    /// `(hi, n, lo)` with `sum(p) = hi + lo + sum(p[..n])` exactly and `hi` the
    /// correctly rounded sum.
    fn round(p: &[f64]) -> (f64, usize, f64) {
        let Some((&top, below)) = p.split_last() else { return (0.0, 0, 0.0) };
        let mut n = below.len();
        let mut hi = top;
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        // Half-even fix-up: a tie in the last add that the lower words break.
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
                lo -= y;
            }
        }
        (hi, n, lo)
    }

    /// The canonical words of the sum: `hi` the correctly rounded sum, `lo` the
    /// remainder rounded to nearest (nudged one ulp toward zero when that rounding
    /// would make `hi + lo` round away from `hi`), exact when `hi + lo` is the sum.
    pub fn csum_words(&self) -> (f64, f64, bool) {
        if self.special != 0.0 {
            return (self.special, 0.0, false);
        }
        if let Some(partials) = &self.wide {
            return wide_csum_words(partials);
        }
        self.narrow_words()
    }

    pub(crate) fn narrow_words(&self) -> (f64, f64, bool) {
        let (hi, n, rest) = Exact::round(&self.partials);
        let mut r = Exact::default();
        for &w in self.partials[..n].iter().chain([&rest]) {
            r.add(w);
        }
        let (mut lo, ..) = Exact::round(&r.partials);
        r.add(-lo);
        let exact = r.partials.iter().all(|&w| w == 0.0);
        if hi + lo != hi {
            lo = f64::from_bits(lo.to_bits() - 1); // one ulp toward zero
        }
        (hi, lo, exact)
    }
}

/// Something terms can be summed into: the fast checked [`Csum`] or the exact
/// [`Exact`] expansion. A kernel's re-summing helper is written once, generic over it,
/// and runs the fast form first.
pub trait Accumulator: Default {
    /// Add `x`.
    fn add(&mut self, x: f64);

    /// Add `a·b` as its rounded value and rounding error (by FMA). The caller
    /// supplies operands whose product and error fit in the float64 range.
    #[inline(always)]
    fn add_prod(&mut self, a: f64, b: f64) {
        let (product, error) = two_prod(a, b);
        self.add(product);
        self.add(error);
    }

    /// Read the accumulated sum rounded to float64.
    fn total(&self) -> f64;
}

/// A compensated running sum: two words `sum + comp` updated by error-free transforms,
/// with every rounding of `comp` detected (see the module docs). While
/// [`is_exact`](Self::is_exact) holds, `sum + comp` is the exact sum of every term; a
/// non-finite term or an overflow marks it inexact (and its value non-finite).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Csum {
    sum: f64,
    comp: f64,
    exact: bool,
}

impl Default for Csum {
    #[inline(always)]
    fn default() -> Self {
        Csum { sum: 0.0, comp: 0.0, exact: true }
    }
}

impl Accumulator for Csum {
    #[inline(always)]
    fn add(&mut self, x: f64) {
        Csum::add(self, x);
    }

    #[inline(always)]
    fn total(&self) -> f64 {
        self.value()
    }
}

impl Csum {
    /// The length of a compensated sum's state: `[sum, comp]`. A sum that is not exact
    /// is carried as `[sum, NaN]` — it is never read again, the next full window
    /// re-sums itself (see [`from_state`](Self::from_state)).
    pub const STATE: usize = 2;

    /// The exact sum of `terms`, added in order: the fast form when it holds the sum
    /// exactly (the common case), else the canonical pair of an [`Exact`] expansion
    /// (exact unless the sum needs more than two words — then marked inexact, its
    /// value still the correctly rounded sum).
    #[inline]
    pub fn of<I>(terms: I) -> Self
    where
        I: IntoIterator<Item = f64>,
        I::IntoIter: Clone,
    {
        let [s] = Csum::of_rows(terms.into_iter().map(|x| [x]));
        s
    }

    /// [`of`](Self::of) for `K` sums at once, from rows of `K` terms each — one pass
    /// over the rows in the common case. Out of line and cold: a kernel's slide calls it
    /// once per `W` rows at most (a second moment's anchor) or where a sum went inexact,
    /// so its loop stays small.
    #[cold]
    #[inline(never)]
    pub fn of_rows<const K: usize, I>(rows: I) -> [Self; K]
    where
        I: IntoIterator<Item = [f64; K]>,
        I::IntoIter: Clone,
    {
        let rows = rows.into_iter();
        let mut sums = [Csum::default(); K];
        #[cfg(any(test, feature = "test-work"))]
        let mut visited = 0usize;
        for t in rows.clone() {
            #[cfg(any(test, feature = "test-work"))]
            {
                visited += 1;
            }
            for (s, x) in sums.iter_mut().zip(t) {
                s.add(x);
            }
        }
        #[cfg(any(test, feature = "test-work"))]
        work::count_work(visited);
        for s in &mut sums {
            if s.exact {
                *s = s.canonical();
            }
        }
        if !sums.iter().all(Csum::is_exact) {
            resum_exactly(&mut sums, rows);
        }
        sums
    }

    /// The exact sums of a re-summing helper written once over [`Accumulator`]: `fast`
    /// its result with compensated sums, `slow` the same helper over [`Exact`]
    /// expansions — run only when a fast sum could not hold its sum exactly.
    #[inline]
    pub fn settle<const K: usize>(fast: [Csum; K], slow: impl FnOnce() -> [Exact; K]) -> [Self; K] {
        if fast.iter().all(Csum::is_exact) {
            return fast;
        }
        let slow = slow();
        std::array::from_fn(|k| if fast[k].exact { fast[k] } else { Self::from_exact(&slow[k]) })
    }

    /// Construct a compensated sum from already-canonical `(sum, comp, exact)` words.
    #[inline(always)]
    pub fn from_parts(sum: f64, comp: f64, exact: bool) -> Self {
        Csum { sum, comp, exact }
    }

    /// Read the rounded value and its remainder from an expansion.
    pub fn from_exact(expansion: &Exact) -> Self {
        let (sum, comp, exact) = expansion.csum_words();
        Self { sum, comp, exact }
    }

    /// Add `x`: TwoSum of `sum + x`, its exact error into `comp`, that add checked.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let (sum, comp, exact) = compensated_add(self.sum, self.comp, x);
        self.exact &= exact;
        self.sum = sum;
        self.comp = comp;
    }

    /// Subtract `x` (add `-x`).
    #[inline(always)]
    pub fn sub(&mut self, x: f64) {
        self.add(-x);
    }

    /// Drop the outgoing term before adding the incoming term.
    #[inline(always)]
    pub fn slide(&mut self, outgoing: f64, incoming: f64) {
        let (sum, comp, exact) = Self::slide_words(self.sum, self.comp, outgoing, incoming);
        self.sum = sum;
        self.comp = comp;
        self.exact &= exact;
    }

    /// The same slide over independently stored sum and error words.
    #[inline(always)]
    pub fn slide_words(sum: f64, comp: f64, outgoing: f64, incoming: f64) -> (f64, f64, bool) {
        let (sum, comp, dropped) = compensated_add(sum, comp, -outgoing);
        let (sum, comp, added) = compensated_add(sum, comp, incoming);
        (sum, comp, dropped & added)
    }

    /// Add another compensated sum — both its words, so none of its low-order bits is
    /// lost to rounding its value first. Exact only if `other` is.
    #[inline(always)]
    pub fn add_sum(&mut self, other: &Csum) {
        self.add_pair((other.sum, other.comp));
        self.exact &= other.exact;
    }

    /// Accumulate both words of a two-word term.
    #[inline(always)]
    pub fn add_pair(&mut self, (hi, lo): (f64, f64)) {
        self.add(hi);
        self.add(lo);
    }

    /// Add an exact expansion's canonical words. If two words cannot hold the
    /// expansion, the result is marked inexact and needs the original terms.
    pub fn add_exact(&mut self, other: &Exact) {
        self.add_sum(&Self::from_exact(other));
    }

    /// Subtract another compensated sum — both its words. Exact only if `other` is.
    #[inline(always)]
    pub fn sub_sum(&mut self, other: &Csum) {
        self.sub(other.sum);
        self.sub(other.comp);
        self.exact &= other.exact;
    }

    /// Add the exact product `a·b` (see [`Accumulator::add_prod`]).
    #[inline(always)]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        Accumulator::add_prod(self, a, b);
    }

    /// Subtract the exact product `a·b`.
    #[inline(always)]
    pub fn sub_prod(&mut self, a: f64, b: f64) {
        self.add_prod(-a, b);
    }

    /// Whether `sum + comp` is the exact sum of every term — else the window must be
    /// re-summed before it is read.
    #[inline(always)]
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// The canonical words `(hi, lo)` of the sum: `hi` its value, `lo` the remainder —
    /// exactly `sum + comp − hi` (TwoSum), so a function of the sum alone, not of how
    /// the two words split it.
    #[inline(always)]
    pub fn words(&self) -> (f64, f64) {
        two_sum(self.sum, self.comp)
    }

    /// The sum's value: `sum + comp`, rounded once — the correctly rounded exact sum
    /// when [`is_exact`](Self::is_exact) holds or the sum came from [`of`](Self::of).
    #[inline(always)]
    pub fn value(&self) -> f64 {
        self.sum + self.comp
    }

    /// Whether the rounded sum fits in float64.
    #[inline(always)]
    pub fn is_finite(&self) -> bool {
        self.value().is_finite()
    }

    /// Scale both words by `2^exp`, marking any lost bits or overflow as inexact.
    pub fn scaled(self, exp: i32) -> Self {
        let sum = shift(self.sum, exp);
        let comp = shift(self.comp, exp);
        let inverse = exp.saturating_neg();
        let exact = self.exact && (sum + comp).is_finite()
            && shift(sum, inverse) == self.sum && shift(comp, inverse) == self.comp;
        Self { sum, comp, exact }
    }

    /// The sum divided by `n`, from both its words: the quotient of the value, then
    /// corrected by the exact remainder (FMA) and the low word — so a window of `n`
    /// equal values has exactly that value as its mean, where `value() / n` can miss
    /// it by an ulp. The words are normalized first (TwoSum), so the result depends
    /// only on the sum they represent, not on how it was split.
    #[inline(always)]
    pub fn mean(&self, n: f64) -> f64 {
        mean_of_words(self.words(), n)
    }

    /// A sum from its state `[sum, comp]`; `None` unless exactly two words. It is exact
    /// when both words are finite (an inexact sum is written with a NaN low word).
    pub fn from_state(state: &[f64]) -> Option<Self> {
        let [sum, comp] = *state else { return None };
        Some(Self::from_state_words([sum, comp]))
    }

    fn from_state_words([sum, comp]: [f64; Self::STATE]) -> Self {
        Self { sum, comp, exact: sum.is_finite() && comp.is_finite() }
    }

    /// Canonicalize an exact sum to `(hi, lo)` (normalizing signed zero to `+0.0`),
    /// or mark an overflowing exact sum inexact as `(hi, 0.0, false)`.
    #[inline]
    pub fn canonical(self) -> Self {
        if !self.exact {
            return self;
        }
        let (hi, lo) = self.words();
        if !hi.is_finite() {
            Self { sum: hi, comp: 0.0, exact: false }
        } else if hi == 0.0 {
            Self::default()
        } else {
            Self { sum: hi, comp: lo, exact: true }
        }
    }

    /// The state `[sum, comp]` — canonical `(hi, lo)` for an
    /// exact finite sum, or `[sum, NaN]` for an inexact or overflowing sum.
    #[inline]
    pub fn state(&self) -> [f64; Self::STATE] {
        let s = self.canonical();
        [s.sum, if s.exact { s.comp } else { f64::NAN }]
    }
}

/// Two independent compensated sums with their words stored by component.
/// Keeping lanes together lets the compiler share arithmetic instructions.
#[derive(Default)]
pub struct CsumPair {
    sums: [f64; 2],
    errors: [f64; 2],
    inexact: [u64; 2],
}

impl CsumPair {
    #[inline(always)]
    pub fn add(&mut self, terms: [f64; 2]) {
        for (k, term) in terms.into_iter().enumerate() {
            let (sum, error, exact) = compensated_add(self.sums[k], self.errors[k], term);
            self.sums[k] = sum;
            self.errors[k] = error;
            self.inexact[k] |= if exact { 0 } else { u64::MAX };
        }
    }

    #[inline(always)]
    pub fn sub(&mut self, [a, b]: [f64; 2]) {
        self.add([-a, -b]);
    }

    /// Add one product to each lane, with the same range requirement as
    /// [`Accumulator::add_prod`].
    #[inline(always)]
    pub fn add_prod(&mut self, [a, b]: [f64; 2], [c, d]: [f64; 2]) {
        let (ac, ac_error) = two_prod(a, c);
        let (bd, bd_error) = two_prod(b, d);
        self.add([ac, bd]);
        self.add([ac_error, bd_error]);
    }

    /// Canonical compensated state for each lane.
    pub fn state(&self) -> [[f64; Csum::STATE]; 2] {
        self.components().map(|sum| sum.state())
    }

    /// Restore lane state, preserving whether the caller needs to rescan.
    pub fn from_state([a, b]: [[f64; Csum::STATE]; 2]) -> Self {
        let [a, b] = [a, b].map(Csum::from_state_words);
        Self {
            sums: [a.sum, b.sum],
            errors: [a.comp, b.comp],
            inexact: [a, b].map(|sum| if sum.is_exact() { 0 } else { u64::MAX }),
        }
    }

    #[inline(always)]
    pub fn mean(&self, n: f64) -> [f64; 2] {
        std::array::from_fn(|k| mean_of_words(two_sum(self.sums[k], self.errors[k]), n))
    }

    pub fn is_exact(&self) -> bool {
        (self.inexact[0] | self.inexact[1]) == 0
    }

    pub fn components(&self) -> [Csum; 2] {
        std::array::from_fn(|k| Csum {
            sum: self.sums[k],
            comp: self.errors[k],
            exact: self.inexact[k] == 0,
        })
    }
}

/// [`Csum::of_rows`]'s slow path: re-sum each inexact sum as an [`Exact`] expansion.
#[cold]
#[inline(never)]
fn resum_exactly<const K: usize>(sums: &mut [Csum; K], rows: impl Iterator<Item = [f64; K]> + Clone) {
    for (k, s) in sums.iter_mut().enumerate() {
        if !s.exact {
            let mut e = Exact::default();
            #[cfg(any(test, feature = "test-work"))]
            let mut visited = 0usize;
            for t in rows.clone() {
                #[cfg(any(test, feature = "test-work"))]
                {
                    visited += 1;
                }
                e.add(t[k]);
            }
            #[cfg(any(test, feature = "test-work"))]
            work::count_work(visited);
            *s = Csum::from_exact(&e);
        }
    }
}

// --- second moments from shifted data --------------------------------------------
//
// A variance, covariance or regression slope is a difference of raw moments —
// `Σx² − (Σx)²/n` — that cancels catastrophically when the window's level dwarfs its
// spread (at `12345.67` a variance of `1e-12` is pure rounding noise). The standard cure
// is to shift the data by a value `K` inside the window: the deviations `d = x − K` are
// of the window's own spread, so `Σd² − (Σd)²/n` carries no cancellation beyond a
// factor of the window length. The shift is the value at the window's **anchor row** —
// the row whose absolute position is the multiple of the window length `W` inside the
// window ([`shift_row`]): any `W` consecutive positions hold exactly one, a sliding sum
// re-anchors there already (and so rebuilds its sums with the new shift), and it is a
// function of the absolute position alone, so every path of a kernel shifts by the same
// value. `Σx` itself stays an exact sum (means and bands keep their exact values); the
// linear deviation `Σd = Σx − n·K` is taken from its exact words ([`deviation`]).
//
// Accuracy (`u = 2⁻⁵³`, `n` rows, `R` the window's range, `C` its exact centred sum of
// squares `Σ(x − x̄)²`, no deviation / square / product underflowing): each `d` and `d²`
// is rounded once (`≤ 3u·d²` together, as `|x − K| ≤ R`), their sum is exact (then
// rounded once), and `Σd` is within `2u|Σd| + 4u²n|K|` of exact — so the computed `C` is
// within `10·u·n·R² + 8u²·n·|K|·R + u|C|` of exact. Distinct doubles near `K` differ by
// at least `u·|K|` (a double's spacing exceeds `u` times its magnitude), so `u|K| ≤ R`,
// and a window spanning `R` has `C ≥ R²/2`: within `(36n + 2)·u` **relative**. A flat
// window has `d = 0` and `Σd = 0` exactly: `C` is exactly `0`. A covariance is bounded
// the same way against `sqrt(Cxx·Cyy)`.

/// The row (index into the rows of the series, row `i` at absolute position `pos`) whose
/// value shifts a `period`-row window ending at row `i`: its anchor row, the one whose
/// absolute position is a multiple of `period`. A window that starts before the series
/// does (the warm-up of a series whose first position is not a multiple) uses its first
/// row until the first anchor arrives (a re-anchoring row, which rebuilds the sums).
#[inline(always)]
pub fn shift_row(i: usize, pos: usize, period: usize) -> usize {
    i.saturating_sub(pos % period)
}

/// `Σx − n·K` from an exact sum `Σx`: its canonical words less the exact product `n·K`
/// ([`two_prod`]) — the deviations' sum without the cancellation of rounding `Σx`
/// first. Exactly `0` for `n` copies of `K`.
#[inline(always)]
pub fn deviation(sum: &Csum, n: f64, k: f64) -> f64 {
    let (hi, lo) = sum.words();
    let (p, e) = two_prod(n, k);
    (hi - p) + (lo - e)
}

/// A window's mean and centred sum of squares `Σ(x − x̄)²` from its exact sums `Σx`
/// and `Σ(x − k)²` — [`Csum::mean`] and [`centred`] from one normalization of `Σx`.
#[inline(always)]
pub fn spread(n: f64, sum: &Csum, k: f64, sum_sq: &Csum) -> (f64, f64) {
    let words = sum.words();
    let (p, e) = two_prod(n, k);
    let d = (words.0 - p) + (words.1 - e);
    (mean_of_words(words, n), sum_sq.value() - d * d / n)
}

/// The centred cross moment `Σ(a − ā)(b − b̄)` of a window of `n` rows from its exact
/// sums `Σa`, `Σb` (shifted by `ka`, `kb`) and the exact sum of the shifted products
/// `Σ(a − ka)(b − kb)`: `Σdadb − Σda·Σdb/n` (with `a = b`, the centred sum of squares).
#[inline(always)]
pub fn centred(n: f64, (sa, ka): (&Csum, f64), (sb, kb): (&Csum, f64), sum_dd: &Csum) -> f64 {
    sum_dd.value() - deviation(sa, n, ka) * deviation(sb, n, kb) / n
}

// --- second moments of a stateless window ----------------------------------------
//
// The pandas-style window API is a snapshot: a window's value depends on its values
// alone, never on where the series starts, so it cannot shift by an anchor row (whose
// position is absolute). Its variances come from exact `Σx` and an exact `Σx²` (each
// square split into its rounded value and its rounding error, summed apart), the
// centred difference `n·Σx² − (Σx)²` formed from their canonical words — a function of
// the window's exact sums only, so any slice or bounded frame reads the full
// computation's bits.

/// The per-row terms of an exact `[Σx, Σx²]`: `x`, and `x²` split into its rounded
/// value and its rounding error ([`two_prod`]) — summed apart, so the squares' sum is
/// exact and [`comoment`] can take a window's deviation from it.
#[inline(always)]
pub fn square_terms(x: f64) -> [f64; 3] {
    let (h, l) = two_prod(x, x);
    [x, h, l]
}

/// `2⁻⁴⁰`: below this fraction of its terms' magnitude a co-moment estimate is too
/// close to cancellation to trust, and [`comoment`] computes it exactly.
const COMOMENT_FILTER: f64 = 1.0 / 1_099_511_627_776.0;

/// `n·Σab − Σa·Σb` over a window of `n` rows — `n²` times its co-moment `Σ(a − ā)(b −
/// b̄)` (with `a = b`, `n²` times its sum of squared deviations) — from the window's
/// exact sums: `a` and `b` the canonical words of `Σa` and `Σb` ([`Csum::words`]; an
/// exact constant `c` is `(c, 0)`), and `Σab` as the total of `sab` (the products' sums
/// split as [`two_prod`] splits each product, or one exact sum).
///
/// The raw moments cancel: at a common offset of `12345` a variance of `1e-12` is lost
/// in rounding entirely. So the difference is formed from the sums' canonical words
/// ([`Csum::words`]): the high words' difference rounded once by FMA, plus the
/// low-order terms — within an ulp of itself plus `~2⁻¹⁰⁴` of the terms' magnitude —
/// and returned when it clears that magnitude by `2⁴⁰` (then it is within an ulp or
/// two of the exact value, and its sign is exact). Closer to cancellation it
/// is computed exactly, as an [`Exact`] sum of every partial product: a window whose
/// `a` or `b` is constant gives exactly `0`, never rounding noise. A function of the
/// exact sums only, so every path that reaches a window reads the same bits.
#[inline(always)]
pub fn comoment(n: f64, a: (f64, f64), b: (f64, f64), sab: &[Csum]) -> f64 {
    let (ah, al) = a;
    let (bh, bl) = b;
    let (ph, mut pl) = sab[0].words();
    for s in &sab[1..] {
        pl += s.value(); // the products' rounding errors: low-order already
    }
    // `n·ph − ah·bh` rounded once (FMA: `n·ph` exact inside it; `ah·bh` split exactly),
    // then the low-order terms, each a `2⁻⁵²` fraction of the magnitude, rounded apart.
    let (p2, e2) = two_prod(ah, bh);
    let head = n.mul_add(ph, -p2);
    let est = head + ((n * pl - e2) - ah.mul_add(bl, al * bh));
    if est.abs() > (n * ph).abs().max(p2.abs()) * COMOMENT_FILTER {
        return est;
    }
    comoment_exact(n, a, b, sab)
}

/// [`comoment`] near cancellation: every partial product of the canonical words,
/// summed exactly.
#[cold]
#[inline(never)]
pub fn comoment_exact(n: f64, (ah, al): (f64, f64), (bh, bl): (f64, f64), sab: &[Csum]) -> f64 {
    let mut exact = Exact::default();
    for (h, l) in sab.iter().map(Csum::words) {
        for w in [h, l] {
            let (p, e) = two_prod(n, w);
            exact.add(p);
            exact.add(e);
        }
    }
    for x in [ah, al] {
        for y in [bh, bl] {
            let (p, e) = two_prod(-x, y);
            exact.add(p);
            exact.add(e);
        }
    }
    Csum::from_exact(&exact).value()
}

impl Accumulator for Exact {
    #[inline]
    fn add(&mut self, x: f64) {
        Exact::add(self, x);
    }

    fn total(&self) -> f64 {
        Exact::total(self)
    }
}

/// Whether the row at absolute position `pos` re-anchors a running sum over a window
/// of `period` rows: its position is a multiple of the window length.
#[inline(always)]
pub fn anchors_at(pos: usize, period: usize) -> bool {
    period != 0 && pos.is_multiple_of(period)
}

/// The re-anchoring schedule of a running sum over `period`-row windows, row by row
/// from a given absolute position — [`anchors_at`] without a division per row.
#[derive(Clone, Copy, Debug)]
pub struct Anchors {
    period: usize,
    left: usize,
}

impl Anchors {
    /// The schedule for rows from absolute position `pos` on (`period > 0`).
    #[inline]
    pub fn from(pos: usize, period: usize) -> Self {
        let r = pos % period;
        Anchors { period, left: if r == 0 { 0 } else { period - r } }
    }

    /// Advance one row: whether it re-anchors ([`anchors_at`] of its position).
    #[inline(always)]
    pub fn step(&mut self) -> bool {
        let hit = self.left == 0;
        self.left = if hit { self.period - 1 } else { self.left - 1 };
        hit
    }
}

/// A compensated sliding mean over a series that arrives one value at a time from its
/// first finite value on — for fused kernels that smooth a line they produce
/// themselves. A `W`-row window: add the new value, drop the one `W` back, re-sum the
/// window where the sum went inexact, and read the mean once `W` values are in.
/// Bit-identical to `sma` over the same series.
#[derive(Clone, Copy, Debug)]
pub struct StreamMean<const W: usize> {
    ring: [f64; W],
    count: usize,
    sum: Csum,
    clean: bool,
}

impl<const W: usize> Default for StreamMean<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const W: usize> StreamMean<W> {
    /// No values yet.
    pub fn new() -> Self {
        StreamMean { ring: [0.0; W], count: 0, sum: Csum::default(), clean: true }
    }

    /// Take the next value. The mean once the window is full.
    #[inline(always)]
    pub fn push(&mut self, x: f64) -> Option<f64> {
        let slot = self.count % W;
        self.sum.add(x);
        if self.count >= W {
            self.sum.sub(self.ring[slot]);
        }
        self.ring[slot] = x;
        self.count += 1;
        if !self.sum.is_exact() {
            self.clean &= self.sum.value().is_finite();
            let m = self.count.min(W);
            self.sum = Csum::of((0..m).map(|k| self.ring[(self.count - m + k) % W]));
        }
        self.mean()
    }

    /// The current mean once the window is full.
    #[inline(always)]
    pub fn mean(&self) -> Option<f64> {
        (self.count >= W).then(|| self.sum.mean(W as f64))
    }

    /// Whether the sum never went non-finite (the fast path's validity).
    pub fn finite(&self) -> bool {
        self.clean && self.sum.value().is_finite()
    }
}

#[cfg(test)]
mod running_tests;

/// The terms of a window's `[Σx, Σ(x − k)²]` for the row value `x` under the shift `k`.
#[inline(always)]
pub fn shifted_terms(x: f64, k: f64) -> [f64; 2] {
    let d = x - k;
    [x, d * d]
}

#[cfg(test)]
mod tests;
