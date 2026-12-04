//! Lowered-scale carried recursions ([`Scaled`]), running totals ([`Total`],
//! [`totals`]), and `2⁶⁴`-rescaled homogeneous compositions ([`widened`],
//! [`rescaled`]).

/// `2⁻⁶⁴` and `2⁶⁴`, the powers used by [`lower`], [`raise`], [`Scaled`] and [`rescaled`].
pub(super) const LOWER: f64 = f64::from_bits((1023 - 64) << 52);
const RAISE: f64 = f64::from_bits((1023 + 64) << 52);

/// The lowered magnitude below which [`Scaled`] values are carried plainly again.
const BACK: f64 = f64::from_bits((1023 + 958) << 52);

/// `x` lowered by `2⁶⁴` — exactly, unless it is below `2⁻⁹⁵⁸` — for a value formed
/// from rows whose plain sums left the range; [`raise`] scales a result back.
#[inline(always)]
pub(crate) fn lower(x: f64) -> f64 {
    x * LOWER
}

/// `x` raised by `2⁶⁴`, the inverse of [`lower`].
#[inline(always)]
pub(crate) fn raise(x: f64) -> f64 {
    x * RAISE
}

/// Values of the price or volume scale carried through a recursion — a running total,
/// a line and the averages of it — whose operands are finite but whose values may pass
/// `1.8e308` and come back. They are carried plainly while every one is a number; from a
/// step whose plain values left the range they are carried lowered by `2⁶⁴` together
/// ([`lower`]), and raised again once every lowered value is below `2⁹⁵⁸` (its plain
/// value below `2¹⁰²²`). Each step rounds as unbounded arithmetic would (a lowered
/// operand below `2⁻⁹⁵⁸` aside, negligible beside values that passed the range), so a
/// plain value is the plain recursion's, bit for bit, wherever that held — at every
/// magnitude down to the subnormals — and a value is infinite only where it is itself
/// past the range. The carried state is the `N` words and the scale ([`Scaled::state`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scaled<const N: usize> {
    pub(super) words: [f64; N],
    pub(super) lowered: bool,
}

impl<const N: usize> Scaled<N> {
    /// The number of state words: the `N` values and the scale.
    pub(crate) const WORDS: usize = N + 1;

    /// Values carried plainly.
    #[inline(always)]
    pub(crate) fn plain(values: [f64; N]) -> Self {
        Scaled { words: values, lowered: false }
    }

    /// Values carried lowered by `2⁶⁴`: `lowered` is already formed in that scale.
    pub(crate) fn lowered(lowered: [f64; N]) -> Self {
        Scaled { words: lowered, lowered: true }
    }

    /// Whether the carried words are currently lowered by `2⁶⁴`.
    #[inline(always)]
    pub(crate) fn is_lowered(&self) -> bool {
        self.lowered
    }

    /// One step: the next values `next(prev, scale)` from the values as carried and the
    /// scale (`1` or `2⁻⁶⁴`) the step forms its new operands at. A plain step whose
    /// values are not all numbers, from values that are, is taken again lowered.
    #[inline(always)]
    pub(crate) fn advance(&mut self, next: impl Fn([f64; N], f64) -> [f64; N]) {
        if self.lowered {
            return self.advance_lowered(&next);
        }
        let values = next(self.words, 1.0);
        if values.iter().all(|v| v.is_finite()) {
            self.words = values;
        } else {
            self.leave(values, &next);
        }
    }

    /// A plain step whose values `values` are not all numbers.
    #[cold]
    #[inline(never)]
    fn leave(&mut self, values: [f64; N], next: &impl Fn([f64; N], f64) -> [f64; N]) {
        if self.words.iter().all(|w| w.is_finite()) {
            self.words = next(self.words.map(lower), LOWER);
            self.lowered = true;
        } else {
            self.words = values;
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_lowered(&mut self, next: &impl Fn([f64; N], f64) -> [f64; N]) {
        self.words = next(self.words, LOWER);
        if self.words.iter().all(|w| w.abs() < BACK) {
            self.words = self.words.map(raise);
            self.lowered = false;
        }
    }

    /// The values (infinite where one is past the range).
    #[inline(always)]
    pub(crate) fn values(&self) -> [f64; N] {
        if self.lowered { self.words.map(raise) } else { self.words }
    }

    /// A function `f` of degree 1 of the values (a difference of two), read at their
    /// scale: the lowered values' `f` raised, so only a result itself past the range is
    /// infinite.
    #[inline(always)]
    pub(crate) fn read(&self, f: impl Fn([f64; N]) -> f64) -> f64 {
        if self.lowered { raise(f(self.words)) } else { f(self.words) }
    }

    /// Read a scale-free expression directly from the carried values. The second
    /// argument tells a reader whether a threshold must use the lowered scale.
    #[inline(always)]
    pub(crate) fn read_scale_free<T>(&self, read: impl FnOnce([f64; N], bool) -> T) -> T {
        read(self.words, self.lowered)
    }

    /// Read a scale-invariant function directly from the carried values.
    #[inline(always)]
    pub(crate) fn read_unitless(&self, f: impl Fn([f64; N]) -> f64) -> f64 {
        f(self.words)
    }

    /// Append the state words: the values as carried, then the scale (`0` plain, `1`
    /// lowered).
    pub(crate) fn state(&self, out: &mut Vec<f64>) {
        out.extend_from_slice(&self.words);
        out.push(if self.lowered { 1.0 } else { 0.0 });
    }

    /// The state words followed by `rest` — a kernel's carried state.
    pub(crate) fn state_with(&self, rest: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(Self::WORDS + rest.len());
        self.state(&mut out);
        out.extend_from_slice(rest);
        out
    }

    /// Write the state words followed by `rest` into `next` (exactly that long).
    pub(crate) fn write_state(&self, rest: &[f64], next: &mut [f64]) {
        next[..N].copy_from_slice(&self.words);
        next[N] = if self.lowered { 1.0 } else { 0.0 };
        next[N + 1..].copy_from_slice(rest);
    }

    /// The values a state written by [`Scaled::state`] carries, from its first
    /// [`Scaled::WORDS`] words, with scale 0 for plain words or 1 for lowered words.
    /// `COMPLETE = true` requires finite words; `COMPLETE = false` admits raw IEEE words.
    pub(crate) fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        if COMPLETE && words.iter().any(|w| !w.is_finite()) {
            return None;
        }
        match *state.get(N)? {
            0.0 => Some(Scaled::plain(words)),
            1.0 => Some(Scaled::lowered(words)),
            _ => None,
        }
    }

    /// Complete-domain [`from_state_in`](Self::from_state_in): every carried word is finite.
    pub(crate) fn from_state(state: &[f64]) -> Option<Self> {
        Self::from_state_in::<true>(state)
    }

    /// [`from_state_in`](Self::from_state_in) for non-negative carried quantities (Wilder DM/TR,
    /// RSI gains/losses). Raw mode (`COMPLETE = false`) admits `+inf` and `NaN` while rejecting
    /// negative values including `-inf`.
    pub(crate) fn from_nonneg_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let scaled = Self::from_state_in::<COMPLETE>(state)?;
        scaled.words.iter().all(|&w| w >= 0.0 || (!COMPLETE && w.is_nan())).then_some(scaled)
    }

    /// [`from_state_in`](Self::from_state_in) allowing raw/unbounded IEEE words while still
    /// validating the scale flag (`0.0` or `1.0`).
    pub(crate) fn from_state_unbounded(state: &[f64]) -> Option<Self> {
        Self::from_state_in::<false>(state)
    }
}

/// A running total of the price or volume scale (OBV, AD, PVT, WAD, ASI): finite terms
/// whose total may pass `1.8e308` and come back ([`Scaled`]).
pub(crate) type Total = Scaled<1>;

impl Scaled<1> {
    /// The total of one term.
    #[inline(always)]
    pub(crate) fn of(term: f64) -> Self {
        Scaled::plain([term])
    }

    /// Add a term.
    #[inline(always)]
    pub(crate) fn add(&mut self, term: f64) {
        self.advance(|[total], scale| [total + term * scale]);
    }

    /// The total plus a term.
    #[inline(always)]
    pub(crate) fn plus(mut self, term: f64) -> Self {
        self.add(term);
        self
    }

    /// The total.
    #[inline(always)]
    pub(crate) fn value(&self) -> f64 {
        self.values()[0]
    }
}

/// A running total's batch pass over rows `0..n`: `out[0]` is `first`, `out[i]`
/// that plus the terms of rows `1..=i`, and the [`Total`] as of the last row. The pass
/// sums the `plain` terms as they are; an overflow on the way leaves an infinity or a
/// NaN in the sum for good, so only where the last total is not a number is it run again
/// on a [`Total`], each row adding its term by `tested` — the same values and state
/// wherever the plain sum held.
#[inline(always)]
pub(crate) fn totals(n: usize, first: f64, bounded: bool, plain: impl Fn(usize) -> f64, tested: impl Fn(&mut Total, usize)) -> (Vec<f64>, Total) {
    if n == 0 {
        return (Vec::new(), Total::of(first));
    }
    let mut out = Vec::with_capacity(n);
    let mut acc = first;
    out.push(acc);
    out.extend((1..n).map(|i| {
        acc += plain(i);
        acc
    }));
    if bounded || acc.is_finite() {
        return (out, Total::of(acc));
    }
    totals_tested(out, first, tested)
}

#[cold]
#[inline(never)]
fn totals_tested(mut out: Vec<f64>, first: f64, tested: impl Fn(&mut Total, usize)) -> (Vec<f64>, Total) {
    let mut acc = Total::of(first);
    for (i, o) in out.iter_mut().enumerate().skip(1) {
        tested(&mut acc, i);
        *o = acc.value();
    }
    (out, acc)
}

/// The value of a homogeneous composition `f` (of `degree` in its `reads`) whose plain
/// arithmetic was not finite: where every read is finite the arithmetic left the range
/// although the result need not — it is computed from the reads scaled into range
/// ([`rescaled`]); a non-finite read keeps its IEEE value `f(reads)` (the missing rule
/// of the caller decides what it means). Out of line: called only where the plain
/// value is not finite.
#[cold]
#[inline(never)]
pub(crate) fn widened<const K: usize>(reads: [f64; K], degree: i32, f: impl Fn([f64; K]) -> f64) -> f64 {
    if reads.iter().all(|x| x.is_finite()) { rescaled(reads, degree, f) } else { f(reads) }
}

/// The value of a homogeneous composition `f` of finite `reads` whose arithmetic left
/// the range although its result need not: `f` of the reads scaled by `2⁻⁶⁴` (an exact
/// scaling, every finite read stays finite and far from overflow), scaled back by its
/// `degree`. A read below `2⁻⁹⁵⁸` loses bits there, but it is negligible beside a read
/// large enough to overflow. Only a result that itself exceeds the range is infinite.
pub(crate) fn rescaled<const K: usize>(reads: [f64; K], degree: i32, f: impl Fn([f64; K]) -> f64) -> f64 {
    let back = if degree < 0 { LOWER } else { RAISE };
    (0..degree.unsigned_abs()).fold(f(reads.map(|x| x * LOWER)), |v, _| v * back)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_scale_exactly_across_range_boundary() {
        let mut total = Total::of(f64::MAX);
        total.add(f64::MAX);
        assert_eq!(total.value(), f64::INFINITY);
        let mut state = Vec::new();
        total.state(&mut state);
        assert_eq!(state[1], 1.0);
        let total = Total::from_state(&state).unwrap().plus(-f64::MAX);
        assert_eq!(total.value(), f64::MAX);
        // back below the range's top it is carried plainly again, its tiny terms exact
        let total = total.plus(-f64::MAX).plus(5e-324);
        assert_eq!((total.value(), total.values()), (5e-324, [5e-324]));
        let mut state = Vec::new();
        total.state(&mut state);
        assert_eq!(state, [5e-324, 0.0]);
        assert_eq!(Total::of(-0.0).value().to_bits(), (-0.0f64).to_bits());
        // a missing term stays missing at either scale
        assert!(Total::of(1.0).plus(f64::NAN).value().is_nan());
    }

    #[test]
    fn a_composition_past_the_range_is_formed_scaled_into_it() {
        let mean = |[a, b]: [f64; 2]| (a + b) / 2.0;
        assert_eq!(widened([f64::MAX, f64::MAX], 1, mean), f64::MAX);
        assert!(widened([f64::INFINITY, 1.0], 1, mean).is_infinite());
        assert!(widened([f64::NAN, 1.0], 1, mean).is_nan());
        assert_eq!(widened([f64::MAX, f64::MAX], 0, |[a, b]| (a + b) / (a + b)), 1.0);
        // a degree below zero scales back down
        assert_eq!(rescaled([2.0, 6.0], -1, |[a, b]| 1.0 / (a + b)), 0.125);
        assert_eq!(raise(lower(3.0)), 3.0);
    }
}
