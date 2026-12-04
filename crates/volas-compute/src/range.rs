//! Window statistics whose running sums leave the `f64` range.
//!
//! A sliding kernel reads a window's mean and spread from running sums of its rows and
//! of their squares and products. Finite rows can carry those sums out of the range a
//! `f64` holds although the statistic itself is an ordinary number: the sum of two
//! values near `1.8e308` overflows while their mean does not; the squares of values
//! beyond `1.3e154` overflow, and those of deviations below `1.5e-162` underflow to
//! zero, while the standard deviation or the correlation they stand for is exact
//! arithmetic away. This module owns the one rule for all of them:
//!
//! - a reading is **trusted** while the centred second moment it comes from lies in
//!   `[2⁻⁹⁶⁰, +inf)` ([`trusted`]) — there every square and product of the window was
//!   formed with its full precision, or is too small beside the moment to matter;
//! - a moment below that is a **constant window** — whose reading stands — or a window
//!   whose deviations are too small to square: told apart by the window's level (a
//!   constant window at an ordinary level cannot hold a smaller deviation, [`level`])
//!   and else by its own rows ([`Flat`], amortized `O(1)` per row);
//! - a doubtful dispersion is read from **its own rows scaled by a power of two**
//!   ([`scaled`]), and scaled back by the statistic's degree. Means and signed
//!   moments that can expose small terms after cancellation keep each term's own
//!   exponent.
//!
//! The clean-data loops keep their arithmetic and settle nothing. A window is shifted by
//! one of its own rows — its anchor row — so a window whose shift is at an ordinary
//! [`level`] is read right as it is (an overflow shows in the sums, which the loops
//! check already). The loops only note, where they re-anchor, a shift below that level;
//! a pass that met one checks its inputs once ([`ordinary`]) and, unless they all are,
//! is run again by the careful pass, where everything above is out of line.
//!
//! The module also owns the rule for any other arithmetic that leaves the range on the
//! way to an ordinary result (`docs/indicator-inputs.md`, "Arithmetic that leaves the
//! float range on the way"): a composition formed from its operands scaled by an exact
//! power of two ([`fit`], [`fitted`], [`fitted_value`], [`rescaled`], [`widened`]), a
//! pass whose own values witness an overflow ([`compose`]), a running total kept lowered
//! ([`Total`], [`totals`]), and TA-Lib's absolute zero read at the price's scale
//! ([`negligible`]).

use volas_numeric::exact::Exact;
use volas_numeric::wide::{wide_mean, Wide};

pub(crate) mod amortized;
mod carried;
pub(crate) mod centered;
pub(crate) mod decay;
mod ratio;
#[cfg(test)]
pub(crate) mod work;
#[cfg(test)]
use volas_numeric::ieee::{shift, unbiased_exponent};

use carried::LOWER;
pub(crate) use carried::{Scaled, Total, lower, raise, totals, widened};
pub(crate) use ratio::{
    checked_ratio_product, percentages, product_ratio, ratio_product,
    ratio_product_needs_repair, repair_ratio_products, scaled_ratio_product,
    weighted_ratio_product,
};

/// Repair only windows that could not be read by the ordinary internal SMA.
#[cold]
#[inline(never)]
pub(crate) fn repair_wide_means(out: &mut [f64], period: usize, term: impl Fn(usize) -> Wide) {
    if period == 0 {
        return;
    }
    for (i, value) in out.iter_mut().enumerate().skip(period - 1) {
        if !value.is_finite() {
            *value = wide_mean((i + 1 - period..=i).map(&term), period).value();
        }
    }
}

/// `rows` divided by the binade of their largest magnitude (which lands in `[1, 2)`),
/// and that power of two.
pub(crate) fn scaled(rows: impl Iterator<Item = f64>) -> (Vec<f64>, f64) {
    let rows: Vec<f64> = rows.collect();
    #[cfg(test)]
    volas_numeric::exact::work::count_work(rows.len());
    let scale = volas_numeric::moments::sample_scale(rows.iter().copied());
    (rows.iter().map(|x| x / scale).collect(), scale)
}

/// The bits of `2⁻⁹⁶⁰`, the lowest trusted moment, and of `+inf`.
const LOWEST: u64 = (1023 - 960) << 52;
pub(super) const INFINITE: u64 = 0x7ff << 52;

/// Whether every value of `data` is zero or of a magnitude in `[2^low, 2^high]`. Within
/// `[2⁻³⁸⁰, 2⁴⁸⁰]` ([`ordinary`]) no square, product or sum of a window leaves the range
/// its precision holds in, and a moment below the trusted range is a constant window's:
/// the clean-data pass's readings are the careful pass's, bit for bit. A missing value
/// is not ordinary. Asked once per pass, and only by a pass one of whose windows was
/// shifted by a value below [`level`].
#[cold]
#[inline(never)]
pub(crate) fn within(data: &[f64], low: i32, high: i32) -> bool {
    let (low, high) = (power(low), power(high));
    data.chunks(64).all(|rows| rows.iter().fold(true, |all, &x| all & within_value(x, low, high)))
}

const fn power(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

#[inline(always)]
fn within_value(x: f64, low: f64, high: f64) -> bool {
    (x == 0.0) | (low..=high).contains(&x.abs())
}

/// [`within`] `[2⁻³⁸⁰, 2⁴⁸⁰]`.
pub(crate) fn ordinary(data: &[f64]) -> bool {
    const LOW: i32 = -380;
    const HIGH: i32 = 480;
    if let [x] = data { within_value(*x, power(LOW), power(HIGH)) } else { within(data, LOW, HIGH) }
}

/// Whether a centred second moment read from running sums is in the trusted range
/// `[2⁻⁹⁶⁰, +inf)` (see the module docs): one comparison; false for a zero, a
/// negative, an infinite and a NaN moment alike.
#[inline(always)]
pub(crate) fn trusted(moment: f64) -> bool {
    moment.to_bits().wrapping_sub(LOWEST) < INFINITE - LOWEST
}

/// Whether a window anchored at `k` is at an ordinary level, `|k| >= 2⁻³⁸⁰`: two
/// distinct values there differ by at least `2⁻⁴³³`, whose square is far inside the
/// trusted range — so a moment below it is the moment of a constant window.
#[inline]
pub(crate) fn level(k: f64) -> bool {
    k.abs() >= f64::from_bits((1023 - 380) << 52)
}

/// Whether the rows of a window, down to its first row `start`, all pass `same` — a
/// constant window — followed row by row: asked at consecutive rows for the same `key`
/// it tests the entering row only, else it scans the window once.
#[derive(Default)]
pub(crate) struct Flat {
    key: u64,
    next: usize,
    from: usize,
}

impl Flat {
    /// Whether rows `start..=i` all pass `same`; `key` names what they are compared with.
    pub(crate) fn window(&mut self, i: usize, start: usize, key: f64, same: impl Fn(usize) -> bool) -> bool {
        if self.key != key.to_bits() || self.next != i {
            self.from = i + 1;
            while self.from > start && same(self.from - 1) {
                self.from -= 1;
            }
        } else if !same(i) {
            self.from = i + 1;
        }
        self.key = key.to_bits();
        self.next = i + 1;
        self.from <= start
    }

    /// Whether the `period` rows ending at `i` all equal `k`.
    pub(crate) fn equal(&mut self, i: usize, period: usize, k: f64, row: impl Fn(usize) -> f64) -> bool {
        self.window(i, (i + 1).saturating_sub(period), k, |j| row(j) == k)
    }
}

/// Whether a window whose finite moment about `k` read below the trusted range is a
/// constant one: by its level, else by its rows (`rows`, see [`Flat`]).
#[inline]
pub(crate) fn constant(k: f64, rows: impl FnOnce() -> bool) -> bool {
    level(k) || rows()
}

/// The mean `Σ weight·value / n` of a window from its exact sum, or — where finite rows
/// carried that sum past the range — from the window's own `rows` (`(weight, value)`).
#[inline(always)]
pub(crate) fn mean<R: Iterator<Item = (f64, f64)>>(sum: &volas_numeric::exact::Csum, n: f64, rows: impl FnOnce() -> R) -> f64 {
    let mean = sum.mean(n);
    // Self-subtraction is zero exactly for a finite mean.
    #[allow(clippy::eq_op)]
    if mean - mean == 0.0 { mean } else { mean_of(rows(), n) }
}

/// Read a weighted sum from its original factors and divide before rounding.
#[cold]
#[inline(never)]
pub(crate) fn mean_of(rows: impl Iterator<Item = (f64, f64)>, n: f64) -> f64 {
    let mut sum = Exact::default();
    #[cfg(test)]
    let mut visited = 0usize;
    for (w, v) in rows {
        #[cfg(test)]
        {
            visited += 1;
        }
        sum.add_product(w, v);
    }
    #[cfg(test)]
    volas_numeric::exact::work::count_work(visited);
    sum.divided_by(Wide::of(n))
}

/// A batch of plain mean read-outs is valid only if every complete window
/// produced a finite mean. Exact accumulator words can overflow when joined,
/// then become finite again when a large term leaves. Check the written means
/// together to keep the per-row arithmetic free of that guard.
#[inline(never)]
pub(crate) fn finite_means(out: &[f64], first: usize) -> bool {
    !volas_core::missing::any_missing(&out[first.min(out.len())..])
}

/// TA-Lib's zero test `|x| < 1e-14` (`TA_IS_ZERO`) on a quantity `x` of the price scale
/// at a bar whose prices are of magnitude `level` — a sum of true ranges decayed by
/// Wilder's smoothing, which never reaches an exact zero. At levels of magnitude `>= 1`
/// it is TA-Lib's own test, bit for bit; below, the bound scales with the level
/// (`1e-14·|level|`), so prices scaled by a power of two below 1 are decided alike at
/// every scale. A zero is negligible at every level, a NaN never is (TA-Lib's
/// unordered comparison); a NaN level reads as TA-Lib's. Quantities computed exactly
/// (a bar's range, an exact window sum) test their zero exactly instead.
#[inline(always)]
pub(crate) fn negligible(x: f64, level: f64) -> bool {
    x.abs() < TA_ZERO && negligible_below(x.abs(), level)
}

/// TA-Lib's absolute zero bound, `TA_IS_ZERO`'s `0.00000000000001`.
const TA_ZERO: f64 = 1e-14;

/// [`negligible`] for `|x| < 1e-14`: whether it is below the bound at `level`.
#[cold]
fn negligible_below(x: f64, level: f64) -> bool {
    x == 0.0 || x < TA_ZERO * level.abs().min(1.0)
}

/// A pass of a composition over rows `0..n` — a linear form of its operands (an
/// average, a pivot level, a weighted mean), non-finite wherever an operand is —
/// missing (NaN) in the warm-up rows before `start` and `plain(i)`, its expression,
/// from there. The values are their own witness, followed as a maximum of their
/// magnitudes beside the writes (no extra pass, no per-row branch); only a pass that
/// wrote a value that is not finite forms those values again by `wide(i)` ([`settle`]).
/// Wherever the plain value is finite it is the result, bit for bit. The batch form of a
/// composition whose scalar form tests each value.
#[inline(always)]
pub(crate) fn compose(n: usize, start: usize, bounded: bool, plain: impl Fn(usize) -> f64, wide: impl Fn(usize) -> f64) -> Vec<f64> {
    if bounded { compose_rows(n, start, plain) } else { compose_top(n, start, plain, wide).0 }
}

/// [`compose`], and the largest magnitude of its plain values from `start` (`+inf` where
/// one was not finite) — a bound its caller's later arithmetic on them may rest on.
#[inline(always)]
pub(crate) fn compose_top(n: usize, start: usize, plain: impl Fn(usize) -> f64, wide: impl Fn(usize) -> f64) -> (Vec<f64>, f64) {
    // This explicit bound also proves every row's index from `start` in range.
    if start >= n {
        return (vec![f64::NAN; n], 0.0);
    }
    let mut maximum = 0_u64;
    let mut out = compose_rows(n, start, |i| {
        let value = plain(i);
        maximum = maximum.max(value.abs().to_bits());
        value
    });
    if maximum >= f64::INFINITY.to_bits() {
        settle(&mut out, start, wide);
        return (out, f64::INFINITY);
    }
    (out, f64::from_bits(maximum))
}

#[inline(always)]
pub(crate) fn compose_rows(n: usize, start: usize, value: impl FnMut(usize) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    out.extend(std::iter::repeat_n(f64::NAN, start.min(n)));
    out.extend((start..n).map(value));
    out
}

/// The values from `start` of a pass that wrote one that is not finite, formed again
/// where they are not: `wide(i)` (a composition of the row's finite operands scaled into
/// range, or its IEEE value where an operand is not finite — [`widened`] — which a pass
/// over original inputs reads as missing, [`crate::missing::term`]). Out of line: a pass
/// calls it only where it saw such a value.
#[cold]
#[inline(never)]
pub(crate) fn settle(out: &mut [f64], start: usize, wide: impl Fn(usize) -> f64) {
    for (i, v) in out.iter_mut().enumerate().skip(start) {
        if !v.is_finite() {
            *v = wide(i);
        }
    }
}

/// The arithmetic midpoint of two values. Preserve the plain expression and its
/// rounding unless a same-sign sum overflows. With an infinite operand the half-sum
/// keeps its IEEE infinity; NaN sums keep their existing value.
#[inline]
pub(crate) fn midpoint(a: f64, b: f64) -> f64 {
    midpoint_with::<false>(a, b)
}

/// The same midpoint with the sum already proven in range when `BOUNDED` is true.
#[inline(always)]
pub(crate) fn midpoint_with<const BOUNDED: bool>(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if !BOUNDED && sum.is_infinite() { midpoint_halves(a, b) } else { sum * 0.5 }
}

#[cold]
#[inline(never)]
fn midpoint_halves(a: f64, b: f64) -> f64 {
    a * 0.5 + b * 0.5
}

/// Mean of an ordered sum that exceeded float64. Carry the exponent of
/// each subtotal so a cancellation can expose a small subsequent input.
#[cold]
#[inline(never)]
pub(crate) fn wide_ordered_mean(rows: impl Iterator<Item = f64>, n: f64) -> f64 {
    (rows.map(Wide::of).fold(Wide::of(0.0), |a, b| a + b) / Wide::of(n)).value()
}

/// The exact scale `2⁻ᵏ` (`2ᵏ >= terms`) that fits a sum of `terms` finite values into
/// the range: scaled by it, no such sum overflows. The scaling is exact wherever a
/// scaled value is a normal number — every value of magnitude at least `2^(k−1022)`
/// (`2⁻¹⁰¹⁸` for 16 terms) or zero — so a composition of degree 0 in its operands (a
/// ratio of differences or of window sums, a range-normalised flow), formed from them
/// [`fitted`], is its plain arithmetic's value bit for bit and needs no check.
#[inline(always)]
pub(crate) const fn fit(terms: usize) -> f64 {
    let k = (usize::BITS - terms.saturating_sub(1).leading_zeros()) as u64;
    f64::from_bits((1023 - k) << 52)
}

/// Recover a window of differences from its original operands. Each component
/// contains at most two price terms per row. Return the exact sums and the common
/// power-of-two factor, so a caller can read a ratio without rounding either
/// sum back to infinity.
#[cold]
#[inline(never)]
pub(crate) fn difference_sums<const K: usize>(
    rows: std::ops::RangeInclusive<usize>,
    term: impl Fn(usize, f64) -> [f64; K],
) -> ([volas_numeric::exact::Csum; K], f64) {
    let scale = fit(rows.clone().count().saturating_mul(2));
    let sums = volas_numeric::exact::Csum::of_rows(rows.map(|i| term(i, scale)));
    (sums, scale)
}

/// `reads` scaled by [`fit`]`(TERMS)`.
#[inline(always)]
pub(crate) fn fitted<const TERMS: usize, const K: usize>(reads: [f64; K]) -> [f64; K] {
    let scale = const { fit(TERMS) };
    reads.map(|x| x * scale)
}

/// A product admitted to a plain running sum. A subnormal product of two
/// nonzero operands may have lost precision or rounded to zero. Mark it for
/// recovery from the original operands, just as an overflowing product is.
#[inline(always)]
pub(crate) fn checked_product(a: f64, b: f64) -> f64 {
    let product = a * b;
    if product_needs_recovery(product, a, b) {
        f64::NAN
    } else {
        product
    }
}

/// Whether a subnormal or rounded-to-zero product needs its original factors.
#[inline(always)]
pub(crate) fn product_needs_recovery(product: f64, a: f64, b: f64) -> bool {
    product.abs() < f64::MIN_POSITIVE && a != 0.0 && b != 0.0
}

/// Above this binade, even the largest subnormal term is less than half an ulp.
pub(crate) const WEIGHTED_FLOOR: f64 = f64::from_bits((1023 - 968) << 52);

/// Evaluate a short dot product in its original order, rounding to float64
/// only after the terms have been added at their own binary scales.
#[cold]
#[inline(never)]
pub(crate) fn wide_dot(terms: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    terms.into_iter()
        .fold(Wide::of(0.0), |sum, (weight, value)| sum + Wide::of(weight) * Wide::of(value))
        .value()
}

/// Read a scale-free statistic of two differences, preserving each formula's
/// operation order. A finite quotient does not prove the differences fit.
#[inline(always)]
pub(crate) fn read_span(reads: [f64; 3], delta: f64, width: f64, read: impl Fn(f64, f64) -> f64) -> f64 {
    if (width.abs() == f64::INFINITY) | (delta.abs() == f64::INFINITY) {
        widened(reads, 0, |[value, hi, lo]| read(value - lo, hi - lo))
    } else {
        read(delta, width)
    }
}

/// A composition `f` linear in its `reads` whose intermediates' coefficients sum to at
/// most `TERMS` (a weighted mean, a band level): formed from the reads [`fitted`] and
/// scaled back, so no intermediate of finite reads overflows and only a value that
/// itself exceeds the range is infinite — with no check. Bit for bit the plain
/// arithmetic's value wherever the fitted reads, intermediates and value are normal
/// numbers or zero (magnitudes of at least `2^(k−1022)`, [`fit`]).
#[inline(always)]
pub(crate) fn fitted_value<const TERMS: usize, const K: usize>(reads: [f64; K], f: impl Fn([f64; K]) -> f64) -> f64 {
    f(fitted::<TERMS, K>(reads)) * const { 1.0 / fit(TERMS) }
}

/// Preserve exact cancellation of opposite equal-weight terms in a finite
/// symmetric mean. Compare their bits to leave constant signed zeros alone.
#[inline(always)]
pub(crate) fn symmetric_four_mean(rows: [f64; 4], plain: impl Fn([f64; 4]) -> f64,
    can_cancel: impl Fn(f64) -> bool) -> f64 {
    let [a, b, c, d] = rows;
    let value = plain(rows);
    let sign = (-0.0f64).to_bits();
    if ((a.to_bits() ^ d.to_bits()) == sign) & ((b.to_bits() ^ c.to_bits()) == sign) & can_cancel(value) {
        0.0
    } else {
        value
    }
}

/// Recover a four-term symmetric mean after an intermediate overflows.
#[cold]
#[inline(never)]
pub(crate) fn symmetric_four_mean_wide(rows: [f64; 4], plain: impl Fn([f64; 4]) -> f64) -> f64 {
    recover_weighted_mean(rows, [1., 2., 2., 1.], 6, |rows| fitted_value::<6, 4>(rows, plain))
}

/// Recover cancellation before rounding the weighted mean. A one-sided
/// window keeps the rounding order of its fitted expression.
#[cold]
pub(crate) fn recover_weighted_mean<const K: usize>(rows: [f64; K], weights: [f64; K], divisor: usize,
    fitted: impl FnOnce([f64; K]) -> f64) -> f64 {
    if rows.iter().all(|x| x.is_finite()) && rows.iter().any(|&x| x > 0.0) && rows.iter().any(|&x| x < 0.0) {
        mean_of(weights.into_iter().zip(rows), divisor as f64)
    } else {
        fitted(rows)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn zero_wide_moment_projects_to_zero_in_native_units() {
        use super::amortized::variance_from_moment;
        use volas_numeric::wide::Wide;

        let zero = variance_from_moment(Wide::of(0.0), 2, 1, 1, &|var, _| var.sqrt());
        assert_eq!(zero.to_bits(), 0.0_f64.to_bits());
    }


    #[test]
    fn an_all_zero_window_needs_no_binary_shift_for_its_center() {
        let (power, center) = super::amortized::window_scaled_center([-0.0, 0.0].into_iter(), 2.0);
        assert_eq!(power, 0);
        assert_eq!(center.deviation(0.0).to_bits(), 0.0_f64.to_bits());
    }
    use super::*;

    #[test]
    fn a_moment_is_trusted_from_the_lowest_up_to_infinity() {
        let lowest = 2f64.powi(-960);
        for (moment, want) in [(lowest, true), (1.0, true), (f64::MAX, true), (lowest / 2.0, false), (0.0, false), (-0.0, false),
            (-1.0, false), (f64::INFINITY, false), (f64::NEG_INFINITY, false), (f64::NAN, false), (-f64::NAN, false), (5e-324, false)] {
            assert_eq!(trusted(moment), want, "{moment}");
        }
        assert!(level(2f64.powi(-380)) && level(-1.0) && !level(2f64.powi(-381)) && !level(0.0));
    }

    #[test]
    fn ordinary_values_are_zero_or_within_the_magnitudes() {
        assert!(ordinary(&[0.0, -0.0, 1.0, -3e100, 2f64.powi(-380), 2f64.powi(480)]) && ordinary(&[]));
        for odd in [1e-200, -1e200, f64::NAN, f64::INFINITY, 5e-324] {
            let mut rows = vec![1.0; 200];
            rows[130] = odd;
            assert!(!ordinary(&rows), "{odd}");
        }
        assert!(within(&[1e-50, 0.0], -200, 200) && !within(&[1e-70], -200, 200));
    }

    #[test]
    fn a_flat_run_is_followed_row_by_row() {
        let rows = [0.0, 0.0, 0.0, 1e-200, 0.0, 0.0, 0.0, 0.0];
        let mut run = Flat::default();
        let got: Vec<bool> = (0..rows.len()).map(|i| run.equal(i, 3, 0.0, |j| rows[j])).collect();
        assert_eq!(got, [true, true, true, false, false, false, true, true]);
        // asked out of order, or for another value, it scans the window again
        assert!(Flat::default().equal(7, 3, 0.0, |j| rows[j]) && !Flat::default().equal(5, 3, 0.0, |j| rows[j]));
        assert!(run.equal(3, 1, 1e-200, |j| rows[j]) && !run.equal(4, 2, 1e-200, |j| rows[j]));
        assert!(constant(1.0, || false) && constant(0.0, || true) && !constant(0.0, || false));
    }

    #[test]
    fn tas_zero_is_its_own_at_ordinary_levels_and_scales_below_one() {
        // at a level of 1 or more: TA-Lib's `|x| < 1e-14`
        for level in [1.0, -3.0, 1e300, f64::NAN] {
            assert!(negligible(9e-15, level) && negligible(-9e-15, level) && negligible(0.0, level));
            assert!(!negligible(1e-14, level) && !negligible(f64::NAN, level));
        }
        // below: relative to the level, a zero always negligible
        assert!(!negligible(9e-15, 0.5) && negligible(4e-15, 0.5));
        assert!(negligible(0.0, 0.0) && !negligible(1e-320, 0.0) && !negligible(1e-310, 1e-300));
        assert!(negligible(1e-315, 1e-300));
    }

    #[test]
    fn shifts_and_exponents_scale_exactly() {
        assert_eq!(shift(3.0, 2), 12.0);
        assert_eq!(shift(1.0, 2000), f64::INFINITY);
        assert_eq!(shift(2f64.powi(1000), -2000), 2f64.powi(-1000));
        assert_eq!(shift(2f64.powi(-1000), 2000), 2f64.powi(1000));
        assert_eq!(shift(1.0, i32::MAX), f64::INFINITY);
        assert_eq!(shift(-1.0, i32::MAX), f64::NEG_INFINITY);
        assert_eq!(shift(1.0, i32::MIN).to_bits(), 0.0_f64.to_bits());
        assert_eq!(shift(-1.0, i32::MIN).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            (
                unbiased_exponent(1.0),
                unbiased_exponent(-3.0),
                unbiased_exponent(f64::MAX),
                unbiased_exponent(5e-324),
            ),
            (Some(0), Some(1), Some(1023), Some(-1074)),
        );
    }

    #[test]
    fn a_fit_scales_a_sum_of_its_terms_into_the_range() {
        assert_eq!((fit(0), fit(1), fit(2), fit(3), fit(4), fit(14), fit(16), fit(17)), (1.0, 1.0, 0.5, 0.25, 0.25, 0.0625, 0.0625, 0.03125));
        assert_eq!(fit(usize::MAX), 2f64.powi(-64));
        let [a, b] = fitted::<2, 2>([f64::MAX, -f64::MAX]);
        assert_eq!((a - b) / a, 2.0);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, f64::MAX], |[a, b]| 2.0 * a - b), f64::MAX);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, -f64::MAX], |[a, b]| 2.0 * a - b), f64::INFINITY);
        assert_eq!(wide_ordered_mean([f64::MAX, f64::MAX].into_iter(), 2.0), f64::MAX);
    }

    #[test]
    fn a_mean_past_the_range_is_read_from_scaled_rows() {
        let sum = volas_numeric::exact::Csum::of([1e308, 1e308, 1.5e308]);
        assert!(!sum.mean(3.0).is_finite());
        let got = mean(&sum, 3.0, || [1e308, 1e308, 1.5e308].into_iter().map(|x| (1.0, x)));
        assert!((got / 1e308 - 3.5 / 3.0).abs() < 1e-15, "{got}");
        let small = volas_numeric::exact::Csum::of([1.0, 2.0]);
        assert_eq!(mean(&small, 2.0, std::iter::empty::<(f64, f64)>), 1.5);
        // weighted: (1·a + 2·b) / 3
        assert_eq!(mean_of([(1.0, 1e308), (2.0, 1e308)].into_iter(), 3.0), 1e308);
        assert_eq!(scaled([3.0, -8.0].into_iter()), (vec![0.375, -1.0], 8.0));
    }
}
