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

use volas_core::float::{Exact, Wide, shift, wide_average, wide_mean};

pub(crate) mod amortized;
pub(crate) mod centered;
pub(crate) mod decay;
#[cfg(test)]
pub(crate) mod work;
#[cfg(test)]
use volas_core::float::exponent;

/// Repair only windows that could not be read by the ordinary internal SMA.
#[cold]
#[inline(never)]
pub(crate) fn repair_wide_means(out: &mut [f64], period: usize, term: impl Fn(usize) -> Wide) {
    if period == 0 {
        return;
    }
    for (i, value) in out.iter_mut().enumerate().skip(period - 1) {
        if !value.is_finite() {
            *value = wide_mean((i + 1 - period..=i).map(&term), period);
        }
    }
}

/// `rows` divided by the binade of their largest magnitude (which lands in `[1, 2)`),
/// and that power of two.
pub(crate) fn scaled(rows: impl Iterator<Item = f64>) -> (Vec<f64>, f64) {
    let rows: Vec<f64> = rows.collect();
    #[cfg(test)]
    work::count_work(rows.len());
    let scale = scale_of(rows.iter().copied());
    (rows.iter().map(|x| x / scale).collect(), scale)
}

/// Whether fitting the rows to a power-of-two scale preserved every input bit.
pub(crate) fn scaling_preserves_rows(rows: &[f64], fitted: &[f64], scale: f64) -> bool {
    rows.iter().zip(fitted).all(|(&raw, &scaled)| raw == scaled * scale)
}

/// The binade of the largest magnitude in a finite input window. For products,
/// each factor column has its own scale, so the fitted terms and their sum stay
/// in range even when both operands need much more than 64 bits of headroom.
pub(crate) fn scale_of(rows: impl Iterator<Item = f64>) -> f64 {
    volas_core::stats::binade(rows.fold(0.0f64, |m, x| m.max(x.abs())))
}

/// The bits of `2⁻⁹⁶⁰`, the lowest trusted moment, and of `+inf`.
const LOWEST: u64 = (1023 - 960) << 52;
const INFINITE: u64 = 0x7ff << 52;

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
pub(crate) fn mean<R: Iterator<Item = (f64, f64)>>(sum: &crate::accum::Csum, n: f64, rows: impl FnOnce() -> R) -> f64 {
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
    work::count_work(visited);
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
    rows.map(Wide::of).fold(Wide::of(0.0), Wide::add).div(Wide::of(n)).value()
}

/// `x` lowered by `2⁶⁴` — exactly, unless it is below `2⁻⁹⁵⁸` — for a value formed
/// from rows whose plain sums left the range; [`raise`] scales a result back.
#[inline(always)]
pub(crate) fn lower(x: f64) -> f64 {
    x * LOWER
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
) -> ([crate::accum::Csum; K], f64) {
    let scale = fit(rows.clone().count().saturating_mul(2));
    let sums = crate::accum::Csum::of_rows(rows.map(|i| term(i, scale)));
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
        .fold(Wide::of(0.0), |sum, (weight, value)| sum.add(Wide::of(weight).mul(Wide::of(value))))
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
        let terms = rows.into_iter().zip(weights).map(|(value, weight)| Wide::of(value).mul(Wide::of(weight)));
        wide_mean(terms, divisor)
    } else {
        fitted(rows)
    }
}

/// `factor · value / divisor`, keeping that order unless the product overflows.
#[inline(always)]
pub(crate) fn product_ratio(value: f64, factor: f64, divisor: f64) -> f64 {
    let product = factor * value;
    if product.is_infinite() && value.is_finite() && factor.is_finite() {
        ratio_product(value, divisor, factor)
    } else {
        product / divisor
    }
}

/// The product `(a / b) * c`, retaining the ordinary rounding unless the
/// quotient is outside the normal range. A zero divisor or a non-finite input
/// keeps its IEEE value.
#[inline(always)]
pub(crate) fn ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    if ratio.abs() < f64::MIN_POSITIVE || (ratio.is_infinite() && c.abs() < 1.0) {
        ratio_product_wide(a, b, c, ratio)
    } else {
        ratio * c
    }
}

/// Apply a factor to a weighted average of ratios, omitting zero divisors.
/// Keep the ordinary weighting order until a nonzero quotient loses precision.
#[inline]
pub(crate) fn weighted_ratio_product(terms: [(f64, f64, f64); 3], divisor: f64, factor: f64) -> f64 {
    let mut sum = 0.0;
    let mut tiny = false;
    for (a, b, weight) in terms {
        if b != 0.0 {
            let ratio = a / b;
            tiny |= (ratio.abs() < f64::MIN_POSITIVE) & (a != 0.0);
            sum += weight * ratio;
        }
    }
    if tiny { wide_weighted_ratio_product(terms, divisor, factor) }
    else { ratio_product(sum, divisor, factor) }
}

#[cold]
#[inline(never)]
fn wide_weighted_ratio_product(terms: [(f64, f64, f64); 3], divisor: f64, factor: f64) -> f64 {
    let weighted = terms.into_iter().filter(|&(_, b, _)| b != 0.0)
        .map(|(a, b, weight)| Wide::of(a).div(Wide::of(b)).mul(Wide::of(weight)));
    wide_average(weighted, 1).div(Wide::of(divisor)).mul(Wide::of(factor)).value()
}

/// Mark a quotient that may have lost precision before multiplication. The
/// batch caller repairs marked and nonfinite products from the original row.
#[inline(always)]
pub(crate) fn checked_ratio_product(a: f64, b: f64, c: f64) -> f64 {
    let ratio = a / b;
    let lost_precision = (ratio.abs() < f64::MIN_POSITIVE) & (a != 0.0);
    std::hint::select_unpredictable(lost_precision, f64::NAN, ratio * c)
}

/// A percentage with the zero-denominator convention used by RSV and ROCR100.
#[inline(always)]
fn plain_percentage(a: f64, b: f64) -> f64 {
    std::hint::select_unpredictable(b != 0.0, a / b * 100.0, 0.0)
}

/// Write percentages in IEEE order and recover the exceptional rows.
pub(crate) fn percentages(
    start: usize,
    pairs: impl ExactSizeIterator<Item = (f64, f64)>,
    recover: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(start + pairs.len());
    out.resize(start, f64::NAN);
    out.extend(pairs.map(|(a, b)| plain_percentage(a, b)));
    repair_ratio_products::<false>(&mut out, start, 100.0, |i, _| recover(i));
    out
}

/// A product strictly larger in magnitude than MIN_POSITIVE times the
/// factor bound cannot have come from a subnormal quotient. Round the bound
/// in the same arithmetic as the product, keeping ties eligible for recovery.
/// Also revisit nonfinite products and zeros that could hide a nonfinite input
/// or an overflowed divisor. Inspect the original operands only in flagged blocks.
/// When requested, prove the repaired outputs satisfy the standard input bound
/// in this same scan.
pub(crate) fn repair_ratio_products<const TRACK_BOUND: bool>(
    out: &mut [f64], start: usize, factor_bound: f64, recover: impl Fn(usize, f64) -> f64,
) -> bool {
    const BLOCK: usize = 32;
    let lower = ratio_product_bound(factor_bound);
    let upper = if TRACK_BOUND { volas_core::missing::INPUT_MAGNITUDE_LIMIT.to_bits() + 1 } else { INFINITE };
    let (blocks, tail) = out[start..].as_chunks_mut::<BLOCK>();
    let mut bounded = TRACK_BOUND;
    for (block, rows) in blocks.iter_mut().enumerate() {
        if ratio_product_block_needs_repair(rows, lower, upper) {
            bounded &= repair_ratio_product_block::<TRACK_BOUND>(rows, start + block * BLOCK, lower, upper, &recover);
        }
    }
    if ratio_product_block_needs_repair(tail, lower, upper) {
        bounded &= repair_ratio_product_block::<TRACK_BOUND>(tail, start + blocks.len() * BLOCK, lower, upper, &recover);
    }
    bounded
}

#[inline(always)]
fn ratio_product_bound(factor_bound: f64) -> u64 {
    (f64::MIN_POSITIVE * factor_bound.abs()).min(4.0).to_bits() + 1
}

#[inline(always)]
fn ratio_product_outside(value: f64, lower: u64, upper: u64) -> bool {
    value.abs().to_bits().wrapping_sub(lower) >= upper - lower
}

/// Refine a conservative batch verdict with the row's own factor.
#[inline(always)]
pub(crate) fn ratio_product_needs_repair(value: f64, factor: f64) -> bool {
    ratio_product_outside(value, ratio_product_bound(factor), INFINITE)
}

#[inline(always)]
fn ratio_product_block_needs_repair(rows: &[f64], lower: u64, upper: u64) -> bool {
    rows.iter().fold(false, |found, &value| found | ratio_product_outside(value, lower, upper))
}

#[cold]
#[inline(never)]
fn repair_ratio_product_block<const TRACK_BOUND: bool>(
    out: &mut [f64], start: usize, lower: u64, upper: u64, recover: &impl Fn(usize, f64) -> f64,
) -> bool {
    let mut bounded = TRACK_BOUND;
    for (i, value) in out.iter_mut().enumerate() {
        if ratio_product_outside(*value, lower, INFINITE) {
            *value = recover(start + i, *value);
        }
        if TRACK_BOUND { bounded &= value.abs().to_bits() < upper; }
    }
    bounded
}

/// Carry a tiny quotient's exponent until after multiplication. For an
/// overflowing quotient |b| < 1, so dividing c first cannot underflow. If
/// both quotients overflow, multiplying first cannot underflow either.
#[cold]
#[inline(never)]
fn ratio_product_wide(a: f64, b: f64, c: f64, ratio: f64) -> f64 {
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return ratio * c;
    }
    if !ratio.is_infinite() {
        return Wide::of(a).div(Wide::of(b)).mul(Wide::of(c)).value();
    }
    let scaled = c / b;
    if scaled.is_finite() { a * scaled } else { (a * c) / b }
}

/// Recover `factor · (a / b) · (c / d)` when quotient arithmetic left the
/// range. All operands are finite, the divisors are nonzero, and the factor
/// is ordinary. Each nonzero scaled operand is at least 2⁻⁵² and below 2.
/// The new quotients and their product are normal before restoring the scale.
pub(crate) fn scaled_ratio_product(a: f64, b: f64, c: f64, d: f64, factor: f64) -> f64 {
    let parts = |x: f64| {
        let scale = volas_core::stats::binade(x.abs());
        (x / scale, (scale.to_bits() >> 52) as i32 - 1023)
    };
    let (a, ae) = parts(a);
    let (b, be) = parts(b);
    let (c, ce) = parts(c);
    let (d, de) = parts(d);
    shift(factor * (a / b) * (c / d), ae - be + ce - de)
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
    words: [f64; N],
    lowered: bool,
}

/// The lowered magnitude below which [`Scaled`] values are carried plainly again.
const BACK: f64 = f64::from_bits((1023 + 958) << 52);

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
    pub(crate) fn from_state(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        if words.iter().any(|w| !w.is_finite()) {
            return None;
        }
        match *state.get(N)? {
            0.0 => Some(Scaled::plain(words)),
            1.0 => Some(Scaled::lowered(words)),
            _ => None,
        }
    }

    /// [`from_state`](Self::from_state) for non-negative carried quantities (Wilder DM/TR,
    /// RSI gains/losses).
    pub(crate) fn from_nonneg_state(state: &[f64]) -> Option<Self> {
        let scaled = Self::from_state(state)?;
        scaled.words.iter().all(|&w| w >= 0.0).then_some(scaled)
    }

    /// [`from_state`](Self::from_state) for cumulative lines whose per-bar ratio can
    /// legitimately divide by zero (PVT at `prev_close == 0.0`), leaving IEEE `NaN`/`±inf`
    /// in the running total while the scale flag remains `0.0` or `1.0`.
    pub(crate) fn from_state_unbounded(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        match *state.get(N)? {
            0.0 => Some(Scaled::plain(words)),
            1.0 => Some(Scaled::lowered(words)),
            _ => None,
        }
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

/// `2⁻⁶⁴` and `2⁶⁴`, the powers used by [`rescaled`].
const LOWER: f64 = f64::from_bits((1023 - 64) << 52);
const RAISE: f64 = f64::from_bits((1023 + 64) << 52);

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
    fn overflowing_ratio_products_keep_ieee_zero_divisors_and_nonfinite_inputs() {
        assert_eq!(ratio_product(1.0, 0.0, 1.0), f64::INFINITY);
        assert!(ratio_product(1.0, -0.0, 0.0).is_nan());
        assert!(ratio_product(f64::INFINITY, 1.0, 0.0).is_nan());
        assert!(ratio_product(1.0, f64::from_bits(1), f64::NAN).is_nan());
        assert_eq!(ratio_product(4.0, -f64::MIN_POSITIVE, 0.25), -2f64.powi(1022));
    }

    #[test]
    fn ratio_products_restore_precision_after_quotient_underflow() {
        let large = 2f64.powi(700);
        for a in [2f64.powi(-700), -2f64.powi(-376), f64::from_bits(1)] {
            assert_eq!(ratio_product(a, large, large), a);
        }
        let a = 3.0 * 2f64.powi(-375);
        assert_eq!(ratio_product(a, large, large), a);
        assert_eq!(ratio_product(0.0, -large, large).to_bits(), (-0.0f64).to_bits());
        assert_eq!(ratio_product(-2f64.powi(-700), large, 0.0).to_bits(), (-0.0f64).to_bits());
        assert!(ratio_product(1.0, f64::INFINITY, f64::INFINITY).is_nan());
        assert_eq!(ratio_product(1.0, f64::INFINITY, large), 0.0);
        assert!(ratio_product(2f64.powi(-700), large, f64::INFINITY).is_nan());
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
    fn shifts_exponents_and_totals_scale_exactly() {
        assert_eq!(shift(3.0, 2), 12.0);
        assert_eq!(shift(1.0, 2000), f64::INFINITY);
        assert_eq!(shift(2f64.powi(1000), -2000), 2f64.powi(-1000));
        assert_eq!(shift(2f64.powi(-1000), 2000), 2f64.powi(1000));
        assert_eq!(shift(1.0, i32::MAX), f64::INFINITY);
        assert_eq!(shift(-1.0, i32::MAX), f64::NEG_INFINITY);
        assert_eq!(shift(1.0, i32::MIN).to_bits(), 0.0_f64.to_bits());
        assert_eq!(shift(-1.0, i32::MIN).to_bits(), (-0.0_f64).to_bits());
        assert_eq!((exponent(1.0), exponent(-3.0), exponent(f64::MAX), exponent(5e-324)), (0, 1, 1023, -1023));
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
    fn a_fit_scales_a_sum_of_its_terms_into_the_range() {
        assert_eq!((fit(0), fit(1), fit(2), fit(3), fit(4), fit(14), fit(16), fit(17)), (1.0, 1.0, 0.5, 0.25, 0.25, 0.0625, 0.0625, 0.03125));
        assert_eq!(fit(usize::MAX), 2f64.powi(-64));
        let [a, b] = fitted::<2, 2>([f64::MAX, -f64::MAX]);
        assert_eq!((a - b) / a, 2.0);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, f64::MAX], |[a, b]| 2.0 * a - b), f64::MAX);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, -f64::MAX], |[a, b]| 2.0 * a - b), f64::INFINITY);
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
        assert_eq!(wide_ordered_mean([f64::MAX, f64::MAX].into_iter(), 2.0), f64::MAX);
        assert_eq!(raise(lower(3.0)), 3.0);
    }

    #[test]
    fn a_mean_past_the_range_is_read_from_scaled_rows() {
        let sum = crate::accum::Csum::of([1e308, 1e308, 1.5e308]);
        assert!(!sum.mean(3.0).is_finite());
        let got = mean(&sum, 3.0, || [1e308, 1e308, 1.5e308].into_iter().map(|x| (1.0, x)));
        assert!((got / 1e308 - 3.5 / 3.0).abs() < 1e-15, "{got}");
        let small = crate::accum::Csum::of([1.0, 2.0]);
        assert_eq!(mean(&small, 2.0, std::iter::empty::<(f64, f64)>), 1.5);
        // weighted: (1·a + 2·b) / 3
        assert_eq!(mean_of([(1.0, 1e308), (2.0, 1e308)].into_iter(), 3.0), 1e308);
        assert_eq!(scaled([3.0, -8.0].into_iter()), (vec![0.375, -1.0], 8.0));
    }
}
