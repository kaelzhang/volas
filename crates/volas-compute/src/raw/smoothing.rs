//! TA-Lib's smoothing arithmetic — the one owner of how every EMA- and Wilder-family
//! recurrence rounds.
//!
//! Each step is TA-Lib's C source expression (0.6.4) evaluated as written, in plain
//! IEEE double arithmetic and never as a fused multiply-add: the result is the same on
//! every platform and bit-identical to an unfused TA-Lib build (Linux x86-64
//! manylinux). TA-Lib's own result depends on its compiler — clang contracts
//! `x*y + z` into an FMA on arm64 — so "TA-Lib's exact order" means the source order,
//! not a build's contraction of it. Rust never contracts on its own, so these plain
//! expressions compile to the separate multiply and add on every target, and an x86
//! build without a target FMA feature pays no software-`fma` call.
//!
//! Every full computation, carried-state capture and resume of the family (EMA, SMMA,
//! DEMA / TEMA / TRIX / T3, KAMA, MACD, RSI / CMO / StochRSI, ATR / NATR, ADX, ADOSC,
//! MAMA, and the EMA-built EFI / TSI / Mass Index / Keltner / …) steps through here, so
//! the paths cannot drift apart.
//!
//! A step's value is a weighted average of finite operands (or, for Wilder's running
//! sum, a sum), so where it is representable it is a number — but its intermediate
//! `x − prev`, `prev·(period − 1)` or two products near `1.8e308` can leave the range.
//! Each step keeps its expression and only tests its result: a value that is not
//! finite is formed again out of line from the operands scaled into range
//! ([`volas_numeric::scale::widened`]); a non-finite operand keeps its IEEE value. A batch pass
//! may step the plain expression instead ([`ema_plain`], [`Weighted::plain`],
//! [`Wilder::plain`]): an overflow in a non-identity recurrence leaves an infinity or
//! a NaN for good, so the pass's final value tells it, and the pass is run again with the tested
//! steps — the same bits wherever the plain arithmetic held.

mod stage;
mod state;
pub(crate) use stage::Stage;
pub(crate) use state::ema_values;
pub use state::SmoothingCodec;
#[cfg(test)]
pub use state::SmoothingState;
pub(crate) use state::Smoothed;

/// TA-Lib's EMA factor `PER_TO_K(period) = 2 / (period + 1)`.
#[inline(always)]
pub(crate) fn ema_k(period: usize) -> f64 {
    2.0 / (period as f64 + 1.0)
}

/// Position-clock gap decay in wide precision.
#[inline]
pub(crate) fn position_decay_wide(
    previous: volas_numeric::wide::Wide,
    term: volas_numeric::wide::Wide,
    alpha: f64,
    elapsed: usize,
    scale_term: bool,
) -> volas_numeric::wide::Wide {
    let old = (1.0 - alpha).powf(elapsed as f64);
    let incoming = if scale_term { term * alpha } else { term };
    (previous * old + incoming) / (old + alpha)
}

/// Position-clock gap decay in plain f64 precision for bounded values.
#[inline]
pub(crate) fn position_decay_f64(previous: f64, term: f64, alpha: f64, elapsed: usize) -> f64 {
    let old = (1.0 - alpha).powf(elapsed as f64);
    (previous * old + term * alpha) / (old + alpha)
}

/// IEEE outcomes for non-finite operands of a weighted recurrence.
#[inline]
pub(crate) fn weighted_special(previous: f64, value: f64, alpha: f64) -> Option<f64> {
    if previous.is_nan() || value.is_nan()
        || (previous.is_infinite() && (alpha == 1.0 || (value.is_infinite() && previous != value)))
    {
        Some(f64::NAN)
    } else if previous.is_infinite() {
        Some(previous)
    } else if value.is_infinite() {
        Some(value)
    } else {
        None
    }
}

/// One EMA step `((x − prev)·k) + prev` (`ta_EMA.c`; DEMA, TEMA, TRIX, MACD run it
/// through `TA_INT_EMA`, KAMA with its adaptive constant as `k`). At unit weight
/// the current value is independent of the previous one.
#[inline(always)]
pub(crate) fn ema(prev: f64, x: f64, k: f64) -> f64 {
    if k == 1.0 { ema_identity(x) } else { ema_blend(prev, x, k) }
}

/// [`ema`] in plain arithmetic, for a batch pass that tells an overflow by its final
/// value (an infinity or a NaN stays in the recurrence) and then runs [`ema`] instead,
/// or for operands that cannot overflow.
#[inline(always)]
pub(crate) fn ema_plain(prev: f64, x: f64, k: f64) -> f64 {
    if k == 1.0 { ema_identity(x) } else { ema_blend_plain(prev, x, k) }
}

/// The EMA at unit weight, with canonical zero like the SMA seed.
#[inline(always)]
pub(crate) fn ema_identity(x: f64) -> f64 { x + 0.0 }

/// An EMA recurrence whose factor has already been shown to differ from one.
#[inline(always)]
pub(crate) fn ema_blend(prev: f64, x: f64, k: f64) -> f64 {
    let value = ema_blend_plain(prev, x, k);
    if value.is_finite() { value } else { weighted_special(prev, x, k).unwrap_or_else(|| ema_wide(prev, x, k)) }
}

/// [`ema_blend`] without the overflow check.
#[inline(always)]
pub(crate) fn ema_blend_plain(prev: f64, x: f64, k: f64) -> f64 {
    (x - prev) * k + prev
}

/// [`ema_blend`] whose value is not finite (see the module docs).
#[cold]
#[inline(never)]
fn ema_wide(prev: f64, x: f64, k: f64) -> f64 {
    volas_numeric::scale::widened([prev, x], 1, |[prev, x]| (x - prev) * k + prev)
}

/// TA-Lib's weighted EMA form `(k·x) + ((1 − k)·prev)` (`ta_T3.c`, `ta_ADOSC.c`,
/// `ta_MAMA.c`) — the same average as [`ema`], rounded differently, so each function
/// keeps the form its C source uses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weighted {
    k: f64,
    rest: f64,
}

impl Weighted {
    /// The form for the factor `k`, with TA-Lib's `one_minus_k = 1.0 − k`.
    #[inline(always)]
    pub(crate) fn new(k: f64) -> Self {
        Weighted { k, rest: 1.0 - k }
    }

    /// One step `(k·x) + ((1 − k)·prev)`.
    #[inline(always)]
    pub(crate) fn step(self, prev: f64, x: f64) -> f64 {
        let value = self.underflow_checked(prev, x);
        if value.is_finite() { value } else { weighted_special(prev, x, self.k).unwrap_or_else(|| self.wide(prev, x)) }
    }

    /// Use when the caller recovers overflow at the recurrence's carried scale.
    #[inline(always)]
    pub(crate) fn underflow_checked(self, prev: f64, x: f64) -> f64 {
        let value = self.plain(prev, x);
        if value.abs() < volas_numeric::algebra::WEIGHTED_FLOOR { self.small(prev, x, value) }
        else { value }
    }

    #[cold]
    #[inline(never)]
    fn small(self, prev: f64, x: f64, value: f64) -> f64 {
        let lost = volas_numeric::algebra::product_needs_recovery(self.k * x, self.k, x)
            || volas_numeric::algebra::product_needs_recovery(self.rest * prev, self.rest, prev);
        if lost { volas_numeric::algebra::wide_dot([(self.k, x), (self.rest, prev)]) }
        else { value }
    }

    /// [`Weighted::step`] in plain arithmetic for a proven operand range.
    #[inline(always)]
    pub(crate) fn plain(self, prev: f64, x: f64) -> f64 {
        self.k * x + self.rest * prev
    }

    /// [`Weighted::step`] whose value is not finite (see the module docs).
    #[cold]
    #[inline(never)]
    fn wide(self, prev: f64, x: f64) -> f64 {
        volas_numeric::scale::widened([prev, x], 1, |[prev, x]| self.k * x + self.rest * prev)
    }
}

/// A convex cascade on same-sign inputs in this band stays far above
/// underflow, even with the smallest nonzero weight of a usize-sized period.
pub(crate) fn weighted_prices_in_range(mut prices: impl Iterator<Item = f64>) -> bool {
    let Some(first) = prices.next() else { return true };
    let band = f64::from_bits((1023 - 484) << 52)..=volas_core::missing::INPUT_MAGNITUDE_LIMIT;
    let signed = |x: f64| x.is_sign_negative() == first.is_sign_negative() && band.contains(&x.abs());
    signed(first) && prices.all(signed)
}

/// Wilder's average over `period` (`ta_ATR.c`, `ta_NATR.c`, `ta_RSI.c`, `ta_CMO.c`, the
/// ADX average of `ta_ADX.c`): per step `prev *= period − 1; prev += x; prev /= period`.
/// The division stays on the recurrence — `prev·((p − 1)/p) + x/p` rounds differently.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wilder {
    period: f64,
    prior: f64,
}

impl Wilder {
    /// Wilder's average over `period` bars.
    #[inline(always)]
    pub(crate) fn new(period: usize) -> Self {
        Wilder { period: period as f64, prior: period as f64 - 1.0 }
    }

    /// Period one propagates the new observation without averaging it.
    #[inline(always)]
    pub(crate) fn is_identity(self) -> bool {
        self.period == 1.0
    }

    /// One step `((prev·(period − 1)) + x) / period`. At period 1 the average is
    /// the input itself, before any arithmetic with `prev` (TA-Lib ATR's no-smoothing
    /// branch): `inf·0` must not turn later finite inputs into NaN.
    #[inline(always)]
    pub(crate) fn step(self, prev: f64, x: f64) -> f64 {
        if self.is_identity() {
            return x;
        }
        let value = (prev * self.prior + x) / self.period;
        if value.is_finite() { value } else { weighted_special(prev, x, 1.0 / self.period).unwrap_or_else(|| self.wide(prev, x)) }
    }

    /// Extend the exponent of each operation in the source expression.
    pub(crate) fn step_wide(self, prev: volas_numeric::wide::Wide, x: volas_numeric::wide::Wide) -> volas_numeric::wide::Wide {
        (prev * self.prior + x) / self.period
    }

    /// [`Wilder::step`] in plain arithmetic (see [`ema_plain`]) — an average of values
    /// bounded far inside the range (ADX's of DX) cannot overflow.
    #[inline(always)]
    pub(crate) fn plain(self, prev: f64, x: f64) -> f64 {
        if self.is_identity() { x } else { (prev * self.prior + x) / self.period }
    }

    /// [`Wilder::step`] whose value is not finite (see the module docs).
    #[cold]
    #[inline(never)]
    fn wide(self, prev: f64, x: f64) -> f64 {
        volas_numeric::scale::widened([prev, x], 1, |[prev, x]| (prev * self.prior + x) / self.period)
    }

    /// One step of RSI / CMO's average gain and loss over the change `d` (`ta_RSI.c`,
    /// `ta_CMO.c`): a negative change is added (negated) to the loss, any other change to
    /// the gain, both averages stepped. TA-Lib adds nothing to the other side; adding `0`
    /// there is the same bits, as `prev·(period − 1)` is never `−0` (the averages start
    /// at `+0` and only grow by non-negative amounts).
    #[inline(always)]
    pub(crate) fn gain_loss<const BOUNDED: bool>(self, gain: f64, loss: f64, d: f64) -> (f64, f64) {
        let (up, down) = if d < 0.0 { (0.0, -d) } else { (d, 0.0) };
        if BOUNDED {
            (self.plain(gain, up), self.plain(loss, down))
        } else {
            (self.step(gain, up), self.step(loss, down))
        }
    }
}

/// The seed of RSI / CMO's averages (`ta_RSI.c`, `ta_CMO.c`): the first `period`
/// changes `change(1) ..= change(period)` summed by side in row order, each sum divided
/// by the period. Returns `(gain, loss)`.
#[inline]
#[cfg(test)]
pub(crate) fn gain_loss_seed(period: usize, change: impl Fn(usize) -> f64) -> (f64, f64) {
    let [gain, loss] = gain_loss_sums(period, &change).map(|sum| sum / period as f64);
    if gain.is_finite() && loss.is_finite() { (gain, loss) } else { gain_loss_seed_wide(period, change) }
}

/// The ordered sums before the seed's division.
#[cfg(test)]
pub(crate) fn gain_loss_sums(period: usize, change: impl Fn(usize) -> f64) -> [f64; 2] {
    let (mut gain, mut loss) = (0.0, 0.0);
    for i in 1..=period {
        let d = change(i);
        if d < 0.0 {
            loss -= d;
        } else {
            gain += d;
        }
    }
    [gain, loss]
}

/// [`gain_loss_seed`] where finite changes carried a side's sum past the range: both
/// sides keep the sum's exponent ([`volas_numeric::algebra::wide_ordered_mean`]); a non-finite
/// change keeps its IEEE sums.
#[cold]
#[inline(never)]
#[cfg(test)]
fn gain_loss_seed_wide(period: usize, change: impl Fn(usize) -> f64) -> (f64, f64) {
    let side = |up: bool| (1..=period).map(&change).map(move |d| if (d < 0.0) != up { d.abs() } else { 0.0 });
    if (1..=period).all(|i| change(i).is_finite()) {
        (volas_numeric::algebra::wide_ordered_mean(side(true), period as f64), volas_numeric::algebra::wide_ordered_mean(side(false), period as f64))
    } else {
        (side(true).sum::<f64>() / period as f64, side(false).sum::<f64>() / period as f64)
    }
}

/// One step of Wilder's running *sum* `s − s/period + term` (`ta_PLUS_DM.c`,
/// `ta_DX.c`, `ta_ADX.c`; `period` as `f64`), and at period 1 the term itself —
/// TA-Lib's one-bar branch has no recurrence. The division stays: `s·(1 − 1/period) +
/// term` rounds differently and keeps an infinite sum infinite where TA-Lib's
/// `inf − inf` is NaN.
#[inline(always)]
pub(crate) fn wilder_sum(s: f64, period: f64, term: f64) -> f64 {
    // Its terms (directional movements, true ranges) are not negative, so neither is
    // the sum, and `s − s/period` is no larger than `s`: only a sum that is itself past
    // the range overflows — this step needs no rescue.
    if period == 1.0 { term } else { s - s / period + term }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The steps are the C expressions unfused: on operands where an FMA rounds
    /// differently, the result is the separately rounded product and sum.
    #[test]
    fn steps_round_the_product_and_the_sum_separately() {
        let (prev, x, k) = (0.1, 0.7, 2.0 / 3.0);
        let product = (x - prev) * k;
        assert_eq!(ema(prev, x, k), product + prev);
        assert_ne!(ema(prev, x, k), (x - prev).mul_add(k, prev), "operands must tell the two apart");
        let w = Weighted::new(k);
        assert_eq!(w.step(prev, x), (k * x) + ((1.0 - k) * prev));
        let avg = Wilder::new(3);
        assert_eq!(avg.step(prev, x), ((prev * 2.0) + x) / 3.0);
        assert_eq!(avg.gain_loss::<false>(1.0, 2.0, -0.5), (2.0 / 3.0, 4.5 / 3.0));
        assert_eq!(avg.gain_loss::<false>(1.0, 2.0, 0.5), (2.5 / 3.0, 4.0 / 3.0));
        assert_eq!(gain_loss_seed(2, |i| [0.0, 1.5, -0.5][i]), (0.75, 0.25));
        assert_eq!(wilder_sum(6.0, 3.0, 1.0), 5.0);
        assert_eq!(wilder_sum(6.0, 1.0, 1.0), 1.0);
        assert!(wilder_sum(f64::INFINITY, 3.0, 1.0).is_nan()); // inf − inf, as TA-Lib
    }

    /// A seed whose side sums pass the range is formed from the changes lowered into it;
    /// a non-finite change keeps the IEEE sums.
    #[test]
    fn a_seed_past_the_range_is_formed_in_it() {
        let big = [0.0, f64::MAX, f64::MAX, -f64::MAX, -f64::MAX];
        assert_eq!(gain_loss_seed(4, |i| big[i]), (f64::MAX / 2.0, f64::MAX / 2.0));
        let missing = [0.0, f64::MAX, f64::MAX, f64::NAN];
        let (gain, loss) = gain_loss_seed(3, |i| missing[i]);
        assert!(gain.is_nan() && loss == 0.0);
        let ema = ema(f64::MAX, -f64::MAX, 0.5);
        assert_eq!(ema, 0.0);
        assert_eq!(Weighted::new(0.5).step(f64::MAX, f64::MAX), f64::MAX);
        assert_eq!(Wilder::new(2).step(f64::MAX, f64::MAX), f64::MAX);
    }
}
