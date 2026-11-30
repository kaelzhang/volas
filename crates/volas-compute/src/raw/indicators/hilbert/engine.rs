//! The shared Hilbert-transform engine: the 4-bar WMA price smoother, the
//! quadrature Hilbert channels, the homodyne-discriminator core state, the
//! DC-phase accumulator, and the per-bar core (`ht_core`) every HT indicator
//! derives from. Internal to the `hilbert` module (items are `pub(super)`).

use std::f64::consts::PI;
use std::sync::OnceLock;

/// The ordinary magnitudes of the discriminator's terms, `[2⁻³⁸⁰, 2⁴⁸⁰]`: their
/// products neither overflow nor underflow (see [`HtCoreState::discriminate`]).
const TERM_LOW: f64 = f64::from_bits((1023 - 380) << 52);
const TERM_HIGH: f64 = f64::from_bits((1023 + 480) << 52);

/// Hilbert weighting coefficients (`ta_utility.h`'s `DO_HILBERT_TRANSFORM`).
pub(super) const A: f64 = 0.0962;
const B: f64 = 0.5769;
/// `rad2Deg = 45/atan(1) = 180/π` and `deg2Rad = 1/rad2Deg`, both bit-equal to TA-Lib's.
pub(super) const RAD2DEG: f64 = 180.0 / PI;
pub(super) const DEG2RAD: f64 = PI / 180.0;

/// The first bar of the Hilbert recurrence for `HT_DCPERIOD` / `HT_PHASOR` / `MAMA`:
/// TA-Lib primes the 4-bar WMA price smoother with 3 bars, then discards 9 pushes.
pub(super) const PERIOD_START: usize = 12;
/// The first bar of the Hilbert recurrence for `HT_DCPHASE` / `HT_SINE` /
/// `HT_TRENDLINE` / `HT_TRENDMODE`: the same 3-bar priming, then 34 discarded pushes.
/// The recurrence (period, phase, trendline) therefore starts 25 bars later than the
/// period family's, and its values never converge to the period family's.
pub(super) const PHASE_START: usize = 37;
/// Output lookback for `HT_DCPERIOD` / `HT_PHASOR` / `MAMA`.
pub(super) const LB_PERIOD: usize = 32;
/// Output lookback for `HT_DCPHASE` / `HT_SINE` / `HT_TRENDLINE` / `HT_TRENDMODE`
/// (an extra 31 bars let the dominant-cycle phase / trend state stabilise).
pub(super) const LB_PHASE: usize = 63;
/// Size of the rolling smoothed-price buffer used by the DC-phase computation.
pub(super) const SMOOTH_PRICE_SIZE: usize = 50;

/// One Hilbert-transform channel: separate 3-slot circular buffers for odd and
/// even bars plus the carried previous output / input (TA-Lib's
/// `INIT_HILBERT_VARIABLES` + `DO_HILBERT_TRANSFORM` macros).
#[derive(Default)]
struct HilbertVar {
    odd: [f64; 3],
    even: [f64; 3],
    prev_odd: f64,
    prev_even: f64,
    prev_in_odd: f64,
    prev_in_even: f64,
}

impl HilbertVar {
    /// Transform `input` for the current bar, updating this channel's state in
    /// place and returning its output (scaled by `adj_period`).
    #[inline]
    fn transform_even(&mut self, input: f64, idx: usize, adj_period: f64) -> f64 {
        debug_assert!(idx < 3);
        let temp = A * input;
        let buf = &mut self.even;
        // `hilbert_idx` is a 0..3 ring cursor maintained by `HtCoreState::step`;
        // avoid four bounds checks per bar across the Hilbert channels.
        let mut out = -unsafe { *buf.get_unchecked(idx) };
        unsafe {
            *buf.get_unchecked_mut(idx) = temp;
        }
        out += temp;
        out -= self.prev_even;
        self.prev_even = B * self.prev_in_even;
        out += self.prev_even;
        self.prev_in_even = input;
        out * adj_period
    }

    /// Odd-bar variant of [`transform_even`](Self::transform_even). Keeping the
    /// buffers explicit mirrors TA-Lib's macro split and avoids a hot bool branch.
    #[inline]
    fn transform_odd(&mut self, input: f64, idx: usize, adj_period: f64) -> f64 {
        debug_assert!(idx < 3);
        let temp = A * input;
        let buf = &mut self.odd;
        // Same invariant as the even channel: `idx` is the 3-slot Hilbert ring.
        let mut out = -unsafe { *buf.get_unchecked(idx) };
        unsafe {
            *buf.get_unchecked_mut(idx) = temp;
        }
        out += temp;
        out -= self.prev_odd;
        self.prev_odd = B * self.prev_in_odd;
        out += self.prev_odd;
        self.prev_in_odd = input;
        out * adj_period
    }

    /// Append this channel's 10 state words (`odd[3] even[3] prev_odd prev_even
    /// prev_in_odd prev_in_even`) to `v`, for state-carry serialisation.
    #[inline]
    fn write_state(&self, v: &mut [f64]) {
        v[..3].copy_from_slice(&self.odd);
        v[3..6].copy_from_slice(&self.even);
        v[6..10].copy_from_slice(&[self.prev_odd, self.prev_even, self.prev_in_odd, self.prev_in_even]);
    }

    /// Reconstruct a channel from 10 consecutive state words at `s[*off..]`,
    /// advancing `off`. Inverse of [`HilbertVar::write_state`].
    #[inline]
    pub(super) fn from_state(s: &[f64], off: &mut usize) -> Self {
        let o = *off;
        let v = HilbertVar {
            odd: [s[o], s[o + 1], s[o + 2]],
            even: [s[o + 3], s[o + 4], s[o + 5]],
            prev_odd: s[o + 6],
            prev_even: s[o + 7],
            prev_in_odd: s[o + 8],
            prev_in_even: s[o + 9],
        };
        *off += 10;
        v
    }
}

/// The 4-bar weighted moving average that smooths price before the Hilbert
/// transform (TA-Lib's `DO_PRICE_WMA`; weights 4/3/2/1, normalised by 0.1).
///
/// `trailing` is the price word subtracted on the *next* push (TA-Lib loads it one
/// push ahead). It is loaded as `price[today - 3]` at bar `today` — the only price
/// lookback the WMA needs — so on a resume the index is reconstructed from `today`
/// (never carried as an absolute offset, which a head-dropping slice would shift).
struct PriceWma {
    sub: f64,
    sum: f64,
    trailing: f64,
}

impl PriceWma {
    /// Push bar `today` (`new_price == price[today]`), returning its 4/3/2/1-weighted
    /// smoothed value. Loads the next trailing word `price[today - 3]`; the seed
    /// guarantees the first main-loop push (`today == start`) reads `price[start - 3]`.
    #[inline]
    pub(super) fn push(&mut self, price: &[f64], today: usize, new_price: f64) -> f64 {
        self.sub += new_price;
        self.sub -= self.trailing;
        self.sum += new_price * 4.0;
        // The WMA warm-up and Hilbert main loop only call this with `today >= 3`
        // and `today < price.len()`, so the trailing word is always in-bounds.
        self.trailing = unsafe { *price.get_unchecked(today - 3) };
        let smoothed = self.sum * 0.1;
        self.sum -= self.sub;
        smoothed
    }
}

/// Per-bar state shared by all Hilbert functions. Meaningful only from the family's
/// first recurrence bar (`PERIOD_START` / `PHASE_START`); earlier entries are warm-up
/// and never read.
#[derive(Clone, Copy, Default)]
pub(super) struct HtBar {
    /// Smoothed dominant-cycle period (`HT_DCPERIOD` output).
    pub(super) smooth_period: f64,
    /// The 4-bar WMA-smoothed price for this bar.
    pub(super) smoothed: f64,
    /// In-phase component `I1` (detrender delayed 3 bars).
    pub(super) i1: f64,
    /// Quadrature component `Q1`.
    pub(super) q1: f64,
}

/// The full mutable state of the shared Hilbert core *after* processing some bar
/// `t` (`>= start - 1`), i.e. everything the `while today < n` loop carries
/// between iterations: the WMA price-smoother, the four Hilbert channels + their
/// circular-buffer index, and the homodyne-discriminator scalars. Serialising it
/// lets a later append/slice **resume** the recurrence over only the new bars,
/// bit-identically to a full recompute (the loop body is identical — see
/// [`HtCoreState::step`]).
///
/// Layout for [`HtCoreState::serialize`] / [`HtCoreState::deserialize`]
/// (`CORE_STATE_LEN` words): `sub sum trailing | hilbert_idx even | detrender(10)
/// q1v(10) ji(10) jq(10) | period smooth_period prev_i2 prev_q2 re im |
/// i1_odd_prev3 i1_even_prev3 i1_odd_prev2 i1_even_prev2 | spread lowered`. The WMA's price index is
/// reconstructed from `today` (`price[today-3]`), never stored, so it stays correct
/// after a head-dropping slice rebases the price array. The even/odd alternation is
/// carried (`even`), not read off `today`: it counts the series' own bars, so the
/// recursion is the same wherever the series starts in the array.
pub(super) struct HtCoreState {
    wma: PriceWma,
    hilbert_idx: usize,
    /// Whether the next bar to [`step`](Self::step) is an even bar of the series.
    even: bool,
    detrender: HilbertVar,
    q1v: HilbertVar,
    ji: HilbertVar,
    jq: HilbertVar,
    period: f64,
    smooth_period: f64,
    prev_i2: f64,
    prev_q2: f64,
    re: f64,
    im: f64,
    i1_odd_prev3: f64,
    i1_even_prev3: f64,
    i1_odd_prev2: f64,
    i1_even_prev2: f64,
    /// The power of two `re` / `im` are carried scaled down by, `2^(2·spread)` (see
    /// [`HtCoreState::discriminate`]): `0` while the transform's terms are ordinary.
    spread: i32,
    /// The power of two the prices this core reads are lowered by — `0`, or
    /// [`HT_LOWERED`] for a series holding a price above `2^1000` ([`lowering`]).
    lowered: i32,
    /// Whether the discriminator follows its terms' magnitudes
    /// ([`HtCoreState::discriminate`]): only for prices it reads that are not all
    /// ordinary (zero or in `[2⁻³⁸⁰, 2⁴⁸⁰]`, [`crate::range::ordinary`]) or a carried
    /// spread. Prices of ordinary magnitudes cannot carry a term past the range, so
    /// their pass steps the plain expressions. Not carried: each pass decides it.
    careful: bool,
}

/// Number of `f64` words in a serialised [`HtCoreState`] (3 WMA + 1 idx + 1 parity +
/// 4·10 channels + 6 discriminator + 4 I1-delay + the discriminator's spread + the
/// prices' lowering).
pub(super) const CORE_STATE_LEN: usize = 3 + 1 + 1 + 40 + 6 + 4 + 2;

/// The lowering of a series holding a price above `2^1000` in magnitude: its smoother,
/// channels and DFT sums reach a few hundred times the price and would overflow, so the
/// whole transform reads the prices scaled by `2⁻⁶⁴` (exact; the period and phase do not
/// see it) and raises its price-scaled outputs back ([`raise`]).
pub(super) const HT_LOWERED: i32 = 64;

/// The lowering a Hilbert pass over `price` reads it at: [`HT_LOWERED`] where a price
/// is above `2^1000` in magnitude, else `0` — every ordinary series runs unscaled.
pub(super) fn lowering(price: &[f64]) -> i32 {
    if crate::range::within(price, -1074, 1000) { 0 } else { lowering_of(price) }
}

/// [`lowering`] of prices not all within `2^1000` (or holding a missing one).
#[cold]
#[inline(never)]
fn lowering_of(price: &[f64]) -> i32 {
    let top = price.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if top > f64::from_bits((1023 + 1000) << 52) { HT_LOWERED } else { 0 }
}

/// `price` as a Hilbert pass at `lowered` reads it.
pub(super) fn lowered(price: &[f64], lowered: i32) -> std::borrow::Cow<'_, [f64]> {
    if lowered == 0 { price.into() } else { price.iter().map(|&x| crate::range::lower(x)).collect::<Vec<f64>>().into() }
}

/// A price-scaled output of a pass at `lowered`, raised back.
#[inline(always)]
pub(super) fn raise(v: f64, lowered: i32) -> f64 {
    if lowered == 0 { v } else { crate::range::raise(v) }
}

/// The price-scaled outputs of a full pass at `lowered`, raised back after it — the
/// pass's own loop writes them as it reads them.
pub(super) fn raise_all(out: &mut [f64], lowered: i32) {
    if lowered != 0 {
        raise_rows(out);
    }
}

#[cold]
#[inline(never)]
fn raise_rows(out: &mut [f64]) {
    for v in out {
        *v = crate::range::raise(*v);
    }
}

impl HtCoreState {
    /// Seed the core from the first `start` bars (the WMA unrolled warm-up: 3 priming
    /// bars, then `start - 3` discarded pushes), leaving the state positioned to
    /// [`step`](Self::step) bar `start` — [`PERIOD_START`] or [`PHASE_START`], as the
    /// TA-Lib function of the family primes it. Requires `price.len() > start`.
    pub(super) fn seed(price: &[f64], start: usize, lowered: i32, careful: bool) -> Self {
        // WMA price-smoother seed (mirrors TA_WMA's unrolled initialisation).
        let mut sub = price[0];
        let mut sum = price[0];
        sub += price[1];
        sum += price[1] * 2.0;
        sub += price[2];
        sum += price[2] * 3.0;
        let mut wma = PriceWma {
            sub,
            sum,
            trailing: 0.0,
        };
        // The discarded warm-up pushes (bars `3..start`); each loads `price[bar-3]`.
        for bar in 3..start {
            let tv = price[bar];
            let _ = wma.push(price, bar, tv);
        }
        HtCoreState {
            wma,
            hilbert_idx: 0,
            even: start.is_multiple_of(2),
            detrender: HilbertVar::default(),
            q1v: HilbertVar::default(),
            ji: HilbertVar::default(),
            jq: HilbertVar::default(),
            period: 0.0,
            smooth_period: 0.0,
            prev_i2: 0.0,
            prev_q2: 0.0,
            re: 0.0,
            im: 0.0,
            i1_odd_prev3: 0.0,
            i1_even_prev3: 0.0,
            i1_odd_prev2: 0.0,
            i1_even_prev2: 0.0,
            spread: 0,
            lowered,
            careful,
        }
    }

    /// Make the discriminator careful for a carried spread or lowering, or
    /// when the incoming prices lie outside the ordinary magnitude range.
    pub(super) fn follow(&mut self, ordinary: bool) {
        self.careful = self.spread != 0 || self.lowered != 0 || !ordinary;
    }

    /// The lowering of the prices this core reads ([`lowering`]).
    pub(super) fn lowered(&self) -> i32 {
        self.lowered
    }

    /// The homodyne discriminator's step `re = 0.2·(i2·i2' + q2·q2') + 0.8·re`, `im =
    /// 0.2·(i2·q2' − q2·i2') + 0.8·im` — TA-Lib's expressions. `re` and `im` are
    /// second-degree in the prices: squares of terms beyond `2⁴⁸⁰` overflow and those of
    /// terms below `2⁻³⁸⁰` underflow, although only their ratio is read. While the terms
    /// are ordinary (or zero) they are stepped as they are; otherwise out of line, on
    /// the terms scaled by `2^-spread` with `re` / `im` carried scaled by `2^(-2·spread)`
    /// ([`Self::discriminate_spread`]) — the same ratio, bit for bit, wherever the plain
    /// arithmetic held.
    #[inline(always)]
    fn discriminate(&mut self, i2: f64, q2: f64) {
        let m = i2.abs().max(q2.abs());
        if self.spread == 0 && (m == 0.0 || (TERM_LOW..=TERM_HIGH).contains(&m)) {
            self.re = (0.2 * ((i2 * self.prev_i2) + (q2 * self.prev_q2))) + (0.8 * self.re);
            self.im = (0.2 * ((i2 * self.prev_q2) - (q2 * self.prev_i2))) + (0.8 * self.im);
        } else {
            self.discriminate_spread(i2, q2, m);
        }
    }

    /// [`Self::discriminate`] for terms outside the ordinary magnitudes, or a carried
    /// spread: choose the spread that brings the larger term into `[1, 2)` (kept while
    /// it stays ordinary, `0` again once the plain terms are) — never so low that the
    /// carried `re` / `im` would overflow — rescale `re` / `im` to it, then step on the
    /// scaled terms.
    #[cold]
    #[inline(never)]
    fn discriminate_spread(&mut self, i2: f64, q2: f64, m: f64) {
        let ordinary = |m: f64| m == 0.0 || (TERM_LOW..=TERM_HIGH).contains(&m) || m.is_nan();
        let mut spread = if ordinary(m) {
            0
        } else if ordinary(crate::range::shift(m, -self.spread)) {
            self.spread
        } else {
            crate::range::exponent(m)
        };
        let carried = self.re.abs().max(self.im.abs());
        if spread < self.spread && carried > 0.0 && carried.is_finite() {
            // `re` / `im` grow by `2^(2·(old − new))`: keep them below `2⁹⁶⁰`
            spread = spread.max(self.spread - (960 - crate::range::exponent(carried)).div_euclid(2));
        }
        if spread != self.spread {
            let by = 2 * (self.spread - spread);
            self.re = crate::range::shift(self.re, by);
            self.im = crate::range::shift(self.im, by);
            self.spread = spread;
        }
        let s = |x: f64| crate::range::shift(x, -spread);
        let (i2, q2, pi2, pq2) = (s(i2), s(q2), s(self.prev_i2), s(self.prev_q2));
        self.re = (0.2 * ((i2 * pi2) + (q2 * pq2))) + (0.8 * self.re);
        self.im = (0.2 * ((i2 * pq2) - (q2 * pi2))) + (0.8 * self.im);
    }

    /// Advance the core by one bar `today` (`>= start`), returning its
    /// [`HtBar`]. This is the verbatim body of [`ht_core`]'s main loop — the single
    /// source of truth shared by the full compute and every resume, guaranteeing
    /// bit-identical continuation.
    #[inline(always)]
    pub(super) fn step(&mut self, price: &[f64], today: usize) -> HtBar {
        // two bodies, chosen once a row: the plain one is TA-Lib's expressions as they are
        if self.careful { self.step_as::<true>(price, today) } else { self.step_as::<false>(price, today) }
    }

    /// [`Self::step_as`] over the bars `bars`, each bar's [`HtBar`] handed to `each`.
    #[inline(always)]
    pub(super) fn steps<const CAREFUL: bool>(&mut self, price: &[f64], bars: std::ops::Range<usize>, mut each: impl FnMut(&Self, usize, HtBar)) {
        for today in bars {
            let bar = self.step_as::<CAREFUL>(price, today);
            each(self, today, bar);
        }
    }

    /// [`Self::step`] with a careful discriminator (`CAREFUL`) or the plain one — a full
    /// pass chooses it once ([`crate::raw::indicators::hilbert`]'s `ht_pass!`), so a pass
    /// of ordinary prices compiles to the plain body alone.
    #[inline(always)]
    pub(super) fn step_as<const CAREFUL: bool>(&mut self, price: &[f64], today: usize) -> HtBar {
        // TA-Lib's C source, expression by expression, in plain IEEE arithmetic — no fused
        // multiply-add: the same value on every platform, bit-identical to a TA-Lib build
        // that does not contract `x*y + z` (x86-64 without FMA, as the manylinux wheels
        // are built). A build that contracts (clang on arm64) rounds those expressions
        // once instead of twice and differs in the last bits; where the discriminator
        // works on rounding noise (flat or step prices) its phase may then differ.
        let adj = (0.075 * self.period) + 0.54;
        // All callers keep `today` inside the input slice; this is the innermost
        // loop for every Hilbert-derived indicator.
        let today_value = unsafe { *price.get_unchecked(today) };
        let smoothed = self.wma.push(price, today, today_value);
        let even = self.even;
        self.even = !even;

        let (i1, q1, q2, i2);
        if even {
            let det = self
                .detrender
                .transform_even(smoothed, self.hilbert_idx, adj);
            let q1c = self.q1v.transform_even(det, self.hilbert_idx, adj);
            let jiv = self
                .ji
                .transform_even(self.i1_even_prev3, self.hilbert_idx, adj);
            let jqv = self.jq.transform_even(q1c, self.hilbert_idx, adj);
            self.hilbert_idx += 1;
            if self.hilbert_idx == 3 {
                self.hilbert_idx = 0;
            }
            q2 = (0.2 * (q1c + jiv)) + (0.8 * self.prev_q2);
            i2 = (0.2 * (self.i1_even_prev3 - jqv)) + (0.8 * self.prev_i2);
            i1 = self.i1_even_prev3;
            q1 = q1c;
            self.i1_odd_prev3 = self.i1_odd_prev2;
            self.i1_odd_prev2 = det;
        } else {
            let det = self
                .detrender
                .transform_odd(smoothed, self.hilbert_idx, adj);
            let q1c = self.q1v.transform_odd(det, self.hilbert_idx, adj);
            let jiv = self
                .ji
                .transform_odd(self.i1_odd_prev3, self.hilbert_idx, adj);
            let jqv = self.jq.transform_odd(q1c, self.hilbert_idx, adj);
            q2 = (0.2 * (q1c + jiv)) + (0.8 * self.prev_q2);
            i2 = (0.2 * (self.i1_odd_prev3 - jqv)) + (0.8 * self.prev_i2);
            i1 = self.i1_odd_prev3;
            q1 = q1c;
            self.i1_even_prev3 = self.i1_even_prev2;
            self.i1_even_prev2 = det;
        }

        // Homodyne discriminator -> dominant cycle period.
        if CAREFUL {
            self.discriminate(i2, q2);
        } else {
            self.re = (0.2 * ((i2 * self.prev_i2) + (q2 * self.prev_q2))) + (0.8 * self.re);
            self.im = (0.2 * ((i2 * self.prev_q2) - (q2 * self.prev_i2))) + (0.8 * self.im);
        }
        self.prev_q2 = q2;
        self.prev_i2 = i2;
        let prev_period = self.period;
        if self.im != 0.0 && self.re != 0.0 {
            self.period = 360.0 / ((self.im / self.re).atan() * RAD2DEG);
        }
        let hi = 1.5 * prev_period;
        if self.period > hi {
            self.period = hi;
        }
        let lo = 0.67 * prev_period;
        if self.period < lo {
            self.period = lo;
        }
        // Explicit bounds, not `clamp`, in this innermost Hilbert loop: keep the
        // hot-path codegen stable and the NaN handling obvious.
        #[allow(clippy::manual_clamp)]
        if self.period < 6.0 {
            self.period = 6.0;
        } else if self.period > 50.0 {
            self.period = 50.0;
        }
        self.period = (0.2 * self.period) + (0.8 * prev_period);
        self.smooth_period = (0.33 * self.period) + (0.67 * self.smooth_period);

        HtBar {
            smooth_period: self.smooth_period,
            smoothed,
            i1,
            q1,
        }
    }

    /// Serialise to `CORE_STATE_LEN` `f64` words (see the type doc for the layout).
    pub(super) fn serialize(&self) -> Vec<f64> {
        let mut v = vec![0.0; CORE_STATE_LEN];
        self.write_state(&mut v);
        v
    }

    /// Serialise into a buffer that also holds a derived indicator's state.
    pub(super) fn serialize_with_tail(&self, tail: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; CORE_STATE_LEN + tail.len()];
        let (core, rest) = v.split_at_mut(CORE_STATE_LEN);
        self.write_state(core);
        rest.copy_from_slice(tail);
        v
    }

    pub(super) fn write_state(&self, v: &mut [f64]) {
        v[..5].copy_from_slice(&[self.wma.sub, self.wma.sum, self.wma.trailing,
            self.hilbert_idx as f64, if self.even { 1.0 } else { 0.0 }]);
        for (i, channel) in [&self.detrender, &self.q1v, &self.ji, &self.jq].iter().enumerate() {
            channel.write_state(&mut v[5 + i * 10..15 + i * 10]);
        }
        v[45..CORE_STATE_LEN].copy_from_slice(&[self.period, self.smooth_period,
            self.prev_i2, self.prev_q2, self.re, self.im, self.i1_odd_prev3,
            self.i1_even_prev3, self.i1_odd_prev2, self.i1_even_prev2,
            self.spread as f64, self.lowered as f64]);
    }

    /// Reconstruct from the first `CORE_STATE_LEN` words of `s` (inverse of
    /// [`serialize`](Self::serialize)); `None` if `s` is too short or is no state a
    /// computation wrote — the ring cursor not one of `0..3` or the parity not `0` / `1`
    /// (the cursor indexes the channels' rings unchecked, so it is validated here).
    pub(super) fn deserialize(s: &[f64]) -> Option<Self> {
        if s.len() < CORE_STATE_LEN {
            return None;
        }
        let wma = PriceWma {
            sub: s[0],
            sum: s[1],
            trailing: s[2],
        };
        let hilbert_idx = ring_index(s[3], 3)?;
        let even = match s[4] {
            0.0 => false,
            1.0 => true,
            _ => return None,
        };
        let mut off = 5usize;
        let detrender = HilbertVar::from_state(s, &mut off);
        let q1v = HilbertVar::from_state(s, &mut off);
        let ji = HilbertVar::from_state(s, &mut off);
        let jq = HilbertVar::from_state(s, &mut off);
        // The cycle period and its smoothing never pass `SMOOTH_PRICE_SIZE` bars (the
        // transform clamps the period to 6..=50; a non-finite price leaves them NaN,
        // which reads as no window): they size the DFT's window and index its table
        // unchecked, so a state naming a longer cycle is validated away here too.
        if s[off] > SMOOTH_PRICE_SIZE as f64 || s[off + 1] > SMOOTH_PRICE_SIZE as f64 {
            return None;
        }
        // The spread brings a finite term into range (`|spread| <= 1100`); the lowering
        // is `0` or `HT_LOWERED`: any other word is no state a computation wrote.
        let spread = s[off + 10];
        let lowered = s[off + 11];
        let (spread, lowered) = if spread == 0.0 && lowered == 0.0 {
            (0, 0)
        } else {
            Self::decode_scale(spread, lowered)?
        };
        Some(HtCoreState {
            wma,
            hilbert_idx,
            even,
            detrender,
            q1v,
            ji,
            jq,
            period: s[off],
            smooth_period: s[off + 1],
            prev_i2: s[off + 2],
            prev_q2: s[off + 3],
            re: s[off + 4],
            im: s[off + 5],
            i1_odd_prev3: s[off + 6],
            i1_even_prev3: s[off + 7],
            i1_odd_prev2: s[off + 8],
            i1_even_prev2: s[off + 9],
            spread,
            lowered,
            // a resume decides it from the prices it reads ([`HtCoreState::follow`])
            careful: true,
        })
    }

    /// Validate the scale words carried only by extreme-magnitude histories.
    #[cold]
    #[inline(never)]
    fn decode_scale(spread: f64, lowered: f64) -> Option<(i32, i32)> {
        if spread.fract() != 0.0 || spread.abs() > 1100.0 || (lowered != 0.0 && lowered != HT_LOWERED as f64) {
            return None;
        }
        Some((spread as i32, lowered as i32))
    }
}

/// Run TA-Lib's shared Hilbert core over the whole series from the family's first
/// recurrence bar `start`. `out[i]` is meaningful for `i >= start` only.
pub(super) fn ht_core<const CAREFUL: bool>(price: &[f64], start: usize, lowered: i32) -> Vec<HtBar> {
    let n = price.len();
    let mut bars = vec![HtBar::default(); n];
    if n <= start {
        return bars;
    }
    let mut core = HtCoreState::seed(price, start, lowered, CAREFUL);
    core.steps::<CAREFUL>(price, start..n, |_, today, bar| bars[today] = bar);
    bars
}

/// Rolling Dominant-Cycle-Phase accumulator (shared by `HT_DCPHASE`, `HT_SINE`
/// and `HT_TRENDMODE`). `push` consumes one bar and returns its DC phase in
/// degrees; the phase carries across bars (the `imagPart == 0` branch nudges the
/// previous value by ±90°).
/// Twiddle factors `(sin(t), cos(t))` with `t = (i·2π)/p` — TA-Lib's own argument, `2π` as
/// its `atan(1)·8`, product before quotient — for every DC period `p ≤ SMOOTH_PRICE_SIZE`,
/// indexed `[p][i]`. Built once on first use so the DC-phase DFT reads the very values
/// TA-Lib computes per bar instead of recomputing them. Row `p = 0` (a degenerate empty
/// window) is never summed.
type DftTwiddle = [[(f64, f64); SMOOTH_PRICE_SIZE]; SMOOTH_PRICE_SIZE + 1];
static DFT_TWIDDLE: OnceLock<Box<DftTwiddle>> = OnceLock::new();

fn build_dft_twiddle() -> Box<DftTwiddle> {
    let mut t: Box<DftTwiddle> = Box::new([[(0.0, 0.0); SMOOTH_PRICE_SIZE]; SMOOTH_PRICE_SIZE + 1]);
    let deg2rad_by_360 = 1f64.atan() * 8.0;
    for (p, row) in t.iter_mut().enumerate().skip(1) {
        for (i, slot) in row.iter_mut().enumerate().take(p) {
            *slot = fused_sin_cos((i as f64 * deg2rad_by_360) / p as f64);
        }
    }
    t
}

/// `(sin t, cos t)` from the platform's fused sine-cosine routine — what an optimising
/// compiler turns TA-Lib's `sin(t)` / `cos(t)` pair of one argument into, so the values
/// the oracle sums. Called directly, every build profile gets them, not only an
/// optimised one: Apple's `__sincos_stret` can differ from separate `sin` / `cos` in the
/// last bit, and on flat input the DFT's phase is made of exactly such bits.
#[cfg(target_vendor = "apple")]
fn fused_sin_cos(t: f64) -> (f64, f64) {
    #[repr(C)]
    struct SinCos {
        sin: f64,
        cos: f64,
    }
    extern "C" {
        fn __sincos_stret(x: f64) -> SinCos;
    }
    // SAFETY: a pure libm function of one finite or non-finite double.
    let r = unsafe { __sincos_stret(t) };
    (r.sin, r.cos)
}

/// `(sin t, cos t)` (see the Apple variant): elsewhere the standard pair. A platform whose
/// fused routine differs from it in the last bit needs its own variant — the bit-exact
/// Hilbert parity tests show it.
#[cfg(not(target_vendor = "apple"))]
fn fused_sin_cos(t: f64) -> (f64, f64) {
    t.sin_cos()
}

pub(super) struct DcPhase {
    smooth_price: [f64; SMOOTH_PRICE_SIZE],
    idx: usize,
    phase: f64,
}

impl DcPhase {
    pub(super) fn new() -> Self {
        Self {
            smooth_price: [0.0; SMOOTH_PRICE_SIZE],
            idx: 0,
            phase: 0.0,
        }
    }

    pub(super) fn push(&mut self, smoothed: f64, smooth_period: f64) -> f64 {
        self.smooth_price[self.idx] = smoothed;
        let dc_period_int = (smooth_period + 0.5) as usize;
        let mut real_part = 0.0f64;
        let mut imag_part = 0.0f64;
        let mut k = self.idx;
        // The DFT bins have the same sin/cos for every bar of the same period, so read them
        // from a twiddle table built once (lazily) for all periods — the values TA-Lib
        // computes per bar, without the per-bar transcendentals. Each `part += s*v` rounds
        // the product and the sum, in TA-Lib's order (see `HtCoreState::step`).
        let twiddle = &DFT_TWIDDLE.get_or_init(build_dft_twiddle)[dc_period_int];
        for &(s, c) in &twiddle[..dc_period_int] {
            let v = self.smooth_price[k];
            real_part += s * v;
            imag_part += c * v;
            k = if k == 0 { SMOOTH_PRICE_SIZE - 1 } else { k - 1 };
        }
        let abs_imag = imag_part.abs();
        if abs_imag > 0.0 {
            self.phase = (real_part / imag_part).atan() * RAD2DEG;
        } else if abs_imag <= 0.01 && real_part != 0.0 {
            // imagPart == 0 (TA-Lib's defensive carry): nudge the previous phase ±90°
            // by the sign of realPart. (real == 0 leaves the phase unchanged, as in
            // TA-Lib; folded into the guard so there is no empty fall-through branch.)
            self.phase += if real_part < 0.0 { -90.0 } else { 90.0 };
        }
        self.phase += 90.0;
        // Compensate for the one-bar lag of the weighted moving average.
        self.phase += 360.0 / smooth_period;
        if imag_part < 0.0 {
            self.phase += 180.0;
        }
        if self.phase > 315.0 {
            self.phase -= 360.0;
        }
        self.idx = if self.idx + 1 == SMOOTH_PRICE_SIZE {
            0
        } else {
            self.idx + 1
        };
        self.phase
    }

    /// Append this accumulator's state (`phase`, `idx`, then the 50-slot
    /// `smooth_price` ring) to `v`, for state-carry serialisation.
    pub(super) fn push_state(&self, v: &mut Vec<f64>) {
        v.push(self.phase);
        v.push(self.idx as f64);
        v.extend_from_slice(&self.smooth_price);
    }

    /// Reconstruct from `DCPHASE_STATE_LEN` words at `s[off..]`, advancing `off`.
    /// Inverse of [`DcPhase::push_state`]; `None` if `s` is too short or the ring index
    /// is not one of `0..SMOOTH_PRICE_SIZE`.
    pub(super) fn from_state(s: &[f64], off: &mut usize) -> Option<Self> {
        let o = *off;
        let words = s.get(o..o + DCPHASE_STATE_LEN)?;
        let mut smooth_price = [0.0f64; SMOOTH_PRICE_SIZE];
        smooth_price.copy_from_slice(&words[2..]);
        let idx = ring_index(words[1], SMOOTH_PRICE_SIZE)?;
        *off += DCPHASE_STATE_LEN;
        Some(DcPhase { smooth_price, idx, phase: words[0] })
    }
}

/// A ring cursor read from a carried state word: a whole number in `0..len`, else
/// `None` (a forged or corrupt state).
fn ring_index(word: f64, len: usize) -> Option<usize> {
    (word.fract() == 0.0 && word >= 0.0 && word < len as f64).then_some(word as usize)
}

/// Words in a serialised [`DcPhase`] (`phase` + `idx` + the 50-slot ring).
pub(super) const DCPHASE_STATE_LEN: usize = 2 + SMOOTH_PRICE_SIZE;

/// DC phase per bar (degrees) over a [`PHASE_START`] core; index `< PHASE_START` holds
/// the pre-loop state `0.0` so `phase[i-1]` is valid at `i == PHASE_START`.
pub(super) fn dcphase_all(core: &[HtBar]) -> Vec<f64> {
    let n = core.len();
    let mut out = vec![0.0f64; n];
    let mut dc = DcPhase::new();
    for i in PHASE_START..n {
        out[i] = dc.push(core[i].smoothed, core[i].smooth_period);
    }
    out
}

/// One trendline bar's dominant-cycle-window raw-price average: TA-Lib's backward
/// rescan `price[today] + price[today-1] + …` over `DCPeriod` bars, divided by the
/// period. The single definition the full compute, `*_final_state` and the resume
/// share — so a resumed bar is bit-identical to the full one (a prefix-sum
/// difference would reassociate the sum, drift with the history length, and differ
/// from the rescan in the last bits). `DCPeriod <= SMOOTH_PRICE_SIZE`, so the rescan
/// is bounded.
#[inline]
pub(super) fn trendline_avg(price: &[f64], today: usize, smooth_period: f64) -> f64 {
    let dc_period_int = (smooth_period + 0.5) as usize;
    if dc_period_int == 0 {
        return 0.0;
    }
    // Newest to oldest, one add at a time: TA-Lib's order (rows before 0 add nothing).
    let lo = (today + 1).saturating_sub(dc_period_int);
    let sum = price[lo..=today].iter().rev().fold(0.0f64, |s, &x| s + x);
    sum / dc_period_int as f64
}

/// The trendline's 4/3/2/1-weighted `iTrend` recurrence over the dominant-cycle-window
/// averages ([`trendline_avg`]): the one owner of the trendline value, shared by
/// `HT_TRENDLINE`, `HT_TRENDMODE` and their resumes. Carries the last three averages.
#[derive(Clone, Copy, Default)]
pub(super) struct ITrend {
    it1: f64,
    it2: f64,
    it3: f64,
}

impl ITrend {
    /// Words in a serialised [`ITrend`].
    pub(super) const STATE_LEN: usize = 3;

    /// The trendline at bar `today`, advancing the recurrence: TA-Lib's
    /// `(4·avg + 3·it1 + 2·it2 + it3)/10`, left to right.
    #[inline]
    pub(super) fn push(&mut self, price: &[f64], today: usize, smooth_period: f64) -> f64 {
        let avg = trendline_avg(price, today, smooth_period);
        let value = (4.0 * avg + 3.0 * self.it1 + 2.0 * self.it2 + self.it3) / 10.0;
        self.it3 = self.it2;
        self.it2 = self.it1;
        self.it1 = avg;
        value
    }

    /// Append the three carried averages to `v`, for state-carry serialisation.
    pub(super) fn push_state(&self, v: &mut Vec<f64>) {
        v.extend_from_slice(&self.words());
    }

    pub(super) fn words(&self) -> [f64; Self::STATE_LEN] {
        [self.it1, self.it2, self.it3]
    }

    /// Reconstruct from [`ITrend::STATE_LEN`] words at `s[*off..]`, advancing `off`;
    /// `None` if `s` is too short. Inverse of [`ITrend::push_state`].
    pub(super) fn from_state(s: &[f64], off: &mut usize) -> Option<Self> {
        let &[it1, it2, it3] = s.get(*off..*off + Self::STATE_LEN)? else { return None };
        *off += Self::STATE_LEN;
        Some(ITrend { it1, it2, it3 })
    }
}
