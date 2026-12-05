//! The shared Hilbert-transform engine: the 4-bar WMA price smoother, the
//! quadrature Hilbert channels, the homodyne-discriminator core state, the
//! DC-phase accumulator, and the per-bar core (`ht_core`) every HT indicator
//! derives from. Internal to the `hilbert` module (items are `pub(super)`).

use volas_numeric::ieee::{MOMENT_LOWEST, ORDINARY_HIGH, ORDINARY_LOW};
use volas_numeric::scale::ScalePower;
use std::f64::consts::PI;
use std::sync::OnceLock;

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
    fn rescale(&mut self, shift: impl Fn(f64) -> f64) {
        self.odd = self.odd.map(&shift);
        self.even = self.even.map(&shift);
        self.prev_odd = shift(self.prev_odd);
        self.prev_even = shift(self.prev_even);
        self.prev_in_odd = shift(self.prev_in_odd);
        self.prev_in_even = shift(self.prev_in_even);
    }

    fn within(&self, limit: f64) -> bool {
        self.odd.into_iter().chain(self.even)
            .chain([self.prev_odd, self.prev_even, self.prev_in_odd, self.prev_in_even])
            .all(|w| w.abs() < limit)
    }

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
    /// Push the current price and load the trailing word for the next bar.
    #[inline]
    fn push(&mut self, new_price: f64, trailing: f64) -> f64 {
        self.sub += new_price;
        self.sub -= self.trailing;
        self.sum += new_price * 4.0;
        self.trailing = trailing;
        let smoothed = self.sum * 0.1;
        self.sum -= self.sub;
        smoothed
    }

    fn rescale(&mut self, shift: impl Fn(f64) -> f64) {
        self.sub = shift(self.sub);
        self.sum = shift(self.sum);
        self.trailing = shift(self.trailing);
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
    /// Units of the price-valued fields, and whether this bar changed those units.
    pub(super) lowered: ScalePower,
    pub(super) scale_change: i32,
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
/// i1_odd_prev3 i1_even_prev3 i1_odd_prev2 i1_even_prev2 | quiet careful spread(2) lowered(2)`. The WMA's price index is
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
    spread: ScalePower,
    /// The power of two the prices this core reads are lowered by — `0`, or
    /// [`ScalePower::LOWERED`] after the first price above `2^1000`.
    lowered: ScalePower,
    /// Consecutive bars inside the upper bound in the lowered state.
    quiet: usize,
    /// Whether the discriminator follows its terms' magnitudes
    /// ([`HtCoreState::discriminate`]): only for prices it reads that are not all
    /// ordinary (zero or in `[2⁻³⁸⁰, 2⁴⁸⁰]`, [`volas_numeric::ieee::slice_is_ordinary`]).
    careful: bool,
}

/// Number of words in a serialized core (see the layout on [`HtCoreState`]).
const CORE_SCALE_OFFSET: usize = 3 + 1 + 1 + 40 + 6 + 4 + 2;
pub(super) const CORE_STATE_LEN: usize = CORE_SCALE_OFFSET + 2 * ScalePower::WORDS;

/// A price above `2^1000` can overflow the smoother, channels or DFT. Lower the
/// live state and its subsequent inputs, then raise each price-valued output.
const SPREAD_LIMIT: i32 = 1100;
pub(super) const PRICE_HIGH: f64 = f64::from_bits((1023 + 1000) << 52);
const PRICE_HISTORY: usize = SMOOTH_PRICE_SIZE + 4;

impl HtCoreState {
    /// Seed the core from the first `start` bars (the WMA unrolled warm-up: 3 priming
    /// bars, then `start - 3` discarded pushes), leaving the state positioned to
    /// [`step`](Self::step) bar `start` — [`PERIOD_START`] or [`PHASE_START`], as the
    /// TA-Lib function of the family primes it. Requires `price.len() > start`.
    pub(super) fn seed<const CAREFUL: bool>(price: &[f64], start: usize) -> Self {
        let last_high = |rows: &[f64]| rows.iter().rposition(|x| x.abs() > PRICE_HIGH);
        let mut lowered = if CAREFUL && last_high(&price[..3]).is_some() { ScalePower::LOWERED } else { ScalePower::PLAIN };
        // WMA price-smoother seed (mirrors TA_WMA's unrolled initialisation).
        let [x, y, z] = [price[0], price[1], price[2]].map(|x| lowered.input(x));
        let mut wma = PriceWma {
            sub: (x + y) + z,
            sum: (x + y * 2.0) + z * 3.0,
            trailing: 0.0,
        };
        // The discarded warm-up pushes (bars `3..start`); each loads `price[bar-3]`.
        for bar in 3..start {
            if CAREFUL && lowered.is_plain() && price[bar].abs() > PRICE_HIGH {
                wma.rescale(volas_numeric::scale::lower);
                lowered = ScalePower::LOWERED;
            }
            let _ = wma.push(lowered.input(price[bar]), lowered.input(price[bar - 3]));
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
            spread: ScalePower::PLAIN,
            lowered,
            quiet: if lowered.is_plain() { 0 } else { start - (last_high(&price[..start]).unwrap_or(0) + 1) },
            careful: CAREFUL && !volas_numeric::ieee::slice_is_ordinary(&price[..start]),
        }
    }

    /// Whether `spread` lies inside the admitted range for `lowered` (`0` or [`ScalePower::LOWERED`]).
    #[inline]
    fn valid_spread(spread: i64, lowered: ScalePower) -> bool {
        (-i64::from(SPREAD_LIMIT)..=i64::from(SPREAD_LIMIT) - lowered.exponent()).contains(&spread)
    }

    /// Transfer the live, price-valued state to new units. Re-tag the
    /// discriminator's quadratic state so it retains its range and precision.
    /// Returns `None` without modifying `self` if `spread + change` overflows
    /// or leaves the admitted range.
    #[cold]
    #[inline(never)]
    pub(super) fn rescale_units(&mut self, change: i32) -> Option<()> {
        let next_spread = self.spread.exponent().checked_sub(i64::from(change))?;
        if !Self::valid_spread(next_spread, self.lowered) {
            return None;
        }
        self.apply_rescale(change, next_spread);
        self.careful |= next_spread != 0;
        Some(())
    }

    fn apply_rescale(&mut self, change: i32, next_spread: i64) {
        let scale = |word| volas_numeric::ieee::shift(word, change);
        self.wma.rescale(scale);
        for channel in [&mut self.detrender, &mut self.q1v, &mut self.ji, &mut self.jq] {
            channel.rescale(scale);
        }
        for word in [&mut self.prev_i2, &mut self.prev_q2, &mut self.i1_odd_prev3,
            &mut self.i1_even_prev3, &mut self.i1_odd_prev2, &mut self.i1_even_prev2] {
            *word = scale(*word);
        }
        self.spread = ScalePower::from_exponent(next_spread);
    }

    /// Whether every stored price-valued word in the core lies below `limit`.
    pub(super) fn within_magnitude(&self, limit: f64) -> bool {
        let limit = self.lowered.input(limit);
        [self.wma.sub, self.wma.sum, self.wma.trailing, self.prev_i2, self.prev_q2,
            self.i1_odd_prev3, self.i1_even_prev3, self.i1_odd_prev2, self.i1_even_prev2]
            .into_iter().all(|w| w.abs() < limit)
            && [&self.detrender, &self.q1v, &self.ji, &self.jq].into_iter().all(|c| c.within(limit))
    }

    #[cold]
    #[inline(never)]
    fn change_scale(&mut self, new_scale: ScalePower) -> i32 {
        let change = new_scale.exponent() - self.lowered.exponent();
        self.apply_rescale(change as i32, self.spread.exponent() - change);
        self.lowered = new_scale;
        self.quiet = 0;
        change as i32
    }

    #[inline]
    fn price_scale(&mut self, price: f64) -> i32 {
        if price.abs() > PRICE_HIGH {
            self.quiet = 0;
            return if self.lowered.is_plain() { self.change_scale(ScalePower::LOWERED) } else { 0 };
        }
        if self.lowered.is_plain() { return 0; }
        if self.quiet == PRICE_HISTORY && price != 0.0 && price.abs() < MOMENT_LOWEST {
            return self.change_scale(ScalePower::PLAIN);
        }
        self.quiet = (self.quiet + 1).min(PRICE_HISTORY);
        0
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
        if self.spread.is_plain() && (m == 0.0 || (ORDINARY_LOW..=ORDINARY_HIGH).contains(&m)) {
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
        let ordinary = |m: f64| m == 0.0 || (ORDINARY_LOW..=ORDINARY_HIGH).contains(&m) || m.is_nan();
        let prior = -self.spread.exponent() as i32;
        let mut spread = if ordinary(m) {
            0
        } else if ordinary(self.spread.input(m)) {
            prior
        } else {
            volas_numeric::ieee::unbiased_exponent(m).unwrap_or(0)
        };
        let carried = self.re.abs().max(self.im.abs());
        if spread < prior && carried > 0.0 && carried.is_finite() {
            // `re` / `im` grow by `2^(2·(old − new))`: keep them below `2⁹⁶⁰`
            spread = spread.max(prior - (960 - volas_numeric::ieee::unbiased_exponent(carried).unwrap_or(-1023)).div_euclid(2));
        }
        if spread != prior {
            let by = 2 * (prior - spread);
            self.re = volas_numeric::ieee::shift(self.re, by);
            self.im = volas_numeric::ieee::shift(self.im, by);
            self.spread = ScalePower::from_exponent(-i64::from(spread));
        }
        let s = |x: f64| self.spread.input(x);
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
        if self.careful || !volas_numeric::ieee::slice_is_ordinary(&price[today..=today]) {
            self.step_as::<true>(price, today)
        } else {
            self.step_as::<false>(price, today)
        }
    }

    /// [`Self::step_as`] over the bars `bars`, each bar's [`HtBar`] handed to `each`.
    /// The span is checked once against `price`, so its per-bar reads stay unchecked.
    #[inline(always)]
    pub(super) fn steps<const CAREFUL: bool>(&mut self, price: &[f64], bars: std::ops::Range<usize>, mut each: impl FnMut(&Self, usize, HtBar)) {
        assert!(bars.start >= 3 && bars.end <= price.len(), "Hilbert span {bars:?} outside {} bars", price.len());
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
        // The recurrence starts no earlier than bar 12.
        let trailing = unsafe { *price.get_unchecked(today - 3) };
        let scale_change = if CAREFUL { self.price_scale(today_value) } else { 0 };
        let lowered = if CAREFUL { self.lowered } else { ScalePower::PLAIN };
        let smoothed = self.wma.push(lowered.input(today_value), lowered.input(trailing));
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
        if CAREFUL && (self.careful || !volas_numeric::ieee::slice_is_ordinary(&price[today..=today])) {
            self.careful = true;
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
            lowered,
            scale_change,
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
        v[45..CORE_SCALE_OFFSET].copy_from_slice(&[self.period, self.smooth_period,
            self.prev_i2, self.prev_q2, self.re, self.im, self.i1_odd_prev3,
            self.i1_even_prev3, self.i1_odd_prev2, self.i1_even_prev2,
            self.quiet as f64, u8::from(self.careful) as f64]);
        let (spread, lowered) = v[CORE_SCALE_OFFSET..].split_at_mut(ScalePower::WORDS);
        spread.copy_from_slice(&self.spread.encode());
        lowered.copy_from_slice(&self.lowered.encode());
    }

    /// Reconstruct the fixed-size core written by [`serialize`](Self::serialize).
    /// The ring cursor indexes the channels' rings unchecked, so validate it
    /// along with the other encoded state fields before returning the core.
    pub(super) fn deserialize_in<const COMPLETE: bool>(s: &[f64; CORE_STATE_LEN]) -> Option<Self> {
        const MIN_PERIOD: f64 = 0.2 * 6.0;
        const MIN_SMOOTH_PERIOD: f64 = 0.33 * MIN_PERIOD;
        if COMPLETE && !s.iter().all(|w| w.is_finite()) {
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
        // Every serialized core has completed at least one step from the 0.0 seed,
        // clamping the raw period to 6..=50 before smoothing; the bounds keep the
        // DFT window and trendline rescan within `SMOOTH_PRICE_SIZE`.
        let in_cycle = |v: f64, min: f64| {
            (min..=SMOOTH_PRICE_SIZE as f64).contains(&v) || (!COMPLETE && v.is_nan())
        };
        if !in_cycle(s[off], MIN_PERIOD) || !in_cycle(s[off + 1], MIN_SMOOTH_PERIOD) {
            return None;
        }
        let quiet = ring_index(s[off + 10], PRICE_HISTORY + 1)?;
        let careful = match s[off + 11] {
            0.0 => false,
            1.0 => true,
            _ => return None,
        };
        let (spread, lowered) = s[CORE_SCALE_OFFSET..].split_at(ScalePower::WORDS);
        let (spread, lowered) = if spread.iter().chain(lowered).all(|word| word.to_bits() == 0) {
            (ScalePower::PLAIN, ScalePower::PLAIN)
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
            quiet,
            careful,
        })
    }

    /// Validate the scale words carried only by extreme-magnitude histories.
    #[cold]
    #[inline(never)]
    fn decode_scale(spread: &[f64], lowered: &[f64]) -> Option<(ScalePower, ScalePower)> {
        let (spread, lowered) = (ScalePower::decode(spread)?, ScalePower::decode(lowered)?);
        if !lowered.is_upper_range() {
            return None;
        }
        Self::valid_spread(spread.exponent(), lowered).then_some((spread, lowered))
    }
}

/// Run TA-Lib's shared Hilbert core over the whole series from the family's first
/// recurrence bar `start`. `out[i]` is meaningful for `i >= start` only.
pub(super) fn ht_core<const CAREFUL: bool>(price: &[f64], start: usize) -> Vec<HtBar> {
    let n = price.len();
    let mut bars = vec![HtBar::default(); n];
    if n <= start {
        return bars;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, start);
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

    #[inline(always)]
    pub(super) fn bar<const CAREFUL: bool>(&mut self, bar: HtBar) -> f64 {
        if CAREFUL && bar.scale_change != 0 {
            self.smooth_price = self.smooth_price.map(|x| volas_numeric::ieee::shift(x, bar.scale_change));
        }
        self.push(bar.smoothed, bar.smooth_period)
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
    pub(super) fn from_state_in<const COMPLETE: bool>(s: &[f64], off: &mut usize) -> Option<Self> {
        let o = *off;
        let words = s.get(o..o + DCPHASE_STATE_LEN)?;
        if COMPLETE && !words.iter().all(|w| w.is_finite()) {
            return None;
        }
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
    crate::guard::decode_state_count(word).filter(|&index| index < len)
}

/// Words in a serialised [`DcPhase`] (`phase` + `idx` + the 50-slot ring).
pub(super) const DCPHASE_STATE_LEN: usize = 2 + SMOOTH_PRICE_SIZE;

/// DC phase per bar (degrees) over a [`PHASE_START`] core; index `< PHASE_START` holds
/// the pre-loop state `0.0` so `phase[i-1]` is valid at `i == PHASE_START`.
pub(super) fn dcphase_all<const CAREFUL: bool>(core: &[HtBar]) -> Vec<f64> {
    let n = core.len();
    let mut out = vec![0.0f64; n];
    let mut dc = DcPhase::new();
    for i in PHASE_START..n {
        out[i] = dc.bar::<CAREFUL>(core[i]);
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
fn trendline_avg(price: &[f64], today: usize, smooth_period: f64, lowered: ScalePower) -> f64 {
    let dc_period_int = (smooth_period + 0.5) as usize;
    if dc_period_int == 0 {
        return 0.0;
    }
    // Newest to oldest, one add at a time: TA-Lib's order (rows before 0 add nothing).
    let lo = (today + 1).saturating_sub(dc_period_int);
    let rows = price[lo..=today].iter().rev();
    let sum = if lowered.is_plain() {
        rows.fold(0.0f64, |s, &x| s + x)
    } else {
        rows.fold(0.0f64, |s, &x| s + volas_numeric::scale::lower(x))
    };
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
    pub(super) fn push<const CAREFUL: bool>(&mut self, price: &[f64], today: usize, bar: HtBar) -> f64 {
        if CAREFUL && bar.scale_change != 0 {
            [self.it1, self.it2, self.it3] = self.words().map(|x| volas_numeric::ieee::shift(x, bar.scale_change));
        }
        let avg = trendline_avg(price, today, bar.smooth_period, if CAREFUL { bar.lowered } else { ScalePower::PLAIN });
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
    pub(super) fn from_state_in<const COMPLETE: bool>(s: &[f64], off: &mut usize) -> Option<Self> {
        let &[it1, it2, it3] = s.get(*off..*off + Self::STATE_LEN)? else { return None };
        if COMPLETE && (!it1.is_finite() || !it2.is_finite() || !it3.is_finite()) {
            return None;
        }
        *off += Self::STATE_LEN;
        Some(ITrend { it1, it2, it3 })
    }
}
