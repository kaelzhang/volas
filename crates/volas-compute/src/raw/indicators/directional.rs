// ---------------------------------------------------------------------------
// Directional movement — Wilder's +DM/-DM/TR, ±DI, DX, ADX, ADXR
// ---------------------------------------------------------------------------
//
// All seven derive from one-period directional movement and true range, smoothed by
// Wilder's *sum* recurrence (not the SMA-seeded average used by ATR): the seed is the
// sum of the first `period-1` one-period values, then `s = s - s/period + term`.
// Faithful port of TA-Lib 0.6.4 (`ta_PLUS_DM.c`, `ta_DX.c`, `ta_ADX.c`) in its own
// evaluation order — sums, ratios and the ADX average alike — so finite values agree to
// the last bit at ordinary magnitudes. Finite-input overflow is carried in a wider scale.
// TA-Lib's zero guards (`TA_IS_ZERO`, |x| < 1e-14) hold too — on the TR sum relative to
// the bar's price level below 1 ([`negligible_tr`]): ±DI is 0 on a ~0 TR sum;
// DX keeps its previous value on a ~0 TR sum or a ~0 DI sum, and ADX leaves its average
// untouched there. Every sum steps with Wilder's running sum ([`smoothing::wilder_sum`]);
// ADX averages DX with Wilder's average ([`smoothing::Wilder`]) — TA-Lib's arithmetic,
// owned there.

use volas_numeric::scale::ScaledState;
use crate::raw::smoothing;

/// The larger positive move wins. A tie admits neither move.
#[inline(always)]
fn dm_values<const BOUNDED: bool>([h, prev_h, l, prev_l]: [f64; 4]) -> [f64; 2] {
    let up = h - prev_h;
    let down = prev_l - l;
    if up > 0.0 && up > down { [up, 0.0] }
    else if down > 0.0 && down > up { [0.0, down] }
    else if !BOUNDED && up == f64::INFINITY && down == f64::INFINITY && [h, prev_h, l, prev_l].iter().all(|x| x.is_finite()) {
        // Both moves overflowed. The winner is only known in the lowered scale.
        [up, down]
    } else { [0.0, 0.0] }
}

#[inline(always)]
fn dm_at<const BOUNDED: bool>([h, l]: [&[f64]; 2], i: usize, scale: f64) -> [f64; 2] {
    dm_values::<BOUNDED>([h[i], h[i - 1], l[i], l[i - 1]].map(|x| x * scale))
}

#[inline(always)]
fn dm_tr_at<const BOUNDED: bool>([h, l, c]: [&[f64]; 3], i: usize, scale: f64) -> [f64; 3] {
    let [up, down] = dm_at::<BOUNDED>([h, l], i, scale);
    let reads = [h[i], l[i], c[i - 1]];
    let tr = if BOUNDED { super::tr_value(reads) } else { super::tr_scaled(reads, scale) };
    [up, down, tr]
}

/// The bar a Wilder sum over `period` seeds at: `period - 1`, but never bar 0 — the
/// one-period term reads the prior bar, so bar 0 has none. Period 1 therefore seeds
/// at bar 1 with that bar's own term (TA-Lib `PLUS_DM` / `MINUS_DM`: lookback 1, the
/// raw one-bar movement). `None` for period 0. The one owner of that boundary — the
/// ±DM kernels, their resumes and their lookback all read it.
pub fn wilder_seed_bar(period: usize) -> Option<usize> {
    (period > 0).then(|| (period - 1).max(1))
}

/// Run `$body` with `$step` bound to [`smoothing::wilder_sum`] for `$period`, the choice made
/// once: each arm is its own monomorphic fold, so a full computation's hot loop carries
/// no per-bar period test.
macro_rules! with_wilder_step {
    ($period:expr, |$step:ident| $body:expr) => {{
        let pf = $period as f64;
        if pf == 1.0 {
            let $step = |s: f64, term: f64| smoothing::wilder_sum(s, 1.0, term);
            $body
        } else {
            let $step = |s: f64, term: f64| smoothing::wilder_sum(s, pf, term);
            $body
        }
    }};
}

/// Wilder's running sum from its row-ordered seed through the steady recurrence.
fn dm_fold<const LINE: usize>(
    bars: [&[f64]; 2], period: usize, bounded: bool, row: impl FnMut(usize, ScaledState<1>),
) -> Option<ScaledState<1>> {
    if !crate::raw::indicators::same_len(&bars) { return None; }
    if bounded { dm_walk::<LINE, true>(bars, period, row) }
    else { dm_walk::<LINE, false>(bars, period, row) }
}

fn dm_walk<const LINE: usize, const BOUNDED: bool>(
    bars: [&[f64]; 2], period: usize, mut row: impl FnMut(usize, ScaledState<1>),
) -> Option<ScaledState<1>> {
    let n = bars[0].len();
    let seed = wilder_seed_bar(period).filter(|&s| s < n)?;
    if BOUNDED {
        let mut sum = 0.0;
        for i in 1..=seed {
            sum += dm_at::<true>(bars, i, 1.0)[LINE];
        }
        row(seed, ScaledState::plain([sum]));
        with_wilder_step!(period, |step| {
            for i in seed + 1..n {
                sum = step(sum, dm_at::<true>(bars, i, 1.0)[LINE]);
                row(i, ScaledState::plain([sum]));
            }
        });
        return Some(ScaledState::plain([sum]));
    }
    let mut sum = ScaledState::plain([0.0]);
    for i in 1..=seed {
        sum.advance(|[s], scale| [s + dm_at::<false>(bars, i, scale)[LINE]]);
    }
    row(seed, sum);
    with_wilder_step!(period, |step| {
        for i in seed + 1..n {
            dm_step::<LINE>(&mut sum, bars, i, period, step);
            row(i, sum);
        }
    });
    Some(sum)
}

#[inline(always)]
fn dm_step<const LINE: usize>(
    sum: &mut ScaledState<1>, bars: [&[f64]; 2], i: usize, period: usize, step: impl Fn(f64, f64) -> f64,
) {
    if period == 1 {
        // The identity step reads only the current term, down to subnormal precision.
        *sum = ScaledState::plain([0.0]);
    }
    sum.advance(|[prev], scale| [step(prev, dm_at::<false>(bars, i, scale)[LINE])]);
}

fn dm<const LINE: usize>(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; high.len()];
    dm_fold::<LINE>([high, low], period, bounded, |i, sum| out[i] = sum.value());
    out
}

/// Wilder-smoothed +DM (TA-Lib PLUS_DM). Lookback `period-1`, and 1 at period 1.
pub fn plus_dm(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    plus_dm_with(high, low, period, false)
}

/// plus_dm using a known price bound.
pub fn plus_dm_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    dm::<0>(high, low, period, bounded)
}

/// Wilder-smoothed -DM (TA-Lib MINUS_DM). Lookback `period-1`, and 1 at period 1.
pub fn minus_dm(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    minus_dm_with(high, low, period, false)
}

/// minus_dm using a known price bound.
pub fn minus_dm_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    dm::<1>(high, low, period, bounded)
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
fn negligible_tr(x: f64, level: f64) -> bool {
    x.abs() < TA_ZERO && negligible_tr_below(x.abs(), level)
}

/// TA-Lib's absolute zero bound, `TA_IS_ZERO`'s `0.00000000000001`.
const TA_ZERO: f64 = 1e-14;

/// [`negligible_tr`] for `|x| < 1e-14`: whether it is below the bound at `level`.
#[cold]
fn negligible_tr_below(x: f64, level: f64) -> bool {
    x == 0.0 || x < TA_ZERO * level.abs().min(1.0)
}

/// `100·(dm_sm/tr_sm)` (TA-Lib's order) with its ~0-TR guard, TA-Lib's own at the bar's
/// `level` (its high) of magnitude 1 or more and scaled with it below
/// ([`negligible_tr`]) — one row's ±DI, the one owner of that
/// rule for the full computation and the resumes. At period 1, TA-Lib publishes zero
/// without reading TR when there is no directional movement. Keep that branch before
/// division too: an arithmetic NaN TR must not turn an absent movement into NaN.
#[inline]
pub(super) fn di_val(dm_sm: f64, tr_sm: f64, period: usize, level: f64) -> f64 {
    if (period == 1 && dm_sm == 0.0) || negligible_tr(tr_sm, level) {
        0.0
    } else {
        volas_numeric::algebra::ratio_product(dm_sm, tr_sm, 100.0)
    }
}

/// One bar's DX from the +DM / −DM / TR sums in TA-Lib's order
/// `100·(|−DI − +DI| / (−DI + +DI))`; `None` where TA-Lib's guards stop it — a ~0 TR
/// sum at the bar's `level` (see [`di_val`]) or a ~0 DI sum (DI is scale-free, so that
/// constant is TA-Lib's at every scale). The one owner of that rule for the full computation and the
/// resumes.
#[inline]
pub(super) fn dx_val(sp: f64, sm: f64, st: f64, level: f64) -> Option<f64> {
    if negligible_tr(st, level) {
        return None;
    }
    let minus_di = 100.0 * (sm / st);
    let plus_di = 100.0 * (sp / st);
    let sum = minus_di + plus_di;
    // "is zero", like TA_IS_ZERO: a NaN sum is not, and its DX is NaN
    if sum.abs() < TA_ZERO { None } else { Some(100.0 * ((minus_di - plus_di).abs() / sum)) }
}

/// Keep the price guard in the same units as the carried TR, including its cap at 1.
#[inline(always)]
fn guard_level(level: f64, lowered: bool) -> f64 {
    if lowered { volas_numeric::scale::lower(level.abs().min(1.0)) } else { level }
}

#[inline(always)]
fn di_read<const LINE: usize>(sums: ScaledState<3>, period: usize, level: f64) -> f64 {
    sums.read_scale_free(|s, lowered| di_val(s[LINE], s[2], period, guard_level(level, lowered)))
}

#[inline(always)]
fn dx_read(sums: ScaledState<3>, level: f64) -> Option<f64> {
    sums.read_scale_free(|[sp, sm, st], lowered| dx_val(sp, sm, st, guard_level(level, lowered)))
}

/// A guarded bar keeps the previous DX (zero on the first row).
#[inline]
fn dx_out(prev: f64, sums: ScaledState<3>, level: f64) -> f64 {
    dx_read(sums, level).unwrap_or(prev)
}

/// ADX's average after a bar with DX `dx`: one step of Wilder's average `avg`
/// (`((adx·(p − 1)) + dx) / p`), and unchanged on a guarded bar (TA-Lib `TA_ADX` updates
/// it only when both guards pass).
#[inline]
pub(super) fn adx_next(adx: f64, avg: smoothing::Wilder, dx: Option<f64>) -> f64 {
    // DX is in [0, 100]: its average cannot leave the range (no rescue)
    match dx {
        Some(d) => avg.plain(adx, d),
        None => adx,
    }
}

/// Traverse the three Wilder sums together. Rows start at `period`, after
/// the ordered sum of the first `period - 1` terms.
fn dm_tr_fold(
    high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool,
    row: impl FnMut(usize, ScaledState<3>),
) -> Option<ScaledState<3>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let bars = [high, low, close];
    if bounded { dm_tr_walk::<true>(bars, period, row) }
    else { dm_tr_walk::<false>(bars, period, row) }
}

fn dm_tr_walk<const BOUNDED: bool>(
    [high, low, close]: [&[f64]; 3], period: usize, mut row: impl FnMut(usize, ScaledState<3>),
) -> Option<ScaledState<3>> {
    let n = high.len();
    if period == 0 || period >= n {
        return None;
    }
    let bars = [high, &low[..n], &close[..n - 1]];
    if BOUNDED {
        let [mut p, mut m, mut t] = [0.0; 3];
        for i in 1..period {
            let [dp, dm, tr] = dm_tr_at::<true>(bars, i, 1.0);
            p += dp;
            m += dm;
            t += tr;
        }
        with_wilder_step!(period, |step| {
            for i in period..n {
                let [dp, dm, tr] = dm_tr_at::<true>(bars, i, 1.0);
                p = step(p, dp);
                m = step(m, dm);
                t = step(t, tr);
                row(i, ScaledState::plain([p, m, t]));
            }
        });
        return Some(ScaledState::plain([p, m, t]));
    }
    let mut sums = ScaledState::plain([0.0; 3]);
    for i in 1..period {
        sums.advance(|[p, m, t], scale| {
            let [dp, dm, tr] = dm_tr_at::<false>(bars, i, scale);
            [p + dp, m + dm, t + tr]
        });
    }
    with_wilder_step!(period, |step| {
        for i in period..n {
            dm_tr_step(&mut sums, bars, i, period, step);
            row(i, sums);
        }
    });
    Some(sums)
}

#[inline(always)]
fn dm_tr_step(
    sums: &mut ScaledState<3>, bars: [&[f64]; 3], i: usize, period: usize,
    step: impl Fn(f64, f64) -> f64,
) {
    if period == 1 {
        *sums = ScaledState::plain([0.0; 3]);
    }
    sums.advance(|[p, m, t], scale| {
        let [dp, dm, tr] = dm_tr_at::<false>(bars, i, scale);
        [step(p, dp), step(m, dm), step(t, tr)]
    });
}

/// +DI (TA-Lib PLUS_DI). Lookback `period`.
pub fn plus_di(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    plus_di_with(high, low, close, period, false)
}

/// plus_di using a known price bound.
pub fn plus_di_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    dm_tr_fold(high, low, close, period, bounded, |i, sums| out[i] = di_read::<0>(sums, period, high[i]));
    out
}

/// -DI (TA-Lib MINUS_DI). Lookback `period`.
pub fn minus_di(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    minus_di_with(high, low, close, period, false)
}

/// minus_di using a known price bound.
pub fn minus_di_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    dm_tr_fold(high, low, close, period, bounded, |i, sums| out[i] = di_read::<1>(sums, period, high[i]));
    out
}

/// Directional Movement Index `DX = 100·|+DI − −DI| / (+DI + −DI)` (TA-Lib DX); a bar
/// TA-Lib's guards stop repeats the previous DX ([`dx_out`]). Lookback `period`.
pub fn dx(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    dx_with(high, low, close, period, false)
}

/// dx using a known price bound.
pub fn dx_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    let mut prev = 0.0;
    dm_tr_fold(high, low, close, period, bounded, |i, sums| {
        prev = dx_out(prev, sums, high[i]);
        out[i] = prev;
    });
    out
}

/// The ADX of every bar from its seed (`2·period − 1`), handed to `row(i, [sp, sm, st],
/// adx)` with the sums it came from: the seed is the mean of the DX of bars
/// `[period, 2·period)` (a guarded bar adds nothing, as in TA-Lib), then [`adx_next`].
/// The one owner of ADX's seed and recurrence for the full computation and the states
/// the resumes start from. Folded in the sums' traversal ([`dm_tr_fold`]).
fn adx_fold(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    bounded: bool,
    row: impl FnMut(usize, ScaledState<3>, f64),
) {
    if bounded {
        adx_walk::<true>([high, low, close], period, row);
    } else {
        adx_walk::<false>([high, low, close], period, row);
    }
}

fn adx_walk<const BOUNDED: bool>(
    bars: [&[f64]; 3],
    period: usize,
    mut row: impl FnMut(usize, ScaledState<3>, f64),
) {
    // saturating: a first row past `usize` is one no series reaches
    let (pf, first) = (period as f64, period.saturating_mul(2).saturating_sub(1));
    let average = smoothing::Wilder::new(period);
    let (mut sum, mut avg) = (0.0, 0.0);
    dm_tr_walk::<BOUNDED>(bars, period, |i, sums| {
        let level = bars[0][i];
        let dx = if BOUNDED {
            let [plus, minus, tr] = sums.values();
            dx_val(plus, minus, tr, level)
        } else {
            dx_read(sums, level)
        };
        if i > first {
            avg = adx_next(avg, average, dx);
        } else {
            sum += dx.unwrap_or(0.0);
            if i < first {
                return;
            }
            avg = sum / pf;
        }
        row(i, sums, avg);
    });
}

/// Average Directional Movement Index (TA-Lib ADX, [`adx_fold`]). Lookback
/// `2·period-1`.
pub fn adx(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    adx_with(high, low, close, period, false)
}

/// adx using a known price bound.
pub fn adx_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let warm = if period == 0 { high.len() } else { period.saturating_mul(2).saturating_sub(1) };
    let mut out = crate::buf::OutBuf::warmup(high.len(), warm);
    // SAFETY: `adx_fold` emits rows it read from `high` (`bars[0][i]`), so `i < high.len()`.
    adx_fold(high, low, close, period, bounded, |i, _, adx| unsafe { out.set(i, adx) });
    out.finish()
}

/// Average Directional Movement Index Rating: `(ADX[i] + ADX[i−(period−1)]) / 2`
/// (TA-Lib ADXR). Lookback `3·period-2`.
pub fn adxr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    adxr_with(high, low, close, period, false)
}

/// adxr using a known price bound.
pub fn adxr_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    let a = adx_with(high, low, close, period, bounded);
    let n = a.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 {
        return out;
    }
    let off = period - 1;
    // saturating: a first row past `usize` is one no series reaches
    for i in period.saturating_mul(3).saturating_sub(2)..n {
        out[i] = (a[i] + a[i - off]) / 2.0;
    }
    out
}

mod resume;
pub use resume::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    #[test]
    fn tas_zero_is_its_own_at_ordinary_levels_and_scales_below_one() {
        // at a level of 1 or more: TA-Lib's `|x| < 1e-14`
        for level in [1.0, -3.0, 1e300, f64::NAN] {
            assert!(negligible_tr(9e-15, level) && negligible_tr(-9e-15, level) && negligible_tr(0.0, level));
            assert!(!negligible_tr(1e-14, level) && !negligible_tr(f64::NAN, level));
        }
        // below: relative to the level, a zero always negligible
        assert!(!negligible_tr(9e-15, 0.5) && negligible_tr(4e-15, 0.5));
        assert!(negligible_tr(0.0, 0.0) && !negligible_tr(1e-320, 0.0) && !negligible_tr(1e-310, 1e-300));
        assert!(negligible_tr(1e-315, 1e-300));
    }

    /// Every directional resume, fed the carried Wilder accumulator(s) of a full compute
    /// over the head, reproduces the tail of a full compute over the whole input —
    /// bit-for-bit. Iterating `from` over an oscillating OHLC series advances the fused
    /// `dm1`/`tr_at` recurrences through their steady state for all seven families.
    #[test]
    fn directional_resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(120);
        let p = 14usize;

        // ±DM warm up at `period-1`; ±DI/DX at `period`; ADX at `2p-1`; ADXR at `3p-2`.
        // Pick `from` values comfortably past each family's seed (the largest seed is
        // ADXR's 3*14-2 = 40), so every head produces a valid carried state.
        for &from in &[41usize, 45, 60, 90, 119] {
            let h = &high[..from];
            let l = &low[..from];
            let c = &close[..from];

            let st = plus_dm_final_state(h, l, p).unwrap();
            let mut tail = Vec::new();
            let _ = plus_dm_resume(&high, &low, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &plus_dm(&high, &low, p)[from..], "plus_dm");

            let st = minus_dm_final_state(h, l, p).unwrap();
            let mut tail = Vec::new();
            let _ = minus_dm_resume(&high, &low, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &minus_dm(&high, &low, p)[from..], "minus_dm");

            let st = plus_di_final_state(h, l, c, p).unwrap();
            let mut tail = Vec::new();
            let _ = plus_di_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &plus_di(&high, &low, &close, p)[from..], "plus_di");

            let st = minus_di_final_state(h, l, c, p).unwrap();
            let mut tail = Vec::new();
            let _ = minus_di_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &minus_di(&high, &low, &close, p)[from..], "minus_di");

            let st = dx_final_state(h, l, c, p).unwrap();
            let mut tail = Vec::new();
            let _ = dx_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &dx(&high, &low, &close, p)[from..], "dx");

            let st = adx_final_state(h, l, c, p).unwrap();
            let mut tail = Vec::new();
            let _ = adx_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &adx(&high, &low, &close, p)[from..], "adx");

            let st = adxr_final_state(h, l, c, p).unwrap();
            let mut tail = Vec::new();
            let _ = adxr_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
            assert_bits(&tail, &adxr(&high, &low, &close, p)[from..], "adxr");
        }
    }

    /// `from == 0` resumes decline (no prior bar to read the one-period term from) — the
    /// early `None` arm of every `*_resume`.
    #[test]
    fn directional_resume_declines_at_from_zero() {
        let (high, low, close) = ohlc(60);
        let p = 14usize;
        let dummy = vec![0.0; 8]; // longer than any family's state, unread on the None path
        assert!(plus_dm_resume(&high, &low, p, 0, &dummy, &mut Vec::new()).is_none()); // :284
        assert!(minus_dm_resume(&high, &low, p, 0, &dummy, &mut Vec::new()).is_none()); // :305
        assert!(plus_di_resume(&high, &low, &close, p, 0, &dummy, &mut Vec::new()).is_none()); // :378
        assert!(minus_di_resume(&high, &low, &close, p, 0, &dummy, &mut Vec::new()).is_none()); // :409
        assert!(dx_resume(&high, &low, &close, p, 0, &dummy, &mut Vec::new()).is_none()); // :457
        assert!(adx_resume(&high, &low, &close, p, 0, &dummy, &mut Vec::new()).is_none()); // :525
        assert!(adxr_resume(&high, &low, &close, p, 0, &dummy, &mut Vec::new()).is_none()); // :605
    }

    /// `*_final_state` declines before the indicator seeds, so the caller keeps the
    /// full-recompute fallback: `period >= n` for the Wilder-sum families, `period == 0`
    /// and the staged `2p-1 >= n` / `3p-2 >= n` seeds for ADX / ADXR.
    #[test]
    fn directional_final_state_declines_before_seed() {
        let (high, low, close) = ohlc(120);
        // period >= n -> the Wilder sum never seeds.
        assert!(plus_dm_final_state(&high, &low, 200).is_none()); // :236
        assert!(minus_dm_final_state(&high, &low, 200).is_none());
        assert!(plus_di_final_state(&high, &low, &close, 200).is_none()); // :322 (via dm_tr_sums_final)
        assert!(minus_di_final_state(&high, &low, &close, 200).is_none());
        assert!(dx_final_state(&high, &low, &close, 200).is_none());
        // ADX: period == 0 (:476) and 2*period-1 >= n (:480).
        assert!(adx_final_state(&high, &low, &close, 0).is_none());
        assert!(adx_final_state(&high, &low, &close, 70).is_none());
        // ADXR: period == 0 (:550) and 3*period-2 >= n (:553).
        assert!(adxr_final_state(&high, &low, &close, 0).is_none());
        assert!(adxr_final_state(&high, &low, &close, 50).is_none());
    }

    /// The TA-Lib ~0-divisor guards in `di_val` / `dx_val` — which are reached only on the
    /// RESUME paths (the public `plus_di`/`dx` use their own inline `di`/loop). Drive the
    /// resumes with degenerate inputs so every zero arm fires.
    #[test]
    fn di_dx_zero_divisor_guards() {
        let p = 14usize;

        // FlatRun series (constant high == low == close): smoothed TR ~ 0, so di_val (:355)
        // and dx_val's outer guard (:427) both return 0 on resume.
        let flat = vec![50.0; 40];
        let from = 20usize;
        let st = plus_di_final_state(&flat[..from], &flat[..from], &flat[..from], p).unwrap();
        let mut tail = Vec::new();
        let _ = plus_di_resume(&flat, &flat, &flat, p, from, &st, &mut tail).unwrap();
        assert!(
            tail.iter().all(|&x| x == 0.0),
            "plus_di resume flat TR -> 0"
        ); // :355
        let st = minus_di_final_state(&flat[..from], &flat[..from], &flat[..from], p).unwrap();
        let mut tail = Vec::new();
        let _ = minus_di_resume(&flat, &flat, &flat, p, from, &st, &mut tail).unwrap();
        assert!(
            tail.iter().all(|&x| x == 0.0),
            "minus_di resume flat TR -> 0"
        );
        let st = dx_final_state(&flat[..from], &flat[..from], &flat[..from], p).unwrap();
        let mut tail = Vec::new();
        let _ = dx_resume(&flat, &flat, &flat, p, from, &st, &mut tail).unwrap();
        assert!(tail.iter().all(|&x| x == 0.0), "dx resume flat TR -> 0"); // :427

        // +DI + −DI ~ 0 while TR > 0 -> dx_val's inner sum guard (:433). Strictly shrinking
        // inside bars: each high lower than the prior high AND each low higher than the
        // prior low, so every one-period +DM and −DM is 0 (no new extreme), yet the
        // high-low range stays positive so the smoothed TR is non-zero.
        let n = 40usize;
        let high: Vec<f64> = (0..n).map(|i| 100.0 - i as f64 * 0.5).collect();
        let low: Vec<f64> = (0..n).map(|i| 60.0 + i as f64 * 0.5).collect();
        let close: Vec<f64> = (0..n).map(|i| 80.0 + (i as f64 * 0.3).sin()).collect();
        // Sanity: the constructed bars really are inside bars with positive range.
        for i in 1..n {
            assert!(high[i] < high[i - 1] && low[i] > low[i - 1] && high[i] > low[i]);
        }
        let st = dx_final_state(&high[..from], &low[..from], &close[..from], p).unwrap();
        let mut tail = Vec::new();
        let _ = dx_resume(&high, &low, &close, p, from, &st, &mut tail).unwrap();
        assert!(tail.iter().all(|&x| x == 0.0), "dx resume zero DI-sum -> 0"); // :433
    }
}
