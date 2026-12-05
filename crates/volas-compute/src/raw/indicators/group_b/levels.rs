//! Intraday support and resistance levels from the prior bar.
use crate::missing;

/// Which CDP support/resistance line to emit.
#[derive(Clone, Copy)]
pub enum CdpLine {
    Cdp,
    Ah,
    Nh,
    Nl,
    Al,
}

/// CDP 逆势操作: from the PRIOR bar, `CDP = (H + L + 2C) / 4`, then `AH = CDP + (H − L)`,
/// `NH = 2·CDP − L`, `NL = 2·CDP − H`, `AL = CDP − (H − L)` — five intraday levels.
/// Source: 百度百科 / 维基 — 逆势操作 (CDP).
pub fn cdp(high: &[f64], low: &[f64], close: &[f64], line: CdpLine) -> Vec<f64> {
    cdp_with(high, low, close, line, false)
}

/// Prior-bar levels with prices known bounded when `bounded` is true.
pub fn cdp_with(high: &[f64], low: &[f64], close: &[f64], line: CdpLine, bounded: bool) -> Vec<f64> {
    let base = |h, l, c| super::super::transform::wclprice_of([h, l, c]);
    // Choose the fixed line once, so each numerical loop has one formula.
    match line {
        CdpLine::Cdp => prior_levels(high, low, close, bounded, base, |cdp, _, _| cdp),
        CdpLine::Ah => prior_levels(high, low, close, bounded, base, |cdp, h, l| cdp + (h - l)),
        CdpLine::Nh => prior_levels(high, low, close, bounded, base, |cdp, _, l| 2.0 * cdp - l),
        CdpLine::Nl => prior_levels(high, low, close, bounded, base, |cdp, h, _| 2.0 * cdp - h),
        CdpLine::Al => prior_levels(high, low, close, bounded, base, |cdp, h, l| cdp - (h - l)),
    }
}

/// Which standard pivot-point level to emit.
#[derive(Clone, Copy)]
pub enum PivotLine {
    Pp,
    R1,
    S1,
    R2,
    S2,
    R3,
    S3,
}

/// Standard floor Pivot Points, from the PRIOR bar: `PP = (H + L + C) / 3`; `R1 = 2·PP − L`,
/// `S1 = 2·PP − H`, `R2 = PP + (H − L)`, `S2 = PP − (H − L)`, `R3 = H + 2·(PP − L)`,
/// `S3 = L − 2·(H − PP)`. Source: Investopedia / floor-trader standard — Pivot Points.
pub fn pivot_points(high: &[f64], low: &[f64], close: &[f64], line: PivotLine) -> Vec<f64> {
    pivot_points_with(high, low, close, line, false)
}

/// Prior-bar levels with prices known bounded when `bounded` is true.
pub fn pivot_points_with(high: &[f64], low: &[f64], close: &[f64], line: PivotLine, bounded: bool) -> Vec<f64> {
    let base = |h, l, c| super::super::transform::typprice_of([h, l, c]);
    match line {
        PivotLine::Pp => prior_levels(high, low, close, bounded, base, |pp, _, _| pp),
        PivotLine::R1 => prior_levels(high, low, close, bounded, base, |pp, _, l| 2.0 * pp - l),
        PivotLine::S1 => prior_levels(high, low, close, bounded, base, |pp, h, _| 2.0 * pp - h),
        PivotLine::R2 => prior_levels(high, low, close, bounded, base, |pp, h, l| pp + (h - l)),
        PivotLine::S2 => prior_levels(high, low, close, bounded, base, |pp, h, l| pp - (h - l)),
        PivotLine::R3 => prior_levels(high, low, close, bounded, base, |pp, h, l| h + 2.0 * (pp - l)),
        PivotLine::S3 => prior_levels(high, low, close, bounded, base, |pp, h, l| l - 2.0 * (h - pp)),
    }
}

/// One level per bar from the PRIOR bar's prices: `value(base, h, l)` of its `base`
/// price — a linear form of the prices, non-finite wherever one is missing, followed
/// by its own values ([`volas_numeric::algebra::compose`]); a bar of finite prices whose
/// arithmetic overflows is formed from them scaled into range
/// ([`volas_numeric::scale::widened`]).
fn prior_levels(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    bounded: bool,
    base: impl Fn(f64, f64, f64) -> f64,
    value: impl Fn(f64, f64, f64) -> f64,
) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let n = high.len();
    // every input as long as the highs: the loop's reads need no bound checks
    let (low, close) = (&low[..n], &close[..n]);
    let level = |[h, l, c]: [f64; 3]| value(base(h, l, c), h, l);
    let reads = |i: usize| [high[i - 1], low[i - 1], close[i - 1]];
    if n <= 5 {
        // One-row refreshes read at most five rows with the prior-bar lookback.
        // Form the short result once, using the full recovery on exceptional inputs.
        let mut out = [f64::NAN; 5];
        for (i, slot) in out[..n].iter_mut().enumerate().skip(1) {
            let value = level(reads(i));
            if !bounded && !value.is_finite() { return prior_levels_checked(n, reads, level); }
            *slot = value;
        }
        return out[..n].to_vec();
    }
    if bounded {
        volas_numeric::algebra::compose_rows(n, 1, |i| level(reads(i)))
    } else {
        prior_levels_checked(n, reads, level)
    }
}

/// Preserve the prior-price witnesses and arithmetic recovery outside the bounded pass.
#[cold]
#[inline(never)]
fn prior_levels_checked(
    len: usize,
    reads: impl Fn(usize) -> [f64; 3],
    level: impl Fn([f64; 3]) -> f64,
) -> Vec<f64> {
    volas_numeric::algebra::compose(len, 1, false, |i| level(reads(i)), |i| {
        let prices = reads(i);
        missing::term(&prices, volas_numeric::scale::widened(prices, 1, &level))
    })
}
