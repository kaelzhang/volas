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
    let base = |h, l, c| (h + l + 2.0 * c) / 4.0;
    // Choose the fixed line once, so each numerical loop has one formula.
    match line {
        CdpLine::Cdp => prior_levels(high, low, close, base, |cdp, _, _| cdp),
        CdpLine::Ah => prior_levels(high, low, close, base, |cdp, h, l| cdp + (h - l)),
        CdpLine::Nh => prior_levels(high, low, close, base, |cdp, _, l| 2.0 * cdp - l),
        CdpLine::Nl => prior_levels(high, low, close, base, |cdp, h, _| 2.0 * cdp - h),
        CdpLine::Al => prior_levels(high, low, close, base, |cdp, h, l| cdp - (h - l)),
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
    let base = |h, l, c| (h + l + c) / 3.0;
    match line {
        PivotLine::Pp => prior_levels(high, low, close, base, |pp, _, _| pp),
        PivotLine::R1 => prior_levels(high, low, close, base, |pp, _, l| 2.0 * pp - l),
        PivotLine::S1 => prior_levels(high, low, close, base, |pp, h, _| 2.0 * pp - h),
        PivotLine::R2 => prior_levels(high, low, close, base, |pp, h, l| pp + (h - l)),
        PivotLine::S2 => prior_levels(high, low, close, base, |pp, h, l| pp - (h - l)),
        PivotLine::R3 => prior_levels(high, low, close, base, |pp, h, l| h + 2.0 * (pp - l)),
        PivotLine::S3 => prior_levels(high, low, close, base, |pp, h, l| l - 2.0 * (h - pp)),
    }
}

/// One level per bar from the PRIOR bar's prices: `value(base, h, l)` of its `base`
/// price — a linear form of the prices, non-finite wherever one is missing, followed
/// by its own values ([`crate::range::compose`]); a bar of finite prices whose
/// arithmetic overflows is formed from them scaled into range
/// ([`crate::range::widened`]).
fn prior_levels(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    base: impl Fn(f64, f64, f64) -> f64,
    value: impl Fn(f64, f64, f64) -> f64,
) -> Vec<f64> {
    let n = high.len();
    // every input as long as the highs: the loop's reads need no bound checks
    let (low, close) = (&low[..n], &close[..n]);
    let level = |[h, l, c]: [f64; 3]| value(base(h, l, c), h, l);
    let reads = |i: usize| [high[i - 1], low[i - 1], close[i - 1]];
    crate::range::compose(n, 1, |i| level(reads(i)), |i| missing::term(&reads(i), crate::range::widened(reads(i), 1, level)))
}
