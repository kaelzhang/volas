//! Intraday support and resistance levels from the prior bar.
use super::super::trend::finite_linear;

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
#[cfg(test)]
pub fn cdp(high: &[f64], low: &[f64], close: &[f64], line: CdpLine) -> Vec<f64> {
    cdp_with(high, low, close, line, false)
}

/// Prior-bar levels, including finite prices at the limits of binary64.
#[cfg(test)]
pub fn cdp_with(high: &[f64], low: &[f64], close: &[f64], line: CdpLine, bounded: bool) -> Vec<f64> {
    let weights = cdp_weights(line);
    prior_levels(high, low, close, weights, 4.0, bounded)
}

pub(crate) fn cdp_level(values: [f64; 3], line: CdpLine) -> f64 {
    finite_linear::project_with(values.into_iter().zip(cdp_weights(line)), 4.0, false)
}

fn cdp_weights(line: CdpLine) -> [f64; 3] {
    match line {
        CdpLine::Cdp => [1.0, 1.0, 2.0],
        CdpLine::Ah => [5.0, -3.0, 2.0],
        CdpLine::Nh => [2.0, -2.0, 4.0],
        CdpLine::Nl => [-2.0, 2.0, 4.0],
        CdpLine::Al => [-3.0, 5.0, 2.0],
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
#[cfg(test)]
pub fn pivot_points(high: &[f64], low: &[f64], close: &[f64], line: PivotLine) -> Vec<f64> {
    pivot_points_with(high, low, close, line, false)
}

/// Prior-bar levels, including finite prices at the limits of binary64.
#[cfg(test)]
pub fn pivot_points_with(high: &[f64], low: &[f64], close: &[f64], line: PivotLine, bounded: bool) -> Vec<f64> {
    let weights = pivot_weights(line);
    prior_levels(high, low, close, weights, 3.0, bounded)
}

pub(crate) fn pivot_level(values: [f64; 3], line: PivotLine) -> f64 {
    finite_linear::project_with(values.into_iter().zip(pivot_weights(line)), 3.0, false)
}

fn pivot_weights(line: PivotLine) -> [f64; 3] {
    match line {
        PivotLine::Pp => [1.0, 1.0, 1.0],
        PivotLine::R1 => [2.0, -1.0, 2.0],
        PivotLine::S1 => [-1.0, 2.0, 2.0],
        PivotLine::R2 => [4.0, -2.0, 1.0],
        PivotLine::S2 => [-2.0, 4.0, 1.0],
        PivotLine::R3 => [5.0, -4.0, 2.0],
        PivotLine::S3 => [-4.0, 5.0, 2.0],
    }
}

/// Compose the prior bar's price terms with the level's coefficients before dividing.
#[cfg(test)]
fn prior_levels(
    high: &[f64], low: &[f64], close: &[f64], weights: [f64; 3], divisor: f64, bounded: bool,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let n = high.len();
    let mut out = Vec::with_capacity(n);
    if n > 0 {
        out.push(f64::NAN);
        out.extend((1..n).map(|row| {
            let i = row - 1;
            finite_linear::project_with([high[i], low[i], close[i]].into_iter().zip(weights), divisor, bounded)
        }));
    }
    out
}
