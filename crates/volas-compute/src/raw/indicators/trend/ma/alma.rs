use volas_numeric::exact::Csum;
use crate::missing;
use volas_numeric::wide::Wide;

/// Arnaud Legoux Moving Average (TradingView `ta.alma`): a Gaussian-weighted
/// window MA. `m = offset·(period-1)` (NOT floored — matching Pine's standard
/// form), `s = period/sigma`, weight `wᵢ = exp(-(i-m)²/(2s²))` for `i = 0..period`
/// applied oldest→newest, normalized to sum 1. Lookback `period-1`.
#[cfg(test)]
pub fn alma(close: &[f64], period: usize, offset: f64, sigma: f64) -> Vec<f64> {
    alma_with_workspace(close, period, offset, sigma, None).expect("alma allocation")
}

/// Fallible workspace-admitted version of [`alma`].
pub(crate) fn alma_with_workspace(
    close: &[f64], period: usize, offset: f64, sigma: f64,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let n = close.len();
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(n, 0)?,
        None => volas_core::reserve_rows(n, "alma output")?,
    };
    out.resize(n, f64::NAN);
    if period == 0 || period > n {
        return Ok(out);
    }
    let m = offset * (period - 1) as f64;
    let s = period as f64 / sigma;
    let width = 2.0 * s * s;
    let out_live = out.capacity() as u128 * size_of::<f64>() as u128;
    let mut w = match workspace {
        Some(workspace) => workspace.alloc_vec(period, out_live)?,
        None => volas_core::reserve_rows(period, "alma weights")?,
    };
    w.resize(period, 0.0);
    let mut norm = Csum::default();
    for (i, wi) in w.iter_mut().enumerate() {
        let d = i as f64 - m;
        *wi = (-(d * d) / width).exp();
        norm.add(*wi);
    }
    let norm = norm.value();
    let raw_underflow = w.iter().any(|&weight| weight < f64::MIN_POSITIVE);
    // Even a normal sum can inherit rounding from subnormal raw weights.
    let shifted = norm < f64::MIN_POSITIVE || width == 0.0
        || (raw_underflow && norm < volas_numeric::algebra::WEIGHTED_FLOOR);
    let norm = if shifted {
        alma_shift_weights(&mut w, m, s)
    } else {
        norm
    };
    for wi in w.iter_mut() {
        *wi /= norm;
    }
    let start = period - 1;
    let smallest = w.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest < f64::MIN_POSITIVE || (raw_underflow && !shifted) {
        let nearest = nearest_distance(m, period);
        let live = out_live + w.capacity() as u128 * size_of::<f64>() as u128;
        let mut weights = match workspace {
            Some(workspace) => workspace.alloc_vec(period, live)?,
            None => volas_core::reserve_rows(period, "alma wide weights")?,
        };
        weights.extend(w.iter().enumerate().map(|(i, &weight)| {
            let d = i as f64 - m;
            let log = if shifted { relative_log_weight(d.abs(), nearest, s) } else { -(d * d) / width };
            if weight >= f64::MIN_POSITIVE && log >= f64::MIN_POSITIVE.ln() {
                return Wide::of(weight);
            }
            let log = log - norm.ln();
            // Further down, even multiplying by f64::MAX cannot reach half
            // the smallest subnormal. All retained exponents fit this offset.
            if log >= f64::MIN_POSITIVE.ln() {
                Wide::of(log.exp())
            } else if log < -1500.0 {
                Wide::of(0.0)
            } else {
                Wide::new((log + 1536.0 * std::f64::consts::LN_2).exp(), -1536)
            }
        }));
        for (value, prices) in out[start..].iter_mut().zip(close.windows(period)) {
            *value = weighted_window(prices, weights.iter().copied());
        }
        return Ok(out);
    }
    let floor = f64::MIN_POSITIVE / smallest;
    if close.iter().any(|x| x.abs() < floor && *x != 0.0) {
        return Ok(tiny_prices(out, close, &w, floor));
    }
    for (value, prices) in out[start..].iter_mut().zip(close.windows(period)) {
        let plain = dot(prices, &w);
        *value = if plain.is_finite() { plain } else { alma_wide(prices, &w) };
    }
    Ok(out)
}

#[inline(always)]
fn dot(prices: &[f64], weights: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (&price, &weight) in prices.iter().zip(weights) { acc += price * weight; }
    acc
}

#[cold]
#[inline(never)]
fn tiny_prices(mut out: Vec<f64>, close: &[f64], weights: &[f64], floor: f64) -> Vec<f64> {
    let start = weights.len() - 1;
    for (value, prices) in out[start..].iter_mut().zip(close.windows(weights.len())) {
        if prices.iter().any(|x| x.abs() < floor && *x != 0.0) {
            let terms = prices.iter().zip(weights);
            if terms.clone().any(|(&p, &w)| volas_numeric::algebra::product_needs_recovery(p * w, p, w)) {
                *value = weighted_window(prices, weights.iter().copied().map(Wide::of));
                continue;
            }
        }
        let plain = dot(prices, weights);
        *value = if plain.is_finite() { plain } else { alma_wide(prices, weights) };
    }
    out
}

fn weighted_window(prices: &[f64], weights: impl Iterator<Item = Wide>) -> f64 {
    if missing::any_nan(prices) { return f64::NAN; }
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let sum = prices.iter().zip(weights).fold(Wide::of(0.0), |sum, (&price, weight)| {
        low = low.min(price);
        high = high.max(price);
        sum + Wide::of(price) * weight
    });
    sum.value().clamp(low, high)
}

fn nearest_distance(centre: f64, period: usize) -> f64 {
    (centre - centre.round().clamp(0.0, (period - 1) as f64)).abs()
}

fn relative_log_weight(distance: f64, nearest: f64, scale: f64) -> f64 {
    let gap = distance - nearest;
    // Factor the difference of squares so a tiny width stays usable.
    if gap == 0.0 { 0.0 } else { -0.5 * (gap / scale) * ((distance + nearest) / scale) }
}

#[cold]
#[inline(never)]
fn alma_shift_weights(weights: &mut [f64], centre: f64, scale: f64) -> f64 {
    let nearest = nearest_distance(centre, weights.len());
    let mut norm = Csum::default();
    for (i, weight) in weights.iter_mut().enumerate() {
        let distance = (i as f64 - centre).abs();
        *weight = relative_log_weight(distance, nearest, scale).exp();
        norm.add(*weight);
    }
    norm.value()
}

#[cold]
#[inline(never)]
fn alma_wide(prices: &[f64], weights: &[f64]) -> f64 {
    use volas_numeric::scale::{lower, raise};
    if missing::any_nan(prices) { return f64::NAN; }
    let (mut acc, mut low, mut high) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
    for (&price, &weight) in prices.iter().zip(weights) {
        acc += lower(price) * weight;
        low = low.min(price);
        high = high.max(price);
    }
    // Rounding the normalised weights can move their convex combination past
    // the range of the window by an ulp, including past f64::MAX.
    raise(acc).clamp(low, high)
}

#[cfg(test)]
mod tests {
    use super::alma;

    #[test]
    fn tiny_price_scan_uses_the_plain_dot_when_each_product_is_normal() {
        // The smallest weight is 1/4, so the first price is below the scan
        // threshold. Its own weight is 3/4 and the resulting product is normal.
        let low = f64::MIN_POSITIVE;
        let values = super::tiny_prices(vec![f64::NAN; 2], &[2.0 * low, 0.0], &[0.75, 0.25], 4.0 * low);
        assert!(values[0].is_nan());
        assert_eq!(values[1].to_bits(), (1.5 * low).to_bits());
    }

    #[test]
    fn normalization_preserves_a_weight_whose_gaussian_is_subnormal() {
        for peak in [600.0_f64, 700.0] {
            let offset = 1.0 / (1.0 + (744.0 / peak).sqrt());
            let sigma = 2.0 * (2.0 * peak).sqrt() / offset;
            let scale = 2.0 / sigma;
            let width = 2.0 * scale * scale;
            let relative = ((offset * offset - (1.0 - offset).powi(2)) / width).exp();
            let expected = relative / (1.0 + relative);
            let actual = alma(&[0.0, 1.0], 2, offset, sigma)[1];
            assert!((actual / expected - 1.0).abs() < 2e-13, "{peak}: {actual} != {expected}");
        }
    }

    #[test]
    fn a_tiny_price_does_not_change_the_recovery_of_a_later_overflowing_window() {
        let prices = [f64::from_bits(1), f64::MAX, f64::MAX];
        let values = alma(&prices, 2, 0.0, 8.0);
        assert_eq!(values[2], f64::MAX);
        assert!(alma(&prices, 4, 0.0, 8.0).iter().all(|x| x.is_nan()));
    }
}
