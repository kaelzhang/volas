//! The Mass Index EMA9 cascade and its rolling ratio, including live state.


#[cfg(test)]
use volas_numeric::ieee::near_decay;
#[cfg(test)]
use volas_numeric::scale::{ScalePower, ScaledState};
#[cfg(test)]
use volas_numeric::wide::Wide;
#[cfg(test)]
use crate::raw::{kernels, smoothing};
pub const MASS_EMA_PERIOD: usize = 9;

/// Mass Index: `sum_n( EMA9(H-L) / EMA9(EMA9(H-L)) )`.
/// Source: StockCharts — Mass Index. Row 0 is at absolute position `origin`.
#[cfg(test)]
pub fn mass_index(high: &[f64], low: &[f64], n: usize, origin: usize) -> Vec<f64> {
    mass_index_with(high, low, n, origin, false)
}

/// Mass Index with a known price bound, which also proves each range fits.
#[cfg(test)]
pub fn mass_index_with(high: &[f64], low: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    let (ratio, _) = mass_index_ratios(high, low, bounded);
    super::super::sum_internal(&ratio, n, origin, None, 0).expect("test mass_index sum")
}

#[cfg(test)]
fn mass_index_ratios(high: &[f64], low: &[f64], bounded: bool) -> (Vec<f64>, ScaledState<2>) {
    let ranges: Vec<_> = high.iter().enumerate().map(|(i, &h)| h - low[i]).collect();
    let first_overflow = if bounded { None } else { ranges.iter().position(|x| x.is_infinite()) };
    if first_overflow.is_some() || ranges.iter().copied().any(near_decay) {
        return mass_index_wide(high, low);
    }
    let (single, double) = cascades(&ranges);
    if single.iter().chain(&double).copied().any(near_decay) {
        return mass_index_wide(high, low);
    }
    ratios_from_cascades(&single, &double, ScalePower::PLAIN)
}

#[cfg(test)]
fn cascades(ranges: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let single = kernels::ema_seeded(ranges, MASS_EMA_PERIOD);
    let double = kernels::ema_seeded(&single, MASS_EMA_PERIOD);
    (single, double)
}

#[cfg(test)]
fn ratios_from_cascades(single: &[f64], double: &[f64], scale: ScalePower) -> (Vec<f64>, ScaledState<2>) {
    let ratio = single.iter().zip(double).map(|(a, b)| a / b).collect();
    let last = |line: &[f64]| line.last().copied().unwrap_or(f64::NAN);
    (ratio, ScaledState::scaled([last(single), last(double)], scale))
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn mass_index_wide(high: &[f64], low: &[f64]) -> (Vec<f64>, ScaledState<2>) {
    let ranges = high.iter().zip(low).map(|(&h, &l)| Wide::difference(h, l));
    let mut ratio = vec![f64::NAN; high.len()];
    let Some((seed, values)) = crate::raw::kernels::cascade_warmup_wide(ranges, [MASS_EMA_PERIOD; 2], false) else {
        return (ratio, ScaledState::plain([f64::NAN; 2]));
    };
    let mut stages = ScaledState::from_wide_decay(values);
    let [single, double] = stages.words();
    ratio[seed] = single / double;
    for i in seed + 1..high.len() {
        ratio[i] = advance_emas(&mut stages, [high[i], low[i]]);
    }
    (ratio, stages)
}

#[inline(always)]
#[cfg(test)]
fn advance_emas(stages: &mut ScaledState<2>, [high, low]: [f64; 2]) -> f64 {
    stages.advance_signed_decay(high - low, || volas_numeric::scale::lower(high) - volas_numeric::scale::lower(low), |[single, double], input| {
        let k = smoothing::ema_k(MASS_EMA_PERIOD);
        let single = smoothing::ema(single, input, k);
        [single, smoothing::ema(double, single, k)]
    });
    let [single, double] = stages.words();
    single / double
}
