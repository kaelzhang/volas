use crate::raw::kernels;
use volas_core::missing::InputFact;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;

/// CHOP Choppiness Index: `100 * log10( sum_n(TR) / (HHV_n(high) - LLV_n(low)) ) / log10(n)`.
/// Source: TradingView — Choppiness Index.
pub fn chop(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    chop_with(high, low, close, n, origin, false)
}

/// CHOP with a remembered bound on the price inputs.
pub fn chop_with(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    chop_with_fact(high, low, close, n, origin, bounded.then_some(InputFact::Bounded))
}

/// Batch CHOP with any magnitude proof already established by the caller.
#[doc(hidden)]
pub fn chop_with_fact(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, fact: Option<InputFact>) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let tr = super::super::tr_with(high, low, close, fact.is_some_and(|fact| fact != InputFact::NonFinite));
    let mut ratios = super::super::sum_internal(&tr, n, origin);
    let (hh, ll) = kernels::rolling_max_min(&high[..close.len()], &low[..close.len()], n);
    let denom = (n as f64).log10();
    let first = n.min(ratios.len());
    let ready = &mut ratios[first..];
    let extents = hh[first..].iter().zip(&ll[first..]);
    // In-band prices lie on a 2^-452 grid. A nonzero TR sum is between
    // 2^-452 and 2^465, and a nonzero width is between 2^-452 and 2^401.
    // All nonzero finite quotients are normal.
    if fact == Some(InputFact::WithinBand) {
        for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
            *total = 100.0 * (*total / (high - low)).log10() / denom;
        }
        return ratios;
    }
    // TR starts at row 1. Form and mark quotients in a separate arithmetic
    // pass so the division can vectorize and the ordinary log loop stays plain.
    for (total, (&high, &low)) in ready.iter_mut().zip(extents) {
        let ratio = *total / (high - low);
        // An overflowing width gives a zero quotient (or NaN if the total also
        // overflowed). A subnormal sum can lose precision even for a normal ratio.
        let recover = total.is_infinite()
            | (total.abs() < f64::MIN_POSITIVE)
            | (ratio.abs() < f64::MIN_POSITIVE);
        *total = std::hint::select_unpredictable(recover, f64::INFINITY, ratio);
    }
    if volas_core::missing::any_nonfinite(ready) {
        chop_finish_wide([high, low, close], &tr, [&hh, &ll], n, denom, ready);
    } else {
        for ratio in ready {
            *ratio = 100.0 * ratio.log10() / denom;
        }
    }
    ratios
}

#[cold]
#[inline(never)]
fn chop_finish_wide([high, low, close]: [&[f64]; 3], tr: &[f64], [hh, ll]: [&[f64]; 2], n: usize, denom: f64, ratios: &mut [f64]) {
    let mut ranges = SlidingWideSum::new(n.max(1));
    let mut fitted = SlidingWideSum::new(n.max(1));
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    for (i, ratio) in (n..).zip(ratios) {
        let log = if ratio.is_infinite() {
            ranges.step(i, |j| Wide::of(tr[j]));
            let plain = ranges.total();
            let total = if plain.is_finite() || plain.value().is_nan() {
                plain
            } else {
                fitted.step(i, |j| Wide::of(super::super::tr_scaled([high[j], low[j], close[j - 1]], scale)));
                Wide::of(fitted.total().value()) / Wide::of(scale)
            };
            (total / Wide::difference(hh[i], ll[i])).log10()
        } else {
            ratio.log10()
        };
        *ratio = 100.0 * log / denom;
    }
}
