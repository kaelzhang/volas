//! Ease of Movement, from each bar's movement through its sliding mean.
use crate::guard::{Slide, state_after};
use volas_core::float::Wide;
use crate::raw::kernels;
use volas_core::missing::InputFact;

/// EMV Ease of Movement: `SMA_n(distance / box)`, `distance = mid - prev mid`,
/// `box = (volume / 1e8) / (high - low)`, `mid = (high + low) / 2`. The 1e8 volume scale is
/// StockCharts' presentation convention. Source: StockCharts — Ease of Movement.
pub fn emv(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    emv_pass(high, low, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn emv_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    emv_pass_with(high, low, volume, n, origin, None, states)
}

/// Batch pass using the caller’s numeric input fact.
#[allow(clippy::too_many_arguments)]
pub fn emv_pass_with<S: crate::pass::StateSink>(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize, fact: Option<volas_core::missing::InputFact>, states: &mut S) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, volume]) { return Vec::new(); }
    let (terms, finite) = if fact == Some(InputFact::WithinBand) {
        emv_bounded_terms(high, low, volume)
    } else {
        emv_terms_with_recovery(high, low, volume)
    };
    let mut out = kernels::sma_internal_pass(&terms, n, origin, states);
    if !finite && n != 0 {
        crate::range::settle(&mut out, n - 1, |row| emv_window_wide(high, low, volume, row, n));
    }
    out
}

const VOLUME_SCALE: f64 = 100_000_000.0;

/// With a range proof the midpoint difference, range and nonzero box fit.
#[inline(never)]
fn emv_bounded_terms(high: &[f64], low: &[f64], volume: &[f64]) -> (Vec<f64>, bool) {
    use crate::range::centered::midpoint_pair_difference;
    use volas_core::float::two_sum;
    let len = high.len();
    if len < 2 { return (vec![f64::NAN; len], true); }
    let low = &low[..len];
    let volume = &volume[..len];
    let mut previous = two_sum(high[0], low[0]);
    let mut witness = crate::missing::Finiteness::default();
    let out = crate::range::compose_rows(len, 1, |i| {
        let current = two_sum(high[i], low[i]);
        let distance = midpoint_pair_difference::<true>(current, previous, high[i], low[i], high[i - 1], low[i - 1]);
        let ratio = (volume[i] / VOLUME_SCALE) / (high[i] - low[i]);
        let value = distance / ratio;
        witness.record(value);
        previous = current;
        value
    });
    (out, witness.all_finite())
}

#[cold]
#[inline(never)]
fn emv_terms_with_recovery(high: &[f64], low: &[f64], volume: &[f64]) -> (Vec<f64>, bool) {
    let mut witness = crate::missing::Finiteness::default();
    let terms = crate::range::compose_rows(high.len(), 1, |i| {
        let value = emv_term(high, low, volume, i);
        witness.record(value);
        value
    });
    (terms, witness.all_finite())
}

#[inline]
fn emv_term(high: &[f64], low: &[f64], volume: &[f64], i: usize) -> f64 {
    if i == 0 { return f64::NAN; }
    let bar = [high[i], low[i], high[i - 1], low[i - 1], volume[i]];
    let (distance, range, scaled_volume, box_size) = emv_parts(bar);
    let value = distance / box_size;
    if value.is_finite() && (range == 0.0 || rounded_box(scaled_volume, box_size)) {
        crate::missing::term(&bar, value)
    } else {
        emv_wide(bar, distance, scaled_volume, box_size, value).value()
    }
}

#[inline(always)]
fn emv_parts([high, low, prior_high, prior_low, volume]: [f64; 5]) -> (f64, f64, f64, f64) {
    let distance = crate::range::centered::midpoint_difference::<false>(high, low, prior_high, prior_low);
    let range = high - low;
    let scaled_volume = volume / VOLUME_SCALE;
    (distance, range, scaled_volume, scaled_volume / range)
}

/// A normal box proves its operands finite and nonzero. The scaled volume must
/// also have stayed out of the subnormal range to retain its relative precision.
#[inline(always)]
fn rounded_box(scaled_volume: f64, box_size: f64) -> bool {
    scaled_volume.abs() >= f64::MIN_POSITIVE && box_size.is_normal()
}

#[cold]
#[inline(never)]
fn emv_window_wide(high: &[f64], low: &[f64], volume: &[f64], row: usize, n: usize) -> f64 {
    use volas_core::float::{QuotientSum, WideSum};
    let mut sum = QuotientSum::default();
    for i in row + 1 - n..=row {
        if i == 0 {
            return f64::NAN;
        }
        let bar = [high[i], low[i], high[i - 1], low[i - 1], volume[i]];
        if crate::missing::any_of(&bar) {
            return f64::NAN;
        }
        let [h, l, prior_h, prior_l, vol] = bar;
        let (distance, _, scaled_volume, box_size) = emv_parts(bar);
        let value = distance / box_size;
        let use_rounded_box = rounded_box(scaled_volume, box_size);
        if value.is_finite() && use_rounded_box {
            sum.add_wide(Wide::of(value));
            continue;
        }
        let distance = if distance.is_finite() && distance.abs() >= f64::MIN_POSITIVE {
            Wide::of(distance)
        } else {
            crate::range::centered::midpoint_difference_sum(h, l, prior_h, prior_l).mean(1)
        };
        if use_rounded_box {
            sum.add_weighted_ratio(distance, Wide::of(box_size), Wide::of(1.0));
        } else {
            let range = Wide::difference(h, l);
            if scaled_volume.is_normal() {
                sum.add_weighted_ratio(distance, Wide::of(scaled_volume), range);
            } else if vol == 0.0 {
                let ieee = distance
                    .div(Wide::of(vol).div(Wide::of(VOLUME_SCALE)).div(range))
                    .value();
                sum.add_wide(Wide::of(ieee));
            } else {
                let mut num = WideSum::default();
                num.add_float_product(distance, range);
                sum.add_weighted_sum_ratio(num, WideSum::of(vol), Wide::of(VOLUME_SCALE));
            }
        }
    }
    sum.divided_by(Wide::of(n as f64))
}

#[cold]
#[inline(never)]
fn emv_wide(bar: [f64; 5], distance: f64, scaled_volume: f64, box_size: f64, value: f64) -> Wide {
    if crate::missing::any_of(&bar) { return Wide::of(f64::NAN); }
    let [high, low, prior_high, prior_low, volume] = bar;
    let use_rounded_box = rounded_box(scaled_volume, box_size);
    if value.is_finite() && use_rounded_box {
        return Wide::of(value);
    }
    // A rounded box in the ordinary range remains the divisor, even when
    // the quotient itself is too large for a single window term.
    let distance = if distance.is_finite() && distance.abs() >= f64::MIN_POSITIVE {
        Wide::of(distance)
    } else {
        crate::range::centered::midpoint_difference_sum(high, low, prior_high, prior_low).mean(1)
    };
    if use_rounded_box {
        return distance.div(Wide::of(box_size));
    }
    let volume = if scaled_volume.is_normal() {
        Wide::of(scaled_volume)
    } else {
        Wide::of(volume).div(Wide::of(VOLUME_SCALE))
    };
    // On a flat bar the box has infinite magnitude when volume is nonzero.
    // Reconstruct it after scaling so neither 0/0 nor inf/inf masks zero movement.
    distance.div(volume.div(Wide::difference(high, low)))
}

/// [`emv`]'s state after the rows: its SMA's.
pub fn emv_state(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize) -> Option<Vec<f64>> {
    if n == 0 { return None; }
    if !crate::raw::indicators::same_len(&[high, low, volume]) { return None; }
    state_after(Slide::<1>::initial(origin), high.len(), |row, prev, next| {
        emv_step(high, low, volume, n, row, prev, next)
    })
}

volas_core::fma_dispatch! {
/// One row of [`emv`] at `row`, from `state` into `next`.
pub fn emv_step(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::raw::indicators::same_len(&[high, low, volume]) { return None; }
    if row >= high.len() {
        return None;
    }
    let value = kernels::sma_internal_step(n, row, |j| emv_term(high, low, volume, j), state, next)?;
    Some(if value.is_finite() || row + 1 < n { value } else {
        emv_window_wide(high, low, volume, row, n)
    })
}
}

#[doc(hidden)]
pub fn emv_state_admits(n: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, state).is_some()
}
