//! Ease of Movement, from each bar's movement through its sliding mean.
#[cfg(test)]
use crate::guard::state_after;
use crate::guard::Slide;
use crate::raw::kernels;
use volas_core::missing::InputFact;
use volas_numeric::algebra::{
    midpoint_diff_for_ratio, midpoint_diff_from_pairs, midpoint_diff_wide,
};
use volas_numeric::wide::Wide;

/// EMV Ease of Movement: `SMA_n(distance / box)`, `distance = mid - prev mid`,
/// `box = (volume / 1e8) / (high - low)`, `mid = (high + low) / 2`. The 1e8 volume scale is
/// StockCharts' presentation convention. Source: StockCharts — Ease of Movement.
#[cfg(test)]
pub fn emv(high: &[f64], low: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    emv_pass(high, low, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn emv_pass<S: crate::pass::StateSink>(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    emv_pass_with(high, low, volume, n, origin, None, states)
}

/// Batch pass using the caller’s numeric input fact.
#[allow(clippy::too_many_arguments)]
pub fn emv_pass_with<S: crate::pass::StateSink>(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
    fact: Option<volas_core::missing::InputFact>,
    states: &mut S,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, volume]) {
        return Vec::new();
    }
    let live = states.resident_bytes();
    let Some(mut terms) = crate::pass::scratch::<f64>(states, high.len(), live) else {
        return Vec::new();
    };
    let finite = if fact == Some(InputFact::WithinBand) {
        emv_bounded_terms(high, low, volume, &mut terms)
    } else {
        emv_terms_with_recovery(high, low, volume, &mut terms)
    };
    let mut out = states.with_resident(terms.capacity() as u128 * 8, |states| {
        kernels::sma_internal_pass(&terms, n, origin, states)
    });
    drop(terms);
    if !finite && n != 0 {
        let workspace = states.workspace();
        let out_bytes = out.capacity() as u128 * 8;
        match crate::admission::admit_wide_spill(
            n,
            workspace.as_ref(),
            live + out_bytes,
            "emv quotient recovery",
        ) {
            Ok(spill) => {
                let err = std::cell::RefCell::new(None);
                volas_numeric::algebra::settle(&mut out, n - 1, |row| {
                    if err.borrow().is_some() {
                        return f64::NAN;
                    }
                    match emv_window_wide(high, low, volume, row, n, &spill) {
                        Ok(value) => value,
                        Err(e) => {
                            *err.borrow_mut() = Some(e);
                            f64::NAN
                        }
                    }
                });
                if let Some(error) = err.into_inner() {
                    states.allocation_failed(error);
                    return Vec::new();
                }
            }
            Err(error) => {
                states.allocation_failed(error);
                return Vec::new();
            }
        }
    }
    out
}

/// The per-bar ease-of-movement terms and the smoothed output.
pub fn emv_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows)
}

#[cfg(test)]
#[allow(dead_code)]
pub const EMV_STATE_WORDS: usize = kernels::SMA_STATE;

const VOLUME_SCALE: f64 = 100_000_000.0;

/// With a range proof the midpoint difference, range and nonzero box fit.
#[inline(never)]
fn emv_bounded_terms(high: &[f64], low: &[f64], volume: &[f64], out: &mut Vec<f64>) -> bool {
    use volas_numeric::ieee::two_sum;
    let len = high.len();
    out.resize(len.min(1), f64::NAN);
    if len < 2 {
        return true;
    }
    let low = &low[..len];
    let volume = &volume[..len];
    let mut previous = two_sum(high[0], low[0]);
    let mut witness = crate::missing::Finiteness::default();
    out.extend((1..len).map(|i| {
        let current = two_sum(high[i], low[i]);
        let distance = midpoint_diff_from_pairs::<true>(
            current,
            previous,
            high[i],
            low[i],
            high[i - 1],
            low[i - 1],
        );
        let ratio = (volume[i] / VOLUME_SCALE) / (high[i] - low[i]);
        let value = distance / ratio;
        witness.record(value);
        previous = current;
        value
    }));
    witness.all_finite()
}

#[cold]
#[inline(never)]
fn emv_terms_with_recovery(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    terms: &mut Vec<f64>,
) -> bool {
    let mut witness = crate::missing::Finiteness::default();
    terms.resize(high.len().min(1), f64::NAN);
    terms.extend((1..high.len()).map(|i| {
        let value = emv_term(high, low, volume, i);
        witness.record(value);
        value
    }));
    witness.all_finite()
}

#[inline]
fn emv_term(high: &[f64], low: &[f64], volume: &[f64], i: usize) -> f64 {
    if i == 0 {
        return f64::NAN;
    }
    emv_term_at([high[i], low[i], high[i - 1], low[i - 1], volume[i]])
}

fn emv_term_at(bar: [f64; 5]) -> f64 {
    let (distance, resolved, range, scaled_volume, box_size) = emv_parts(bar);
    let value = distance / box_size;
    if value.is_finite() && (range == 0.0 || (resolved && rounded_box(scaled_volume, box_size))) {
        crate::missing::term(&bar, value)
    } else {
        emv_wide(bar, distance, resolved, scaled_volume, box_size).value()
    }
}

#[inline(always)]
fn emv_parts([high, low, prior_high, prior_low, volume]: [f64; 5]) -> (f64, bool, f64, f64, f64) {
    let (distance, resolved) = midpoint_diff_for_ratio(high, low, prior_high, prior_low);
    let range = high - low;
    let scaled_volume = volume / VOLUME_SCALE;
    (
        distance,
        resolved,
        range,
        scaled_volume,
        scaled_volume / range,
    )
}

/// A normal box proves its operands finite and nonzero. The scaled volume must
/// also have stayed out of the subnormal range to retain its relative precision.
#[inline(always)]
fn rounded_box(scaled_volume: f64, box_size: f64) -> bool {
    scaled_volume.abs() >= f64::MIN_POSITIVE && box_size.is_normal()
}

#[inline]
fn wide_distance(
    distance: f64,
    resolved: bool,
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
) -> Wide {
    if resolved
        || [high, low, prior_high, prior_low]
            .iter()
            .any(|value| !value.is_finite())
    {
        Wide::of(distance)
    } else {
        midpoint_diff_wide(high, low, prior_high, prior_low).mean(1)
    }
}

#[cold]
#[inline(never)]
fn emv_window_wide(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    row: usize,
    n: usize,
    spill: &volas_numeric::SpillBudget,
) -> volas_core::Result<f64> {
    emv_window_wide_at(
        |i| [high[i], low[i], high[i - 1], low[i - 1], volume[i]],
        row,
        n,
        spill,
    )
}

fn emv_window_wide_at(
    bar: impl Fn(usize) -> [f64; 5],
    row: usize,
    n: usize,
    spill: &volas_numeric::SpillBudget,
) -> volas_core::Result<f64> {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::WideSum;
    let memory = |_| volas_core::VolasError::Memory("cannot reserve emv quotient recovery".into());
    let mut sum = QuotientSum::default();
    for i in row + 1 - n..=row {
        if i == 0 {
            return Ok(f64::NAN);
        }
        let bar = bar(i);
        if crate::missing::any_of(&bar) {
            return Ok(f64::NAN);
        }
        let [h, l, prior_h, prior_l, vol] = bar;
        let (distance, resolved, _, scaled_volume, box_size) = emv_parts(bar);
        let value = distance / box_size;
        let use_rounded_box = rounded_box(scaled_volume, box_size);
        if value.is_finite() && use_rounded_box && resolved {
            sum.add_wide(Wide::of(value));
            continue;
        }
        let distance = wide_distance(distance, resolved, h, l, prior_h, prior_l);
        if use_rounded_box {
            sum.add_weighted_ratio(distance, Wide::of(box_size), Wide::of(1.0));
        } else {
            let range = Wide::difference(h, l);
            if scaled_volume.is_normal() {
                sum.add_weighted_ratio(distance, Wide::of(scaled_volume), range);
            } else if vol == 0.0 {
                let ieee = (distance / (Wide::of(vol) / Wide::of(VOLUME_SCALE) / range)).value();
                sum.add_wide(Wide::of(ieee));
            } else {
                let mut num = WideSum::default();
                num.add_float_product(distance, range);
                sum.try_add_weighted_sum_ratio_in(
                    num,
                    WideSum::of(vol),
                    Wide::of(VOLUME_SCALE),
                    spill,
                )
                .map_err(memory)?;
            }
        }
    }
    sum.divided_by(Wide::of(n as f64), Some(spill)).map_err(memory)
}

#[cold]
#[inline(never)]
fn emv_wide(
    bar: [f64; 5],
    distance: f64,
    resolved: bool,
    scaled_volume: f64,
    box_size: f64,
) -> Wide {
    if crate::missing::any_of(&bar) {
        return Wide::of(f64::NAN);
    }
    let [high, low, prior_high, prior_low, volume] = bar;
    // A rounded box in the ordinary range remains the divisor, even when
    // the quotient itself is too large for a single window term.
    let distance = wide_distance(distance, resolved, high, low, prior_high, prior_low);
    if rounded_box(scaled_volume, box_size) {
        return distance / Wide::of(box_size);
    }
    let volume = if scaled_volume.is_normal() {
        Wide::of(scaled_volume)
    } else {
        Wide::of(volume) / Wide::of(VOLUME_SCALE)
    };
    // On a flat bar the box has infinite magnitude when volume is nonzero.
    // Reconstruct it after scaling so neither 0/0 nor inf/inf masks zero movement.
    distance / (volume / Wide::difference(high, low))
}

/// [`emv`]'s state after the rows: its SMA's.
#[cfg(test)]
pub fn emv_state(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> Option<Vec<f64>> {
    if n == 0 {
        return None;
    }
    if !crate::missing::same_len(&[high, low, volume]) {
        return None;
    }
    state_after(
        Slide::<1>::initial(origin),
        high.len(),
        |row, prev, next| emv_step(high, low, volume, n, row, prev, next),
    )
}

volas_numeric::fma_dispatch! {
/// One row of [`emv`] at `row`, from `state` into `next`.
#[cfg(test)]
pub fn emv_step(
    high: &[f64],
    low: &[f64],
    volume: &[f64],
    n: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::missing::same_len(&[high, low, volume]) { return None; }
    if row >= high.len() {
        return None;
    }
    emv_step_at(n, row, |i| [high[i], low[i], high[i - 1], low[i - 1], volume[i]], state, next)
}
}

pub(crate) fn emv_step_at(
    period: usize,
    row: usize,
    bar: impl Fn(usize) -> [f64; 5],
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let value = kernels::sma_step(
        period,
        row,
        |j| {
            if j == 0 {
                f64::NAN
            } else {
                emv_term_at(bar(j))
            }
        },
        state,
        next,
    )?;
    Some(if value.is_finite() || row + 1 < period {
        value
    } else {
        let spill = crate::admission::admit_wide_spill(period, None, 0, "emv quotient recovery")
            .expect("emv quotient recovery budget");
        emv_window_wide_at(bar, row, period, &spill)
            .expect("emv quotient recovery within budget")
    })
}

pub fn emv_state_admits(n: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(crate::guard::Order::AddDrop, n, state).is_some()
}
