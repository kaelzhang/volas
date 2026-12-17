//! Money flow: the batch loop, row terms, and continuation state.
use super::*;
use volas_numeric::window::SlidingWideSums;

/// MFI batch pass admitted under `workspace`.
pub fn mfi_pass(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    // Every flow reads a pair of complete bars.
    if !crate::missing::same_len(&[high, low, close, volume]) {
        return Ok(Vec::new());
    }
    let n = close.len();
    if period == 0 || period >= n {
        return crate::pass::alloc_filled(workspace, n, f64::NAN, 0);
    }
    let values = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = values.capacity() as u128 * 8;
    let mut ring = workspace.alloc_vec::<[f64; 2]>(period, live)?;
    ring.resize(period, [0.0; 2]);
    // Single-write: NaN warm-up `[0, period)`, valid region written once via
    // `out.set`; `out.finish()` proves every slot was written.
    let mut out = crate::buf::OutBuf::from_initialized(values, period);
    // SAFETY: `period + 1 <= n` and `high`, `low`, `close` all have length `n >= 2`, so index `0` is in bounds.
    let (h0, l0, c0) = (
        unsafe { *high.get_unchecked(0) },
        unsafe { *low.get_unchecked(0) },
        unsafe { *close.get_unchecked(0) },
    );
    let mut prev_tp = (h0 + l0 + c0) / 3.0;
    let mut sums = [Csum::default(); 2];
    let flow_limit = volas_numeric::algebra::fit(period) * (f64::MAX / 128.0);
    let flow_span = flow_limit.to_bits() - f64::MIN_POSITIVE.to_bits();
    let mut clean = prev_tp.is_finite()
        && (prev_tp > f64::MIN_POSITIVE || (h0 == 0.0 && l0 == 0.0 && c0 == 0.0))
        && (h0 >= 0.0)
        && (l0 >= 0.0)
        && (c0 >= 0.0);
    let bars = [high, low, close, volume];
    for i in 1..period + 1 {
        let signed = narrow_flow(bars, i, &mut prev_tp, flow_span, &mut clean);
        ring[i - 1] = signed;
        for (sum, value) in sums.iter_mut().zip(signed) {
            sum.add(value);
        }
    }
    // Re-anchor from the ring: the window's flows, oldest (slot `oldest`) first.
    let ring_live = live + ring.capacity() as u128 * size_of::<[f64; 2]>() as u128;
    let spill = std::cell::OnceCell::new();
    if !sums.iter().all(Csum::is_exact) {
        let budget = crate::admission::lazy_sum_recovery(&spill, period, workspace, ring_live)?;
        mfi_reanchor(&mut clean, &mut sums, &ring, 0, budget)
            .map_err(|_| crate::admission::spill_error(workspace, "money flow index recovery"))?;
    }
    // SAFETY: `period < n`, the buffer's length (the entry guard).
    unsafe { out.set(period, mfi_value::<true>(sums.map(|sum| sum.value()))) };
    let running = mfi_span(
        MfiLoop { out, ring, sums, prev_tp, slot: 0, clean },
        bars,
        flow_span,
        period + 1..n,
        &spill,
        workspace,
        ring_live,
    )?;
    if running.clean && running.sums.iter().all(|sum| sum.value().is_finite()) {
        // SAFETY: `mfi_span` wrote every slot in `period..n`.
        return Ok(unsafe { running.out.finish() });
    }
    drop(running);
    mfi_nonfinite(high, low, close, volume, period, origin, workspace)
}

#[cold]
#[inline(never)]
fn mfi_nonfinite(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let n = close.len();
    let flow = |j: usize| mfi_flow(high, low, close, volume, j);
    let mut values = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = values.capacity() as u128 * 8;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let budget = &spill;
    let memory = || {
        crate::admission::spill_error(
            workspace,
            "money flow index recovery",
        )
    };
    let mut slide = Slide::<2>::at(origin);
    let mut wide = None;
    let mut slide_recovery = None;
    let failure = std::cell::Cell::new(false);
    let terms = |j| all_finite(flow(j));
    for j in 0..n - 1 {
        let sums = match slide.row_with_recovery(Order::DropAdd, period, j, terms, |_| {
            crate::guard::try_recover_slide_sums(&mut slide_recovery, period, j, budget, terms)
                .unwrap_or_else(|_| {
                    failure.set(true);
                    [Csum::default(); 2]
                })
        }) {
            Window::Partial => None,
            Window::Sums(sums) => Some(mfi_value::<false>(sums.map(|sum| sum.value()))),
            Window::Bad => Some(f64::NAN),
        };
        if failure.get() {
            return Err(memory());
        }
        if let Some(value) = sums {
            values[j + 1] = mfi_settled(
                [high, low, close, volume],
                period,
                j,
                value,
                &mut wide,
                budget,
            )
            .map_err(|_| memory())?;
        }
    }
    Ok(values)
}

/// Re-anchor the window from its ring in the original subtract-then-add order.
#[cold]
#[inline(never)]
fn mfi_reanchor(
    clean: &mut bool,
    sums: &mut [Csum; 2],
    ring: &[[f64; 2]],
    oldest: usize,
    budget: &volas_numeric::SpillBudget,
) -> std::result::Result<(), volas_numeric::SpillExhausted> {
    *clean &= sums.iter().all(|sum| sum.value().is_finite());
    if *clean {
        let (before, after) = ring.split_at(oldest);
        *sums = Csum::try_of_rows(after.iter().chain(before).copied(), budget)?;
        // A sum that still needs more than two words belongs to the
        // removable expansion used by the careful pass.
        *clean = sums.iter().all(Csum::is_exact);
    }
    Ok(())
}

/// Numerical continuation across publication spans; the output remains write-once.
struct MfiLoop {
    out: crate::buf::OutBuf,
    ring: Vec<[f64; 2]>,
    sums: [Csum; 2],
    prev_tp: f64,
    slot: usize,
    clean: bool,
}

// The publication arena must not share the numerical loop's register frame.
// Both value-only and capturing calls run this same arithmetic owner.
#[inline(never)]
fn mfi_span(
    running: MfiLoop,
    bars: [&[f64]; 4],
    flow_span: u64,
    rows: std::ops::Range<usize>,
    spill: &std::cell::OnceCell<volas_core::Result<volas_numeric::SpillBudget>>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<MfiLoop> {
    let MfiLoop {
        mut out,
        mut ring,
        mut sums,
        mut prev_tp,
        mut slot,
        mut clean,
    } = running;
    let period = ring.len();
    for i in rows {
        let signed = narrow_flow(bars, i, &mut prev_tp, flow_span, &mut clean);
        let departing = std::mem::replace(&mut ring[slot], signed);
        for ((sum, leaving), entering) in sums.iter_mut().zip(departing).zip(signed) {
            sum.slide(leaving, entering);
        }
        slot += 1;
        if slot == period {
            slot = 0;
        }
        if !sums.iter().all(Csum::is_exact) {
            let budget = crate::admission::lazy_sum_recovery(spill, period, workspace, live)?;
            mfi_reanchor(&mut clean, &mut sums, &ring, slot, budget)
                .map_err(|_| crate::admission::spill_error(workspace, "money flow index recovery"))?;
        }
        // SAFETY: every span ends at most at `n` (the sealed schedule), so `i < n`.
        unsafe { out.set(i, mfi_value::<true>(sums.map(|sum| sum.value()))) };
    }
    Ok(MfiLoop {
        out,
        ring,
        sums,
        prev_tp,
        slot,
        clean,
    })
}

/// MFI's signed money flow of bar `j + 1` (term `j`): `[positive, negative]`.
#[inline]
fn mfi_flow(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], j: usize) -> [f64; 2] {
    mfi_flow_at(
        [high[j + 1], low[j + 1], close[j + 1]],
        [high[j], low[j], close[j]],
        volume[j + 1],
    )
}

pub(crate) fn mfi_flow_at(cur: [f64; 3], prev: [f64; 3], vol: f64) -> [f64; 2] {
    if missing::any_of(&cur) || missing::any_of(&prev) || missing::is_nan(vol) {
        return [f64::NAN; 2];
    }
    let now = typical_checked(cur);
    let prev_tp = typical_checked(prev);
    let flow = if now.abs() <= f64::MIN_POSITIVE && cur.iter().any(|&x| x != 0.0) {
        if vol == 0.0 {
            0.0
        } else {
            f64::NAN
        }
    } else {
        volas_numeric::algebra::checked_product(now, vol)
    };
    signed_flow(now, prev_tp, flow, || {
        volas_numeric::algebra::compare_sum3(cur, prev)
    })
}

// The sliding loop witnesses the range of all products, even flat bars whose
// zero terms would hide a non-finite typical price or volume.
#[inline(always)]
fn narrow_flow(
    [high, low, close, volume]: [&[f64]; 4],
    row: usize,
    previous: &mut f64,
    flow_span: u64,
    clean: &mut bool,
) -> [f64; 2] {
    let current @ [h, l, c] = [high[row], low[row], close[row]];
    let volume = volume[row];
    *clean &= (h >= 0.0) & (l >= 0.0) & (c >= 0.0);
    let tp = (h + l + c) / 3.0;
    let flow = tp * volume;
    let min = f64::MIN_POSITIVE.to_bits();
    let magnitude = flow.abs().to_bits();
    if (magnitude.wrapping_sub(min) > flow_span)
        | (tp.abs().to_bits() <= min)
        | volas_numeric::algebra::product_needs_recovery(flow, tp, volume)
    {
        let true_zero_tp = tp == 0.0 && h == 0.0 && l == 0.0 && c == 0.0;
        *clean &= (tp.abs().to_bits() > min || true_zero_tp || volume == 0.0)
            && ((magnitude > min && magnitude.wrapping_sub(min) <= flow_span)
                || (flow == 0.0 && (true_zero_tp || volume == 0.0)));
    }
    let prior = std::mem::replace(previous, tp);
    signed_flow(tp, prior, flow, || {
        let row = row - 1;
        volas_numeric::algebra::compare_sum3(current, [high[row], low[row], close[row]])
    })
}
#[inline(always)]
fn signed_flow(
    tp: f64,
    prev_tp: f64,
    flow: f64,
    compare: impl FnOnce() -> Option<std::cmp::Ordering>,
) -> [f64; 2] {
    let diff = tp - prev_tp;
    let tol = (tp.abs() + prev_tp.abs()) * (8.0 * f64::EPSILON);
    if diff > tol {
        [flow, 0.0]
    } else if diff < -tol {
        [0.0, flow]
    } else {
        match compare().or_else(|| tp.partial_cmp(&prev_tp)) {
            Some(std::cmp::Ordering::Greater) => [flow, 0.0],
            Some(std::cmp::Ordering::Less) => [0.0, flow],
            Some(std::cmp::Ordering::Equal) => [0.0, 0.0],
            None => [f64::NAN; 2],
        }
    }
}

// Two flow totals and the count of each sign of infinity in each total.
type WideFlows<'a> = SlidingWideSums<'a, 6>;

/// A window's MFI `value` (flows `j + 1 - period ..= j`) from its sums, or — where
/// finite prices and volumes carried a flow or subtotal outside float64 — from
/// the original bars. A window reading a missing input keeps its value.
#[inline]
fn mfi_settled<'a>(
    bars: [&[f64]; 4],
    period: usize,
    j: usize,
    value: f64,
    wide: &mut Option<WideFlows<'a>>,
    budget: &'a volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if value.is_finite() {
        Ok(value)
    } else {
        mfi_wide(bars, period, j, value, wide, budget)
    }
}

fn mfi_wide_ratio<'a>(
    pos: &volas_numeric::wide::WideExpansion<'a>,
    neg: &volas_numeric::wide::WideExpansion<'a>,
    budget: &'a volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    use volas_numeric::wide::WideExpansion;

    let mut total = pos.try_clone()?;
    total.try_add_scaled(neg, 1.0)?;
    if total.is_empty() {
        return Ok(0.0);
    }
    let sign = if total.is_negative() { -1.0 } else { 1.0 };
    let mut numerator = WideExpansion::with_budget(budget);
    numerator.try_add_scaled(pos, sign * 100.0)?;
    if sign < 0.0 {
        let mut denominator = WideExpansion::with_budget(budget);
        denominator.try_add_scaled(&total, sign)?;
        Ok(numerator
            .try_divided_by_exact_ref(&denominator)?
            .unwrap_or(f64::NAN))
    } else {
        Ok(numerator
            .try_divided_by_exact_ref(&total)?
            .unwrap_or(f64::NAN))
    }
}

#[cold]
#[inline(never)]
fn mfi_wide<'a>(
    [high, low, close, volume]: [&[f64]; 4],
    period: usize,
    j: usize,
    value: f64,
    wide: &mut Option<WideFlows<'a>>,
    budget: &'a volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    use volas_numeric::wide::WideSum;

    let sums = wide.get_or_insert_with(|| SlidingWideSums::with_budget(period, budget));
    sums.try_step(j, |i| {
        let b = i + 1;
        let cur = [high[b], low[b], close[b]];
        let prev = [high[i], low[i], close[i]];
        let (terms, specials) = exact_mfi_terms(cur, prev, volume[b]);
        let mut result = std::array::from_fn(|_| Some(WideSum::default()));
        for (target, term) in result[..2].iter_mut().zip(terms) {
            *target = term;
        }
        for (target, flag) in result[2..].iter_mut().zip(specials.into_iter().flatten()) {
            if flag {
                *target = Some(WideSum::of(1.0));
            }
        }
        result
    })?;
    let (Some(pos), Some(neg)) = (sums.sum(0), sums.sum(1)) else {
        return Ok(value);
    };
    let specials = std::array::from_fn(|channel| {
        std::array::from_fn(|sign| {
            !sums.sum(2 + 2 * channel + sign).expect("infinity count").is_empty()
        })
    });
    if let Some(value) = special_projection(specials, || Ok(pos.try_rounded_wide()?.is_negative()))? {
        return Ok(value);
    }
    mfi_wide_ratio(pos, neg, budget)
}

/// Form one flow in triple-price units. A row contains at most three exact
/// products, so forming the term fits the expansion's inline storage.
fn exact_mfi_terms(
    current: [f64; 3],
    prior: [f64; 3],
    volume: f64,
) -> ([Option<volas_numeric::wide::WideSum>; 2], [[bool; 2]; 2]) {
    use std::cmp::Ordering;
    use volas_numeric::wide::{Wide, WideSum};

    let mut terms = std::array::from_fn(|_| Some(WideSum::default()));
    let mut specials = [[false; 2]; 2];
    if let Some(direction) = volas_numeric::algebra::compare_sum3(current, prior)
        .filter(|_| volume.is_finite() && current.iter().all(|x| x.is_finite()))
    {
        if direction != Ordering::Equal {
            let target = terms[usize::from(direction == Ordering::Less)]
                .as_mut()
                .expect("finite flow term");
            for price in current {
                target.add_float_product(Wide::of(price), Wide::of(volume));
            }
        }
    } else {
        for (channel, flow) in mfi_flow_at(current, prior, volume).into_iter().enumerate() {
            if flow.is_infinite() {
                specials[channel][usize::from(flow.is_sign_negative())] = true;
            } else {
                terms[channel] = (!flow.is_nan()).then(|| WideSum::of(flow).scaled(3.0));
            }
        }
    }
    (terms, specials)
}

/// MFI from its window's flow sums: `100·pos/(pos+neg)`, 0 when no money flowed (both
/// sums are non-negative and exact, so their total is zero exactly when they are).
#[inline]
fn mfi_value<const BOUNDED: bool>([pos, neg]: [f64; 2]) -> f64 {
    let total = pos + neg;
    if total == 0.0 {
        return 0.0;
    }
    let numerator = 100.0 * pos;
    if !BOUNDED && numerator.abs().max(total.abs()) == f64::INFINITY {
        mfi_ratio_wide(pos, neg)
    } else {
        numerator / total
    }
}

#[cold]
#[inline(never)]
fn mfi_ratio_wide(pos: f64, neg: f64) -> f64 {
    if !pos.is_finite() || !neg.is_finite() {
        // The subtotals themselves overflowed. Recover from the original rows.
        return f64::NAN;
    }
    let [pos, neg] = volas_numeric::algebra::fitted::<100, 2>([pos, neg]);
    100.0 * pos / (pos + neg)
}

pub(crate) const MFI_SLIDE_WORDS: usize = Slide::<2>::STATE;

pub(crate) fn mfi_step_at(
    bar: impl Fn(usize) -> [f64; 4],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: &volas_core::materialization::AdmittedWorkspace,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    use volas_numeric::exact::Csum;
    use volas_numeric::wide::WideExpansion;

    if row == 0 {
        next.copy_from_slice(state);
        return Ok(None);
    }
    let prices = |i| {
        let [h, l, c, _] = bar(i);
        [h, l, c]
    };
    let flow = |i| mfi_flow_at(prices(i + 1), prices(i), bar(i + 1)[3]);
    let terms = |i| all_finite(flow(i));
    let mut slide = Slide::<2>::from_state_for(Order::DropAdd, period, state)
        .and_then(|slide| slide.counting(Order::DropAdd, period, row - 1, |i| terms(i).1))
        .ok_or_else(|| volas_core::VolasError::Value("invalid indicator state".into()))?;
    let scratch = crate::admission::admit_wide_spill(1, workspace, resident)?;
    let memory = |_| crate::admission::spill_error(workspace, "money flow index recovery");
    let failure = std::cell::Cell::new(false);
    let window = slide.row_with_recovery(Order::DropAdd, period, row - 1, terms, |rows| {
        Csum::try_of_rows(
            rows.filter_map(|i| {
                let (terms, finite) = terms(i);
                finite.then_some(terms)
            }),
            &scratch,
        )
        .unwrap_or_else(|_| {
            failure.set(true);
            [Csum::default(); 2]
        })
    });
    if failure.get() {
        return Err(memory(volas_numeric::SpillExhausted));
    }
    slide.write_state(next);
    let value = match window {
        Window::Partial => return Ok(None),
        Window::Sums(sums) => mfi_value::<false>(sums.map(|sum| sum.value())),
        Window::Bad => f64::NAN,
    };
    if value.is_finite() {
        return Ok(Some(value));
    }

    let mut totals = std::array::from_fn::<_, 2, _>(|_| WideExpansion::with_budget(&scratch));
    let mut specials = [[false; 2]; 2];
    for i in row - period..row {
        let (terms, flags) = exact_mfi_terms(prices(i + 1), prices(i), bar(i + 1)[3]);
        for (channel, term) in terms.into_iter().enumerate() {
            let Some(term) = term else {
                return Ok(Some(f64::NAN));
            };
            totals[channel]
                .try_add_signed_sum(&term, 1.0)
                .map_err(memory)?;
            for (target, flag) in specials[channel].iter_mut().zip(flags[channel]) {
                *target |= flag;
            }
        }
    }
    if let Some(value) = special_projection(specials, || Ok(totals[0].is_negative())).map_err(memory)? {
        return Ok(Some(value));
    }
    let [pos, neg] = totals;
    let value = mfi_wide_ratio(&pos, &neg, &scratch).map_err(memory)?;
    Ok(Some(value))
}

/// Project the IEEE cases after the wide window has classified both flow totals.
fn special_projection(
    [positive, negative]: [[bool; 2]; 2],
    positive_is_negative: impl FnOnce() -> Result<bool, volas_numeric::SpillExhausted>,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    if positive != [false, false] || negative == [true, true] {
        return Ok(Some(f64::NAN));
    }
    if negative == [false, false] {
        return Ok(None);
    }
    Ok(Some(if positive_is_negative()? ^ negative[1] { -0.0 } else { 0.0 }))
}
