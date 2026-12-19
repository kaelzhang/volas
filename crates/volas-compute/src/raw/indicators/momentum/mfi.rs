//! Money flow: unified single-step flow calculation, batch pass, and continuation state.
use super::*;
use volas_numeric::wide::{FixedWide, WideExpansion};
use volas_numeric::window::SlidingWideSums;

type WideFlows<'a> = SlidingWideSums<'a, 6>;

pub(crate) const MFI_SLIDE_WORDS: usize = Slide::<2>::STATE;

/// Unified single-step MFI advancement over a `Slide<2>` state.
/// Both `mfi_pass` (batch) and `mfi_step_at` (incremental) execute this exact step
/// so batch and incremental outputs are bit-identical.
#[inline]
fn step_mfi_slide(
    slide: &mut Slide<2>,
    period: usize,
    flow_idx: usize,
    terms: impl Fn(usize) -> ([f64; 2], bool),
    recover: impl FnOnce(std::ops::RangeInclusive<usize>) -> volas_core::Result<[Csum; 2]>,
) -> volas_core::Result<Option<f64>> {
    let mut err = None;
    let window = slide.row_with_recovery(Order::DropAdd, period, flow_idx, terms, |rows| {
        match recover(rows) {
            Ok(sums) => sums,
            Err(e) => {
                err = Some(e);
                [Csum::default(); 2]
            }
        }
    });
    if let Some(error) = err {
        return Err(error);
    }
    Ok(match window {
        Window::Partial => None,
        Window::Sums(sums) => Some(mfi_value(sums.map(|sum| sum.value()))),
        Window::Bad => Some(f64::NAN),
    })
}

/// MFI batch pass admitted under `workspace`.
pub fn mfi_pass(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    period: usize,
    origin: usize,
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close, volume]) {
        return Ok(Vec::new());
    }
    let n = close.len();
    let (mut values, _owner) = crate::buf::alloc_filled(workspace, n, f64::NAN)?.into_parts();
    if period == 0 || period >= n {
        return Ok(values);
    }
    let spill = workspace.admit_wide_spill()?;
    let budget = &spill;
    let memory = || workspace.over_budget_for_spill("money flow index recovery");
    let mut slide = Slide::<2>::at(origin);
    let mut wide: Option<WideFlows<'_>> = None;
    let mut slide_recovery = None;
    let terms = |j: usize| {
        all_finite(mfi_flow_at(
            [high[j + 1], low[j + 1], close[j + 1]],
            [high[j], low[j], close[j]],
            volume[j + 1],
        ))
    };
    for j in 0..n - 1 {
        let Some(value) = step_mfi_slide(&mut slide, period, j, terms, |_| {
            crate::guard::try_recover_slide_sums(&mut slide_recovery, period, j, budget, terms)
                .map_err(|_| memory())
        })? else {
            continue;
        };
        values[j + 1] = if value.is_finite() {
            value
        } else {
            mfi_wide([high, low, close, volume], period, j, value, &mut wide, budget)
                .map_err(|_| memory())?
        };
    }
    Ok(values)
}

/// MFI incremental step using the same unified flow calculation as `mfi_pass`.
pub(crate) fn mfi_step_at(
    bar: impl Fn(usize) -> [f64; 4],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
    _resident: u128,
) -> volas_core::Result<Option<f64>> {
    if row == 0 {
        next.copy_from_slice(state);
        return Ok(None);
    }
    let prices = |i| {
        let [h, l, c, _] = bar(i);
        [h, l, c]
    };
    let terms = |i| all_finite(mfi_flow_at(prices(i + 1), prices(i), bar(i + 1)[3]));
    let mut slide = Slide::<2>::from_state_for(Order::DropAdd, period, state)
        .and_then(|slide| slide.counting(Order::DropAdd, period, row - 1, |i| terms(i).1))
        .ok_or_else(|| volas_core::VolasError::Value("invalid indicator state".into()))?;
    let scratch = workspace.admit_wide_spill()?;
    let memory = |_| workspace.over_budget_for_spill("money flow index recovery");
    let value = step_mfi_slide(&mut slide, period, row - 1, terms, |rows| {
        Csum::try_of_rows(
            rows.filter_map(|i| {
                let (t, finite) = terms(i);
                finite.then_some(t)
            }),
            &scratch,
        )
        .map_err(memory)
    })?;
    slide.write_state(next);
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_finite() {
        return Ok(Some(value));
    }

    let mut totals = std::array::from_fn::<_, 2, _>(|_| WideExpansion::with_budget(&scratch));
    let mut specials = [[false; 2]; 2];
    for i in row - period..row {
        let (t, flags) = exact_mfi_terms(prices(i + 1), prices(i), bar(i + 1)[3]);
        for (channel, term) in t.into_iter().enumerate() {
            let Some(term) = term else {
                return Ok(Some(f64::NAN));
            };
            totals[channel].try_add_signed_sum(term.as_expansion(), 1.0).map_err(memory)?;
            for (target, flag) in specials[channel].iter_mut().zip(flags[channel]) {
                *target |= flag;
            }
        }
    }
    if let Some(value) = special_projection(specials, || Ok(totals[0].is_negative())).map_err(memory)? {
        return Ok(Some(value));
    }
    let [pos, neg] = totals;
    Ok(Some(mfi_wide_ratio(&pos, &neg, &scratch).map_err(memory)?))
}

/// Single-bar signed money flow `[positive, negative]` for `(cur, prev, vol)`.
pub(crate) fn mfi_flow_at(cur: [f64; 3], prev: [f64; 3], vol: f64) -> [f64; 2] {
    if missing::any_of(&cur) || missing::any_of(&prev) || missing::is_nan(vol) {
        return [f64::NAN; 2];
    }
    let now = typical_checked(cur);
    let prev_tp = typical_checked(prev);
    let flow = if now.abs() <= f64::MIN_POSITIVE && cur.iter().any(|&x| x != 0.0) {
        if vol == 0.0 { 0.0 } else { f64::NAN }
    } else {
        volas_numeric::algebra::checked_product(now, vol)
    };
    signed_flow(now, prev_tp, flow, || volas_numeric::algebra::compare_sum3(cur, prev))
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

fn mfi_wide_ratio<'a>(
    pos: &WideExpansion<'a>,
    neg: &WideExpansion<'a>,
    budget: &'a volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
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
        Ok(numerator.try_divided_by_exact_ref(&denominator)?.unwrap_or(f64::NAN))
    } else {
        Ok(numerator.try_divided_by_exact_ref(&total)?.unwrap_or(f64::NAN))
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
    let sums = wide.get_or_insert_with(|| SlidingWideSums::with_budget(period, budget));
    sums.try_step(j, |i| {
        let b = i + 1;
        let cur = [high[b], low[b], close[b]];
        let prev = [high[i], low[i], close[i]];
        let (terms, specials) = exact_mfi_terms(cur, prev, volume[b]);
        let mut result = std::array::from_fn(|_| Some(FixedWide::<6>::default()));
        for (target, term) in result[..2].iter_mut().zip(terms) {
            *target = term;
        }
        for (target, flag) in result[2..].iter_mut().zip(specials.into_iter().flatten()) {
            if flag {
                *target = Some(FixedWide::<6>::of(1.0));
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

/// Form one flow in triple-price units.
fn exact_mfi_terms(
    current: [f64; 3],
    prior: [f64; 3],
    volume: f64,
) -> ([Option<FixedWide<6>>; 2], [[bool; 2]; 2]) {
    use std::cmp::Ordering;

    let mut terms = std::array::from_fn(|_| Some(FixedWide::<6>::default()));
    let mut specials = [[false; 2]; 2];
    if let Some(direction) = volas_numeric::algebra::compare_sum3(current, prior)
        .filter(|_| volume.is_finite() && current.iter().all(|x| x.is_finite()))
    {
        if direction != Ordering::Equal {
            let channel = usize::from(direction == Ordering::Less);
            terms[channel] = Some(FixedWide::<6>::from_f64_products([
                (current[0], volume),
                (current[1], volume),
                (current[2], volume),
            ]));
        }
    } else {
        for (channel, flow) in mfi_flow_at(current, prior, volume).into_iter().enumerate() {
            if flow.is_infinite() {
                specials[channel][usize::from(flow.is_sign_negative())] = true;
            } else {
                terms[channel] = (!flow.is_nan()).then(|| FixedWide::<1>::of(flow).scaled::<6>(3.0));
            }
        }
    }
    (terms, specials)
}

/// MFI from its window's flow sums: `100·pos/(pos+neg)`, 0 when no money flowed.
#[inline]
fn mfi_value([pos, neg]: [f64; 2]) -> f64 {
    let total = pos + neg;
    if total == 0.0 {
        return 0.0;
    }
    let numerator = 100.0 * pos;
    if numerator.abs().max(total.abs()) == f64::INFINITY {
        mfi_ratio_wide(pos, neg)
    } else {
        numerator / total
    }
}

#[cold]
#[inline(never)]
fn mfi_ratio_wide(pos: f64, neg: f64) -> f64 {
    if !pos.is_finite() || !neg.is_finite() {
        return f64::NAN;
    }
    let [pos, neg] = volas_numeric::algebra::fitted::<100, 2>([pos, neg]);
    100.0 * pos / (pos + neg)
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
