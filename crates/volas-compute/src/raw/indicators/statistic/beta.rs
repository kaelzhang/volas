//! Rolling slope of adjacent-price returns.

use crate::guard::{Order, Slide, Window};
use std::cell::Cell;
use volas_numeric::algebra::{relative_change, relative_change_rounded};
use volas_numeric::exact::{deviation, Anchors, Csum};
use volas_numeric::quotient::{centered_quotient_ratio, Quotient};
use volas_numeric::wide::Wide;

/// Batch computation on sparse observed positions admitted under `workspace`.
///
/// Use the absolute row index of the first input as `origin`. It sets the
/// block anchor and keeps batch, continuation, and bounded slices aligned.
/// An incorrect origin can change the result's bit pattern.
pub(crate) fn beta_selected_pass(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    positions: &[usize],
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let Some(n) = (x.len() == y.len() && x.len() == positions.len()).then_some(x.len()) else {
        return Ok(Vec::new());
    };
    let reach = positions.last().copied().unwrap_or(0);
    if period == 0 || period >= n || origin.checked_add(reach).is_none() {
        return crate::pass::alloc_filled(workspace, n, f64::NAN, 0);
    }
    beta_careful_with(x, y, period, origin, Some(positions), workspace)
}

/// Batch computation admitted under `workspace`.
///
/// Use the absolute row index of the first input as `origin`. It sets the
/// block anchor and keeps batch, continuation, and bounded slices aligned.
/// An incorrect origin can change the result's bit pattern.
pub fn beta_pass(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let Some(n) = (x.len() == y.len()).then_some(x.len()) else {
        return Ok(Vec::new());
    };
    if period == 0 || period >= n || origin.checked_add(n - 1).is_none() {
        return crate::pass::alloc_filled(workspace, n, f64::NAN, 0);
    }
    let mut pass = BetaPass {
        sums: [Csum::default(); 4],
        y_peak: 0.0,
        anchors: Anchors::from(origin, period),
        shift: beta_returns::<false>(x, y, 0),
        prev: (x[0], y[0]),
        next_slot: 0,
    };
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let out_bytes = out.capacity() as u128 * 8;
    let mut ring = workspace.alloc_vec::<(f64, f64)>(period, out_bytes)?;
    let live = out_bytes + ring.capacity() as u128 * size_of::<(f64, f64)>() as u128;
    ring.resize(period, (0.0, 0.0));
    if !beta_span(&mut pass, 0, &x[1..n], &y[1..n], &mut ring, &mut out, workspace, live)? {
        drop((ring, out));
        return beta_careful(x, y, period, origin, workspace);
    }
    // Retiring the final return can overflow the state after a valid reading.
    if pass.sums.iter().all(|a| a.value().is_finite()) {
        return Ok(out);
    }
    drop((ring, out));
    beta_careful(x, y, period, origin, workspace)
}

/// The numerical state of a batch pass.
#[derive(Clone, Copy)]
struct BetaPass {
    sums: [Csum; 4],
    y_peak: f64,
    anchors: Anchors,
    shift: (f64, f64),
    prev: (f64, f64),
    next_slot: usize,
}

volas_numeric::fma_dispatch! {
/// One numerical loop for both capturing and value-only passes. Add, read,
/// then retire the stored return that the next window loses.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn beta_span(
    pass: &mut BetaPass,
    from: usize,
    x: &[f64],
    y: &[f64],
    ring: &mut [(f64, f64)],
    out: &mut [f64],
    workspace: &volas_core::materialization::AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<bool> {
    let BetaPass { mut sums, mut y_peak, mut anchors, mut shift, mut prev, mut next_slot } = *pass;
    let period = ring.len();
    let p = period as f64;
    let spill = std::cell::OnceCell::new();
    for (offset, (&xp, &yp)) in x.iter().zip(y).enumerate() {
        let j = from + offset;
        let r = (beta_return::<false>([prev.0, xp]), beta_return::<false>([prev.1, yp]));
        prev = (xp, yp);
        ring[next_slot] = r;
        next_slot += 1;
        if next_slot == period {
            next_slot = 0;
        }
        let anchor = anchors.step();
        if anchor {
            shift = r;
        }
        let (terms, y_square) = beta_terms(r, shift);
        y_peak = y_peak.max(y_square);
        for (sum, term) in sums.iter_mut().zip(terms) {
            sum.add(term);
        }
        let full = j + 1 >= period;
        if anchor || (full && !sums.iter().all(Csum::is_exact)) {
            let start = if full { next_slot } else { 0 };
            let used = (j + 1).min(period);
            let budget = crate::admission::lazy_sum_recovery(&spill, period, workspace, live)?;
            (sums, y_peak) = beta_rebuild(&ring[..used], start, shift, if anchor { 0.0 } else { y_peak }, budget)
                .map_err(|_| crate::admission::spill_error(workspace, "beta recovery"))?;
            if !sums.iter().all(Csum::is_exact) {
                return Ok(false);
            }
        }
        if !full {
            continue;
        }
        let Some(value) = beta_of_sums(&sums, shift, p, y_peak) else {
            return Ok(false);
        };
        out[j + 1] = value;
        for (sum, term) in sums.iter_mut().zip(beta_terms(ring[next_slot], shift).0) {
            sum.sub(term);
        }
    }
    *pass = BetaPass { sums, y_peak, anchors, shift, prev, next_slot };
    Ok(true)
}
}

#[cold]
#[inline(never)]
fn beta_rebuild(
    ring: &[(f64, f64)],
    start: usize,
    k: (f64, f64),
    y_peak: f64,
    budget: &volas_numeric::SpillBudget,
) -> std::result::Result<([Csum; 4], f64), volas_numeric::SpillExhausted> {
    let (head, tail) = ring.split_at(start);
    let peak = Cell::new(y_peak);
    let sums = Csum::try_of_rows(
        tail.iter().chain(head).map(|&r| {
            let (terms, square) = beta_terms(r, k);
            peak.set(peak.get().max(square));
            terms
        }),
        budget,
    )?;
    Ok((sums, peak.get()))
}

#[cold]
#[inline(never)]
fn beta_careful(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    beta_careful_with(x, y, period, origin, None, workspace)
}

#[cold]
#[inline(never)]
fn beta_careful_with(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    positions: Option<&[usize]>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let n = x.len();
    let n_ret = n - 1;
    let p = period as f64;
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = out.capacity() as u128 * 8;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let memory = || {
        crate::admission::spill_error(workspace, "beta recovery")
    };
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<4>::with_budget(&spill);
    let mut y_peak = 0.0_f64;
    let mut bad = 0usize;
    let mut anchors = Anchors::from(origin, period);
    let mut k = beta_returns::<true>(x, y, 0);
    let mut peak_win = volas_numeric::window::PeakWindow::with_budget(&spill);
    let mut amort = volas_numeric::window::SlidingBetaState::with_budget(&spill);
    let plain_ret = |t: usize| {
        let ok = complete(x, y, t);
        if ok {
            let (rx, ry) = beta_returns::<true>(x, y, t);
            (rx, ry, true)
        } else {
            (f64::NAN, f64::NAN, false)
        }
    };
    let wide_ret = |t: usize| (wide_return([x[t], x[t + 1]]), wide_return([y[t], y[t + 1]]));
    for j in 0..n_ret {
        let anchor = block_anchor_at(origin, period, j, positions, &mut anchors);
        if anchor {
            k = beta_returns::<true>(x, y, j);
            y_peak = 0.0;
        }
        let raw_r = beta_returns::<true>(x, y, j);
        let (terms, sq) = beta_terms(raw_r, k);
        if !anchor {
            y_peak = y_peak.max(sq);
        }
        let ok = complete(x, y, j);
        let entering = if ok {
            if !anchor && peak_win.try_advance(j, period, sq).is_err() {
                return Err(memory());
            }
            Some(terms)
        } else {
            bad += 1;
            if !anchor && peak_win.try_advance(j, period, 0.0).is_err() {
                return Err(memory());
            }
            None
        };
        let full = j + 1 >= period;
        let start = (j + 1).saturating_sub(period);
        let peak_cell = Cell::new(y_peak);
        let cur_sums = shifted
            .try_step(anchor, full, start..=j, None, entering, |t| {
                let (t_terms, t_sq) = beta_terms(beta_returns::<true>(x, y, t), k);
                if anchor {
                    peak_cell.set(peak_cell.get().max(t_sq));
                }
                complete(x, y, t).then_some(t_terms)
            })
            .map_err(|_| memory())?;
        if anchor {
            y_peak = peak_cell.get();
            if peak_win
                .try_rebuild(start, j, |t| {
                    let (_, b, ok_t) = plain_ret(t);
                    if ok_t {
                        let dy = b - k.1;
                        dy * dy
                    } else {
                        0.0
                    }
                })
                .is_err()
            {
                return Err(memory());
            }
        }
        if full {
            if bad == 0
                && amort
                    .try_advance_passthrough(j, period, n_ret, &plain_ret, &wide_ret)
                    .is_err()
            {
                return Err(memory());
            }
            let v = if bad != 0 {
                f64::NAN
            } else if let Some(value) = cur_sums.and_then(|sums| {
                beta_of_sums(&sums, k, p, y_peak)
                    .or_else(|| beta_of_sums(&sums, k, p, peak_win.peak()))
            }) {
                value
            } else {
                amort
                    .try_step(j, period, n_ret, &plain_ret, &wide_ret)
                    .map_err(|_| memory())?
            };
            out[j + 1] = v;
            let old = j + 1 - period;
            if complete(x, y, old) {
                if shifted
                    .try_retire(beta_terms(beta_returns::<true>(x, y, old), k).0)
                    .is_err()
                {
                    return Err(memory());
                }
            } else {
                bad -= 1;
            }
        }
    }
    Ok(out)
}

/// The one-bar return of `arr` at bar `i` (`>= 1`); 0 after a zero price (tested exactly:
/// TA-Lib's `|price| < 1e-14` would zero every return of prices below it). A
/// missing price on either side is a missing return: the zero-price branch reads the
/// current price too (the division carries a missing value by itself).
#[inline(always)]
fn beta_return<const RECOVER: bool>([prev, current]: [f64; 2]) -> f64 {
    if prev == 0.0 {
        return zero_base_return(current);
    }
    if RECOVER {
        relative_change(current, prev)
    } else {
        relative_change_rounded(current, prev)
    }
}

#[cold]
#[inline(never)]
fn zero_base_return(current: f64) -> f64 {
    if current.is_finite() {
        0.0
    } else {
        f64::NAN
    }
}

/// The returns `(rx, ry)` of return `j` (bar `j + 1`).
#[inline(always)]
fn beta_returns<const RECOVER: bool>(x: &[f64], y: &[f64], j: usize) -> (f64, f64) {
    (
        beta_return::<RECOVER>([x[j], x[j + 1]]),
        beta_return::<RECOVER>([y[j], y[j + 1]]),
    )
}

/// Shifted terms and the y square used to bound cross-product error.
#[inline(always)]
fn beta_terms((rx, ry): (f64, f64), (kx, ky): (f64, f64)) -> ([f64; 4], f64) {
    let (dx, dy) = (rx - kx, ry - ky);
    ([rx, ry, dx * dx, dx * dy], dy * dy)
}

/// Admit the original prices. An overflowing return still participates in the window.
#[inline(always)]
fn complete(x: &[f64], y: &[f64], j: usize) -> bool {
    x[j].is_finite() & x[j + 1].is_finite() & y[j].is_finite() & y[j + 1].is_finite()
}

/// Read the cross moment against a bound on its absolute terms, including the
/// centring correction. Cauchy–Schwarz bounds each by √(Σdx²·Σdy²), even when
/// the shift makes the two series' largest deviations occur on different rows.
#[inline(always)]
fn beta_of_sums(s: &[Csum; 4], (kx, ky): (f64, f64), p: f64, y_peak: f64) -> Option<f64> {
    let dx = deviation(&s[0], p, kx);
    let dy = deviation(&s[1], p, ky);
    let sum_xx = s[2].value();
    let cxx = sum_xx - dx * dx / p;
    let cxy = s[3].value() - dx * dy / p;
    const ERROR_FACTOR: f64 = 64.0 * f64::EPSILON;
    // The largest square observed under this anchor bounds every current
    // square. Retired rows can only make the bound more conservative.
    let bound_squared = sum_xx * (ERROR_FACTOR * ERROR_FACTOR) * p * y_peak;
    if volas_numeric::ieee::trusted(cxx) && cxy * cxy > bound_squared && cxy.is_finite() {
        return Some(cxy / cxx);
    }
    if cxx.is_finite() && cxy.is_finite() && (cxx <= 0.0 || y_peak == 0.0) {
        return Some(0.0);
    }
    None
}

/// Tighten an inconclusive carried bound using only the current window.
#[cold]
#[inline(never)]
fn beta_settle(
    s: &[Csum; 4],
    k: (f64, f64),
    bar: impl Fn(usize) -> [f64; 2],
    j: usize,
    period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    resident: u128,
) -> volas_core::Result<f64> {
    let peak = beta_y_peak_at(|i| bar(i)[1], k.1, j, period);
    match beta_of_sums(s, k, period as f64, peak) {
        Some(value) => Ok(value),
        None => beta_recover_at(bar, j, period, workspace, resident),
    }
}

fn beta_y_peak_at(y: impl Fn(usize) -> f64, ky: f64, j: usize, period: usize) -> f64 {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work((j + 1).min(period));
    ((j + 1).saturating_sub(period)..=j).fold(0.0_f64, |max, i| {
        let dy = beta_return::<true>([y(i), y(i + 1)]) - ky;
        max.max(dy * dy)
    })
}

/// Keep the usual rounded returns that fit in f64. Retain the exact quotient
/// and return offset wherever the return does not fit in float64.
fn wide_return(prices @ [prev, current]: [f64; 2]) -> Quotient {
    let value = beta_return::<true>(prices);
    if value.is_finite() {
        Quotient::of(value)
    } else {
        Quotient::ratio_offset(Wide::of(current), Wide::of(prev), -1.0)
    }
}

#[cold]
#[inline(never)]
fn beta_recover_at(
    bar: impl Fn(usize) -> [f64; 2],
    j: usize,
    period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    resident: u128,
) -> volas_core::Result<f64> {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(period);
    let spill = crate::admission::admit_wide_spill(period, workspace, resident)?;
    let rows = j + 1 - period..=j;
    centered_quotient_ratio(
        rows.map(|i| {
            let [x0, y0] = bar(i);
            let [x1, y1] = bar(i + 1);
            (wide_return([x0, x1]), wide_return([y0, y1]))
        }),
        &spill,
    )
    .map_err(|_| crate::admission::spill_error(workspace, "beta quotient recovery"))
}

volas_numeric::fma_dispatch! {
/// One row of [`beta`] over return `j`, resumed from `slide` (add, read, drop).
#[allow(clippy::too_many_arguments)]
fn beta_row(slide: &mut Slide<4>, y_peak: &mut f64, bar: impl Fn(usize) -> [f64; 2], period: usize, j: usize,
    anchor: (usize, bool), workspace: &volas_core::materialization::AdmittedWorkspace, resident: u128,
) -> volas_core::Result<f64> {
    let (anchor_row, rebuild) = anchor;
    let returns = |t| {
        let [x0, y0] = bar(t);
        let [x1, y1] = bar(t + 1);
        (beta_return::<true>([x0, x1]), beta_return::<true>([y0, y1]))
    };
    let admits = |t| bar(t).into_iter().chain(bar(t + 1)).all(f64::is_finite);
    let k = returns(anchor_row);
    let term = |t| {
        let (terms, square) = beta_terms(returns(t), k);
        (terms, square, admits(t))
    };
    if rebuild {
        *slide = Slide::at(slide.pos());
        *y_peak = 0.0;
        for t in (j + 1).saturating_sub(period)..j {
            let (terms, square, valid) = term(t);
            *y_peak = y_peak.max(square);
            slide.enter((terms, valid));
        }
    }
    let incoming = term(j);
    *y_peak = y_peak.max(incoming.1);
    let spill = crate::admission::admit_wide_spill(period, workspace, resident)?;
    let window = slide
        .row(
            Order::AddReadDrop,
            period,
            j,
            |t| {
                let (terms, _, valid) = if t == j { incoming } else { term(t) };
                (terms, valid)
            },
            &spill,
        )
        .map_err(|_| crate::admission::spill_error(workspace, "beta recovery"))?;
    match window {
        Window::Partial | Window::Bad => Ok(f64::NAN),
        Window::Sums(s) => match beta_of_sums(&s, k, period as f64, *y_peak) {
            Some(value) => Ok(value),
            None => beta_settle(&s, k, bar, j, period, workspace, resident),
        },
    }
}
}

pub(crate) const BETA_STATE: usize = Slide::<4>::STATE + 1;

/// Whether `state` has exactly the layout [`beta_state`] writes: the exact-sum
/// [`Slide`] words followed by a non-negative largest squared y deviation.
fn beta_state_admits(period: usize, state: &[f64]) -> bool {
    state.len() == BETA_STATE
        && state.split_last().is_some_and(|(&peak, words)| {
            peak >= 0.0 && Slide::<4>::from_state_for(Order::AddReadDrop, period, words).is_some()
        })
}

/// The returns still held between steps and their absolute block anchor.
fn checkpoint_returns(
    period: usize, seen: usize, retained: usize, history_start: usize, clock: crate::Clock,
    at: &impl Fn(usize) -> (usize, [f64; 2]),
) -> (std::ops::Range<usize>, (f64, f64)) {
    if seen < 2 {
        return (0..0, (0.0, 0.0));
    }
    let first = seen - retained;
    let last = seen - 1;
    let last_row = at(last).0;
    let mut run = first;
    if clock == crate::Clock::Positions {
        run = (first..last).rev().find(|&row| {
            last_row.checked_sub(last - row) != Some(at(row).0)
        }).map_or(first, |row| row + 1);
    }
    let held = last.saturating_sub(period - 1).max(run)..last;
    if held.is_empty() {
        return (held, (0.0, 0.0));
    }
    let absolute = last_row.saturating_sub(1);
    let boundary = (absolute - absolute % period).max(history_start);
    let anchor = (run..last).find(|&row| at(row + 1).0 > boundary)
        .unwrap_or(last - 1);
    (held, checkpoint_return(at, anchor).0)
}

fn checkpoint_return(
    at: &impl Fn(usize) -> (usize, [f64; 2]), row: usize,
) -> ((f64, f64), bool) {
    let (_, [x0, y0]) = at(row);
    let (_, [x1, y1]) = at(row + 1);
    let returns = (beta_return::<true>([x0, x1]), beta_return::<true>([y0, y1]));
    (returns, [x0, y0, x1, y1].into_iter().all(f64::is_finite))
}

/// Replace the live conservative bound with a value proved by the held returns.
pub(crate) fn beta_checkpoint_peak(
    period: usize, seen: usize, retained: usize, history_start: usize, clock: crate::Clock,
    at: impl Fn(usize) -> (usize, [f64; 2]),
) -> f64 {
    let (held, shift) = checkpoint_returns(period, seen, retained, history_start, clock, &at);
    held.fold(0.0_f64, |peak, row| {
        peak.max(beta_terms(checkpoint_return(&at, row).0, shift).1)
    })
}

/// Verify the shifted channels and the serialized bound over the held returns.
pub(crate) fn beta_checkpoint_matches(
    period: usize, seen: usize, retained: usize, history_start: usize, clock: crate::Clock,
    at: impl Fn(usize) -> (usize, [f64; 2]), state: &[f64],
) -> bool {
    if !beta_state_admits(period, state) { return false; }
    if seen < 2 { return crate::state_words::zero(state); }
    let (&peak, sums) = state.split_last().expect("checked Beta layout");
    let (held, shift) = checkpoint_returns(period, seen, retained, history_start, clock, &at);
    let mut channels = [crate::raw::exact_average::Numerator::default(); 4];
    let mut finite = [true; 4];
    let mut expected_peak = 0.0_f64;
    let mut bad = 0;
    for row in held {
        let (returns, participates) = checkpoint_return(&at, row);
        let (terms, square) = beta_terms(returns, shift);
        expected_peak = expected_peak.max(square);
        if participates {
            for ((sum, finite), term) in channels.iter_mut().zip(&mut finite).zip(terms) {
                *finite &= term.is_finite();
                if term.is_finite() {
                    sum.add_product(term, 1);
                }
            }
        } else {
            bad += 1;
        }
    }
    peak.to_bits() == expected_peak.to_bits()
        && crate::guard::decode_state_count(sums[4 * Csum::STATE]) == Some(bad)
        && crate::guard::decode_state_count(sums[4 * Csum::STATE + 1]) == Some(seen - 1)
        && channels.iter().zip(finite).zip(sums.chunks_exact(Csum::STATE)).all(|((sum, finite), words)| {
            let carried = Csum::from_state(words).expect("checked Beta channel");
            if carried.is_exact() { finite && sum.matches_sum(carried) } else { true }
        })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn beta_step_at(
    period: usize,
    row: usize,
    first: usize,
    bar: impl Fn(usize) -> [f64; 2],
    state: &[f64],
    next: &mut [f64],
    anchor: impl FnOnce(usize, usize) -> (usize, bool),
    workspace: &volas_core::materialization::AdmittedWorkspace,
    resident: u128,
) -> volas_core::Result<Option<f64>> {
    let Some((&peak, words)) = state.split_last() else { return Ok(None); };
    if peak.is_nan() || peak < 0.0 {
        return Ok(None);
    }
    let Some(slide) = Slide::<4>::from_state_for(Order::AddReadDrop, period, words) else {
        return Ok(None);
    };
    if row == 0 {
        next.copy_from_slice(state);
        return Ok(Some(f64::NAN));
    }
    let (words, tail) = next.split_at_mut(Slide::<4>::STATE);
    if row == first {
        // A physical gap ends the preceding run of adjacent prices.
        Slide::<4>::at(row).write_state(words);
        tail[0] = 0.0;
        return Ok(Some(f64::NAN));
    }
    let j = row - first - 1;
    let bar = |t| bar(first + t);
    let Some(mut slide) = slide.counting(Order::AddReadDrop, period, j, |t| {
        bar(t).into_iter().chain(bar(t + 1)).all(f64::is_finite)
    }) else {
        return Ok(None);
    };
    let mut y_peak = peak;
    let shift = anchor(j, slide.pos());
    let out = beta_row(&mut slide, &mut y_peak, bar, period, j, shift, workspace, resident)?;
    slide.write_state(words);
    tail[0] = y_peak;
    Ok(Some(out))
}

/// Shared cross-block anchor predicate for dense (`positions == None`) and
/// position-indexed (`positions == Some(...)`) sliding passes.
#[inline(always)]
fn block_anchor_at(
    origin: usize,
    period: usize,
    i: usize,
    positions: Option<&[usize]>,
    anchors: &mut Anchors,
) -> bool {
    match positions {
        Some(pos) => {
            if i == 0 {
                volas_numeric::exact::anchors_at(origin + pos[0], period)
            } else {
                (origin + pos[i - 1]) / period != (origin + pos[i]) / period
            }
        }
        None => anchors.step(),
    }
}
