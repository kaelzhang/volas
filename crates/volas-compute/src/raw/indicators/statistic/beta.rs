//! Rolling slope of adjacent-price returns.

use crate::accum::{Anchors, Csum, anchors_at, deviation, shift_row};
use crate::guard::{Order, Slide, Window, state_after};
use std::cell::Cell;
use volas_core::float::{Wide, exact_centered_cross_words};

/// Rolling beta of `x` against `y` over `period` (TA-Lib BETA): the slope
/// `Σ(rx−r̄x)(ry−r̄y) / Σ(rx−r̄x)²` of the two series' one-bar **returns**
/// `(p[i]−p[i-1])/p[i-1]` (a zero prior price gives a 0 return), from exact sums of the
/// returns shifted by the window's anchor-row returns ([`crate::accum`]'s second
/// moments). A window whose `x` returns are constant (zero variance, tested exactly)
/// gives 0 — TA-Lib's result, reached there through an absolute `1e-14` threshold
/// instead. Row 0 is at absolute position `origin` (return `j`, of bar `j + 1`, at
/// `origin + j`). First value at index `period` (lookback = period).
pub fn beta(x: &[f64], y: &[f64], period: usize, origin: usize) -> Vec<f64> {
    beta_pass(x, y, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn beta_pass<S: crate::pass::StateSink>(x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let Some(n) = (x.len() == y.len()).then_some(x.len()) else { return Vec::new() };
    if period == 0 || period >= n || origin.checked_add(n - 1).is_none() {
        return vec![f64::NAN; n];
    }
    let mut pass = BetaPass {
        sums: [Csum::default(); 4],
        y_peak: 0.0,
        anchors: Anchors::from(origin, period),
        shift: beta_returns::<false>(x, y, 0),
        prev: (x[0], y[0]),
        next_slot: 0,
    };
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let mut ring = vec![(0.0, 0.0); period];
    states.record(0, n, |out| pass.append_state(out, origin));
    let mut from = 0;
    while from < n - 1 {
        let end = states.next_end(from + 2, n) - 1;
        if !beta_span(&mut pass, from, &x[from + 1..=end], &y[from + 1..=end], &mut ring, &mut out) {
            return beta_careful(x, y, period, origin, states);
        }
        states.record(end, n, |out| pass.append_state(out, origin + end));
        from = end;
    }
    // Retiring the final return can overflow the state after a valid reading.
    if pass.sums.iter().all(|a| a.value().is_finite()) {
        return out.finish();
    }
    beta_careful(x, y, period, origin, states)
}

/// The numerical state between two publication boundaries of a batch pass.
#[derive(Clone, Copy)]
struct BetaPass {
    sums: [Csum; 4],
    y_peak: f64,
    anchors: Anchors,
    shift: (f64, f64),
    prev: (f64, f64),
    next_slot: usize,
}

impl BetaPass {
    fn append_state(&self, out: &mut Vec<f64>, pos: usize) {
        Slide::append_components(out, self.sums, 0, pos);
        out.push(self.y_peak);
    }
}

volas_core::fma_dispatch! {
/// One numerical loop for both capturing and value-only passes. Add, read,
/// then retire the stored return that the next window loses.
#[inline(never)]
fn beta_span(pass: &mut BetaPass, from: usize, x: &[f64], y: &[f64], ring: &mut [(f64, f64)], out: &mut crate::buf::OutBuf) -> bool {
    let BetaPass { mut sums, mut y_peak, mut anchors, mut shift, mut prev, mut next_slot } = *pass;
    let period = ring.len();
    let p = period as f64;
    for (offset, (&xp, &yp)) in x.iter().zip(y).enumerate() {
        let j = from + offset;
        let r = (beta_return::<false>([prev.0, xp]), beta_return::<false>([prev.1, yp]));
        prev = (xp, yp);
        ring[next_slot] = r;
        next_slot += 1;
        if next_slot == period {
            next_slot = 0;
        }
        let anchor = anchors.tick();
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
            (sums, y_peak) = beta_rebuild(&ring[..used], start, shift, if anchor { 0.0 } else { y_peak });
            if !sums.iter().all(Csum::is_exact) {
                return false;
            }
        }
        if !full {
            continue;
        }
        let Some(value) = beta_of_sums(&sums, shift, p, y_peak) else {
            return false;
        };
        // SAFETY: the caller's input span starts at row `from + 1` and ends inside out.
        unsafe { out.set(j + 1, value) };
        for (sum, term) in sums.iter_mut().zip(beta_terms(ring[next_slot], shift).0) {
            sum.sub(term);
        }
    }
    *pass = BetaPass { sums, y_peak, anchors, shift, prev, next_slot };
    true
}
}

#[cold]
#[inline(never)]
fn beta_rebuild(ring: &[(f64, f64)], start: usize, k: (f64, f64), y_peak: f64) -> ([Csum; 4], f64) {
    let (head, tail) = ring.split_at(start);
    let peak = Cell::new(y_peak);
    let sums = Csum::of_rows(tail.iter().chain(head).map(|&r| {
        let (terms, square) = beta_terms(r, k);
        peak.set(peak.get().max(square));
        terms
    }));
    (sums, peak.get())
}

#[cold]
#[inline(never)]
fn beta_careful(x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = x.len();
    let n_ret = n - 1;
    let p = period as f64;
    states.restart();
    let mut out = crate::buf::OutBuf::warmup(n, period);
    let mut shifted = crate::range::amortized::AmortizedShiftedSums::<4>::default();
    let mut y_peak = 0.0_f64;
    let mut bad = 0usize;
    let mut anchors = Anchors::from(origin, period);
    let mut k = beta_returns::<true>(x, y, 0);
    let mut peak_win = crate::range::amortized::pair::PeakWindow::default();
    let mut amort = crate::range::amortized::AmortizedBeta::default();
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
    states.record(0, n, |buf| {
        Slide::append_components(buf, shifted.state_sums(), bad, origin);
        buf.push(y_peak);
    });
    for j in 0..n_ret {
        let anchor = anchors.tick();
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
            if !anchor {
                peak_win.advance(j, period, sq);
            }
            Some(terms)
        } else {
            bad += 1;
            if !anchor {
                peak_win.advance(j, period, 0.0);
            }
            None
        };
        let full = j + 1 >= period;
        let start = (j + 1).saturating_sub(period);
        let peak_cell = Cell::new(y_peak);
        let cur_sums = shifted.step(anchor, full, start..=j, None, entering, |t| {
            let (t_terms, t_sq) = beta_terms(beta_returns::<true>(x, y, t), k);
            if anchor {
                peak_cell.set(peak_cell.get().max(t_sq));
            }
            complete(x, y, t).then_some(t_terms)
        });
        if anchor {
            y_peak = peak_cell.get();
            peak_win.rebuild(start, j, |t| {
                let (_, b, ok_t) = plain_ret(t);
                if ok_t {
                    let dy = b - k.1;
                    dy * dy
                } else {
                    0.0
                }
            });
        }
        if full {
            let v = if bad != 0 {
                f64::NAN
            } else if let Some(sums) = cur_sums {
                beta_of_sums(&sums, k, p, y_peak)
                    .or_else(|| beta_of_sums(&sums, k, p, peak_win.peak()))
                    .unwrap_or_else(|| amort.step(j, period, n_ret, &plain_ret, &wide_ret))
            } else {
                amort.step(j, period, n_ret, &plain_ret, &wide_ret)
            };
            // SAFETY: `j < n - 1`, so `j + 1 < n`, the buffer's length.
            unsafe { out.set(j + 1, v) };
            let old = j + 1 - period;
            if complete(x, y, old) {
                shifted.retire(beta_terms(beta_returns::<true>(x, y, old), k).0);
            } else {
                bad -= 1;
            }
        }
        states.record(j + 1, n, |buf| {
            Slide::append_components(buf, shifted.state_sums(), bad, origin + j + 1);
            buf.push(y_peak);
        });
    }
    out.finish()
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
    let change = current - prev;
    if RECOVER && change.is_infinite() {
        return crate::range::widened([current, prev], 0, |[c, p]| (c - p) / p);
    }
    change / prev
}

#[cold]
#[inline(never)]
fn zero_base_return(current: f64) -> f64 {
    crate::missing::term(&[current], 0.0)
}

/// The returns `(rx, ry)` of return `j` (bar `j + 1`).
#[inline(always)]
fn beta_returns<const RECOVER: bool>(x: &[f64], y: &[f64], j: usize) -> (f64, f64) {
    (beta_return::<RECOVER>([x[j], x[j + 1]]), beta_return::<RECOVER>([y[j], y[j + 1]]))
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
    if crate::range::trusted(cxx) && cxy * cxy > bound_squared && cxy.is_finite() {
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
fn beta_settle(s: &[Csum; 4], k: (f64, f64), x: &[f64], y: &[f64], j: usize, period: usize) -> f64 {
    let peak = beta_y_peak(y, k.1, j, period);
    beta_of_sums(s, k, period as f64, peak).unwrap_or_else(|| beta_recover(x, y, j, period))
}

#[cold]
#[inline(never)]
fn beta_y_peak(y: &[f64], ky: f64, j: usize, period: usize) -> f64 {
    #[cfg(test)]
    crate::range::work::count_work((j + 1).min(period));
    ((j + 1).saturating_sub(period)..=j).fold(0.0_f64, |max, i| {
        let dy = beta_return::<true>([y[i], y[i + 1]]) - ky;
        max.max(dy * dy)
    })
}

/// Keep the usual rounded returns that fit in f64. Widen the subtraction and
/// division from the original finite prices wherever the quotient does not fit.
fn wide_return(prices @ [prev, current]: [f64; 2]) -> [Wide; 4] {
    let value = beta_return::<true>(prices);
    let zero = Wide::of(0.0);
    if value.is_finite() {
        [Wide::of(value), zero, zero, zero]
    } else {
        // Keep the quotient corrections and the fixed offset through cancellation.
        let [high, mid, low] = Wide::of(current).div_words(Wide::of(prev));
        [high, mid, low, Wide::of(-1.0)]
    }
}

#[cold]
#[inline(never)]
fn beta_recover(x: &[f64], y: &[f64], j: usize, period: usize) -> f64 {
    #[cfg(test)]
    crate::range::work::count_work(period);
    let rows = j + 1 - period..=j;
    let returns = |prices: &[f64], i: usize| wide_return([prices[i], prices[i + 1]]);
    let p = period as f64;
    let variance = exact_centered_cross_words(rows.clone().map(|i| {
        let value = returns(x, i);
        (value, value)
    }), p);
    let cross = exact_centered_cross_words(rows.map(|i| (returns(x, i), returns(y, i))), p);
    cross.divided_by_exact(variance).unwrap_or(0.0)
}

volas_core::fma_dispatch! {
/// One row of [`beta`] over return `j`, resumed from `slide` (add, read, drop).
fn beta_row(slide: &mut Slide<4>, y_peak: &mut f64, x: &[f64], y: &[f64], period: usize, j: usize) -> f64 {
    let pos = slide.pos();
    let k;
    let window;
    if anchors_at(pos, period) {
        k = beta_returns::<true>(x, y, j);
        (window, *y_peak) = beta_anchor_row(slide, x, y, period, j, k);
    } else {
        k = beta_returns::<true>(x, y, shift_row(j, pos, period));
        let (terms, square) = beta_terms(beta_returns::<true>(x, y, j), k);
        *y_peak = y_peak.max(square);
        let incoming = (terms, complete(x, y, j));
        window = slide.row_shifted(Order::AddReadDrop, period, j, |t| {
            if t == j { incoming } else {
                (beta_terms(beta_returns::<true>(x, y, t), k).0, complete(x, y, t))
            }
        });
    }
    match window {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums(s) => beta_of_sums(&s, k, period as f64, *y_peak)
            .unwrap_or_else(|| beta_settle(&s, k, x, y, j, period)),
    }
}
}

#[cold]
#[inline(never)]
fn beta_anchor_row(slide: &mut Slide<4>, x: &[f64], y: &[f64], period: usize, j: usize, k: (f64, f64)) -> (Window<4>, f64) {
    let peak = Cell::new(0.0_f64);
    let window = slide.row_shifted(Order::AddReadDrop, period, j, |t| {
        let (terms, square) = beta_terms(beta_returns::<true>(x, y, t), k);
        peak.set(peak.get().max(square));
        (terms, complete(x, y, t))
    });
    (window, peak.get())
}

const BETA_STATE: usize = Slide::<4>::STATE + 1;

/// [`beta`]'s state after the rows of `x` / `y`: the [`Slide`] of its exact sums,
/// followed by the largest squared y deviation observed under the current anchor.
pub fn beta_state(x: &[f64], y: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if x.len() != y.len() || period == 0 { return None; }
    let mut initial = Slide::<4>::initial(origin);
    initial.push(0.0);
    state_after(initial, x.len(), |row, prev, next| {
        beta_step(x, y, period, row, prev, next)
    })
}

/// Whether `state` has exactly the layout [`beta_state`] writes: the exact-sum
/// [`Slide`] words followed by a non-negative largest squared y deviation.
#[doc(hidden)]
pub fn beta_state_admits(state: &[f64]) -> bool {
    state.len() == BETA_STATE
        && state.split_last().is_some_and(|(&peak, words)| peak >= 0.0 && Slide::<4>::from_state(words).is_some())
}

/// One row of [`beta`] at `row`, from `state` into `next`.
pub fn beta_step(
    x: &[f64],
    y: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if x.len() != y.len() || period == 0 || row >= x.len() || next.len() != BETA_STATE || state.len() != next.len() {
        return None;
    }
    let (&peak, words) = state.split_last()?;
    if peak.is_nan() || peak < 0.0 {
        return None;
    }
    let slide = Slide::<4>::from_state(words)?;
    if row == 0 {
        next.copy_from_slice(state);
        return Some(f64::NAN);
    }
    let mut slide = slide.counting(Order::AddReadDrop, period, row - 1, |t| complete(x, y, t))?;
    let mut y_peak = peak;
    let out = beta_row(&mut slide, &mut y_peak, x, y, period, row - 1);
    let (words, tail) = next.split_at_mut(Slide::<4>::STATE);
    slide.write_state(words);
    tail[0] = y_peak;
    Some(out)
}
