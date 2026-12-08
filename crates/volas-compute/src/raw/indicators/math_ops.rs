use volas_numeric::exact::Csum;
use crate::pass::StateSink;
use crate::missing;

// ---------------------------------------------------------------------------
// Math operators — rolling reductions over a fixed window
// ---------------------------------------------------------------------------

/// Rolling sum over `period` (TA-Lib SUM), O(n) via a sliding total (TA-Lib's
/// order: add current, emit, drop trailing), exact ([`Csum`], re-summed whenever it
/// could not hold its sum) so each window's sum is its own however long the slide —
/// which is also why it does not depend on `_origin`, the frame's position every kernel
/// takes. Lookback `period-1`. Window-local: a non-finite row affects only the windows
/// holding it (see [`crate::guard`]).
pub fn sum(data: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    sum_pass(data, period, _origin, &mut ())
}

/// SUM batch pass with terminal-state publication.
pub fn sum_pass(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    sum_pass_with::<false>(data, period, origin, states)
}

/// Rolling sum of internal arithmetic terms that may carry leading warm-up NaNs:
/// skips the leading NaNs on the fast path while preserving generated infinities
/// on the window-local careful fallback, matching [`sum_internal_row`] bit for bit.
pub(crate) fn sum_internal(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    let n = data.len();
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if period == 0 || period > n.saturating_sub(start) {
        return vec![f64::NAN; n];
    }
    let first = start + period - 1;
    let mut out = crate::buf::OutBuf::warmup(n, first);
    let mut total = Csum::default();
    let mut finite = true;
    for &x in &data[start..first] {
        total.add(x);
    }
    for i in first..n {
        total.add(data[i]);
        if !total.is_exact() {
            finite &= total.value().is_finite();
            if finite {
                total = Csum::of(data[i + 1 - period..=i].iter().copied());
                finite &= total.is_exact();
            }
        }
        // SAFETY: `i < n`, the buffer's length.
        unsafe { out.set(i, total.value()) };
        total.sub(data[i + 1 - period]);
    }
    if finite && total.value().is_finite() {
        return out.finish();
    }
    sum_nonfinite::<true>(data, period, origin, &mut ())
}

/// SUM of internal arithmetic terms, preserving generated infinities, and whether
/// every window's sum is finite (as [`sum_source_pass_with_finiteness`]).
pub(crate) fn sum_internal_pass_with_finiteness(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    sum_pass_with_finiteness::<true>(data, period, origin, states)
}

fn sum_pass_with<const INTERNAL: bool>(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    sum_pass_with_finiteness::<INTERNAL>(data, period, origin, states).0
}

/// Reuse the existing fast sum's finite result without another input scan.
/// True proves the values it read were finite; false can also mean finite-input
/// overflow, so callers still inspect original inputs on their cold repair path.
pub(crate) fn sum_source_pass_with_finiteness(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    sum_pass_with_finiteness::<false>(data, period, origin, states)
}

fn capture_overflows<S: StateSink>(_: &S, origin: usize, rows: usize) -> bool {
    S::CAPTURE && origin.checked_add(rows).is_none()
}

fn sum_pass_with_finiteness<const INTERNAL: bool>(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    if capture_overflows(states, origin, data.len()) { return (states.output(data.len(), f64::NAN).unwrap_or_default(), true); }
    let (out, finite) = sum_with(data, period, origin, states);
    if finite {
        (out, true)
    } else {
        drop(out);
        (sum_nonfinite::<INTERNAL>(data, period, origin, states), false)
    }
}

#[cold]
#[inline(never)]
fn sum_nonfinite<const INTERNAL: bool>(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    match try_sum_nonfinite::<INTERNAL>(data, period, origin, states) {
        Ok(values) => values,
        Err(error) => {
            states.allocation_failed(error);
            Vec::new()
        }
    }
}

#[cold]
#[inline(never)]
fn try_sum_nonfinite<const INTERNAL: bool>(
    data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink,
) -> volas_core::Result<Vec<f64>> {
    states.restart();
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Ok(Vec::new()); };
    let mut bad = 0usize;
    let (mut nan_cnt, mut pos_inf, mut neg_inf) = (0usize, 0usize, 0usize);
    let mut total = Csum::default();
    let scratch = std::cell::OnceCell::<volas_numeric::SpillBudget>::new();
    let workspace = states.workspace();
    let mut amort: Option<volas_numeric::window::SlidingSumState<'_>> = None;
    let memory = |_| volas_core::VolasError::Memory("cannot reserve indicator sum recovery".into());
    let row = |j: usize| data[j];
    let track_bad = |x: f64, delta: isize, bad: &mut usize, nans: &mut usize, pi: &mut usize, ni: &mut usize| {
        *bad = bad.wrapping_add_signed(delta);
        if INTERNAL {
            if x.is_nan() {
                *nans = nans.wrapping_add_signed(delta);
            } else if x.is_sign_positive() {
                *pi = pi.wrapping_add_signed(delta);
            } else {
                *ni = ni.wrapping_add_signed(delta);
            }
        }
    };
    for (i, &x) in data[..period - 1].iter().enumerate() {
        if !crate::missing::is_missing(x) {
            total.add(x);
        } else {
            track_bad(x, 1, &mut bad, &mut nan_cnt, &mut pos_inf, &mut neg_inf);
        }
        states.record_sized(i, n, SUM_STATE, |out| crate::guard::Slide::append_components(out, [total], bad, origin + i + 1));
    }
    for (trailing, i) in ((period - 1)..n).enumerate() {
        let x = data[i];
        if !crate::missing::is_missing(x) {
            if amort.is_none() {
                total.add(x);
            }
        } else {
            track_bad(x, 1, &mut bad, &mut nan_cnt, &mut pos_inf, &mut neg_inf);
        }
        if let Some(a) = &mut amort {
            let live = crate::pass::output_resident(states, &out);
            let limit = crate::window::scratch::sum_recovery_limit(n.min(period), workspace.as_ref(), live)?;
            scratch.get().expect("sliding sum workspace").set_limit(limit).map_err(memory)?;
            a.try_step(i, period, n, &row).map_err(memory)?;
        } else if !total.is_exact() {
            // Try one exact re-sum; if the window sum itself overflows or needs
            // >2 words, switch to amortized O(n) recovery (never rescan per row).
            if scratch.get().is_none() {
                let live = crate::pass::output_resident(states, &out);
                let budget = crate::window::scratch::sum_recovery_budget(data, period, workspace.as_ref(), live)?;
                let _ = scratch.set(budget);
            }
            let live = crate::pass::output_resident(states, &out);
            let limit = crate::window::scratch::sum_recovery_limit(n.min(period), workspace.as_ref(), live)?;
            scratch.get().expect("sum workspace").set_limit(limit).map_err(memory)?;
            let budget = scratch.get();
            total = Csum::try_of(
                data[i + 1 - period..=i].iter().copied().filter(|&v| !crate::missing::is_missing(v)), budget,
            ).map_err(memory)?;
            if !total.is_exact() {
                let mut a = volas_numeric::window::SlidingSumState::with_budget(budget);
                a.try_step(i, period, n, &row).map_err(memory)?;
                amort = Some(a);
            }
        }
        out[i] = if bad == 0 {
            match &amort {
                Some(a) => a.try_sum_value().map_err(memory)?,
                None => total.value(),
            }
        } else if INTERNAL {
            if nan_cnt > 0 || (pos_inf > 0 && neg_inf > 0) {
                f64::NAN
            } else if pos_inf > 0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NAN
        };
        let old = data[trailing];
        if !crate::missing::is_missing(old) {
            if amort.is_none() {
                total.sub(old);
            }
        } else {
            track_bad(old, -1, &mut bad, &mut nan_cnt, &mut pos_inf, &mut neg_inf);
        }
        if states.next_end(i + 1, n) == i + 1 {
            let sum = amort.as_ref().map_or(Ok(total), |a| a.try_csum_state_without(old)).map_err(memory)?;
            let spill_owned = scratch.get().map_or(0, volas_numeric::SpillBudget::live_bytes);
            states.with_resident(spill_owned, |states| {
                states.record_sized(i, n, SUM_STATE, |out| {
                    crate::guard::Slide::append_components(out, [sum], bad, origin + i + 1);
                });
            });
        }
    }
    Ok(out)
}

/// The sliding sum under a row guard; also returns whether the total stayed finite.
fn sum_with(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return (Vec::new(), true); };
    if period == 0 || period > n {
        return (out, true);
    }
    let mut finite = true;
    let mut total = Csum::default();
    for (i, &x) in data[..period - 1].iter().enumerate() {
        total.add(x);
        states.record_sized(i, n, SUM_STATE, |out| crate::guard::Slide::append_components(out, [total], 0, origin + i + 1));
    }
    let mut trailing = 0;
    #[allow(clippy::explicit_counter_loop)] // numeric kernel: explicit counter kept for hot-path codegen stability
    for i in (period - 1)..n {
        let x = data[i];
        total.add(x);
        if !total.is_exact() {
            // Any re-anchor that can spill belongs to the fallible pass.
            finite = false;
            break;
        }
        out[i] = total.value();
        total.sub(data[trailing]);
        states.record_sized(i, n, SUM_STATE, |out| crate::guard::Slide::append_components(out, [total], 0, origin + i + 1));
        trailing += 1;
    }
    (out, finite && total.value().is_finite())
}

/// A resumed position row: the tracker's absolute position `at`, or NaN while the
/// window `data[trailing..=today]` holds a missing value (the finite-window rule, as
/// [`missing::blank_windows`] applies it to the full computation).
#[inline]
fn position(data: &[f64], trailing: usize, today: usize, at: usize) -> f64 {
    if missing::holds_missing(&data[trailing..=today]) { f64::NAN } else { at as f64 }
}

/// The extreme an index tracker carries into the row at absolute position `next`:
/// `state = [index, value]`, the index a count before `next` (the tracker has only seen
/// rows before it). `None` for words of any other shape: they are a caller's, checked
/// before a row is read by them.
fn carried_extreme(state: &[f64], next: usize) -> Option<(usize, f64)> {
    let &[index, value] = state else { return None };
    if !value.is_finite() {
        return None;
    }
    Some((crate::guard::decode_state_count(index).filter(|&index| index < next)?, value))
}

fn scan_finite_extreme<const MAX: bool>(window: &[f64]) -> (usize, f64) {
    let mut found: Option<(usize, f64)> = None;
    for (off, &val) in window.iter().enumerate() {
        if missing::is_missing(val) {
            continue;
        }
        let takes = match found {
            None => true,
            Some((_, cur)) => if MAX { val >= cur } else { val <= cur },
        };
        if takes {
            found = Some((off, val));
        }
    }
    // An all-missing window leaves `(0, 0.0)` at `trailing`, which expires on the very next row.
    found.unwrap_or((0, 0.0))
}

/// Absolute index (as a float) of the highest value in each trailing `period`-bar
/// window (TA-Lib MAXINDEX). A tie reports the latest of the equal highs — when the
/// running max is rebuilt after the old one leaves as when a fresh bar matches it — so a
/// value is a function of its window alone (TA-Lib's tracker reports the earliest on a
/// rebuild, which makes the position depend on when the last rebuild happened; a
/// documented divergence). Row 0 is at
/// absolute position `origin` (the frame's), so the positions are the series' own —
/// the same on a slice or a bounded frame as in the full history. A window holding a
/// missing value is NaN. Lookback `period-1`.
pub fn maxindex(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    maxindex_with(data, period, origin, false)
}

/// `maxindex` with a trusted all-finite input fact.
pub fn maxindex_with(data: &[f64], period: usize, origin: usize, complete: bool) -> Vec<f64> {
    index_extrema_pass::<true, ()>(data, period, origin, complete, &mut ())
}

/// Absolute index (as a float) of the lowest value in each trailing `period`-bar
/// window (TA-Lib MININDEX). Mirror of [`maxindex`] (a tie reports the latest of the
/// equal lows). Row 0 is at absolute position `origin`. A window holding a
/// missing value is NaN. Lookback `period-1`.
pub fn minindex(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    minindex_with(data, period, origin, false)
}

/// `minindex` with a trusted all-finite input fact.
pub fn minindex_with(data: &[f64], period: usize, origin: usize, complete: bool) -> Vec<f64> {
    index_extrema_pass::<false, ()>(data, period, origin, complete, &mut ())
}

/// Write each arg-extremum once. An incoming value that beats the previous
/// extreme also beats every retained value, even if that extreme has expired.
/// The caller requests state publication only for a proven complete input.
#[doc(hidden)]
pub fn index_extrema_pass<const MAX: bool, S: crate::pass::StateSink>(
    data: &[f64], period: usize, origin: usize, complete: bool, states: &mut S,
) -> Vec<f64> {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n.saturating_sub(1)).is_none() {
        return vec![f64::NAN; n];
    }
    let takes = |candidate, extreme| if MAX { candidate >= extreme } else { candidate <= extreme };
    let mut out = crate::buf::build_f64(n, |out| {
        let (warmup, positions) = out.split_at_mut(period - 1);
        for slot in warmup {
            slot.write(f64::NAN);
        }
        let (mut at, mut extreme) = scan_extreme::<MAX>(&data[..period]);
        positions[0].write((origin + at) as f64);
        if complete {
            states.record(period - 1, n, |out| out.extend_from_slice(&[(origin + at) as f64, extreme]));
        }
        for (offset, (slot, &value)) in positions[1..].iter_mut().zip(&data[period..]).enumerate() {
            let trailing = offset + 1;
            let today = offset + period;
            if takes(value, extreme) {
                (at, extreme) = (today, value);
            } else if at < trailing {
                let (found, value) = scan_extreme::<MAX>(&data[trailing..=today]);
                (at, extreme) = (trailing + found, value);
            }
            let position = (origin + at) as f64;
            slot.write(position);
            if complete {
                states.record(today, n, |out| out.extend_from_slice(&[position, extreme]));
            }
        }
    });
    if !complete { missing::blank_windows(&mut out, data, period); }
    out
}

#[inline(always)]
fn scan_extreme<const MAX: bool>(window: &[f64]) -> (usize, f64) {
    let takes = |candidate, extreme| if MAX { candidate >= extreme } else { candidate <= extreme };
    // Track interleaved bars independently to shorten the comparison chain.
    // Within and between the groups the later bar wins a tie.
    let mut even = (0, window[0]);
    let mut odd = even;
    let (pairs, last) = window[1..].as_chunks::<2>();
    for (i, &[a, b]) in pairs.iter().enumerate() {
        if takes(a, odd.1) {
            odd = (2 * i + 1, a);
        }
        if takes(b, even.1) {
            even = (2 * i + 2, b);
        }
    }
    if let &[value] = last {
        if takes(value, odd.1) {
            odd = (window.len() - 1, value);
        }
    }
    let (newer, older) = if even.0 > odd.0 { (even, odd) } else { (odd, even) };
    if takes(newer.1, older.1) { newer } else { older }
}

// --- index-family state-carry (additive; the full-recompute fallback stays correct) ---
//
// MAXINDEX / MININDEX are finite-memory (a windowed arg-extreme) but emit ABSOLUTE row
// positions, so the value-probe fast-path declines them (a head-dropping slice rebases
// the window but the cached indices stay original-absolute). Two pieces continue them
// bit-exactly in O(new rows):
//   * a carried `state = [extreme_idx_abs, extreme_value]` — the incremental tracker's
//     running extreme as of the last valid row (the window's latest arg-extreme), which
//     saves the resume a rescan of the window.
//   * the frame's `origin` (the absolute position of its row 0 — `DataFrame::origin`),
//     so emitted positions are ABSOLUTE on every path: a frame position `p` is series
//     position `p + origin`. The stored `*_idx_abs` is absolute too, hence stable across a
//     slice (a slice carries the state verbatim; its origin moves with its rows).
// `from < period - 1` (the tracker never reached a full window before `from`) returns
// `None` and falls back; a carried slice always keeps `>= lookback` rows so `from >=
// period - 1` holds and the resume is taken.

/// Final MAXINDEX tracker state `[hi_idx_abs, hi_value]` after a full [`maxindex`]
/// compute, or `None` if it never warms up (`period == 0 || period > n`). Reproduces the
/// incremental tracker exactly (the latest of equal highs); `hi_idx_abs` is the absolute position (`origin` + the position in `data`).
pub fn maxindex_final_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    let n = data.len();
    origin.checked_add(n.saturating_sub(1)).filter(|&last| last <= crate::guard::EXACT_POS_LIMIT)?;
    if period == 0 || period > n {
        return None;
    }
    if let Some(state) = finite_extreme_state::<true>(data, period, origin) {
        return Some(state);
    }
    let mut hi_idx = 0usize;
    let mut hi = 0.0;
    let mut first = true;
    let mut trailing = 0usize;
    #[allow(clippy::explicit_counter_loop)] // numeric kernel: explicit counter kept for hot-path codegen stability
    for today in (period - 1)..n {
        let tmp = data[today];
        if first || hi_idx < trailing {
            let (off, val) = scan_finite_extreme::<true>(&data[trailing..=today]);
            hi_idx = trailing + off;
            hi = val;
            first = false;
        } else if !missing::is_missing(tmp) && tmp >= hi {
            hi_idx = today;
            hi = tmp;
        }
        trailing += 1;
    }
    Some(vec![(hi_idx + origin) as f64, hi])
}

/// Resume [`maxindex`] from `state = [hi_idx_abs, hi_value]` over rows `[from, n)`,
/// emitting ABSOLUTE positions (`sub_pos + origin`) and returning the updated state.
/// `None` at `from < period - 1` (the tracker is not yet warm), or for a state of
/// another shape or an index that is no position before row `from`. Continues the SAME
/// incremental tracker — bit-identical to a fresh full [`maxindex`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn maxindex_resume(
    data: &[f64],
    period: usize,
    from: usize,
    origin: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let n = data.len();
    if period == 0 || from < period - 1 || from > n {
        return None;
    }
    // The carried extreme index is original-absolute; map it to this frame's coordinates.
    // One before the frame's row 0 has left every window here: it is rebuilt at once.
    origin.checked_add(n.saturating_sub(1)).filter(|&last| last <= crate::guard::EXACT_POS_LIMIT)?;
    let (index, mut hi) = carried_extreme(state, origin.checked_add(from)?)?;
    if from == n { return Some(state.to_vec()); }
    let carried = index.checked_sub(origin);
    let mut expired = carried.is_none();
    let mut hi_idx = carried.unwrap_or(0);
    out.reserve(n - from);
    for today in from..n {
        let trailing = today - (period - 1);
        let tmp = data[today];
        if expired || hi_idx < trailing {
            expired = false;
            let (off, val) = scan_finite_extreme::<true>(&data[trailing..=today]);
            hi_idx = trailing + off;
            hi = val;
        } else if !missing::is_missing(tmp) && tmp >= hi {
            hi_idx = today;
            hi = tmp;
        }
        out.push(position(data, trailing, today, hi_idx + origin));
    }
    Some(vec![(hi_idx + origin) as f64, hi])
}

/// Final MININDEX tracker state `[lo_idx_abs, lo_value]` after a full [`minindex`]
/// compute, or `None` if it never warms up. Mirror of [`maxindex_final_state`] (the latest
/// of equal lows).
pub fn minindex_final_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    let n = data.len();
    origin.checked_add(n.saturating_sub(1)).filter(|&last| last <= crate::guard::EXACT_POS_LIMIT)?;
    if period == 0 || period > n {
        return None;
    }
    if let Some(state) = finite_extreme_state::<false>(data, period, origin) {
        return Some(state);
    }
    let mut lo_idx = 0usize;
    let mut lo = 0.0;
    let mut first = true;
    let mut trailing = 0usize;
    #[allow(clippy::explicit_counter_loop)] // numeric kernel: explicit counter kept for hot-path codegen stability
    for today in (period - 1)..n {
        let tmp = data[today];
        if first || lo_idx < trailing {
            let (off, val) = scan_finite_extreme::<false>(&data[trailing..=today]);
            lo_idx = trailing + off;
            lo = val;
            first = false;
        } else if !missing::is_missing(tmp) && tmp <= lo {
            lo_idx = today;
            lo = tmp;
        }
        trailing += 1;
    }
    Some(vec![(lo_idx + origin) as f64, lo])
}

/// In a complete final window the latest extremum is independent of expired rows.
fn finite_extreme_state<const MAX: bool>(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    let start = data.len() - period;
    let window = &data[start..];
    if missing::holds_missing(window) {
        return None;
    }
    let (index, value) = scan_extreme::<MAX>(window);
    Some(vec![(origin + start + index) as f64, value])
}

/// Resume [`minindex`] from `state = [lo_idx_abs, lo_value]` over rows `[from, n)`,
/// emitting ABSOLUTE positions. Mirror of [`maxindex_resume`].
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn minindex_resume(
    data: &[f64],
    period: usize,
    from: usize,
    origin: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let n = data.len();
    if period == 0 || from < period - 1 || from > n {
        return None;
    }
    origin.checked_add(n.saturating_sub(1)).filter(|&last| last <= crate::guard::EXACT_POS_LIMIT)?;
    let (index, mut lo) = carried_extreme(state, origin.checked_add(from)?)?;
    if from == n { return Some(state.to_vec()); }
    let carried = index.checked_sub(origin);
    let mut expired = carried.is_none();
    let mut lo_idx = carried.unwrap_or(0);
    out.reserve(n - from);
    for today in from..n {
        let trailing = today - (period - 1);
        let tmp = data[today];
        if expired || lo_idx < trailing {
            expired = false;
            let (off, val) = scan_finite_extreme::<false>(&data[trailing..=today]);
            lo_idx = trailing + off;
            lo = val;
        } else if !missing::is_missing(tmp) && tmp <= lo {
            lo_idx = today;
            lo = tmp;
        }
        out.push(position(data, trailing, today, lo_idx + origin));
    }
    Some(vec![(lo_idx + origin) as f64, lo])
}


/// The length of [`sum`]'s resumable state: the [`Slide`](crate::guard::Slide) of the
/// total.
pub(crate) const SUM_STATE: usize = crate::guard::Slide::<1>::STATE;

/// Step of the internal-term SUM, with its unchanged slide state.
pub(crate) fn sum_internal_row(period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    try_sum_row_in::<true>(period, row, term, state, next, None, 0).ok().flatten()
}

pub(super) fn try_sum_row_in<const INTERNAL: bool>(
    period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    let scratch = std::cell::OnceCell::new();
    try_sum_row_with_terms::<INTERNAL>(period, row, |j| Ok(term(j)), state, next, || {
        crate::window::scratch::lazy_sum_recovery(&scratch, period, workspace, resident)
    })
}

/// A sum step whose producing term and exact re-sum can share one spill ledger.
pub(super) fn try_sum_row_with_terms<'a, const INTERNAL: bool>(
    period: usize, row: usize, term: impl Fn(usize) -> volas_core::Result<f64>,
    state: &[f64], next: &mut [f64],
    budget: impl Fn() -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<Option<f64>> {
    use crate::guard::{Order, Slide, Window};
    if period == 0 || row == usize::MAX || next.len() != SUM_STATE {
        return Ok(None);
    }
    let Some(slide) = Slide::<1>::from_state(state) else { return Ok(None); };
    // Validate both sides of the slide before any fallible recovery. A later
    // memory error must not change whether the outgoing row was present.
    let entering = term(row)?;
    let leaving = (row + 1).checked_sub(period).filter(|&j| j < row).map(&term).transpose()?;
    let sample = |j| if j == row { entering } else { leaving.expect("outgoing row") };
    let present = |value| !crate::missing::is_missing(value);
    let Some(mut slide) = slide.counting(Order::AddReadDrop, period, row, |j| present(sample(j))) else { return Ok(None); };
    let failed = std::cell::RefCell::new(None);
    let recover_term = |j| {
        if failed.borrow().is_some() {
            return f64::NAN;
        }
        term(j).unwrap_or_else(|error| {
            *failed.borrow_mut() = Some(error);
            f64::NAN
        })
    };
    let retained = std::cell::Cell::new(None);
    let value = match slide.row_with_recovery(Order::AddReadDrop, period, row, |j| {
        let x = sample(j);
        ([x], present(x))
    }, |rows| {
        let result = budget().and_then(|budget| {
            let memory = |_| volas_core::VolasError::Memory("cannot reserve indicator sum recovery".into());
            let first = *rows.start();
            let sum = Csum::try_of(rows.map(&recover_term).filter(|&x| present(x)), Some(budget)).map_err(memory)?;
            if !sum.is_exact() {
                // A rounded, inexact full sum cannot drop an outgoing term.
                // Capture the retained window from its original terms instead.
                retained.set(Some(Csum::try_of(
                    (first + 1..=row).map(&recover_term).filter(|&x| present(x)), Some(budget),
                ).map_err(memory)?));
            }
            Ok(sum)
        });
        match result {
            Ok(sum) => [sum],
            Err(error) => {
                failed.borrow_mut().get_or_insert(error);
                [Csum::default()]
            }
        }
    }) {
        Window::Partial => f64::NAN,
        Window::Sums([total]) => total.value(),
        Window::Bad if INTERNAL => crate::guard::own_sums(row + 1 - period..=row, |j| [recover_term(j)])[0],
        Window::Bad => f64::NAN,
    };
    if let Some(error) = failed.into_inner() {
        return Err(error);
    }
    slide.write_state(next);
    if let Some(sum) = retained.get() {
        next[..Csum::STATE].copy_from_slice(&sum.state());
    }
    Ok(Some(value))
}

/// [`sum`]'s state after the rows of `data` (row 0 at absolute position `origin`).
pub fn sum_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 || !crate::guard::origin_in_range(origin, data.len()) { return None; }
    let init = crate::guard::Slide::<1>::initial(origin);
    crate::guard::state_after(init, data.len(), |row, prev, next| {
        sum_step(data, period, row, prev, next)
    })
}

/// One row of [`sum`] at `row`, from `state` into `next`.
pub fn sum_step(data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    sum_step_in(data, period, row, state, next, None, 0).ok().flatten()
}

pub(crate) fn sum_step_in(
    data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    if row >= data.len() {
        return Ok(None);
    }
    try_sum_row_in::<false>(period, row, |j| data[j], state, next, workspace, resident)
}

/// One extremum-position tracker step, preserving the full tracker's tie and missing
/// window rules. The state is the absolute index and value of the retained extreme.
/// An invalid row leaves `next` untouched and returns `None`.
pub fn index_resume_one(data: &[f64], period: usize, row: usize, origin: usize, max: bool, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= data.len() || period == 0 || row < period - 1 || next.len() != 2 { return None; }
    origin.checked_add(row).filter(|&pos| pos <= crate::guard::EXACT_POS_LIMIT)?;
    let trailing = row - (period - 1);
    let (mut index, mut value) = carried_extreme(state, origin.checked_add(row)?)?;
    let better = |a: f64, b: f64| if max { a >= b } else { a <= b };
    if index < origin + trailing {
        let (off, val) = if max {
            scan_finite_extreme::<true>(&data[trailing..=row])
        } else {
            scan_finite_extreme::<false>(&data[trailing..=row])
        };
        index = origin + trailing + off;
        value = val;
    } else if !missing::is_missing(data[row]) && better(data[row], value) {
        value = data[row];
        index = origin + row;
    }
    next.copy_from_slice(&[index as f64, value]);
    Some(position(data, trailing, row, index))
}

#[doc(hidden)]
pub fn sum_state_admits(period: usize, state: &[f64]) -> bool {
    crate::guard::Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, period, state).is_some()
}
#[doc(hidden)]
pub fn index_state_admits(state: &[f64]) -> bool {
    matches!(*state, [index, value] if crate::guard::decode_state_count(index).is_some() && value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    /// MAXINDEX/MININDEX resume (origin 0), fed the carried tracker state of a full
    /// compute over the head, reproduces the tail of a full compute over the whole
    /// input — bit-for-bit. Long resume spans over an oscillating series fire both the
    /// window-rebuild arm (the tracked extreme leaves the window) and the new-extreme
    /// `>=`/`<=` arm.
    #[test]
    fn index_resume_is_bit_identical_to_full() {
        let data = series(120);
        let period = 30usize;
        let max_full = maxindex(&data, period, 0);
        let min_full = minindex(&data, period, 0);
        // `from >= period` so the head `data[..from]` is long enough to seed a state
        // (a head of exactly `period - 1` rows never fills a window — see the guard test).
        for &from in &[period, period + 1, 40, 60, 119] {
            let st = maxindex_final_state(&data[..from], period, 0).unwrap();
            let mut tail = Vec::new();
            let _ = maxindex_resume(&data, period, from, 0, &st, &mut tail).unwrap();
            assert_bits(&tail, &max_full[from..], "maxindex");

            let st = minindex_final_state(&data[..from], period, 0).unwrap();
            let mut tail = Vec::new();
            let _ = minindex_resume(&data, period, from, 0, &st, &mut tail).unwrap();
            assert_bits(&tail, &min_full[from..], "minindex");
        }
    }

    /// With a non-zero `origin` (a head-dropped slice), the resume still emits
    /// ORIGINAL-frame absolute positions: continue a slice that drops the first `cut`
    /// rows and compare to the full-frame `maxindex` absolute indices.
    #[test]
    fn index_resume_emits_absolute_positions_with_origin() {
        let data = series(120);
        let period = 30usize;
        let cut = 20usize; // drop the head; this sub-frame's row 0 == original row `cut`
        let sub = &data[cut..];
        let max_full = maxindex(&data, period, 0); // original-absolute ground truth
        let min_full = minindex(&data, period, 0);

        // The carried state is original-absolute (computed over the original head), and
        // `origin == cut` rebases the sub-frame window while keeping emitted positions
        // original-absolute.
        let from_sub = 40usize; // a sub-frame row well past warm-up
        let head_orig = &data[..cut + from_sub];

        let st = maxindex_final_state(head_orig, period, 0).unwrap();
        let mut tail = Vec::new();
        let end = maxindex_resume(sub, period, from_sub, cut, &st, &mut tail).unwrap();
        assert_bits(&tail, &max_full[cut + from_sub..], "maxindex origin");
        assert_eq!(end[0], *max_full.last().unwrap(), "maxindex end pos");

        let st = minindex_final_state(head_orig, period, 0).unwrap();
        let mut tail = Vec::new();
        let end = minindex_resume(sub, period, from_sub, cut, &st, &mut tail).unwrap();
        assert_bits(&tail, &min_full[cut + from_sub..], "minindex origin");
        assert_eq!(end[0], *min_full.last().unwrap(), "minindex end pos");
    }

    /// Warm-up guards: `*_final_state` declines when the period never fills a window
    /// (`period > n`), and `*_resume` declines below the tracker's warm-up
    /// (`from < period - 1`).
    #[test]
    fn index_guards_decline() {
        let data = series(120);
        // period > n -> no full window ever forms.
        assert!(maxindex_final_state(&data, 200, 0).is_none()); // math_ops.rs:136
        assert!(minindex_final_state(&data, 200, 0).is_none()); // math_ops.rs:215
                                                             // from < period - 1 -> tracker not yet warm.
        let st = maxindex_final_state(&data, 10, 0).unwrap();
        assert!(maxindex_resume(&data, 10, 5, 0, &st, &mut Vec::new()).is_none()); // math_ops.rs:179
        let st = minindex_final_state(&data, 10, 0).unwrap();
        assert!(minindex_resume(&data, 10, 5, 0, &st, &mut Vec::new()).is_none()); // math_ops.rs:256
    }

    #[test]
    fn sum_internal_skips_leading_nans_and_resums_inexact_windows() {
        // Leading warm-up NaN followed by a three-scale cancellation window
        // (1e35, 1e20, 1.3) whose running Csum loses exactness and re-sums inside
        // the fast loop, plus a non-finite window that falls back to sum_nonfinite.
        let clean = [f64::NAN, 1e35, 1e20, 1.3, -1e35, 2.0];
        let got = sum_internal(&clean, 3, 0);
        assert!(got[..3].iter().all(|x| x.is_nan()));
        assert_eq!(got[3], 1e35 + 1e20 + 1.3);
        assert_eq!(got[4], 1e20 + 1.3 - 1e35);
        assert_eq!(got[5], 3.3 - 1e35);
        // Three scales entering and leaving a 2-row window: exact re-sum recovers
        // exactness once the spike leaves without leaving the fast loop.
        let spike = [f64::NAN, 1e35, 1e20, 1.3, 2.5];
        let got_spike = sum_internal(&spike, 2, 0);
        assert!(got_spike[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_spike[2], 1e35 + 1e20);
        assert_eq!(got_spike[3], 1e20 + 1.3);
        assert_eq!(got_spike[4], 3.8);
        assert!(sum_internal(&clean, 0, 0).iter().all(|x| x.is_nan()));
        assert!(sum_internal(&clean, 6, 0).iter().all(|x| x.is_nan()));
        let with_inf = [f64::NAN, 1.0, f64::INFINITY, 2.0, 3.0];
        let got_inf = sum_internal(&with_inf, 2, 0);
        assert!(got_inf[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_inf[2], f64::INFINITY);
        assert_eq!(got_inf[3], f64::INFINITY);
        assert_eq!(got_inf[4], 5.0);
    }
}
