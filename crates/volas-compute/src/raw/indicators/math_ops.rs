#[cfg(test)]
use crate::missing;
use volas_numeric::exact::Csum;
use crate::pass::StateSink;

// ---------------------------------------------------------------------------
// Math operators — rolling reductions over a fixed window
// ---------------------------------------------------------------------------

/// Rolling sum over `period` (TA-Lib SUM), O(n) via a sliding total (TA-Lib's
/// order: add current, emit, drop trailing), exact ([`Csum`], re-summed whenever it
/// could not hold its sum) so each window's sum is its own however long the slide —
/// which is also why it does not depend on `_origin`, the frame's position every kernel
/// takes. Lookback `period-1`. Window-local: a non-finite row affects only the windows
/// holding it (see [`crate::guard`]).
#[cfg(test)]
pub fn sum(data: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    sum_pass(data, period, _origin, &mut ())
}

/// A values-only sum that declines when its sliding total needs recovery.
pub(crate) fn sum_without_recovery(data: &[f64], period: usize, reserved: Vec<f64>) -> Option<Vec<f64>> {
    let n = data.len();
    let warm = if period == 0 { n } else { period - 1 };
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, warm);
    let exact = period == 0 || period > n || sum_slide(data, period, 0, &mut (), |row, value| {
        // SAFETY: sum_slide visits rows in [period - 1, data.len()).
        unsafe { out.set(row, value) };
    });
    exact.then(|| out.finish())
}

/// SUM batch pass with terminal-state publication.
#[cfg(test)]
pub fn sum_pass(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    sum_pass_with_finiteness(data, period, origin, states).0
}

/// Rolling sum of internal arithmetic terms that may carry leading warm-up NaNs:
/// skips the leading NaNs on the fast path while preserving generated infinities
/// on the window-local careful fallback, matching [`sum_internal_row`] bit for bit.
pub(crate) fn sum_internal(
    data: &[f64], period: usize, origin: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, live: u128,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let reserved = match workspace {
        Some(workspace) => workspace.alloc_vec(n, live)?,
        None => volas_core::reserve_rows(n, "rolling sum output")?,
    };
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if period == 0 || period > n.saturating_sub(start) {
        return Ok(crate::buf::OutBuf::from_reserved(reserved, n, n).finish());
    }
    let first = start + period - 1;
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, first);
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
        return Ok(out.finish());
    }
    drop(out);
    crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(live)), |sink| {
        Ok(sum_nonfinite(data, period, origin, sink))
    })
}

fn capture_overflows<S: StateSink>(_: &S, origin: usize, rows: usize) -> bool {
    S::CAPTURE && origin.checked_add(rows).is_none()
}

/// A failed proof of finiteness can also mean finite-input overflow.
pub(crate) fn sum_pass_with_finiteness(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    if capture_overflows(states, origin, data.len()) { return (states.output(data.len(), f64::NAN).unwrap_or_default(), true); }
    let (out, finite) = sum_with(data, period, origin, states);
    if finite {
        (out, true)
    } else {
        drop(out);
        (sum_nonfinite(data, period, origin, states), false)
    }
}

#[cold]
#[inline(never)]
fn sum_nonfinite(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    match try_sum_nonfinite(data, period, origin, states) {
        Ok(values) => values,
        Err(error) => {
            states.allocation_failed(error);
            Vec::new()
        }
    }
}

#[cold]
#[inline(never)]
fn try_sum_nonfinite(
    data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink,
) -> volas_core::Result<Vec<f64>> {
    crate::raw::kernels::try_window_sum_careful::<false, _>(data, period, origin, states)
}

/// The sliding sum under a row guard; also returns whether the total stayed finite.
fn sum_with(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return (Vec::new(), true); };
    if period == 0 || period > n {
        return (out, true);
    }
    let exact = sum_slide(data, period, origin, states, |row, value| out[row] = value);
    (out, exact)
}

#[inline]
fn sum_slide(data: &[f64], period: usize, origin: usize, states: &mut impl StateSink, mut emit: impl FnMut(usize, f64)) -> bool {
    let n = data.len();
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
            return false;
        }
        emit(i, total.value());
        total.sub(data[trailing]);
        states.record_sized(i, n, SUM_STATE, |out| crate::guard::Slide::append_components(out, [total], 0, origin + i + 1));
        trailing += 1;
    }
    total.value().is_finite()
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
#[cfg(test)]
pub fn maxindex(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    maxindex_with(data, period, origin, false)
}

/// `maxindex` with a trusted all-finite input fact.
#[cfg(test)]
pub fn maxindex_with(data: &[f64], period: usize, origin: usize, complete: bool) -> Vec<f64> {
    index_extrema_pass::<true, ()>(data, period, origin, complete, &mut ())
}

/// Absolute index (as a float) of the lowest value in each trailing `period`-bar
/// window (TA-Lib MININDEX). Mirror of [`maxindex`] (a tie reports the latest of the
/// equal lows). Row 0 is at absolute position `origin`. A window holding a
/// missing value is NaN. Lookback `period-1`.
#[cfg(test)]
pub fn minindex(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    minindex_with(data, period, origin, false)
}

/// `minindex` with a trusted all-finite input fact.
#[cfg(test)]
pub fn minindex_with(data: &[f64], period: usize, origin: usize, complete: bool) -> Vec<f64> {
    index_extrema_pass::<false, ()>(data, period, origin, complete, &mut ())
}

/// Write each arg-extremum once. An incoming value that beats the previous
/// extreme also beats every retained value, even if that extreme has expired.
/// The caller requests state publication only for a proven complete input.
#[cfg(test)]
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
#[cfg(test)]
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

/// The length of [`sum`]'s resumable state: the [`Slide`](crate::guard::Slide) of the
/// total.
pub(crate) const SUM_STATE: usize = crate::guard::Slide::<1>::STATE;

/// Step of the internal-term SUM, with its unchanged slide state.
pub(crate) fn sum_internal_row(period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    try_sum_row_in(period, row, term, state, next, None, 0).ok().flatten()
}

pub(super) fn try_sum_row_in(
    period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    let scratch = std::cell::OnceCell::new();
    try_sum_row_with_terms(period, row, |j| Ok(term(j)), state, next, || {
        crate::admission::lazy_sum_recovery(&scratch, period, workspace, resident)
    })
}

/// A sum step whose producing term and exact re-sum can share one spill ledger.
pub(super) fn try_sum_row_with_terms<'a>(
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
    let present = f64::is_finite;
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
        Window::Bad => crate::guard::own_sums(row + 1 - period..=row, |j| [recover_term(j)])[0],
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
#[cfg(test)]
pub fn sum_state(data: &[f64], period: usize, origin: usize) -> volas_core::Result<Option<Vec<f64>>> {
    if period == 0 || !crate::guard::origin_in_range(origin, data.len()) { return Ok(None); }
    let init = crate::guard::Slide::<1>::initial(origin);
    crate::guard::try_state_after(init, data.len(), |row, prev, next| {
        sum_step_in(data, period, row, prev, next, None, 0)
    })
}

/// One row of [`sum`] at `row`, from `state` into `next`.
#[cfg(test)]
pub fn sum_step_in(
    data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    if row >= data.len() {
        return Ok(None);
    }
    try_sum_row_in(period, row, |j| data[j], state, next, workspace, resident)
}

#[cfg(test)]
#[allow(dead_code)]
pub fn sum_state_admits(period: usize, state: &[f64]) -> bool {
    crate::guard::Slide::<1>::from_state_for(crate::guard::Order::AddReadDrop, period, state).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::*;
    use crate::IndicatorKernel;

    #[test]
    fn index_resume_is_bit_identical_to_full() {
        let data = series(120);
        let period = 30usize;
        let max_full = maxindex(&data, period, 0);
        let min_full = minindex(&data, period, 0);
        let max_k = IndicatorKernel::ExtremeIndex { period, maximum: true };
        let min_k = IndicatorKernel::ExtremeIndex { period, maximum: false };
        for &from in &[period, period + 1, 40, 60, 119] {
            let st = capture_words(max_k.clone(), &[&data[..from]], 0).unwrap();
            let (tail, _) = resume_batch(max_k.clone(), &[&data], 0, from, &st).unwrap();
            assert_bits(&tail, &max_full[from..], "maxindex");

            let st = capture_words(min_k.clone(), &[&data[..from]], 0).unwrap();
            let (tail, _) = resume_batch(min_k.clone(), &[&data], 0, from, &st).unwrap();
            assert_bits(&tail, &min_full[from..], "minindex");
        }
    }

    #[test]
    fn index_resume_emits_absolute_positions_with_origin() {
        let data = series(120);
        let period = 30usize;
        let cut = 20usize;
        let sub = &data[cut..];
        let max_full = maxindex(&data, period, 0);
        let min_full = minindex(&data, period, 0);
        let from_sub = 40usize;
        let head_orig = &data[..cut + from_sub];
        let max_k = IndicatorKernel::ExtremeIndex { period, maximum: true };
        let min_k = IndicatorKernel::ExtremeIndex { period, maximum: false };

        let st = capture_words(max_k.clone(), &[head_orig], 0).unwrap();
        let (tail, _) = resume_batch(max_k, &[sub], cut, from_sub, &st).unwrap();
        assert_bits(&tail, &max_full[cut + from_sub..], "maxindex origin");
        assert_eq!(*tail.last().unwrap(), *max_full.last().unwrap(), "maxindex end pos");

        let st = capture_words(min_k.clone(), &[head_orig], 0).unwrap();
        let (tail, _) = resume_batch(min_k, &[sub], cut, from_sub, &st).unwrap();
        assert_bits(&tail, &min_full[cut + from_sub..], "minindex origin");
        assert_eq!(*tail.last().unwrap(), *min_full.last().unwrap(), "minindex end pos");
    }

    #[test]
    fn index_guards_decline() {
        let data = series(120);
        let max_k = IndicatorKernel::ExtremeIndex { period: 10, maximum: true };
        let min_k = IndicatorKernel::ExtremeIndex { period: 10, maximum: false };
        let st = capture_words(max_k.clone(), &[&data], 0).unwrap();
        assert!(resume_batch(max_k, &[&data], 0, 5, &st).is_err());
        let st = capture_words(min_k.clone(), &[&data], 0).unwrap();
        assert!(resume_batch(min_k, &[&data], 0, 5, &st).is_err());
    }

    #[test]
    fn sum_internal_skips_leading_nans_and_resums_inexact_windows() {
        // Leading warm-up NaN followed by a three-scale cancellation window
        // (1e35, 1e20, 1.3) whose running Csum loses exactness and re-sums inside
        // the fast loop, plus a non-finite window that falls back to sum_nonfinite.
        let clean = [f64::NAN, 1e35, 1e20, 1.3, -1e35, 2.0];
        let got = sum_internal(&clean, 3, 0, None, 0).unwrap();
        assert!(got[..3].iter().all(|x| x.is_nan()));
        assert_eq!(got[3], 1e35 + 1e20 + 1.3);
        assert_eq!(got[4], 1e20 + 1.3 - 1e35);
        assert_eq!(got[5], 3.3 - 1e35);
        // Three scales entering and leaving a 2-row window: exact re-sum recovers
        // exactness once the spike leaves without leaving the fast loop.
        let spike = [f64::NAN, 1e35, 1e20, 1.3, 2.5];
        let got_spike = sum_internal(&spike, 2, 0, None, 0).unwrap();
        assert!(got_spike[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_spike[2], 1e35 + 1e20);
        assert_eq!(got_spike[3], 1e20 + 1.3);
        assert_eq!(got_spike[4], 3.8);
        assert!(sum_internal(&clean, 0, 0, None, 0).unwrap().iter().all(|x| x.is_nan()));
        assert!(sum_internal(&clean, 6, 0, None, 0).unwrap().iter().all(|x| x.is_nan()));
        let with_inf = [f64::NAN, 1.0, f64::INFINITY, 2.0, 3.0];
        let got_inf = sum_internal(&with_inf, 2, 0, None, 0).unwrap();
        assert!(got_inf[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_inf[2], f64::INFINITY);
        assert_eq!(got_inf[3], f64::INFINITY);
        assert_eq!(got_inf[4], 5.0);
    }
}
