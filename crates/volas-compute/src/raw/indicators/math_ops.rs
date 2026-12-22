use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::Result as VolasResult;
use volas_numeric::exact::Csum;

// ---------------------------------------------------------------------------
// Math operators — rolling reductions over a fixed window
// ---------------------------------------------------------------------------

/// A values-only sum that declines when its sliding total needs recovery.
pub(crate) fn sum_without_recovery_into(data: &[f64], period: usize, out: &mut [f64]) -> bool {
    let n = data.len();
    let warm = if period == 0 { n } else { period - 1 }.min(n);
    out[..warm].fill(f64::NAN);
    period == 0 || period > n || sum_slide(data, period, |row, value| {
        out[row] = value;
    })
}

/// Rolling sum of internal arithmetic terms that may carry leading warm-up NaNs:
/// skips the leading NaNs on the fast path while preserving generated infinities
/// on the window-local careful fallback, matching [`try_sum_row_with_terms`] bit for bit.
pub(crate) fn sum_internal(
    data: &[f64], period: usize, res: &mut MemoryReservation, _live: u128,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    let reserved = try_alloc_exact_vec::<f64>(n, res, "sum internal")?;
    let reserved_bytes = crate::buf::exact_array_bytes::<f64>(reserved.capacity());
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if period == 0 || period > n.saturating_sub(start) {
        // SAFETY: `warm == n`, so every slot is initialized.
        return Ok(unsafe { crate::buf::OutBuf::from_reserved(reserved, n, n).finish() });
    }
    let first = start + period - 1;
    let mut out = crate::buf::OutBuf::from_reserved(reserved, n, first);
    let step = (|| -> VolasResult<bool> {
        let mut total = Csum::default();
        let mut finite = true;
        let spill = std::cell::OnceCell::new();
        for &x in &data[start..first] {
            total.add(x);
        }
        for i in first..n {
            total.add(data[i]);
            if !total.is_exact() {
                finite &= total.value().is_finite();
                if finite {
                    let budget = crate::buf::lazy_spill(&spill, res, "indicator sum recovery")?;
                    total = Csum::try_of(data[i + 1 - period..=i].iter().copied(), budget)
                        .map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                    finite &= total.is_exact();
                }
            }
            // SAFETY: `i < n`, the buffer's length.
            unsafe { out.set(i, total.value()) };
            total.sub(data[i + 1 - period]);
        }
        Ok(finite && total.value().is_finite())
    })();
    match step {
        Ok(true) => {
            // SAFETY: every slot in `first..n` was written above.
            Ok(unsafe { out.finish() })
        }
        Ok(false) => {
            drop(out);
            res.shrink(reserved_bytes);
            crate::raw::kernels::try_window_sum_careful::<false>(data, period, res)
        }
        Err(err) => {
            drop(out);
            res.shrink(reserved_bytes);
            Err(err)
        }
    }
}

/// A failed proof of finiteness can also mean finite-input overflow.
pub(crate) fn sum_pass_with_finiteness(
    data: &[f64],
    period: usize, res: &mut MemoryReservation,
) -> VolasResult<(Vec<f64>, bool)> {
    let (out, finite) = sum_with(data, period, res)?;
    if finite {
        Ok((out, true))
    } else {
        crate::buf::drop_vec(out, res);
        Ok((crate::raw::kernels::try_window_sum_careful::<false>(data, period, res)?, false))
    }
}

/// The sliding sum under a row guard; also returns whether the total stayed finite.
fn sum_with(
    data: &[f64],
    period: usize, res: &mut MemoryReservation,
) -> VolasResult<(Vec<f64>, bool)> {
    let n = data.len();
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "sum")?;
    if period == 0 || period > n {
        return Ok((out, true));
    }
    let exact = sum_slide(data, period, |row, value| out[row] = value);
    Ok((out, exact))
}

#[inline]
fn sum_slide(data: &[f64], period: usize, mut emit: impl FnMut(usize, f64)) -> bool {
    let n = data.len();
    let mut total = Csum::default();
    for &x in &data[..period - 1] {
        total.add(x);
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
        trailing += 1;
    }
    total.value().is_finite()
}

/// The length of [`sum`]'s resumable state: the [`Slide`](crate::guard::Slide) of the
/// total.
pub(crate) const SUM_STATE: usize = crate::guard::Slide::<1>::STATE;

/// A sum step whose producing term and exact re-sum can share one spill ledger.
pub(super) fn try_sum_row_with_terms<'a>(
    period: usize,
    row: usize,
    term: impl Fn(usize, &mut MemoryReservation) -> volas_core::Result<f64>,
    state: &[f64],
    next: &mut [f64], res: &mut MemoryReservation,
    budget: impl Fn(&mut MemoryReservation) -> volas_core::Result<&'a volas_numeric::SpillBudget>,
) -> volas_core::Result<Option<f64>> {
    use crate::guard::{Order, Slide, Window};
    if period == 0 || row == usize::MAX || next.len() != SUM_STATE {
        return Ok(None);
    }
    let Some(slide) = Slide::<1>::from_state(state) else { return Ok(None); };
    // Validate both sides of the slide before any fallible recovery. A later
    // memory error must not change whether the outgoing row was present.
    let entering = term(row, res)?;
    let leaving = match (row + 1).checked_sub(period).filter(|&j| j < row) {
        Some(j) => Some(term(j, res)?),
        None => None,
    };
    let sample = |j| if j == row { entering } else { leaving.expect("outgoing row") };
    let present = f64::is_finite;
    let Some(mut slide) = slide.counting(Order::AddReadDrop, period, row, |j| present(sample(j))) else { return Ok(None); };
    let mut failed: Option<volas_core::VolasError> = None;
    let mut retained: Option<volas_numeric::exact::Csum> = None;
    let value = match slide.row_with_recovery(Order::AddReadDrop, period, row, |j| {
        let x = sample(j);
        ([x], present(x))
    }, |rows| {
        let result = budget(res).and_then(|budget| {
            let first = *rows.start();
            let sum_terms = |range: std::ops::RangeInclusive<usize>, ws: &mut MemoryReservation| -> volas_core::Result<volas_numeric::exact::Csum> {
                let err_cell = std::cell::RefCell::new(None);
                let ws_cell = std::cell::RefCell::new(ws);
                let res = Csum::try_of(
                    range.filter_map(|j| {
                        if err_cell.borrow().is_some() {
                            return None;
                        }
                        match term(j, &mut ws_cell.borrow_mut()) {
                            Ok(v) if present(v) => Some(v),
                            Ok(_) => None,
                            Err(e) => {
                                *err_cell.borrow_mut() = Some(e);
                                None
                            }
                        }
                    }),
                    budget,
                );
                let ws = ws_cell.into_inner();
                if let Some(e) = err_cell.into_inner() {
                    return Err(e);
                }
                res.map_err(|_| ws.spill_refusal_error("indicator sum recovery"))
            };
            let sum = sum_terms(rows, res)?;
            if !sum.is_exact() {
                // A rounded, inexact full sum cannot drop an outgoing term.
                // Capture the retained window from its original terms instead.
                retained = Some(sum_terms(first + 1..=row, res)?);
            }
            Ok(sum)
        });
        match result {
            Ok(sum) => [sum],
            Err(error) => {
                failed.get_or_insert(error);
                [Csum::default()]
            }
        }
    }) {
        Window::Partial => f64::NAN,
        Window::Sums([total]) => total.value(),
        Window::Bad => crate::guard::own_sums(row + 1 - period..=row, |j| {
            if failed.is_some() {
                return [f64::NAN];
            }
            match term(j, res) {
                Ok(v) => [v],
                Err(e) => {
                    failed = Some(e);
                    [f64::NAN]
                }
            }
        })[0],
    };
    if let Some(error) = failed {
        return Err(error);
    }
    slide.write_state(next);
    if let Some(sum) = retained {
        next[..Csum::STATE].copy_from_slice(&sum.state());
    }
    Ok(Some(value))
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
        let max_full = values(crate::indicators::maxindex(&col(&data), period, 0, obs_options(), &mut budget()).unwrap());
        let min_full = values(crate::indicators::minindex(&col(&data), period, 0, obs_options(), &mut budget()).unwrap());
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
        let max_full = values(crate::indicators::maxindex(&col(&data), period, 0, obs_options(), &mut budget()).unwrap());
        let min_full = values(crate::indicators::minindex(&col(&data), period, 0, obs_options(), &mut budget()).unwrap());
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
        let _ws_budget = volas_core::budget::MemoryBudget::tracked();
        let mut ws = _ws_budget.try_reserve(0, "indicator codec test").unwrap();
        let got = sum_internal(&clean, 3, &mut ws, 0).unwrap();
        assert!(got[..3].iter().all(|x| x.is_nan()));
        assert_eq!(got[3], 1e35 + 1e20 + 1.3);
        assert_eq!(got[4], 1e20 + 1.3 - 1e35);
        assert_eq!(got[5], 3.3 - 1e35);
        // Three scales entering and leaving a 2-row window: exact re-sum recovers
        // exactness once the spike leaves without leaving the fast loop.
        let spike = [f64::NAN, 1e35, 1e20, 1.3, 2.5];
        let got_spike = sum_internal(&spike, 2, &mut ws, 0).unwrap();
        assert!(got_spike[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_spike[2], 1e35 + 1e20);
        assert_eq!(got_spike[3], 1e20 + 1.3);
        assert_eq!(got_spike[4], 3.8);
        assert!(sum_internal(&clean, 0, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
        assert!(sum_internal(&clean, 6, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
        let with_inf = [f64::NAN, 1.0, f64::INFINITY, 2.0, 3.0];
        let got_inf = sum_internal(&with_inf, 2, &mut ws, 0).unwrap();
        assert!(got_inf[..2].iter().all(|x| x.is_nan()));
        assert_eq!(got_inf[2], f64::INFINITY);
        assert_eq!(got_inf[3], f64::INFINITY);
        assert_eq!(got_inf[4], 5.0);
    }
}
