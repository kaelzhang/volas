//! Simple moving average batch and continuation rows share one guarded slide.
use crate::guard::{Order, Slide, Window};
use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::Result as VolasResult;
use volas_numeric::exact::{Csum, CsumPair};

/// SMA over an all-valid slice whose nonzero inputs lie within the ordinary band.
pub(crate) fn sma_in_band(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    if period == 0 || period > n {
        return crate::buf::alloc_filled(res, n, f64::NAN, "sma");
    }
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "sma")?;
    let step = (|| -> VolasResult<bool> {
        let dst = out.as_mut_slice();
        let first = period - 1;
        let pf = period as f64;
        let mut sum = Csum::default();
        let mut clean = true;
        let spill = std::cell::OnceCell::new();
        for i in 0..n {
            sum.add(data[i]);
            if i > first { sum.sub(data[i - period]); }
            if !sum.is_exact() && i + 1 >= period {
                clean = clean && sum.value().is_finite();
                if clean {
                    let budget = crate::buf::lazy_spill(&spill, res, "SMA recovery")?;
                    sum = Csum::try_of(data[i + 1 - period..=i].iter().copied(), budget)
                        .map_err(|_| res.spill_refusal_error("SMA recovery"))?;
                    clean = sum.is_exact();
                }
            }
            if i >= first {
                dst[i] = volas_numeric::ieee::mean_of_ordinary_words(sum.words(), pf);
            }
        }
        Ok(clean)
    })();
    match step {
        Ok(true) => Ok(out),
        Ok(false) => {
            crate::buf::drop_vec(out, res);
            try_window_sum_careful::<true>(data, period, res)
        }
        Err(err) => {
            crate::buf::drop_vec(out, res);
            Err(err)
        }
    }
}

/// SMA batch pass admitted under `res`.
#[inline]
pub fn sma_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    sma_values::<false, false>(data, period, false, res)
}

// Keep the production SMA specialization visible to assembly inspection.
#[inline(never)]
pub(crate) fn sma_value_kernel(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    sma_values::<false, false>(data, period, false, res)
}

/// SMA pass for internal arithmetic terms.
pub(crate) fn sma_internal_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    sma_internal_admitted_pass(data, period, false, res)
}

/// A producing pass can already have proved its finite terms are bounded by
/// INPUT_MAGNITUDE_LIMIT. Even a usize-sized sum of those terms stays finite.
pub(crate) fn sma_internal_admitted_pass(
    data: &[f64],
    period: usize,
    bounded: bool,
    res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    sma_values::<true, false>(data, period, bounded, res)
}

volas_numeric::fma_dispatch! {
#[inline]
fn sma_values[const INTERNAL: bool, const IN_BAND: bool]::[INTERNAL, IN_BAND](data: &[f64], period: usize, bounded: bool, res: &mut MemoryReservation) -> VolasResult<Vec<f64>> {
    let n = data.len();
    if period == 0 || period > n {
        return crate::buf::alloc_filled(res, n, f64::NAN, "sma");
    }
    let src = data;
    let start = if IN_BAND { 0 } else { src.iter().position(|x| !x.is_nan()).unwrap_or(n) };
    let first = start + period - 1;
    let values = try_alloc_exact_vec::<f64>(n, res, "sma")?;
    let values_bytes = crate::buf::exact_array_bytes::<f64>(values.capacity());
    let mut out = crate::buf::OutBuf::from_reserved(values, n, first);
    let step = (|| -> VolasResult<bool> {
        let pf = period as f64;
        let mut sum = Csum::default();
        let mut clean = true;
        let spill = std::cell::OnceCell::new();
        for i in start..n {
            sum.add(src[i]);
            if i > first { sum.sub(src[i - period]); }
            if !sum.is_exact() && i + 1 >= period {
                clean = clean && sum.value().is_finite();
                if clean {
                    let budget = crate::buf::lazy_spill(&spill, res, "SMA recovery")?;
                    sum = Csum::try_of(src[(i + 1 - period).max(start)..=i].iter().copied(), budget)
                        .map_err(|_| res.spill_refusal_error("SMA recovery"))?;
                    clean = sum.is_exact();
                }
            }
            if i >= first {
                let mean = if INTERNAL || bounded {
                    sum.mean(pf)
                } else {
                    volas_numeric::ieee::mean_of_ordinary_words(sum.words(), pf)
                };
                // SAFETY: i is within the output's prevalidated n rows.
                unsafe { out.set(i, mean) };
            }
        }
        Ok(clean)
    })();
    let clean = match step {
        Ok(clean) => clean,
        Err(err) => {
            drop(out);
            res.shrink(values_bytes);
            return Err(err);
        }
    };
    if clean {
        // SAFETY: warm-up initialized the prefix and the loop wrote each
        // subsequent slot.
        if let Some(values) = unsafe { finish_sma::<INTERNAL>(out, src, first, bounded || IN_BAND) } {
            return Ok(values);
        }
    } else {
        drop(out);
    }
    res.shrink(values_bytes);
    try_window_sum_careful::<true>(data, period, res)
}
}

#[inline(always)]
unsafe fn finish_sma<const INTERNAL: bool>(
    out: crate::buf::OutBuf,
    src: &[f64],
    first: usize,
    bounded: bool,
) -> Option<Vec<f64>> {
    // Read the initialized means before checking the debug write marker. A
    // failed speculative pass can contain a NaN with that marker's payload.
    // SAFETY: the caller initialized the entire output extent.
    let values = unsafe { out.initialized() };
    let valid = bounded
        || if INTERNAL {
            crate::guard::finite_means(values, first)
        } else {
            valid_plain_means(src, values, first)
        };
    // SAFETY: when `valid`, every slot in `first..n` was written.
    valid.then(|| unsafe { out.finish() })
}

/// With terms at least 2^-760, the sum lies on the 2^-812 lattice.
/// After division by a usize, a nonzero quotient is at least 2^-876.
/// Its 53-bit significand and a second division in the correction still
/// leave the result above the normal floor.
#[inline(never)]
fn valid_plain_means(src: &[f64], out: &[f64], first: usize) -> bool {
    const TERM_FLOOR: f64 = f64::from_bits((1023 - 760) << 52);
    first >= out.len()
        || (crate::guard::finite_means(out, first)
            && src.chunks(64).all(|block| {
                block.iter().fold(true, |valid, &word| {
                    valid & !volas_numeric::ieee::below_floor(word, TERM_FLOOR)
                })
            }))
}

volas_numeric::fma_dispatch! {
/// Project two internal SMAs with the same known leading NaN prefix.
#[inline(never)]
pub(crate) fn sma_internal_pair[T: Copy, P: Fn([f64; 2]) -> T]::[T, P](
    terms: &[[f64; 2]], period: usize, first: usize,
    res: &mut MemoryReservation, project: P,
) -> VolasResult<Vec<T>> {
    let len = terms.len();
    if period == 0 || period > len || len <= first {
        return sma_pair_checked(terms, period, res, project);
    }
    let divisor = period as f64;
    let ready = first + (period - 1).min(len - first);
    let mut out = try_alloc_exact_vec::<T>(len, res, "sma pair")?;
    out.resize(ready, project([f64::NAN; 2]));
    let mut sum = CsumPair::default();
    let warm = (ready + 1).min(len);
    for &row in &terms[first..warm] {
        sum.add(row);
    }
    if ready < len {
        out.push(project(sum.mean(divisor)));
    }
    if warm < len {
        let entering = &terms[warm..len];
        let leaving = &terms[warm - period..len - period];
        out.extend(entering.iter().zip(leaving).map(|(&add, &drop)| {
            sum.add(add);
            sum.sub(drop);
            project(sum.mean(divisor))
        }));
    }
    // Exactness is sticky. A missing, overflowing or inexact sum requires
    // the independent passes' established recovery on each component.
    if sum.is_exact() {
        Ok(out)
    } else {
        crate::buf::drop_vec(out, res);
        sma_pair_checked(terms, period, res, project)
    }
}
}

#[cold]
#[inline(never)]
fn sma_pair_checked<T>(
    terms: &[[f64; 2]],
    period: usize,
    res: &mut MemoryReservation,
    project: impl Fn([f64; 2]) -> T,
) -> VolasResult<Vec<T>> {
    let len = terms.len();
    let mut left_in = try_alloc_exact_vec::<f64>(len, res, "sma pair left")?;
    let mut right_in = match try_alloc_exact_vec::<f64>(len, res, "sma pair right") {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(left_in, res);
            return Err(err);
        }
    };
    for &[x, y] in terms {
        left_in.push(x);
        right_in.push(y);
    }
    let left = match sma_internal_pass(&left_in, period, res) {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(right_in, res);
            crate::buf::drop_vec(left_in, res);
            return Err(err);
        }
    };
    crate::buf::drop_vec(left_in, res);
    let right = match sma_internal_pass(&right_in, period, res) {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(left, res);
            crate::buf::drop_vec(right_in, res);
            return Err(err);
        }
    };
    crate::buf::drop_vec(right_in, res);
    let mut out = match try_alloc_exact_vec::<T>(len, res, "sma pair output") {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(right, res);
            crate::buf::drop_vec(left, res);
            return Err(err);
        }
    };
    let scratch_bytes = crate::buf::exact_array_bytes::<f64>(left.capacity())
        .saturating_add(crate::buf::exact_array_bytes::<f64>(right.capacity()));
    out.extend(left.into_iter().zip(right).map(|(a, b)| project([a, b])));
    res.shrink(scratch_bytes);
    Ok(out)
}

/// Shared nonfinite + amortized spill-budget sliding sum/mean kernel.
/// `MEAN = true` evaluates SMA (`Order::AddDrop`, divided by `period`);
/// `MEAN = false` evaluates SUM (`Order::AddReadDrop`, unscaled).
#[inline(never)]
pub(crate) fn try_window_sum_careful<const MEAN: bool>(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    let pf = period as f64;
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "window sum")?;
    if period == 0 || period > n {
        return Ok(out);
    }
    let step = (|| -> VolasResult<()> {
        let mut sum = Csum::default();
        let mut bad = super::NonFiniteCounts::default();
        let scratch = std::cell::OnceCell::new();
        let mut amort: Option<volas_numeric::window::SlidingSumState<'_>> = None;
        let row = |j: usize| data[j];
        for i in 0..n {
            let x = data[i];
            if x.is_finite() {
                if amort.is_none() {
                    sum.add(x);
                }
            } else {
                bad.add(x);
            }
            if MEAN && i >= period {
                let old = data[i - period];
                if old.is_finite() {
                    if amort.is_none() {
                        sum.sub(old);
                    }
                } else {
                    bad.remove(old);
                }
            }
            if i + 1 >= period {
                if let Some(a) = &mut amort {
                    a.try_step(i, period, n, &row).map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                } else if !sum.is_exact() {
                    let budget = crate::buf::lazy_spill(&scratch, res, "indicator sum recovery")?;
                    sum = Csum::try_of(
                        data[i + 1 - period..=i]
                            .iter()
                            .copied()
                            .filter(|&v| v.is_finite()),
                        budget,
                    )
                    .map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                    if !sum.is_exact() {
                        let mut a = volas_numeric::window::SlidingSumState::with_budget(budget);
                        a.try_step(i, period, n, &row).map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                        amort = Some(a);
                    }
                }
                out[i] = if !bad.has_any() {
                    if MEAN {
                        if let Some(a) = &amort {
                            let c = a.try_csum_state().map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                            let m = c.mean(pf);
                            if c.is_exact() && m.is_finite() {
                                m
                            } else {
                                a.try_mean_value(pf).map_err(|_| res.spill_refusal_error("indicator sum recovery"))?
                            }
                        } else {
                            let m = sum.mean(pf);
                            if m.is_finite() {
                                m
                            } else {
                                let budget = crate::buf::lazy_spill(&scratch, res, "indicator sum recovery")?;
                                let mut a =
                                    volas_numeric::window::SlidingSumState::with_budget(budget);
                                a.try_step(i, period, n, &row).map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                                let val = a.try_mean_value(pf).map_err(|_| res.spill_refusal_error("indicator sum recovery"))?;
                                amort = Some(a);
                                val
                            }
                        }
                    } else {
                        match &amort {
                            Some(a) => a.try_sum_value().map_err(|_| res.spill_refusal_error("indicator sum recovery"))?,
                            None => sum.value(),
                        }
                    }
                } else {
                    let s = bad.sum_value();
                    if MEAN { s / pf } else { s }
                };
                if !MEAN {
                    let old = data[i + 1 - period];
                    if old.is_finite() {
                        if amort.is_none() {
                            sum.sub(old);
                        }
                    } else {
                        bad.remove(old);
                    }
                }
            }
        }
        Ok(())
    })();
    if let Err(err) = step {
        crate::buf::drop_vec(out, res);
        return Err(err);
    }
    Ok(out)
}

/// One row of [`sma`] over the series `term`, resumed from `slide` (rows `0..i` slid):
/// the careful slide, which the fast loop follows on clean windows — so a full [`sma`]
/// and a resume of this one row at a time agree bit for bit.
#[inline]
pub(crate) fn sma_row(
    slide: &mut Slide<1>,
    period: usize,
    i: usize,
    term: impl Fn(usize) -> f64,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    sma_row_with(slide, period, i, term, budget)
}

/// Project a retained sum only when both words represent it exactly.
#[inline(always)]
pub(crate) fn mean_from_sum<I: Iterator<Item = f64>>(
    sum: &Csum,
    period: usize,
    rows: impl FnOnce() -> I,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let divisor = period as f64;
    if sum.is_exact() && sum.is_finite() {
        Ok(sum.mean(divisor))
    } else {
        volas_numeric::algebra::try_mean_of_in(rows().map(|value| (1.0, value)), divisor, budget)
    }
}

volas_numeric::fma_dispatch! {
#[inline]
fn sma_row_with(
    slide: &mut Slide<1>, period: usize, i: usize, term: impl Fn(usize) -> f64,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    match slide.row(
        Order::AddDrop,
        period,
        i,
        |j| {
            let x = term(j);
            ([x], x.is_finite())
        },
        budget,
    )? {
        Window::Partial => Ok(f64::NAN),
        Window::Sums([sum]) => mean_from_sum(&sum, period, || (i + 1 - period..=i).map(term), budget),
        Window::Bad => Ok(crate::guard::own_sums(i + 1 - period..=i, |j| [term(j)])[0] / period as f64),
    }
}
}

/// The length of [`sma`]'s resumable state: the [`Slide`] of the sum.
pub(crate) const SMA_STATE: usize = Slide::<1>::STATE;

/// One row of [`sma`] over `term` from `state`, writing the state as of `row` into `next`.
#[inline]
pub(crate) fn sma_step(
    period: usize,
    row: usize,
    term: impl Fn(usize) -> f64,
    state: &[f64],
    next: &mut [f64],
    budget: &volas_numeric::SpillBudget,
) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
    if period == 0 || next.len() != SMA_STATE {
        return Ok(None);
    }
    let Some(mut slide) = Slide::<1>::from_state(state)
        .and_then(|s| s.counting(Order::AddDrop, period, row, |j| term(j).is_finite())) else {
        return Ok(None);
    };
    let value = super::sma_row(&mut slide, period, row, term, budget)?;
    slide.write_state(next);
    Ok(Some(value))
}

impl Slide<1> {
    /// Advance the internal SMA and publish the slide only after recovery succeeds.
    #[inline(always)]
    pub(crate) fn try_sma_internal_step(
        self,
        period: usize,
        row: usize,
        term: impl Fn(usize) -> f64,
        next: &mut [f64],
        res: &mut MemoryReservation,
        _resident: u128,
    ) -> VolasResult<Option<f64>> {
        if next.len() != SMA_STATE {
            return Ok(None);
        }
        let present = |x: f64| x.is_finite();
        let Some(mut slide) = self.counting(Order::AddDrop, period, row, |j| present(term(j)))
        else {
            return Ok(None);
        };
        let scratch = std::cell::OnceCell::new();
        let mut failure = None;
        let window = slide.row_with_recovery(
            Order::AddDrop,
            period,
            row,
            |j| {
                let value = term(j);
                ([value], present(value))
            },
            |rows| match crate::buf::lazy_spill(&scratch, res, "SMA recovery").and_then(|budget| {
                Csum::try_of(rows.map(&term).filter(|&x| present(x)), budget)
                    .map_err(|_| res.spill_refusal_error("SMA recovery"))
            }) {
                Ok(sum) => [sum],
                Err(error) => {
                    failure = Some(error);
                    [Csum::default()]
                }
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
        let divisor = period as f64;
        let value = match window {
            Window::Partial => f64::NAN,
            Window::Bad => {
                crate::guard::own_sums(row + 1 - period..=row, |j| [term(j)])[0] / divisor
            }
            Window::Sums([sum]) => {
                let mean = sum.mean(divisor);
                if sum.is_exact() && mean.is_finite() {
                    mean
                } else {
                    let spill = crate::buf::lazy_spill(&scratch, res, "SMA recovery")?;
                    volas_numeric::exact::ExactExpansion::try_mean_of_unit_terms(
                        (row + 1 - period..=row).map(&term),
                        divisor,
                        spill,
                    )
                    .map_err(|_| res.spill_refusal_error("SMA recovery"))?
                }
            }
        };
        slide.write_state(next);
        Ok(Some(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sma_discards_a_speculative_mean_with_the_write_marker_payload() {
        use crate::buf::OutBuf;
        let src = [1.0, 2.0, 3.0];
        let poison = f64::from_bits(0x7ff8_0000_dead_beef);
        let fill = |mut out: OutBuf| {
            out.writable(1..3)[0].write(poison);
            out.writable(1..3)[1].write(2.5);
            out
        };
        let direct = fill(OutBuf::from_reserved(Vec::with_capacity(3), 3, 1));
        let sink = fill(OutBuf::from_initialized(vec![f64::NAN; 3], 1));
        // SAFETY: the prefix and both candidate means have been written.
        unsafe {
            assert!(finish_sma::<false>(direct, &src, 1, false).is_none());
            assert!(finish_sma::<false>(sink, &src, 1, false).is_none());
        }
    }
}
