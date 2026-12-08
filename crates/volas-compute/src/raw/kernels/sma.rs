//! Simple moving average batch and continuation rows share one guarded slide.
use volas_numeric::exact::{Csum, CsumPair};
use crate::guard::{Order, Slide, Window};

/// Simple moving average (a window is valid only when fully populated). Row 0 is at
/// absolute position `origin` (see [`volas_numeric::exact`]).
///
/// O(n) sliding running sum: each step adds the entering value and subtracts the
/// leaving one — an exact sum ([`Csum`], re-summed where it could not hold its sum), so each
/// window's mean is that of its own rows however long the slide. A window holding a
/// NaN is NaN.
#[inline]
pub fn sma(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    sma_pass_with::<false, true, ()>(data, period, origin, false, &mut ())
}

/// SMA batch pass with optional terminal-state publication.
#[inline]
pub fn sma_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    states.sma_kernel(data, period, origin)
}

#[inline(always)]
pub(crate) fn sma_sink_kernel<S: crate::pass::StateSink>(
    data: &[f64], period: usize, origin: usize, states: &mut S,
) -> Vec<f64> {
    sma_pass_with::<false, false, S>(data, period, origin, false, states)
}

/// Window mean of terms produced inside one indicator: preserve arithmetic infinities.
/// External inputs use `sma`; both paths share the exact slide and state layout.
pub(crate) fn sma_internal(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    sma_internal_pass(data, period, origin, &mut ())
}

/// Capturing twin for internal arithmetic terms.
pub(crate) fn sma_internal_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    sma_internal_admitted_pass(data, period, origin, false, states)
}

/// A producing pass can already have proved its finite terms are bounded by
/// INPUT_MAGNITUDE_LIMIT. Even a usize-sized sum of those terms stays finite.
pub(crate) fn sma_internal_admitted_pass<S: crate::pass::StateSink>(
    data: &[f64], period: usize, origin: usize, bounded: bool, states: &mut S,
) -> Vec<f64> {
    sma_pass_with::<true, false, S>(data, period, origin, bounded, states)
}

volas_numeric::fma_dispatch! {
#[inline]
fn sma_pass_with[const INTERNAL: bool, const DIRECT: bool, S: crate::pass::StateSink]::[INTERNAL, DIRECT, S](data: &[f64], period: usize, origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    let n = data.len();
    if period == 0 || period > n || (S::CAPTURE && origin.checked_add(n).is_none()) {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    // Skip leading NaNs, including the warm-up of a cascaded indicator.
    // A later non-finite input poisons the sum. Inexact finite sums are re-summed
    // at that row, and the complete means are checked together after the slide.
    // Accepted rows agree bit for bit with the careful slide ([`sma_row`]).
    {
        let src = data;
        let start = src.iter().position(|x| !x.is_nan()).unwrap_or(n);
        let first = start + period - 1;
        let mut out = if DIRECT {
            crate::buf::OutBuf::warmup(n, first)
        } else {
            let Some(values) = states.output(n, f64::NAN) else { return Vec::new(); };
            assert_eq!(values.len(), n);
            crate::buf::OutBuf::from_initialized(values, first)
        };
        let pf = period as f64;
        let mut sum = Csum::default();
        let mut clean = true;
        // One numerical loop owns both paths. Capturing passes stop only at the
        // publication schedule, keeping all callbacks outside the row loop.
        macro_rules! slide_row {
            ($i:ident, $incoming:expr, $drop:block) => {{
                sum.add($incoming);
                $drop
                if !sum.is_exact() && $i + 1 >= period {
                    clean = clean && sum.value().is_finite();
                    if clean {
                        sum = Csum::of(src[($i + 1 - period).max(start)..=$i].iter().copied());
                        clean = sum.is_exact();
                    }
                }

            }};
        }
        if S::CAPTURE {
            if start > 0 { record_missing_prefix::<1>(states, n, start, period, origin); }
            let mut from = start;
            while from < n {
                let end = states.next_end(from + 1, n);
                // The bounded span proves each incoming load safe once, outside
                // the numerical loop. Outgoing reads keep their original order.
                let warm_end = end.min(first).max(from);
                for (offset, &incoming) in src[from..warm_end].iter().enumerate() {
                    let i = from + offset;
                    slide_row!(i, incoming, {});
                }
                if from <= first && first < end {
                    let i = first;
                    slide_row!(i, src[i], {});
                    out.writable(i..i + 1)[0].write(sum.mean(pf));
                }
                let ready = from.max(first + 1);
                if ready < end {
                    let incoming = &src[ready..end];
                    let outgoing = &src[ready - period..end - period];
                    // Keep the mean in this target-feature body. Vec's iterator
                    // specialization can compile out of line for the baseline ISA.
                    for (offset, ((&add, &drop), value)) in incoming.iter().zip(outgoing).zip(out.writable(ready..end)).enumerate() {
                        let i = ready + offset;
                        slide_row!(i, add, { sum.sub(drop); });
                        value.write(sum.mean(pf));
                    }
                }
                states.record_sized(end - 1, n, SMA_STATE, |out| append_clean_state(out, sum, period, origin, end, start));
                from = end;
            }
        } else {
            for i in start..n {
                slide_row!(i, src[i], { if i > first { sum.sub(src[i - period]); } });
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
        }
        if clean && (!S::CAPTURE || sum.value().is_finite()) {
            // SAFETY: warm-up initialized the prefix and the loop wrote each
            // subsequent slot.
            if let Some(values) = unsafe { finish_sma::<INTERNAL, S>(out, src, first, bounded) } {
                return values;
            }
        }
    }
    if INTERNAL {
        sma_nonfinite::<S>(data, period, origin, states)
    } else {
        sma_careful::<false, S>(data, period, origin, states)
    }
}
}

#[inline(always)]
unsafe fn finish_sma<const INTERNAL: bool, S: crate::pass::StateSink>(
    out: crate::buf::OutBuf, src: &[f64], first: usize, bounded: bool,
) -> Option<Vec<f64>> {
    // Read the initialized means before checking the debug write marker. A
    // failed speculative pass can contain a NaN with that marker's payload.
    // SAFETY: the caller initialized the entire output extent.
    let values = unsafe { out.initialized() };
    let valid = bounded || if S::CAPTURE || INTERNAL {
        crate::guard::finite_means(values, first)
    } else {
        valid_plain_means(src, values, first)
    };
    valid.then(|| out.finish())
}

#[cfg(test)]
#[test]
fn sma_discards_a_speculative_mean_with_the_write_marker_payload() {
    use crate::buf::OutBuf;
    use crate::pass::ValueSink;
    let src = [1.0, 2.0, 3.0];
    let poison = f64::from_bits(0x7ff8_0000_dead_beef);
    let fill = |mut out: OutBuf| {
        out.writable(1..3)[0].write(poison);
        out.writable(1..3)[1].write(2.5);
        out
    };
    let direct = fill(OutBuf::warmup(3, 1));
    let sink = fill(OutBuf::from_initialized(vec![f64::NAN; 3], 1));
    // SAFETY: the prefix and both candidate means have been written.
    unsafe {
        assert!(finish_sma::<false, ()>(direct, &src, 1, false).is_none());
        assert!(finish_sma::<false, ValueSink>(sink, &src, 1, false).is_none());
    }
}

/// With terms at least 2^-760, the sum lies on the 2^-812 lattice.
/// After division by a usize, a nonzero quotient is at least 2^-876.
/// Its 53-bit significand and a second division in the correction still
/// leave the result above the normal floor.
#[inline(never)]
fn valid_plain_means(src: &[f64], out: &[f64], first: usize) -> bool {
    const TERM_FLOOR: f64 = f64::from_bits((1023 - 760) << 52);
    first >= out.len() || (crate::guard::finite_means(out, first)
        && src.chunks(64).all(|block| block.iter().fold(true, |valid, &word| {
            valid & !volas_numeric::ieee::below_floor(word, TERM_FLOOR)
        })))
}

#[inline(always)]
fn append_clean_state(out: &mut Vec<f64>, sum: Csum, period: usize, origin: usize, end: usize, start: usize) {
    let bad = period.min(end).saturating_sub(end - start);
    Slide::append_components(out, [sum], bad, origin + end);
}

/// Publish a skipped all-missing prefix only at the requested ends.
#[cold]
#[inline(never)]
fn record_missing_prefix<const K: usize>(states: &mut impl crate::pass::StateSink, len: usize, first: usize, period: usize, origin: usize) {
    let mut end = states.next_end(1, len);
    while end <= first {
        states.record_sized(end - 1, len, K * SMA_STATE, |out| {
            for _ in 0..K {
                Slide::append_components(out, [Csum::default()], period.min(end), origin + end);
            }
        });
        if end == len { break; }
        end = states.next_end(end + 1, len);
    }
}

volas_numeric::fma_dispatch! {
/// Project two internal SMAs with the same known leading NaN prefix.
#[inline(never)]
pub(crate) fn sma_internal_pair[S: crate::pass::StateSink, T: Copy, P: Fn([f64; 2]) -> T]::[S, T, P](
    terms: &[[f64; 2]], period: usize, origin: usize, first: usize,
    states: &mut S, project: P,
) -> Vec<T> {
    let len = terms.len();
    if origin.checked_add(len).is_none() { return vec![project([f64::NAN; 2]); len]; }
    if period == 0 || period > len || len <= first {
        return sma_pair_checked(terms, period, origin, states, project);
    }
    let divisor = period as f64;
    let ready = first + (period - 1).min(len - first);
    let mut out = Vec::with_capacity(len);
    out.resize(ready, project([f64::NAN; 2]));
    let mut sum = CsumPair::default();
    if S::CAPTURE && first > 0 { record_missing_prefix::<2>(states, len, first, period, origin); }
    let mut from = first;
    while from < len {
        let end = states.next_end(from + 1, len);
        let warm = (ready + 1).min(end).max(from);
        for &row in &terms[from..warm] {
            sum.add(row);
        }
        if from <= ready && ready < end {
            out.push(project(sum.mean(divisor)));
        }
        if warm < end {
            let entering = &terms[warm..end];
            let leaving = &terms[warm - period..end - period];
            out.extend(entering.iter().zip(leaving).map(|(&add, &drop)| {
                sum.add(add);
                sum.sub(drop);
                project(sum.mean(divisor))
            }));
        }
        states.record_sized(end - 1, len, 2 * SMA_STATE, |out| {
            for component in sum.components() {
                append_clean_state(out, component, period, origin, end, first);
            }
        });
        from = end;
    }
    // Exactness is sticky. A missing, overflowing or inexact sum requires
    // the independent passes' established recovery on each component.
    if sum.is_exact() {
        out
    } else {
        sma_pair_checked(terms, period, origin, states, project)
    }
}
}

#[cold]
#[inline(never)]
fn sma_pair_checked<S: crate::pass::StateSink, T>(terms: &[[f64; 2]], period: usize, origin: usize, states: &mut S, project: impl Fn([f64; 2]) -> T) -> Vec<T> {
    states.restart();
    let (mut a, mut b) = (states.child(), states.child());
    let (left, right): (Vec<_>, Vec<_>) = terms.iter().map(|&[a, b]| (a, b)).unzip();
    let left = sma_internal_pass(&left, period, origin, &mut a);
    let right = sma_internal_pass(&right, period, origin, &mut b);
    states.compose(left.len(), &[&a, &b], 0, |_, _| {});
    left.into_iter().zip(right).map(|(a, b)| project([a, b])).collect()
}

#[cold]
#[inline(never)]
fn sma_nonfinite<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    sma_careful::<true, S>(data, period, origin, states)
}

/// [`sma_pass`] by its careful slide from the first row. The states are the step's ([`sma_step`]).
pub(crate) fn sma_slid_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    sma_careful::<false, S>(data, period, origin, states)
}

/// [`sma_slid_pass`] of `sma_internal` (a window holding a missing term takes its IEEE
/// mean).
pub(crate) fn sma_internal_slid_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    sma_careful::<true, S>(data, period, origin, states)
}

// External-input SMA's original careful pass predates internal IEEE terms. Keep
// its original value-only code generation; only the new internal fallback needs
// the cold boundary above. Both use this one owner for state and admission.
#[cold]
#[inline(never)]
fn sma_careful<const INTERNAL: bool, S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    states.restart();
    let pf = period as f64;
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let mut sum = Csum::default();
    let mut bad = 0usize;
    let (mut nan_cnt, mut pos_inf, mut neg_inf) = (0usize, 0usize, 0usize);
    let mut amort: Option<volas_numeric::window::SlidingSum> = None;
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
    let mut from = 0;
    while from < n {
        let end = states.next_end(from + 1, n);
        for i in from..end {
            let x = data[i];
            if !crate::missing::is_missing(x) {
                if amort.is_none() {
                    sum.add(x);
                }
            } else {
                track_bad(x, 1, &mut bad, &mut nan_cnt, &mut pos_inf, &mut neg_inf);
            }
            if i >= period {
                let old = data[i - period];
                if !crate::missing::is_missing(old) {
                    if amort.is_none() {
                        sum.sub(old);
                    }
                } else {
                    track_bad(old, -1, &mut bad, &mut nan_cnt, &mut pos_inf, &mut neg_inf);
                }
            }
            if let Some(a) = &mut amort {
                a.step(i, period, n, &row);
            } else if i + 1 >= period && !sum.is_exact() {
                sum = Csum::of(data[i + 1 - period..=i].iter().copied().filter(|&v| !crate::missing::is_missing(v)));
                if !sum.is_exact() {
                    let mut a = volas_numeric::window::SlidingSum::default();
                    a.step(i, period, n, &row);
                    amort = Some(a);
                }
            }
            if i + 1 >= period {
                out[i] = if bad == 0 {
                    if let Some(a) = &amort {
                        let c = a.csum_state();
                        let m = c.mean(pf);
                        if m.is_finite() { m } else { a.mean_value(pf) }
                    } else {
                        let m = sum.mean(pf);
                        if m.is_finite() {
                            m
                        } else {
                            let mut a = volas_numeric::window::SlidingSum::default();
                            a.step(i, period, n, &row);
                            let val = a.mean_value(pf);
                            amort = Some(a);
                            val
                        }
                    }
                } else if INTERNAL {
                    let s = if nan_cnt > 0 || (pos_inf > 0 && neg_inf > 0) {
                        f64::NAN
                    } else if pos_inf > 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    };
                    s / pf
                } else {
                    f64::NAN
                };
            }
        }
        states.record_sized(end - 1, n, SMA_STATE, |buf| {
            let state_sum = match &amort {
                Some(a) => a.csum_state(),
                None => sum,
            };
            Slide::append_components(buf, [state_sum], bad, origin + end);
        });
        from = end;
    }
    out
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
) -> f64 {
    sma_row_with::<false>(slide, period, i, term)
}

volas_numeric::fma_dispatch! {
#[inline]
fn sma_row_with[const INTERNAL: bool]::[INTERNAL](slide: &mut Slide<1>, period: usize, i: usize, term: impl Fn(usize) -> f64) -> f64 {
    match slide.row(Order::AddDrop, period, i, |j| {
        let x = term(j);
        ([x], !crate::missing::is_missing(x))
    }) {
        Window::Partial => f64::NAN,
        Window::Sums([sum]) => volas_numeric::algebra::mean(&sum, period as f64, || (i + 1 - period..=i).map(|j| (1.0, term(j)))),
        Window::Bad if INTERNAL => crate::guard::own_sums(i + 1 - period..=i, |j| [term(j)])[0] / period as f64,
        Window::Bad => f64::NAN,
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
) -> Option<f64> {
    sma_step_with::<false>(period, row, term, state, next)
}

/// Continuation of `sma_internal`, with the same window-local IEEE result.
pub(crate) fn sma_internal_step(period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    sma_step_with::<true>(period, row, term, state, next)
}

#[inline]
fn sma_step_with<const INTERNAL: bool>(period: usize, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if period == 0 || next.len() != SMA_STATE {
        return None;
    }
    let mut slide = Slide::<1>::from_state(state)?.counting(Order::AddDrop, period, row, |j| !crate::missing::is_missing(term(j)))?;
    let value = if INTERNAL { sma_row_with::<true>(&mut slide, period, row, term) } else { super::sma_row(&mut slide, period, row, term) };
    slide.write_state(next);
    Some(value)
}

impl Slide<1> {
    /// Advance the internal SMA and publish the slide only after recovery succeeds.
    #[inline(always)]
    pub(crate) fn try_sma_internal_step(
        self, period: usize, row: usize, term: impl Fn(usize) -> f64, next: &mut [f64],
        workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
    ) -> volas_core::Result<Option<f64>> {
        if next.len() != SMA_STATE {
            return Ok(None);
        }
        let present = |x| !crate::missing::is_missing(x);
        let Some(mut slide) = self.counting(Order::AddDrop, period, row, |j| present(term(j))) else {
            return Ok(None);
        };
        let scratch = std::cell::OnceCell::new();
        let budget = || crate::window::scratch::lazy_sum_recovery(&scratch, period, workspace, resident);
        let memory = |_| volas_core::VolasError::Memory("cannot reserve SMA recovery".into());
        let mut failure = None;
        let window = slide.row_with_recovery(Order::AddDrop, period, row, |j| {
            let value = term(j);
            ([value], present(value))
        }, |rows| {
            match budget().and_then(|budget| {
                Csum::try_of(rows.map(&term).filter(|&x| present(x)), Some(budget)).map_err(memory)
            }) {
                Ok(sum) => [sum],
                Err(error) => {
                    failure = Some(error);
                    [Csum::default()]
                }
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
        let divisor = period as f64;
        let value = match window {
            Window::Partial => f64::NAN,
            Window::Bad => crate::guard::own_sums(row + 1 - period..=row, |j| [term(j)])[0] / divisor,
            Window::Sums([sum]) => {
                let mean = sum.mean(divisor);
                if mean.is_finite() {
                    mean
                } else {
                    volas_numeric::exact::ExactExpansion::try_mean_of_unit_terms(
                        (row + 1 - period..=row).map(&term), divisor, budget()?,
                    ).map_err(memory)?
                }
            }
        };
        slide.write_state(next);
        Ok(Some(value))
    }
}

