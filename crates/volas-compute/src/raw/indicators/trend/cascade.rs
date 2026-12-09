//! Cascaded EMA trend MAs: DEMA / TEMA / TRIMA / T3, sharing the staggered
//! [`kernels::cascade_warmup`] and the cascade lattice resume.

use volas_numeric::exact::Csum;
use volas_numeric::wide::{Wide, WideSum};
use crate::guard::Slide;
use super::finite_linear::TrimaNumerator;
mod trima_row;
use trima_row::trima_can_restore_difference;
pub(super) use trima_row::{TRIMA_STATE_WORDS, trima_admits, trima_write_initial};
pub(crate) use trima_row::trima_row;
use crate::raw::kernels;
use crate::raw::smoothing::{self, ema_k, Weighted};

/// Double EMA: `2*EMA - EMA(EMA)` (TA-Lib DEMA). Lookback `2*(period-1)`. Single-pass
/// lattice over the two cascaded EMAs (vs two `ema_seeded` passes + a combine);
/// bit-identical to `2·e1 − e2`.
pub fn dema(data: &[f64], period: usize) -> Vec<f64> {
    dema_pass(data, period, &mut ())
}

/// Batch kernel publishing its terminal recurrence states.
pub fn dema_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    if period == 1 {
        return dema_pass_with::<false, true, S>(data, period, states);
    }
    let out = dema_pass_with::<false, false, S>(data, period, states);
    // an overflow stays in the cascade for good: the last value tells it
    if out.last().is_none_or(|v| v.is_finite()) {
        return out;
    }
    drop(out);
    states.restart();
    dema_pass_with::<true, false, S>(data, period, states)
}

/// [`dema_pass`] with its EMA weight and overflow strategy selected before the loop.
#[inline(always)]
fn dema_pass_with<const TESTED: bool, const IDENTITY: bool, S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let k = ema_k(period);
    let step = |prev: f64, x: f64| {
        if IDENTITY { smoothing::ema_identity(x) }
        else if TESTED { smoothing::ema_blend(prev, x, k) }
        else { smoothing::ema_blend_plain(prev, x, k) }
    };
    let Some((lookback, e)) = kernels::cascade_warmup_f64::<2>(data, period, false, step) else {
        return out;
    };
    if S::CAPTURE { out.truncate(lookback); out.push(dema_of(e[0], e[1])); }
    else { out[lookback] = dema_of(e[0], e[1]); }
    let (mut e0, mut e1) = (e[0], e[1]);
    states.record_sized(lookback, n, e.len(), |out| out.extend_from_slice(&e));
    macro_rules! cascade_value { ($input:expr) => {{ e0 = step(e0, $input); e1 = step(e1, e0); dema_of(e0, e1) }}; }
    if !S::CAPTURE {
        for i in (lookback + 1)..n {
            out[i] = cascade_value!(data[i]);
        }
    } else {
        // A span runs the numerical kernel without publication bookkeeping. Only
        // requested anchors and the terminal rows serialize continuation state.
        let mut start = lookback + 1;
        while start < n {
            let end = states.next_end(start + 1, n);
            out.extend(data[start..end].iter().map(|&input| cascade_value!(input)));
            states.record_sized(end - 1, n, 2, |out| out.extend_from_slice(&[e0, e1]));
            start = end;
        }
    }
    out
}

/// DEMA's combine `2·e1 − e2` of its two stages, the one owner of it for the full
/// computation and the resumes; a combine of finite stages that overflows although the
/// result is a number is formed from the stages scaled into range
/// ([`volas_numeric::scale::widened`]).
#[inline(always)]
pub(super) fn dema_of(e1: f64, e2: f64) -> f64 {
    let value = 2.0 * e1 - e2;
    if value.is_finite() { value } else { dema_wide(e1, e2) }
}

#[cold]
#[inline(never)]
fn dema_wide(e1: f64, e2: f64) -> f64 {
    volas_numeric::scale::widened([e1, e2], 1, |[e1, e2]| 2.0 * e1 - e2)
}

/// TEMA's combine `3·e1 − 3·e2 + e3` of its three stages (see [`dema_of`]).
#[inline(always)]
pub(super) fn tema_of(e1: f64, e2: f64, e3: f64) -> f64 {
    let value = 3.0 * e1 - 3.0 * e2 + e3;
    if value.is_finite() { value } else { tema_wide(e1, e2, e3) }
}

#[cold]
#[inline(never)]
fn tema_wide(e1: f64, e2: f64, e3: f64) -> f64 {
    volas_numeric::scale::widened([e1, e2, e3], 1, |[e1, e2, e3]| 3.0 * e1 - 3.0 * e2 + e3)
}

#[cold]
#[inline(never)]
pub(super) fn dema_wide_value(e1: f64, e2: f64) -> volas_numeric::wide::Wide {
    volas_numeric::wide::Wide::new(2.0 * (e1 * 0.0625) - (e2 * 0.0625), 4)
}

#[cold]
#[inline(never)]
pub(super) fn tema_wide_value(e1: f64, e2: f64, e3: f64) -> volas_numeric::wide::Wide {
    volas_numeric::wide::Wide::new(3.0 * (e1 * 0.0625) - 3.0 * (e2 * 0.0625) + (e3 * 0.0625), 4)
}

/// Triple EMA: `3*EMA - 3*EMA(EMA) + EMA(EMA(EMA))` (TA-Lib TEMA). Lookback
/// `3*(period-1)`. Single-pass lattice over the three cascaded EMAs; bit-identical to
/// TA-Lib's `e3 + ((3·e1) − (3·e2))` (the sum commutes).
pub fn tema(data: &[f64], period: usize) -> Vec<f64> {
    tema_pass(data, period, &mut ())
}

/// Batch kernel publishing its terminal recurrence states.
pub fn tema_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    if period == 1 {
        return tema_pass_with::<false, true, S>(data, period, states);
    }
    let out = tema_pass_with::<false, false, S>(data, period, states);
    // an overflow stays in the cascade for good: the last value tells it
    if out.last().is_none_or(|v| v.is_finite()) {
        return out;
    }
    drop(out);
    states.restart();
    tema_pass_with::<true, false, S>(data, period, states)
}

/// [`tema_pass`] with its EMA weight and overflow strategy selected before the loop.
#[inline(always)]
fn tema_pass_with<const TESTED: bool, const IDENTITY: bool, S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let k = ema_k(period);
    let step = |prev: f64, x: f64| {
        if IDENTITY { smoothing::ema_identity(x) }
        else if TESTED { smoothing::ema_blend(prev, x, k) }
        else { smoothing::ema_blend_plain(prev, x, k) }
    };
    let Some((lookback, e)) = kernels::cascade_warmup_f64::<3>(data, period, false, step) else {
        return out;
    };
    if S::CAPTURE { out.truncate(lookback); out.push(tema_of(e[0], e[1], e[2])); }
    else { out[lookback] = tema_of(e[0], e[1], e[2]); }
    let (mut e0, mut e1, mut e2) = (e[0], e[1], e[2]);
    states.record_sized(lookback, n, e.len(), |out| out.extend_from_slice(&e));
    macro_rules! cascade_value { ($input:expr) => {{ e0 = step(e0, $input); e1 = step(e1, e0); e2 = step(e2, e1); tema_of(e0, e1, e2) }}; }
    if !S::CAPTURE {
        for i in (lookback + 1)..n {
            out[i] = cascade_value!(data[i]);
        }
    } else {
        // A span runs the numerical kernel without publication bookkeeping. Only
        // requested anchors and the terminal rows serialize continuation state.
        let mut start = lookback + 1;
        while start < n {
            let end = states.next_end(start + 1, n);
            out.extend(data[start..end].iter().map(|&input| cascade_value!(input)));
            states.record_sized(end - 1, n, 3, |out| out.extend_from_slice(&[e0, e1, e2]));
            start = end;
        }
    }
    out
}

/// Triangular moving average (TA-Lib TRIMA): a double SMA whose net weights rise to
/// the window centre then fall. Since convolution commutes, the two SMA windows are
/// `((n+1)/2, (n+1)/2)` for odd `n` and `(n/2, n/2+1)` for even `n` (either order).
/// Row 0 is at absolute position `origin`. Lookback `period-1`.
pub fn trima(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    trima_pass(data, period, origin, &mut ())
}

/// Value-only storage for TRIMA, including the composed fallback when needed.
#[doc(hidden)]
pub fn trima_workset(rows: usize, period: usize, source: Option<&[f64]>) -> crate::raw::KernelWorkset {
    use crate::raw::KernelWorkset;
    use volas_numeric::ieee::lsb_msb_exponent;

    let output = KernelWorkset::buffer::<f64>(rows);
    if period <= 1 || period > rows { return output; }
    let (inner, outer) = trima_windows(period);
    let fused = output.then(KernelWorkset::buffer::<f64>(outer));
    let exact = source.is_some_and(|values| {
        let mut low = i32::MAX;
        let mut high = i32::MIN;
        for &value in values {
            if !value.is_finite() { return false; }
            if let Some((lsb, msb)) = lsb_msb_exponent(value) {
                low = low.min(lsb);
                high = high.max(msb);
            }
        }
        if low > high { return true; }
        // Bound the sums before their outgoing term is removed. The inner
        // quotient can lose at most log2(inner) bits of exponent before its
        // significand is rounded. Two sum words hold the outer lattice.
        let inner_bits = inner.saturating_add(1).ilog2() as i32 + 1;
        let outer_bits = outer.saturating_add(1).ilog2() as i32 + 1;
        let mean_lsb = low - inner_bits - 53;
        let outer_top = high + outer_bits + 1;
        high + inner_bits - low < 53
            && mean_lsb >= -1022
            && outer_top <= 1022
            && outer_top - mean_lsb < 100
    });
    crate::raw::KernelWorkset {
        retained_bytes: output.retained_bytes,
        peak_bytes: if exact { fused.peak_bytes } else { fused.peak_bytes.max(output.then(output).peak_bytes) },
    }
}

volas_numeric::fma_dispatch! {
/// Fused TRIMA batch pass with terminal-state publication.
pub fn trima_pass[S: crate::pass::StateSink](data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    if period == 1 {
        return kernels::sma_pass(data, 1, origin, states);
    }
    // Skip a leading-NaN warm-up prefix (see `wma`).
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if start > 0 {
        if S::CAPTURE { return trima_composed(data, period, origin, states); }
        let sub = trima_pass(&data[start..], period, origin + start, states);
        if sub.len() != n - start { return Vec::new(); }
        let Some(mut out) = crate::pass::scratch(states, n, sub.capacity() as u128 * 8) else { return Vec::new(); };
        out.resize(start, f64::NAN);
        out.extend(sub);
        return out;
    }
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let (a, b) = trima_windows(period);
    let af = a as f64;
    let bf = b as f64;
    let mut sum1 = Csum::default();
    let mut sum2 = Csum::default();
    let mut numerator = Csum::default();
    let mut reproject = false;
    let mut clean = true;
    let Some(mut ring) = crate::pass::scratch(states, b, out.capacity() as u128 * 8) else { return Vec::new(); };
    ring.resize(b, 0.0);
    let mut slot = 0usize;
    let mut inner_cnt = 0usize;
    // The delayed sum supplies the lagging slide in the continuation state.
    let mut ahead = Csum::default();
    let mut ahead_bad = 0usize;
    let delayed = |j: usize| if j + 1 >= b { data[j + 1 - b] } else { f64::NAN };
    for i in 0..n {
        // Reuse the inner numerator already maintained by each slide. A
        // checkpoint also needs the partial convolution before warm-up ends.
        if i >= if S::CAPTURE { b } else { period } {
            numerator.sub_sum(&ahead);
        }
        for (j, enter) in [(i, true), (i.wrapping_sub(a), false)] {
            if !enter && i < a {
                continue;
            }
            let x = delayed(j);
            match (crate::missing::is_nan(x), enter) {
                (false, true) => ahead.add(x),
                (false, false) => ahead.sub(x),
                (true, true) => ahead_bad += 1,
                (true, false) => ahead_bad -= 1,
            }
        }
        if clean && i + 1 >= a && !ahead.is_exact() {
            ahead = Csum::of((i + 1 - a..=i).map(delayed).filter(|x| !crate::missing::is_nan(*x)));
            clean &= ahead.is_exact();
        }
        sum1.add(data[i]);
        if i >= a {
            sum1.sub(data[i - a]);
        }
        if !sum1.is_exact() && i + 1 >= a {
            clean &= sum1.value().is_finite();
            if clean {
                sum1 = Csum::of(data[i + 1 - a..=i].iter().copied());
                clean &= sum1.is_exact();
            }
        }
        if !clean {
            break;
        }
        if S::CAPTURE || i + 1 >= a {
            numerator.add_sum(&sum1);
        }
        if i + 1 >= a {
            let inner = sum1.mean(af);
            sum2.add(inner);
            if inner_cnt >= b {
                sum2.sub(ring[slot]); // the inner mean leaving the outer window
            }
            ring[slot] = inner;
            slot += 1;
            if slot == b {
                slot = 0;
            }
            inner_cnt += 1;
            if !sum2.is_exact() && i + 1 >= b {
                clean &= sum2.value().is_finite();
                if clean {
                    // the window's inner means, oldest first (fewer than `b` at the start)
                    let m = inner_cnt.min(b);
                    sum2 = Csum::of((0..m).map(|k| ring[(slot + b - m + k) % b]));
                    clean &= sum2.is_exact();
                }
            }
            if !clean {
                break;
            }
            if inner_cnt >= b {
                let rounded = sum2.mean(bf);
                out[i] = rounded;
                if rounded.abs() <= f64::MIN_POSITIVE {
                    if numerator.is_exact() {
                        out[i] = TrimaNumerator::correct_narrow(numerator, rounded, a, b);
                    } else if S::CAPTURE {
                        clean = false;
                        break;
                    } else {
                        reproject = true;
                    }
                }
            }
        }
        states.record_sized(i, n, TRIMA_STATE_WORDS, |out| {
            if !numerator.is_exact() || !numerator.is_finite()
                || !sum1.is_exact() || !sum1.is_finite() || !ahead.is_exact() || !ahead.is_finite()
            {
                clean = false;
                return;
            }
            Slide::append_components(out, [sum1], 0, origin + i + 1);
            Slide::append_components(out, [sum2], b.min(i + 1).saturating_sub(inner_cnt), origin + i + 1);
            Slide::append_components(out, [ahead], ahead_bad, origin + i + 1);
            TrimaNumerator::append_narrow(out, (i + 1).min(period), numerator);
        });
        if !clean { break; }
    }
    if clean && sum1.value().is_finite() && crate::guard::finite_means(&out, period - 1) {
        // Correct the existing buffer in one pass. A second output would
        // exceed the fused workset after a narrow numerator loses precision.
        if reproject {
            TrimaNumerator::new().project_rows(data, period, 0..n, &mut out);
        }
        return out;
    }
    drop(ring);
    drop(out);
    states.restart();
    // Re-run the reference composition with guarded mean read-outs. Both SMAs
    // are window-local, so a missing row only reaches windows that hold it.
    trima_composed(data, period, origin, states)
}
}

fn trima_composed<S: crate::pass::StateSink>(data: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let (a, b) = trima_windows(period);
    let (mut inner_state, mut outer_state) = (states.child(), states.child());
    let inner = kernels::sma_pass(data, a, origin, &mut inner_state);
    // the outer SMA's inner means warm up with NaN: slid from the first row, so a state
    // inside that warm-up is published too
    let mut out = if S::CAPTURE {
        kernels::sma_slid_pass(&inner, b, origin, &mut outer_state)
    } else {
        let resident = inner.capacity() as u128 * size_of::<f64>() as u128;
        outer_state.with_resident(resident, |sink| kernels::sma_internal_pass(&inner, b, origin, sink))
    };
    states.adopt_errors(&[&inner_state, &outer_state]);
    if out.len() != data.len() { return Vec::new(); }
    let live = (inner.capacity() as u128 + out.capacity() as u128) * 8;
    let projection = std::cell::RefCell::new((TrimaNumerator::new(), 0, out.as_mut_slice()));
    let project_to = |end, words: Option<&mut Vec<f64>>| {
        let mut projection = projection.borrow_mut();
        let (numerator, done, values) = &mut *projection;
        numerator.project_rows(data, period, *done..end, values);
        *done = end;
        if let Some(words) = words {
            let slides = &words[words.len() - 3 * kernels::SMA_STATE..];
            let recoverable = trima_can_restore_difference(slides);
            numerator.append(words, recoverable);
        }
    };
    if S::CAPTURE {
        // the inner slide `b − 1` rows behind: the inner SMA of the series delayed so
        let mut lag_state = states.child();
        let Some(mut delayed) = crate::pass::scratch(states, data.len(), live) else { return Vec::new(); };
        delayed.extend((0..data.len()).map(|j| trima_delayed(j, b - 1, |k| data[k])));
        let _ = kernels::sma_slid_pass(&delayed, a, origin, &mut lag_state);
        drop(delayed);
        states.compose(data.len(), &[&inner_state, &outer_state, &lag_state], TrimaNumerator::WORDS,
            |end, words| project_to(end, Some(words)));
    }
    project_to(data.len(), None);
    out
}

/// Row `j` of the series `term` delayed by `b` rows — `term(j − b)`, missing before
/// row `b` — the input of TRIMA's lagging inner slide (see [`trima_row`]), delayed by
/// one row less than the outer window.
#[inline(always)]
fn trima_delayed(j: usize, b: usize, term: impl Fn(usize) -> f64) -> f64 {
    if j >= b { term(j - b) } else { f64::NAN }
}

/// T3's arithmetic (TA-Lib `ta_T3.c`): the weighted EMA form `(k·x) + ((1 − k)·e)` of
/// its six stages ([`Weighted`] — T3's own form, not `ta_EMA.c`'s) and the
/// `vfactor`-derived combine coefficients `c1=-v³`, `c2=3(v²−c1)`, `c3=-6v²−3(v−c1)`,
/// `c4=1+3v−c1+3v²`, computed in TA-Lib's float order. The one owner for the full
/// computation, its captured state and its resumes.
#[derive(Clone, Copy)]
struct T3 {
    stage: Weighted,
    c: [f64; 4],
    vfactor: f64,
}

impl T3 {
    fn new(period: usize, vfactor: f64) -> Self {
        let v2 = vfactor * vfactor;
        let c1 = -(v2 * vfactor);
        let c2 = 3.0 * (v2 - c1);
        let c3 = -6.0 * v2 - 3.0 * (vfactor - c1);
        let c4 = 1.0 + 3.0 * vfactor - c1 + 3.0 * v2;
        T3 { stage: t3_stage(period), c: [c1, c2, c3, c4], vfactor }
    }

    /// `c1·e6 + c2·e5 + c3·e4 + c4·e3` over the stages `e = [e1..e6]`.
    #[inline(always)]
    fn combine(&self, e: &[f64; 6]) -> f64 {
        let [c1, c2, c3, c4] = self.c;
        let value = c1 * e[5] + c2 * e[4] + c3 * e[3] + c4 * e[2];
        if value.is_finite() {
            self.settle(e, value)
        } else {
            self.wide(e, value)
        }
    }

    /// The combine of finite stages whose plain arithmetic left the range: the same
    /// rule on the stages scaled into it, so its rounding is the in-range read's.
    #[cold]
    #[inline(never)]
    fn wide(&self, e: &[f64; 6], value: f64) -> f64 {
        if !self.vfactor.is_finite() || !e[2..].iter().all(|word| word.is_finite()) {
            return value;
        }
        volas_numeric::scale::rescaled([e[2], e[3], e[4], e[5]], 1, |[e3, e4, e5, e6]| {
            let scaled = [0.0, 0.0, e3, e4, e5, e6];
            let [c1, c2, c3, c4] = self.c;
            self.settle(&scaled, c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3)
        })
    }

    /// A finite combine, or the polynomial from the original factor where a tiny
    /// factor, a cancellation or a tiny result lost the rounded coefficients' bits.
    #[inline(always)]
    fn settle(&self, e: &[f64; 6], value: f64) -> f64 {
        let peak = e[2].abs().max(e[3].abs()).max(e[4].abs()).max(e[5].abs());
        let cancellation = peak != 0.0 && value.abs() <= peak * f64::from_bits((1023 - 44) << 52);
        if self.vfactor.is_finite()
            && (!t3_factor_in_range(self.vfactor) || !value.is_finite() || cancellation
                || (value != 0.0 && value.abs() < volas_numeric::algebra::WEIGHTED_FLOOR))
            && e[2..].iter().all(|word| word.is_finite())
        {
            self.polynomial(e).value()
        } else {
            value
        }
    }

    /// The linear, quadratic and cubic terms are differences of EMA stages.
    /// Keep their exact expansions through multiplication by the original v.
    #[cold]
    #[inline(never)]
    fn polynomial(&self, e: &[f64; 6]) -> Wide {
        let [_, _, e3, e4, e5, e6] = *e;
        let v = self.vfactor;
        let mut cubic = WideSum::of(e3);
        cubic.add_float_product(Wide::of(e4), Wide::of(-3.0));
        cubic.add_float_product(Wide::of(e5), Wide::of(3.0));
        cubic.add_f64(-e6);
        let mut quadratic = cubic.scaled(v);
        quadratic.add_float_product(Wide::of(e3), Wide::of(3.0));
        quadratic.add_float_product(Wide::of(e4), Wide::of(-6.0));
        quadratic.add_float_product(Wide::of(e5), Wide::of(3.0));
        let mut linear = quadratic.scaled(v);
        linear.add_float_product(Wide::of(e3), Wide::of(3.0));
        linear.add_float_product(Wide::of(e4), Wide::of(-3.0));
        let mut result = linear.scaled(v);
        result.add_f64(e3);
        result.mean(1)
    }
}

#[cold]
#[inline(never)]
pub(super) fn t3_wide_value(period: usize, vfactor: f64, e: &[f64; 6]) -> Wide {
    // The combine's own rule on the stages lowered by `2⁶⁴` (an exact scaling), so a
    // read past the range rounds as the same stages read in range.
    Wide::new(T3::new(period, vfactor).combine(&e.map(volas_numeric::scale::lower)), 64)
}

pub(super) fn t3_seed_value(period: usize, e: &[f64; 6]) -> f64 {
    T3::new(period, 0.7).combine(e)
}

impl T3 {

    /// Advance the six stages by `x` and combine them.
    #[inline(always)]
    fn advance(&self, e: &mut [f64; 6], x: f64) -> f64 {
        let stage = self.stage;
        kernels::cascade_step(e, x, move |prev: f64, x: f64| stage.step(prev, x));
        self.combine(e)
    }

    /// [`Self::advance`] with the stages' plain steps ([`Weighted::plain`]) for a
    /// proven input range.
    #[inline(always)]
    fn advance_plain(&self, e: &mut [f64; 6], x: f64) -> f64 {
        let stage = self.stage;
        kernels::cascade_step(e, x, move |prev: f64, x: f64| stage.plain(prev, x));
        self.combine(e)
    }
}

/// The step of each T3 stage over `period`: `k = 2/(period + 1)` in the weighted form.
fn t3_stage(period: usize) -> Weighted {
    Weighted::new(ema_k(period))
}

fn t3_factor_in_range(vfactor: f64) -> bool {
    vfactor == 0.0 || (f64::from_bits((1023 - 128) << 52)..=1.0).contains(&vfactor)
}

/// Tillson T3 (TA-Lib T3): `c1·e6 + c2·e5 + c3·e4 + c4·e3` over six cascaded
/// SMA-seeded EMAs in TA-Lib's arithmetic ([`T3`]). Default period 5, vfactor 0.7;
/// lookback `6·(period-1)`.
pub fn t3(data: &[f64], period: usize, vfactor: f64) -> Vec<f64> {
    t3_pass(data, period, vfactor, &mut ())
}

pub(crate) fn t3_projection(period: usize, vfactor: f64, stages: &[f64; 6]) -> f64 {
    T3::new(period, vfactor).combine(stages)
}

pub(crate) fn t3_column(
    data: &volas_core::Column, period: usize, vfactor: f64,
    options: volas_core::IndicatorOptions, budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<volas_core::Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(IndicatorKernel::Tillson { period, vfactor }, options)?.column(&[data], 0, budget)
}

/// Batch kernel publishing its terminal recurrence states.
pub fn t3_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, vfactor: f64, states: &mut S) -> Vec<f64> {
    t3_admitted_pass(data, period, vfactor, false, states)
}

/// T3 with prices known bounded when `bounded` is true.
pub fn t3_admitted_pass<S: crate::pass::StateSink>(data: &[f64], period: usize, vfactor: f64, bounded: bool, states: &mut S) -> Vec<f64> {
    // With these coefficients all the nonzero terms of the combination
    // stay normal when the stages stay in the signed input band.
    if !t3_factor_in_range(vfactor) || !smoothing::weighted_prices_in_range(data.iter().copied())
    {
        return t3_pass_with::<true, false, S>(data, period, vfactor, states);
    }
    if bounded && (0.0..=1.0).contains(&vfactor) {
        return t3_pass_with::<false, true, S>(data, period, vfactor, states);
    }
    // The same-sign input band bounds all six weighted stages. With vfactor
    // in [0, 1], the absolute coefficient sum is at most 27, so the combine
    // cannot overflow either.
    t3_pass_with::<false, false, S>(data, period, vfactor, states)
}

/// [`t3_pass`] with plain or checked stage steps and combines.
#[inline(always)]
fn t3_pass_with<const TESTED: bool, const BOUNDED: bool, S: crate::pass::StateSink>(data: &[f64], period: usize, vfactor: f64, states: &mut S) -> Vec<f64> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let t3 = T3::new(period, vfactor);
    let stage = t3.stage;
    // Single-pass lattice instead of six sequential passes: the six stages cascade
    // (stage j consumes stage j-1's *current* output) so they share one
    // staggered-warmup traversal ([`kernels::cascade_warmup`]); the steady state then
    // advances the six-deep chain per bar (TA-Lib's lattice) and emits the combine in
    // place.
    let Some((lookback, mut e)) = kernels::cascade_warmup_f64::<6>(data, period, BOUNDED, |p, x| if BOUNDED { stage.plain(p, x) } else { stage.step(p, x) }) else {
        return out;
    };
    out[lookback] = t3.combine(&e);
    states.record_sized(lookback, n, e.len(), |out| out.extend_from_slice(&e));
    for i in (lookback + 1)..n {
        let value = if TESTED { t3.advance(&mut e, data[i]) } else { t3.advance_plain(&mut e, data[i]) };
        out[i] = value;
        states.record_sized(i, n, e.len(), |out| out.extend_from_slice(&e));
    }
    out
}

/// Final DEMA state `[e0, e1]` (the two cascaded EMAs as of the last row), or `None` if
/// unseeded. Pairs with [`dema_resume`].
pub fn dema_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    let e = kernels::ema_cascade_final::<2>(data, period)?;
    Some(e.to_vec())
}

/// Resume [`dema`] from `state = [e0, e1]` over rows `[from, n)`, bit-identical to a full
/// recompute (the same `2·e0 − e1` lattice). Reads only `data[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn dema_resume(
    data: &[f64],
    period: usize,
    from: usize,
    state: &[f64; 2],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from > data.len() { return None; }
    let period = std::num::NonZeroUsize::new(period)?;
    let n = data.len();
    let mut e = [state[0], state[1]];
    out.reserve(n.saturating_sub(from));
    for &x in &data[from..n] {
        kernels::ema_cascade_step(&mut e, x, period);
        out.push(dema_of(e[0], e[1]));
    }
    Some(e.to_vec())
}

/// Final TEMA state `[e0, e1, e2]`, or `None` if unseeded. Pairs with [`tema_resume`].
pub fn tema_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    let e = kernels::ema_cascade_final::<3>(data, period)?;
    Some(e.to_vec())
}

/// Resume [`tema`] from `state = [e0, e1, e2]` over rows `[from, n)`, bit-identical to a
/// full recompute (the `3·e0 − 3·e1 + e2` lattice). Reads only `data[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn tema_resume(
    data: &[f64],
    period: usize,
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from > data.len() { return None; }
    let period = std::num::NonZeroUsize::new(period)?;
    let n = data.len();
    let mut e = [state[0], state[1], state[2]];
    out.reserve(n.saturating_sub(from));
    for &x in &data[from..n] {
        kernels::ema_cascade_step(&mut e, x, period);
        out.push(tema_of(e[0], e[1], e[2]));
    }
    Some(e.to_vec())
}

/// Final T3 state `[e0..e5]`, or `None` if unseeded. Pairs with [`t3_resume`].
pub fn t3_final_state(data: &[f64], period: usize) -> Option<Vec<f64>> {
    let stage = t3_stage(period);
    let e = if smoothing::weighted_prices_in_range(data.iter().copied()) {
        kernels::cascade_final::<6>(data, period, move |p, x| stage.plain(p, x))
    } else {
        kernels::cascade_final::<6>(data, period, move |p, x| stage.step(p, x))
    }?;
    Some(e.to_vec())
}

/// Resume [`t3`] from `state = [e0..e5]` over rows `[from, n)`, bit-identical to a full
/// recompute (the same six-deep lattice and combine, [`T3`]). Reads only `data[from..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
pub fn t3_resume(
    data: &[f64],
    period: usize,
    vfactor: f64,
    from: usize,
    state: &[f64; 6],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if period == 0 || from > data.len() { return None; }
    let t3 = T3::new(period, vfactor);
    let tail = &data[from..];
    let mut e = *state;
    out.reserve(tail.len());
    if t3_factor_in_range(vfactor) && smoothing::weighted_prices_in_range(e.into_iter().chain(tail.iter().copied())) {
        out.extend(tail.iter().map(|&x| t3.advance_plain(&mut e, x)));
    } else {
        out.extend(tail.iter().map(|&x| t3.advance(&mut e, x)));
    }
    Some(e.to_vec())
}


/// Scalar single-row twin of [`dema_resume`]: the value at `row` from `state = [e0, e1]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (same `ema_cascade_step`
/// lattice + `2·e0 − e1` combine). The carried `state` is as-of `row-1`; the cascade as
/// of `row` is written into `next`.
pub fn dema_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let period = std::num::NonZeroUsize::new(period)?;
    let (Ok(st), Ok(e)) = (<[f64; 2]>::try_from(state), <&mut [f64; 2]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    kernels::ema_cascade_step(e, x, period);
    Some(dema_of(e[0], e[1]))
}

/// Scalar single-row twin of [`tema_resume`]: the value at `row` from `state = [e0, e1, e2]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (same `ema_cascade_step`
/// lattice + `3·e0 − 3·e1 + e2` combine). The carried `state` is as-of `row-1`; the
/// cascade as of `row` is written into `next`.
pub fn tema_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let period = std::num::NonZeroUsize::new(period)?;
    let (Ok(st), Ok(e)) = (<[f64; 3]>::try_from(state), <&mut [f64; 3]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    kernels::ema_cascade_step(e, x, period);
    Some(tema_of(e[0], e[1], e[2]))
}

/// Scalar single-row twin of [`t3_resume`]: the value at `row` from `state = [e0..e5]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (the same [`T3`] lattice
/// step and combine). State is as-of `row-1`; the cascade as of `row` is written into
/// `next`.
pub fn t3_resume_one(
    data: &[f64],
    period: usize,
    vfactor: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 { return None; }
    let (Ok(st), Ok(e)) = (<[f64; 6]>::try_from(state), <&mut [f64; 6]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    Some(T3::new(period, vfactor).advance(e, x))
}


/// TRIMA's two SMA windows `(a, b)` for `period` (see [`trima`]).
pub(super) fn trima_windows(period: usize) -> (usize, usize) {
    if period % 2 == 1 {
        let m = period.div_ceil(2);
        (m, m)
    } else {
        let m = period / 2;
        (m, m + 1)
    }
}

/// How many input rows before the current one a [`trima`] step reads: the row leaving
/// its lagging inner slide, `a + b − 1 = period` rows back — the row an SMA over the
/// whole period drops (see [`trima_row`]).
pub(crate) fn trima_reach(period: usize) -> usize {
    period
}

/// [`trima`]'s state after the rows of `data` (row 0 at absolute position `origin`).
pub fn trima_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    super::MaStage::new(period, 5)?.state(data.len(), origin, |j| data[j])
}

#[doc(hidden)]
pub fn dema_state_admits(state: &[f64]) -> bool { state.len() == 2 && state.iter().all(|w| w.is_finite()) }
#[doc(hidden)]
pub fn tema_state_admits(state: &[f64]) -> bool { state.len() == 3 && state.iter().all(|w| w.is_finite()) }
#[doc(hidden)]
pub fn t3_state_admits(state: &[f64]) -> bool { state.len() == 6 && state.iter().all(|w| w.is_finite()) }
#[doc(hidden)]
pub fn trima_state_admits(period: usize, state: &[f64]) -> bool {
    super::MaStage::new(period, 5).is_some_and(|stage| stage.admits_state(state))
}

/// One row of [`trima`] at `row`, from `state` into `next`.
pub fn trima_step(data: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= data.len() {
        return None;
    }
    if period == 1 {
        return trima_identity_step(data, row, state, next);
    }
    trima_row(period, row, &|j| data[j], state, next)
}

#[inline(never)]
fn trima_identity_step(data: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    kernels::sma_step(1, row, |j| data[j], state, next)
}

#[cfg(test)]
mod publication_tests;
