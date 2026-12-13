//! MACD line / signal / histogram and their state-carry resume.


use volas_numeric::scale::ScaledState;
use crate::raw::kernels;
use crate::raw::smoothing::{self, ema_k};

/// TA-Lib's price-oscillator rule (`APO`, `PPO`, `MACD`, `MACDEXT`): the slow average is
/// the one with the longer period — when `slow < fast` the two averages, each with what
/// it carries (`T`: its MA type, or nothing), are swapped, so the line is always the
/// shorter average minus the longer one. The one owner of that rule for the MACD kernels
/// here and the directive's generic-MA oscillators.
pub fn oscillator_order<T>(fast: (usize, T), slow: (usize, T)) -> ((usize, T), (usize, T)) {
    if slow.0 < fast.0 { (slow, fast) } else { (fast, slow) }
}

/// [`oscillator_order`] of two bare periods.
fn oscillator_periods(fast: usize, slow: usize) -> (usize, usize) {
    let ((fast, ()), (slow, ())) = oscillator_order((fast, ()), (slow, ()));
    (fast, slow)
}

fn macd_line_in(
    close: &[f64],
    fast: usize,
    slow: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    // TA-Lib MACD line = fast EMA - slow EMA (SMA-seeded EMAs). Best practice: the
    // line is emitted from its natural start (the slow EMA's first valid row), not
    // delayed to the signal line's start as TA-Lib's aligned 3-output form does.
    // `ema_diff_seeded_in` fuses both EMAs into one interleaved pass (ILP over the two
    // independent recurrences) and emits the difference directly.
    kernels::ema_diff_seeded_in(close, fast, slow, workspace)
}

pub(crate) fn macd_pass(
    close: &[f64],
    fast: usize,
    slow: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let (fast, slow) = oscillator_periods(fast, slow);
    macd_line_in(close, fast, slow, workspace)
}

pub(crate) fn macd_signal_pass(
    close: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let (fast, slow) = oscillator_periods(fast, slow);
    let line = macd_line_in(close, fast, slow, workspace)?;
    if line.iter().any(|x| x.is_infinite()) {
        return macd_signal_scaled(close, line, fast, slow, signal, false, workspace);
    }
    Ok(macd_signal_line(line, signal))
}

pub(crate) fn macd_histogram_pass(
    close: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let (fast, slow) = oscillator_periods(fast, slow);
    let mut line = macd_line_in(close, fast, slow, workspace)?;
    if line.iter().any(|x| x.is_infinite()) {
        return macd_signal_scaled(close, line, fast, slow, signal, true, workspace);
    }
    let line_bytes = line.capacity() as u128 * size_of::<f64>() as u128;
    let sig = kernels::ema_seeded_in(&line, signal, &workspace.with_resident(line_bytes))?;
    for (x, s) in line.iter_mut().zip(sig) { *x -= s; }
    Ok(line)
}

/// Consume the owned line into its selected signal output. The seed and each EMA
/// step have the same source order as `ema_seeded`; the original line value is
/// read before overwriting it, so the signal needs no second column.
fn macd_signal_line(mut line: Vec<f64>, period: usize) -> Vec<f64> {
    let seed = kernels::sma_seed(&line, period);
    let start = seed.map_or(line.len(), |(i, _)| i);
    line[..start].fill(f64::NAN);
    if let Some((i, mut prev)) = seed {
        let k = ema_k(period);
        line[i] = prev;
        for value in &mut line[i + 1..] {
            let x = *value;
            prev = smoothing::ema(prev, x, k);
            *value = prev;
        }
    }
    line
}

/// The fast/slow EMA pair `(pf, ps)` as of the last row after a full MACD-line compute,
#[inline(always)]
fn macd_signal_step_row(
    st: &mut ScaledState<3>,
    x: f64,
    kf: f64,
    ks: f64,
    ksig: f64,
    histogram: bool,
) -> f64 {
    if !st.is_lowered() {
        let [pf, ps, sig] = st.values();
        let npf = smoothing::ema(pf, x, kf);
        let nps = smoothing::ema(ps, x, ks);
        let line = npf - nps;
        let nsig = smoothing::ema(sig, line, ksig);
        if nsig.is_finite() || !x.is_finite() || !(pf.is_finite() && ps.is_finite() && sig.is_finite()) {
            *st = ScaledState::plain([npf, nps, nsig]);
            return if histogram { line - nsig } else { nsig };
        }
    }
    macd_signal_step_scaled(st, x, kf, ks, ksig, histogram)
}

#[cold]
#[inline(never)]
fn macd_signal_step_scaled(
    st: &mut ScaledState<3>,
    x: f64,
    kf: f64,
    ks: f64,
    ksig: f64,
    histogram: bool,
) -> f64 {
    st.advance(|[pf, ps, sig], scale| {
        let x = x * scale;
        let pf = smoothing::ema(pf, x, kf);
        let ps = smoothing::ema(ps, x, ks);
        let line = pf - ps;
        [pf, ps, smoothing::ema(sig, line, ksig)]
    });
    macd_signal_output(st, histogram)
}

#[inline(always)]
fn macd_signal_output(st: &ScaledState<3>, histogram: bool) -> f64 {
    if histogram {
        st.read(|[pf, ps, sig]| (pf - ps) - sig)
    } else {
        st.read(|[_, _, sig]| sig)
    }
}

/// Cold path when the MACD line `fast EMA − slow EMA` exceeds `f64::MAX` on finite
/// inputs: keeps the signal seed and every prior row at unit scale until an overflow
/// actually occurs, then carries `[pf, ps, sig]` via [`ScaledState<3>`] so intermediate line
/// overflow never poisons signal or histogram and unit scale resumes after decay.
#[cold]
#[inline(never)]
fn macd_signal_scaled(
    close: &[f64],
    mut out: Vec<f64>,
    fast: usize,
    slow: usize,
    signal: usize,
    histogram: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if signal == 0 {
        out.fill(f64::NAN);
        return Ok(out);
    }
    let out_bytes = out.capacity() as u128 * size_of::<f64>() as u128;
    let spill = crate::admission::admit_wide_spill(signal, workspace, out_bytes)?;
    let (sf, mut pf) = kernels::sma_seed(close, fast).expect("infinite line implies seeded fast EMA");
    let (ss, mut ps) = kernels::sma_seed(close, slow).expect("infinite line implies seeded slow EMA");
    let (kf, ks, ksig) = (ema_k(fast), ema_k(slow), ema_k(signal));
    for &x in &close[sf + 1..=ss] {
        pf = smoothing::ema(pf, x, kf);
    }
    let mut sig_sum = volas_numeric::wide::WideExpansion::with_budget(Some(&spill));
    let mut sig_cnt = 0usize;
    let mut seed_overflow = false;
    let mut seed_idx = None;
    for (i, &x) in close.iter().enumerate().skip(ss) {
        if i > ss {
            pf = smoothing::ema(pf, x, kf);
            ps = smoothing::ema(ps, x, ks);
        }
        let diff = pf - ps;
        if !diff.is_nan() {
            if diff.is_infinite() && pf.is_finite() && ps.is_finite() {
                seed_overflow = true;
            }
            if let Err(err) = sig_sum.try_add(volas_numeric::wide::Wide::difference(pf, ps)) {
                return Err(crate::admission::spill_error(
                    workspace,
                    "MACD signal recovery",
                    err,
                ));
            }
            sig_cnt += 1;
            if sig_cnt == signal {
                seed_idx = Some(i);
                break;
            }
        }
    }
    let Some(si) = seed_idx else {
        out.fill(f64::NAN);
        return Ok(out);
    };
    let mut st = if !seed_overflow {
        let (_, sig_plain) = kernels::sma_seed(&out[..=si], signal)
            .expect("counted signal non-NaN rows");
        ScaledState::plain([pf, ps, sig_plain])
    } else {
        let sig_wide = match sig_sum.try_mean(signal) {
            Ok(v) => v,
            Err(err) => {
                return Err(crate::admission::spill_error(
                    workspace,
                    "MACD signal recovery",
                    err,
                ));
            }
        };
        let sig_val = sig_wide.value();
        if sig_val.is_finite() && pf.is_finite() && ps.is_finite() && (pf - ps).is_finite() {
            ScaledState::plain([pf, ps, sig_val])
        } else {
            ScaledState::scaled([volas_numeric::scale::lower(pf), volas_numeric::scale::lower(ps), sig_wide.at(64)], volas_numeric::scale::ScalePower::LOWERED)
        }
    };
    out[..si].fill(f64::NAN);
    out[si] = macd_signal_output(&st, histogram);
    for (dst, &x) in out[si + 1..].iter_mut().zip(&close[si + 1..]) {
        *dst = macd_signal_step_row(&mut st, x, kf, ks, ksig, histogram);
    }
    Ok(out)
}

