use volas_numeric::wide::Wide;

use crate::missing;
use crate::raw::kernels;

/// Which MIKE support / resistance line to emit.
#[derive(Clone, Copy, Debug)]
pub enum MikeLine {
    WeakR,
    MidR,
    StrongR,
    WeakS,
    MidS,
    StrongS,
}

/// Fallible workspace-admitted version of [`mike_with`].
pub(crate) fn mike_in(
    high: &[f64], low: &[f64], close: &[f64], n: usize, line: MikeLine, complete: bool,
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return workspace.vec(0); }
    let start = n.saturating_sub(1).min(high.len());
    let complete = complete && (1..=high.len()).contains(&n);
    let (hh, ll) = match line {
        MikeLine::WeakR => (Vec::new(), kernels::rolling_min_in(low, n, workspace)?),
        MikeLine::WeakS => (kernels::rolling_max_in(high, n, workspace)?, Vec::new()),
        _ => kernels::rolling_max_min_in(high, low, n, workspace, 0)?,
    };
    let live = (hh.capacity() + ll.capacity()) as u128 * size_of::<f64>() as u128;
    let both = |i| [hh[i], ll[i]];
    match line {
        MikeLine::WeakR => mike_level([high, low, close], start, complete, |i| [0.0, ll[i]], [2., 2., 2., 0., -3.], line, workspace, live),
        MikeLine::MidR => mike_level([high, low, close], start, complete, both, [1., 1., 1., 3., -3.], line, workspace, live),
        MikeLine::StrongR => mike_strong(&hh, &ll, n, workspace, live),
        MikeLine::WeakS => mike_level([high, low, close], start, complete, |i| [hh[i], 0.0], [2., 2., 2., -3., 0.], line, workspace, live),
        MikeLine::MidS => mike_level([high, low, close], start, complete, both, [1., 1., 1., -3., 3.], line, workspace, live),
        MikeLine::StrongS => mike_strong(&ll[..hh.len()], &hh, n, workspace, live),
    }
}

#[allow(clippy::too_many_arguments)]
fn mike_level(
    [high, low, close]: [&[f64]; 3], start: usize, complete: bool,
    extremes: impl Fn(usize) -> [f64; 2], weights: [f64; 5], line: MikeLine,
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>, _live: u128,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    let n = high.len();
    let mut out = workspace.vec(n)?;
    let prefix = start.min(n);
    for _ in 0..prefix {
        out.try_push(f64::NAN, workspace)?;
    }
    for i in prefix..n {
        let [a, b] = extremes(i);
        let values = [high[i], low[i], close[i], a, b];
        let val = if values.iter().all(|&value| value == 0.0) {
            let typical = (values[0] + values[1] + values[2]) / 3.0;
            match line {
                MikeLine::WeakR => typical + (typical - b),
                MikeLine::MidR => typical + (a - b),
                MikeLine::WeakS => typical - (a - typical),
                MikeLine::MidS => typical - (a - b),
                MikeLine::StrongR | MikeLine::StrongS => unreachable!(),
            }
        } else {
            super::super::trend::finite_linear::project_with(values, weights, 3.0, complete)
        };
        out.try_push(val, workspace)?;
    }
    Ok(out)
}

/// A strong MIKE line: double one extreme and subtract the other. Keep the
/// ordinary loop vectorizable and fit the operands only for non-finite outputs.
fn mike_strong(
    first: &[f64], second: &[f64], period: usize,
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>, _live: u128,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    let n = first.len();
    let start = period.saturating_sub(1).min(n);
    let mut finite = missing::Finiteness::default();
    let mut out = workspace.vec(n)?;
    for _ in 0..start {
        out.try_push(f64::NAN, workspace)?;
    }
    for (&a, &b) in first[start..].iter().zip(&second[start..n]) {
        let value = mike_strong_value(a, b);
        finite.record(value);
        out.try_push(value, workspace)?;
    }
    if !finite.all_finite() {
        volas_numeric::algebra::settle(out.as_mut_slice(), start, |i| volas_numeric::algebra::fitted_value::<3, 2>(
            [first[i], second[i]], |[a, b]| mike_strong_value(a, b)));
    }
    Ok(out)
}

#[inline(always)]
pub(super) fn mike_strong_value(a: f64, b: f64) -> f64 {
    2.0 * a - b
}

/// Shift a series forward in place by `k` bars: `out[i] = x[i-k]` (NaN for the first `k`).
/// Used to displace Ichimoku's leading spans to the bar where they are read (a causal,
/// leading-NaN line — the future projection beyond the data is a charting concern, not a
/// value one).
fn shift_forward_in_place(buf: &mut [f64], k: usize) {
    let n = buf.len();
    if k == 0 || n == 0 {
        return;
    }
    if k >= n {
        buf.fill(f64::NAN);
        return;
    }
    buf.copy_within(..n - k, k);
    buf[..k].fill(f64::NAN);
}

/// Which Ichimoku line to emit.
#[derive(Clone, Copy, Debug)]
pub enum IchimokuLine {
    Tenkan,
    Kijun,
    SenkouA,
    SenkouB,
    Chikou,
}

/// Ichimoku Cloud. Tenkan = `(HH_t + LL_t)/2`, Kijun = `(HH_k + LL_k)/2`; Senkou A =
/// `(Tenkan+Kijun)/2` and Senkou B = `(HH_sb + LL_sb)/2`, each displaced forward `kijun`
/// bars to the bar where they apply; Chikou = the close (the lagging span — plotted `kijun`
/// bars back, returned causally so it never depends on a future bar). Source: StockCharts /
/// Fidelity — Ichimoku Cloud.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ichimoku_in(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    tenkan: usize,
    kijun: usize,
    senkou_b: usize,
    line: IchimokuLine,
    complete: bool,
    workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return workspace.vec(0); }
    let mut midpoint = |period| -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
        let (mut out, ll) = kernels::rolling_max_min_in(high, low, period, workspace, 0)?;
        for (h, l) in out.iter_mut().zip(ll) {
            *h = volas_numeric::algebra::midpoint(*h, l);
        }
        crate::buf::admit_f64_vec(out, workspace)
    };
    match line {
        IchimokuLine::Tenkan => midpoint(tenkan),
        IchimokuLine::Kijun => midpoint(kijun),
        IchimokuLine::SenkouA => {
            let (mut th, tl) = kernels::rolling_max_min_in(high, low, tenkan, workspace, 0)?;
            let live = (th.capacity() + tl.capacity()) as u128 * size_of::<f64>() as u128;
            let (kh, kl) = kernels::rolling_max_min_in(high, low, kijun, workspace, live)?;
            for (i, high) in th.iter_mut().enumerate() {
                *high = mean_of_four_extrema([*high, tl[i], kh[i], kl[i]]);
            }
            drop((tl, kh, kl));
            shift_forward_in_place(&mut th, kijun);
            crate::buf::admit_f64_vec(th, workspace)
        }
        IchimokuLine::SenkouB => {
            let mut out = midpoint(senkou_b)?;
            shift_forward_in_place(out.as_mut_slice(), kijun);
            Ok(out)
        }
        IchimokuLine::Chikou => missing::map_terms_in(close.len(), 0, complete, workspace, |i| [close[i]], |_, [c]| c),
    }
}

#[inline]
fn mean_of_four_extrema([a, b, c, d]: [f64; 4]) -> f64 {
    let (a_hi, a_lo) = volas_numeric::ieee::two_sum(a, b);
    let (b_hi, b_lo) = volas_numeric::ieee::two_sum(c, d);
    let (hi, lo) = volas_numeric::ieee::two_sum(a_hi, b_hi);
    if a_lo == 0.0 && b_lo == 0.0 && lo == 0.0 && hi.is_finite() {
        return hi * 0.25;
    }
    if ![a, b, c, d].iter().all(|x| x.is_finite()) {
        return volas_numeric::algebra::midpoint(
            volas_numeric::algebra::midpoint(a, b),
            volas_numeric::algebra::midpoint(c, d),
        );
    }
    exact_mean_of_four(a, b, c, d)
}

#[cold]
#[inline(never)]
fn exact_mean_of_four(a: f64, b: f64, c: f64, d: f64) -> f64 {
    volas_numeric::wide::FixedWide::<4>::from_f64_terms([a, b, c, d]).divided_by_wide(Wide::of(4.0))
}
