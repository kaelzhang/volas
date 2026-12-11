//! Sliding-window extrema kernels (van Herk / Gil-Werman block sweeps,
//! track-and-rescan tracker, and flat-run tracking).

use crate::missing;

/// An extremum's zero is `+0`. Two equal values with different bits are only `+0` and
/// `−0`, and which of them a path keeps depends on the path (the van Herk sweep, the fused
/// pair, the trackers of `hhv` and the stochastics, a per-row window — and a missing value
/// elsewhere in the series may change which one runs). Every path settles the tie here, so
/// they all give the same bits. `x + 0.0` is `x` for every other value.
#[inline(always)]
pub(crate) fn canonical_zero(x: f64) -> f64 {
    x + 0.0
}

/// Track-and-rescan sliding window extremum over a slice (latest index wins ties).
#[derive(Clone, Copy)]
pub(crate) struct SlidingExtrema {
    idx: usize,
    value: f64,
}

impl SlidingExtrema {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            idx: usize::MAX,
            value: 0.0,
        }
    }

    #[inline(always)]
    pub(crate) fn update<const IS_MAX: bool, const CHECK_NAN: bool>(
        &mut self,
        data: &[f64],
        trailing: usize,
        today: usize,
    ) -> Option<(usize, f64)> {
        let better = |cand: f64, cur: f64| if IS_MAX { cand >= cur } else { cand <= cur };
        let today_val = data[today];
        if CHECK_NAN && today_val.is_nan() {
            return None;
        }
        if self.idx == usize::MAX || self.idx < trailing {
            let window = &data[trailing..=today];
            let mut best_idx = trailing;
            let mut best = window[0];
            if CHECK_NAN && best.is_nan() {
                return None;
            }
            for (offset, &value) in window[1..].iter().enumerate() {
                if CHECK_NAN && value.is_nan() {
                    return None;
                }
                if better(value, best) {
                    best_idx = trailing + 1 + offset;
                    best = value;
                }
            }
            self.idx = best_idx;
            self.value = best;
        } else if better(today_val, self.value) {
            self.idx = today;
            self.value = today_val;
        }
        Some((self.idx, self.value))
    }
}

/// van Herk / Gil-Werman sliding window reduction (min or max) in O(n) for
/// NaN-free data: per-block prefix and suffix extrema, then each length-`period`
/// window's extremum is `reduce(suffix[start], prefix[end])`. ~3 compares per
/// element, fully sequential (cache-friendly), with no per-window rescan — so it
/// has none of the O(n·period) worst case of a track-and-rescan. `reduce` is
/// monomorphised (inlined); `ident` is its identity (`+∞` for min, `−∞` for max).
#[inline]
fn van_herk_in(
    src: &[f64],
    period: usize,
    out: &mut [f64],
    reduce: impl Fn(f64, f64) -> f64,
    ident: f64,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<()> {
    let n = src.len();
    if period == 0 || period > n {
        return Ok(());
    }
    let mut suffix = match workspace {
        Some(workspace) => workspace.alloc_vec(period, live)?,
        None => volas_core::reserve_rows(period, "van herk suffix")?,
    };
    suffix.resize(period, ident);
    let mut previous = &src[..period];
    let first = previous.iter().copied().fold(ident, &reduce);
    out[period - 1] = canonical_zero(first);
    let mut row = period;
    for block in src[period..].chunks(period) {
        let mut running = ident;
        for (slot, &value) in suffix[..period - 1]
            .iter_mut()
            .zip(previous[1..].iter())
            .rev()
        {
            running = reduce(running, value);
            *slot = running;
        }
        let mut prefix = ident;
        for (&suf, &value) in suffix.iter().zip(block.iter()) {
            prefix = reduce(prefix, value);
            out[row] = canonical_zero(reduce(prefix, suf));
            row += 1;
        }
        previous = block;
    }
    Ok(())
}

/// Fused rolling max of `high` and rolling min of `low` over `period` in a single van
/// Herk traversal. Hold only the preceding block's suffix extrema, and combine them
/// with the current block's running prefix extrema. The scratch stays proportional to
/// the period; the two output columns are written directly. A window holding a missing
/// value is NaN (the reduction itself steps
/// over it, then [`missing::blank_windows`] blanks the windows holding it). Bit-identical
/// to [`rolling_max`] and [`rolling_min`] — min/max are exact and order-independent.
pub fn rolling_max_min(high: &[f64], low: &[f64], period: usize) -> (Vec<f64>, Vec<f64>) {
    let n = high.len();
    if n != low.len() {
        return (Vec::new(), Vec::new());
    }
    let mut hh = vec![f64::NAN; n];
    let mut ll = vec![f64::NAN; n];
    if period == 0 || period > n {
        return (hh, ll);
    }
    let mut suffix = vec![(f64::NEG_INFINITY, f64::INFINITY); period];
    rolling_max_min_into(high, low, period, &mut hh, &mut ll, &mut suffix);
    (hh, ll)
}

/// Fallible workspace-admitted version of [`rolling_max_min`].
pub(crate) fn rolling_max_min_in(
    high: &[f64],
    low: &[f64],
    period: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<(Vec<f64>, Vec<f64>)> {
    let n = high.len();
    if n != low.len() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut hh = match workspace {
        Some(workspace) => workspace.alloc_vec(n, live)?,
        None => volas_core::reserve_rows(n, "rolling extrema high")?,
    };
    let hh_live = live.saturating_add(hh.capacity() as u128 * size_of::<f64>() as u128);
    let mut ll = match workspace {
        Some(workspace) => workspace.alloc_vec(n, hh_live)?,
        None => volas_core::reserve_rows(n, "rolling extrema low")?,
    };
    hh.resize(n, f64::NAN);
    ll.resize(n, f64::NAN);
    if period == 0 || period > n {
        return Ok((hh, ll));
    }
    let both_live = hh_live.saturating_add(ll.capacity() as u128 * size_of::<f64>() as u128);
    let mut suffix = match workspace {
        Some(workspace) => workspace.alloc_vec(period, both_live)?,
        None => volas_core::reserve_rows(period, "rolling extrema suffix")?,
    };
    suffix.resize(period, (f64::NEG_INFINITY, f64::INFINITY));
    rolling_max_min_into(high, low, period, &mut hh, &mut ll, &mut suffix);
    Ok((hh, ll))
}

pub(in crate::raw) fn rolling_max_min_into(
    high: &[f64],
    low: &[f64],
    period: usize,
    hh: &mut [f64],
    ll: &mut [f64],
    suffix: &mut [(f64, f64)],
) {
    rolling_extrema(high, low, period, suffix, |row, max, min| {
        hh[row] = max;
        ll[row] = min;
    });
    missing::blank_windows(hh, high, period);
    missing::blank_windows(ll, low, period);
}

/// Visit each full window's extrema before the caller applies its missing-value rule.
pub(in crate::raw) fn rolling_extrema(
    high: &[f64],
    low: &[f64],
    period: usize,
    suffix: &mut [(f64, f64)],
    mut emit: impl FnMut(usize, f64, f64),
) {
    let identity = (f64::NEG_INFINITY, f64::INFINITY);
    let merge = |(max, min): (f64, f64), (h, l)| (max.max(h), min.min(l));
    // At a block's last row the window lies entirely in that block.
    // The final suffix slot stays at the identity to cover that case.
    let mut previous = (&high[..period], &low[..period]);
    let (max, min) = previous
        .0
        .iter()
        .copied()
        .zip(previous.1.iter().copied())
        .fold(identity, merge);
    emit(period - 1, canonical_zero(max), canonical_zero(min));
    let mut row = period;
    for (high, low) in high[period..]
        .chunks(period)
        .zip(low[period..].chunks(period))
    {
        let preceding = previous.0[1..]
            .iter()
            .copied()
            .zip(previous.1[1..].iter().copied());
        let mut running = identity;
        for (slot, prices) in suffix[..period - 1].iter_mut().zip(preceding).rev() {
            running = merge(running, prices);
            *slot = running;
        }
        let mut prefix = identity;
        let prices = high.iter().copied().zip(low.iter().copied());
        for (&suffix, prices) in suffix.iter().zip(prices) {
            prefix = merge(prefix, prices);
            let (max, min) = merge(prefix, suffix);
            emit(row, canonical_zero(max), canonical_zero(min));
            row += 1;
        }
        previous = (high, low);
    }
}

/// A rolling extremum (`reduce` / its identity `ident`) over `period`: the O(n) van Herk
/// sweep, its zero made `+0` ([`canonical_zero`]), then every window holding a missing
/// value blanked (each window's prefix / suffix reads only its own rows, so a missing
/// value reaches only those windows). A strided view is gathered first. Inlined into
/// [`rolling_min`] / [`rolling_max`] (the hot-path gate counts their bodies).
#[inline(always)]
fn rolling_extremum_in(
    data: &[f64],
    period: usize,
    reduce: impl Fn(f64, f64) -> f64,
    ident: f64,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let mut result = match workspace {
        Some(workspace) => workspace.alloc_vec(n, 0)?,
        None => volas_core::reserve_rows(n, "rolling extremum output")?,
    };
    result.resize(n, f64::NAN);
    if period == 0 || period > n {
        return Ok(result);
    }
    let live = result.capacity() as u128 * std::mem::size_of::<f64>() as u128;
    let src = data;
    let dst = &mut result;
    van_herk_in(src, period, dst, reduce, ident, workspace, live)?;
    missing::blank_windows(dst, src, period);
    Ok(result)
}

/// Rolling minimum over `period` admitted under `workspace`.
pub(crate) fn rolling_min_in(
    data: &[f64],
    period: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    rolling_extremum_in(data, period, f64::min, f64::INFINITY, workspace)
}

/// Rolling maximum over `period` admitted under `workspace`.
pub(crate) fn rolling_max_in(
    data: &[f64],
    period: usize,
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    rolling_extremum_in(data, period, f64::max, f64::NEG_INFINITY, workspace)
}

/// Rolling minimum over `period` (NaN while the window holds a missing value).
///
/// O(n) van Herk sliding extremum — no deque, no indirect reads, and unlike a
/// track-and-rescan it never degrades to O(n·period).
#[cfg(test)]
pub fn rolling_min(data: &[f64], period: usize) -> Vec<f64> {
    rolling_min_in(data, period, None).expect("rolling min within host budget")
}

/// Rolling maximum over `period` (NaN while the window holds a missing value) — the
/// mirror of [`rolling_min`].
#[cfg(test)]
pub fn rolling_max(data: &[f64], period: usize) -> Vec<f64> {
    rolling_max_in(data, period, None).expect("rolling max within host budget")
}

/// Length of the trailing run of equal finite values, capped at the window.
#[inline(always)]
pub(crate) fn flat_run_length(data: &[f64], row: usize, previous: usize, period: usize) -> usize {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_statistic_work(1);
    let value = data[row];
    if !value.is_finite() {
        0
    } else if previous != 0 && row > 0 && {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        value.to_bits() == data[row - 1].to_bits()
    } {
        previous.saturating_add(1).min(period)
    } else {
        1
    }
}
