//! The KDJ stochastic oscillator (`k` / `d` / `j` lines) and its append-resume
//! state — split out of `oscillators` to keep each indicator file focused.


use super::oscillators::rsv_value;
use crate::raw::kernels::{self, canonical_zero};
use crate::raw::smoothing::{self, Weighted};

/// KDJ's RSV: [`rsv_value`] over each `period_rsv`-bar window, and — before the first
/// full window — over the bars available so far (the 通达信 convention for KDJ, a
/// China-origin indicator: `LLV` / `HHV` of fewer bars than the period reduce what there
/// is). So %K is seeded from real RSVs, never from a warm-up placeholder.
fn kdj_rsv(high: &[f64], low: &[f64], close: &[f64], period_rsv: usize) -> Vec<f64> {
    let llv = kernels::rolling_min(low, period_rsv);
    let mut rsv = kernels::rolling_max(high, period_rsv);
    let n = close.len();
    rsv.truncate(n);
    let warm = period_rsv.saturating_sub(1).min(n);
    let (mut hh, mut ll) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..warm {
        // A partial window: NaN marks a previously missing input; ±inf are
        // extrema identities until a real input replaces them.
        hh = if hh.is_nan() || high[i].is_nan() { f64::NAN } else { hh.max(high[i]) };
        ll = if ll.is_nan() || low[i].is_nan() { f64::NAN } else { ll.min(low[i]) };
        rsv[i] = rsv_value(close[i], canonical_zero(hh), canonical_zero(ll));
    }
    for ((h, &l), &c) in rsv[warm..n].iter_mut().zip(&llv[warm..n]).zip(&close[warm..]) {
        *h = rsv_value(c, *h, l);
    }
    rsv
}

/// KDJ %K line.
pub fn kdj_k(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period_rsv: usize,
    period_k: usize,
    init: f64,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let rsv = kdj_rsv(high, low, close, period_rsv);
    kernels::ewma_with_init(&rsv, period_k, init)
}

/// KDJ %D line.
pub fn kdj_d(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period_rsv: usize,
    period_k: usize,
    period_d: usize,
    init: f64,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let rsv = kdj_rsv(high, low, close, period_rsv);
    let k = kernels::ewma_with_init(&rsv, period_k, init);
    kernels::ewma_with_init(&k, period_d, init)
}

/// KDJ %J line (`3K - 2D`).
pub fn kdj_j(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period_rsv: usize,
    period_k: usize,
    period_d: usize,
    init: f64,
) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let rsv = kdj_rsv(high, low, close, period_rsv);
    let k = kernels::ewma_with_init(&rsv, period_k, init);
    let d = kernels::ewma_with_init(&k, period_d, init);
    let mut out = k;
    for (k, d) in out.iter_mut().zip(d) { *k = kdj_j_value(*k, d); }
    out
}

#[inline(always)]
pub(crate) fn kdj_j_value(k: f64, d: f64) -> f64 {
    let project = |[k, d]: [f64; 2]| 3.0 * k - 2.0 * d;
    let value = project([k, d]);
    if value.is_finite() { value } else { volas_numeric::scale::widened([k, d], 1, project) }
}

/// The KDJ line a resume emits: %K, %D, or %J (`3K - 2D`).
#[derive(Clone, Copy)]
pub enum KdjLine {
    K,
    D,
    J,
}

/// Final KDJ recursive state after a full compute: `[k_last]` for `.k`, `[k_last, d_last]`
/// for `.d` / `.j` (the ⅓-weight SMA-smoothed %K and %D as of the last row). RSV is
/// finite-memory (a `period_rsv` window), so it is NOT carried — a [`kdj_resume`] recomputes
/// it from the windowed high/low/close tail. `want_d` also carries `d_last` (needed by
/// `.d` / `.j`). `None` for an empty series.
#[allow(clippy::too_many_arguments)]
pub fn kdj_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period_rsv: usize,
    period_k: usize,
    period_d: usize,
    init: f64,
    want_d: bool,
) -> Option<Vec<f64>> {
    let n = close.len();
    if n == 0 || period_rsv == 0 || period_k == 0 || period_d == 0 || high.len() != n || low.len() != n {
        return None;
    }
    let rsv = kdj_rsv(high, low, close, period_rsv);
    let k = kernels::ewma_with_init(&rsv, period_k, init);
    if !want_d {
        return Some(vec![k[n - 1]]);
    }
    let d = kernels::ewma_with_init(&k, period_d, init);
    Some(vec![k[n - 1], d[n - 1]])
}

/// Resume a KDJ `line` from `state` (`[k_last]` for `.k`, `[k_last, d_last]` for `.d`/`.j`,
/// as of row `from - 1`) over rows `[from, n)` — bit-identical to a full recompute. The %K /
/// %D SMA recurrences continue from the carried values (past the `init` seed) using the same
/// `base·prev + alpha·x` step as [`kernels::ewma_with_init`], while RSV is recomputed over the
/// windowed `high/low/close` tail `[from - period_rsv + 1, n)` (a windowed min/max gives the
/// identical value to the full series). `None` when there is not a full RSV window before
/// `from` (`from + 1 < period_rsv`), any period is zero, `from` is out of range, or
/// the state has a different shape.
#[allow(clippy::too_many_arguments)]
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn kdj_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period_rsv: usize,
    period_k: usize,
    period_d: usize,
    line: KdjLine,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let n = close.len();
    let expected = if matches!(line, KdjLine::K) { 1 } else { 2 };
    if period_rsv == 0 || period_k == 0 || period_d == 0 || from == 0 || from > n
        || from < period_rsv - 1 || state.len() != expected
        || high.len() != n || low.len() != n
    {
        return None;
    }
    let lo = from + 1 - period_rsv;
    // RSV over [from, n): compute on the windowed tail, then drop its `period_rsv - 1` warm-up.
    let rsv = kdj_rsv(&high[lo..n], &low[lo..n], &close[lo..n], period_rsv);
    let skip = from - lo; // == period_rsv - 1
    let tail = &rsv[skip..];
    let weights = [period_k, period_d].map(|p| Weighted::new(1.0 / p as f64));
    if smoothing::weighted_prices_in_range(state.iter().chain(tail).copied()) {
        Some(smooth_tail(tail, line, state, weights, Weighted::plain, out))
    } else {
        Some(smooth_tail(tail, line, state, weights, Weighted::underflow_checked, out))
    }
}

#[inline(always)]
fn smooth_tail(
    tail: &[f64], line: KdjLine, state: &[f64], [k_weight, d_weight]: [Weighted; 2],
    smooth: impl Fn(Weighted, f64, f64) -> f64, out: &mut Vec<f64>,
) -> Vec<f64> {
    let mut k_prev = state[0];
    out.reserve(tail.len());
    match line {
        KdjLine::K => {
            for &r in tail {
                k_prev = smooth(k_weight, k_prev, r);
                out.push(k_prev);
            }
            vec![k_prev]
        }
        KdjLine::D | KdjLine::J => {
            let mut d_prev = state[1];
            let is_j = matches!(line, KdjLine::J);
            for &r in tail {
                k_prev = smooth(k_weight, k_prev, r);
                d_prev = smooth(d_weight, d_prev, k_prev);
                out.push(if is_j {
                    kdj_j_value(k_prev, d_prev)
                } else {
                    d_prev
                });
            }
            vec![k_prev, d_prev]
        }
    }
}

#[doc(hidden)]
pub fn kdj_state_admits(want_d: bool, state: &[f64]) -> bool {
    state.len() == if want_d { 2 } else { 1 } && state.iter().all(|w| w.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    /// KDJ `.k` / `.d` / `.j` resumes, fed the carried %K (and %D) of a full compute over the
    /// head, reproduce the tail of a full compute over the whole input — bit-for-bit. RSV is
    /// recomputed from the windowed tail (a windowed min/max equals the full-series value),
    /// and the ⅓-weight %K/%D SMA recurrences continue from the carried values — so, unlike
    /// the windowed-SMA stochrsi `.d`, every KDJ line is exact.
    #[test]
    fn kdj_resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(150);
        let (p, pk, pd, init) = (9usize, 3usize, 3usize, 50.0);
        let k_full = kdj_k(&high, &low, &close, p, pk, init);
        let d_full = kdj_d(&high, &low, &close, p, pk, pd, init);
        let j_full = kdj_j(&high, &low, &close, p, pk, pd, init);
        // `from` spans the first row a full RSV window exists (`p - 1`) through a generic
        // large offset; the carried %K/%D continue the recursion past the dropped head.
        for &from in &[p - 1, p, 30, 80, 149] {
            // `.k` carries just [%K].
            let st_k = kdj_final_state(
                &high[..from],
                &low[..from],
                &close[..from],
                p,
                pk,
                pd,
                init,
                false,
            )
            .unwrap();
            assert_eq!(st_k.len(), 1, "kdj.k carries [%K]");
            let mut tail = Vec::new();
            let ret = kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::K, from, &st_k, &mut tail).unwrap();
            assert_bits(&tail, &k_full[from..], "kdj.k");
            assert_eq!(ret.len(), 1);

            // `.d` / `.j` carry [%K, %D].
            let st_d = kdj_final_state(
                &high[..from],
                &low[..from],
                &close[..from],
                p,
                pk,
                pd,
                init,
                true,
            )
            .unwrap();
            assert_eq!(st_d.len(), 2, "kdj.d/.j carry [%K, %D]");
            let mut tail = Vec::new();
            let ret = kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::D, from, &st_d, &mut tail).unwrap();
            assert_bits(&tail, &d_full[from..], "kdj.d");
            assert_eq!(ret.len(), 2);
            let mut tail = Vec::new();
            let _ = kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::J, from, &st_d, &mut tail).unwrap();
            assert_bits(&tail, &j_full[from..], "kdj.j");
        }
    }

    /// KDJ guards: an empty series declines the final state; a zero RSV period, a zero /
    /// out-of-range / pre-window `from`, an empty state, or a single-element state for
    /// `.d`/`.j` all decline the resume (each then falls back to the correct full recompute).
    #[test]
    fn kdj_guards_decline() {
        let (high, low, close) = ohlc(60);
        let (p, pk, pd, init) = (9usize, 3usize, 3usize, 50.0);
        let n = close.len();

        assert!(kdj_final_state(&[], &[], &[], p, pk, pd, init, false).is_none()); // empty series

        let st =
            kdj_final_state(&high[..40], &low[..40], &close[..40], p, pk, pd, init, true).unwrap();
        assert!(kdj_resume(&high, &low, &close, 0, pk, pd, KdjLine::K, 40, &st, &mut Vec::new()).is_none()); // period_rsv == 0
        assert!(kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::K, 0, &st, &mut Vec::new()).is_none()); // from == 0
        assert!(kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::K, n + 1, &st, &mut Vec::new()).is_none()); // from > n
        assert!(kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::K, p - 2, &st, &mut Vec::new()).is_none()); // from + 1 < p
        assert!(kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::K, 40, &[], &mut Vec::new()).is_none()); // empty state
        assert!(kdj_resume(&high, &low, &close, p, pk, pd, KdjLine::D, 40, &[1.0], &mut Vec::new()).is_none());
        // `.d` needs [%K, %D]
    }
}

#[cfg(test)]
mod sentinel_tests {
    use super::*;

    #[test]
    fn partial_extrema_identities_are_not_missing_inputs() {
        let high = [3.0, 4.0, 5.0, 6.0];
        let low = [1.0, 2.0, 3.0, 4.0];
        let close = [2.0, 3.0, 4.0, 5.0];
        let got = kdj_rsv(&high, &low, &close, 3);
        assert_eq!(got[0], 50.0);
        assert_eq!(got[1], (3.0 - 1.0) / (4.0 - 1.0) * 100.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut h = high;
            h[0] = bad;
            let got = kdj_rsv(&h, &low, &close, 3);
            for (i, &value) in got[..3].iter().enumerate() {
                if bad.is_nan() { assert!(value.is_nan()); }
                else { assert_eq!(value, rsv_value(close[i], h[..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max), low[0])); }
            }
            assert_eq!(got[3], 75.0);
            let mut l = low;
            l[0] = bad;
            let got = kdj_rsv(&high, &l, &close, 3);
            for (i, &value) in got[..3].iter().enumerate() {
                let expected = rsv_value(close[i], high[i], l[..=i].iter().copied().fold(f64::INFINITY, f64::min));
                if bad.is_nan() || expected.is_nan() { assert!(value.is_nan()); }
                else { assert_eq!(value, expected); }
            }
            assert_eq!(got[3], 75.0);
        }
    }
}
