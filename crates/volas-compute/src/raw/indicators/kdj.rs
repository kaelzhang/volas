//! The KDJ stochastic oscillator (`k` / `d` / `j` lines) and its append-resume
//! state — split out of `oscillators` to keep each indicator file focused.



#[cfg(test)]
use super::oscillators::rsv_value;
#[cfg(test)]
use crate::raw::kernels::{self, canonical_zero};
/// KDJ's RSV: [`rsv_value`] over each `period_rsv`-bar window, and — before the first
/// full window — over the bars available so far (the 通达信 convention for KDJ, a
/// China-origin indicator: `LLV` / `HHV` of fewer bars than the period reduce what there
/// is). So %K is seeded from real RSVs, never from a warm-up placeholder.
#[cfg(test)]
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
#[cfg(test)]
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
    let ws = crate::raw::codec_test_support::workspace();
    kernels::ewma_with_init_in(&rsv, period_k, init, &ws, 0).expect("kdj_k ewma allocation")
}

/// KDJ %D line.
#[cfg(test)]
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
    let ws = crate::raw::codec_test_support::workspace();
    let k = kernels::ewma_with_init_in(&rsv, period_k, init, &ws, 0).expect("kdj_d ewma allocation");
    kernels::ewma_with_init_in(&k, period_d, init, &ws, 0).expect("kdj_d ewma allocation")
}

/// KDJ %J line (`3K - 2D`).
#[cfg(test)]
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
    let ws = crate::raw::codec_test_support::workspace();
    let k = kernels::ewma_with_init_in(&rsv, period_k, init, &ws, 0).expect("kdj_j ewma allocation");
    let d = kernels::ewma_with_init_in(&k, period_d, init, &ws, 0).expect("kdj_j ewma allocation");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::*;
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::IndicatorOptions;

    #[test]
    fn kdj_resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(150);
        let (p, pk, pd, init) = (9usize, 3usize, 3usize, 50.0);
        let k_full = kdj_k(&high, &low, &close, p, pk, init);
        let d_full = kdj_d(&high, &low, &close, p, pk, pd, init);
        let j_full = kdj_j(&high, &low, &close, p, pk, pd, init);
        let kk = IndicatorKernel::Kdj { period_rsv: p, period_k: pk, period_d: pd, init, line: KdjLine::K };
        let kd = IndicatorKernel::Kdj { period_rsv: p, period_k: pk, period_d: pd, init, line: KdjLine::D };
        let kj = IndicatorKernel::Kdj { period_rsv: p, period_k: pk, period_d: pd, init, line: KdjLine::J };
        let full_k_st = capture_words(kk.clone(), &[&high, &low, &close], 0).unwrap();
        let full_d_st = capture_words(kd.clone(), &[&high, &low, &close], 0).unwrap();
        for &from in &[p - 1, p, 30, 80, 149] {
            let st_k = capture_words(kk.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
            let (tail, ret) = resume_batch(kk.clone(), &[&high, &low, &close], 0, from, &st_k).unwrap();
            assert_bits(&tail, &k_full[from..], "kdj.k");
            assert_bits(&ret, &full_k_st, "kdj.k state");

            let st_d = capture_words(kd.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
            let (tail, ret) = resume_batch(kd.clone(), &[&high, &low, &close], 0, from, &st_d).unwrap();
            assert_bits(&tail, &d_full[from..], "kdj.d");
            assert_bits(&ret, &full_d_st, "kdj.d state");

            let st_j = capture_words(kj.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
            let (tail, _) = resume_batch(kj.clone(), &[&high, &low, &close], 0, from, &st_j).unwrap();
            assert_bits(&tail, &j_full[from..], "kdj.j");
        }
    }

    #[test]
    fn kdj_guards_decline() {
        let (high, low, close) = ohlc(60);
        let (p, pk, pd, init) = (9usize, 3usize, 3usize, 50.0);
        let n = close.len();
        let kk = IndicatorKernel::Kdj { period_rsv: p, period_k: pk, period_d: pd, init, line: KdjLine::K };
        let kd = IndicatorKernel::Kdj { period_rsv: p, period_k: pk, period_d: pd, init, line: KdjLine::D };

        let st = capture_words(kk.clone(), &[&high[..40], &low[..40], &close[..40]], 0).unwrap();
        assert!(IndicatorCodec::new(
            IndicatorKernel::Kdj { period_rsv: 0, period_k: pk, period_d: pd, init, line: KdjLine::K },
            IndicatorOptions::default(),
        ).is_err());
        assert!(resume_batch(kk.clone(), &[&high, &low, &close], 0, 0, &st).is_err());
        assert!(resume_batch(kk.clone(), &[&high, &low, &close], 0, n + 1, &st).is_err());
        assert!(resume_batch(kk.clone(), &[&high, &low, &close], 0, p - 2, &st).is_err());
        assert!(resume_batch(kk, &[&high, &low, &close], 0, 40, &[]).is_err());
        assert!(resume_batch(kd, &[&high, &low, &close], 0, 40, &[1.0]).is_err());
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
