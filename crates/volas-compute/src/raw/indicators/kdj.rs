//! The KDJ stochastic oscillator (`k` / `d` / `j` lines) and its append-resume
//! state — split out of `oscillators` to keep each indicator file focused.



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
        let (hc, lc, cc) = (col(&high), col(&low), col(&close));
        let k_full = values(crate::indicators::kdj_k(&hc, &lc, &cc, p, pk, init, obs_options(), &mut budget()).unwrap());
        let d_full = values(crate::indicators::kdj_d(&hc, &lc, &cc, p, pk, pd, init, obs_options(), &mut budget()).unwrap());
        let j_full = values(crate::indicators::kdj_j(&hc, &lc, &cc, p, pk, pd, init, obs_options(), &mut budget()).unwrap());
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
    #[test]
    fn partial_extrema_identities_are_not_missing_inputs() {
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        let omit = volas_core::IndicatorOptions {
            nan_policy: volas_core::NanPolicy::Omit,
            ..volas_core::IndicatorOptions::default()
        };
        let rsv_via_prod = |h: &[f64], l: &[f64], c: &[f64]| {
            values(crate::indicators::kdj_k(&col(h), &col(l), &col(c), 3, 1, 50.0, prop_options(), &mut budget()).unwrap())
        };
        let high = [3.0, 4.0, 5.0, 6.0];
        let low = [1.0, 2.0, 3.0, 4.0];
        let close = [2.0, 3.0, 4.0, 5.0];
        let got = rsv_via_prod(&high, &low, &close);
        assert_eq!(got[0], 50.0);
        assert_eq!(got[1], (3.0 - 1.0) / (4.0 - 1.0) * 100.0);
        let rsv_value = |c: f64, h: f64, l: f64| if h == l { 0.0 } else { (c - l) / (h - l) * 100.0 };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut h = high;
            h[0] = bad;
            let got = rsv_via_prod(&h, &low, &close);
            for (i, &value) in got[..3].iter().enumerate() {
                if bad.is_nan() { assert!(value.is_nan()); }
                else { assert_eq!(value, rsv_value(close[i], h[..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max), low[0])); }
            }
            if bad.is_nan() {
                assert!(got[3].is_nan());
                let omitted = values(crate::indicators::kdj_k(&col(&h), &col(&low), &col(&close), 3, 1, 50.0, omit, &mut budget()).unwrap());
                assert_eq!(omitted[3], 75.0);
            } else {
                assert_eq!(got[3], 75.0);
            }
            let mut l = low;
            l[0] = bad;
            let got = rsv_via_prod(&high, &l, &close);
            let row0_nan = bad.is_nan() || rsv_value(close[0], high[0], bad).is_nan();
            for (i, &value) in got[..3].iter().enumerate() {
                let expected = rsv_value(close[i], high[i], l[..=i].iter().copied().fold(f64::INFINITY, f64::min));
                if row0_nan || expected.is_nan() { assert!(value.is_nan()); }
                else { assert_eq!(value, expected); }
            }
            if row0_nan {
                assert!(got[3].is_nan());
                if bad.is_nan() {
                    let omitted = values(crate::indicators::kdj_k(&col(&high), &col(&l), &col(&close), 3, 1, 50.0, omit, &mut budget()).unwrap());
                    assert_eq!(omitted[3], 75.0);
                }
            } else {
                assert_eq!(got[3], 75.0);
            }
        }
    }
}
