//! Stochastic oscillator batch fast paths.

use crate::missing;
use crate::raw::kernels::canonical_zero;
use volas_numeric::exact::StreamMean;

pub(crate) fn stochastic_value(price: f64, high: f64, low: f64) -> f64 {
    fastk_value::<false>(price, high, low)
}

/// Raw %K from a close and its window's extremes `hh` / `ll`: [`fastk`], missing when any
/// of the three is (the per-row term rule, [`missing::term`]): a flat range would
/// otherwise read no close at all.
#[inline(always)]
fn fastk_value<const BOUNDED: bool>(close: f64, hh: f64, ll: f64) -> f64 {
    missing::term(&[close, hh, ll], fastk::<BOUNDED>(close, hh, ll))
}

/// The raw %K formula `(close − ll) / ((hh − ll) / 100)` (TA-Lib's order), `0` for a flat
/// range — the one owner of it for every stochastic path. The extremes' zeros are made `+0` first
/// ([`canonical_zero`]), so a path that kept the other signed zero gives the same bits.
#[inline(always)]
fn fastk<const BOUNDED: bool>(close: f64, hh: f64, ll: f64) -> f64 {
    let (hh, ll) = (canonical_zero(hh), canonical_zero(ll));
    let read = |delta, width| {
        // `ta_STOCHF.c`'s order: the range in percent points first, then the quotient.
        let diff: f64 = width / 100.0;
        if diff.abs() < f64::MIN_POSITIVE {
            fastk_small_width(delta, width)
        } else {
            delta / diff
        }
    };
    let (delta, width) = (close - ll, hh - ll);
    if BOUNDED {
        read(delta, width)
    } else {
        volas_numeric::algebra::read_span([close, hh, ll], delta, width, read)
    }
}

#[cold]
fn fastk_small_width(delta: f64, width: f64) -> f64 {
    if width == 0.0 {
        0.0
    } else {
        volas_numeric::algebra::ratio_product(delta, width, 100.0)
    }
}

volas_numeric::fma_dispatch! {
/// Each 3-bar SMA is the fast path over the line it smooths.
fn stoch_d_sma_fused[const STAGES: usize, const BOUNDED: bool]::[STAGES, BOUNDED](
    high: &[f64],
    low: &[f64],
    close: &[f64],
    out: &mut [f64],
) -> Option<()> {
    let n = out.len();
    let mut today = 4usize;
    let mut trailing = 0usize;
    let mut highest = crate::raw::kernels::SlidingExtrema::new();
    let mut lowest = crate::raw::kernels::SlidingExtrema::new();
    // raw %K starts at row 4, slowK (STAGES 2) at row 6
    let inline = volas_numeric::SpillBudget::new(0);
    let mut k_mean = StreamMean::<3>::new();
    let mut d_mean = StreamMean::<3>::new();

    while today < n {
        let (_, lo) = lowest.update::<false, true>(low, trailing, today)?;
        let (_, hi) = highest.update::<true, true>(high, trailing, today)?;
        let c = close[today];
        if c.is_nan() {
            return None;
        }
        let fastk = fastk::<BOUNDED>(c, hi, lo);

        k_mean.try_push(fastk, Some(&inline)).ok()?;
        if let Some(slowk) = k_mean.mean() {
            if STAGES == 1 {
                out[today] = slowk;
            } else {
                d_mean.try_push(slowk, Some(&inline)).ok()?;
                if let Some(slowd) = d_mean.mean() {
                    out[today] = slowd;
                }
            }
        }

        trailing += 1;
        today += 1;
    }
    // The generic path also recovers a subtotal that overflows only on read.
    if !(k_mean.finite() && d_mean.finite() && crate::guard::finite_means(out, 4 + 2 * STAGES)) {
        return None;
    }
    Some(())
}
}

#[cfg(test)]
mod tests {
    use crate::indicators as prod;
    use crate::raw::codec_test_support::column_values;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::raw::indicators::MaStage;
    use crate::IndicatorKernel;

    #[test]
    fn an_already_complete_rsi_series_keeps_its_first_stochastic_window() {
        let out = values(prod::stochrsi_from_rsi(&col(&[1.0, 2.0, 1.0]), 2, prop_options(), &mut budget()).unwrap());
        assert!(out[0].is_nan());
        assert_eq!(out[1].to_bits(), 100.0f64.to_bits());
        assert_eq!(out[2].to_bits(), 0.0f64.to_bits());
    }

    fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let close: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
        let high: Vec<f64> = close.iter().map(|v| v + 2.0).collect();
        let low: Vec<f64> = close.iter().map(|v| v - 2.0).collect();
        (high, low, close)
    }

    #[test]
    fn stochastic_small_window_paths_cover_nan_declines() {
        let opt = prop_options();
        let (high, low, close) = ohlc(8);
        let out = values(prod::stoch_fastk(&col(&high), &col(&low), &col(&close), 5, opt, &mut budget()).unwrap());
        assert!(out[3].is_nan());
        assert!(out[4].is_finite());

        let flat = col(&[3.0; 8]);
        let out = values(prod::stoch_fastk(&flat, &flat, &flat, 5, opt, &mut budget()).unwrap());
        assert_eq!(out[4], 0.0);

        assert!(prod::stoch_fastk(&col(&high[..7]), &col(&low), &col(&close), 5, opt, &mut budget()).is_err());

        for idx in [4, 0, 2] {
            let mut x = low.clone();
            x[idx] = f64::NAN;
            let got = values(prod::stoch_fastk(&col(&high), &col(&x), &col(&close), 5, opt, &mut budget()).unwrap());
            assert!(got[idx].is_nan());
        }
        for idx in [4, 0, 2] {
            let mut x = high.clone();
            x[idx] = f64::NAN;
            let got = values(prod::stoch_fastk(&col(&x), &col(&low), &col(&close), 5, opt, &mut budget()).unwrap());
            assert!(got[idx].is_nan());
        }
        let mut x = close.clone();
        x[4] = f64::NAN;
        let got = values(prod::stoch_fastk(&col(&high), &col(&low), &col(&x), 5, opt, &mut budget()).unwrap());
        assert!(got[4].is_nan());
    }

    #[test]
    fn stochastic_fused_default_paths_cover_nan_declines() {
        let (high, low, close) = ohlc(12);
        let sma3 = MaStage::new(3, 0);
        let stochf_d = IndicatorKernel::Stochastic { period: 5, stages: [sma3, None], rsi_period: None };
        let stoch_d = IndicatorKernel::Stochastic { period: 5, stages: [sma3, sma3], rsi_period: None };
        assert!(column_values(stochf_d.clone(), &[&high[..4], &low[..4], &close[..4]], 0).unwrap().iter().all(|v| v.is_nan()));

        let out = column_values(stochf_d, &[&high, &low, &close], 0).unwrap();
        assert!(out[5].is_nan());
        assert!(out[6].is_finite());
        let out = column_values(stoch_d.clone(), &[&high, &low, &close], 0).unwrap();
        assert!(out[7].is_nan());
        assert!(out[8].is_finite());

        let flat = vec![3.0; 12];
        let out = column_values(stoch_d.clone(), &[&flat, &flat, &flat], 0).unwrap();
        assert_eq!(out[8], 0.0);

        for idx in [4, 0, 2] {
            let mut x = low.clone();
            x[idx] = f64::NAN;
            let got = column_values(stoch_d.clone(), &[&high, &x, &close], 0).unwrap();
            assert!(got[idx].is_nan());
        }
        for idx in [4, 0, 2] {
            let mut x = high.clone();
            x[idx] = f64::NAN;
            let got = column_values(stoch_d.clone(), &[&x, &low, &close], 0).unwrap();
            assert!(got[idx].is_nan());
        }
        let mut x = close.clone();
        x[4] = f64::NAN;
        let got = column_values(stoch_d, &[&high, &low, &x], 0).unwrap();
        assert!(got[4].is_nan());
    }

    #[test]
    fn same_series_and_stochrsi_paths_cover_guard_branches() {
        let opt = prop_options();
        let flat = col(&[7.0; 8]);
        let out = values(prod::stochrsi_from_rsi(&flat, 5, opt, &mut budget()).unwrap());
        assert_eq!(out[4], 0.0);

        for idx in [4, 0, 2] {
            let mut x = (0..8).map(|i| 10.0 + i as f64).collect::<Vec<_>>();
            x[idx] = f64::NAN;
            let got = values(prod::stochrsi_from_rsi(&col(&x), 5, opt, &mut budget()).unwrap());
            assert!(got[idx].is_nan());
        }

        let short = (0..20).map(|i| 100.0 + i as f64).collect::<Vec<_>>();
        let out = values(prod::stochrsi_d_default_sma(&col(&short), 0, opt, &mut budget()).unwrap().unwrap());
        assert!(out.iter().all(|v| v.is_nan()));

        let long = (0..80)
            .map(|i| 100.0 + (i as f64 * 0.17).sin() * 4.0 + i as f64 * 0.1)
            .collect::<Vec<_>>();
        let out = values(prod::stochrsi_d_default_sma(&col(&long), 0, opt, &mut budget()).unwrap().unwrap());
        assert!(out.iter().any(|v| v.is_finite()));

        let mut with_nan = long;
        with_nan[20] = f64::NAN;
        let out = values(prod::stochrsi_d_default_sma(&col(&with_nan), 0, opt, &mut budget()).unwrap().unwrap());
        assert!(out[20].is_nan());
    }
}
