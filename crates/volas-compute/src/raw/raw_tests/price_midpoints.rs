//! Price midpoints preserve a finite result even when the price sum overflows.

use crate::indicators as prod;
use crate::raw::indicators as ind;
use volas_core::test_support::ar7_tracked_budget;
use volas_core::Column;
use crate::IndicatorOptions;

#[test]
fn channel_midpoints_stay_finite_at_both_price_extremes() {
    let opts = IndicatorOptions::default();
    let mut budget = ar7_tracked_budget();
    for sign in [1.0, -1.0] {
        let high = [sign * f64::MAX; 6];
        let low = high;
        let h_col = Column::f64(high.to_vec());
        let l_col = Column::f64(low.to_vec());
        let out = [
            super::col_to_f64(prod::midpoint(&h_col, 2, 0, opts, &mut budget).unwrap()),
            super::col_to_f64(prod::midprice(&h_col, &l_col, 2, 0, opts, &mut budget).unwrap()),
            super::col_to_f64(prod::donchian(&h_col, &l_col, 2, opts, &mut budget).unwrap()),
        ];
        assert!(out.iter().all(|line| line[0].is_nan()));
        assert_eq!(out.map(|line| line[1..].to_vec()), [high[1..].to_vec(), low[1..].to_vec(), high[1..].to_vec()]);
    }
}

#[test]
fn midprice_rejects_unequal_high_and_low_extents() {
    let opts = IndicatorOptions::default();
    let mut budget = ar7_tracked_budget();
    let high = [2.0, 4.0, 3.0, 8.0];
    let low = [1.0, 3.0];
    let h_col = Column::f64(high.to_vec());
    let l_col = Column::f64(low.to_vec());
    assert!(prod::midprice(&h_col, &l_col, 2, 0, opts, &mut budget).is_err());
    assert!(prod::midprice(&l_col, &h_col, 2, 0, opts, &mut budget).is_err());
    let h2 = Column::f64(high[..2].to_vec());
    let out = super::col_to_f64(prod::midprice(&h2, &l_col, 2, 0, opts, &mut budget).unwrap());
    assert!(out[0].is_nan());
    assert_eq!(out[1..], [2.5]);
}

#[test]
fn ichimoku_displaces_finite_midpoints_near_max() {
    use ind::IchimokuLine::*;
    let hi = f64::MAX;
    let lo = hi * 0.75;
    let mid = hi * 0.5 + lo * 0.5;
    let ws_budget = ar7_tracked_budget();
    let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
    let out = [(Tenkan, 1), (Kijun, 2), (SenkouA, 5), (SenkouB, 6)].map(|(line, start)| {
        let out = ind::ichimoku_in(&[hi; 8], &[lo; 8], &[mid; 8], 2, 3, 4, line, false, &mut ws).unwrap();
        assert!(out[..start].iter().all(|x| x.is_nan()));
        let tail = out[start..].to_vec();
        crate::buf::drop_vec(out, &mut ws);
        tail
    });
    drop(ws);
    volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    assert_eq!(out, [vec![mid; 7], vec![mid; 6], vec![mid; 3], vec![mid; 2]]);
}

#[test]
fn ttm_squeeze_centers_on_finite_near_max_prices() {
    let price = f64::MAX * 0.75;
    let out = super::ttm_squeeze_momentum_f64(&[price; 8], &[price; 8], &[price; 8], 2, 0);
    assert!(out[..2].iter().all(|x| x.is_nan()));
    assert_eq!(out[2..], [0.0; 6]);
}

#[test]
fn supertrend_preserves_finite_near_max_centers_on_append() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel;
    let price = f64::MAX * 0.75;
    let values = [price; 8];
    let vc = Column::f64(values.to_vec());
    let out = super::col_to_f64(prod::supertrend(&vc, &vc, &vc, 2, 3.0, false, IndicatorOptions::default(), &mut ar7_tracked_budget()).unwrap());
    let head = &values[..4];
    let kernel = IndicatorKernel::Volatility(ind::VolatilityCodec::supertrend(2, 3.0, false));
    let state = capture_words(kernel.clone(), &[head, head, head], 0).unwrap();
    let (resumed, _) = resume_batch(kernel.clone(), &[&values, &values, &values], 0, 4, &state).unwrap();
    let (scalar, _) = resume_one(kernel, &[&values, &values, &values], 0, 4, &state).unwrap();
    assert!(out[..2].iter().all(|x| x.is_nan()));
    assert_eq!((out[2..].to_vec(), resumed, scalar), (vec![price; 6], vec![price; 4], price));
}

#[test]
fn stochastic_momentum_uses_finite_near_max_window_centers() {
    use crate::raw::codec_test_support::{capture_words, column_values, resume_batch};
    use crate::IndicatorKernel;
    let high = [f64::MAX; 8];
    let low = [f64::MAX * 0.75; 8];
    let close = [high[0] * 0.5 + low[0] * 0.5; 8];
    let kernel = IndicatorKernel::StochasticMomentum { period: 2, smoothing: 1, signal: None };
    let out = column_values(kernel.clone(), &[&high, &low, &close], 0).unwrap();
    let state = capture_words(kernel.clone(), &[&high[..4], &low[..4], &close[..4]], 0).unwrap();
    let (resumed, _) = resume_batch(kernel, &[&high, &low, &close], 0, 4, &state).unwrap();
    assert!(out[0].is_nan());
    assert_eq!((out[1..].to_vec(), resumed), (vec![0.0; 7], vec![0.0; 4]));
}

#[test]
fn ease_of_movement_uses_finite_near_max_bar_centers() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let high = col(&[f64::MAX; 5]);
    let low = col(&[f64::MAX * 0.75; 5]);
    let volume = col(&[f64::MAX; 5]);
    let out = values(prod::emv(&high, &low, &volume, 1, 0, prop_options(), &mut budget()).unwrap());
    assert!(out[0].is_nan());
    assert_eq!(out[1..], [0.0; 4]);
}
