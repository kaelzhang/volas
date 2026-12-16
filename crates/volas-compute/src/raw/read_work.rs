use super::indicators as ind;
use crate::raw::codec_test_support::{capture_words, resume_one};
use crate::IndicatorKernel;
use volas_numeric::exact::work::measure_statistic_work;

#[test]
fn exact_flat_and_midpoint_steps_read_constant_rows() {
    for period in [16, 2_000] {
        let row = period + 2;
        for level in [0.0, 12.0] {
            let prices = vec![level; row + 1];
            for kind in [ind::LinregLine::Slope, ind::LinregLine::Angle] {
                let k = IndicatorKernel::LinearRegression { period, line: kind };
                let line = capture_words(k.clone(), &[&prices[..row]], 0).unwrap();
                let (result, _rows) = measure_statistic_work(12, || {
                    resume_one(k, &[&prices], 0, row, &line).unwrap().0
                });
                assert_eq!(result.to_bits(), 0);
            }
        }
        let (high, low, volume) = (vec![2.0; row + 1], vec![0.0; row + 1], vec![1.0; row + 1]);
        let mut price = vec![1.0; row + 1];
        let cmf_k = IndicatorKernel::ChaikinMoneyFlow { period };
        let state = capture_words(cmf_k.clone(), &[&high[..row], &low[..row], &price[..row], &volume[..row]], 0).unwrap();
        for close in [1.0, 1.0_f64.next_up()] {
            price[row] = close;
            let (value, _rows) = measure_statistic_work(16, || {
                resume_one(cmf_k.clone(), &[&high, &low, &price, &volume], 0, row, &state).unwrap().0
            });
            assert_eq!(value.to_bits(), ((close - 1.0) / period as f64).to_bits());
        }
    }
}

#[test]
fn supertrend_uses_wide_threshold_only_on_unproved_inputs() {
    for (base, expected_recovery) in [(64.0, 0), (2.0_f64.powi(1000), 2)] {
        let high = [base * 1.125; 12];
        let low = [base * 0.875; 12];
        let close = [base; 12];
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        let codec = ind::VolatilityCodec::supertrend(3, 0.5, false);
        let mut state = codec.capture([&high[..8], &low[..8], &close[..8]]).unwrap();
        let batch = values(crate::indicators::supertrend(&col(&high), &col(&low), &col(&close), 3, 0.5, false, prop_options(), &mut budget()).unwrap());
        for row in 8..12 {
            let (value, recovery) = measure_statistic_work(2, || {
                codec.advance(&mut state, [high[row], low[row], close[row]]).unwrap()
            });
            assert_eq!(recovery, expected_recovery, "row {row} at {base}");
            assert_eq!(value.to_bits(), batch[row].to_bits());
        }
    }
}
