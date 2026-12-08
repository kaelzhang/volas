use super::indicators as ind;
use volas_numeric::exact::work::measure_statistic_work;

#[test]
fn exact_flat_and_midpoint_steps_read_constant_rows() {
    for period in [16, 2_000] {
        let row = period + 2;
        for level in [0.0, 12.0] {
            let prices = vec![level; row + 1];
            let bands = ind::boll_band_state(&prices[..row], period, 0).unwrap();
            let line = ind::linreg_state(&prices[..row], period, 0).unwrap();
            for kind in [ind::BollLine::Upper, ind::BollLine::Lower, ind::BollLine::Width] {
                let mut next = bands.clone();
                let (result, rows) = measure_statistic_work(24, || {
                    ind::boll_band_step(&prices, period, 2.0, kind, row, &bands, &mut next)
                });
                assert!(result.is_some() && rows >= 2);
            }
            for kind in [ind::LinregLine::Slope, ind::LinregLine::Angle] {
                let mut next = line.clone();
                let (result, rows) = measure_statistic_work(12, || {
                    ind::linreg_step(&prices, period, kind, row, &line, &mut next)
                });
                assert_eq!(result.unwrap().to_bits(), 0);
                assert!(rows >= 2);
            }
        }
        let (high, low, volume) = (vec![2.0; row + 1], vec![0.0; row + 1], vec![1.0; row + 1]);
        let mut price = vec![1.0; row + 1];
        let state = ind::cmf_state(&high[..row], &low[..row], &price[..row], &volume[..row], period, 0).unwrap().unwrap();
        for close in [1.0, 1.0_f64.next_up()] {
            price[row] = close;
            let mut next = state.clone();
            let (value, rows) = measure_statistic_work(16, || {
                ind::cmf_step_in(&high, &low, &price, &volume, period, row, &state, &mut next, None, 0)
            });
            assert_eq!(value.unwrap().unwrap().to_bits(), ((close - 1.0) / period as f64).to_bits());
            assert!(rows >= 3);
        }
    }
}

#[test]
fn supertrend_uses_wide_threshold_only_on_unproved_inputs() {
    for (base, expected_recovery) in [(64.0, 0), (2.0_f64.powi(1000), 2)] {
        let high = [base * 1.125; 12];
        let low = [base * 0.875; 12];
        let close = [base; 12];
        let codec = ind::VolatilityCodec::supertrend(3, 0.5, false);
        let mut state = codec.capture([&high[..8], &low[..8], &close[..8]]).unwrap();
        let batch = codec.pass([&high, &low, &close], false, &mut ());
        for row in 8..12 {
            let (value, recovery) = measure_statistic_work(2, || {
                codec.advance(&mut state, [high[row], low[row], close[row]]).unwrap()
            });
            assert_eq!(recovery, expected_recovery, "row {row} at {base}");
            assert_eq!(value.to_bits(), batch[row].to_bits());
        }
    }
}
