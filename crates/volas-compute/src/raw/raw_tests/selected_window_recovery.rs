//! Admission of residual and statistic recovery in selected windows.

use crate::raw::indicators as raw;
use volas_core::MemoryBudget;
use volas_core::VolasError;

use super::window_recovery_admission::workspace;

#[test]
fn squeeze_selected_residuals_respect_workspace_cap() {
    let len = 32usize;
    let period = 4usize;
    let high: Vec<f64> = (0..len).map(|i| 105.0 + i as f64).collect();
    let low: Vec<f64> = (0..len).map(|i| 95.0 + i as f64).collect();
    let close: Vec<f64> = (0..len).map(|i| 100.0 + i as f64).collect();
    let positions: Vec<usize> = (0..len).map(|i| i * 2).collect();
    let scatter = |source: &[f64]| {
        let mut values = vec![0.0; 2 * len];
        for (&row, &value) in positions.iter().zip(source) {
            values[row] = value;
        }
        let validity = volas_core::Validity::from_valid_iter(2 * len, (0..2 * len).map(|row| row % 2 == 0)).unwrap();
        volas_core::Column::f64_with(values, validity).unwrap()
    };
    let selected = [scatter(&high), scatter(&low), scatter(&close)];
    let gathered = selected.each_ref().map(|column| {
        positions.iter().map(|&row| {
            assert!(column.is_valid(row));
            column.get_f64(row)
        }).collect::<Vec<_>>()
    });
    let bars = gathered.each_ref().map(Vec::as_slice);
    let cap = (3 * len * size_of::<f64>() + 16) as u64;
    let budget = MemoryBudget::with_cap(Some(cap));
    let tight = budget.workspace("selected Squeeze residuals");
    // Both extrema fit under the same headroom before residual admission begins.
    let high_max = crate::raw::kernels::rolling_max_in(bars[0], period, &tight).unwrap();
    let low_min = crate::raw::kernels::rolling_min_in(bars[1], period,
        &tight.with_resident(high_max.capacity() as u128 * 8)).unwrap();
    let resident = (high_max.capacity() + low_min.capacity()) as u128 * 8;
    tight.check(len, resident + len as u128 * 8).unwrap();
    drop((high_max, low_min));
    let error = raw::ttm_squeeze_momentum_with_workspace(bars, period, &tight).unwrap_err();
    assert!(matches!(error, VolasError::Memory(message) if message == format!("cannot reserve {period} selected Squeeze residuals: exceeds the memory budget of {cap} bytes")));
    assert_eq!(budget.committed(), 0);

    let expected = raw::ttm_squeeze_momentum_with_workspace(bars, period, &workspace(1 << 20)).unwrap();
    assert!(expected[2 * (period - 1)..].iter().all(|value| value.is_finite()));
    let output = crate::indicators::ttm_squeeze_momentum(
        &selected[0], &selected[1], &selected[2], period, 0,
        crate::IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(1 << 20)),
    ).unwrap();
    for (observation, (&row, &value)) in positions.iter().zip(&expected).enumerate() {
        assert!(!output.is_valid(row + 1));
        if observation >= 2 * (period - 1) {
            assert!(output.is_valid(row));
            assert_eq!(output.get_f64(row).to_bits(), value.to_bits());
        }
    }
}

#[test]
fn van_herk_respects_workspace_cap() {
    let data: Vec<f64> = (0..64).map(|i| 10.0 + i as f64).collect();
    let period = 16usize;
    let out_only = (data.len() * size_of::<f64>()) as u64;
    let tight = workspace(out_only + 8);
    assert!(matches!(
        crate::raw::kernels::rolling_max_in(&data, period, &tight),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::raw::kernels::rolling_min_in(&data, period, &tight),
        Err(VolasError::Memory(_))
    ));
    let sufficient = workspace(out_only + (period * size_of::<f64>()) as u64 + 64);
    assert!(crate::raw::kernels::rolling_max_in(&data, period, &sufficient).is_ok());
    assert!(crate::raw::kernels::rolling_min_in(&data, period, &sufficient).is_ok());
}

#[test]
fn squeeze_wide_recovery_respects_spill_budget() {
    use volas_numeric::wide::WideExpansion;
    use volas_numeric::window::SlidingWideSum;

    let len = 48usize;
    let period = 20usize;
    // 20 distinct exponent buckets 60 bits apart (> INLINE_WORDS=16), with top bucket
    // near 2^1020 so 4*n*close overflows f64 and triggers squeeze_momentum_wide.
    let close: Vec<f64> = (0..len)
        .map(|i| 2.0_f64.powi(1020 - 60 * ((i % period) as i32)))
        .collect();
    let high: Vec<f64> = close.to_vec();
    let low: Vec<f64> = close.iter().map(|&c| c * 0.5).collect();

    // Compute exact floor before WideExpansion heap spills:
    // hh + ll + delta + linreg out (4 * len * 8) + deque slots + close_sum compact ring + 64 bytes slack.
    let base_live = (4 * len * size_of::<f64>()) as u64;
    let deque_bytes = (period * size_of::<Option<WideExpansion<'static>>>()) as u64;
    let ring_bytes = SlidingWideSum::compact_storage(period).unwrap() as u64;
    let tight = workspace(base_live + deque_bytes + ring_bytes + 64);
    assert!(
        matches!(
            raw::ttm_squeeze_momentum_with_workspace([&high, &low, &close], period, &tight),
            Err(VolasError::Memory(_))
        ),
        "squeeze_momentum_wide must enforce SpillBudget on residual/total/ages heap spills"
    );

    let generous = workspace(1 << 20);
    let out =
        raw::ttm_squeeze_momentum_with_workspace([&high, &low, &close], period, &generous)
            .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}

#[test]
fn beta_recovery_respects_spill_budget() {
    let len = 48usize;
    let period = 20usize;
    let x: Vec<f64> = (0..len)
        .map(|i| if i % 2 == 0 { 1.0 } else { 1e308 })
        .collect();
    let y: Vec<f64> = (0..len).map(|i| 1.0 + i as f64 * 0.25).collect();

    let out_bytes = (len * size_of::<f64>()) as u64;
    let tight = workspace(out_bytes + 1024);
    assert!(
        matches!(
            raw::beta_pass(&x, &y, period, 0, &tight),
            Err(VolasError::Memory(_))
        ),
        "beta_pass recovery must enforce SpillBudget on SlidingBetaState"
    );

    let generous = workspace(1 << 20);
    let out = raw::beta_pass(&x, &y, period, 0, &generous)
        .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}

#[test]
fn linreg_nonfinite_recovery_respects_spill_budget() {
    let len = 48usize;
    let period = 20usize;
    let data: Vec<f64> = (0..len)
        .map(|i| 2.0_f64.powi(1020 - 60 * ((i % period) as i32)))
        .collect();

    let out_bytes = (len * size_of::<f64>()) as u64;
    let tight = workspace(out_bytes + 64);
    assert!(
        matches!(
            raw::linreg_pass_with(&data, period, raw::LinregLine::Value, false, &tight),
            Err(VolasError::Memory(_))
        ),
        "linreg_nonfinite must enforce SpillBudget on SlidingLinearState"
    );

    let generous = workspace(1 << 20);
    let out = raw::linreg_pass_with(&data, period, raw::LinregLine::Value, false, &generous)
        .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}


#[cfg(volas_test_work)]
mod operation_counts {
    use crate::raw::codec_test_support::{capture_words, column_values, resume_one, workspace as test_ws};
    use crate::metadata::MaStage;
    use crate::raw::indicators as ind;
    use crate::raw::indicators::test_support::{budget, col, prop_options};
    use crate::window;
    use crate::window_work::tests::{BUDGET, N, W, base_series, p_beta, p_bu, p_cci, p_correl, p_lr, p_lra, p_lrs, p_ma, p_rstd, p_var, p_wma, window_values};
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::{Column, Reduction};
    use volas_numeric::exact::work::measure_work;

    #[test]
    fn extreme_and_missing_windows_keep_their_values_at_checkpoint_boundaries() {
        use crate::raw::kernels;
        use volas_numeric::ieee::shift;

        // 1. State capture across all careful passes on a mixed extreme/NaN/-Inf series,
        //    plus a warmup capture for wma_pass when row 1 is infinite.
        let mixed = [1e308, 1e308, f64::NAN, f64::NEG_INFINITY, 1e308, 1e308, 1e308, 2.0, 4.0];
        let y_mix = [1.0, 2.0, 3.0, 4.0, 1e200, 2e200, 3e200, 4.0, 5.0];
        let marks = [1, 2, 4, 6, 8];
        let ws = test_ws();
        let cap = |k: IndicatorKernel, cols: &[&[f64]], m: &[usize]| {
            let cs: Vec<Column> = cols.iter().map(|c| col(c)).collect();
            let refs: Vec<&Column> = cs.iter().collect();
            IndicatorCodec::new(k, prop_options()).unwrap().capture_pass(&refs, 0, 0..cols[0].len(), m, &ws)
        };
        let sum_codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Sum }, prop_options()).unwrap();
        assert!(sum_codec.capture_pass(&[&col(&mixed)], 0, 0..mixed.len(), &marks, &ws).is_ok());
        assert!(cap(IndicatorKernel::MovingAverage(MaStage::new(3, 0).unwrap()), &[&mixed], &marks).is_ok());
        assert!(cap(IndicatorKernel::MovingAverage(MaStage::new(3, 2).unwrap()), &[&mixed], &marks).is_ok());
        assert!(cap(IndicatorKernel::MovingAverage(MaStage::new(3, 2).unwrap()), &[&[1e308, f64::INFINITY, 1e308, 1e308]], &[2]).is_ok());
        assert!(p_wma(&[1.0, f64::NAN, 2.0, 3.0], 3)[2].is_nan());
        let var_codec = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Var { ddof: 0 } }, prop_options()).unwrap();
        assert!(var_codec.capture_pass(&[&col(&mixed)], 0, 0..mixed.len(), &marks, &ws).is_ok());
        let corr_codec = IndicatorCodec::new(IndicatorKernel::Correlation { period: 3 }, prop_options()).unwrap();
        assert!(corr_codec.capture_pass(&[&col(&mixed), &col(&y_mix)], 0, 0..mixed.len(), &marks, &ws).is_ok());
        assert!(cap(IndicatorKernel::Bollinger { period: 3, times: 2.0, line: ind::BollLine::Upper }, &[&mixed], &marks).is_ok());
        assert!(cap(IndicatorKernel::CommodityChannel { period: 3 }, &[&mixed, &mixed, &mixed], &marks).is_ok());
        let lr_codec = IndicatorCodec::new(IndicatorKernel::LinearRegression { period: 3, line: ind::LinregLine::Value }, prop_options()).unwrap();
        assert!(lr_codec.capture_pass(&[&col(&mixed)], 0, 0..mixed.len(), &marks, &ws).is_ok());

        // 2. Internal sum & dispersion with -inf entering and leaving, plus constant 1e200 window.
        let neg_inf_series = [1.0, f64::NEG_INFINITY, 1e200, 1e200, 1e200, 2.0];
        let (sum_int, _) = ind::sum_pass_with_finiteness(&neg_inf_series, 2, &ws).unwrap();
        assert_eq!(sum_int[1], f64::NEG_INFINITY);
        let sma_int = kernels::sma_internal_pass(&neg_inf_series, 2, &ws).unwrap();
        assert_eq!(sma_int[1], f64::NEG_INFINITY);
        let boll_neg = p_bu(&neg_inf_series, 2, 1.0);
        assert!(boll_neg[1].is_nan() && boll_neg[3] == 1e200);
        let var_const = p_var(&[1e200, 1e200, 1e200, 1e200], 3);
        assert_eq!(var_const[3], 0.0);

        // 3. window::var where finish_var starts on a NaN row (1.0 leaves -> [1e-200, 2e-200, NaN]).
        let nan_start = [1.0, 1e-200, 2e-200, f64::NAN, 3e-200];
        let wv = window_values(&nan_start, 3, 2, window::WindowMetric::Var(1));
        assert_eq!(wv[3], 0.0);

        // 4. BetaMode::Scaled across a segment boundary (4 consecutive ~1e155 returns so dx² overflows,
        //    period=2, by returns decreasing from 0.2 -> 0.1 so fits_returns passes) + beta_step recovery.
        let bx = [1e-307, 1e-152, 1.5e3, 2.5e158, 5.0e307];
        let by = [10.0, 12.0, 13.2, 14.52, 15.972];
        let b_batch = p_beta(&bx, &by, 2);
        assert!(b_batch[2..].iter().all(|v| v.is_finite()));
        let beta2 = IndicatorKernel::Beta { period: 2 };
        let mut st = capture_words(beta2.clone(), &[&bx[..2], &by[..2]], 0).unwrap();
        for (r, &want) in b_batch.iter().enumerate().skip(2) {
            let (v, nx) = resume_one(beta2.clone(), &[&bx, &by], 0, r, &st).unwrap();
            assert_eq!(v.to_bits(), want.to_bits());
            st = nx;
        }
        // Beta segment boundary failing fits_returns (overflowing return in next segment `3..5`).
        let bx_over = [1e-307, 1e-152, 1.5e3, 2.5e158, 1e-160, 1e160];
        let by_over = [10.0, 12.0, 13.2, 14.52, 15.972, 17.5692];
        let b_over = p_beta(&bx_over, &by_over, 2);
        assert!(b_over[2..].iter().all(|v| v.is_finite()));
        // BetaMode::Scaled hitting 3-word inexact slide_one (period=3: [r0, r0, r2] is 2-word exact,
        // 4th return r3=2^316 forces 3rd word in sums[0]) and rebuild (period=4).
        let p0 = shift(1.0, -1020);
        let r0 = shift(1.0, 516) + shift(1.0, 464);
        let p1 = p0 * r0;
        let p2 = p1 * r0;
        let p3 = p2 * shift(1.0, 454);
        let p4 = p3 * shift(1.0, 316);
        let bx_3word = [p0, p1, p2, p3, p4];
        let by_dyadic = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert!(p_beta(&bx_3word, &by_dyadic, 3)[3..].iter().all(|v| v.is_finite()));
        assert!(p_beta(&bx_3word, &by_dyadic, 4)[4..].iter().all(|v| v.is_finite()));

        // SlidingBeta sliding through exact-cancellation overflowing quotients (Tier 2),
        // non-cancelling overflowing quotients (Tier 1), and back to finite returns: batch
        // must match row-by-row beta_step bit-for-bit at every row.
        let big_q = shift(1.0, 600);
        let tiny_q = shift(1.0, -600);
        let bx_q = [1.0, 2.0, 2.0, 4.0, 4.0, 8.0, 8.0, 16.0, 16.0, 32.0, 32.0, 64.0, 64.0];
        let by_q = [3.0 * tiny_q, big_q, 6.0 * tiny_q, big_q, -2.0 * tiny_q, big_q, 3.0 * tiny_q,
            1.0, 2.0, 2.0, 4.0, 4.0, 8.0];
        let bq_batch = p_beta(&bx_q, &by_q, 6);
        assert_eq!(bq_batch[6].to_bits(), 0.0_f64.to_bits());
        assert!(cap(IndicatorKernel::Beta { period: 6 }, &[&bx_q, &by_q], &[7, 8, 9]).is_ok());
        let beta6 = IndicatorKernel::Beta { period: 6 };
        let mut st_q = capture_words(beta6.clone(), &[&bx_q[..6], &by_q[..6]], 0).unwrap();
        for (r, &want) in bq_batch.iter().enumerate().skip(6) {
            let (v, nx_q) = resume_one(beta6.clone(), &[&bx_q, &by_q], 0, r, &st_q).unwrap();
            assert_eq!(v.to_bits(), want.to_bits(), "beta quotient slide row {r}");
            st_q = nx_q;
        }

        // 5. linreg_step + linreg on overflowing wide-span spike ([1e-200, 2^1022, 2^1022, 2^1022])
        //    hitting linreg_recovery::exact_projection and all 5 LinregExactLine arms,
        //    plus finite-sum fit overflow (1e307), scaled d!=0 shift, and 2-word exact cancellation.
        let big = shift(1.0, 1022);
        let lr_spike = [1e-200, big, big, big, 2e-200, 3e-200];
        for line in [
            ind::LinregLine::Value,
            ind::LinregLine::Slope,
            ind::LinregLine::Intercept,
            ind::LinregLine::Angle,
            ind::LinregLine::Forecast,
        ] {
            let k = IndicatorKernel::LinearRegression { period: 4, line };
            let full = column_values(k.clone(), &[&lr_spike], 0).unwrap();
            let mut st = capture_words(k.clone(), &[&lr_spike[..3]], 0).unwrap();
            for (r, &want) in full.iter().enumerate().skip(3) {
                let (v, nx) = resume_one(k.clone(), &[&lr_spike], 0, r, &st).unwrap();
                assert_eq!(v.to_bits(), want.to_bits(), "{line:?} row {r}");
                st = nx;
            }
        }
        // A fit with sums beyond binary64 remains finite as the window
        // moves to smaller values.
        let fit_over = [
            shift(1.5, 1022), shift(1.5, 1022), shift(1.5, 1022), shift(1.5, 1022),
            shift(1.5, 1021), shift(1.25, 1021), shift(1.5, 1021), shift(1.25, 1021),
        ];
        assert!(p_lr(&fit_over, 4)[3..].iter().all(|v| v.is_finite()));
        // Symmetric 2-word 2^1022 window with exact cancelling slope = 0 (Scaled exact_projection with lo != 0).
        let a = shift(1.0, 1022);
        let b = a + shift(1.0, 970);
        let sym = [b, a, a, b, b, a];
        assert_eq!(p_lrs(&sym, 4)[3], 0.0);
        assert_eq!(p_lra(&sym, 4)[3], 0.0);
        // Large period (2^28) exercises i128 hi+lo split in linreg_exact_from_wide in O(1).
        let one_ws = volas_numeric::wide::WideSum::of(1.0);
        let spill = volas_numeric::SpillBudget::new(1 << 20);
        let large_p = crate::raw::indicators::statistic::linreg_recovery::try_linreg_exact_with_unit(
            &one_ws,
            &one_ws,
            1 << 28,
            crate::raw::indicators::LinregLine::Value,
            1,
            &spill,
        )
        .unwrap();
        assert!(large_p.is_finite());

        // 6. CCI entering cci_nonfinite via leading NaN, then exact zero sum with overflowing |tp - mean|.
        let alt = [f64::NAN, -1e308, 1e308, -1e308, 1e308, -1e308];
        let cci_alt = p_cci(&alt, &alt, &alt, 4);
        assert!(cci_alt[4..].iter().all(|v| v.is_finite()));
        // Exact cancelling mean == 0 in SlidingSumState + all-zero window.
        let cancel_sum = [1e308, 1e308, -1e308, -1e308, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(window_values(&cancel_sum, 4, 2, window::WindowMetric::Mean)[3], 0.0);
        assert_eq!(window_values(&cancel_sum, 4, 2, window::WindowMetric::Mean)[7], 0.0);

        // 7. 3-word inexact Csum within 400-bit span: starts with overflowing [s_hi, s_hi, s_hi]
        //    so Scaled activates at row 2, then s_mid (word 2) + s_lo (word 3) enter on slide_one!
        let s_hi = shift(1.5, 1022) + shift(1.0, 970);
        let s_hi2 = shift(1.5, 1022);
        let s_mid = shift(1.0, 960);
        let s_lo = shift(1.0, 700);
        let promo = [s_hi, s_hi2, s_hi, s_mid, s_lo, s_hi];
        assert!(window_values(&promo, 3, 2, window::WindowMetric::Mean)[2..].iter().all(|v| v.is_finite()));
        assert!(window_values(&promo, 3, 2, window::WindowMetric::Std(1))[2..].iter().all(|v| v.is_finite()));
        assert!(p_wma(&promo, 3)[2..].iter().all(|v| v.is_finite()));
        assert!(p_lr(&promo, 3)[2..].iter().all(|v| v.is_finite()));
        let promo_y = [s_hi2, s_hi, s_hi2, s_mid, s_lo, s_hi];
        assert!(p_correl(&promo, &promo_y, 3)[2..].iter().all(|v| v.is_finite()));
        // 3-word window within CORREL_WIN_SPAN (300) <= QUAD_SPAN (400) where first 2 rows
        // stay in-band so finish_var/rebuild sees all 3 rows at once and falls back to WideSum.
        let r_lo = shift(1.0, 300);
        let r_mid = shift(1.0, 400);
        let r_hi = shift(1.0, 520) + shift(1.0, 468);
        let three_band = [r_lo, r_mid, r_hi];
        assert!(window_values(&three_band, 3, 3, window::WindowMetric::Std(1))[2].is_finite());
        assert!(p_var(&three_band, 3)[2] > 0.0);
        assert!(kernels::rolling_population_deviation(&three_band, 3, &ws).unwrap()[2] > 0.0);
        let correl_window = |xs: &[f64], ys: &[f64]| p_correl(xs, ys, xs.len())[xs.len() - 1];
        assert!(correl_window(&three_band, &[r_mid, r_lo, r_hi]).is_finite());
        assert!(p_correl(&three_band, &[r_mid, r_lo, r_hi], 3)[2].is_finite());

        // 8. Correl Wide -> Scaled transition BEFORE seg_end, narrow lookahead skipping NaN then
        //    breaking on 1e200 jump, 350-bit span inside CORREL_SEG_SPAN (400) > CORREL_WIN_SPAN (300),
        //    and orthogonal 1e200 cancellation.
        let cx = [1e200, 1e-200, 2e-200, 3e-200, f64::NAN, 1e200, 5e-200];
        let cy = [2e200, 2e-200, 1e-200, 4e-200, 1.0, 2e200, 6e-200];
        let c_out = p_correl(&cx, &cy, 3);
        assert!(c_out[2].is_finite() && c_out[3].is_finite());
        let span_x = [shift(1.0, 600), shift(1.5, 600), shift(1.0, 600), shift(1.0, 250)];
        let span_y = [shift(1.5, 600), shift(1.0, 600), shift(1.5, 600), shift(1.0, 250)];
        assert!(p_correl(&span_x, &span_y, 3)[2..].iter().all(|v| v.is_finite()));
        let ox = [1e200, 2e200, 1e200, 2e200];
        let oy = [1e200, 1e200, 2e200, 2e200];
        assert_eq!(p_correl(&ox, &oy, 4)[3], 0.0);
        assert_eq!(correl_window(&ox, &oy), 0.0);

        // 9. TRIMA capture pass hitting delayed `ahead` inexact re-sum and overflow break.
        let tr = [1e20, 1.0, 1e-20, 1.0, 1.0, 1.0, 1.0, 1.0];
        let trima4 = IndicatorKernel::MovingAverage(MaStage::new(4, 5).unwrap());
        assert!(cap(trima4.clone(), &[&tr], &[4, 7]).is_ok());
        let tr_over = [1e308; 8];
        assert!(cap(trima4, &[&tr_over], &[4, 7]).is_ok());

        // 10. Subtotal overflow on read (sum = MAX, comp = 2^970: both words finite and exact,
        //     yet sum + comp overflows when read by mean) in ma and wma, plus post-drop state
        //     publication (`csum_state_without`) in both Scaled (with lo!=0 and missing leaving) and Wide modes.
        let half_ulp_over = [f64::MAX, shift(1.0, 969), shift(1.0, 969), 0.0];
        assert!(p_ma(&half_ulp_over, 3)[2..].iter().all(|v| v.is_finite()));
        let wma_half_ulp_over = [f64::MAX, shift(1.0, 968), shift(1.0, 968), 0.0];
        assert!(p_wma(&wma_half_ulp_over, 3)[2..].iter().all(|v| v.is_finite()));
        let scaled_drop = [shift(1.5, 1023), shift(1.0, 960), shift(1.5, 1023), shift(1.5, 1023), shift(1.0, 960)];
        assert!(sum_codec.capture_pass(&[&col(&scaled_drop)], 0, 0..scaled_drop.len(), &[2, 3, 4], &ws).is_ok());
        let wide_drop = [1e308, 1e308, 1e-200, 1e308, 1e308];
        assert!(sum_codec.capture_pass(&[&col(&wide_drop)], 0, 0..wide_drop.len(), &[3, 4], &ws).is_ok());

        // Population variance, deviation and Bollinger still handle zero
        // windows and windows whose squares exceed the binary64 range.
        let zeros = [0.0; 3];
        assert_eq!(p_var(&zeros, 3)[2], 0.0);
        assert_eq!(kernels::rolling_population_deviation(&zeros, 3, &ws).unwrap()[2], 0.0);
        assert_eq!((p_ma(&zeros, 3)[2], p_rstd(&zeros, 3, 0)[2]), (0.0, 0.0));
        let spike = [1.0, 1.0, shift(1.0, 600)];
        // M rounds to 2·(2^600)^2 and the population divisor is 9.
        let expected = shift((2.0_f64 / 9.0).sqrt(), 600);
        assert_eq!(kernels::rolling_population_deviation(&spike, 3, &ws).unwrap()[2], expected);
        assert_eq!(p_rstd(&spike, 3, 0)[2], expected);
        assert_eq!(
            correl_window(&[0.0, 0.0, 0.0], &[1.0, 2.0, 3.0]),
            0.0
        );
        assert_eq!(
            correl_window(&[1e200, 1e200, 1e200], &[1e200, 2e200, 3e200]),
            0.0
        );
        assert_eq!(
            correl_window(&[1e200, 1e200, 1e200], &[1e-200, 1e200, 2e200]),
            0.0
        );
    }

    /// Purpose-built non-exact-mantissa fixtures verifying bitwise power-of-two scale
    /// invariance and batch-vs-step parity across indicator and window dispersion, plus Scaled <-> Wide mode transitions and NaN gaps.
    #[test]
    fn wide_accumulator_checkpoint_publication_stays_linear_and_matches_step() {
        use volas_numeric::ieee::shift;

        let s = shift(1.0, 600);
        let alt: Vec<f64> = (0..N).map(|i| if i % 2 == 0 { s } else { -s }).collect();
        let alt_y: Vec<f64> = (0..N).map(|i| if (i / 2) % 2 == 0 { s } else { -s }).collect();
        let alt_col = col(&alt);
        let alt_y_col = col(&alt_y);
        let std_codec = IndicatorCodec::new(IndicatorKernel::StandardDeviation { period: W, multiplier: 1.0 }, prop_options()).unwrap();
        let boll_codec = IndicatorCodec::new(IndicatorKernel::Bollinger { period: W, times: 2.0, line: ind::BollLine::Upper }, prop_options()).unwrap();
        let correl_codec = IndicatorCodec::new(IndicatorKernel::Correlation { period: W }, prop_options()).unwrap();

        let (std_out, used) = measure_work(BUDGET, || {
            std_codec.column(&[&alt_col], 0, &mut budget()).unwrap()
        });
        assert_eq!(std_out.get_f64(N - 1), s, "stddev used={used}");

        let (var_out, used) = measure_work(BUDGET, || p_var(&alt, W));
        assert_eq!(var_out[N - 1], f64::INFINITY, "var used={used}");

        let (boll_out, used) = measure_work(BUDGET, || {
            boll_codec.column(&[&alt_col], 0, &mut budget()).unwrap()
        });
        assert!(boll_out.get_f64(N - 1).is_finite(), "boll used={used}");

        let (correl_out, used) = measure_work(BUDGET, || {
            correl_codec.column(&[&alt_col, &alt_y_col], 0, &mut budget()).unwrap()
        });
        assert_eq!(correl_out.get_f64(N - 1), 0.0, "correl used={used}");

        // Beta with overflowing shifted return squares.
        let bx: Vec<f64> = (0..N)
            .map(|i| {
                if i % 2 == 0 { 1e-100 } else { (1.0 + (i % 7) as f64 * 0.25) * 1e100
                }
            })
            .collect();
        let by = base_series(N, 1);
        let (beta_out, used) = measure_work(BUDGET, || p_beta(&bx, &by, W));
        assert!(beta_out[N - 1].is_finite(), "beta used={used}");

        // Bit-for-bit checkpoint states and resumed values across all three slide orders,
        // covering overflowing squares, 3-word finite sums, and overflow-then-cancel sums.
        let bits = |v: &[f64]| -> Vec<u64> {
            v.iter().map(|x| {
                    if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits()
                    }
                }).collect()
        };
        let p = 4usize;
        let small_x = [s, -s, s, -s, s, 1e35, 1e20, 1.3, 1e308, 1e308, -1e308, 2.0];
        let small_y = [s, s, -s, -s, s, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let small_marks: Vec<usize> = (1..small_x.len()).collect();
        let ws = test_ws();
        let (sxc, syc) = (col(&small_x), col(&small_y));

        let vk = IndicatorKernel::WindowReduction { period: p, reduction: Reduction::Var { ddof: 0 } };
        let vp = IndicatorCodec::new(vk.clone(), prop_options()).unwrap()
            .capture_pass(&[&sxc], 0, 0..small_x.len(), &small_marks, &ws).unwrap();
        for m in 1..=small_x.len() {
            let got = if m == small_x.len() { vp.after.as_slice() } else if m + 1 == small_x.len() { vp.before.as_slice() } else { vp.points.at(m).unwrap() };
            let want = capture_words(vk.clone(), &[&small_x[..m]], 0).unwrap();
            assert_eq!(bits(got), bits(&want), "var checkpoint state at {m}");
        }

        let ck = IndicatorKernel::Correlation { period: p };
        let cp = IndicatorCodec::new(ck.clone(), prop_options()).unwrap()
            .capture_pass(&[&sxc, &syc], 0, 0..small_x.len(), &small_marks, &ws).unwrap();
        for m in 1..=small_x.len() {
            let got = if m == small_x.len() { cp.after.as_slice() } else if m + 1 == small_x.len() { cp.before.as_slice() } else { cp.points.at(m).unwrap() };
            let want = capture_words(ck.clone(), &[&small_x[..m], &small_y[..m]], 0).unwrap();
            assert_eq!(bits(got), bits(&want), "correl checkpoint state at {m}");
        }

        let b_small_x = [1e-100, 1e100, 1e-100, 2e100, 1e-100, 3e100, 1e-100, 4e100, 1.0, 2.0];
        let b_small_y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let b_marks: Vec<usize> = (1..b_small_x.len()).collect();
        let (bxc, byc) = (col(&b_small_x), col(&b_small_y));
        let bk = IndicatorKernel::Beta { period: p };
        let betap = IndicatorCodec::new(bk.clone(), prop_options()).unwrap()
            .capture_pass(&[&bxc, &byc], 0, 0..b_small_x.len(), &b_marks, &ws).unwrap();
        for m in 1..=b_small_x.len() {
            let got = if m == b_small_x.len() { betap.after.as_slice() } else if m + 1 == b_small_x.len() { betap.before.as_slice() } else { betap.points.at(m).unwrap() };
            let want = capture_words(bk.clone(), &[&b_small_x[..m], &b_small_y[..m]], 0).unwrap();
            assert_eq!(bits(got), bits(&want), "beta checkpoint state at {m}");
        }
    }

    #[test]
    fn linreg_lossless_subnormal_scaling_stays_linear() {
        let a = 2.0_f64.powi(1023);
        let data: Vec<f64> = (0..N).map(|i| if i % 4 == 2 { 1.0 } else { a }).collect();
        let (out, used) = measure_work(BUDGET, || p_lr(&data, W));
        assert!(out[W - 1..].iter().all(|v| v.is_finite()), "linreg subnormal-scaled used={used}");
    }

    #[test]
    fn linreg_resume_stays_linear_on_extreme_magnitudes() {
        use crate::{IndicatorCodec, IndicatorKernel};
        use volas_core::{MaterializationPlan, MemoryBudget};
        use crate::Clock;

        let a = 2.0_f64.powi(1023);
        let b = 2.0_f64.powi(-1020);
        let data: Vec<f64> = (0..N)
            .map(|i| match i % 4 {
                0 => a,
                1 => 1.0,
                2 => b,
                _ => -a,
            })
            .collect();
        let batch = p_lr(&data, W);
        let codec = IndicatorCodec::new(
            IndicatorKernel::LinearRegression { period: W, line: ind::LinregLine::Value },
            prop_options(),
        ).unwrap();
        let mut plan = MaterializationPlan::new("linreg resume work", 1);
        let slot = plan.push_workspace(0, 0);
        let mut mem = MemoryBudget::host_default();
        let mut scope = mem.scope();
        let (admitted, ws) = plan.admit_with_conditional_workspace(&mut scope, slot).unwrap();
        admitted.finish();
        scope.commit();
        let pc = col(&data);
        let (resumed, used) = measure_work(BUDGET, || {
            let mut state = codec.capture(&[&pc], 0, 0..0, &ws).unwrap();
            let mut out = Vec::with_capacity(N);
            for (row, &x) in data.iter().enumerate() {
                let step = codec.advance_row(&mut state, row, &[Some(x)], Clock::Observations, &ws).unwrap();
                let crate::resume::StepOutcome::Value(val) = step else { unreachable!("value step") };
                out.push(val.unwrap_or(f64::NAN));
            }
            out
        });
        assert!(used <= BUDGET, "linreg resume exceeded linear work budget: used={used} > {BUDGET}");
        for (row, (&got, &want)) in resumed.iter().zip(&batch).enumerate() {
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "linreg resume mismatch at row {row}: got={got:?} want={want:?}"
            );
        }
    }

    #[test]
    fn window_var_recovery_is_prefix_invariant() {
        use volas_numeric::ieee::shift;
        let base: Vec<f64> = (0..24)
            .map(|i| {
                let t = i as f64;
                shift(64.1 + (t * 0.73).sin() * 4.3 + (t * 0.29).cos() * 2.7, 600)
            })
            .collect();
        for end in 5..=base.len() {
            let prefix = &base[..end];
            let mut ext = prefix.to_vec();
            ext.push(1.0);
            let short = window_values(prefix, 5, 2, window::WindowMetric::Var(1));
            let long = window_values(&ext, 5, 2, window::WindowMetric::Var(1));
            assert_eq!(
                short[end - 1].to_bits(),
                long[end - 1].to_bits(),
                "window::var prefix invariance at end={end}"
            );
        }
    }
}
