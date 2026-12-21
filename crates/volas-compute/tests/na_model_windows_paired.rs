use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Reduction, ReductionOptions};
use volas_compute::{Clock, IndicatorOptions};

fn budget_with(bytes: u128) -> MemoryBudget {
    u64::try_from(bytes).map_or_else(|_| MemoryBudget::tracked(), MemoryBudget::with_cap)
}

#[test]
fn window_reduction_corr_and_cov_match_batch_for_small_and_cross_scale_inputs() {
    let ws_budget = budget_with(1 << 22);
    let mut workspace = ws_budget.try_reserve(0, "indicator test workspace").unwrap();
    let mut budget = MemoryBudget::tracked();
    let options = IndicatorOptions::default();

    let small_scale = 2.0_f64.powi(-600);
    let large_scale = 2.0_f64.powi(400);
    let sub_scale = 2.0_f64.powi(-520);

    let small: Vec<f64> = (1..=5).map(|i| i as f64 * small_scale).collect();
    let large: Vec<f64> = (1..=5).map(|i| i as f64 * large_scale).collect();
    let sub: Vec<f64> = (1..=5).map(|i| i as f64 * sub_scale).collect();
    let near_orth_x = vec![1.0, -1.0, 2.0_f64.powi(-520), -2.0_f64.powi(-520), 1.0];
    let near_orth_y = vec![1.0, 1.0, 2.0_f64.powi(-520), -2.0_f64.powi(-520), 1.0];

    // Small normal and cross-scale correlation: must recover 1.0 instead of NaN.
    for (x_vals, y_vals) in [(&small, &small), (&small, &large)] {
        let x = Column::f64(x_vals.clone());
        let y = Column::f64(y_vals.clone());
        let period = 3;
        let batch = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(period)),
            min_periods: volas_compute::ObsCount(period),
            center: false,
            metric: WindowMetric::Corr,
            options: ReductionOptions::default(),
        }
        .run(&x, Some(&y), &mut budget)
        .unwrap();

        for kernel in [
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Corr },
            IndicatorKernel::Correlation { period },
        ] {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            let col = codec.column(&[&x, &y], volas_core::PhysicalRow(0), &mut budget).unwrap();
            for row in 0..x.len() {
                assert_eq!(col.is_valid(row), batch.is_valid(row), "corr validity at row {row}");
                if batch.is_valid(row) {
                    assert_eq!(col.get_f64(row).to_bits(), 1.0_f64.to_bits(), "corr value at row {row}");
                    assert_eq!(col.get_f64(row).to_bits(), batch.get_f64(row).to_bits(), "corr bits at row {row}");
                }
            }
            let state = codec.capture(&[&x, &y], 0, 0..4, &mut workspace).unwrap();
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut words).unwrap();
            let mut restored = codec.restore(&words, &mut workspace).unwrap();
            let StepOutcome::Value(Some(next)) = codec
                .advance_row(&mut restored, 4, &[Some(x_vals[4]), Some(y_vals[4])], Clock::Observations, &mut workspace)
                .unwrap()
            else {
                panic!("expected numeric value at row 4");
            };
            assert_eq!(next.to_bits(), batch.get_f64(4).to_bits());
        }
    }

    // Subnormal product covariance: must preserve subnormal precision and match batch bits.
    let x_sub = Column::f64(sub.clone());
    let y_sub = Column::f64(sub.clone());
    for ddof in [0usize, 1] {
        let period = 3;
        let batch = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(period)),
            min_periods: volas_compute::ObsCount(period),
            center: false,
            metric: WindowMetric::Cov(ddof),
            options: ReductionOptions::default(),
        }
        .run(&x_sub, Some(&y_sub), &mut budget)
        .unwrap();
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Cov { ddof } },
            options,
        )
        .unwrap();
        let col = codec.column(&[&x_sub, &y_sub], volas_core::PhysicalRow(0), &mut budget).unwrap();
        for row in 0..x_sub.len() {
            assert_eq!(col.is_valid(row), batch.is_valid(row), "cov ddof={ddof} validity at row {row}");
            if batch.is_valid(row) {
                assert_eq!(col.get_f64(row).to_bits(), batch.get_f64(row).to_bits(), "cov ddof={ddof} bits at row {row}");
                if ddof == 1 {
                    assert_eq!(col.get_f64(row).to_bits(), 2.0_f64.powi(-1040).to_bits());
                }
            }
        }
        let state = codec.capture(&[&x_sub, &y_sub], 0, 0..4, &mut workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let mut restored = codec.restore(&words, &mut workspace).unwrap();
        let StepOutcome::Value(Some(next)) = codec
            .advance_row(&mut restored, 4, &[Some(sub[4]), Some(sub[4])], Clock::Observations, &mut workspace)
            .unwrap()
        else {
            panic!("expected numeric value at row 4");
        };
        assert_eq!(next.to_bits(), batch.get_f64(4).to_bits());
    }

    // Trusted variances with underflowing cross product: must recover exact non-zero correlation.
    let x_orth = Column::f64(near_orth_x);
    let y_orth = Column::f64(near_orth_y);
    let batch_orth = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(4)),
        min_periods: volas_compute::ObsCount(4),
        center: false,
        metric: WindowMetric::Corr,
        options: ReductionOptions::default(),
    }
    .run(&x_orth, Some(&y_orth), &mut budget)
    .unwrap();
    assert!(batch_orth.get_f64(3) > 0.0);
    for kernel in [
        IndicatorKernel::WindowReduction { period: 4, reduction: Reduction::Corr },
        IndicatorKernel::Correlation { period: 4 },
    ] {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let col = codec.column(&[&x_orth, &y_orth], volas_core::PhysicalRow(0), &mut budget).unwrap();
        assert_eq!(col.get_f64(3).to_bits(), batch_orth.get_f64(3).to_bits());
    }
    drop(workspace);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}


mod technical_indicator_participation {
    use volas_compute::indicators::{self, IchimokuLine};
    use volas_compute::kernels;
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, NanPolicy, Validity, VolasError};
    use volas_compute::{Clock, IndicatorOptions};

    fn budget() -> MemoryBudget {
        MemoryBudget::tracked()
    }

    fn col_opt_f64(vals: &[Option<f64>]) -> Column {
        let data: Vec<f64> = vals.iter().map(|v| v.unwrap_or(0.0)).collect();
        let validity = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
        Column::f64_with(data, validity).unwrap()
    }

    fn col_opt_i64(vals: &[Option<i64>]) -> Column {
        let data: Vec<i64> = vals.iter().map(|v| v.unwrap_or(0)).collect();
        let validity = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
        Column::i64_with(data, validity).unwrap()
    }

    fn to_opt_f64(col: &Column) -> Vec<Option<f64>> {
        (0..col.len()).map(|i| col.is_valid(i).then(|| col.get_f64(i))).collect()
    }

    fn to_opt_bool(col: &Column) -> Vec<Option<bool>> {
        let vals = col.as_bool().unwrap();
        (0..col.len()).map(|i| col.is_valid(i).then(|| vals[i])).collect()
    }

    #[test]
    fn vortex_wide_recovery_propagates_signed_infinities() {
        let mut b = budget();
        let opts = IndicatorOptions::default();

        let high_a = Column::f64(vec![10.0, 12.0, 11.0]);
        let low_a = Column::f64(vec![8.0, 9.0, f64::NEG_INFINITY]);
        let close_a = Column::f64(vec![9.0, 11.0, 10.5]);
        let out_a = indicators::vortex(&high_a, &low_a, &close_a, 2, true, 0, opts, &mut b).unwrap();
        assert_eq!(to_opt_f64(&out_a), vec![None, None, Some(0.0)]);

        let high_b = Column::f64(vec![10.0, 12.0, f64::INFINITY]);
        let low_b = Column::f64(vec![8.0, 9.0, 10.0]);
        let close_b = Column::f64(vec![9.0, 11.0, 10.5]);
        let out_b = indicators::vortex(&high_b, &low_b, &close_b, 2, true, 0, opts, &mut b).unwrap();
        let vals_b = to_opt_f64(&out_b);
        assert!(vals_b[0].is_none() && vals_b[1].is_none());
        assert!(vals_b[2].is_some_and(f64::is_nan), "expected NaN, got {:?}", vals_b[2]);
    }

    #[test]
    fn positional_support_validates_participating_operands_only() {
        let mut b = budget();
        let opts = IndicatorOptions { window_clock: Clock::Positions, nan_policy: NanPolicy::Raise, ..Default::default() };

        let high = col_opt_f64(&[None, Some(10.0), Some(12.0)]);
        let low = col_opt_f64(&[None, Some(8.0), Some(9.0)]);
        let close_nan = col_opt_f64(&[Some(f64::NAN), Some(9.0), Some(11.0)]);
        let err = indicators::brar_br(&high, &low, &close_nan, 2, 0, opts, &mut b).unwrap_err();
        assert!(matches!(err, VolasError::Value(_)), "expected Value error, got {err:?}");

        let close_i64 = col_opt_i64(&[Some((1i64 << 53) + 1), Some(9), Some(11)]);
        let err_i64 = indicators::brar_br(&high, &low, &close_i64, 2, 0, opts, &mut b).unwrap_err();
        assert!(matches!(err_i64, VolasError::PrecisionLoss(_)), "expected PrecisionLoss, got {err_i64:?}");

        let mut h = vec![10.0; 100];
        h[99] = f64::NAN;
        let high_tail = Column::f64(h);
        let low_tail = Column::f64(vec![8.0; 100]);
        let close_tail = Column::f64(vec![9.0; 100]);
        let res = indicators::ichimoku(
            &high_tail, &low_tail, &close_tail, 9, 26, 52, IchimokuLine::SenkouB, 0, opts, &mut b,
        );
        assert!(res.is_ok(), "tail non-participating NaN must not raise: {res:?}");
    }

    #[test]
    fn ema_period_one_is_identity_and_recovers_after_nan() {
        let mut b = budget();
        let opts = IndicatorOptions::default();
        let data = Column::f64(vec![1.0, f64::NAN, 5.0]);
        let ema = to_opt_f64(&kernels::ema_seeded(&data, 1, opts, &mut b).unwrap());
        let seeded = to_opt_f64(&kernels::ema_seeded(&data, 1, opts, &mut b).unwrap());
        for out in [&ema, &seeded] {
            assert_eq!(out[0], Some(1.0));
            assert!(out[1].is_some_and(f64::is_nan));
            assert_eq!(out[2], Some(5.0));
        }
    }

    #[test]
    fn increase_honors_nan_policy_and_window_clock() {
        let mut b = budget();
        let data_nan = Column::f64(vec![1.0, f64::NAN, 2.0]);

        let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
        assert!(matches!(
            indicators::increase(&data_nan, 1, 1, raise, &mut b),
            Err(VolasError::Value(_))
        ));

        let omit_obs = IndicatorOptions { nan_policy: NanPolicy::Omit, window_clock: Clock::Observations, ..Default::default() };
        assert_eq!(
            to_opt_bool(&indicators::increase(&data_nan, 1, 1, omit_obs, &mut b).unwrap()),
            vec![None, None, Some(true)]
        );

        let omit_pos = IndicatorOptions { nan_policy: NanPolicy::Omit, window_clock: Clock::Positions, ..Default::default() };
        assert_eq!(
            to_opt_bool(&indicators::increase(&data_nan, 1, 1, omit_pos, &mut b).unwrap()),
            vec![None, None, None]
        );

        let with_na = col_opt_f64(&[Some(1.0), Some(2.0), None, Some(3.0), Some(4.0)]);
        let obs = IndicatorOptions { window_clock: Clock::Observations, ..Default::default() };
        assert_eq!(
            to_opt_bool(&indicators::increase(&with_na, 2, 1, obs, &mut b).unwrap()),
            vec![None, None, None, Some(true), Some(true)]
        );

        let with_na_false = col_opt_f64(&[Some(2.0), Some(1.0), None]);
        let pos = IndicatorOptions { window_clock: Clock::Positions, ..Default::default() };
        assert_eq!(
            to_opt_bool(&indicators::increase(&with_na_false, 2, 1, pos, &mut b).unwrap()),
            vec![None, Some(false), Some(false)]
        );
    }

    #[test]
    fn beta_and_ttm_squeeze_on_keep_bit_exact_anchors_across_leading_na_slices() {
        let mut b = budget();
        let opts = IndicatorOptions::default();

        let base_x = [1e12, 1e12 + 1.0, 1e12 + 3.0, 1e12 + 2.0, 1e12 + 5.0, 1e12 + 4.0, 1e12 + 7.0];
        let base_y = [1e12, 1e12 + 2.0, 1e12 + 1.0, 1e12 + 4.0, 1e12 + 3.0, 1e12 + 6.0, 1e12 + 5.0];
        let mut full_x = vec![None];
        full_x.extend(base_x.iter().copied().map(Some));
        let mut full_y = vec![None];
        full_y.extend(base_y.iter().copied().map(Some));

        let full = indicators::beta(&col_opt_f64(&full_x), &col_opt_f64(&full_y), 3, 0, opts, &mut b).unwrap();
        let sliced = indicators::beta(&Column::f64(base_x.to_vec()), &Column::f64(base_y.to_vec()), 3, 1, opts, &mut b).unwrap();
        for i in 0..base_x.len() {
            assert_eq!(full.is_valid(i + 1), sliced.is_valid(i));
            if sliced.is_valid(i) {
                assert_eq!(full.get_f64(i + 1).to_bits(), sliced.get_f64(i).to_bits(), "beta bit diff at slice row {i}");
            }
        }

        // ttm_squeeze_on with leading NA vs sliced origin = 1
        let mut fh = vec![None];
        let mut fl = vec![None];
        let mut fc = vec![None];
        let mut sh = Vec::new();
        let mut sl = Vec::new();
        let mut sc = Vec::new();
        for i in 0..10 {
            let c = 1e12 + (i as f64) * 0.5 + if i % 2 == 0 { 0.25 } else { -0.25 };
            fh.push(Some(c + 1.0));
            fl.push(Some(c - 1.0));
            fc.push(Some(c));
            sh.push(c + 1.0);
            sl.push(c - 1.0);
            sc.push(c);
        }
        let sq_full = indicators::ttm_squeeze_on(
            &col_opt_f64(&fh), &col_opt_f64(&fl), &col_opt_f64(&fc), 3, 2.0, 1.5, 0, opts, &mut b,
        ).unwrap();
        let sq_slice = indicators::ttm_squeeze_on(
            &Column::f64(sh), &Column::f64(sl), &Column::f64(sc), 3, 2.0, 1.5, 1, opts, &mut b,
        ).unwrap();
        for i in 0..10 {
            assert_eq!(sq_full.is_valid(i + 1), sq_slice.is_valid(i));
            if sq_slice.is_valid(i) {
                assert_eq!(sq_full.get_f64(i + 1).to_bits(), sq_slice.get_f64(i).to_bits());
            }
        }
    }

    #[test]
    fn coppock_propagates_infinity_from_zero_prior() {
        let mut b = budget();
        let opts = IndicatorOptions::default();
        let close = Column::f64(vec![0.0, 1.0, 2.0, 3.0]);
        let out = to_opt_f64(&indicators::coppock(&close, 2, 1, 2, 0, opts, &mut b).unwrap());
        assert_eq!(out, vec![None, None, None, Some(f64::INFINITY)]);
    }

    #[test]
    fn cumulative_volume_indicators_do_not_ignore_nan_in_short_circuit_slots() {
        let mut b = budget();
        let prop = IndicatorOptions::default();
        let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };

        let c_obv = Column::f64(vec![10.0, 10.0, 12.0]);
        let v_obv = Column::f64(vec![100.0, f64::NAN, 50.0]);
        let obv_p = to_opt_f64(&indicators::obv(&c_obv, &v_obv, prop, &mut b).unwrap());
        assert_eq!(obv_p[0], Some(100.0));
        assert!(obv_p[1].is_some_and(f64::is_nan) && obv_p[2].is_some_and(f64::is_nan));
        assert!(matches!(indicators::obv(&c_obv, &v_obv, raise, &mut b), Err(VolasError::Value(_))));

        let h_ad = Column::f64(vec![10.0, 10.0]);
        let l_ad = Column::f64(vec![5.0, 10.0]);
        let c_ad = Column::f64(vec![8.0, f64::NAN]);
        let v_ad = Column::f64(vec![100.0, 100.0]);
        let ad_p = to_opt_f64(&indicators::ad(&h_ad, &l_ad, &c_ad, &v_ad, prop, &mut b).unwrap());
        assert_eq!(ad_p[0], Some(20.0));
        assert!(ad_p[1].is_some_and(f64::is_nan));
        assert!(matches!(indicators::ad(&h_ad, &l_ad, &c_ad, &v_ad, raise, &mut b), Err(VolasError::Value(_))));
        assert!(matches!(indicators::adosc(&h_ad, &l_ad, &c_ad, &v_ad, 1, 2, raise, &mut b), Err(VolasError::Value(_))));

        let c_pvt = Column::f64(vec![f64::NAN, 12.0]);
        let v_pvt = Column::f64(vec![100.0, 50.0]);
        let pvt_p = to_opt_f64(&indicators::pvt(&c_pvt, &v_pvt, prop, &mut b).unwrap());
        assert!(pvt_p[0].is_some_and(f64::is_nan) && pvt_p[1].is_some_and(f64::is_nan));

        let c_pvt2 = Column::f64(vec![10.0, 12.0]);
        let v_pvt2 = Column::f64(vec![f64::NAN, 50.0]);
        assert!(matches!(indicators::pvt(&c_pvt2, &v_pvt2, raise, &mut b), Err(VolasError::Value(_))));

        let h_wad = Column::f64(vec![11.0, f64::NAN]);
        let l_wad = Column::f64(vec![9.0, 9.5]);
        let c_wad = Column::f64(vec![10.0, 12.0]);
        let wad_p = to_opt_f64(&indicators::wad(&h_wad, &l_wad, &c_wad, prop, &mut b).unwrap());
        assert_eq!(wad_p[0], Some(0.0));
        assert!(wad_p[1].is_some_and(f64::is_nan));
    }

    #[test]
    fn hv_keeps_infinite_log_returns_without_false_raise_or_omit() {
        let mut b = budget();
        let close = Column::f64(vec![1.0, f64::INFINITY, 2.0, 3.0, 4.0]);

        let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
        let out_raise = to_opt_f64(&indicators::hv(&close, 2, 1.0, 0, raise, &mut b).unwrap());
        assert!(out_raise[0].is_none() && out_raise[1].is_none());
        assert!(out_raise[2].is_some_and(f64::is_nan));
        assert!(out_raise[3].is_some_and(f64::is_nan));
        assert!(out_raise[4].is_some_and(|v| v.is_finite() && v > 0.0));

        let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
        let out_omit = to_opt_f64(&indicators::hv(&close, 2, 1.0, 0, omit, &mut b).unwrap());
        assert!(out_omit[2].is_some_and(f64::is_nan));
        assert!(out_omit[3].is_some_and(f64::is_nan));
        assert!(out_omit[4].is_some_and(|v| v.is_finite() && v > 0.0));
    }
}

#[test]
fn native_increase_compares_mixed_scalars_exactly_in_owned_and_word_states() {
    use volas_compute::{Clock, IndicatorCodec, IndicatorKernel, IndicatorOptions};
    use volas_core::budget::MemoryBudget;

    let ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut workspace = ws_budget.try_reserve(0, "native increase").unwrap();
    for window_clock in [Clock::Positions, Clock::Observations] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Increase { repeat: 1, direction: -1 },
            IndicatorOptions { window_clock, ..Default::default() },
        ).unwrap();
        let mut state = codec.start(0, &mut workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let bound = 1_i64 << 53;
        let col_bad = Column::i64(vec![bound + 1]);
        let col_f64 = Column::f64(vec![bound as f64]);
        for (row, (col, expected)) in [
            (&col_bad, volas_core::Scalar::NA(volas_core::DType::Bool)),
            (&col_f64, volas_core::Scalar::Bool(true)),
            (&col_bad, volas_core::Scalar::Bool(false)),
        ].into_iter().enumerate() {
            let input = volas_compute::IndicatorInput { columns: &[col], origin: volas_core::PhysicalRow(row) };
            assert_eq!(
                codec.step(&mut state, input, volas_core::PhysicalRow(row), &mut workspace).unwrap(),
                volas_compute::IndicatorStep::Value(expected),
            );
            let mut restored = codec.restore(&words, &mut workspace).unwrap();
            assert_eq!(
                codec.step(&mut restored, input, volas_core::PhysicalRow(row), &mut workspace).unwrap(),
                volas_compute::IndicatorStep::Value(expected),
            );
            words.resize(restored.word_len(), 0.0);
            codec.write_words(&restored, &mut words).unwrap();
            let mut owned_words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut owned_words).unwrap();
            assert_eq!(
                words.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
                owned_words.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            );
        }
    }
    drop(workspace);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}
