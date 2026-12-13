use super::{
    admits_workspace, exact, indicators, raw, samples, Clock, Column, IndicatorCodec,
    IndicatorKernel, IndicatorOptions, MemoryBudget, NanPolicy, VolasError,
};

#[test]
fn recursive_position_clock_capability_matches_codec_configuration() {
    let positioned = IndicatorOptions {
        recursive_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let supported = [
        IndicatorKernel::ElderForce { period: 3 },
        IndicatorKernel::MassIndex { period: 3 },
        IndicatorKernel::MovingAverage(raw::MaStage::new(1, 7).unwrap()),
        IndicatorKernel::Mavp {
            min_period: 1,
            max_period: 1,
            matype: raw::MaKind::from_matype(7).unwrap(),
        },
    ];
    for kernel in supported {
        assert!(kernel.supports_recursive_position_clock());
        assert!(IndicatorCodec::new(kernel, positioned).is_ok());
    }

    let unsupported = [
        IndicatorKernel::Sar {
            acceleration: 0.02,
            maximum: 0.2,
        },
        IndicatorKernel::SarExt {
            start_value: 0.0,
            offset_on_reverse: 0.0,
            long: [0.02, 0.02, 0.2],
            short: [0.02, 0.02, 0.2],
        },
        IndicatorKernel::AccumulativeSwing { limit: 3.0 },
        IndicatorKernel::Hilbert {
            line: raw::HilbertLine::DcPeriod,
            second: false,
        },
        IndicatorKernel::Hilbert {
            line: raw::HilbertLine::Mama {
                fast_limit: 0.5,
                slow_limit: 0.05,
            },
            second: false,
        },
        IndicatorKernel::ConnorsRsi {
            rsi_len: 3,
            streak_len: 2,
            rank_len: 4,
        },
        IndicatorKernel::Trix { period: 3 },
        IndicatorKernel::Tsi { long: 4, short: 3 },
        IndicatorKernel::MovingAverage(raw::MaStage::new(3, 7).unwrap()),
        IndicatorKernel::Mavp {
            min_period: 2,
            max_period: 4,
            matype: raw::MaKind::from_matype(7).unwrap(),
        },
        IndicatorKernel::Stochastic {
            period: 4,
            stages: [Some(raw::MaStage::new(3, 7).unwrap()), None],
            rsi_period: Some(4),
        },
    ];
    for kernel in unsupported {
        assert!(!kernel.supports_recursive_position_clock());
        let err = IndicatorCodec::new(kernel, positioned)
            .err()
            .expect("unsupported recursive position clock kernel must fail");
        assert!(matches!(err, VolasError::Value(_)), "{err}");
    }
}

#[test]
fn mfi_emv_vr_batch_ignore_unread_leading_volume_and_match_codec() {
    let high = Column::f64(vec![11.0, 13.0, 5.0]);
    let low = Column::f64(vec![9.0, 11.0, 3.0]);
    let close = Column::f64(vec![10.0, 12.0, 4.0]);
    let vol_na = samples(&[0.0, 1e8, 1e8], &[false, true, true]);
    let vol_nan = Column::f64(vec![f64::NAN, 1e8, 1e8]);
    let mut budget = MemoryBudget::host_default();

    let positioned = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let observed = IndicatorOptions::default();
    let raise_pos = IndicatorOptions {
        window_clock: Clock::Positions,
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };

    // Case 1: Clock::Positions with volume[row - period] = NA.
    // Case 2: Clock::Observations & Clock::Positions with volume[row - period] = valid NaN (Propagate).
    // Case 3: Clock::Positions with volume[0] = valid NaN (Raise) does not error because volume[0] is unread.
    for (volume, options) in [
        (&vol_na, positioned),
        (&vol_nan, observed),
        (&vol_nan, positioned),
        (&vol_nan, raise_pos),
    ] {
        let mfi_batch =
            indicators::mfi(&high, &low, &close, volume, 2, 0, options, &mut budget).unwrap();
        let mfi_codec = IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period: 2 }, options)
            .unwrap()
            .column(&[&high, &low, &close, volume], 0, &mut budget)
            .unwrap();
        exact(&mfi_batch, 0, None);
        exact(&mfi_batch, 1, None);
        exact(&mfi_batch, 2, Some(75.0));
        exact(&mfi_codec, 2, Some(75.0));

        let emv_batch = indicators::emv(&high, &low, volume, 2, 0, options, &mut budget).unwrap();
        let emv_codec = IndicatorCodec::new(IndicatorKernel::EaseOfMovement { period: 2 }, options)
            .unwrap()
            .column(&[&high, &low, volume], 0, &mut budget)
            .unwrap();
        exact(&emv_batch, 0, None);
        exact(&emv_batch, 1, None);
        exact(&emv_batch, 2, Some(-6.0));
        exact(&emv_codec, 2, Some(-6.0));

        let vr_batch = indicators::vr(&close, volume, 2, 0, options, &mut budget).unwrap();
        let vr_codec = IndicatorCodec::new(IndicatorKernel::VolumeRatio { period: 2 }, options)
            .unwrap()
            .column(&[&close, volume], 0, &mut budget)
            .unwrap();
        exact(&vr_batch, 0, None);
        exact(&vr_batch, 1, None);
        exact(&vr_batch, 2, Some(100.0));
        exact(&vr_codec, 2, Some(100.0));
    }
}

#[test]
fn earliest_seeded_mark_honors_nan_policy_omit_and_dkx_uses_ohlc_order() {
    let omit = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        ..IndicatorOptions::default()
    };
    let propagate = IndicatorOptions::default();
    let ema_omit = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(raw::MaStage::new(3, 1).unwrap()),
        omit,
    )
    .unwrap();
    let ema_prop = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(raw::MaStage::new(3, 1).unwrap()),
        propagate,
    )
    .unwrap();
    let sma = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(raw::MaStage::new(3, 0).unwrap()),
        propagate,
    )
    .unwrap();

    assert!(ema_omit.periodic_marks_wait_for_seed());
    assert!(!sma.periodic_marks_wait_for_seed());

    let with_nan = Column::f64(vec![1.0, f64::NAN, 2.0, 3.0, 4.0]);
    assert_eq!(ema_omit.earliest_seeded_mark(&[&with_nan], 0..5), Some(4));
    assert_eq!(ema_prop.earliest_seeded_mark(&[&with_nan], 0..5), Some(3));
    assert_eq!(ema_omit.earliest_seeded_mark(&[&with_nan], 0..3), Some(4));
    assert_eq!(sma.earliest_seeded_mark(&[&with_nan], 0..5), None);

    // DKX FiniteComposition reads standard [open, high, low, close] order:
    // (3*5 + 1 + 2 + 6) / 6 = 4.0 (C,L,O,H order on [O,H,L,C] would yield 3.0).
    let open = Column::f64(vec![2.0; 20]);
    let high = Column::f64(vec![6.0; 20]);
    let low = Column::f64(vec![1.0; 20]);
    let close = Column::f64(vec![5.0; 20]);
    let mut budget = MemoryBudget::host_default();
    let codec = IndicatorCodec::new(
        IndicatorKernel::FiniteComposition(raw::FiniteComposition::dkx(None).unwrap()),
        propagate,
    )
    .unwrap();
    let from_codec = codec
        .column(&[&open, &high, &low, &close], 0, &mut budget)
        .unwrap();
    let from_batch =
        indicators::dkx(&open, &high, &low, &close, 0, propagate, &mut budget).unwrap();
    exact(&from_codec, 19, Some(4.0));
    exact(&from_batch, 19, Some(4.0));
}

#[test]
fn kernel_earliest_exact_row_owns_observation_clock_hv_omit_and_stoch_stages() {
    let omit = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        ..IndicatorOptions::default()
    };
    let propagate = IndicatorOptions::default();
    let positioned = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::host_default();

    let with_nan = Column::f64(vec![1.0, f64::NAN, 2.0, 3.0]);
    assert_eq!(
        crate::missing::observation_end(&[&with_nan], 0..4, 2, NanPolicy::Omit),
        3
    );
    assert_eq!(
        crate::missing::observation_end(&[&with_nan], 0..4, 2, NanPolicy::Propagate),
        2
    );

    let mavp = IndicatorKernel::Mavp {
        min_period: 2,
        max_period: 4,
        matype: raw::MaKind::from_matype(0).unwrap(),
    };
    assert!(mavp.uses_observation_clock(positioned));

    // HV under NanPolicy::Omit requires consecutive finite positive prices to form returns.
    let hv = IndicatorKernel::HistoricalVolatility {
        period: 3,
        annualization: 1.0,
    };
    let prices = Column::f64(vec![10.0, -1.0, 12.0, 14.0, 16.0]);
    assert_eq!(
        hv.earliest_exact_row(&[&prices], 0..4, 3, omit, &mut budget)
            .unwrap(),
        usize::MAX
    );
    assert_eq!(
        hv.earliest_exact_row(&[&prices], 0..5, 3, omit, &mut budget)
            .unwrap(),
        5
    );
    assert_eq!(
        hv.earliest_exact_row(&[&prices], 0..5, 3, positioned, &mut budget)
            .unwrap(),
        3
    );

    // Stochastic stages advance across RSV -> slow K -> slow D using compute's own pipeline.
    let stoch_d = IndicatorKernel::Stochastic {
        period: 2,
        stages: [
            Some(raw::MaStage::new(2, 0).unwrap()),
            Some(raw::MaStage::new(2, 0).unwrap()),
        ],
        rsi_period: None,
    };
    let h_clean = Column::f64(vec![12.0, 14.0, 16.0, 18.0, 20.0]);
    let l_clean = Column::f64(vec![10.0, 12.0, 14.0, 16.0, 18.0]);
    let c_clean = Column::f64(vec![11.0, 13.0, 15.0, 17.0, 19.0]);
    assert_eq!(
        stoch_d
            .earliest_exact_row(
                &[&h_clean, &l_clean, &c_clean],
                0..5,
                3,
                propagate,
                &mut budget
            )
            .unwrap(),
        3
    );

    let c_nan = Column::f64(vec![11.0, f64::NAN, 15.0, 17.0, 19.0]);
    assert_eq!(
        stoch_d
            .earliest_exact_row(&[&h_clean, &l_clean, &c_nan], 0..5, 3, omit, &mut budget)
            .unwrap(),
        4
    );
}

#[test]
fn hilbert_pair_entries_reject_recursive_position_clock() {
    let price = Column::f64(vec![10.0; 80]);
    let positioned = IndicatorOptions {
        recursive_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::host_default();

    let mama_err = indicators::mama(&price, 0.5, 0.05, positioned, &mut budget)
        .expect_err("mama must reject recursive position clock");
    assert!(matches!(mama_err, VolasError::Value(_)), "{mama_err}");

    let phasor_err = indicators::ht_phasor(&price, positioned, &mut budget)
        .expect_err("ht_phasor must reject recursive position clock");
    assert!(matches!(phasor_err, VolasError::Value(_)), "{phasor_err}");

    let sine_err = indicators::ht_sine(&price, positioned, &mut budget)
        .expect_err("ht_sine must reject recursive position clock");
    assert!(matches!(sine_err, VolasError::Value(_)), "{sine_err}");

    let nonfinite_err = indicators::mama(
        &price,
        f64::NAN,
        0.05,
        IndicatorOptions::default(),
        &mut budget,
    )
    .expect_err("mama must reject non-finite limits");
    assert!(
        matches!(nonfinite_err, VolasError::Value(_)),
        "{nonfinite_err}"
    );
}

#[test]
fn ema_diff_seeded_delegates_to_macd_for_prefix_invariance_and_scaled_precision() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();

    // Subnormal dense input must stay off the unscaled fast path and agree bit-for-bit
    // with both a trailing-NA prefix and indicators::macd.
    let subnormal_values = [1e-320, 2e-320, 3e-320, 4e-320, 5e-320, 6e-320];
    let dense_subnormal = Column::f64(subnormal_values.to_vec());
    let gapped_subnormal = samples(
        &[1e-320, 2e-320, 3e-320, 4e-320, 5e-320, 6e-320, 0.0],
        &[true, true, true, true, true, true, false],
    );
    let diff_dense =
        crate::kernels::ema_diff_seeded(&dense_subnormal, 2, 4, options, &mut budget).unwrap();
    let diff_gapped =
        crate::kernels::ema_diff_seeded(&gapped_subnormal, 2, 4, options, &mut budget).unwrap();
    let macd_dense = indicators::macd(&dense_subnormal, 2, 4, options, &mut budget).unwrap();
    for row in 0..subnormal_values.len() {
        let expected = macd_dense.is_valid(row).then(|| macd_dense.get_f64(row));
        exact(&diff_dense, row, expected);
        exact(&diff_gapped, row, expected);
    }
    exact(&diff_gapped, subnormal_values.len(), None);

    // Extreme-magnitude gapped input keeps scaled difference precision rather than plain f64 subtraction.
    let huge_gapped = samples(
        &[1e308, 1e308, 1.5e308, 1.5e308, 1.5e308, 0.0],
        &[true, true, true, true, true, false],
    );
    let diff_huge =
        crate::kernels::ema_diff_seeded(&huge_gapped, 2, 4, options, &mut budget).unwrap();
    let macd_huge = indicators::macd(&huge_gapped, 2, 4, options, &mut budget).unwrap();
    for row in 0..huge_gapped.len() {
        let expected = macd_huge.is_valid(row).then(|| macd_huge.get_f64(row));
        exact(&diff_huge, row, expected);
    }

    // Period ordering and zero-period validation remain enforced.
    assert!(matches!(
        crate::kernels::ema_diff_seeded(&dense_subnormal, 4, 2, options, &mut budget),
        Err(VolasError::Value(_))
    ));
    assert!(matches!(
        crate::kernels::ema_diff_seeded(&dense_subnormal, 0, 2, options, &mut budget),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn ema_cascade_gates_dense_fast_path_on_within_band_for_prefix_invariance() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();

    // Subnormal dense input with an odd seed sum must stay off the unscaled fast path so it
    // preserves scaled precision and matches a trailing-NA prefix bit-for-bit across depths.
    let subnormal_values = [
        f64::from_bits(1),
        f64::from_bits(2),
        f64::from_bits(3),
        f64::from_bits(4),
        f64::from_bits(5),
        f64::from_bits(6),
    ];
    let dense_subnormal = Column::f64(subnormal_values.to_vec());
    let gapped_subnormal = samples(
        &[
            f64::from_bits(1),
            f64::from_bits(2),
            f64::from_bits(3),
            f64::from_bits(4),
            f64::from_bits(5),
            f64::from_bits(6),
            0.0,
        ],
        &[true, true, true, true, true, true, false],
    );
    let seeded_subnormal =
        crate::kernels::ema_seeded(&dense_subnormal, 2, options, &mut budget).unwrap();
    let cascade1_dense =
        crate::kernels::ema_cascade::<1>(&dense_subnormal, 2, options, &mut budget).unwrap();
    let cascade1_gapped =
        crate::kernels::ema_cascade::<1>(&gapped_subnormal, 2, options, &mut budget).unwrap();
    for row in 0..subnormal_values.len() {
        let expected = seeded_subnormal
            .is_valid(row)
            .then(|| seeded_subnormal.get_f64(row));
        exact(&cascade1_dense, row, expected);
        exact(&cascade1_gapped, row, expected);
    }
    exact(&cascade1_gapped, subnormal_values.len(), None);

    let cascade2_dense =
        crate::kernels::ema_cascade::<2>(&dense_subnormal, 2, options, &mut budget).unwrap();
    let cascade2_gapped =
        crate::kernels::ema_cascade::<2>(&gapped_subnormal, 2, options, &mut budget).unwrap();
    for row in 0..subnormal_values.len() {
        let expected = cascade2_gapped
            .is_valid(row)
            .then(|| cascade2_gapped.get_f64(row));
        exact(&cascade2_dense, row, expected);
    }
    exact(&cascade2_gapped, subnormal_values.len(), None);

    // Extreme-magnitude dense input must also agree bit-for-bit with a trailing-NA prefix.
    let huge_values = [1e308, 1e308, 1.5e308, 1.5e308, 1.5e308];
    let dense_huge = Column::f64(huge_values.to_vec());
    let gapped_huge = samples(
        &[1e308, 1e308, 1.5e308, 1.5e308, 1.5e308, 0.0],
        &[true, true, true, true, true, false],
    );
    let huge_dense =
        crate::kernels::ema_cascade::<2>(&dense_huge, 2, options, &mut budget).unwrap();
    let huge_gapped =
        crate::kernels::ema_cascade::<2>(&gapped_huge, 2, options, &mut budget).unwrap();
    for row in 0..huge_values.len() {
        let expected = huge_gapped.is_valid(row).then(|| huge_gapped.get_f64(row));
        exact(&huge_dense, row, expected);
    }
    exact(&huge_gapped, huge_values.len(), None);
}

#[test]
fn cmo_period_one_follows_ieee_arithmetic_for_infinities() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();

    // Every pair with at least one infinity yields NaN for CMO(1) under IEEE
    // arithmetic (inf - inf or ±inf / inf). For RSI(1), 100 * gain / (gain + loss)
    // yields 0.0 when change == -inf (0.0 / +inf) and NaN otherwise.
    for (pair, rsi_expected) in [
        ([f64::INFINITY, f64::INFINITY], None),
        ([f64::NEG_INFINITY, f64::NEG_INFINITY], None),
        ([1.0, f64::INFINITY], None),
        ([f64::INFINITY, 1.0], Some(0.0_f64)),
        ([1.0, f64::NEG_INFINITY], Some(0.0_f64)),
        ([f64::NEG_INFINITY, 1.0], None),
        ([f64::INFINITY, f64::NEG_INFINITY], Some(0.0_f64)),
        ([f64::NEG_INFINITY, f64::INFINITY], None),
    ] {
        let col = Column::f64(pair.to_vec());
        let cmo_col = indicators::cmo(&col, 1, options, &mut budget).unwrap();
        let rsi_col = indicators::rsi(&col, 1, options, &mut budget).unwrap();
        assert!(!cmo_col.is_valid(0));
        assert!(
            cmo_col.is_valid(1) && cmo_col.get_f64(1).is_nan(),
            "cmo({pair:?})"
        );
        assert!(rsi_col.is_valid(1), "rsi({pair:?}) validity");
        match rsi_expected {
            Some(v) => assert_eq!(rsi_col.get_f64(1).to_bits(), v.to_bits(), "rsi({pair:?})"),
            None => assert!(rsi_col.get_f64(1).is_nan(), "rsi({pair:?})"),
        }
        let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
        let prop_cmo = indicators::cmo(&Column::f64(pair.to_vec()), 1, prop, &mut budget).unwrap();
        assert!(prop_cmo.get_f64(1).is_nan(), "prop cmo({pair:?})");
    }

    // Finite inputs whose difference overflows still resolve by price ordering.
    let overflow_pair = [-1e308, 1e308, -1e308, -1e308];
    let overflow_col = Column::f64(overflow_pair.to_vec());
    let overflow_out = indicators::cmo(&overflow_col, 1, options, &mut budget).unwrap();
    for (row, expected) in [None, Some(100.0), Some(-100.0), Some(0.0)]
        .into_iter()
        .enumerate()
    {
        exact(&overflow_out, row, expected);
    }
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let overflow_prop = indicators::cmo(&overflow_col, 1, prop, &mut budget).unwrap();
    assert_eq!([overflow_prop.get_f64(1), overflow_prop.get_f64(2), overflow_prop.get_f64(3)], [100.0, -100.0, 0.0]);

    // Series mixing infinities, equal infinities, finite recovery, and finite overflow:
    // verify values plus batch-vs-incremental bit-identity on both typed and raw paths.
    let series = [
        1.0,
        f64::INFINITY,
        f64::INFINITY,
        2.0,
        3.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        -1e308,
        1e308,
        1e308,
    ];
    let source = Column::f64(series.to_vec());
    let codec = IndicatorCodec::new(
        IndicatorKernel::GainLoss(crate::metadata::GainLossCodec::cmo(1)),
        options,
    )
    .unwrap();
    let batch = codec.column(&[&source], 0, &mut budget).unwrap();
    let expected_values = [
        None,
        Some(f64::NAN),
        Some(f64::NAN),
        Some(f64::NAN),
        Some(100.0),
        Some(f64::NAN),
        Some(f64::NAN),
        Some(f64::NAN),
        Some(100.0),
        Some(0.0),
    ];
    for (row, expected) in expected_values.into_iter().enumerate() {
        exact(&batch, row, expected);
    }

    let storage = admits_workspace(1 << 20);
    for cut in 1..series.len() {
        let prefix = codec
            .capture_pass(&[&source], 0, 0..cut, &[], &storage)
            .unwrap();
        let mut state = codec.restore(&prefix.after, &storage).unwrap();
        for (row, &value) in series.iter().enumerate().skip(cut) {
            let stepped = super::super::unwrap_step(
                codec
                    .advance_row(
                        &mut state,
                        row,
                        &[Some(value)],
                        Clock::Observations,
                        &storage,
                    )
                    .unwrap(),
            );
            assert_eq!(
                stepped.is_some(),
                batch.is_valid(row),
                "validity at cut {cut}, row {row}"
            );
            if let Some(got) = stepped {
                assert_eq!(
                    got.to_bits(),
                    batch.get_f64(row).to_bits(),
                    "bits at cut {cut}, row {row}"
                );
            }
        }
    }

    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let prop_full = indicators::cmo(&Column::f64(series.to_vec()), 1, prop, &mut budget).unwrap();
    let raw_full: Vec<f64> = (0..series.len()).map(|i| prop_full.get_f64(i)).collect();
    for (row, &expected) in raw_full.iter().enumerate().skip(1) {
        assert_eq!(
            expected.to_bits(),
            batch.get_f64(row).to_bits(),
            "prop vs column at row {row}"
        );
    }
    let cmo_k = IndicatorKernel::GainLoss(crate::column_kernel::gain_loss::GainLossCodec::cmo(1));
    for from in 2..series.len() {
        let state = crate::raw::codec_test_support::capture_words_with(cmo_k.clone(), prop, &[&series[..from]], 0).unwrap();
        let (tail, _) = crate::raw::codec_test_support::resume_batch_with(cmo_k.clone(), prop, &[&series], 0, from, &state).unwrap();
        assert_eq!(tail.len(), series.len() - from);
        for (offset, (&got, &expected)) in tail.iter().zip(&raw_full[from..]).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "codec resume bits at from {from}, offset {offset}"
            );
        }
        let mut cur = state;
        for (row, &expected) in raw_full.iter().enumerate().skip(from) {
            let (got, next) = crate::raw::codec_test_support::resume_one_with(cmo_k.clone(), prop, &[&series], 0, row, &cur).unwrap();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "codec resume_one bits at from {from}, row {row}"
            );
            cur = next;
        }
    }

    // Gapped column containing NA alongside infinities must also match batch vs incremental bit-for-bit.
    let gapped = samples(
        &[1.0, 0.0, f64::INFINITY, f64::INFINITY, 0.0, 2.0, 3.0],
        &[true, false, true, true, false, true, true],
    );
    let gapped_batch = codec.column(&[&gapped], 0, &mut budget).unwrap();
    for cut in 1..gapped.len() {
        let prefix = codec
            .capture_pass(&[&gapped], 0, 0..cut, &[], &storage)
            .unwrap();
        let mut state = codec.restore(&prefix.after, &storage).unwrap();
        for row in cut..gapped.len() {
            let input = gapped.is_valid(row).then(|| gapped.get_f64(row));
            let stepped = super::super::unwrap_step(
                codec
                    .advance_row(&mut state, row, &[input], Clock::Observations, &storage)
                    .unwrap(),
            );
            assert_eq!(
                stepped.is_some(),
                gapped_batch.is_valid(row),
                "gapped validity at cut {cut}, row {row}"
            );
            if let Some(got) = stepped {
                assert_eq!(
                    got.to_bits(),
                    gapped_batch.get_f64(row).to_bits(),
                    "gapped bits at cut {cut}, row {row}"
                );
            }
        }
    }
}
