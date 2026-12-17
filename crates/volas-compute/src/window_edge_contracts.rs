use crate::raw::indicators as ind;
use volas_numeric::exact::work::measure_work;
use volas_numeric::ieee::shift;

#[test]
fn dispersion_threshold_crossings_keep_linear_work_and_exact_bits() {
    const N: usize = 384;
    const W: usize = 256;
    // Each complete window alternates between 299 and 301 exponent bits.
    // The squared prices overflow in the original units.
    let data: Vec<_> = (0..N)
        .map(|i| shift(1.0, (500 + 300 * i / (W - 1) + i % 2) as i32))
        .collect();
    let ws = crate::raw::codec_test_support::workspace();
    let (batch, used) = measure_work(48 * N, || {
        crate::raw::kernels::rolling_population_deviation(&data, W, &ws).unwrap()
    });
    assert!(used >= W);
    // Exact integer comoments, divided by 256² and square-rooted with a single
    // certified rounding (AR-14).
    let expected = [
        0x71c0_35b9_b8fd_dd19, 0x71c6_b229_d5b9_59a4, 0x71e0_e995_e876_2339, 0x71e7_3124_cb3e_fc96,
        0x7200_f360_5dce_b805, 0x7207_3795_addf_7725, 0x7230_35bc_6d72_e570, 0x7236_b220_7cb7_c528,
        0x7250_e991_56ff_1d55, 0x7257_311e_b3f9_c1f5, 0x7270_f35e_e6d3_f78a, 0x7277_3793_ebae_5156,
        0x72a0_35bc_43c9_c4ed, 0x72a6_b220_4867_4e87, 0x72c0_e991_4b0a_5587, 0x72c7_311e_a5bc_d058,
        0x72e0_f35e_e3b8_fe77, 0x72f2_086c_5bc0_febf, 0x7310_90be_762e_4d3e, 0x7316_f213_d9af_37f5,
        0x7330_ee7c_2b49_7254, 0x7337_345c_a774_ff5f, 0x7350_f387_adbd_b6f5, 0x7362_0867_bf61_6345,
        0x7380_90ba_48d1_b787, 0x7386_f20e_0ba0_d6fc, 0x73a0_ee7a_bb80_c896, 0x73a7_345a_ea94_6a43,
        0x73c0_f387_4b45_4b2b, 0x73d2_0867_8bd8_b9f7, 0x73f0_90ba_3d96_0584, 0x73f6_f20d_fdf0_ac6b,
        0x7410_ee7a_b874_26b1, 0x7417_345a_e6f9_c735, 0x7440_35b9_b8fd_dd19, 0x7446_b229_d5b9_59a4,
        0x7460_e995_e876_2339, 0x7467_3124_cb3e_fc96, 0x7480_f360_5dce_b805, 0x7487_3795_addf_7725,
        0x74b0_35bc_6d72_e570, 0x74b6_b220_7cb7_c528, 0x74d0_e991_56ff_1d55, 0x74d7_311e_b3f9_c1f5,
        0x74f0_f35e_e6d3_f78a, 0x74f7_3793_ebae_5156, 0x7520_35bc_43c9_c4ed, 0x7526_b220_4867_4e87,
        0x7540_e991_4b0a_5587, 0x7547_311e_a5bc_d058, 0x7560_f35e_e3b8_fe77, 0x7572_086c_5bc0_febf,
        0x7590_90be_762e_4d3e, 0x7596_f213_d9af_37f5, 0x75b0_ee7c_2b49_7254, 0x75b7_345c_a774_ff5f,
        0x75d0_f387_adbd_b6f5, 0x75e2_0867_bf61_6345, 0x7600_90ba_48d1_b787, 0x7606_f20e_0ba0_d6fc,
        0x7620_ee7a_bb80_c896, 0x7627_345a_ea94_6a43, 0x7640_f387_4b45_4b2b, 0x7652_0867_8bd8_b9f7,
        0x7670_90ba_3d96_0584, 0x7676_f20d_fdf0_ac6b, 0x7690_ee7a_b874_26b1, 0x7697_345a_e6f9_c735,
        0x76c0_35b9_b8fd_dd19, 0x76c6_b229_d5b9_59a4, 0x76e0_e995_e876_2339, 0x76e7_3124_cb3e_fc96,
        0x7700_f360_5dce_b805, 0x7707_3795_addf_7725, 0x7730_35bc_6d72_e570, 0x7736_b220_7cb7_c528,
        0x7750_e991_56ff_1d55, 0x7757_311e_b3f9_c1f5, 0x7770_f35e_e6d3_f78a, 0x7777_3793_ebae_5156,
        0x77a0_35bc_43c9_c4ed, 0x77a6_b220_4867_4e87, 0x77c0_e991_4b0a_5587, 0x77c7_311e_a5bc_d058,
        0x77e0_f35e_e3b8_fe77, 0x77f2_086c_5bc0_febf, 0x7810_90be_762e_4d3e, 0x7816_f213_d9af_37f5,
        0x7830_ee7c_2b49_7254, 0x7837_345c_a774_ff5f, 0x7850_f387_adbd_b6f5, 0x7862_0867_bf61_6345,
        0x7880_90ba_48d1_b787, 0x7886_f20e_0ba0_d6fc, 0x78a0_ee7a_bb80_c896, 0x78a7_345a_ea94_6a43,
        0x78c0_f387_4b45_4b2b, 0x78d2_0867_8bd8_b9f7, 0x78f0_90ba_3d96_0584, 0x78f6_f20d_fdf0_ac6b,
        0x7910_ee7a_b874_26b1, 0x7917_345a_e6f9_c735, 0x7940_35b9_b8fd_dd19, 0x7946_b229_d5b9_59a4,
        0x7960_e995_e876_2339, 0x7967_3124_cb3e_fc96, 0x7980_f360_5dce_b805, 0x7987_3795_addf_7725,
        0x79b0_35bc_6d72_e570, 0x79b6_b220_7cb7_c528, 0x79d0_e991_56ff_1d55, 0x79d7_311e_b3f9_c1f5,
        0x79f0_f35e_e6d3_f78a, 0x79f7_3793_ebae_5156, 0x7a20_35bc_43c9_c4ed, 0x7a26_b220_4867_4e87,
        0x7a40_e991_4b0a_5587, 0x7a47_311e_a5bc_d058, 0x7a60_f35e_e3b8_fe77, 0x7a72_086c_5bc0_febf,
        0x7a90_90be_762e_4d3e, 0x7a96_f213_d9af_37f5, 0x7ab0_ee7c_2b49_7254, 0x7ab7_345c_a774_ff5f,
        0x7ad0_f387_adbd_b6f5, 0x7ae2_0867_bf61_6345, 0x7b00_90ba_48d1_b787, 0x7b06_f20e_0ba0_d6fc,
        0x7b20_ee7a_bb80_c896,
    ];
    for (row, (&value, expected)) in batch[W - 1..].iter().zip(expected).enumerate() {
        assert_eq!(value.to_bits(), expected, "row {}", row + W - 1);
    }
}

#[test]
fn flat_brar_ar_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let ws = crate::raw::codec_test_support::workspace();
    let (values, _) = measure_work(16 * N, || ind::brar_ar_with_workspace(&flat, &flat, &flat, W, &ws).unwrap());
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn flat_brar_br_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let ws = crate::raw::codec_test_support::workspace();
    let (values, _) = measure_work(16 * N, || ind::brar_br_with_workspace(&flat, &flat, &flat, W, &ws).unwrap());
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn one_sided_vr_keeps_linear_work() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values as col_values};
    const W: usize = 64;
    const N: usize = 3 * W;
    let close: Vec<_> = (1..=N).map(|i| i as f64).collect();
    let (cc, vc) = (col(&close), col(&[1.0; N]));
    let (values, _) = measure_work(16 * N, || col_values(prod::vr(&cc, &vc, W, 0, prop_options(), &mut budget()).unwrap()));
    assert!(values[..W].iter().all(|x| x.is_nan()));
    assert!(values[W..].iter().all(|&x| x == f64::INFINITY));
}

#[test]
fn flat_chop_keeps_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let flat = [1.0; N];
    let ws = crate::raw::codec_test_support::workspace();
    let (values, _) = measure_work(16 * N, || ind::chop_with_workspace(&flat, &flat, &flat, W, None, &ws).unwrap());
    assert!(values.iter().all(|x| x.is_nan()));
}

#[test]
fn dpo_near_mean_keeps_linear_work() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values as col_values};
    const W: usize = 63;
    const N: usize = 3 * W;
    // The average is 1 + one third of an ULP at 1. The two repeated
    // 1.0 prices therefore cancel the upper word of the mean exactly.
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { 1.0_f64.next_up() } else { 1.0 }).collect();
    let cc = col(&close);
    let (values, _) = measure_work(16 * N, || col_values(prod::dpo(&cc, W, 0, prop_options(), &mut budget()).unwrap()));
    for (row, &value) in values.iter().enumerate().skip(W - 1) {
        let want = if (row - W / 2 - 1) % 3 == 2 { 2.0 } else { -1.0 } * f64::EPSILON / 3.0;
        assert_eq!(value.to_bits(), want.to_bits(), "row {row}");
    }
}

#[test]
fn squeeze_overflowing_delta_keeps_linear_work() {
    const W: usize = 15;
    const N: usize = 4 * W;
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX }).collect();
    let ws = crate::raw::codec_test_support::workspace();
    let (values, _) = measure_work(24 * N, || ind::ttm_squeeze_momentum_with_workspace([&close, &close, &close], W, &ws).unwrap());
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..].iter().all(|x| x.is_finite()));
}

#[test]
fn squeeze_near_midpoint_keeps_linear_work() {
    const W: usize = 63;
    const N: usize = 3 * W;
    // The exact close mean differs from both extrema by less than one ULP.
    let close: Vec<_> = (0..N).map(|i| if i % 3 == 2 { 1.0_f64.next_up() } else { 1.0 }).collect();
    let extrema = [1.0; N];
    let ws = crate::raw::codec_test_support::workspace();
    let (values, _) = measure_work(16 * N, || ind::ttm_squeeze_momentum_with_workspace([&extrema, &extrema, &close], W, &ws).unwrap());
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..].iter().all(|x| x.is_finite()));
}

#[test]
fn correl_sparse_recovery_keeps_linear_work() {
    use volas_numeric::exact::work::measure_statistic_work;
    use volas_numeric::window::{PairStatistic, SlidingPairState};

    const W: usize = 64;
    const N: usize = 3 * W;
    let row = |i: usize| {
        let value = if i.is_multiple_of(2) { 1.0 } else { shift(1.0, 520) };
        (value, value)
    };
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut recovery = SlidingPairState::with_budget(&budget);
    measure_statistic_work(16 * N, || {
        for i in 0..N {
            if i >= W {
                recovery.try_update(row(i - W), false, true).unwrap();
            }
            recovery.try_update(row(i), true, true).unwrap();
            if i + 1 >= W && i % 2 == (W - 1) % 2 {
                assert_eq!(recovery.try_read(PairStatistic::Correlation).unwrap(), 1.0);
            }
        }
    });
}

#[test]
fn beta_sparse_recovery_keeps_linear_work() {
    use volas_numeric::window::SlidingBetaState;
    use volas_numeric::quotient::Quotient;
    
    const W: usize = 64;
    const N: usize = 3 * W;
    let value = |i: usize| if i.is_multiple_of(2) { 1.0 } else { 2.0 };
    let plain = |i| (value(i), value(i), true);
    let exact = |i| {
        let q = || Quotient::of(value(i));
        (q(), q())
    };
    for overflow in [false, true] {
        let spill = volas_numeric::SpillBudget::new(1 << 20);
        let mut recovery = SlidingBetaState::with_budget(&spill);
        let returns = |i| if overflow { (f64::INFINITY, f64::INFINITY, true) } else { plain(i) };
        measure_work(16 * N, || {
            for i in (W - 1..N).step_by(2) {
                assert_eq!(recovery.try_step(i, W, N, &returns, &exact).unwrap(), 1.0);
            }
        });
    }
}

#[test]
fn accbands_overflowing_edges_keep_linear_work() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values as col_values};
    const W: usize = 63;
    const N: usize = 3 * W;
    let high: Vec<_> = (0..N).map(|i| if i.is_multiple_of(2) { -f64::MAX } else { f64::MAX }).collect();
    let low: Vec<_> = high.iter().map(|&x| 0.5 * x).collect();
    let (hc, lc) = (col(&high), col(&low));
    let (out, _) = measure_work(16 * N, || col_values(prod::accbands_upper(&hc, &lc, W, 0, prop_options(), &mut budget()).unwrap()));
    assert!(out[..W - 1].iter().all(|x| x.is_nan()));
    for (i, &value) in out.iter().enumerate().skip(W - 1) {
        let single = col_values(prod::accbands_upper(&col(&high[i + 1 - W..=i]), &col(&low[i + 1 - W..=i]), W, 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(value.to_bits(), single[W - 1].to_bits(), "row {i}");
    }
}

#[test]
fn correl_threshold_crossings_keep_linear_work() {
    use crate::raw::codec_test_support::column_values;
    use crate::IndicatorKernel;

    const N: usize = 384;
    const W: usize = 256;
    let data: Vec<_> = (0..N)
        .map(|i| shift(1.0, (500 + 300 * i / (W - 1) + i % 2) as i32))
        .collect();
    let (values, _) = measure_work(48 * N, || {
        column_values(IndicatorKernel::Correlation { period: W }, &[&data, &data], 0).unwrap()
    });
    for (i, value) in values.into_iter().enumerate().skip(W - 1) {
        assert_eq!(value.to_bits(), 1.0_f64.to_bits(), "row {i}");
    }
}

#[test]
fn vortex_overflowing_ranges_keep_linear_work() {
    const W: usize = 64;
    const N: usize = 3 * W;
    let high = [f64::MAX; N];
    let low = [-f64::MAX; N];
    let close = [0.0; N];
    // Both movement and true range equal twice MAX on each complete row.
    let ws = crate::raw::codec_test_support::workspace();
    let (out, _) = measure_work(16 * N, || ind::vortex_with_workspace([&high, &low, &close], W, true, false, &ws).unwrap());
    assert!(out[..W].iter().all(|x| x.is_nan()));
    assert!(out[W..].iter().all(|&x| x.to_bits() == 1.0_f64.to_bits()));
}

#[test]
fn squeeze_keeps_the_unscaled_fit_before_the_first_overflowing_delta() {
    const W: usize = 5;
    const PREFIX: usize = 2 * W + 4;
    let mut close = vec![1.0; PREFIX];
    close.extend((0..3 * W).map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX }));
    let ws = crate::raw::codec_test_support::workspace();
    let values = ind::ttm_squeeze_momentum_with_workspace([&close, &close, &close], W, &ws).unwrap();
    assert!(values[..2 * (W - 1)].iter().all(|x| x.is_nan()));
    assert!(values[2 * (W - 1)..PREFIX].iter().all(|x| x.to_bits() == 0));
    assert!(values.last().unwrap().is_finite());
}

#[test]
fn quantile_endpoints_preserve_the_selected_samples_bits() {
    use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions, Scalar};
    use volas_numeric::QuantileMethod as Q;

    let cases: &[(&[f64], f64, Q, f64)] = &[
        (&[-0.0], 0.7, Q::Midpoint, -0.0),
        (&[-0.0], 0.7, Q::Linear, -0.0),
        (&[0.0, -0.0], 0.5, Q::Linear, -0.0),
        (&[0.0, -0.0], 0.5, Q::Lower, -0.0),
        (&[0.0, -0.0], 0.5, Q::Higher, 0.0),
        (&[0.0, -0.0], 0.5, Q::Nearest, -0.0),
        (&[-0.0, 0.0], 1.0, Q::Linear, 0.0),
        (&[1.0, 2.0, 3.0, 4.0], 0.5, Q::Nearest, 3.0),
        (&[f64::INFINITY], 0.5, Q::Midpoint, f64::INFINITY),
        (&[f64::NEG_INFINITY, f64::NEG_INFINITY], 0.5, Q::Linear, f64::NEG_INFINITY),
        (&[1.0, f64::INFINITY], 0.5, Q::Linear, f64::INFINITY),
        (&[f64::NEG_INFINITY, f64::INFINITY], 0.0, Q::Linear, f64::NEG_INFINITY),
        (&[f64::NEG_INFINITY, f64::INFINITY], 0.5, Q::Linear, f64::NAN),
    ];
    for &(values, q, interpolation, expected) in cases {
        let data = Column::f64(values.to_vec());
        let mut budget = MemoryBudget::host_default();
        let Scalar::F64(scalar) = data.reduce(
            Reduction::Quantile { q, interpolation }, None, ReductionOptions::default(), &mut budget,
        ).unwrap() else { panic!("quantile should produce a valid float"); };
        let result = crate::window::quantile(
            &data, values.len(), values.len(), q, interpolation, ReductionOptions::default(), &mut budget,
        ).unwrap();
        assert!(result.is_valid(values.len() - 1));
        let expected_bits = expected.to_bits();
        let check = |actual: f64| {
            if expected.is_nan() { assert!(actual.is_nan()); }
            else { assert_eq!(actual.to_bits(), expected_bits); }
        };
        check(scalar);
        check(result.get_f64(values.len() - 1));
        if interpolation == Q::Linear {
            let mut sorted = values.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            check(volas_numeric::moments::sorted_quantile(&sorted, q));
        }
    }
}
