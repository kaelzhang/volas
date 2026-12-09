use volas_compute::window::{self as w, WindowError as E, WindowMetric, WindowRequest};
use volas_core::{Clock, Column, DType, MemoryBudget, NanPolicy, ReductionOptions, VolasError};

fn assert_error<T: std::fmt::Debug>(result: Result<T, VolasError>, expected: E) {
    let error = result.unwrap_err();
    assert!(matches!(error, VolasError::Value(ref message) if *message == expected.to_string()), "{error}");
}

#[test]
fn ewm_rejects_alpha_outside_its_domain() {
    let mut budget = MemoryBudget::host_default();
    for a in [0., -1., 2., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            assert_error(w::ewm_mean(&data, a, false, Clock::Positions, 0, NanPolicy::Propagate, &mut budget), E::Alpha);
            assert_error(w::ewm_sum(&data, a, Clock::Positions, 0, NanPolicy::Propagate, &mut budget), E::Alpha);
            assert_error(w::ewm_var(&data, a, true, Clock::Observations, false, 0, NanPolicy::Propagate, &mut budget), E::Alpha);
            assert_error(w::ewm_cov(&data, &data, a, true, Clock::Observations, false, 0, NanPolicy::Propagate, &mut budget), E::Alpha);
            assert_error(w::ewm_corr(&data, &data, a, true, Clock::Observations, 0, NanPolicy::Propagate, &mut budget), E::Alpha);
        }
    }
    let data = Column::f64(vec![1., 3.]);
    let out = w::ewm_mean(&data, 1., false, Clock::Positions, 0, NanPolicy::Propagate, &mut budget).unwrap();
    assert_eq!(out.as_f64().unwrap(), [1., 3.]);
}

#[test]
fn quantile_rejects_infinite_q_without_panicking() {
    let mut budget = MemoryBudget::host_default();
    for q in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1., 2.] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            assert_error(w::quantile(&data, 2, 1, q, "linear", ReductionOptions::default(), &mut budget), E::Quantile);
        }
    }
}

#[test]
fn quantile_rejects_unknown_interpolation() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    for data in [Column::f64(vec![1., 3.]), Column::f64(vec![])] {
        assert_error(w::quantile(&data, 2, 1, 0.5, "bogus", options, &mut budget), E::Interpolation("bogus".into()));
    }
    for mode in ["linear", "lower", "higher", "nearest", "midpoint"] {
        let data = Column::f64(vec![1., 3.]);
        assert_eq!(w::quantile(&data, 2, 1, 0., mode, options, &mut budget).unwrap().as_f64().unwrap(), [1., 1.]);
    }
}

#[test]
fn every_rolling_entry_rejects_zero_and_impossible_min_periods() {
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::host_default();
    for (p, min, err) in [(0, 0, E::Window), (1, 2, E::MinPeriods)] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            for result in [w::count(&data, p, min, true, &mut budget), w::sum(&data, p, min, options, &mut budget),
                w::mean(&data, p, min, options, &mut budget), w::min(&data, p, min, options, &mut budget),
                w::max(&data, p, min, options, &mut budget), w::median(&data, p, min, options, &mut budget),
                w::var(&data, p, min, 1, options, &mut budget), w::std(&data, p, min, 1, options, &mut budget),
                w::sem(&data, p, min, 1, options, &mut budget), w::dev(&data, p, min, options, &mut budget),
                w::mode(&data, p, min, options, &mut budget), w::skew(&data, p, min, options, &mut budget),
                w::kurt(&data, p, min, options, &mut budget), w::nunique(&data, p, min, options, &mut budget),
                w::quantile(&data, p, min, 0.5, "linear", options, &mut budget),
                w::rank(&data, p, min, "average", true, false, options, &mut budget),
                WindowRequest::Trailing { window: p, min_periods: min, center: true,
                    metric: WindowMetric::Rank { method: "average", ascending: true, pct: false }, options }
                    .run(&data, None, &mut budget),
                w::cov(&data, &data, p, min, 1, options, &mut budget), w::corr(&data, &data, p, min, options, &mut budget)] {
                assert_error(result, err.clone());
            }
            assert_eq!(w::edge_positions(&[], p, min, false), Err(err.clone()));
        }
    }
}

#[test]
fn pairwise_entries_reject_unequal_lengths() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let full = Column::f64(vec![1.]);
    let empty = Column::f64(vec![]);
    for (x,y) in [(&full, &empty), (&empty, &full)] {
        assert_error(w::cov(x, y, 2, 1, 1, options, &mut budget), E::Shape);
        assert_error(w::corr(x, y, 2, 1, options, &mut budget), E::Shape);
        assert_error(w::ewm_cov(x, y, 0.5, true, Clock::Positions, false, 1, NanPolicy::Propagate, &mut budget), E::Shape);
        assert_error(w::ewm_corr(x, y, 0.5, true, Clock::Positions, 1, NanPolicy::Propagate, &mut budget), E::Shape);
    }
}

#[test]
fn rank_rejects_unknown_methods_and_overflowing_centered_padding() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let empty = Column::f64(vec![]);
    assert_error(w::rank(&empty, 2, 1, "bogus", true, false, options, &mut budget), E::Rank("bogus".into()));
    for method in ["min", "max"] {
        let request = WindowRequest::Trailing { window: 3, min_periods: 1, center: true,
            metric: WindowMetric::Rank { method, ascending: true, pct: false }, options };
        assert_error(request.peak_bytes_for_extent(usize::MAX, DType::F64, None), E::Padding);
    }
    let request = WindowRequest::Trailing { window: 2, min_periods: 1, center: true,
        metric: WindowMetric::Rank { method: "average", ascending: true, pct: false }, options };
    assert!(request.run(&empty, None, &mut budget).unwrap().is_empty());
}

#[test]
fn errors_are_typed_and_display_the_public_contract() {
    for err in [E::Window, E::MinPeriods, E::Alpha, E::Quantile, E::Interpolation("x".into()), E::Rank("x".into()), E::Shape, E::Padding] {
        let typed: &dyn std::error::Error = &err;
        assert!(!typed.to_string().is_empty());
    }
}

#[test]
fn a_large_valid_window_does_not_overflow_its_deque_position() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let x = Column::f64(vec![4.,3.,2.,1.]);
    let y = Column::f64(vec![1.,2.,3.,4.]);
    assert_eq!(w::min(&x, usize::MAX - 1, 1, options, &mut budget).unwrap().as_f64().unwrap(), [4.,3.,2.,1.]);
    assert_eq!(w::max(&y, usize::MAX - 1, 1, options, &mut budget).unwrap().as_f64().unwrap(), [1.,2.,3.,4.]);
}

#[test]
fn zero_period_resumes_decline_before_writing() {
    use volas_compute::raw::indicators as ind;
    let data = [1., 2., 3., 4.];
    let mut rejected = Vec::new();
    let mut out = vec![42.0];
    for (name, result) in [
        ("rsi", ind::rsi_resume(&data, 0, 3, &[1., 1., 0.], &mut out)),
        ("cmo", ind::cmo_resume(&data, 0, 3, &[1., 1., 0.], &mut out)),
        ("stochrsi", ind::stochrsi_resume(&data, 0, 1, false, 1, 0, 3, &[1., 1., 0.], &mut out)),
        ("kcw EMA", ind::kcw_resume(&data, &data, &data, 0, 2, 2., 3, &[1., 0., 1., 0.], &mut out)),
        ("keltner ATR", ind::keltner_band_resume(&data, &data, &data, 2, 0, 2., false, 3, &[1.0, 1.0, 0.0], &mut out)),
    ] {
        if result.is_some() { rejected.push(name); }
    }
    if out != [42.0] { rejected.push("batch output mutated"); }
    macro_rules! decline {
        ($fun:ident($($args:expr),*); $width:expr) => {{
            let mut next = [42.0; $width];
            if ind::$fun($($args,)* &[0.; $width], &mut next).is_some() || next != [42.0; $width] {
                rejected.push(stringify!($fun($($args),*)));
            }
        }};
    }
    decline!(rsi_resume_one(&data, 0, 3); 3);
    decline!(cmo_resume_one(&data, 0, 3); 3);
    decline!(kcw_resume_one(&data, &data, &data, 0, 2, 2., 3); 4);
    decline!(keltner_band_resume_one(&data, &data, &data, 2, 0, 2., true, 3); 2);
    decline!(ema_resume_one(&data, 0, 3); volas_compute::raw::indicators::SmoothingCodec::WORDS);
    decline!(smma_resume_one(&data, 0, 3); volas_compute::raw::indicators::SmoothingCodec::WORDS);
    decline!(dema_resume_one(&data, 0, 3); 2);
    decline!(tema_resume_one(&data, 0, 3); 3);
    decline!(t3_resume_one(&data, 0, 0.7, 3); 6);
    decline!(trix_resume_one(&data, 0, 3); 4);
    decline!(macd_resume_one(&data, 0, 2, 3); 2);
    decline!(macd_resume_one(&data, 2, 0, 3); 2);
    decline!(macd_signal_resume_one(&data, 0, 2, 1, true, 3); 4);
    decline!(macd_signal_resume_one(&data, 2, 0, 1, true, 3); 4);
    decline!(macd_signal_resume_one(&data, 2, 2, 0, true, 3); 4);
    decline!(efi_resume_one(&data, &data, 0, 3); 3);
    decline!(tsi_resume_one(&data, 0, 2, 3); 6);
    decline!(tsi_resume_one(&data, 2, 0, 3); 6);
    let mut coppock_next = [42.0; 6];
    assert!(ind::coppock_step_in(&data, 0, 2, 1, 0, &[0.0; 6], &mut coppock_next, None, 0).unwrap().is_none());
    assert_eq!(coppock_next, [42.0; 6]);
    for (name, result) in [
        ("kdj RSV", ind::kdj_final_state(&data, &data, &data, 0, 2, 2, 50., true)),
        ("kdj K", ind::kdj_final_state(&data, &data, &data, 2, 0, 2, 50., true)),
        ("kdj D", ind::kdj_final_state(&data, &data, &data, 2, 2, 0, 50., true)),
        ("crsi rank", ind::crsi_final_state(&data, 1, 1, 0)),
    ] {
        if result.is_some() { rejected.push(name); }
    }
    assert!(rejected.is_empty(), "invalid zero-period cases: {rejected:?}");
}

#[test]
fn zero_period_stages_decline_before_reading() {
    use volas_compute::raw::indicators::MaStage;
    for stage in (0..=8).filter_map(|ty| MaStage::new(0, ty)).chain([MaStage::ema(0)]) {
        assert!(stage.initial(4, 0).is_none());
        let state = vec![0.; stage.state_len()];
        let mut next = vec![42.; state.len()];
        assert!(stage.step(0, |_| 1., &state, &mut next).is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
        let (own, tail) = state.split_at(state.len() - stage.carried_inputs());
        assert!(stage.step_over(own, tail, &mut next[..own.len()]).is_none(), "{stage:?}");
        assert!(next.iter().all(|&x| x == 42.));
    }
}

#[test]
fn ema_stage_declines_when_the_carried_seed_is_missing_a_value() {
    use volas_compute::raw::indicators::MaStage;

    let stage = MaStage::ema(2);
    let initial = stage.initial(2, 0).unwrap();
    let mut state = initial.clone();
    assert!(stage.step(0, |_| 2., &initial, &mut state).unwrap().is_nan());
    let mut next = initial;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next), Some(3.));

    *state.last_mut().unwrap() = f64::NAN;
    assert_eq!(stage.step(1, |_| 4., &state, &mut next), None);
}

#[test]
fn period_bank_declines_a_range_starting_at_zero() {
    use volas_compute::raw::indicators::MaStage;
    assert!(MaStage::ema(usize::MAX).advance_periods(0, &[], None, &mut []).is_none());
}

#[test]
fn trima_reach_does_not_overflow() {
    use volas_compute::raw::indicators::MaStage;
    assert_eq!(MaStage::new(usize::MAX, 5).unwrap().reach(), usize::MAX);
}

#[test]
fn chained_stage_declines_an_unrepresentable_state_length() {
    use volas_compute::raw::indicators::MaStage;
    assert!(MaStage::new(usize::MAX, 0).unwrap().step_chained(0, 1., &[], &mut []).is_none());
}
