use volas_compute::window::{self as w, WindowError as E};

#[test]
fn ewm_rejects_alpha_outside_its_domain() {
    for a in [0., -1., 2., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for data in [&[][..], &[1., 3.][..]] {
            assert_eq!(w::ewm_mean(data, a, false, false, 0), Err(E::Alpha));
            assert_eq!(w::ewm_sum(data, a, false, 0), Err(E::Alpha));
            assert_eq!(w::ewm_var(data, a, true, true, false, 0), Err(E::Alpha));
            assert_eq!(w::ewm_cov(data, data, a, true, true, false, 0), Err(E::Alpha));
            assert_eq!(w::ewm_corr(data, data, a, true, true, 0), Err(E::Alpha));
        }
    }
    assert_eq!(w::ewm_mean(&[1., 3.], 1., false, false, 0).unwrap(), [1., 3.]);
}

#[test]
fn quantile_rejects_infinite_q_without_panicking() {
    for q in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1., 2.] {
        for data in [&[][..], &[1., 3.][..]] {
            assert_eq!(w::quantile(data, 2, 1, q, "linear"), Err(E::Quantile));
        }
    }
}

#[test]
fn quantile_rejects_unknown_interpolation() {
    assert_eq!(w::quantile(&[1., 3.], 2, 1, 0.5, "bogus"), Err(E::Interpolation("bogus".into())));
    assert_eq!(w::quantile(&[], 2, 1, 0.5, "bogus"), Err(E::Interpolation("bogus".into())));
    for mode in ["linear", "lower", "higher", "nearest", "midpoint"] {
        assert_eq!(w::quantile(&[1., 3.], 2, 1, 0., mode).unwrap(), [1., 1.]);
    }
}

#[test]
fn every_rolling_entry_rejects_zero_and_impossible_min_periods() {
    for (p, min, err) in [(0, 0, E::Window), (1, 2, E::MinPeriods)] {
        for data in [&[][..], &[1., 3.][..]] {
            for result in [w::count(data, p, min, true), w::sum(data, p, min), w::mean(data, p, min),
                w::min(data, p, min), w::max(data, p, min), w::median(data, p, min),
                w::var(data, p, min, 1), w::std(data, p, min, 1), w::sem(data, p, min, 1),
                w::dev(data, p, min), w::mode(data, p, min), w::skew(data, p, min),
                w::kurt(data, p, min), w::nunique(data, p, min), w::quantile(data, p, min, 0.5, "linear"),
                w::rank(data, p, min, "average", true, false),
                w::rank_padded(data, p, min, "average", true, false, data.len()),
                w::cov(data, data, p, min, 1), w::corr(data, data, p, min)] {
                assert_eq!(result, Err(err.clone()));
            }
            assert_eq!(w::edge_positions(&[], p, min, false), Err(err.clone()));
        }
    }
}

#[test]
fn pairwise_entries_reject_unequal_lengths() {
    for (x,y) in [(&[1.][..], &[][..]), (&[][..], &[1.][..])] {
        assert_eq!(w::cov(x,y,2,1,1), Err(E::Shape));
        assert_eq!(w::corr(x,y,2,1), Err(E::Shape));
        assert_eq!(w::ewm_cov(x,y,0.5,true,false,false,1), Err(E::Shape));
        assert_eq!(w::ewm_corr(x,y,0.5,true,false,1), Err(E::Shape));
    }
}

#[test]
fn rank_rejects_unknown_methods_and_invalid_padding() {
    assert_eq!(w::rank(&[],2,1,"bogus",true,false), Err(E::Rank("bogus".into())));
    assert_eq!(w::rank_padded(&[1.],2,1,"min",true,false,0), Err(E::Padding));
    assert_eq!(w::rank_padded(&[],2,1,"max",true,false,1), Err(E::Padding));
    assert!(w::rank_padded(&[],2,1,"average",true,false,0).unwrap().is_empty());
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
    assert_eq!(w::min(&[4.,3.,2.,1.], usize::MAX - 1, 1).unwrap(), [4.,3.,2.,1.]);
    assert_eq!(w::max(&[1.,2.,3.,4.], usize::MAX - 1, 1).unwrap(), [1.,2.,3.,4.]);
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
