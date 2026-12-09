//! The public kernels at inputs outside their domain — a zero period, limits out of
//! order, a state of another shape, inputs of unequal length: a column of missing
//! values or a declined step, never a panic or an invented value.

use volas_compute::raw::indicators as ind;
use volas_compute::raw::kernels;

fn bars(n: usize) -> [Vec<f64>; 4] {
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let close: Vec<f64> = (0..n).map(|i| wave(i, 0)).collect();
    let high = close.iter().map(|c| c + 2.0).collect();
    let low = close.iter().map(|c| c - 2.0).collect();
    let volume = (0..n).map(|i| 500.0 + wave(i, 1)).collect();
    [high, low, close, volume]
}

fn all_missing(values: &[f64], rows: usize) -> bool {
    values.len() == rows && values.iter().all(|x| x.is_nan())
}

#[test]
fn a_zero_period_is_a_column_of_missing_values() {
    let [h, l, c, v] = bars(40);
    for direction in [false, true] {
        assert!(all_missing(&ind::supertrend(&h, &l, &c, 0, 3.0, direction), 40), "supertrend");
    }
    for (fast, slow) in [(0, 10), (3, 0), (0, 0)] {
        assert!(all_missing(&ind::adosc(&h, &l, &c, &v, fast, slow), 40), "adosc:{fast},{slow}");
    }
    assert!(all_missing(&kernels::ewma_with_init(&c, 0, 50.0), 40), "ewma_with_init");
    for (k, d, signal) in [(5, 0, None), (0, 3, None), (5, 3, Some(0)), (0, 0, Some(0))] {
        assert!(all_missing(&ind::stoch_momentum_pass(&h, &l, &c, k, d, signal, &mut ()), 40), "stoch_momentum:{k},{d},{signal:?}");
    }
    assert!(all_missing(&ind::stoch_momentum(&h, &l, &c, 5, 0), 40));
    assert!(all_missing(&ind::stoch_momentum_signal(&h, &l, &c, 5, 3, 0), 40));
}

#[test]
fn mavp_limits_out_of_order_select_no_period() {
    assert_eq!(ind::mavp_period(5.0, 10, 2), None);
    assert_eq!(ind::mavp_period(5.0, 2, 10), Some(5));
    assert_eq!(ind::mavp_period(50.0, 2, 10), Some(10));
    assert_eq!(ind::mavp_period(f64::NAN, 2, 10), None);
    // limits past the int64 range clamp like any other
    assert_eq!(ind::mavp_period(5.0, 1, usize::MAX), Some(5));
    assert_eq!(ind::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
}

#[test]
fn a_step_declines_a_state_of_another_shape_at_every_row() {
    let [h, l, c, v] = bars(40);
    for row in [0, 1, 20] {
        for len in [0, 1, 3, 40] {
            let state = vec![0.0; len];
            let mut right = ind::mfi_state(&h[..1], &l[..1], &c[..1], &v[..1], 5, 0).unwrap();
            if len != right.len() {
                assert_eq!(ind::mfi_step(&h, &l, &c, &v, 5, row, &state, &mut right), None, "mfi row {row} state {len}");
            }
            let mut right = ind::beta_state(&c[..1], &h[..1], 5, 0).unwrap();
            if len != right.len() {
                assert_eq!(ind::beta_step(&c, &h, 5, row, &state, &mut right), None, "beta row {row} state {len}");
            }
        }
    }
}

#[test]
fn inputs_of_unequal_length_are_rejected_before_observation() {
    use volas_compute::indicators;
    use volas_core::{Column, IndicatorOptions, MemoryBudget, Validity, VolasError};
    let long = Column::f64_with(vec![1.0, f64::NAN, 3.0, 4.0],
        Validity::from_valid_iter(4, [true, false, true, true]).unwrap()).unwrap();
    let short = Column::f64(vec![1.0, 2.0]);
    for [x, y] in [[&long, &short], [&short, &long]] {
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(indicators::obv(x, y, IndicatorOptions::default(), &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.committed(), 0);
    }

    let aligned = Column::f64_with(vec![1.0, 2.0], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap();
    for [x, y] in [[&aligned, &short], [&short, &aligned]] {
        let output = indicators::obv(x, y, IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!((0..2).filter(|&i| output.is_valid(i)).count(), 1);
        assert_eq!(output.get_f64(0), 1.0);
    }
}

#[test]
fn a_hilbert_resume_declines_a_state_outside_the_cycle_range() {
    let price: Vec<f64> = (0..200).map(|i| 100.0 + 9.0 * (i as f64 * 0.3).sin() + (i % 5) as f64).collect();
    let state = ind::ht_dcphase_state(&price[..150]).unwrap();
    let mut out = Vec::new();
    assert!(ind::ht_dcphase_resume(&price, 150, &state, &mut out).is_some());
    // the two cycle-period words, past the 50 bars the transform ever measures
    // (the core state's words 45 and 46: the period and its smoothing)
    assert!((6.0..=50.0).contains(&state[45]) && (6.0..=50.0).contains(&state[46]), "{:?}", &state[45..47]);
    for bad in [51.0, 1e6, f64::INFINITY, f64::NEG_INFINITY, -100.0, 0.0] {
        for word in [45, 46] {
            let mut broken = state.clone();
            broken[word] = bad;
            let mut out = Vec::new();
            assert!(ind::ht_dcphase_resume(&price, 150, &broken, &mut out).is_none(), "word {word} = {bad}");
            assert!(ind::ht_sine_resume(&price, false, 150, &broken, &mut Vec::new()).is_none());
            assert!(ind::ht_trendline_resume(&price, 150, &broken, &mut Vec::new()).is_none());
            assert!(ind::ht_dcperiod_resume(&price, 150, &broken, &mut Vec::new()).is_none());
        }
    }
    // A NaN cycle period is admitted by raw IEEE resume (which clamps/casts NaN to 0)
    // and refused by complete-input resume (`volas_compute::indicators`).
    for word in [45, 46] {
        let mut nan_period = state.clone();
        nan_period[word] = f64::NAN;
        assert!(ind::ht_dcphase_resume(&price, 150, &nan_period, &mut Vec::new()).is_some(), "raw word {word} = NaN");
        for line in [ind::HilbertLine::DcPhase, ind::HilbertLine::Sine,
            ind::HilbertLine::TrendLine, ind::HilbertLine::DcPeriod] {
            let codec = volas_compute::IndicatorCodec::new(
                volas_compute::IndicatorKernel::Hilbert { line, second: false }, volas_core::IndicatorOptions::default(),
            ).unwrap();
            assert!(codec.inspect_words(nan_period.len(), |i| nan_period[i]).is_err(), "word {word}");
        }
    }
}

/// A resume that reads its state by position takes it as words a caller hands back: at
/// the published entries ([`volas_compute::indicators`]) words of any other length are
/// declined with the output untouched, and words of the kernel's own length resume.
#[test]
fn a_resume_declines_a_state_of_another_length() {
    use volas_compute::raw::indicators as pubd;
    type Resume<'a> = Box<dyn Fn(&[f64], &mut Vec<f64>) -> Option<Vec<f64>> + 'a>;
    let [h, l, c, v] = bars(60);
    let (h, l, c, v) = (&h[..], &l[..], &c[..], &v[..]);
    let from = 40;
    let entries: Vec<(&str, usize, Resume)> = vec![
        ("ad", 3, Box::new(|s, o| pubd::ad_resume(h, l, c, v, from, s.try_into().ok()?, o))),
        ("adosc", 5, Box::new(|s, o| pubd::adosc_resume(h, l, c, v, 3, 10, from, s, o))),
        ("asi", 4, Box::new(|s, o| pubd::asi_resume(c, h, l, c, 3.0, from, s.try_into().ok()?, o))),
        ("dema", 2, Box::new(|s, o| pubd::dema_resume(c, 5, from, s.try_into().ok()?, o))),
        ("efi", 4, Box::new(|s, o| pubd::efi_resume(c, v, 5, from, s.try_into().ok()?, o))),
        ("ema", pubd::SmoothingCodec::WORDS, Box::new(|s, o| pubd::ema_resume(c, 5, from, s, o))),
        ("macd", 2, Box::new(|s, o| pubd::macd_resume(c, 3, 6, from, s.try_into().ok()?, o))),
        ("macd_signal", 5, Box::new(|s, o| pubd::macd_signal_resume(c, 3, 6, 4, true, from, s.try_into().ok()?, o))),
        ("nvi", 5, Box::new(|s, o| pubd::nvi_resume(c, v, from, s.try_into().ok()?, o))),
        ("obv", 4, Box::new(|s, o| pubd::obv_resume(c, v, from, s.try_into().ok()?, o))),
        ("pvi", 5, Box::new(|s, o| pubd::pvi_resume(c, v, from, s.try_into().ok()?, o))),
        ("pvt", 4, Box::new(|s, o| pubd::pvt_resume(c, v, from, s.try_into().ok()?, o))),
        ("smma", pubd::SmoothingCodec::WORDS, Box::new(|s, o| pubd::smma_resume(c, 5, from, s, o))),
        ("t3", 6, Box::new(|s, o| pubd::t3_resume(c, 5, 0.7, from, s.try_into().ok()?, o))),
        ("tema", 3, Box::new(|s, o| pubd::tema_resume(c, 5, from, s.try_into().ok()?, o))),
        ("trix", 5, Box::new(|s, o| pubd::trix_resume(c, 5, from, s.try_into().ok()?, o))),
        ("tsi", 7, Box::new(|s, o| pubd::tsi_resume(c, 6, 3, from, s.try_into().ok()?, o))),
        ("wad", 4, Box::new(|s, o| pubd::wad_resume(h, l, c, from, s.try_into().ok()?, o))),
        ("plus_dm", 3, Box::new(|s, o| pubd::plus_dm_resume(h, l, 5, from, s, o))),
        ("minus_dm", 3, Box::new(|s, o| pubd::minus_dm_resume(h, l, 5, from, s, o))),
        ("plus_di", 5, Box::new(|s, o| pubd::plus_di_resume(h, l, c, 5, from, s, o))),
        ("minus_di", 5, Box::new(|s, o| pubd::minus_di_resume(h, l, c, 5, from, s, o))),
        ("dx", 6, Box::new(|s, o| pubd::dx_resume(h, l, c, 5, from, s, o))),
        ("adx", 6, Box::new(|s, o| pubd::adx_resume(h, l, c, 5, from, s, o))),
        ("adxr", 10, Box::new(|s, o| pubd::adxr_resume(h, l, c, 5, from, s, o))),
        ("sar", 6, Box::new(|s, o| pubd::sar_resume(h, l, 0.02, 0.2, from, s, o))),
        ("sarext", 7, Box::new(|s, o| pubd::sarext_resume(h, l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, s, o))),
        ("supertrend", 7, Box::new(|s, o| pubd::supertrend_resume(h, l, c, 5, 3.0, false, from, s, o))),
    ];
    // a state of the kernel's own length is still declined where a resume has no prior bar
    let mut out = Vec::new();
    assert!(pubd::plus_dm_resume(h, l, 5, 0, &[1.0, 0.0, 0.0], &mut out).is_none() && out.is_empty());
    assert!(pubd::minus_dm_resume(h, l, 5, 0, &[1.0, 0.0, 0.0], &mut out).is_none() && out.is_empty());
    for (name, own, resume) in &entries {
        for len in 0..=11 {
            let mut out = vec![7.0];
            let mut state = vec![1.0; len];
            if len == *own {
                match *name {
                    "ema" | "smma" | "efi" => {
                        let activity = pubd::SmoothingCodec::ema(5).capture(&[1.0; 5]).unwrap();
                        let mut words = Vec::new();
                        activity.snapshot_into(&mut words);
                        state[..words.len()].copy_from_slice(&words);
                    }
                    "trix" => state[3..5].fill(0.0),
                    "nvi" | "pvi" => state[1..3].fill(0.0),
                    "asi" => state[1] = 0.0,
                    "ad" | "obv" | "pvt" | "wad" | "plus_dm" | "minus_dm" => state[1..3].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode()),
                    "adosc" | "macd_signal" | "plus_di" | "minus_di" | "dx" | "adx" | "adxr" => state[3..5].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode()),
                    "tsi" => state[4..6].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode()),
                    "supertrend" => state[5..7].fill(0.0),
                    _ => {}
                }
            }
            let next = resume(&state, &mut out);
            if len == *own {
                assert_eq!((next.map(|s| s.len()), out.len()), (Some(*own), 1 + 60 - from), "{name}: its own {own} words");
            } else {
                assert_eq!((next, &out[..]), (None, &[7.0][..]), "{name}: {len} words");
            }
        }
    }
    // the raw kernels of the always-resuming lines take their state as the array it is
    let mut out = Vec::new();
    let state = ind::ema_final_state(&c[..from], 5).unwrap();
    assert_eq!(
        ind::ema_resume(c, 5, from, &state, &mut out).unwrap().len(),
        ind::SmoothingCodec::WORDS,
    );
    assert_eq!(ind::t3_resume(c, 5, 0.7, from, &[1.0; 6], &mut out).unwrap().len(), 6);
}

/// A carried count is a whole number of rows; a state naming any other is declined at
/// the step that receives it, before a counter is advanced from it.
#[test]
fn a_step_declines_a_count_that_is_not_one() {
    let [h, l, c, v] = bars(40);
    let row = 20;
    let hostile = [-1.0, 0.5, f64::NAN, f64::INFINITY, 1.8446744073709552e19, 9007199254740994.0];
    let own = ind::var_state(&c[..row], 5, 0).unwrap();
    let mut next = own.clone();
    assert!(ind::var_step(&c, 5, None, row, &own, &mut next).is_some());
    for bad in hostile {
        for word in [4, 5] {
            let mut state = own.clone();
            state[word] = bad;
            assert!(ind::var_step(&c, 5, None, row, &state, &mut next).is_none(), "var: word {word} = {bad}");
        }
        let mut state = ind::linreg_state(&c[..row], 5, 0).unwrap();
        for word in [4, 5, 6] {
            let kept = std::mem::replace(&mut state[word], bad);
            let mut next = state.clone();
            assert!(ind::linreg_step(&c, 5, ind::LinregLine::Slope, row, &state, &mut next).is_none(), "linreg: word {word} = {bad}");
            state[word] = kept;
        }
        let mut state = ind::cog_state(&c[..row], 5, 0).unwrap();
        for word in [4, 5] {
            let kept = std::mem::replace(&mut state[word], bad);
            let mut next = state.clone();
            assert!(ind::cog_step(&c, 5, row, &state, &mut next).is_none(), "cog: word {word} = {bad}");
            state[word] = kept;
        }
        for matype in [0, 2] {
            let mut state = ind::ma_state(&c[..row], 5, matype, 0).unwrap();
            let last = state.len() - 1;
            for word in [last - 1, last] {
                let kept = std::mem::replace(&mut state[word], bad);
                let mut next = state.clone();
                assert!(ind::ma_step(&c, 5, matype, row, &state, &mut next).is_none(), "ma {matype}: word {word} = {bad}");
                state[word] = kept;
            }
        }
    }
    // a state counting no missing row against one that leaves its window is not that
    // window's state: declined, never counted below zero. `gap` loses the row a kernel
    // that drops before it reads retires at `row`; `late` the row one that reads first does.
    let (mut gap, mut late) = (c.clone(), c.clone());
    gap[row - 5] = f64::NAN;
    late[row - 4] = f64::NAN;
    let clean = |state: Option<Vec<f64>>| state.unwrap();
    let (mut n2, mut n5, mut n7) = (vec![0.0; 6], vec![0.0; 12], vec![0.0; 7]);
    assert!(ind::var_step(&late, 5, None, row, &clean(ind::var_state(&c[..row], 5, 0)), &mut n2).is_none());
    assert!(ind::var_step(&late, 5, None, row, &clean(ind::var_state(&late[..row], 5, 0)), &mut n2).is_some());
    assert!(ind::correl_step(&gap, &h, 5, row, &clean(ind::correl_state(&c[..row], &h[..row], 5, 0)), &mut n5).is_none());
    assert!(ind::correl_step(&gap, &h, 5, row, &clean(ind::correl_state(&gap[..row], &h[..row], 5, 0)), &mut n5).is_some());
    assert!(ind::linreg_step(&gap, 5, ind::LinregLine::Slope, row, &clean(ind::linreg_state(&c[..row], 5, 0)), &mut n7).is_none());
    assert!(ind::cog_step(&gap, 5, row, &clean(ind::cog_state(&c[..row], 5, 0)), &mut n7).is_none());
    assert!(ind::cog_step(&gap, 5, row, &clean(ind::cog_state(&gap[..row], 5, 0)), &mut n7).is_some());
    for matype in [0, 2] {
        let state = clean(ind::ma_state(&c[..row], 5, matype, 0));
        let mut next = state.clone();
        assert!(ind::ma_step(&gap, 5, matype, row, &state, &mut next).is_none(), "ma {matype}");
    }
    let state = clean(ind::boll_band_state(&c[..row], 5, 0));
    assert!(ind::boll_band_step(&gap, 5, 2.0, ind::BollLine::Upper, row, &state, &mut n2).is_none());
    let state = clean(ind::cci_state(&h[..row], &l[..row], &c[..row], 5, 0).unwrap());
    let mut next = state.clone();
    assert!(ind::cci_step_in(&h, &l, &late, 5, row, &state, &mut next, None, 0).unwrap().is_none());
    let _ = v;
}

#[test]
fn keltner_resumes_decline_invalid_extents() {
    let data = [1.0, 2.0, 3.0];
    let state = [1.0, 1.0];
    let width_state = [1.0, 0.0, 1.0, 0.0];
    for (h, l, c, from) in [(&data[..], &data[..], &data[..], 4), (&data[..], &data[..1], &data[..2], 2)] {
        let mut out = vec![42.0];
        assert!(ind::keltner_band_resume(c, h, l, 2, 2, 2.0, true, from, &state, &mut out).is_none());
        assert!(ind::kcw_resume(c, h, l, 2, 2, 2.0, from, &width_state, &mut out).is_none());
        assert_eq!(out, [42.0]);
        let mut next = [42.0; 4];
        assert!(ind::kcw_resume_one(c, h, l, 2, 2, 2.0, from, &width_state, &mut next).is_none());
        assert_eq!(next, [42.0; 4]);
    }
}

#[test]
fn sar_resume_reads_only_the_tail_after_the_validated_state() {
    let data = [1.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
    let mut out = vec![42.0];
    let state = [1.0; 6];
    let unchanged = ind::sar_resume(&data[..4], &data[..4], 0.02, 0.2, 4, &state, &mut out).unwrap();
    assert_eq!(unchanged, state);
    assert_eq!(out, [42.0]);
    let next = ind::sar_resume(&data, &data, 0.02, 0.2, 4, &state, &mut out).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0], 42.0);
    assert_eq!(out[1], 1.0);
    assert_eq!(next.len(), state.len());
}

#[test]
fn adxr_declines_past_the_end() {
    let data = [1., 2., 3., 4., 5., 6.];
    let mut out = vec![42.0];
    assert!(ind::adxr_resume(&data, &data, &data, 2, 7, &[1.; 6], &mut out).is_none());
    assert_eq!(out, [42.0]);
}

#[test]
fn index_resume_declines_an_overflowing_last_position() {
    let data = [1., 2., 3.];
    let mut out = vec![42.0];
    assert!(ind::maxindex_resume(&data, 1, 1, usize::MAX - 1, &[0., 1.], &mut out).is_none());
    assert!(ind::minindex_resume(&data, 1, 1, usize::MAX - 1, &[0., 1.], &mut out).is_none());
    assert_eq!(out, [42.0]);
}

#[test]
fn extrema_capture_declines_an_overflowing_last_position() {
    let data = [1.0; 3];
    let mut accepted = Vec::new();
    for (name, capture) in [("maxindex", ind::maxindex_final_state as fn(&[f64], usize, usize) -> Option<Vec<f64>>),
        ("minindex", ind::minindex_final_state)] {
        let result = std::panic::catch_unwind(|| capture(&data, 1, usize::MAX - 1));
        if !matches!(result, Ok(None)) {
            accepted.push(name);
        }
    }
    assert!(accepted.is_empty(), "overflowing capture panicked or returned state: {accepted:?}");
}

#[test]
fn atr_and_smi_capture_decline_unequal_slices() {
    let data = [1., 2., 3., 4.];
    let short = [1.];
    let cases = [
        ("atr", std::panic::catch_unwind(|| ind::atr_final_state(&data, &short, &data, 2))),
        ("keltner", std::panic::catch_unwind(|| ind::keltner_band_final_state(&data, &data, &short, 2, 2))),
        ("smi", std::panic::catch_unwind(|| ind::stoch_momentum_final_state(&data, &short, &data, 2, 2, None))),
    ];
    let accepted: Vec<_> = cases.iter().filter(|(_, result)| !matches!(result, Ok(None))).map(|(name, _)| *name).collect();
    assert!(accepted.is_empty(), "unequal capture panicked or returned state: {accepted:?}");
}

#[test]
fn recursive_ppo_declines_extreme_positions_without_panicking() {
    use volas_compute::pass::States;

    for matype in [1, 3, 4, 6, 7, 8] {
        let ppo_id = ind::RecursivePpo::new(1, 2, matype).unwrap();
        let ppo_pair = ind::RecursivePpo::new(2, 3, matype).unwrap();

        // Batch pass at usize::MAX (finite near-decay input triggering wide_pass, and checkpointed batch):
        // must yield NaN without panicking and without publishing any checkpoint.
        let mut sink = States::with_marks(vec![1]);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_id.pass(&[1e-300], usize::MAX, false, &mut sink)
        }));
        let values = res.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX"));
        assert!(all_missing(&values, 1), "matype {matype}: {values:?}");
        assert!(sink.after.is_none() && sink.before.is_none() && sink.points.at(1).is_none(),
            "matype {matype}: published checkpoint at usize::MAX");

        let mut sink2 = States::with_marks(vec![1]);
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ppo_pair.pass(&[1.0, 2.0], usize::MAX - 1, false, &mut sink2)
        }));
        let values2 = res2.unwrap_or_else(|_| panic!("matype {matype}: pass panicked at usize::MAX - 1"));
        assert!(all_missing(&values2, 2), "matype {matype}: {values2:?}");
        assert!(sink2.after.is_none() && sink2.before.is_none() && sink2.points.at(1).is_none(),
            "matype {matype}: published checkpoint at usize::MAX - 1");

        // State capture at extreme positions must decline, for both finite and missing inputs.
        assert!(ppo_id.state(&[1e-300], usize::MAX).is_none(), "matype {matype}: state finite at usize::MAX");
        assert!(ppo_pair.state(&[f64::NAN; 20], usize::MAX - 19).is_none(), "matype {matype}: state missing at usize::MAX");

        // Step at usize::MAX must decline unconditionally (finite AND missing inputs), leaving next untouched.
        let seed: Vec<f64> = (0..40).map(|i| 10.0 + (i % 5) as f64).collect();
        for ppo in [ppo_id, ppo_pair] {
            let state = ppo.state(&seed, 0).unwrap();
            for input in [1.0, 1e-300, f64::NAN, f64::INFINITY] {
                let mut next = vec![42.0; state.len()];
                assert_eq!(ppo.step(input, usize::MAX, &state, &mut next), None,
                    "matype {matype}: step({input}, usize::MAX) should decline");
                assert_eq!(next, vec![42.0; state.len()],
                    "matype {matype}: step({input}, usize::MAX) mutated next");
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn mavp_period_keeps_unsigned_bounds() {
    let p = (i64::MAX as usize) + 1;
    assert_eq!(ind::mavp_period(1.0, p, p), Some(p));
    assert_eq!(ind::mavp_period(p as f64, 1, usize::MAX), Some(p));
    assert_eq!(ind::mavp_period(1e300, 1, usize::MAX), Some(usize::MAX));
    assert_eq!(ind::mavp_period(-5.0, 2, 10), Some(2));
    assert_eq!(ind::mavp_period(-5.0, p, usize::MAX), Some(p));
    assert_eq!(ind::mavp_period(7.9, 2, 10), Some(7));
    assert_eq!(ind::mavp_period(f64::NAN, 2, 10), None);
    assert_eq!(ind::mavp_period(f64::INFINITY, 2, 10), Some(10));
    assert_eq!(ind::mavp_period(f64::NEG_INFINITY, 2, 10), Some(2));
    assert_eq!(ind::mavp_period(5.0, p, p - 1), None);
}

fn bad_sarext_param_sets() -> Vec<(&'static str, [f64; 8])> {
    let ok = [0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2];
    let mut sets = vec![(
        "negative long accel with large offset",
        [-1e308, 1e308, -1e308, 0.0, -1e308, 0.02, 0.02, 0.2],
    )];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p = ok;
        p[0] = bad;
        sets.push(("non-finite start_value", p));
    }
    let labels = [
        "offset_on_reverse",
        "accel_init_long",
        "accel_long",
        "accel_max_long",
        "accel_init_short",
        "accel_short",
        "accel_max_short",
    ];
    for (idx, label) in labels.into_iter().enumerate() {
        for bad in [-0.02, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = ok;
            p[idx + 1] = bad;
            sets.push((label, p));
        }
    }
    sets
}

fn bad_sarext_resume_param_sets() -> Vec<(&'static str, [f64; 7])> {
    let ok = [0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2];
    let mut sets = vec![(
        "negative long accel with large offset",
        [1e308, -1e308, 0.0, -1e308, 0.02, 0.02, 0.2],
    )];
    let labels = [
        "offset_on_reverse",
        "accel_init_long",
        "accel_long",
        "accel_max_long",
        "accel_init_short",
        "accel_short",
        "accel_max_short",
    ];
    for (idx, label) in labels.into_iter().enumerate() {
        for bad in [-0.02, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = ok;
            p[idx] = bad;
            sets.push((label, p));
        }
    }
    sets
}

#[test]
fn sarext_raw_series_entries_decline_invalid_parameters_without_panicking() {
    use volas_compute::pass::States;

    let high = [1e308; 12];
    let low = [1e308; 12];
    for (label, p) in bad_sarext_param_sets() {
        assert!(
            all_missing(&ind::sarext(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]), high.len()),
            "raw::sarext accepted {label}: {p:?}"
        );
        for bounded in [false, true] {
            assert!(
                all_missing(
                    &ind::sarext_with(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], bounded),
                    high.len()
                ),
                "raw::sarext_with(bounded={bounded}) accepted {label}: {p:?}"
            );
            let mut sink = States::with_marks(vec![4]);
            let values = ind::sarext_pass_with(
                &high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], bounded, &mut sink,
            );
            assert!(all_missing(&values, high.len()), "raw::sarext_pass_with accepted {label}: {p:?}");
            assert!(
                sink.after.is_none() && sink.before.is_none() && sink.points.at(4).is_none(),
                "raw::sarext_pass_with published state for {label}: {p:?}"
            );
        }
    }
}

#[test]
fn sarext_raw_state_and_resume_entries_decline_invalid_parameters() {
    let high = [1e308; 12];
    let low = [1e308; 12];
    for (label, p) in bad_sarext_param_sets() {
        assert!(
            ind::sarext_final_state(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]).is_none(),
            "raw::sarext_final_state accepted {label}: {p:?}"
        );
        for bounded in [false, true] {
            assert!(
                ind::sarext_final_state_with(
                    &high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], bounded,
                )
                .is_none(),
                "raw::sarext_final_state_with(bounded={bounded}) accepted {label}: {p:?}"
            );
        }
    }

    // Valid admitted wide stop state after a single reversal bar with positive params.
    let valid = ind::sarext_final_state(&high[..2], &low[..2], -1e308, 1e308, 0.0, 0.0, 0.0, 0.02, 0.02, 0.2).unwrap();
    assert!(ind::sarext_state_admits(&valid));
    for (label, p) in bad_sarext_resume_param_sets() {
        for from in [2, high.len()] {
            let mut out = vec![42.0];
            assert!(
                ind::sarext_resume(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], from, &valid, &mut out)
                    .is_none(),
                "raw::sarext_resume(from={from}) accepted {label}: {p:?}"
            );
            assert_eq!(out, [42.0]);
            for bounded in [false, true] {
                let mut out_w = vec![42.0];
                assert!(
                    ind::sarext_resume_with(
                        &high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], from, &valid, &mut out_w, bounded,
                    )
                    .is_none(),
                    "raw::sarext_resume_with(from={from}, bounded={bounded}) accepted {label}: {p:?}"
                );
                assert_eq!(out_w, [42.0]);
            }
        }
        let mut next = [42.0; 7];
        assert!(
            ind::sarext_resume_one(&high, &low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], 2, &valid, &mut next)
                .is_none(),
            "raw::sarext_resume_one accepted {label}: {p:?}"
        );
        assert_eq!(next, [42.0; 7]);
    }
}

#[test]
fn sarext_complete_entries_decline_invalid_parameters() {
    use volas_compute::raw::indicators as pubd;

    let clean = [1e308; 12];
    let mut gapped = clean;
    gapped[2] = f64::NAN;
    let valid = pubd::sarext_final_state(&clean[..2], &clean[..2], -1e308, 1e308, 0.0, 0.0, 0.0, 0.02, 0.02, 0.2).unwrap();

    for (label, p) in bad_sarext_param_sets() {
        for low in [&clean[..], &gapped[..]] {
            assert!(
                all_missing(&pubd::sarext(&clean, low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]), clean.len()),
                "indicators::sarext accepted {label}: {p:?}"
            );
            assert!(
                pubd::sarext_final_state(&clean, low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]).is_none(),
                "indicators::sarext_final_state accepted {label}: {p:?}"
            );
        }
    }

    for (label, p) in bad_sarext_resume_param_sets() {
        for low in [&clean[..], &gapped[..]] {
            let mut out = vec![42.0];
            assert!(
                pubd::sarext_resume(&clean, low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], 2, &valid, &mut out)
                    .is_none(),
                "indicators::sarext_resume accepted {label}: {p:?}"
            );
            assert_eq!(out, [42.0]);
            let mut next = [42.0; 7];
            assert!(
                pubd::sarext_resume_one(&clean, low, p[0], p[1], p[2], p[3], p[4], p[5], p[6], 2, &valid, &mut next)
                    .is_none(),
                "indicators::sarext_resume_one accepted {label}: {p:?}"
            );
            assert_eq!(next, [42.0; 7]);
        }
    }
}

#[test]
fn sarext_wide_exponent_overflow_on_raw_missing_prices_propagates_instead_of_panicking() {
    use volas_compute::pass::States;
    use volas_numeric::wide::{MAX_WORD_POWER, Wide};

    // Missing lows leave the wide stop unclamped. This batch crosses the old 8192 cap,
    // and its state is still encodable with the numeric crate's 2^40 cap.
    let high = [1e308, 1e308, 1e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308, 1.5e308];
    let low = [1e308, 1e308, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN];

    let full = ind::sarext(&high, &low, -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2);
    assert_eq!(full.len(), high.len());
    assert!(full[0].is_nan());
    let (neg, pos) = (f64::NEG_INFINITY, f64::INFINITY);
    // The large acceleration begins projecting to the opposite sign on row 3.
    assert_eq!(full[1..], [neg, neg, neg, pos, neg, pos, neg, pos, neg, pos, neg]);
    let mut sink = States::with_marks(vec![3]);
    let pass_vals = ind::sarext_pass_with(&high, &low, -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, false, &mut sink);
    assert!(pass_vals[0].is_nan());
    assert_eq!(pass_vals[1..], full[1..]);
    assert!(sink.before.is_some() && sink.points.at(3).is_some());
    let state = ind::sarext_final_state(&high, &low, -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2).unwrap();
    let power = state[0] - 2.0;
    assert!(power > 8192.0 && Wide::admits_words([state[4], power]));
    let after = sink.after.unwrap();
    assert_eq!(after[..6], state[..6]);
    assert!(after[6].is_nan() && state[6].is_nan());

    let seed = ind::sarext_final_state(&high[..2], &low[..2], -1e308, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2).unwrap();
    assert!(ind::sarext_state_admits(&seed));
    let mut out = vec![42.0];
    let resumed = ind::sarext_resume(
        &high, &low, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, 2, &seed, &mut out,
    ).unwrap();
    assert_eq!(out[0], 42.0);
    assert_eq!(out[1..], full[2..]);
    assert_eq!(resumed[..6], state[..6]);
    assert!(resumed[6].is_nan());

    // At the current cap, row 2 leaves the negative stop unchanged (af = 0).
    // Row 3 raises the extreme and af. The positive projection exceeds the cap,
    // and the missing lows on both rows prevent it from being clamped.
    let direction = MAX_WORD_POWER as f64 + 2.0;
    let at_cap = [direction, 0.0, 0.02, 1e308, -1.5, 1e308, 1e308];
    assert!(ind::sarext_state_admits(&at_cap));
    let (step_h, step_l) = (&high[..4], &low[..4]);
    let mut after_row_two = [0.0; 7];
    assert_eq!(
        ind::sarext_resume_one(step_h, step_l, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, 2, &at_cap, &mut after_row_two),
        Some(f64::NEG_INFINITY),
    );
    assert_eq!(after_row_two[..6], at_cap[..6]);
    assert!(after_row_two[6].is_nan());
    let mut out = vec![42.0];
    assert!(ind::sarext_resume(step_h, step_l, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, 2, &at_cap, &mut out).is_none());
    assert_eq!(out, [42.0]);
    let mut next = [42.0; 7];
    assert!(ind::sarext_resume_one(step_h, step_l, 1e308, 0.0, 1e308, 1e308, 0.02, 0.02, 0.2, 3, &after_row_two, &mut next).is_none());
    assert_eq!(next, [42.0; 7]);

    // Raw infinite extreme while reversing into a wide stop with zero acceleration yields
    // a NaN projection (power == 0.0) without panicking.
    let inf_ep_h = [1e308, 1e308, 1e308];
    let inf_ep_l = [1e308, f64::NEG_INFINITY, 1e308];
    let inf_ep = ind::sarext(&inf_ep_h, &inf_ep_l, 1e308, 1e308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(inf_ep.len(), 3);
    assert!(inf_ep[0].is_nan() && inf_ep[1] == f64::NEG_INFINITY && inf_ep[2].is_nan());

    // Valid unit acceleration on a wide reversal stop projects to the finite extreme and clamps.
    let unit_h = [1e300, 1e300 + 1e295, 1e300 + 2e295];
    let unit_l = [1e300, 1e300, 1e300 + 1e295];
    let unit = ind::sarext(&unit_h, &unit_l, -1e300, 1e100, 1.0, 0.0, 1.0, 0.02, 0.02, 0.2);
    assert_eq!(unit[2], 1e300);

    // Bounded fast path for sarext matches the general path bit-for-bit across long and short runs.
    let bh = [10.0, 12.0, 14.0, 9.0, 8.0, 15.0];
    let bl = [8.0, 9.0, 11.0, 7.0, 6.0, 12.0];
    let general = ind::sarext_with(&bh, &bl, 0.0, 0.05, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, false);
    let proven = ind::sarext_with(&bh, &bl, 0.0, 0.05, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, true);
    assert_eq!(
        proven.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        general.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // Short `next` slice is declined before stepping for both sar_resume_one and sarext_resume_one.
    let sar_valid = ind::sar_final_state(&bh[..2], &bl[..2], 0.02, 0.2).unwrap();
    let ext_valid = ind::sarext_final_state(&bh[..2], &bl[..2], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2).unwrap();
    let mut short = [42.0; 5];
    assert!(ind::sar_resume_one(&bh, &bl, 0.02, 0.2, 2, &sar_valid, &mut short).is_none());
    assert!(ind::sarext_resume_one(&bh, &bl, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, 2, &ext_valid, &mut short).is_none());
    assert_eq!(short, [42.0; 5]);
}

#[test]
fn sar_raw_and_complete_entries_decline_invalid_parameters() {
    use volas_compute::raw::indicators as pubd;

    let high = [10.0, 12.0, 14.0, 13.0, 15.0];
    let low = [8.0, 9.0, 11.0, 10.0, 12.0];
    let mut gapped_low = low;
    gapped_low[2] = f64::NAN;
    let valid = ind::sar_final_state(&high[..2], &low[..2], 0.02, 0.2).unwrap();
    assert!(ind::sar_state_admits(&valid));

    let bad_pairs = [
        (-0.02, 0.2),
        (0.02, -0.2),
        (f64::NAN, 0.2),
        (0.02, f64::NAN),
        (f64::INFINITY, 0.2),
        (0.02, f64::INFINITY),
        (f64::NEG_INFINITY, 0.2),
        (0.02, f64::NEG_INFINITY),
    ];

    for (acc, max) in bad_pairs {
        assert!(all_missing(&ind::sar(&high, &low, acc, max), high.len()), "raw::sar({acc}, {max})");
        assert!(ind::sar_final_state(&high, &low, acc, max).is_none(), "raw::sar_final_state({acc}, {max})");
        for bounded in [false, true] {
            assert!(all_missing(&ind::sar_with(&high, &low, acc, max, bounded), high.len()));
            assert!(ind::sar_final_state_with(&high, &low, acc, max, bounded).is_none());
            for from in [2, high.len()] {
                let mut out_w = vec![42.0];
                assert!(ind::sar_resume_with(&high, &low, acc, max, from, &valid, &mut out_w, bounded).is_none());
                assert_eq!(out_w, [42.0]);
            }
        }
        for from in [2, high.len()] {
            let mut out = vec![42.0];
            assert!(ind::sar_resume(&high, &low, acc, max, from, &valid, &mut out).is_none());
            assert_eq!(out, [42.0]);
        }
        let mut next = [42.0; 6];
        assert!(ind::sar_resume_one(&high, &low, acc, max, 2, &valid, &mut next).is_none());
        assert_eq!(next, [42.0; 6]);

        for l in [&low[..], &gapped_low[..]] {
            assert!(all_missing(&pubd::sar(&high, l, acc, max), high.len()));
            assert!(pubd::sar_final_state(&high, l, acc, max).is_none());
            let mut out = vec![42.0];
            assert!(pubd::sar_resume(&high, l, acc, max, 2, &valid, &mut out).is_none());
            assert_eq!(out, [42.0]);
            let mut next = [42.0; 6];
            assert!(pubd::sar_resume_one(&high, l, acc, max, 2, &valid, &mut next).is_none());
            assert_eq!(next, [42.0; 6]);
        }
    }
}
