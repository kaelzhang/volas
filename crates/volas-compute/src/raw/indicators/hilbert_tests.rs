use super::*;

#[test]
fn ht_core_short_input_returns_warmup_only() {
    use crate::indicators as ind;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    // Inputs at or below the WMA warm-up never enter the main loop (covers the
    // early return); every bar stays NaN.
    for (n, phase) in [(0usize, false), (1, false), (PERIOD_START, false), (PHASE_START, true)] {
        let price: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
        let c = col(&price);
        let got = values(if phase {
            ind::ht_dcphase(&c, prop_options(), &mut budget()).unwrap()
        } else {
            ind::ht_dcperiod(&c, prop_options(), &mut budget()).unwrap()
        });
        assert_eq!(got.len(), n);
        assert!(got.iter().all(|v| v.is_nan()));
    }
}

#[test]
fn dcphase_keeps_the_sign_when_the_cosine_sum_cancels() {
    // The `imagPart == 0` carry branch (a verbatim port of TA-Lib's defensive
    // path) only runs when the cosine-weighted sum cancels exactly while the
    // sine-weighted sum does not. Force it with DCPeriodInt == 2 over two equal
    // buffer values: cos(0)+cos(π) = 1 + (-1) = 0 exactly, while
    // sin(0)+sin(π) = sin(π) ≈ 1.2e-16 ≠ 0, so `real_part` keeps the sign of the
    // (positive / negative) prices and the ±90 nudge is exercised.
    assert_eq!(
        ((1.0 * 1f64.atan() * 8.0) / 2.0).cos(),
        -1.0,
        "cos(π) must be exactly -1 for the cancellation"
    );

    let mut up = DcPhase::new();
    let _ = up.push(5.0, 2.0); // warm the buffer; smooth_period 2.0 -> DCPeriodInt 2
    let p_up = up.push(5.0, 2.0); // window [5, 5] -> imag == 0, real > 0 (+90)
    assert!(p_up.is_finite());

    let mut down = DcPhase::new();
    let _ = down.push(-5.0, 2.0);
    let p_down = down.push(-5.0, 2.0); // window [-5, -5] -> imag == 0, real < 0 (-90)
    assert!(p_down.is_finite());

    // imag == 0 AND real == 0 (DCPeriodInt 0 -> empty window): the carry block is
    // entered but neither ±90 nudge fires (the fall-through).
    let p_flat = up.push(5.0, 0.4); // smooth_period 0.4 -> DCPeriodInt 0
    assert!(p_flat.is_finite());
}

/// A non-degenerate ~250-bar series so every HT output is well past its lookback
/// (a sine carrier + slow drift, like the parity fixtures).
fn series(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            100.0 + 0.05 * t + 6.0 * (t * 0.30).sin() + 2.0 * (t * 0.11).cos()
        })
        .collect()
}

/// Compare two slices for exact bit equality (NaN == NaN), the state-carry oracle.
fn assert_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what}: bar {i}: resume {x:?} != full {y:?}",
        );
    }
}

#[test]
fn ht_resume_under_the_mask_is_nan_like_the_full_compute() {
    use crate::indicators as ind;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::{budget, col, obs_options, values};
    use crate::IndicatorKernel;
    let price = series(120);
    let c = col(&price);
    let opt = obs_options();
    let mut b = budget();
    for (from, line, second, expected, label) in [
        (20usize, HilbertLine::DcPeriod, false, values(ind::ht_dcperiod(&c, opt, &mut b).unwrap()), "dcperiod"),
        (20, HilbertLine::Phasor, true, values(ind::ht_phasor(&c, opt, &mut b).unwrap().1), "phasor"),
        (20, HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, false, values(ind::mama(&c, 0.5, 0.05, opt, &mut b).unwrap().0), "mama"),
        (40, HilbertLine::DcPhase, false, values(ind::ht_dcphase(&c, opt, &mut b).unwrap()), "dcphase"),
        (40, HilbertLine::Sine, true, values(ind::ht_sine(&c, opt, &mut b).unwrap().1), "sine"),
        (55, HilbertLine::TrendLine, false, values(ind::ht_trendline(&c, opt, &mut b).unwrap()), "trendline"),
        (55, HilbertLine::TrendMode, false, values(ind::ht_trendmode(&c, opt, &mut b).unwrap()), "trendmode"),
    ] {
        let kernel = IndicatorKernel::Hilbert { line, second };
        let st = capture_words(kernel.clone(), &[&price[..from]], 0).unwrap();
        let (tail, _) = resume_batch(kernel, &[&price], 0, from, &st).unwrap();
        assert_bits(&tail, &expected[from..], label);
    }
}

#[test]
fn ht_resume_is_bit_identical_to_full() {
    use crate::indicators as ind;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::{budget, col, obs_options, values};
    use crate::IndicatorKernel;
    let price = series(250);
    let c = col(&price);
    let opt = obs_options();
    let mut b = budget();
    let phasor = ind::ht_phasor(&c, opt, &mut b).unwrap();
    let sine = ind::ht_sine(&c, opt, &mut b).unwrap();
    let mama_pair = ind::mama(&c, 0.5, 0.05, opt, &mut b).unwrap();
    let cases = [
        (HilbertLine::DcPeriod, false, values(ind::ht_dcperiod(&c, opt, &mut b).unwrap()), "dcperiod"),
        (HilbertLine::Phasor, false, values(phasor.0), "phasor.inphase"),
        (HilbertLine::Phasor, true, values(phasor.1), "phasor.quadrature"),
        (HilbertLine::DcPhase, false, values(ind::ht_dcphase(&c, opt, &mut b).unwrap()), "dcphase"),
        (HilbertLine::Sine, false, values(sine.0), "sine.sine"),
        (HilbertLine::Sine, true, values(sine.1), "sine.leadsine"),
        (HilbertLine::TrendLine, false, values(ind::ht_trendline(&c, opt, &mut b).unwrap()), "trendline"),
        (HilbertLine::TrendMode, false, values(ind::ht_trendmode(&c, opt, &mut b).unwrap()), "trendmode"),
        (HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, false, values(mama_pair.0), "mama"),
        (HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, true, values(mama_pair.1), "mama.fama"),
    ];
    for &from in &[64usize, 65, 100, 200, 249] {
        let head = &price[..from];
        for (line, second, full, label) in &cases {
            let kernel = IndicatorKernel::Hilbert { line: *line, second: *second };
            let st = capture_words(kernel.clone(), &[head], 0).unwrap();
            let (tail, _) = resume_batch(kernel, &[&price], 0, from, &st).unwrap();
            assert_bits(&tail, &full[from..], label);
        }
    }
}

#[test]
fn ht_resume_chains_bit_identical() {
    use crate::indicators as ind;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::raw::indicators::test_support::{budget, col, obs_options, values};
    use crate::IndicatorKernel;
    let price = series(160);
    let full = values(ind::ht_dcphase(&col(&price), obs_options(), &mut budget()).unwrap());
    let kernel = IndicatorKernel::Hilbert { line: HilbertLine::DcPhase, second: false };
    let mut state = capture_words(kernel.clone(), &[&price[..150]], 0).unwrap();
    let mut chained = Vec::with_capacity(price.len() - 150);
    for from in 150..price.len() {
        let (v, st) = resume_one(kernel.clone(), &[&price[..from + 1]], 0, from, &state).unwrap();
        chained.push(v);
        state = st;
    }
    assert_bits(&chained, &full[150..], "chained dcphase");
}

#[test]
fn ht_resume_declines_misaligned_row_and_resumes_from_warmup() {
    use crate::indicators as ind;
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::{budget, col, obs_options, values};
    use crate::IndicatorKernel;
    let price = series(120);
    let c = col(&price);
    let opt = obs_options();
    let mut b = budget();
    for (line, second, full, cut) in [
        (HilbertLine::DcPeriod, false, values(ind::ht_dcperiod(&c, opt, &mut b).unwrap()), PERIOD_START),
        (HilbertLine::Phasor, false, values(ind::ht_phasor(&c, opt, &mut b).unwrap().0), PERIOD_START),
        (HilbertLine::DcPhase, false, values(ind::ht_dcphase(&c, opt, &mut b).unwrap()), PHASE_START),
        (HilbertLine::Sine, true, values(ind::ht_sine(&c, opt, &mut b).unwrap().1), PHASE_START),
        (HilbertLine::TrendLine, false, values(ind::ht_trendline(&c, opt, &mut b).unwrap()), SMOOTH_PRICE_SIZE - 1),
        (HilbertLine::TrendMode, false, values(ind::ht_trendmode(&c, opt, &mut b).unwrap()), SMOOTH_PRICE_SIZE - 1),
    ] {
        let kernel = IndicatorKernel::Hilbert { line, second };
        let st_full = capture_words(kernel.clone(), &[&price], 0).unwrap();
        assert!(resume_batch(kernel.clone(), &[&price], 0, cut, &st_full).is_err());
        let st_warm = capture_words(kernel.clone(), &[&price[..cut]], 0).unwrap();
        let (tail, _) = resume_batch(kernel, &[&price], 0, cut, &st_warm).unwrap();
        assert_bits(&tail, &full[cut..], "warmup resume");
    }
}

#[test]
fn ht_resume_declines_on_short_state() {
    use crate::raw::codec_test_support::resume_batch;
    use crate::IndicatorKernel;
    let price = series(120);
    let stub = vec![0.0; CORE_STATE_LEN - 1];
    let core_only = vec![0.0; CORE_STATE_LEN];
    for (line, second, from, bad) in [
        (HilbertLine::DcPeriod, false, 20usize, &stub[..]),
        (HilbertLine::DcPhase, false, 40, &core_only[..]),
        (HilbertLine::Sine, false, 40, &core_only[..]),
        (HilbertLine::TrendLine, false, SMOOTH_PRICE_SIZE, &core_only[..]),
        (HilbertLine::TrendMode, false, SMOOTH_PRICE_SIZE, &core_only[..]),
        (HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, false, 20, &core_only[..]),
    ] {
        let kernel = IndicatorKernel::Hilbert { line, second };
        assert!(resume_batch(kernel, &[&price], 0, from, bad).is_err());
    }
}

#[test]
fn dcperiod_single_row_matches_the_batch_resume_state() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let kernel = IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false };
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    for scale in [1.0, 2f64.powi(-800), 2f64.powi(1001)] {
        let prices: Vec<_> = series(120).into_iter().map(|x| x * scale).collect();
        let row = prices.len() - 1;
        let state = capture_words(kernel.clone(), &[&prices[..row]], 0).unwrap();
        let (out, expected) = resume_batch(kernel.clone(), &[&prices], 0, row, &state).unwrap();
        let (value, next) = resume_one(kernel.clone(), &[&prices], 0, row, &state).unwrap();
        assert_eq!(value.to_bits(), out[0].to_bits());
        assert_bits(&next, &expected, "single-row state");
        assert!(resume_one(kernel.clone(), &[&prices], 0, row + 1, &state).is_err());
        let mut short = [0.0; 1];
        assert!(codec.advance_scalar_words(&state, &mut short, row, &[Some(prices[row])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    }
}

#[test]
fn a_forged_state_is_refused() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::IndicatorKernel;
    let price = series(120);
    let head = &price[..80];
    const HEADER: usize = 31;
    let forge = |mut st: Vec<f64>, at: usize, v: f64| {
        st[HEADER + at] = v;
        st
    };
    let dc_k = IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false };
    let ph_k = IndicatorKernel::Hilbert { line: HilbertLine::Phasor, second: true };
    let dcp_k = IndicatorKernel::Hilbert { line: HilbertLine::DcPhase, second: false };
    let sin_k = IndicatorKernel::Hilbert { line: HilbertLine::Sine, second: false };
    let tl_k = IndicatorKernel::Hilbert { line: HilbertLine::TrendLine, second: false };
    let tm_k = IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false };
    let mama_k = IndicatorKernel::Hilbert { line: HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: false };

    let core = capture_words(dc_k.clone(), &[head], 0).unwrap();
    let ph_core = capture_words(ph_k.clone(), &[head], 0).unwrap();
    // HilbertActivity layout after HEADER: [seen, status, used, prices[50], input_scale[2], ...core...]
    let off = 3 + SMOOTH_PRICE_SIZE + 2;
    for (at, v) in [(3, 3.0), (3, 1e9), (3, -1.0), (3, 0.5), (3, f64::NAN), (4, 0.5), (4, 2.0)] {
        assert!(resume_batch(dc_k.clone(), &[&price], 0, 80, &forge(core.clone(), off + at, v)).is_err(), "cursor {at}={v}");
        assert!(resume_batch(ph_k.clone(), &[&price], 0, 80, &forge(ph_core.clone(), off + at, v)).is_err());
    }
    for (at, v) in [(CORE_STATE_LEN - 3, 2.0), (CORE_STATE_LEN - 2, -1101.0), (CORE_STATE_LEN - 2, 0.5),
        (CORE_STATE_LEN - 2, f64::NAN), (CORE_STATE_LEN - 1, 1.0)] {
        assert!(resume_batch(dc_k.clone(), &[&price], 0, 80, &forge(core.clone(), off + at, v)).is_err(), "scale word {at}={v}");
    }
    let mama_st = forge(capture_words(mama_k.clone(), &[head], 0).unwrap(), off + 3, 7.0);
    assert!(resume_batch(mama_k, &[&price], 0, 80, &mama_st).is_err());
    let tl = forge(capture_words(tl_k.clone(), &[head], 0).unwrap(), off + 3, 4.0);
    assert!(resume_batch(tl_k, &[&price], 0, 80, &tl).is_err());
    let dc = capture_words(dcp_k.clone(), &[head], 0).unwrap();
    let sin = capture_words(sin_k.clone(), &[head], 0).unwrap();
    for v in [50.0, 1e12, -2.0, 1.5] {
        assert!(resume_batch(dcp_k.clone(), &[&price], 0, 80, &forge(dc.clone(), off + CORE_STATE_LEN + 1, v)).is_err(), "dc idx {v}");
        assert!(resume_batch(sin_k.clone(), &[&price], 0, 80, &forge(sin.clone(), off + CORE_STATE_LEN + 1, v)).is_err());
    }
    let tm = forge(capture_words(tm_k.clone(), &[head], 0).unwrap(), off + CORE_STATE_LEN + 1, 99.0);
    assert!(resume_batch(tm_k, &[&price], 0, 80, &tm).is_err());
    assert!(resume_batch(dcp_k, &[&price], 0, 80, &dc).is_ok());
}

#[test]
fn a_core_span_outside_the_input_is_refused_before_a_bar_is_read() {
    // The per-bar reads are unchecked; each span is checked once against the input.
    let price: Vec<f64> = (0..40).map(|i| 100.0 + (i as f64).sin()).collect();
    for bars in [PERIOD_START..price.len() + 1, PERIOD_START..price.len() + 4096, 2..PERIOD_START] {
        let refused = std::panic::catch_unwind(|| {
            let mut core = HtCoreState::seed(&price, PERIOD_START);
            core.steps(&price, bars.clone(), |_, _, _| {});
        });
        assert!(refused.is_err(), "{bars:?}");
    }
    let mut core = HtCoreState::seed(&price, PERIOD_START);
    let mut seen = 0;
    core.steps(&price, PERIOD_START..price.len(), |_, _, _| seen += 1);
    assert_eq!(seen, price.len() - PERIOD_START);
}

#[test]
fn ht_core_rescale_units_rejects_out_of_range_and_overflowing_shifts() {
    let zeros = [0.0; 33];
    let mut base = [0.0; MAMA_STATE_LEN];
    mama_seed_scaled(&zeros, 0.5, 0.05, &mut base);
    assert!(mama_state_admits(&base));

    // Direct owner check on `HtCoreState::rescale_units`: out-of-range and overflowing
    // shifts return None without mutating serialized core words.
    let raw_core: &[f64; CORE_STATE_LEN] = base[..CORE_STATE_LEN].try_into().unwrap();
    let mut core = HtCoreState::deserialize_in::<true>(raw_core).unwrap();
    let snapshot_words = |core: &HtCoreState| {
        let mut words = [0.0; CORE_STATE_LEN];
        core.write_state(&mut words);
        words
    };
    let snapshot = snapshot_words(&core);
    assert!(core.rescale_units(1101).is_none());
    assert_eq!(snapshot_words(&core), snapshot);
    assert!(core.rescale_units(-1101).is_none());
    assert_eq!(snapshot_words(&core), snapshot);
    assert!(core.rescale_units(1).is_some());
    let after_one = snapshot_words(&core);
    let spread_start = CORE_STATE_LEN - 2 * ScalePower::WORDS;
    let spread = ScalePower::decode(&after_one[spread_start..spread_start + ScalePower::WORDS]).unwrap();
    assert_eq!(spread.exponent(), -1, "the discriminator retains the shifted spread");
    assert!(core.rescale_units(i32::MAX).is_none());
    assert_eq!(snapshot_words(&core), after_one);
}

#[test]
fn scaled_mama_refuses_a_second_price_scale_before_advancing() {
    let prices = [2.0; MAMA_LOOKBACK + 2];
    let from = prices.len() - 1;
    let mut state = [0.0; MAMA_STATE_LEN];
    mama_seed_scaled(prices[..from].try_into().unwrap(), 0.5, 0.05, &mut state);
    state[MAMA_STATE_LEN - ScalePower::WORDS..].copy_from_slice(&ScalePower::RAISED.encode());
    assert!(mama_state_admits(&state));

    // The common scale rejects a raised price scale stacked with a
    // decay block before the step can write any destination words.
    state[MAMA_STATE_LEN - ScalePower::WORDS] += f64::from(ScalePower::BLOCK);
    assert!(!mama_state_admits(&state));
    let mut next = [3.0; MAMA_STATE_LEN];
    assert!(mama_step_one_scaled(&prices, 0.5, 0.05, from, &state, &mut next).is_none());
    assert_eq!(next, [3.0; MAMA_STATE_LEN]);
}
