//! Admission and continuation tests for legitimate IEEE kernel states.
//!
//! Raw kernels (`volas_compute::raw::indicators`) evaluate IEEE-754 arithmetic
//! directly on caller slices, so their `*_final_state` captures may carry `NaN`
//! or `±inf` words produced after warm-up; raw `*_resume` and `*_resume_one`
//! must admit every state their own kernel produces while still refusing forged
//! structural values and leaving `out` / `next` untouched on refusal.
//! Complete-row entry points (`volas_compute::indicators` and `*_state_admits`)
//! admit exactly the states reachable from finite inputs (including Supertrend's
//! infinite bands) and refuse non-finite forged states.

use volas_compute::indicators as complete;
use volas_compute::raw::indicators as raw;

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

fn assert_bits(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{label}: bar {i}: actual {a:?} != expected {b:?}",
        );
    }
}

fn assert_bits_scalar(actual: f64, expected: f64, label: &str) {
    assert!(
        actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
        "{label}: actual {actual:?} != expected {expected:?}",
    );
}

fn assert_out_untouched(out: &[f64], label: &str) {
    assert_eq!(out.len(), 1, "{label}: out length changed");
    assert_eq!(out[0].to_bits(), SENTINEL.to_bits(), "{label}: out mutated");
}

fn assert_next_untouched(next: &[f64], label: &str) {
    assert!(
        next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
        "{label}: next mutated: {next:?}",
    );
}

/// Finite OHLC inputs with default multiplier 3.0 overflow Supertrend bands to
/// `±inf`, then recover to a finite band on the next narrower bar. Both raw and
/// complete-input domains must admit and resume that state for the band line
/// and for `.direction`, while still refusing NaN bands, non-finite close,
/// invalid trend tags, and invalid ATR encodings.
#[test]
fn supertrend_finite_infinite_bands_resume_in_both_domains() {
    let h = [1e308, 1e308, 1.25];
    let l = [0.0, 0.0, 0.75];
    let c = [1.0, 1.0, 1.0];

    let state = raw::supertrend_final_state(&h[..2], &l[..2], &c[..2], 1, 3.0).unwrap();
    assert_eq!(state, vec![-1.0, f64::INFINITY, f64::NEG_INFINITY, 1.0, 1e308, 0.0, 0.0]);
    assert!(raw::supertrend_state_admits(&state));

    for want_direction in [false, true] {
        let full = raw::supertrend(&h, &l, &c, 1, 3.0, want_direction);
        let expected_bar2 = if want_direction { -1.0 } else { 2.5 };
        assert_bits_scalar(full[2], expected_bar2, "supertrend full[2]");

        // Raw batch resume, empty tail, and scalar step.
        let mut out = vec![SENTINEL];
        let next_raw = raw::supertrend_resume(&h, &l, &c, 1, 3.0, want_direction, 2, &state, &mut out)
            .expect("raw supertrend_resume must admit finite-input infinite bands");
        assert_eq!(out[0].to_bits(), SENTINEL.to_bits());
        assert_bits(&out[1..], &full[2..], "raw supertrend_resume");

        let mut empty = vec![SENTINEL];
        let same = raw::supertrend_resume(&h[..2], &l[..2], &c[..2], 1, 3.0, want_direction, 2, &state, &mut empty)
            .expect("raw supertrend_resume empty tail");
        assert_out_untouched(&empty, "raw supertrend empty");
        assert_bits(&same, &state, "raw supertrend empty state");

        let mut step_next = vec![SENTINEL; 7];
        let val = raw::supertrend_resume_one(&h, &l, &c, 1, 3.0, want_direction, 2, &state, &mut step_next)
            .expect("raw supertrend_resume_one");
        assert_bits_scalar(val, expected_bar2, "raw supertrend_resume_one");
        assert_bits(&step_next, &next_raw, "raw supertrend_resume_one next");

        // Complete-input batch resume and scalar step.
        let mut comp_out = vec![SENTINEL];
        let next_comp = complete::supertrend_resume(&h, &l, &c, 1, 3.0, want_direction, 2, &state, &mut comp_out)
            .expect("complete supertrend_resume must admit finite-input infinite bands");
        assert_bits(&comp_out[1..], &full[2..], "complete supertrend_resume");
        assert_bits(&next_comp, &next_raw, "complete supertrend_resume next");

        let mut comp_step_next = vec![SENTINEL; 7];
        let comp_val = complete::supertrend_resume_one(&h, &l, &c, 1, 3.0, want_direction, 2, &state, &mut comp_step_next)
            .expect("complete supertrend_resume_one");
        assert_bits_scalar(comp_val, expected_bar2, "complete supertrend_resume_one");
        assert_bits(&comp_step_next, &next_raw, "complete supertrend_resume_one next");
    }

    // Complete domain still refuses NaN bands and non-finite close; both domains refuse invalid trend/ATR.
    for bad_complete in [
        [-1.0, f64::NAN, -1.0, 1.0, 1.0, 0.0],
        [-1.0, 2.0, f64::NAN, 1.0, 1.0, 0.0],
        [-1.0, 2.0, 1.0, f64::INFINITY, 1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, f64::NAN, 0.0],
    ] {
        assert!(!raw::supertrend_state_admits(&bad_complete));
        let mut out = vec![SENTINEL];
        assert!(complete::supertrend_resume(&h, &l, &c, 1, 3.0, false, 2, &bad_complete, &mut out).is_none());
        assert_out_untouched(&out, "complete supertrend refusal");
        let mut next = vec![SENTINEL; 7];
        assert!(complete::supertrend_resume_one(&h, &l, &c, 1, 3.0, false, 2, &bad_complete, &mut next).is_none());
        assert_next_untouched(&next, "complete supertrend step refusal");
    }
    for bad_both in [
        [0.0, 2.0, 1.0, 1.0, 1.0, 0.0],
        [f64::NAN, 2.0, 1.0, 1.0, 1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, -1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, f64::INFINITY, 0.0],
    ] {
        assert!(!raw::supertrend_state_admits(&bad_both));
        let mut out = vec![SENTINEL];
        assert!(raw::supertrend_resume(&h, &l, &c, 1, 3.0, false, 2, &bad_both, &mut out).is_none());
        assert_out_untouched(&out, "raw supertrend refusal");
        let mut next = vec![SENTINEL; 7];
        assert!(raw::supertrend_resume_one(&h, &l, &c, 1, 3.0, false, 2, &bad_both, &mut next).is_none());
        assert_next_untouched(&next, "raw supertrend step refusal");
    }

    // Raw IEEE non-finite input produces NaN ATR/bands, which raw resume accepts.
    let h_raw = [10.0, f64::NAN, 12.0];
    let l_raw = [8.0, 9.0, 10.0];
    let c_raw = [9.0, 10.0, 11.0];
    let raw_st = raw::supertrend_final_state(&h_raw[..2], &l_raw[..2], &c_raw[..2], 1, 3.0).unwrap();
    assert!(raw_st[4].is_nan());
    let full_raw = raw::supertrend(&h_raw, &l_raw, &c_raw, 1, 3.0, false);
    let mut out = vec![SENTINEL];
    assert!(raw::supertrend_resume(&h_raw, &l_raw, &c_raw, 1, 3.0, false, 2, &raw_st, &mut out).is_some());
    assert_bits(&out[1..], &full_raw[2..], "raw supertrend NaN recovery");
    let mut step_next = vec![SENTINEL; 7];
    let v = raw::supertrend_resume_one(&h_raw, &l_raw, &c_raw, 1, 3.0, false, 2, &raw_st, &mut step_next).unwrap();
    assert_bits_scalar(v, full_raw[2], "raw supertrend_resume_one NaN recovery");
}

/// Raw CRSI must accept IEEE NaN RSI states it produces itself, continue bit-identically
/// across NaN rows, and leave `out` / `next` untouched on any refused state.
#[test]
fn crsi_raw_ieee_state_resumes_and_refusal_preserves_out() {
    let x = [1.0, 2.0, 3.0, f64::NAN, 4.0];
    let full = raw::crsi(&x, 1, 1, 1);

    // Resuming from bar 3 across a NaN at bar 3 into bar 4 must succeed (not fail mid-loop).
    let s3 = raw::crsi_final_state(&x[..3], 1, 1, 1).unwrap();
    let mut out = vec![777.0];
    let s5 = raw::crsi_resume(&x, 1, 1, 1, 3, &s3, &mut out)
        .unwrap_or_else(|| panic!("raw crsi_resume must continue across a NaN bar (out={out:?})"));
    assert_eq!(out[0], 777.0);
    assert_bits(&out[1..], &full[3..], "raw crsi_resume across NaN");

    // State captured directly after the NaN bar carries NaN in its close RSI.
    let s4 = raw::crsi_final_state(&x[..4], 1, 1, 1).unwrap();
    assert!(s4[0].is_nan());
    let mut out4 = vec![SENTINEL];
    let s5_from_4 = raw::crsi_resume(&x, 1, 1, 1, 4, &s4, &mut out4)
        .expect("raw crsi_resume must admit its own NaN close-RSI state");
    assert_bits(&out4[1..], &full[4..], "raw crsi_resume from NaN state");
    assert_bits(&s5_from_4, &s5, "raw crsi_resume final state");

    let mut empty = vec![SENTINEL];
    let same = raw::crsi_resume(&x[..4], 1, 1, 1, 4, &s4, &mut empty).expect("raw crsi empty tail");
    assert_out_untouched(&empty, "raw crsi empty");
    assert_bits(&same, &s4, "raw crsi empty state");

    let mut next = vec![SENTINEL; 9];
    let v = raw::crsi_resume_one(&x, 1, 1, 1, 4, &s4, &mut next).expect("raw crsi_resume_one from NaN");
    assert_bits_scalar(v, full[4], "raw crsi_resume_one");
    assert_bits(&next, &s5, "raw crsi_resume_one next");

    // Complete-input API still refuses the NaN close-RSI state without mutating out/next.
    assert!(!raw::crsi_state_admits(&s4));
    let mut comp_out = vec![SENTINEL];
    assert!(complete::crsi_resume(&x, 1, 1, 1, 4, &s4, &mut comp_out).is_none());
    assert_out_untouched(&comp_out, "complete crsi refusal");
    let mut comp_next = vec![SENTINEL; 9];
    assert!(complete::crsi_resume_one(&x, 1, 1, 1, 4, &s4, &mut comp_next).is_none());
    assert_next_untouched(&comp_next, "complete crsi step refusal");

    // Raw CRSI still refuses forged structural states (fractional/non-finite streak, negative gain, bad scale).
    for (idx, bad) in [(0, -1.0), (2, 2.0), (4, f64::NAN), (8, 1.5), (8, f64::INFINITY)] {
        let mut forged = s3.clone();
        forged[idx] = bad;
        let mut out = vec![SENTINEL];
        assert!(raw::crsi_resume(&x, 1, 1, 1, 3, &forged, &mut out).is_none(), "idx={idx} bad={bad}");
        assert_out_untouched(&out, "raw crsi forged refusal");
        let mut next = vec![SENTINEL; 9];
        assert!(raw::crsi_resume_one(&x, 1, 1, 1, 3, &forged, &mut next).is_none(), "step idx={idx} bad={bad}");
        assert_next_untouched(&next, "raw crsi forged step refusal");
    }
}

/// EMA / SMMA / DEMA / TEMA / T3 raw IEEE states (both period-1 recovery and
/// period-2 propagation, NaN and ±inf) must resume bit-identically in raw mode
/// while complete-input entry points still refuse non-finite states.
#[test]
fn ema_smma_and_cascade_raw_ieee_states_resume() {
    // Period 1 recovers finite value after NaN; period 2 propagates NaN and +inf.
    for (x, period) in [
        (&[1.0, f64::NAN, 2.0][..], 1usize),
        (&[1.0, 2.0, f64::NAN, 3.0][..], 2usize),
        (&[1.0, 2.0, f64::INFINITY, 3.0][..], 2usize),
    ] {
        let from = x.len() - 1;

        // EMA
        let s = raw::ema_final_state(&x[..from], period).unwrap();
        assert!(!s[0].is_finite() && !raw::ema_state_admits(&s));
        let full = raw::ema(x, period);
        let mut out = vec![SENTINEL];
        let next_s = raw::ema_resume(x, period, from, &s, &mut out).expect("raw ema_resume");
        assert_bits(&out[1..], &full[from..], "raw ema_resume");
        let mut empty = vec![SENTINEL];
        assert_bits(&raw::ema_resume(&x[..from], period, from, &s, &mut empty).unwrap(), &s, "raw ema empty");
        assert_out_untouched(&empty, "raw ema empty");
        let mut next = [SENTINEL; raw::SmoothingCodec::WORDS];
        let v = raw::ema_resume_one(x, period, from, &s, &mut next).expect("raw ema_resume_one");
        assert_bits_scalar(v, full[from], "raw ema_resume_one");
        assert_bits(&next, &next_s, "raw ema_resume_one next");
        let mut comp_out = vec![SENTINEL];
        assert!(complete::ema_resume(x, period, from, &s, &mut comp_out).is_none());
        assert_out_untouched(&comp_out, "complete ema refusal");
        let mut comp_next = [SENTINEL; raw::SmoothingCodec::WORDS];
        assert!(complete::ema_resume_one(x, period, from, &s, &mut comp_next).is_none());
        assert_next_untouched(&comp_next, "complete ema step refusal");

        // SMMA
        let s = raw::smma_final_state(&x[..from], period).unwrap();
        assert!(!s[0].is_finite() && !raw::smma_state_admits(&s));
        let full = raw::smma(x, period);
        let mut out = vec![SENTINEL];
        let next_s = raw::smma_resume(x, period, from, &s, &mut out).expect("raw smma_resume");
        assert_bits(&out[1..], &full[from..], "raw smma_resume");
        let mut next = [SENTINEL; raw::SmoothingCodec::WORDS];
        let v = raw::smma_resume_one(x, period, from, &s, &mut next).expect("raw smma_resume_one");
        assert_bits_scalar(v, full[from], "raw smma_resume_one");
        assert_bits(&next, &next_s, "raw smma_resume_one next");
        let mut comp_out = vec![SENTINEL];
        assert!(complete::smma_resume(x, period, from, &s, &mut comp_out).is_none());
        assert_out_untouched(&comp_out, "complete smma refusal");
    }

    // DEMA (warmup 2*(p-1)), TEMA (3*(p-1)), T3 (6*(p-1)): period=2 needs 7+ bars before NaN.
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f64::NAN, 8.0];
    let from = 8;

    let s = raw::dema_final_state(&x[..from], 2).unwrap();
    assert!(!raw::dema_state_admits(&s));
    let full = raw::dema(&x, 2);
    let mut out = vec![SENTINEL];
    let ns = raw::dema_resume(&x, 2, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw dema_resume");
    let mut next = [SENTINEL; 2];
    assert_bits_scalar(raw::dema_resume_one(&x, 2, from, &s, &mut next).unwrap(), full[from], "raw dema_resume_one");
    assert_bits(&next, &ns, "raw dema_resume_one next");
    assert!(complete::dema_resume(&x, 2, from, &s, &mut vec![SENTINEL]).is_none());

    let s = raw::tema_final_state(&x[..from], 2).unwrap();
    assert!(!raw::tema_state_admits(&s));
    let full = raw::tema(&x, 2);
    let mut out = vec![SENTINEL];
    let ns = raw::tema_resume(&x, 2, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw tema_resume");
    let mut next = [SENTINEL; 3];
    assert_bits_scalar(raw::tema_resume_one(&x, 2, from, &s, &mut next).unwrap(), full[from], "raw tema_resume_one");
    assert_bits(&next, &ns, "raw tema_resume_one next");
    assert!(complete::tema_resume(&x, 2, from, &s, &mut vec![SENTINEL]).is_none());

    let s = raw::t3_final_state(&x[..from], 2).unwrap();
    assert!(!raw::t3_state_admits(&s));
    let full = raw::t3(&x, 2, 0.7);
    let mut out = vec![SENTINEL];
    let ns = raw::t3_resume(&x, 2, 0.7, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw t3_resume");
    let mut next = [SENTINEL; 6];
    assert_bits_scalar(raw::t3_resume_one(&x, 2, 0.7, from, &s, &mut next).unwrap(), full[from], "raw t3_resume_one");
    assert_bits(&next, &ns, "raw t3_resume_one next");
    assert!(complete::t3_resume(&x, 2, 0.7, from, &s, &mut vec![SENTINEL]).is_none());
}

/// MACD (main / signal / histogram), TRIX, and KAMA raw IEEE states resume
/// bit-identically while structural invariants (scale tags, non-negative exact
/// KAMA volatility sum) remain enforced in both domains.
#[test]
fn macd_trix_and_kama_raw_ieee_states_resume() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN, 6.0];
    let from = 6;

    // MACD main
    let s = raw::macd_final_state(&x[..from], 2, 3).unwrap();
    assert!(!raw::macd_state_admits(&s));
    let full = raw::macd(&x, 2, 3);
    let mut out = vec![SENTINEL];
    let ns = raw::macd_resume(&x, 2, 3, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw macd_resume");
    let mut next = [SENTINEL; 2];
    assert_bits_scalar(raw::macd_resume_one(&x, 2, 3, from, &s, &mut next).unwrap(), full[from], "raw macd_resume_one");
    assert_bits(&next, &ns, "raw macd_resume_one next");
    assert!(complete::macd_resume(&x, 2, 3, from, &s, &mut vec![SENTINEL]).is_none());

    // MACD signal & histogram
    let s = raw::macd_signal_final_state(&x[..from], 2, 3, 2).unwrap();
    assert!(!raw::macd_signal_state_admits(&s));
    for hist in [false, true] {
        let full = if hist { raw::macd_histogram(&x, 2, 3, 2) } else { raw::macd_signal(&x, 2, 3, 2) };
        let mut out = vec![SENTINEL];
        let ns = raw::macd_signal_resume(&x, 2, 3, 2, hist, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
        assert_bits(&out[1..], &full[from..], "raw macd_signal_resume");
        let mut next = [SENTINEL; 5];
        assert_bits_scalar(
            raw::macd_signal_resume_one(&x, 2, 3, 2, hist, from, &s, &mut next).unwrap(),
            full[from],
            "raw macd_signal_resume_one",
        );
        assert_bits(&next, &ns, "raw macd_signal_resume_one next");
        assert!(complete::macd_signal_resume(&x, 2, 3, 2, hist, from, &s, &mut vec![SENTINEL]).is_none());
    }
    let bad_scale = [1.0, 1.0, 1.0, 2.0, 0.0];
    let mut out = vec![SENTINEL];
    assert!(raw::macd_signal_resume(&x, 2, 3, 2, false, from, &bad_scale, &mut out).is_none());
    assert_out_untouched(&out, "raw macd_signal bad scale");

    // TRIX
    let s = raw::trix_final_state(&x[..from], 2).unwrap();
    assert!(!raw::trix_state_admits(&s));
    let full = raw::trix(&x, 2);
    let mut out = vec![SENTINEL];
    let ns = raw::trix_resume(&x, 2, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw trix_resume");
    let mut next = [SENTINEL; 5];
    assert_bits_scalar(raw::trix_resume_one(&x, 2, from, &s, &mut next).unwrap(), full[from], "raw trix_resume_one");
    assert_bits(&next, &ns, "raw trix_resume_one next");
    assert!(complete::trix_resume(&x, 2, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::trix_resume_one(&x, 2, from, &s, &mut [SENTINEL; 5]).is_none());
    let mut out = vec![SENTINEL];
    assert!(raw::trix_resume(&x, 2, from, &[1.0, 1.0, 1.0, 513.0, 0.0], &mut out).is_none());
    assert_out_untouched(&out, "raw trix bad scale");

    // KAMA
    let s = raw::kama_final_state(&x[..from], 2, 0).unwrap();
    assert!(!raw::kama_state_admits(&s));
    let full = raw::kama(&x, 2, 0);
    let mut out = vec![SENTINEL];
    let ns = raw::kama_resume(&x, 2, from, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw kama_resume");
    let mut next = [SENTINEL; 3];
    assert_bits_scalar(raw::kama_resume_one(&x, 2, from, &s, &mut next).unwrap(), full[from], "raw kama_resume_one");
    assert_bits(&next, &ns, "raw kama_resume_one next");
    assert!(complete::kama_resume(&x, 2, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::kama_resume_one(&x, 2, from, &s, &mut [SENTINEL; 3]).is_none());
    let mut out = vec![SENTINEL];
    assert!(raw::kama_resume(&x, 2, from, &[1.0, -1.0, 0.0], &mut out).is_none());
    assert_out_untouched(&out, "raw kama negative volatility");
}

/// ATR, NATR, KCW, and Keltner Band raw IEEE states carry `NaN` ATR (never `±inf`)
/// and resume bit-identically in raw mode while rejecting forged `±inf` or invalid
/// negative ATR words in both domains.
#[test]
fn volatility_family_raw_ieee_states_resume() {
    let h = [10.0, 12.0, f64::NAN, 14.0];
    let l = [8.0, 9.0, 10.0, 11.0];
    let c = [9.0, 11.0, 12.0, 13.0];
    let from = 3;

    // ATR (period=1 recovers on bar 3; period=2 propagates NaN)
    for period in [1usize, 2usize] {
        let s = raw::atr_final_state(&h[..from], &l[..from], &c[..from], period).unwrap();
        assert!(s[0].is_nan() && !raw::atr_state_admits(&s));
        let full = raw::atr(&h, &l, &c, period);
        let mut out = vec![SENTINEL];
        let ns = raw::atr_resume(&h, &l, &c, period, from, &s, &mut out).unwrap();
        assert_bits(&out[1..], &full[from..], "raw atr_resume");
        let mut next = [SENTINEL; 3];
        assert_bits_scalar(raw::atr_resume_one(&h, &l, &c, period, from, &s, &mut next).unwrap(), full[from], "raw atr_resume_one");
        assert_bits(&next, &ns, "raw atr_resume_one next");
        assert!(complete::atr_resume(&h, &l, &c, period, from, &s, &mut vec![SENTINEL]).is_none());
        assert!(complete::atr_resume_one(&h, &l, &c, period, from, &s, &mut [SENTINEL; 3]).is_none());
        // Forged ±inf and unlowered negative ATR are refused even in raw mode.
        for forged in [f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut out = vec![SENTINEL];
            assert!(raw::atr_resume(&h, &l, &c, period, from, &[forged, 0.0, 0.0], &mut out).is_none());
            assert_out_untouched(&out, "raw atr forged refusal");
        }
    }

    // NATR
    let s = raw::natr_final_state(&h[..from], &l[..from], &c[..from], 1).unwrap();
    assert!(s[0].is_nan() && !raw::natr_state_admits(&s));
    let full = raw::natr(&h, &l, &c, 1);
    let mut out = vec![SENTINEL];
    let ns = raw::natr_resume(&h, &l, &c, 1, from, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw natr_resume");
    let mut next = [SENTINEL; 3];
    assert_bits_scalar(raw::natr_resume_one(&h, &l, &c, 1, from, &s, &mut next).unwrap(), full[from], "raw natr_resume_one");
    assert_bits(&next, &ns, "raw natr_resume_one next");
    assert!(complete::natr_resume(&h, &l, &c, 1, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::natr_resume_one(&h, &l, &c, 1, from, &s, &mut [SENTINEL; 3]).is_none());
    assert!(raw::natr_resume(&h, &l, &c, 1, from, &[f64::INFINITY, 0.0, 0.0], &mut vec![SENTINEL]).is_none());
    assert!(raw::natr_resume(&h, &l, &c, 1, from, &[1.0, 513.0, 0.0], &mut vec![SENTINEL]).is_none());

    // KCW
    let s = raw::kcw_final_state(&c[..from], &h[..from], &l[..from], 1, 1).unwrap();
    assert!(s[0].is_nan() && !raw::kcw_state_admits(&s));
    let full = raw::kcw(&c, &h, &l, 1, 1, 2.0);
    let mut out = vec![SENTINEL];
    let ns = raw::kcw_resume(&c, &h, &l, 1, 1, 2.0, from, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw kcw_resume");
    let mut next = [SENTINEL; 6];
    assert_bits_scalar(raw::kcw_resume_one(&c, &h, &l, 1, 1, 2.0, from, &s, &mut next).unwrap(), full[from], "raw kcw_resume_one");
    assert_bits(&next, &ns, "raw kcw_resume_one next");
    assert!(complete::kcw_resume(&c, &h, &l, 1, 1, 2.0, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::kcw_resume_one(&c, &h, &l, 1, 1, 2.0, from, &s, &mut [SENTINEL; 6]).is_none());
    assert!(raw::kcw_resume(&c, &h, &l, 1, 1, 2.0, from, &[1.0, 0.0, 0.0, 1.0, 513.0, 0.0], &mut vec![SENTINEL]).is_none());

    // Keltner Band
    let s = raw::keltner_band_final_state(&c[..from], &h[..from], &l[..from], 1, 1).unwrap();
    assert!(s[raw::SmoothingCodec::WORDS].is_nan() && !raw::keltner_band_state_admits(&s));
    let full = raw::keltner_band(&c, &h, &l, 1, 1, 2.0, true);
    let mut out = vec![SENTINEL];
    let ns = raw::keltner_band_resume(&c, &h, &l, 1, 1, 2.0, true, from, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw keltner_band_resume");
    let mut next = [SENTINEL; raw::KELTNER_BAND_WORDS];
    assert_bits_scalar(
        raw::keltner_band_resume_one(&c, &h, &l, 1, 1, 2.0, true, from, &s, &mut next).unwrap(),
        full[from],
        "raw keltner_band_resume_one",
    );
    assert_bits(&next, &ns, "raw keltner_band_resume_one next");
    assert!(complete::keltner_band_resume(&c, &h, &l, 1, 1, 2.0, true, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::keltner_band_resume(&c, &h, &l, 1, 1, 2.0, true, from, &[1.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0], &mut vec![SENTINEL]).is_none());
}

/// RSI, CMO, and StochRSI raw IEEE states resume bit-identically while still
/// refusing negative gains/losses, bad scales, and out-of-range StochRSI windows.
#[test]
fn rsi_cmo_and_stochrsi_raw_ieee_states_resume() {
    let x = [10.0, 12.0, 11.0, f64::NAN, 13.0, 15.0];
    let from = 4;

    for (name, full, state_fn, resume_fn, step_fn, comp_resume, comp_step) in [
        (
            "rsi",
            raw::rsi(&x, 2),
            raw::rsi_final_state as fn(&[f64], usize) -> Option<Vec<f64>>,
            raw::rsi_resume as fn(&[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            raw::rsi_resume_one as fn(&[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
            complete::rsi_resume as fn(&[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            complete::rsi_resume_one as fn(&[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
        ),
        (
            "cmo",
            raw::cmo(&x, 2),
            raw::cmo_final_state,
            raw::cmo_resume,
            raw::cmo_resume_one,
            complete::cmo_resume,
            complete::cmo_resume_one,
        ),
    ] {
        let s = state_fn(&x[..from], 2).unwrap();
        assert!(s[0].is_nan() && !raw::rsi_state_admits(&s));
        let mut out = vec![SENTINEL];
        let ns = resume_fn(&x, 2, from, &s, &mut out).expect(name);
        assert_bits(&out[1..], &full[from..], name);
        let mut cur = s.clone();
        for (row, &exp) in full.iter().enumerate().skip(from) {
            let mut next = [SENTINEL; 4];
            assert_bits_scalar(step_fn(&x, 2, row, &cur, &mut next).unwrap(), exp, name);
            cur = next.to_vec();
        }
        assert_bits(&cur, &ns, name);
        assert!(comp_resume(&x, 2, from, &s, &mut vec![SENTINEL]).is_none());
        let mut cnext = [SENTINEL; 4];
        assert!(comp_step(&x, 2, from, &s, &mut cnext).is_none());
        assert_next_untouched(&cnext, name);
        for forged in [[-1.0, 0.0, 0.0, 0.0], [f64::NEG_INFINITY, 0.0, 0.0, 0.0], [1.0, 1.0, 2.0, 0.0]] {
            let mut out = vec![SENTINEL];
            assert!(resume_fn(&x, 2, from, &forged, &mut out).is_none());
            assert_out_untouched(&out, name);
        }
    }

    // CMO period == 1 fast path: resumes raw NaN state and refuses forged negative state.
    let s1 = raw::cmo_final_state(&x[..from], 1).unwrap();
    assert!(s1[0].is_nan() && !raw::rsi_state_admits(&s1));
    let full1 = raw::cmo(&x, 1);
    let mut out1 = vec![SENTINEL];
    let ns1 = raw::cmo_resume(&x, 1, from, &s1, &mut out1).unwrap();
    assert_bits(&out1[1..], &full1[from..], "raw cmo_resume period=1");
    assert_bits(&ns1, &raw::cmo_final_state(&x, 1).unwrap(), "raw cmo_resume period=1 state");
    assert!(complete::cmo_resume(&x, 1, from, &s1, &mut vec![SENTINEL]).is_none());
    let mut bad_out1 = vec![SENTINEL];
    assert!(raw::cmo_resume(&x, 1, from, &[-1.0, 0.0, 0.0, 0.0], &mut bad_out1).is_none());
    assert_out_untouched(&bad_out1, "raw cmo_resume period=1 forged");

    // StochRSI (.k and .d)
    for is_d in [false, true] {
        let s = raw::stochrsi_final_state(&x[..from], 2, 2, is_d, 2, 0, 0).unwrap();
        assert!(!raw::stochrsi_state_admits(2, is_d, 2, 0, &s));
        let full = if is_d {
            raw::stochrsi_d_sma(&x, 2, 2, 2, 0)
        } else {
            raw::stochrsi_fastk(&x, 2, 2)
        };
        let mut out = vec![SENTINEL];
        assert!(raw::stochrsi_resume(&x, 2, 2, is_d, 2, 0, from, &s, &mut out).is_some());
        assert_bits(&out[1..], &full[from..], "raw stochrsi_resume");
        assert!(complete::stochrsi_resume(&x, 2, 2, is_d, 2, 0, from, &s, &mut vec![SENTINEL]).is_none());
        let mut bad_rsi = s.clone();
        bad_rsi[3] = 150.0; // out of [0, 100]
        let mut out = vec![SENTINEL];
        assert!(raw::stochrsi_resume(&x, 2, 2, is_d, 2, 0, from, &bad_rsi, &mut out).is_none());
        assert_out_untouched(&out, "raw stochrsi out-of-range rsi");
    }
}

/// DM, DI, DX, ADX, and ADXR raw IEEE states resume bit-identically while
/// refusing negative sums, bad scales, and DX/ADX values outside `[0, 100]`.
#[test]
fn directional_family_raw_ieee_states_resume() {
    let h = [10.0, 12.0, 14.0, 13.0, 15.0, 16.0, f64::INFINITY, 17.0];
    let l = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let c = [9.0, 11.0, 13.0, 12.0, 14.0, 15.0, 15.0, 16.0];
    let from = 7;

    // +DM / -DM (use -inf low for -DM so its running sum carries +inf)
    let h_fin = [10.0, 12.0, 14.0, 13.0, 15.0, 16.0, 16.5, 17.0];
    let l_neg = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, f64::NEG_INFINITY, 15.0];
    for (name, hh, ll, full, sp, res, step, comp, comp_step) in [
        (
            "plus_dm",
            &h[..],
            &l[..],
            raw::plus_dm(&h, &l, 2),
            raw::plus_dm_final_state(&h[..from], &l[..from], 2).unwrap(),
            raw::plus_dm_resume as fn(&[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            raw::plus_dm_resume_one as fn(&[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
            complete::plus_dm_resume as fn(&[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            complete::plus_dm_resume_one as fn(&[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
        ),
        (
            "minus_dm",
            &h_fin[..],
            &l_neg[..],
            raw::minus_dm(&h_fin, &l_neg, 2),
            raw::minus_dm_final_state(&h_fin[..from], &l_neg[..from], 2).unwrap(),
            raw::minus_dm_resume,
            raw::minus_dm_resume_one,
            complete::minus_dm_resume,
            complete::minus_dm_resume_one,
        ),
    ] {
        assert!(!raw::dm_state_admits(&sp), "{name}");
        let mut out = vec![SENTINEL];
        let ns = res(hh, ll, 2, from, &sp, &mut out).expect(name);
        assert_bits(&out[1..], &full[from..], name);
        let mut next = [SENTINEL; 3];
        assert_bits_scalar(step(hh, ll, 2, from, &sp, &mut next).unwrap(), full[from], name);
        assert_bits(&next, &ns, name);
        assert!(comp(hh, ll, 2, from, &sp, &mut vec![SENTINEL]).is_none(), "{name}");
        let mut cnext = [SENTINEL; 3];
        assert!(comp_step(hh, ll, 2, from, &sp, &mut cnext).is_none(), "{name}");
        assert_next_untouched(&cnext, name);
        assert!(res(hh, ll, 2, from, &[-1.0, 0.0, 0.0], &mut vec![SENTINEL]).is_none(), "{name}");
    }

    // +DI / -DI
    for (name, full, sdi, res, step, comp, comp_step) in [
        (
            "plus_di",
            raw::plus_di(&h, &l, &c, 2),
            raw::plus_di_final_state(&h[..from], &l[..from], &c[..from], 2).unwrap(),
            raw::plus_di_resume as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            raw::plus_di_resume_one as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
            complete::plus_di_resume as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            complete::plus_di_resume_one as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
        ),
        (
            "minus_di",
            raw::minus_di(&h, &l, &c, 2),
            raw::minus_di_final_state(&h[..from], &l[..from], &c[..from], 2).unwrap(),
            raw::minus_di_resume,
            raw::minus_di_resume_one,
            complete::minus_di_resume,
            complete::minus_di_resume_one,
        ),
    ] {
        assert!(!raw::di_state_admits(&sdi), "{name}");
        let mut out = vec![SENTINEL];
        let ns = res(&h, &l, &c, 2, from, &sdi, &mut out).expect(name);
        assert_bits(&out[1..], &full[from..], name);
        let mut next = [SENTINEL; 5];
        assert_bits_scalar(step(&h, &l, &c, 2, from, &sdi, &mut next).unwrap(), full[from], name);
        assert_bits(&next, &ns, name);
        assert!(comp(&h, &l, &c, 2, from, &sdi, &mut vec![SENTINEL]).is_none(), "{name}");
        assert!(comp_step(&h, &l, &c, 2, from, &sdi, &mut [SENTINEL; 5]).is_none(), "{name}");
        assert!(res(&h, &l, &c, 2, from, &[-1.0, 1.0, 1.0, 0.0, 0.0], &mut vec![SENTINEL]).is_none(), "{name}");
    }

    // DX / ADX
    for (name, full, s, res, step, comp, comp_step) in [
        (
            "dx",
            raw::dx(&h, &l, &c, 2),
            raw::dx_final_state(&h[..from], &l[..from], &c[..from], 2).unwrap(),
            raw::dx_resume as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            raw::dx_resume_one as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
            complete::dx_resume as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            complete::dx_resume_one as fn(&[f64], &[f64], &[f64], usize, usize, &[f64], &mut [f64]) -> Option<f64>,
        ),
        (
            "adx",
            raw::adx(&h, &l, &c, 2),
            raw::adx_final_state(&h[..from], &l[..from], &c[..from], 2).unwrap(),
            raw::adx_resume,
            raw::adx_resume_one,
            complete::adx_resume,
            complete::adx_resume_one,
        ),
    ] {
        assert!(!raw::dx_state_admits(&s));
        let mut out = vec![SENTINEL];
        let ns = res(&h, &l, &c, 2, from, &s, &mut out).expect(name);
        assert_bits(&out[1..], &full[from..], name);
        let mut next = [SENTINEL; 6];
        assert_bits_scalar(step(&h, &l, &c, 2, from, &s, &mut next).unwrap(), full[from], name);
        assert_bits(&next, &ns, name);
        assert!(comp(&h, &l, &c, 2, from, &s, &mut vec![SENTINEL]).is_none());
        assert!(comp_step(&h, &l, &c, 2, from, &s, &mut [SENTINEL; 6]).is_none());
        for bad_prev in [-1.0, 101.0, f64::INFINITY] {
            let mut forged = [1.0, 1.0, 2.0, 0.0, 0.0, bad_prev];
            let mut out = vec![SENTINEL];
            assert!(res(&h, &l, &c, 2, from, &forged, &mut out).is_none());
            assert_out_untouched(&out, name);
            forged[0] = -1.0;
            assert!(res(&h, &l, &c, 2, from, &forged, &mut out).is_none());
        }
    }

    // ADXR
    let sadxr = raw::adxr_final_state(&h[..from], &l[..from], &c[..from], 2).unwrap();
    assert!(!raw::adxr_state_admits(2, &sadxr));
    let full = raw::adxr(&h, &l, &c, 2);
    let mut out = vec![SENTINEL];
    let ns = raw::adxr_resume(&h, &l, &c, 2, from, &sadxr, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw adxr_resume");
    let mut next = [SENTINEL; 7];
    assert_bits_scalar(raw::adxr_resume_one(&h, &l, &c, 2, from, &sadxr, &mut next).unwrap(), full[from], "raw adxr_resume_one");
    assert_bits(&next, &ns, "raw adxr_resume_one next");
    assert!(complete::adxr_resume(&h, &l, &c, 2, from, &sadxr, &mut vec![SENTINEL]).is_none());
    assert!(complete::adxr_resume_one(&h, &l, &c, 2, from, &sadxr, &mut [SENTINEL; 7]).is_none());
    assert!(raw::adxr_resume(&h, &l, &c, 2, from, &[1.0, 1.0, 2.0, 0.0, 0.0, 50.0, 150.0], &mut vec![SENTINEL]).is_none());
}

/// OBV, AD, ADOSC, WAD, PVT, NVI, PVI, KDJ, EFI, ASI, TSI, and Mass Index raw
/// IEEE states resume bit-identically; forged scales/exponents/counts remain refused.
#[test]
fn volume_cumulative_oscillator_and_wide_families_raw_ieee_states_resume() {
    let o = [9.0, f64::NAN, 11.0];
    let h = [11.0, f64::NAN, 13.0];
    let l = [8.0, 9.0, 10.0];
    let c = [10.0, f64::NAN, 12.0];
    let v = [100.0, f64::NAN, 150.0];
    let from = 2;

    // OBV
    let s = raw::obv_final_state(&c[..from], &v[..from]).unwrap();
    assert!(!raw::obv_state_admits(&s));
    let full = raw::obv(&c, &v);
    let mut out = vec![SENTINEL];
    let ns = raw::obv_resume(&c, &v, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw obv_resume");
    let mut next = [SENTINEL; 4];
    assert_bits_scalar(raw::obv_resume_one(&c, &v, from, &s, &mut next).unwrap(), full[from], "raw obv_resume_one");
    assert_bits(&next, &ns, "raw obv_resume_one next");
    assert!(complete::obv_resume(&c, &v, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::obv_resume(&c, &v, from, &[1.0, 2.0, 0.0, 1.0], &mut vec![SENTINEL]).is_none());

    // AD
    let s = raw::ad_final_state(&h[..from], &l[..from], &c[..from], &v[..from]).unwrap();
    assert!(!raw::ad_state_admits(&s));
    let full = raw::ad(&h, &l, &c, &v);
    let mut out = vec![SENTINEL];
    let ns = raw::ad_resume(&h, &l, &c, &v, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw ad_resume");
    let mut next = [SENTINEL; 3];
    assert_bits_scalar(raw::ad_resume_one(&h, &l, &c, &v, from, &s, &mut next).unwrap(), full[from], "raw ad_resume_one");
    assert_bits(&next, &ns, "raw ad_resume_one next");
    assert!(complete::ad_resume(&h, &l, &c, &v, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::ad_resume_one(&h, &l, &c, &v, from, &s, &mut [SENTINEL; 3]).is_none());
    assert!(raw::ad_resume(&h, &l, &c, &v, from, &[1.0, 2.0, 0.0], &mut vec![SENTINEL]).is_none());

    // ADOSC
    let s = raw::adosc_final_state(&h[..from], &l[..from], &c[..from], &v[..from], 1, 2).unwrap();
    assert!(!raw::adosc_state_admits(&s));
    let full = raw::adosc(&h, &l, &c, &v, 1, 2);
    let mut out = vec![SENTINEL];
    assert!(raw::adosc_resume(&h, &l, &c, &v, 1, 2, from, &s, &mut out).is_some());
    assert_bits(&out[1..], &full[from..], "raw adosc_resume");
    assert!(complete::adosc_resume(&h, &l, &c, &v, 1, 2, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::adosc_resume(&h, &l, &c, &v, 1, 2, from, &[1.0, 1.0, 1.0, 2.0, 0.0], &mut vec![SENTINEL]).is_none());

    // WAD
    let s = raw::wad_final_state(&h[..from], &l[..from], &c[..from]).unwrap();
    assert!(!raw::wad_state_admits(&s));
    let full = raw::wad(&h, &l, &c);
    let mut out = vec![SENTINEL];
    let ns = raw::wad_resume(&h, &l, &c, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw wad_resume");
    let mut next = [SENTINEL; 4];
    assert_bits_scalar(raw::wad_resume_one(&h, &l, &c, from, &s, &mut next).unwrap(), full[from], "raw wad_resume_one");
    assert_bits(&next, &ns, "raw wad_resume_one next");
    assert!(complete::wad_resume(&h, &l, &c, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::wad_resume(&h, &l, &c, from, &[1.0, 2.0, 0.0, 1.0], &mut vec![SENTINEL]).is_none());

    // PVT / NVI / PVI (prior close / volume non-finite in raw mode)
    let s = raw::pvt_final_state(&c[..from], &v[..from]).unwrap();
    assert!(!raw::pvt_state_admits(&s));
    let full = raw::pvt(&c, &v);
    let mut out = vec![SENTINEL];
    let ns = raw::pvt_resume(&c, &v, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw pvt_resume");
    let mut next = [SENTINEL; 4];
    assert_bits_scalar(raw::pvt_resume_one(&c, &v, from, &s, &mut next).unwrap(), full[from], "raw pvt_resume_one");
    assert_bits(&next, &ns, "raw pvt_resume_one next");
    assert!(complete::pvt_resume(&c, &v, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::pvt_resume(&c, &v, from, &[0.0, 2.0, 0.0, 1.0], &mut vec![SENTINEL]).is_none());

    for (name, full, s, res, step, comp, comp_step) in [
        (
            "nvi",
            raw::nvi(&c, &v),
            raw::nvi_final_state(&c[..from], &v[..from]).unwrap(),
            raw::nvi_resume as fn(&[f64], &[f64], usize, &[f64; 5], &mut Vec<f64>) -> Option<Vec<f64>>,
            raw::nvi_resume_one as fn(&[f64], &[f64], usize, &[f64], &mut [f64]) -> Option<f64>,
            complete::nvi_resume as fn(&[f64], &[f64], usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>,
            complete::nvi_resume_one as fn(&[f64], &[f64], usize, &[f64], &mut [f64]) -> Option<f64>,
        ),
        (
            "pvi",
            raw::pvi(&c, &v),
            raw::pvi_final_state(&c[..from], &v[..from]).unwrap(),
            raw::pvi_resume,
            raw::pvi_resume_one,
            complete::pvi_resume,
            complete::pvi_resume_one,
        ),
    ] {
        assert_eq!(s.len(), 5, "{name}: captured width");
        assert!(!raw::volume_index_state_admits(&s));
        let mut out = vec![SENTINEL];
        let ns = res(&c, &v, from, s.as_slice().try_into().unwrap(), &mut out).expect(name);
        assert_eq!(ns.len(), 5, "{name}: bulk state width");
        assert_bits(&out[..1], &[SENTINEL], name);
        assert_bits(&out[1..], &full[from..], name);
        let mut next = [SENTINEL; 5];
        assert_bits_scalar(step(&c, &v, from, &s, &mut next).unwrap(), full[from], name);
        assert_bits(&next, &ns, name);
        let mut refused = vec![SENTINEL];
        assert!(comp(&c, &v, from, &s, &mut refused).is_none());
        assert_bits(&refused, &[SENTINEL], name);
        let mut refused_next = [SENTINEL; 5];
        assert!(comp_step(&c, &v, from, &s, &mut refused_next).is_none());
        assert_bits(&refused_next, &[SENTINEL; 5], name);
    }

    // KDJ
    for (want_d, line, full) in [
        (false, raw::KdjLine::K, raw::kdj_k(&h, &l, &c, 2, 2, 50.0)),
        (true, raw::KdjLine::D, raw::kdj_d(&h, &l, &c, 2, 2, 2, 50.0)),
        (true, raw::KdjLine::J, raw::kdj_j(&h, &l, &c, 2, 2, 2, 50.0)),
    ] {
        let s = raw::kdj_final_state(&h[..from], &l[..from], &c[..from], 2, 2, 2, 50.0, want_d).unwrap();
        assert!(!raw::kdj_state_admits(want_d, &s));
        let mut out = vec![SENTINEL];
        assert!(raw::kdj_resume(&h, &l, &c, 2, 2, 2, line, from, &s, &mut out).is_some());
        assert_bits(&out[1..], &full[from..], "raw kdj_resume");
        assert!(complete::kdj_resume(&h, &l, &c, 2, 2, 2, line, from, &s, &mut vec![SENTINEL]).is_none());
    }

    // EFI (needs one finite force bar to seed before the NaN bar)
    let ce = [10.0, 11.0, f64::NAN, 12.0];
    let ve = [100.0, 110.0, f64::NAN, 150.0];
    let from_e = 3;
    let s = raw::efi_final_state(&ce[..from_e], &ve[..from_e], 1).unwrap();
    assert!(!raw::efi_state_admits(&s));
    let full = raw::efi(&ce, &ve, 1);
    let mut out = vec![SENTINEL];
    let ns = raw::efi_resume(&ce, &ve, 1, from_e, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from_e..], "raw efi_resume");
    let mut next = [SENTINEL; 4];
    assert_bits_scalar(raw::efi_resume_one(&ce, &ve, 1, from_e, &s, &mut next).unwrap(), full[from_e], "raw efi_resume_one");
    assert_bits(&next, &ns, "raw efi_resume_one next");
    assert!(complete::efi_resume(&ce, &ve, 1, from_e, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::efi_resume(&ce, &ve, 1, from_e, &[1.5, 500.0, 0.0, 10.0], &mut vec![SENTINEL]).is_none());
    assert!(raw::efi_resume(&ce, &ve, 1, from_e, &[0.5, 2048.0, 0.0, 10.0], &mut vec![SENTINEL]).is_none());

    // ASI
    let s = raw::asi_final_state(&o[..from], &h[..from], &l[..from], &c[..from], 3.0).unwrap();
    assert!(!raw::asi_state_admits(&s));
    let full = raw::asi(&o, &h, &l, &c, 3.0);
    let mut out = vec![SENTINEL];
    let ns = raw::asi_resume(&o, &h, &l, &c, 3.0, from, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw asi_resume");
    let mut next = [SENTINEL; 4];
    assert_bits_scalar(raw::asi_resume_one(&o, &h, &l, &c, 3.0, from, &s, &mut next).unwrap(), full[from], "raw asi_resume_one");
    assert_bits(&next, &ns, "raw asi_resume_one next");
    assert!(complete::asi_resume(&o, &h, &l, &c, 3.0, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::asi_resume(&o, &h, &l, &c, 3.0, from, &[1.5, 500.0, 10.0, 9.0], &mut vec![SENTINEL]).is_none());

    // TSI
    let ct = [10.0, 12.0, 11.0, f64::NAN, 13.0];
    let s = raw::tsi_final_state(&ct[..4], 1, 1).unwrap();
    assert!(!raw::tsi_state_admits(&s));
    let full = raw::tsi(&ct, 1, 1);
    let mut out = vec![SENTINEL];
    let ns = raw::tsi_resume(&ct, 1, 1, 4, s.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_bits(&out[1..], &full[4..], "raw tsi_resume");
    let mut next = [SENTINEL; 7];
    assert_bits_scalar(raw::tsi_resume_one(&ct, 1, 1, 4, &s, &mut next).unwrap(), full[4], "raw tsi_resume_one");
    assert_bits(&next, &ns, "raw tsi_resume_one next");
    assert!(complete::tsi_resume(&ct, 1, 1, 4, &s, &mut vec![SENTINEL]).is_none());
    assert!(raw::tsi_resume(&ct, 1, 1, 4, &[1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 10.0], &mut vec![SENTINEL]).is_none());
    assert!(raw::tsi_resume(&ct, 1, 1, 4, &[1.0, 1.0, 1.0, 1.0, 513.0, 0.0, 10.0], &mut vec![SENTINEL]).is_none());

    // Mass Index: EMA9 cascade needs 17 bars to seed + n=3 rolling sum => 20 bars before NaN.
    let mut hm: Vec<f64> = (0..22).map(|i| 12.0 + (i % 3) as f64).collect();
    let lm = vec![10.0; 22];
    hm[20] = f64::NAN;
    let s = raw::mass_index_final_state(&hm[..21], &lm[..21], 3, 0).unwrap();
    assert!(!raw::mass_index_state_admits(3, &s));
    let full = raw::mass_index(&hm, &lm, 3, 0);
    let mut out = vec![SENTINEL];
    let ns = raw::mass_index_resume(&hm, &lm, 3, 21, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[21..], "raw mass_index_resume");
    let mut next = vec![SENTINEL; s.len()];
    assert_bits_scalar(raw::mass_index_resume_one(&hm, &lm, 3, 21, &s, &mut next).unwrap(), full[21], "raw mass_index_resume_one");
    assert_bits(&next, &ns, "raw mass_index_resume_one next");
    assert!(complete::mass_index_resume(&hm, &lm, 3, 21, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::mass_index_resume_one(&hm, &lm, 3, 21, &s, &mut vec![SENTINEL; s.len()]).is_none());
    // Mass Index uses Order::AddReadDrop (max bad = n - 1): bad == n must be refused everywhere.
    let mut clean_h = hm.clone();
    clean_h[20] = 13.0;
    let mut bad_count = raw::mass_index_final_state(&clean_h[..21], &lm[..21], 3, 0).unwrap();
    bad_count[6] = 3.0; // bad == n (exceeds AddReadDrop max n - 1 = 2)
    assert!(!raw::mass_index_state_admits(3, &bad_count));
    assert!(raw::mass_index_resume(&clean_h[..21], &lm[..21], 3, 21, &bad_count, &mut vec![SENTINEL]).is_none());
    assert!(raw::mass_index_resume(&clean_h, &lm, 3, 21, &bad_count, &mut vec![SENTINEL]).is_none());
    assert!(raw::mass_index_resume_one(&clean_h, &lm, 3, 21, &bad_count, &mut vec![SENTINEL; bad_count.len()]).is_none());
}

/// SAR, SAREXT, Hilbert (core / dcphase / sine / trendline / trendmode), and
/// MAMA / FAMA raw IEEE states resume bit-identically while preserving every
/// direction, exponent, ring-cursor, cycle-range, and scale invariant.
#[test]
fn sar_hilbert_and_mama_raw_ieee_states_resume() {
    // SAR & SAREXT
    let h = [10.0, 12.0, f64::NAN, 14.0];
    let l = [8.0, 9.0, 10.0, 11.0];
    let from = 3;

    let s = raw::sar_final_state(&h[..from], &l[..from], 0.02, 0.2).unwrap();
    assert!(!raw::sar_state_admits(&s));
    let full = raw::sar(&h, &l, 0.02, 0.2);
    let mut out = vec![SENTINEL];
    let ns = raw::sar_resume(&h, &l, 0.02, 0.2, from, &s, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw sar_resume");
    let mut next = [SENTINEL; 6];
    assert_bits_scalar(raw::sar_resume_one(&h, &l, 0.02, 0.2, from, &s, &mut next).unwrap(), full[from], "raw sar_resume_one");
    assert_bits(&next, &ns, "raw sar_resume_one next");
    assert!(complete::sar_resume(&h, &l, 0.02, 0.2, from, &s, &mut vec![SENTINEL]).is_none());
    assert!(complete::sar_resume_one(&h, &l, 0.02, 0.2, from, &s, &mut [SENTINEL; 6]).is_none());
    for bad_dir in [-1.0, 2.0, f64::NAN] {
        let mut forged = s.clone();
        forged[0] = bad_dir;
        assert!(raw::sar_resume(&h, &l, 0.02, 0.2, from, &forged, &mut vec![SENTINEL]).is_none());
    }

    let se = raw::sarext_final_state(&h[..from], &l[..from], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2).unwrap();
    assert!(!raw::sarext_state_admits(&se));
    let full = raw::sarext(&h, &l, 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2);
    let mut out = vec![SENTINEL];
    let ns = raw::sarext_resume(&h, &l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, &se, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw sarext_resume");
    let mut next = [SENTINEL; 7];
    assert_bits_scalar(
        raw::sarext_resume_one(&h, &l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, &se, &mut next).unwrap(),
        full[from],
        "raw sarext_resume_one",
    );
    assert_bits(&next, &ns, "raw sarext_resume_one next");
    assert!(complete::sarext_resume(&h, &l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, &se, &mut vec![SENTINEL]).is_none());
    assert!(complete::sarext_resume_one(&h, &l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, &se, &mut [SENTINEL; 7]).is_none());
    for bad_dir in [-1.0, 2.0, 500.0, f64::NAN] {
        let mut forged = se.clone();
        forged[0] = bad_dir;
        assert!(raw::sarext_resume(&h, &l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, &forged, &mut vec![SENTINEL]).is_none());
    }

    // Hilbert family + MAMA/FAMA: 70 bars so every Hilbert output is past warm-up, NaN at bar 67.
    let mut price: Vec<f64> = (0..70).map(|i| 100.0 + ((i % 7) as f64) * 1.5 - ((i % 3) as f64)).collect();
    price[67] = f64::NAN;
    let from = 68;

    let core = raw::ht_core_state(&price[..from]).unwrap();
    assert!(!raw::ht_core_state_admits(&core));
    let full = raw::ht_dcperiod(&price);
    let mut out = vec![SENTINEL];
    let ns = raw::ht_dcperiod_resume(&price, from, &core, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw ht_dcperiod_resume");
    let mut next = vec![SENTINEL; core.len()];
    assert_bits_scalar(raw::ht_dcperiod_resume_one(&price, from, &core, &mut next).unwrap(), full[from], "raw ht_dcperiod_resume_one");
    assert_bits(&next, &raw::ht_core_state(&price[..=from]).unwrap(), "raw ht_dcperiod_resume_one next");
    assert_bits(&ns, &raw::ht_core_state(&price).unwrap(), "raw ht_dcperiod final state");
    assert!(complete::ht_dcperiod_resume(&price, from, &core, &mut vec![SENTINEL]).is_none());
    assert!(complete::ht_dcperiod_resume_one(&price, from, &core, &mut vec![SENTINEL; core.len()]).is_none());
    // Out-of-range period (> 50 or ±inf) and bad ring cursor remain refused in raw mode.
    for (idx, bad) in [(3, 3.0), (4, 2.0), (45, 51.0), (46, f64::INFINITY)] {
        let mut forged = core.clone();
        forged[idx] = bad;
        assert!(raw::ht_dcperiod_resume(&price, from, &forged, &mut vec![SENTINEL]).is_none());
    }

    let mut out = vec![SENTINEL];
    assert!(raw::ht_phasor_resume(&price, false, from, &core, &mut out).is_some());
    assert_bits(&out[1..], &raw::ht_phasor_line(&price, false)[from..], "raw ht_phasor_resume");
    assert!(complete::ht_phasor_resume(&price, false, from, &core, &mut vec![SENTINEL]).is_none());

    let dc = raw::ht_dcphase_state(&price[..from]).unwrap();
    assert!(!raw::ht_dcphase_state_admits(&dc));
    let mut out = vec![SENTINEL];
    assert!(raw::ht_dcphase_resume(&price, from, &dc, &mut out).is_some());
    assert_bits(&out[1..], &raw::ht_dcphase(&price)[from..], "raw ht_dcphase_resume");
    assert!(complete::ht_dcphase_resume(&price, from, &dc, &mut vec![SENTINEL]).is_none());
    let mut out = vec![SENTINEL];
    assert!(raw::ht_sine_resume(&price, false, from, &dc, &mut out).is_some());
    assert_bits(&out[1..], &raw::ht_sine(&price).0[from..], "raw ht_sine_resume");
    assert!(complete::ht_sine_resume(&price, false, from, &dc, &mut vec![SENTINEL]).is_none());

    let tl = raw::ht_trendline_state(&price[..from]).unwrap();
    assert!(!raw::ht_trendline_state_admits(&tl));
    let mut out = vec![SENTINEL];
    assert!(raw::ht_trendline_resume(&price, from, &tl, &mut out).is_some());
    assert_bits(&out[1..], &raw::ht_trendline(&price)[from..], "raw ht_trendline_resume");
    assert!(complete::ht_trendline_resume(&price, from, &tl, &mut vec![SENTINEL]).is_none());

    let tm = raw::ht_trendmode_state(&price[..from]).unwrap();
    assert!(!raw::ht_trendmode_state_admits(&tm));
    let mut out = vec![SENTINEL];
    assert!(raw::ht_trendmode_resume(&price, from, &tm, &mut out).is_some());
    assert_bits(&out[1..], &raw::ht_trendmode(&price)[from..], "raw ht_trendmode_resume");
    assert!(complete::ht_trendmode_resume(&price, from, &tm, &mut vec![SENTINEL]).is_none());
    let mut forged_tm = tm.clone();
    let tm_len = forged_tm.len();
    forged_tm[tm_len - 2] = 2.0; // sine outside [-1, 1]
    assert!(raw::ht_trendmode_resume(&price, from, &forged_tm, &mut vec![SENTINEL]).is_none());

    let mama = raw::mama_state(&price[..from], 0.5, 0.05).unwrap();
    assert!(!raw::mama_state_admits(&mama));
    let full = raw::mama_line(&price, 0.5, 0.05, false);
    let mut out = vec![SENTINEL];
    let ns = raw::mama_resume(&price, 0.5, 0.05, false, from, &mama, &mut out).unwrap();
    assert_bits(&out[1..], &full[from..], "raw mama_resume");
    let mut next = vec![SENTINEL; mama.len()];
    assert_bits_scalar(raw::mama_resume_one(&price, 0.5, 0.05, false, from, &mama, &mut next).unwrap(), full[from], "raw mama_resume_one");
    assert_bits(&ns, &raw::mama_state(&price, 0.5, 0.05).unwrap(), "raw mama_resume final");
    assert!(complete::mama_resume(&price, 0.5, 0.05, false, from, &mama, &mut vec![SENTINEL]).is_none());
    assert!(complete::mama_resume_one(&price, 0.5, 0.05, false, from, &mama, &mut vec![SENTINEL; mama.len()]).is_none());
    let mut forged_mama = mama.clone();
    *forged_mama.last_chunk_mut::<2>().unwrap() = [32.0, 0.0]; // scale not in {-64, 0, 64}
    assert!(raw::mama_resume(&price, 0.5, 0.05, false, from, &forged_mama, &mut vec![SENTINEL]).is_none());
}
