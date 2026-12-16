use crate::raw::raw_tests::kernel_contract_matrix::{capture_average_steps};
use super::*;
use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words, capture_words_with, workspace};
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::{IndicatorCodec, IndicatorKernel};

#[test]
fn cascade_spans_publish_exact_anchor_and_terminal_states() {
    let data: Vec<_> = (0..200).map(|i| 100.0 + (i as f64 / 7.0).sin()).collect();
    let dc = col(&data);
    let opt = prop_options();
    let ws = workspace();
    for triple in [false, true] {
        let stage = super::super::MaStage::new(5, if triple { 4 } else { 3 }).unwrap();
        let k = IndicatorKernel::MovingAverage(stage);
        let codec = IndicatorCodec::new(k.clone(), opt).unwrap();
        let pass = codec.capture_pass(&[&dc], 0, 0..data.len(), &[33, 100], &ws).unwrap();
        let expected = if triple {
            values(prod::tema(&dc, 5, opt, &mut budget()).unwrap())
        } else {
            values(prod::dema(&dc, 5, opt, &mut budget()).unwrap())
        };
        assert!(values(pass.values).iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()));
        let state = |end| capture_words(k.clone(), &[&data[..end]], 0).unwrap();
        assert_eq!(pass.after, state(200));
        assert_eq!(pass.before, state(199));
        assert_eq!(pass.points.at(33), Some(state(33).as_slice()));
        assert_eq!(pass.points.at(100), Some(state(100).as_slice()));
    }
}

/// The fused TRIMA pass publishes, at every row — the warm-up rows included — the
/// state the step builds: a row that has no inner mean yet is missing in the ring of
/// inner means, as the step leaves it, so a resume from it counts that row out of
/// its window when it leaves.
#[test]
fn the_fused_trima_pass_publishes_the_states_the_step_builds() {
    let data: Vec<_> = (0..60).map(|i| 100.0 + 9.0 * (i as f64 / 3.0).sin() + (i % 4) as f64).collect();
    let dc = col(&data);
    let opt = prop_options();
    let ws = workspace();
    let bits = |v: &[f64]| v.iter().map(|x| if x.is_nan() { None } else { Some(x.to_bits()) }).collect::<Vec<_>>();
    for period in [2, 5, 8, 9, 16] {
        let stage = super::super::MaStage::new(period, 5).unwrap();
        let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), opt).unwrap();
        let marks: Vec<usize> = (1..data.len()).collect();
        let pass = codec.capture_pass(&[&dc], 3, 0..data.len(), &marks, &ws).unwrap();
        let pass_vals = values(pass.values);
        assert_eq!(bits(&pass_vals), bits(&values(prod::trima(&dc, period, 3, opt, &mut budget()).unwrap())));
        for end in 1..=data.len() {
            let stepped = capture_words_with(IndicatorKernel::MovingAverage(stage), opt, &[&data[..end]], 3).unwrap();
            let published = match end {
                e if e == data.len() => pass.after.as_slice(),
                e if e + 1 == data.len() => pass.before.as_slice(),
                e => pass.points.at(3 + e).unwrap(),
            };
            assert_eq!(bits(published), bits(&stepped), "period {period}: the state after {end} rows");
        }
        // and a state published inside the warm-up continues like the stepped one
        let mut state = codec.restore(pass.points.at(3 + period / 2 + 1).unwrap(), &ws).unwrap();
        for (row, want) in pass_vals.iter().enumerate().skip(period / 2 + 1) {
            let crate::resume::StepOutcome::Value(got) = codec.advance_row(&mut state, 3 + row, &[Some(data[row])], crate::Clock::Observations, &ws).unwrap() else { panic!() };
            let got = got.unwrap_or(f64::NAN);
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "period {period} row {row}");
        }
        let mut final_words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut final_words).unwrap();
        assert_eq!(bits(&final_words), bits(&pass.after), "period {period}: the resumed state");
    }
}

#[test]
fn a_trima_checkpoint_without_the_numerator_is_declined() {
    let data = [1.0; 16];
    let stage = super::super::MaStage::new(5, 5).unwrap();
    let spill = volas_numeric::SpillBudget::new(1 << 20);
    let mut checkpoint = capture_average_steps(&stage, 15, 0, |j| data[j], &spill).unwrap();
    checkpoint.truncate(3 * kernels::SMA_STATE);
    let mut next = [42.0; TRIMA_STATE_WORDS];
    assert!(!stage.admits_state(&checkpoint));
    assert_eq!(stage.step(15, |j| data[j], &checkpoint, &mut next, &spill).unwrap(), None);
    assert_eq!(next, [42.0; TRIMA_STATE_WORDS]);
}

/// The delayed slide of a carried state names the window of inner means leaving the
/// outer window. One claiming that window clean before the rows can fill it (the delayed
/// series is missing for its first `b − 1` rows, so a slide over it counts them) contradicts
/// the rows it slid over: the step declines it, never a window start wrapped below row 0.
#[test]
fn a_trima_state_whose_delayed_slide_claims_a_clean_window_before_its_rows_is_declined() {
    let data: Vec<_> = (0..20).map(|i| 100.0 + i as f64).collect();
    for period in [5, 6, 9] {
        let stage = super::super::MaStage::new(period, 5).unwrap();
        let (a, b) = trima_windows(period);
        let spill = volas_numeric::SpillBudget::new(1 << 20);
        for row in b..a + b - 1 {
            let own = capture_average_steps(&stage, row, 0, |j| data[j], &spill).unwrap();
            let lag = 2 * kernels::SMA_STATE;
            assert!(own[lag + 2] > 0.0, "period {period} row {row}: its own slide counts the missing rows");
            let mut forged = own.clone();
            // a sum no mean of its words gives, so the mean is re-read from the window's rows
            forged[lag..lag + 3].copy_from_slice(&[f64::INFINITY, 0.0, 0.0]);
            let mut next = own.clone();
            assert_eq!(stage.step(row, |j| data[j], &forged, &mut next, &spill).unwrap(), None, "period {period} row {row}");
            assert!(stage.step(row, |j| data[j], &own, &mut next, &spill).unwrap().is_some(), "period {period} row {row}");
        }
    }
}

/// When an inner SMA window needs 3+ non-overlapping words, its serialized lag slide
/// carries `comp = NaN`. Stepping past the row where that inner window leaves the outer
/// window must re-sum it with the same rule as when it entered, leaving zero residual.
#[test]
fn trima_step_resumes_inexact_three_word_inner_window_without_residual() {
    let win5 = [
        f64::from_bits(0x4358_0000_0000_0000), // 1.5 * 2^54
        f64::from_bits(0x3ff0_0000_0000_0001), // 1.0 + 2^-52
        f64::from_bits(0xbc30_0000_0000_0000), // -2^-60
        -1.5,
        -3.0,
    ];
    let mut data = vec![0.0; 5];
    data.extend_from_slice(&win5);
    data.extend(std::iter::repeat_n(0.0, 25));

    let stage = super::super::MaStage::new(10, 5).unwrap();
    let batch = values(prod::trima(&col(&data), 10, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(batch[34].to_bits(), 0.0_f64.to_bits());

    let spill = volas_numeric::SpillBudget::new(1 << 20);
    // Resume from k=11 (before win5 leaves outer window) and k=15 (right when s_lag holds win5).
    for split in [11usize, 15] {
        let mut state = capture_average_steps(&stage, split, 0, |j| data[j], &spill).unwrap();
        let mut next = state.clone();
        for (row, &want) in batch.iter().enumerate().skip(split) {
            let got = stage.step(row, |j| data[j], &state, &mut next, &spill).unwrap().unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "split={split} row={row}: got={got:?} want={want:?}");
            std::mem::swap(&mut state, &mut next);
        }
    }

    // Also check IndicatorCodec::capture_pass at len=16.
    let dc = col(&data);
    let ws = workspace();
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), prop_options()).unwrap();
    let pass = codec.capture_pass(&[&dc], 0, 0..16, &[], &ws).unwrap();
    let mut state = codec.restore(&pass.after, &ws).unwrap();
    for (row, &want) in batch.iter().enumerate().skip(16) {
        let crate::resume::StepOutcome::Value(got) = codec.advance_row(&mut state, row, &[Some(data[row])], crate::Clock::Observations, &ws).unwrap() else { panic!() };
        assert_eq!(got.unwrap_or(f64::NAN).to_bits(), want.to_bits(), "pass.after row={row}: got={got:?} want={want:?}");
    }
}

#[test]
fn trima_compact_and_wide_checkpoints_resume_through_a_subnormal_tail() {
    let period = 16;
    let stage = super::super::MaStage::new(period, 5).unwrap();
    let tiny = f64::from_bits(1);
    let mut data = vec![1.0; 3 * period];
    data[period] = f64::from_bits((1023 + 500) << 52);
    data[period + 1] = tiny;
    data[period + 2..].fill(3.0 * tiny);

    let dc = col(&data);
    let ws = workspace();
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), prop_options()).unwrap();
    let marks = [period, period + 2, 2 * period + 2];
    let pass = codec.capture_pass(&[&dc], 0, 0..data.len(), &marks, &ws).unwrap();
    let pass_vals = values(pass.values);
    assert_eq!(pass_vals.last().unwrap().to_bits(), (3.0 * tiny).to_bits());

    for mark in marks {
        let mut state = codec.restore(pass.points.at(mark).unwrap(), &ws).unwrap();
        for (row, want) in pass_vals.iter().enumerate().skip(mark) {
            let crate::resume::StepOutcome::Value(got) = codec.advance_row(&mut state, row, &[Some(data[row])], crate::Clock::Observations, &ws).unwrap() else { panic!() };
            assert_eq!(got.unwrap_or(f64::NAN).to_bits(), want.to_bits(), "mark {mark}, row {row}");
        }
        let mut final_words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut final_words).unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| if x.is_nan() { None } else { Some(x.to_bits()) }).collect::<Vec<_>>();
        assert_eq!(bits(&final_words), bits(&pass.after));
    }
}
