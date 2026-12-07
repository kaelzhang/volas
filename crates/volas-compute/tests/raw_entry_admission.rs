//! Public raw entries reject unpaired columns and mis-sized outputs before
//! they write to anything the caller owns.

use volas_compute::raw::indicators as ind;
use volas_core::VolasError;
use volas_numeric::wide::Wide;

const SENTINEL: f64 = 123.25;

#[test]
fn a_finite_oscillator_rejects_unpaired_columns_without_writing() {
    // SMA(1) against SMA(2) of 1, 3, 5: slow is NaN, 2, 4.
    let data = [1.0, 3.0, 5.0];
    let (fast, slow) = (ind::MaStage::new(1, 0).unwrap(), ind::MaStage::new(2, 0).unwrap());
    let slow_values = [f64::NAN, 2.0, 4.0];
    for (data_len, fast_len, slow_len) in [(3, 2, 3), (3, 3, 2), (3, 0, 3)] {
        for within_band in [false, true] {
            let mut out = vec![SENTINEL; fast_len];
            let result = ind::finite_ppo_in_place(
                &data[..data_len], &mut out, &slow_values[..slow_len], fast, slow, true, within_band,
            );
            assert!(matches!(result, Err(VolasError::Shape(_))), "{data_len}/{fast_len}/{slow_len}");
            assert_eq!(out, vec![SENTINEL; fast_len], "{data_len}/{fast_len}/{slow_len}");
        }
    }
    let mut out = data;
    ind::finite_ppo_in_place(&data, &mut out, &slow_values, fast, slow, true, false).unwrap();
    assert!(out[0].is_nan());
    assert_eq!(out[1..], [50.0, 25.0]);
}

#[test]
fn a_percent_oscillator_rejects_unpaired_columns_without_writing() {
    for (fast_len, slow_len) in [(2, 3), (3, 2)] {
        for bounded in [false, true] {
            let mut fast = vec![SENTINEL; fast_len];
            let result = ind::percent_oscillator_in_place(&mut fast, &[4.0; 3][..slow_len], bounded);
            assert!(matches!(result, Err(VolasError::Shape(_))));
            assert_eq!(fast, vec![SENTINEL; fast_len]);
        }
    }
    // (6 - 4) / 4 = 50 %.
    let mut fast = [6.0];
    ind::percent_oscillator_in_place(&mut fast, &[4.0], true).unwrap();
    assert_eq!(fast, [50.0]);
}

#[test]
fn a_recursive_line_step_rejects_mis_sized_scale_words_before_writing() {
    // A fresh EMA, DEMA and KAMA chained state at the plain scale. EMA and
    // DEMA carry the two scale words; KAMA(3) also carries five overflow words.
    for (matype, words) in [(1, 2), (3, 2), (6, 7)] {
        let stage = ind::MaStage::new(3, matype).unwrap();
        let state = stage.chained_initial(10, 0).unwrap();
        let extra = vec![0.0; stage.recursive_scale_words()];
        assert_eq!(extra.len(), words);
        for (line, wide) in [(Some(1.0), None), (None, Some(Wide::of(1.0)))] {
            for width in [0, 1, words - 1, words + 1] {
                for next_len in [state.len(), state.len() + 1] {
                    let mut next = vec![SENTINEL; next_len];
                    let mut next_extra = vec![SENTINEL; width];
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        stage.step_recursive_line(0, line, || wide, false, &state, &extra, &mut next, &mut next_extra)
                    }));
                    let case = format!("matype {matype}, line {line:?}, extra {width}, next {next_len}");
                    assert!(matches!(result, Ok(None)), "{case}");
                    assert_eq!(next, vec![SENTINEL; next_len], "{case}");
                    assert_eq!(next_extra, vec![SENTINEL; width], "{case}");
                }
            }
            for short in [&extra[..words - 1], &[][..]] {
                let mut next = vec![SENTINEL; state.len()];
                let mut next_extra = vec![SENTINEL; words];
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stage.step_recursive_line(0, line, || wide, false, &state, short, &mut next, &mut next_extra)
                }));
                assert!(matches!(result, Ok(None)), "matype {matype}: scale of {}", short.len());
                assert_eq!(next, vec![SENTINEL; state.len()]);
                assert_eq!(next_extra, vec![SENTINEL; words]);
            }
            let mut next = vec![SENTINEL; state.len()];
            let mut next_extra = vec![SENTINEL; words];
            let result = stage.step_recursive_line(0, line, || wide, false, &state, &extra, &mut next, &mut next_extra);
            assert!(result.is_some(), "matype {matype}, line {line:?}");
        }
    }
}
