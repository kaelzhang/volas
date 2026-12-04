//! A moving-average stage stepped one row at a time from its initial state — through its
//! warm-up, its seed and its steady recursion — gives the batch average bit for bit, by
//! both its own step and its step over a series produced one row at a time; on ordinary
//! prices and on prices whose changes overflow (KAMA's wide efficiency, its inexact
//! change sums). The KAMA period bank continues every period of such prices as that
//! period's own batch average over its rows does.

use volas_compute::raw::indicators as ind;

fn ordinary() -> Vec<f64> {
    (0..80).map(|i| 100.0 + (i as f64 * 0.37).sin() * 5.0 + (i % 7) as f64).collect()
}

/// Prices whose changes overflow and whose change sums lose exactness.
fn extreme() -> Vec<f64> {
    (0..80).map(|i| match i % 5 {
        0 => 1.5e308,
        1 => -1.5e308,
        2 => 1.0 + i as f64,
        3 => 1e-300,
        _ => 7e307,
    }).collect()
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn every_stage_steps_to_its_batch_average() {
    let mut faults = Vec::new();
    for (name, data) in [("ordinary", ordinary()), ("extreme", extreme())] {
        for matype in 0..=8 {
            for period in [2, 3, 5] {
                let stage = ind::MaStage::new(period, matype).unwrap();
                let want = ind::generic_ma(&data, period, matype, 0);
                let term = |i: usize| data[i];
                let (mut own, mut chained) = (stage.initial(data.len(), 0).unwrap(), stage.chained_initial(data.len(), 0).unwrap());
                for row in 0..data.len() {
                    let mut next = vec![0.0; own.len()];
                    let got = stage.step(row, term, &own, &mut next);
                    if !got.is_some_and(|v| same(v, want[row])) {
                        faults.push(format!("{name} ma({period}, {matype}).step at {row}: {got:?} != {}", want[row]));
                        break;
                    }
                    own = next;
                    let mut next = vec![0.0; chained.len()];
                    let got = stage.step_chained(row, data[row], &chained, &mut next);
                    if !got.is_some_and(|v| same(v, want[row])) {
                        faults.push(format!("{name} ma({period}, {matype}).step_chained at {row}: {got:?} != {}", want[row]));
                        break;
                    }
                    chained = next;
                }
            }
        }
    }
    assert!(faults.is_empty(), "{} stage step(s) left the batch average:\n{}", faults.len(), faults.join("\n"));
}

#[test]
fn the_kama_bank_continues_overflowing_changes_as_each_period() {
    let data = extreme();
    let (lo, hi) = (2, 6);
    let stage = ind::MaStage::new(hi, 6).unwrap();
    let mut words = vec![0.0; 3 * (hi - lo + 1)];
    stage.advance_periods(lo, &data, None, &mut words).unwrap();
    // each period starts where its lookback ends with the bank's: `hi - period` rows in
    for (i, period) in (lo..=hi).enumerate() {
        let want = *ind::generic_ma(&data[hi - period..], period, 6, 0).last().unwrap();
        assert!(same(words[3 * i], want), "kama:{period}: {} != {want}", words[3 * i]);
    }
}

fn assert_kama_bank_matches_final_states(
    label: &str,
    lo: usize,
    hi: usize,
    data: &[f64],
    split: usize,
    hi_vol_at_split: [f64; 2],
    hi_vol_at_end: [f64; 2],
) {
    let stage = ind::MaStage::new(hi, 6).unwrap();
    let lanes = hi - lo + 1;
    let mut single = vec![0.0; 3 * lanes];
    stage.advance_periods(lo, data, None, &mut single).unwrap();

    let mut stepped = vec![0.0; 3 * lanes];
    stage.advance_periods(lo, &data[..split], None, &mut stepped).unwrap();
    for (i, period) in (lo..=hi).enumerate() {
        let want = ind::kama_final_state(&data[hi - period..split], period, 0).unwrap();
        let got = &stepped[3 * i..3 * i + 3];
        assert!(
            got.iter().zip(&want).all(|(&a, &b)| same(a, b)),
            "{label} split={split} period={period}: {got:?} != {want:?}",
        );
    }
    let hi_at_split = &stepped[3 * (lanes - 1) + 1..3 * lanes];
    assert!(
        hi_at_split.iter().zip(hi_vol_at_split).all(|(&a, b)| same(a, b)),
        "{label} split={split} expected hi vol {hi_vol_at_split:?}, got {hi_at_split:?}",
    );

    stage.advance_periods(lo, data, Some(split), &mut stepped).unwrap();
    for (i, period) in (lo..=hi).enumerate() {
        let want = ind::kama_final_state(&data[hi - period..], period, 0).unwrap();
        let got_single = &single[3 * i..3 * i + 3];
        let got_stepped = &stepped[3 * i..3 * i + 3];
        assert!(
            got_single.iter().zip(&want).all(|(&a, &b)| same(a, b)),
            "{label} full period={period}: {got_single:?} != {want:?}",
        );
        assert!(
            got_stepped.iter().zip(&want).all(|(&a, &b)| same(a, b)),
            "{label} resumed period={period}: {got_stepped:?} != {want:?}",
        );
    }
    let hi_at_end = &stepped[3 * (lanes - 1) + 1..3 * lanes];
    assert!(
        hi_at_end.iter().zip(hi_vol_at_end).all(|(&a, b)| same(a, b)),
        "{label} end expected hi vol {hi_vol_at_end:?}, got {hi_at_end:?}",
    );
}

#[test]
fn the_kama_bank_publishes_canonical_volatility_words_matching_final_state() {
    // Three changes [1.0, 2^-53, 2^-53] accumulate to non-canonical (1.0, 2^-52);
    // canonical form is (1.0 + 2^-52, 0.0), then (2^-52, 0.0) once 1.0 leaves.
    let half_ulp = 2.0_f64.powi(-53);
    let ulp = 2.0_f64.powi(-52);
    let non_canonical = [0.0, 1.0, 1.0 - half_ulp, 1.0, 1.0];
    assert_kama_bank_matches_final_states(
        "non_canonical_exact",
        2,
        3,
        &non_canonical,
        4,
        [1.0 + ulp, 0.0],
        [ulp, 0.0],
    );

    // Three changes [MAX, 2^969, 2^969] stay exact as finite (MAX, 2^970) whose sum
    // overflows f64::MAX; canonical state must publish (inf, NaN) and recover to
    // (3 * 2^969, 0.0) once MAX leaves.
    let q = 2.0_f64.powi(969);
    let overflow_exact = [-f64::MAX, 0.0, q, 0.0, q];
    assert_kama_bank_matches_final_states(
        "overflow_exact_pair",
        2,
        3,
        &overflow_exact,
        4,
        [f64::INFINITY, f64::NAN],
        [3.0 * q, 0.0],
    );

    // Four changes [2^120, 2^60, 2^60, 1.0] sum to 2^120 + 2^61 + 1 (3 words: inexact),
    // publishing (2^120, NaN) and recovering to exact (2^61, 1.0) once 2^120 leaves.
    let three_word = [2.0_f64.powi(120), 0.0, 2.0_f64.powi(60), 0.0, 1.0, 1.0];
    assert_kama_bank_matches_final_states(
        "three_word_inexact",
        2,
        4,
        &three_word,
        5,
        [2.0_f64.powi(120), f64::NAN],
        [2.0_f64.powi(61), 1.0],
    );
}
