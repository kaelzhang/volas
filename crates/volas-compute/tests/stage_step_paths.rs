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
