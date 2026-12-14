//! A moving-average stage stepped one row at a time from its initial state — through its
//! warm-up, its seed and its steady recursion — gives the batch average bit for bit, by
//! both its own step and its step over a series produced one row at a time; on ordinary
//! prices and on prices whose changes overflow (KAMA's wide efficiency, its inexact
//! change sums). The KAMA period bank continues every period of such prices as that
//! period's own batch average over its rows does.

use crate::raw::raw_tests::kernel_contract_matrix::{initial_with_retained_prices, step_with_retained_prices};
use crate::raw::indicators as ind;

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
                let want = crate::raw::indicators::test_support::values(
                    crate::indicators::generic_ma(
                        &crate::raw::indicators::test_support::col(&data),
                        period,
                        matype,
                        0,
                        crate::raw::indicators::test_support::prop_options(),
                        &mut crate::raw::indicators::test_support::budget(),
                    ).unwrap(),
                );
                let term = |i: usize| data[i];
                let (mut own, mut chained) = (stage.initial(data.len(), 0).unwrap(), initial_with_retained_prices(&stage, data.len(), 0).unwrap());
                let spill = volas_numeric::SpillBudget::new(1 << 20);
                for row in 0..data.len() {
                    let mut next = vec![0.0; own.len()];
                    let got = stage.step(row, term, &own, &mut next, &spill).unwrap();
                    if !got.is_some_and(|v| same(v, want[row])) {
                        faults.push(format!("{name} ma({period}, {matype}).step at {row}: {got:?} != {}", want[row]));
                        break;
                    }
                    own = next;
                    let mut next = vec![0.0; chained.len()];
                    let got = step_with_retained_prices(&stage, row, data[row], &chained, &mut next, &spill).unwrap();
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


