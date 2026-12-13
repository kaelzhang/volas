//! Regression tests for indicator formulas migrated from volas-numeric::algebra
//! into volas-compute (symmetric_four_mean -> swma, weighted_average_ratio_product -> ultosc).

use volas_compute::indicators::{swma, ultosc};
use volas_core::{Column, MemoryBudget};
use volas_compute::IndicatorOptions;

#[test]
fn symmetric_mean_cancels_opposite_pairs_after_plain_rounding() {
    let large = 2.0_f64.powi(54);
    let rows = [1.0, large, -large, -1.0];
    let plain = |[a, b, c, d]: [f64; 4]| (a + 2.0 * b + 2.0 * c + d) / 6.0;
    assert_eq!(plain(rows), -1.0 / 6.0);

    let close = Column::f64(rows.to_vec());
    let mut budget = MemoryBudget::with_cap(None);
    let out = swma(&close, 0, IndicatorOptions::default(), &mut budget).expect("swma");
    assert_eq!(out.get_f64(3).to_bits(), 0);
}

#[test]
fn weighted_average_restores_a_subnormal_ratio_before_applying_its_factor() {
    // At bar 1: bp = 1.0 + eps, tr = 2^1023. The plain ratio bp / tr is subnormal and loses
    // the eps bit; wide recovery restores the ratio before multiplying by 100 / 7.
    let scale = 2.0_f64.powi(1023);
    let bp = 1.0 + f64::EPSILON;
    let high = Column::f64(vec![0.0, scale]);
    let low = Column::f64(vec![0.0, 0.0]);
    let close = Column::f64(vec![0.0, bp]);

    let naive = (4.0 * (bp / scale) + 2.0 * (bp / scale) + (bp / scale)) / 7.0 * 100.0;
    let exact = ((volas_numeric::wide::Wide::of(bp) / volas_numeric::wide::Wide::of(scale))
        * volas_numeric::wide::Wide::of(100.0))
    .value();
    assert_ne!(naive.to_bits(), exact.to_bits());

    let mut budget = MemoryBudget::with_cap(None);
    let out = ultosc(
        &high,
        &low,
        &close,
        1,
        1,
        1,
        0,
        IndicatorOptions::default(),
        &mut budget,
    )
    .expect("ultosc");
    assert_eq!(out.get_f64(1).to_bits(), exact.to_bits());
}
