//! A multi-input kernel that reads its inputs unchecked never reads past the shorter
//! one: inputs of unequal length give an empty result.

use volas_compute::indicators as ind;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, VolasError};
use volas_compute::IndicatorOptions;

fn series(n: usize) -> Vec<f64> {
    (0..n).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect()
}

#[test]
fn unequal_inputs_are_rejected() {
    let (long, short) = (series(64), series(40));
    let mut budget = MemoryBudget::tracked();
    let options = IndicatorOptions::default();
    for (a, b) in [(&long, &short), (&short, &long)] {
        let (a, b) = (&Column::f64(a.to_vec()), &Column::f64(b.to_vec()));
        assert!(matches!(ind::willr(a, b, a, 5, options, &mut budget), Err(VolasError::Shape(_))));
        assert!(matches!(ind::willr(a, a, b, 5, options, &mut budget), Err(VolasError::Shape(_))));
        assert!(matches!(ind::aroonosc(a, b, 5, 0, options, &mut budget), Err(VolasError::Shape(_))));
        assert!(matches!(ind::mfi(a, a, a, b, 5, 0, options, &mut budget), Err(VolasError::Shape(_))));
        assert!(matches!(ind::mfi(b, a, a, a, 5, 0, options, &mut budget), Err(VolasError::Shape(_))));
        assert!(matches!(ind::correl(a, b, 5, 0, options, &mut budget), Err(VolasError::Shape(_))));
    }
    // equal lengths still compute
    let long = Column::f64(long);
    assert_eq!(ind::willr(&long, &long, &long, 5, options, &mut budget).unwrap().len(), 64);
    assert_eq!(ind::aroonosc(&long, &long, 5, 0, options, &mut budget).unwrap().len(), 64);
    assert_eq!(ind::mfi(&long, &long, &long, &long, 5, 0, options, &mut budget).unwrap().len(), 64);
    assert_eq!(ind::correl(&long, &long, 5, 0, options, &mut budget).unwrap().len(), 64);
}

#[test]
fn mike_rejects_unequal_operands_for_all_lines() {
    let long = Column::f64(series(16));
    let short = Column::f64(series(10));
    let mut budget = MemoryBudget::tracked();
    let options = IndicatorOptions::default();
    for (name, line) in [
        ("WeakR", ind::MikeLine::WeakR),
        ("MidR", ind::MikeLine::MidR),
        ("StrongR", ind::MikeLine::StrongR),
        ("WeakS", ind::MikeLine::WeakS),
        ("MidS", ind::MikeLine::MidS),
        ("StrongS", ind::MikeLine::StrongS),
    ] {
        for (h, l, c) in [
            (&short, &long, &long),
            (&long, &short, &long),
            (&long, &long, &short),
            (&long, &short, &short),
            (&short, &long, &short),
            (&short, &short, &long),
        ] {
            assert!(
                matches!(ind::mike(h, l, c, 5, line, 0, options, &mut budget), Err(VolasError::Shape(_))),
                "{name} should reject unequal lengths"
            );
        }
        assert_eq!(ind::mike(&long, &long, &long, 5, line, 0, options, &mut budget).unwrap().len(), 16);
    }
}
