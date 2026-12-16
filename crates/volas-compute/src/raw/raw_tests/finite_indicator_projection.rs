use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

// Every subnormal is an integer multiple of the smallest positive f64.
fn rounded_units(numerator: u64, denominator: u64) -> f64 {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let up = 2 * remainder > denominator || (2 * remainder == denominator && quotient % 2 == 1);
    f64::from_bits(quotient + u64::from(up))
}

#[test]
fn round_only_after_composing_the_final_value() {
    let opt = prop_options();
    let q = f64::from_bits(1);
    let zero = col(&[0.0; 2]);
    for units in [1, 2, (1 << 52) + 1] {
        let high = col(&[f64::from_bits(units); 2]);
        let r1 = values(prod::pivot_points(&high, &zero, &zero, prod::PivotLine::R1, opt, &mut budget()).unwrap());
        assert_eq!(r1[1].to_bits(), rounded_units(2 * units, 3).to_bits());
        let weak_r = values(prod::mike(&high, &zero, &zero, 2, prod::MikeLine::WeakR, 0, opt, &mut budget()).unwrap());
        assert_eq!(weak_r[1].to_bits(), rounded_units(2 * units, 3).to_bits());
        assert_eq!(values(prod::cdp(&high, &zero, &zero, prod::CdpLine::Nh, opt, &mut budget()).unwrap())[1], rounded_units(units, 2));
    }
    // The huge terms have equal consolidated coefficients and cancel exactly.
    let high = col(&[f64::MAX; 2]);
    let low = col(&[0.0; 2]);
    let close = col(&[-f64::MAX; 2]);
    assert_eq!(values(prod::pivot_points(&high, &low, &close, prod::PivotLine::R1, opt, &mut budget()).unwrap())[1], 0.0);
    assert_eq!(values(prod::pivot_points(&high, &col(&[3.0 * q; 2]), &close, prod::PivotLine::R1, opt, &mut budget()).unwrap())[1], -q);

    let other: Vec<_> = (0..30).map(|i| if i % 3 == 0 { q } else { 0.0 }).collect();
    let other_c = col(&other);
    let close_c = col(&[q; 30]);
    assert_eq!(values(prod::dkx(&other_c, &other_c, &other_c, &close_c, 0, opt, &mut budget()).unwrap())[29].to_bits(), 1);
    assert_eq!(values(prod::dkx_ma(&other_c, &other_c, &other_c, &close_c, 5, 0, opt, &mut budget()).unwrap())[29].to_bits(), 1);

    let mut bbi = vec![q; 12];
    bbi.extend([0., 0., 0., 1., 1., 1., 0., 1., 1., 0., 0., 1.].map(|x| x * q));
    assert_eq!(values(prod::bbi(&col(&bbi), 3, 6, 12, 24, 0, opt, &mut budget()).unwrap())[23].to_bits(), rounded_units(25, 48).to_bits());
    for units in [1, 2, (1 << 52) + 1] {
        let unit = f64::from_bits(units);
        assert_eq!(values(prod::trima(&col(&[unit, 0., 0., unit, 2. * unit]), 5, 0, opt, &mut budget()).unwrap())[4], rounded_units(5 * units, 9));
    }
    let close = [0., 1., 0., 0., 0., 1., 0., 1., 0., 1.].map(|x| x * q);
    let close_c = col(&close);
    assert_eq!(values(prod::hma(&close_c, 4, 0, opt, &mut budget()).unwrap())[9], rounded_units(26, 45));
    // Full and half weighted sums before division give a numerator of 44/90.
    let hma = [0., 1., 0., 0., 1.].map(|x| x * q);
    assert_eq!(values(prod::hma(&col(&hma), 4, 0, opt, &mut budget()).unwrap())[4], rounded_units(44, 90));
    assert_eq!(values(prod::dpo(&close_c, 4, 0, opt, &mut budget()).unwrap())[9], 0.0);
}
