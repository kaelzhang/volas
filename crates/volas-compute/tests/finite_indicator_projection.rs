use volas_compute::raw::indicators as ind;

// Every subnormal is an integer multiple of the smallest positive f64.
fn rounded_units(numerator: u64, denominator: u64) -> f64 {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let up = 2 * remainder > denominator || (2 * remainder == denominator && quotient % 2 == 1);
    f64::from_bits(quotient + u64::from(up))
}

#[test]
fn round_only_after_composing_the_final_value() {
    let q = f64::from_bits(1);
    let zero = [0.0; 2];
    for units in [1, 2, (1 << 52) + 1] {
        let high = [f64::from_bits(units); 2];
        let r1 = ind::pivot_points(&high, &zero, &zero, ind::PivotLine::R1);
        assert_eq!(r1[1].to_bits(), rounded_units(2 * units, 3).to_bits());
        let weak_r = ind::mike(&high, &zero, &zero, 2, ind::MikeLine::WeakR);
        assert_eq!(weak_r[1].to_bits(), rounded_units(2 * units, 3).to_bits());
        assert_eq!(ind::cdp(&high, &zero, &zero, ind::CdpLine::Nh)[1], rounded_units(units, 2));
    }
    // The huge terms have equal consolidated coefficients and cancel exactly.
    let high = [f64::MAX; 2];
    let low = [0.0; 2];
    let close = [-f64::MAX; 2];
    assert_eq!(ind::pivot_points(&high, &low, &close, ind::PivotLine::R1)[1], 0.0);
    assert_eq!(ind::pivot_points(&high, &[3.0 * q; 2], &close, ind::PivotLine::R1)[1], -q);

    let other: Vec<_> = (0..30).map(|i| if i % 3 == 0 { q } else { 0.0 }).collect();
    let close = [q; 30];
    assert_eq!(ind::dkx(&other, &other, &other, &close, 0)[29].to_bits(), 1);
    assert_eq!(ind::dkx_ma(&other, &other, &other, &close, 5, 0)[29].to_bits(), 1);

    let mut bbi = vec![q; 12];
    bbi.extend([0., 0., 0., 1., 1., 1., 0., 1., 1., 0., 0., 1.].map(|x| x * q));
    assert_eq!(ind::bbi(&bbi, 3, 6, 12, 24, 0)[23].to_bits(), rounded_units(25, 48).to_bits());
    for units in [1, 2, (1 << 52) + 1] {
        let unit = f64::from_bits(units);
        assert_eq!(ind::trima(&[unit, 0., 0., unit, 2. * unit], 5, 0)[4], rounded_units(5 * units, 9));
    }
    let close = [0., 1., 0., 0., 0., 1., 0., 1., 0., 1.].map(|x| x * q);
    assert_eq!(ind::hma(&close, 4, 0)[9], rounded_units(26, 45));
    // Full and half weighted sums before division give a numerator of 44/90.
    let hma = [0., 1., 0., 0., 1.].map(|x| x * q);
    assert_eq!(ind::hma(&hma, 4, 0)[4], rounded_units(44, 90));
    assert_eq!(ind::dpo(&close, 4, 0)[9], 0.0);
}
