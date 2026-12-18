#[cfg(test)]
mod moved_tests {
    use crate::algebra::*;
    use crate::ieee::{level, shift, is_ordinary, trusted, unbiased_exponent, within};
    use crate::moments::scale_in_place;
    use crate::window::{constant, FlatRun};

    #[test]
    fn zero_wide_moment_projects_to_zero_in_native_units() {
        use crate::moments::{try_dispersion, Dispersion};
        let zero = try_dispersion(&[-0.0, 0.0], 1, Dispersion::StandardDeviation, &crate::SpillBudget::new(0)).unwrap();
        assert_eq!(zero.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn an_all_zero_window_needs_no_binary_shift_for_its_center() {
        let rows = [-0.0, 0.0];
        let spill = crate::SpillBudget::new(1 << 20);        let mut sum = crate::window::SlidingSumState::with_budget(&spill);
        sum.try_step(1, 2, rows.len(), &|i| rows[i]).unwrap();
        let center = sum.try_scaled_center_at(0, 2.0).unwrap();
        assert_eq!(center.deviation(0.0).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn a_moment_is_trusted_from_the_lowest_up_to_infinity() {
        let lowest = 2f64.powi(-960);
        for (moment, want) in [(lowest, true), (1.0, true), (f64::MAX, true), (lowest / 2.0, false), (0.0, false), (-0.0, false),
            (-1.0, false), (f64::INFINITY, false), (f64::NEG_INFINITY, false), (f64::NAN, false), (-f64::NAN, false), (5e-324, false)] {
            assert_eq!(trusted(moment), want, "{moment}");
        }
        assert!(level(2f64.powi(-380)) && level(-1.0) && !level(2f64.powi(-381)) && !level(0.0));
    }

    #[test]
    fn ordinary_values_are_zero_or_within_the_magnitudes() {
        assert!([0.0, -0.0, 1.0, -3e100, 2f64.powi(-380), 2f64.powi(480)].iter().copied().all(is_ordinary) && [].iter().copied().all(is_ordinary));
        for odd in [1e-200, -1e200, f64::NAN, f64::INFINITY, 5e-324] {
            let mut rows = vec![1.0; 200];
            rows[130] = odd;
            assert!(!rows.iter().copied().all(is_ordinary), "{odd}");
        }
        assert!(within(&[1e-50, 0.0], -200, 200) && !within(&[1e-70], -200, 200));
    }

    #[test]
    fn a_flat_run_is_followed_row_by_row() {
        let rows = [0.0, 0.0, 0.0, 1e-200, 0.0, 0.0, 0.0, 0.0];
        let mut run = FlatRun::default();
        let got: Vec<bool> = (0..rows.len()).map(|i| run.equal(i, 3, 0.0, |j| rows[j])).collect();
        assert_eq!(got, [true, true, true, false, false, false, true, true]);
        // asked out of order, or for another value, it scans the window again
        assert!(FlatRun::default().equal(7, 3, 0.0, |j| rows[j]) && !FlatRun::default().equal(5, 3, 0.0, |j| rows[j]));
        assert!(run.equal(3, 1, 1e-200, |j| rows[j]) && !run.equal(4, 2, 1e-200, |j| rows[j]));
        assert!(constant(1.0, || false) && constant(0.0, || true) && !constant(0.0, || false));
    }

    #[test]
    fn shifts_and_exponents_scale_exactly() {
        assert_eq!(shift(3.0, 2), 12.0);
        assert_eq!(shift(1.0, 2000), f64::INFINITY);
        assert_eq!(shift(2f64.powi(1000), -2000), 2f64.powi(-1000));
        assert_eq!(shift(2f64.powi(-1000), 2000), 2f64.powi(1000));
        assert_eq!(shift(1.0, i32::MAX), f64::INFINITY);
        assert_eq!(shift(-1.0, i32::MAX), f64::NEG_INFINITY);
        assert_eq!(shift(1.0, i32::MIN).to_bits(), 0.0_f64.to_bits());
        assert_eq!(shift(-1.0, i32::MIN).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            (
                unbiased_exponent(1.0),
                unbiased_exponent(-3.0),
                unbiased_exponent(f64::MAX),
                unbiased_exponent(5e-324),
            ),
            (Some(0), Some(1), Some(1023), Some(-1074)),
        );
    }

    #[test]
    fn a_fit_scales_a_sum_of_its_terms_into_the_range() {
        assert_eq!((fit(0), fit(1), fit(2), fit(3), fit(4), fit(14), fit(16), fit(17)), (1.0, 1.0, 0.5, 0.25, 0.25, 0.0625, 0.0625, 0.03125));
        assert_eq!(fit(usize::MAX), 2f64.powi(-64));
        let [a, b] = fitted::<2, 2>([f64::MAX, -f64::MAX]);
        assert_eq!((a - b) / a, 2.0);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, f64::MAX], |[a, b]| 2.0 * a - b), f64::MAX);
        assert_eq!(fitted_value::<3, 2>([f64::MAX, -f64::MAX], |[a, b]| 2.0 * a - b), f64::INFINITY);
        assert_eq!(wide_ordered_mean([f64::MAX, f64::MAX].into_iter(), 2.0), f64::MAX);
    }

    #[test]
    fn a_mean_past_the_range_is_read_from_scaled_rows() {
        let budget = crate::SpillBudget::new(1 << 20);
        let sum = crate::exact::Csum::try_of([1e308, 1e308, 1.5e308], &budget).unwrap();
        assert!(!sum.mean(3.0).is_finite());
        let got = try_mean_in(&sum, 3.0, || [1e308, 1e308, 1.5e308].into_iter().map(|x| (1.0, x)), &budget).unwrap();
        assert!((got / 1e308 - 3.5 / 3.0).abs() < 1e-15, "{got}");
        let [small, shifted] = crate::exact::Csum::try_of_rows([[1.0, 4.0], [2.0, 5.0]], &budget).unwrap();
        assert_eq!(shifted.value(), 9.0);
        assert_eq!(try_mean_in(&small, 2.0, std::iter::empty::<(f64, f64)>, &budget).unwrap(), 1.5);
        // weighted: (1·a + 2·b) / 3
        assert_eq!(try_mean_of_in([(1.0, 1e308), (2.0, 1e308)].into_iter(), 3.0, &budget).unwrap(), 1e308);
        let mut normalized = [3.0, -8.0];
        let scale = scale_in_place(&mut normalized);
        assert_eq!((normalized, scale), ([0.375, -1.0], 8.0));
    }
}

#[test]
fn wide_ring_retires_extreme_terms_without_growing_the_expansion() {
    use crate::wide::Wide;
    use crate::window::SlidingWideSum;

    const N: usize = 10_002;
    let budget = crate::SpillBudget::new(1 << 20);
    let mut ring = SlidingWideSum::try_new(6, SlidingWideSum::compact_storage(6).unwrap(), &budget).unwrap();
    for i in 0..N {
        let value = match i % 3 {
            0 => 1e308,
            1 => -1e308,
            _ => 1e-308,
        };
        ring.try_push(Wide::of(value)).unwrap();
        assert!(ring.finite_expansion().expect("compact input domain").len() <= 64);
        if i >= 5 {
            assert_eq!(ring.total(), Wide::of(2e-308));
        }
    }
}

#[test]
fn wide_ring_keeps_special_values_only_while_they_are_present() {
    use crate::window::SlidingWideSum;

    let budget = crate::SpillBudget::new(1 << 20);
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::compact_storage(2).unwrap(), &budget).unwrap();
    let values = [f64::INFINITY, f64::NEG_INFINITY, 1.0, 3.0];
    for (i, &expected) in [f64::INFINITY, f64::NAN, f64::NEG_INFINITY, 2.0].iter().enumerate() {
        ring.try_step(i, |j| crate::wide::Wide::of(values[j])).unwrap();
        assert_eq!(ring.mean().value().to_bits(), expected.to_bits());
    }
    ring.reset();
    assert!(ring.is_empty());
    ring.try_step(3, |j| crate::wide::Wide::of(values[j])).unwrap();
    assert_eq!(ring.mean().value(), 2.0);
}

#[test]
fn variance_read_is_zero_for_a_constant_window() {
    use crate::moments::Dispersion;
    let budget = crate::SpillBudget::new(0);
    let mut window = crate::window::UnanchoredVariance::with_budget(&budget);
    window.try_advance(1, 2, 2, &|_| 7.125).unwrap();
    let certified = window.try_certified().unwrap().unwrap();
    assert_eq!(certified.project(1, Dispersion::StandardDeviation).unwrap().to_bits(), 0);
}

#[test]
fn zero_window_has_a_zero_center_in_unscaled_units() {
    let rows = [0.0, -0.0];
    let spill = crate::SpillBudget::new(1 << 20);    let mut sum = crate::window::SlidingSumState::with_budget(&spill);
    sum.try_step(1, 2, rows.len(), &|i| rows[i]).unwrap();
    let center = sum.try_scaled_center_at(0, 2.0).unwrap();
    assert_eq!((center.high().to_bits(), center.low().to_bits()), (0, 0));
}

#[test]
fn zero_period_wide_repair_leaves_the_missing_output_intact() {
    let mut values = [f64::NAN];
    let budget = crate::SpillBudget::new(0);
    crate::window::try_repair_wide_means(&mut values, 0, &budget, |_| panic!("zero period reads no input")).unwrap();
    assert!(values[0].is_nan());
}

#[test]
fn wide_ring_reads_a_requested_row_only_on_its_first_step() {
    use crate::wide::Wide;
    use crate::window::SlidingWideSum;

    let budget = crate::SpillBudget::new(1 << 20);
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::compact_storage(2).unwrap(), &budget).unwrap();
    ring.try_step(1, |i| Wide::of(if i == 0 { 1.0 } else { 3.0 })).unwrap();
    ring.try_step(1, |_| panic!("already loaded")).unwrap();
    assert_eq!(ring.mean().value().to_bits(), 2.0_f64.to_bits());
}

#[test]
fn wide_ring_keeps_negative_zero_until_a_positive_zero_enters() {
    use crate::wide::Wide;
    use crate::window::SlidingWideSum;

    let budget = crate::SpillBudget::new(1 << 20);
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::compact_storage(2).unwrap(), &budget).unwrap();
    ring.try_push(Wide::of(-0.0)).unwrap();
    ring.try_push(Wide::of(-0.0)).unwrap();
    assert_eq!(ring.total().value().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(ring.mean().value().to_bits(), (-0.0_f64).to_bits());
    ring.try_push(Wide::of(0.0)).unwrap();
    assert_eq!(ring.total().value().to_bits(), 0);
    assert_eq!(ring.mean().value().to_bits(), 0);
}
