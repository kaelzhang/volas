//! Connors RSI: two Wilder pairs, the signed streak and a finite ROC rank window.
use volas_numeric::ieee::finite_parts;

pub(crate) fn streak_next(prior: f64, current: f64, streak: f64) -> f64 {
    if current > prior { if streak > 0.0 { streak + 1.0 } else { 1.0 } }
    else if current < prior { if streak < 0.0 { streak - 1.0 } else { -1.0 } }
    else { 0.0 }
}

// Capturing child arenas are finished before the independent rank loop. Keeping
// their stack frame separate lets that numerical loop use the value-only layout.

pub(crate) fn ratio_below(a: f64, b: f64, prior: f64, c: f64, d: f64, current: f64) -> bool {
    prior < current || (prior == current && ratio_tie_below(a, b, c, d, current))
}

#[cold]
#[inline(never)]
fn ratio_tie_below(a: f64, b: f64, c: f64, d: f64, rounded: f64) -> bool {
    let finite_ratio = |num: f64, den: f64| num.is_finite() && den.is_finite() && den != 0.0;
    let (left, right) = (finite_ratio(a, b), finite_ratio(c, d));
    if !left || !right {
        if rounded.is_infinite() {
            return if rounded.is_sign_negative() { !left && right } else { left && !right };
        }
        // An infinite denominator denotes an exact signed zero.
        if rounded == 0.0 {
            return (left && a != 0.0 && (a.is_sign_negative() ^ b.is_sign_negative()))
                || (right && c != 0.0 && !(c.is_sign_negative() ^ d.is_sign_negative()));
        }
        return false;
    }
    let negative_left = a != 0.0 && (a.is_sign_negative() ^ b.is_sign_negative());
    let negative_right = c != 0.0 && (c.is_sign_negative() ^ d.is_sign_negative());
    if negative_left != negative_right { return negative_left; }

    let product = |x, y| {
        let (m, e) = finite_parts(x);
        let (n, f) = finite_parts(y);
        let sig = u128::from(m) * u128::from(n);
        if sig == 0 { return (i32::MIN, 0); }
        let shift = sig.leading_zeros();
        (e + f - shift as i32, sig << shift)
    };
    let (ad, bc) = (product(a, d), product(c, b));
    if negative_left { ad > bc } else { ad < bc }
}

#[cfg(test)]
mod publication_tests {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::IndicatorKernel;

    #[test]
    fn crsi_reports_when_only_one_rsi_line_fits() {
        use volas_core::test_support::ar7_capped_budget_with_quantum;
        use volas_core::VolasError;
        let close = [1.0, 2.0, 3.0];
        let mut tight = ar7_capped_budget_with_quantum(3 * size_of_val(&close) as u64, 1);
        assert!(matches!(
            crate::indicators::crsi(&col(&close), 1, 1, 1, prop_options(), &mut tight),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(
            values(crate::indicators::crsi(&col(&close), 1, 1, 1, prop_options(), &mut budget()).unwrap())[2],
            200.0 / 3.0
        );
    }

    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }

    #[test]
    fn paired_publications_match_independent_rsi_passes_and_full_prefixes() {
        for n in [0, 1, 4, 1100, 4097] {
            for mode in 0..4 {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == 1 && i < 23 { f64::NAN }
                    else if mode == 2 && (i % 19 == 0 || (490..1050).contains(&i)) { f64::from_bits(0xfff8000000001234) }
                    else if mode == 3 && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                for origin in [0, 17] {
                    let marks: Vec<_> = (1..n).filter(|end| (origin + end) % 512 == 0).collect();
                    for (rp, sp, rank) in [(0, 0, 0), (1, 1, 1), (3, 2, 100), (2, 3, 100),
                        (1, 1000, 100), (1000, 1, 100), (1000, 1000, 100),
                        (3, 2, 1000), (3, 2, n + 1), (n + 1, 2, 100),
                        (usize::MAX, 2, 100), (2, usize::MAX, 100)].map(std::hint::black_box) {
                        let case = format!("n{n}, mode{mode}, rp{rp}, sp{sp}, rank{rank}, origin{origin}");
                        if rp == 0 || sp == 0 || rank == 0 {
                            assert!(crate::indicators::crsi(&col(&data), rp, sp, rank, prop_options(), &mut budget()).is_err(), "{case}");
                            continue;
                        }
                        let full = values(crate::indicators::crsi(&col(&data), rp, sp, rank, prop_options(), &mut budget()).unwrap());
                        let kernel = IndicatorKernel::ConnorsRsi { rsi_len: rp, streak_len: sp, rank_len: rank };
                        for &end in &marks {
                            let st = capture_words(kernel.clone(), &[&data[..end]], origin).unwrap();
                            let (tail, _) = resume_batch(kernel.clone(), &[&data], origin, end, &st).unwrap();
                            assert_eq!(bits(&tail), bits(&full[end..]), "prefix{end}: {case}");
                        }
                    }
                }
            }
        }
    }
}
