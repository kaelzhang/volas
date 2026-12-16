//! Arithmetic NaNs in true range are values of the computation, not missing inputs.

use crate::raw::indicators as raw;
use crate::raw::indicators as ind;

fn same(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "row {i}: {a} != {b}");
    }
}

#[test]
fn true_range_keeps_the_initial_nan_and_zero_sign() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let tr = |h: &[f64], l: &[f64], c: &[f64]| {
        values(prod::tr(&col(h), &col(l), &col(c), prop_options(), &mut budget()).unwrap())
    };
    for value in [f64::INFINITY, f64::NEG_INFINITY] {
        let got = tr(&[3., value, 3.], &[1., value, 1.], &[2.; 3]);
        same(&got, &[f64::NAN, f64::NAN, 2.]);
    }
    same(&tr(&[0., -0.], &[0., 0.], &[0., 0.]), &[f64::NAN, -0.]);
    same(&tr(&[3., f64::INFINITY], &[1., 1.], &[f64::INFINITY, 2.]),
         &[f64::NAN, f64::INFINITY]);
    same(&tr(&[3., f64::INFINITY], &[1., 1.], &[f64::NAN, 2.]),
         &[f64::NAN, f64::NAN]);
}

#[test]
fn atr_includes_arithmetic_nan_in_its_fixed_seed() {
    use crate::indicators as prod;
    use crate::raw::codec_test_support::{capture_words_with, resume_batch_with};
    use crate::raw::indicators::test_support::{budget, col, values};
    use crate::IndicatorKernel;
    use volas_core::NanPolicy;
    use crate::IndicatorOptions;
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let h = [3., f64::INFINITY, 3., 4., 3.];
    let l = [1., f64::INFINITY, 1., 1., 1.];
    let c = [2.; 5];
    let (hc, lc, cc) = (col(&h), col(&l), col(&c));
    assert!(values(prod::atr(&hc, &lc, &cc, 2, prop, &mut budget()).unwrap()).iter().all(|v| v.is_nan()));
    let k2 = IndicatorKernel::Volatility(raw::VolatilityCodec::atr(2));
    let st2 = capture_words_with(k2.clone(), prop, &[&h[..3], &l[..3], &c[..3]], 0).unwrap();
    let (tail2, _) = resume_batch_with(k2, prop, &[&h, &l, &c], 0, 3, &st2).unwrap();
    assert!(tail2.iter().all(|v| v.is_nan()));
    let tr_vals = values(prod::tr(&hc, &lc, &cc, prop, &mut budget()).unwrap());
    same(&values(prod::atr(&hc, &lc, &cc, 1, prop, &mut budget()).unwrap()), &tr_vals);
    let k1 = IndicatorKernel::Volatility(raw::VolatilityCodec::atr(1));
    let st1 = capture_words_with(k1.clone(), prop, &[&h[..2], &l[..2], &c[..2]], 0).unwrap();
    let (tail1, _) = resume_batch_with(k1, prop, &[&h, &l, &c], 0, 2, &st1).unwrap();
    same(&tail1, &tr_vals[2..]);
}

#[test]
fn atr_and_natr_captures_and_both_resumes_match_full_at_every_split() {
    use crate::raw::codec_test_support::{capture_words_with, column_values_with, resume_batch_with, resume_one_with};
    use crate::IndicatorKernel;
    use volas_core::NanPolicy;
    use crate::IndicatorOptions;
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    for bad in 0..12 {
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut h = [4.; 14];
            let mut l = [1.; 14];
            let c = [2.; 14];
            h[bad] = value;
            l[bad] = value;
            for period in [1, 2, 7] {
                let atr_k = IndicatorKernel::Volatility(ind::VolatilityCodec::atr(period));
                let natr_k = IndicatorKernel::Volatility(ind::VolatilityCodec::natr(period));
                let full = column_values_with(atr_k.clone(), prop, &[&h, &l, &c], 0).unwrap();
                let normalized = column_values_with(natr_k.clone(), prop, &[&h, &l, &c], 0).unwrap();
                if !value.is_nan() {
                    use crate::indicators as prod;
                    use crate::raw::indicators::test_support::{budget, col, values};
                    let (hc, lc, cc) = (col(&h), col(&l), col(&c));
                    same(&full, &values(prod::atr(&hc, &lc, &cc, period, prop, &mut budget()).unwrap()));
                    same(&normalized, &values(prod::natr(&hc, &lc, &cc, period, prop, &mut budget()).unwrap()));
                }
                let end_atr = capture_words_with(atr_k.clone(), prop, &[&h, &l, &c], 0).unwrap();
                let end_natr = capture_words_with(natr_k.clone(), prop, &[&h, &l, &c], 0).unwrap();
                for from in 1..14 {
                    let state = capture_words_with(atr_k.clone(), prop, &[&h[..from], &l[..from], &c[..from]], 0).unwrap();
                    let (tail, end) = resume_batch_with(atr_k.clone(), prop, &[&h, &l, &c], 0, from, &state).unwrap();
                    same(&tail, &full[from..]);
                    same(&end, &end_atr);
                    let nstate = capture_words_with(natr_k.clone(), prop, &[&h[..from], &l[..from], &c[..from]], 0).unwrap();
                    let (ntail, nend) = resume_batch_with(natr_k.clone(), prop, &[&h, &l, &c], 0, from, &nstate).unwrap();
                    same(&ntail, &normalized[from..]);
                    same(&nend, &end_natr);
                    let mut live = state;
                    for row in from..14 {
                        let (got, next) = resume_one_with(atr_k.clone(), prop, &[&h, &l, &c], 0, row, &live).unwrap();
                        same(&[got], &full[row..=row]);
                        same(&[ind::natr_value(got, c[row])], &normalized[row..=row]);
                        live = next;
                    }
                    same(&live, &end);
                }
            }
        }
    }
}

#[test]
fn smma_one_skips_missing_inputs_and_resumes() {
    let x = [-0., f64::INFINITY, 2., f64::NAN, f64::NEG_INFINITY, 3., -0.];
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::{Column, MaterializationPlan, MemoryBudget, NanPolicy};
    use crate::{Clock, IndicatorOptions};
    let want = x.map(|v| (!v.is_nan()).then_some(v));
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::Smoothing(raw::SmoothingCodec::wilder(1)), options).unwrap();
    let mut plan = MaterializationPlan::new("SMMA checkpoint convergence", x.len());
    let scratch = plan.push_workspace(0, 1 << 20);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish(); _s.commit();
    let input = Column::f64(x.to_vec());
    let pass = codec.capture_pass(&[&input], 0, 0..x.len(), &[], &workspace).unwrap();
    for (row, expected) in want.into_iter().enumerate() {
        assert_eq!(pass.values.is_valid(row), expected.is_some());
        if let Some(expected) = expected { same(&[pass.values.get_f64(row)], &[expected]); }
    }
    for from in 1..x.len() {
        let state = codec.capture(&[&input], 0, 0..from, &workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let mut live = codec.restore(&words, &workspace).unwrap();
        for (row, (&input, expected)) in x.iter().zip(want).enumerate().skip(from) {
            let crate::resume::StepOutcome::Value(value) =
                codec.advance_row(&mut live, row, &[Some(input)], Clock::Observations, &workspace).unwrap()
            else { panic!("unexpected step outcome"); };
            assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits));
        }
        codec.write_words(&live, &mut words).unwrap();
        same(&words, &pass.after);
        let crate::resume::StepOutcome::Value(Some(neg_zero)) =
            codec.advance_row(&mut live, x.len(), &[Some(-0.0)], Clock::Observations, &workspace).unwrap()
        else { panic!("expected value"); };
        same(&[neg_zero], &[-0.0]);
    }
}
