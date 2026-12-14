use volas_numeric::scale::work::run_counted;
use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words, resume_batch};
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::raw::indicators::{RecursivePpo, VolatilityCodec};
use crate::raw::smoothing::Stage;
use crate::IndicatorKernel;

#[test]
fn flat_run_natr_and_kcw_conversion_work_scales_linearly() {
    let opt = prop_options();
    let bars = |flat_rows: usize| {
        let mut h = vec![101.0, 103.0, 100.0, 102.0];
        let mut l = vec![99.0, 101.0, 98.0, 100.0];
        let mut c = vec![100.0, 102.0, 99.0, 101.0];
        h.resize(4 + flat_rows, 100.0);
        l.resize(4 + flat_rows, 100.0);
        c.resize(4 + flat_rows, 100.0);
        (col(&h), col(&l), col(&c), h.len())
    };
    let (sh, sl, sc, sn) = bars(4_000);
    let (lh, ll, lc, ln) = bars(16_000);

    let (small_natr, small_n_ops) = run_counted(sn * 4, || values(prod::natr(&sh, &sl, &sc, 2, opt, &mut budget()).unwrap()));
    let (large_natr, large_n_ops) = run_counted(ln * 4, || values(prod::natr(&lh, &ll, &lc, 2, opt, &mut budget()).unwrap()));
    assert_eq!(small_natr.last(), Some(&0.0));
    assert_eq!(large_natr.last(), Some(&0.0));
    assert!(small_n_ops > 0 && large_n_ops <= small_n_ops * 5);

    let (small_kcw, small_k_ops) = run_counted(sn * 6, || values(prod::kcw(&sc, &sh, &sl, 2, 2, 1.0, opt, &mut budget()).unwrap()));
    let (large_kcw, large_k_ops) = run_counted(ln * 6, || values(prod::kcw(&lc, &lh, &ll, 2, 2, 1.0, opt, &mut budget()).unwrap()));
    assert_eq!(small_kcw.last(), Some(&0.0));
    assert_eq!(large_kcw.last(), Some(&0.0));
    assert!(small_k_ops > 0 && large_k_ops <= small_k_ops * 5);
}

#[test]
fn maximum_scale_recursive_ratios_append_in_bounded_work() {
    let max_scale = volas_numeric::scale::ScalePower::from_exponent(
        volas_numeric::scale::ScalePower::MAX_EXPONENT,
    ).encode();
    const ROWS: usize = 1000;
    let seed_c = [100.0, 102.0, 99.0, 101.0, 103.0, 100.0, 102.0, 101.0];
    let seed_h: Vec<_> = seed_c.iter().map(|x| x + 1.0).collect();
    let seed_l: Vec<_> = seed_c.iter().map(|x| x - 1.0).collect();
    let n = seed_c.len();

    let mut flat_h = seed_h.clone();
    let mut flat_l = seed_l.clone();
    let mut flat_c = seed_c.to_vec();
    flat_h.resize(n + ROWS, seed_c[n - 1]);
    flat_l.resize(n + ROWS, seed_c[n - 1]);
    flat_c.resize(n + ROWS, seed_c[n - 1]);

    const HEADER: usize = 31;

    let natr_k = IndicatorKernel::Volatility(VolatilityCodec::natr(2));
    let mut natr_state = capture_words(natr_k.clone(), &[&seed_h, &seed_l, &seed_c], 0).unwrap();
    natr_state[HEADER + 4..HEADER + 6].copy_from_slice(&max_scale);
    let (res, ops) = run_counted(ROWS * 4, || {
        resume_batch(natr_k, &[&flat_h, &flat_l, &flat_c], 0, n, &natr_state)
    });
    let (out, _next) = res.unwrap();
    assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

    let kcw_k = IndicatorKernel::Volatility(VolatilityCodec::width(3, 2, 1.0));
    let mut kcw_state = capture_words(kcw_k.clone(), &[&seed_h, &seed_l, &seed_c], 0).unwrap();
    let kcw_atr_scale = HEADER + Stage::WORDS + 10;
    kcw_state[kcw_atr_scale..kcw_atr_scale + 2].copy_from_slice(&max_scale);
    let (res, ops) = run_counted(ROWS * 6, || {
        resume_batch(kcw_k, &[&flat_h, &flat_l, &flat_c], 0, n, &kcw_state)
    });
    let (out, _next) = res.unwrap();
    assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

    let ppo = RecursivePpo::new(3, 4, 1).unwrap();
    let mut ppo_state = ppo.state(&seed_c, 0, &crate::raw::codec_test_support::workspace()).unwrap().unwrap();
    ppo_state.last_chunk_mut::<2>().unwrap().copy_from_slice(&max_scale);
    let mut ppo_next = vec![0.0; ppo_state.len()];
    let (values, ops) = run_counted(ROWS * 12, || {
        let mut prev = ppo_state;
        let mut vals = Vec::with_capacity(ROWS);
        for row in n..n + ROWS {
            vals.push(ppo.step(0.0, row, &prev, &mut ppo_next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().unwrap());
            std::mem::swap(&mut prev, &mut ppo_next);
        }
        vals
    });
    assert!(values.iter().all(|&v| v == f64::INFINITY) && ops > 0);

    let trix_k = IndicatorKernel::Trix { period: 3 };
    let mut trix_state = capture_words(trix_k.clone(), &[&seed_c], 0).unwrap();
    for stage in 0..3 {
        let offset = HEADER + stage * Stage::WORDS + 4;
        trix_state[offset] = 2.0_f64.powi(-512);
        trix_state[offset + 1] = max_scale[0];
        trix_state[offset + 2] += max_scale[1];
    }
    let mut trix_close = seed_c.to_vec();
    trix_close.push(101.0);
    let (res, ops) = run_counted(8, || resume_batch(trix_k, &[&trix_close], 0, n, &trix_state));
    let (out, _next) = res.unwrap();
    assert!(out == [f64::INFINITY] && ops == 3);
}

#[test]
fn adaptive_ppo_scale_shifts_stay_bounded_in_work() {
    let mut kama_data = vec![1.0, 2.0, 2.0];
    kama_data.resize(1500, 0.0);
    let kama_ppo = RecursivePpo::new(2, 3, 6).unwrap();
    let ws = crate::raw::codec_test_support::workspace();
    let (kama_vals, kama_ops) = run_counted(200, || kama_ppo.pass(&kama_data, 0, false, &ws).unwrap());
    assert!((*kama_vals.last().unwrap() - -40.24044773025634).abs() < 1e-11 && kama_ops > 0);

    // Wide seed window where endpoint / 1-bar differences overflow on the seed bar.
    let wide_kama = RecursivePpo::new(1, 2, 6).unwrap();
    assert!(wide_kama.state(&[-1e308, 1e308, 0.0], 0, &crate::raw::codec_test_support::workspace()).unwrap().is_some());

    let mut mama_data = vec![1.0; 40];
    mama_data.resize(1600, 0.0);
    mama_data.push(1.0);
    let mama_ppo = RecursivePpo::new(1, 5, 7).unwrap();
    let (mama_vals, mama_ops) = run_counted(4000, || mama_ppo.pass(&mama_data, 0, false, &ws).unwrap());
    assert_eq!(mama_vals[mama_vals.len() - 2], -100.0);
    assert_eq!(mama_vals[mama_vals.len() - 1], 100.0);
    assert!(mama_ops > 0);
}
