use volas_numeric::scale::work::run_counted;
use crate::raw::indicators::{
    RecursivePpo, kcw, kcw_final_state, kcw_resume, natr, natr_final_state, natr_resume,
    trix_final_state, trix_resume,
};

#[test]
fn flat_run_natr_and_kcw_conversion_work_scales_linearly() {
    let bars = |flat_rows: usize| {
        let mut h = vec![101.0, 103.0, 100.0, 102.0];
        let mut l = vec![99.0, 101.0, 98.0, 100.0];
        let mut c = vec![100.0, 102.0, 99.0, 101.0];
        h.resize(4 + flat_rows, 100.0);
        l.resize(4 + flat_rows, 100.0);
        c.resize(4 + flat_rows, 100.0);
        (h, l, c)
    };
    let (sh, sl, sc) = bars(4_000);
    let (lh, ll, lc) = bars(16_000);

    let (small_natr, small_n_ops) = run_counted(sh.len() * 4, || natr(&sh, &sl, &sc, 2));
    let (large_natr, large_n_ops) = run_counted(lh.len() * 4, || natr(&lh, &ll, &lc, 2));
    assert_eq!(small_natr.last(), Some(&0.0));
    assert_eq!(large_natr.last(), Some(&0.0));
    assert!(small_n_ops > 0 && large_n_ops <= small_n_ops * 5);

    let (small_kcw, small_k_ops) = run_counted(sh.len() * 6, || kcw(&sc, &sh, &sl, 2, 2, 1.0));
    let (large_kcw, large_k_ops) = run_counted(lh.len() * 6, || kcw(&lc, &lh, &ll, 2, 2, 1.0));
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

    let mut natr_state = natr_final_state(&seed_h, &seed_l, &seed_c, 2).unwrap();
    natr_state[1..3].copy_from_slice(&max_scale);
    let mut out = Vec::new();
    let (next, ops) = run_counted(ROWS * 4, || natr_resume(&flat_h, &flat_l, &flat_c, 2, n, &natr_state, &mut out));
    assert!(next.is_some());
    assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

    let mut kcw_state = kcw_final_state(&seed_c, &seed_h, &seed_l, 3, 2).unwrap();
    kcw_state[1..3].copy_from_slice(&max_scale);
    out.clear();
    let (next, ops) = run_counted(ROWS * 6, || kcw_resume(&flat_c, &flat_h, &flat_l, 3, 2, 1.0, n, &kcw_state, &mut out));
    assert!(next.is_some());
    assert!(out.len() == ROWS && out.iter().all(|&v| v == 0.0) && ops <= ROWS * 2);

    let ppo = RecursivePpo::new(3, 4, 1).unwrap();
    let mut ppo_state = ppo.state(&seed_c, 0).unwrap();
    ppo_state.last_chunk_mut::<2>().unwrap().copy_from_slice(&max_scale);
    let mut ppo_next = vec![0.0; ppo_state.len()];
    let (values, ops) = run_counted(ROWS * 12, || {
        let mut prev = ppo_state;
        let mut vals = Vec::with_capacity(ROWS);
        for row in n..n + ROWS {
            vals.push(ppo.step(0.0, row, &prev, &mut ppo_next).unwrap());
            std::mem::swap(&mut prev, &mut ppo_next);
        }
        vals
    });
    assert!(values.iter().all(|&v| v == f64::INFINITY) && ops > 0);

    let mut trix_state: [f64; 5] = trix_final_state(&seed_c, 3).unwrap().try_into().unwrap();
    trix_state[3..].copy_from_slice(&max_scale);
    let mut trix_close = seed_c.to_vec();
    trix_close.push(101.0);
    out.clear();
    let (next, ops) = run_counted(8, || trix_resume(&trix_close, 3, n, &trix_state, &mut out));
    assert!(next.is_some() && out == [f64::INFINITY] && ops == 3);
}

#[test]
fn adaptive_ppo_scale_shifts_stay_bounded_in_work() {
    let mut kama_data = vec![1.0, 2.0, 2.0];
    kama_data.resize(1500, 0.0);
    let kama_ppo = RecursivePpo::new(2, 3, 6).unwrap();
    let (kama_vals, kama_ops) = run_counted(200, || kama_ppo.pass(&kama_data, 0, false, &mut ()));
    assert!((*kama_vals.last().unwrap() - -40.24044773025634).abs() < 1e-11 && kama_ops > 0);

    // Wide seed window where endpoint / 1-bar differences overflow on the seed bar.
    let wide_kama = RecursivePpo::new(1, 2, 6).unwrap();
    assert!(wide_kama.state(&[-1e308, 1e308, 0.0], 0).is_some());

    let mut mama_data = vec![1.0; 40];
    mama_data.resize(1600, 0.0);
    mama_data.push(1.0);
    let mama_ppo = RecursivePpo::new(1, 5, 7).unwrap();
    let (mama_vals, mama_ops) = run_counted(4000, || mama_ppo.pass(&mama_data, 0, false, &mut ()));
    assert_eq!(mama_vals[mama_vals.len() - 2], -100.0);
    assert_eq!(mama_vals[mama_vals.len() - 1], 100.0);
    assert!(mama_ops > 0);
}
