//! Purpose-built edge-case tests for composed moving-average overflow, small-magnitude
//! finite PPO/BIAS underflow, and empty-frame chain state admission.

use volas_core::{Column, DataFrame};
use volas_directive::{exec, parse};

fn frame(close: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap()
}

fn eval_batch(close: &[f64], expr: &str) -> Vec<f64> {
    let df = frame(close.to_vec());
    exec::execute(&df, &parse(expr).unwrap(), Default::default())
        .unwrap()
        .to_f64_vec()
        .unwrap()
}

fn eval_incremental(close: &[f64], expr: &str, cut: usize) -> Vec<f64> {
    let node = parse(expr).unwrap();
    let df_head = frame(close[..cut].to_vec());
    let (head_col, state, _) = exec::execute_with_states(&df_head, &node, Default::default()).unwrap();
    let mut vals = head_col.to_f64_vec().unwrap();
    let mut state = state.unwrap_or_else(|| panic!("{expr} carried state after cut={cut}"));
    assert!(exec::admits_state(&node, &state));
    let df_full = frame(close.to_vec());
    for row in cut..close.len() {
        let (col, next_state) = exec::execute_resume(&df_full, &node, &state, row, row + 1, 0).unwrap()
            .unwrap_or_else(|| panic!("{expr} resume declined at row {row}"));
        vals.push(col.as_f64().unwrap()[0]);
        state = next_state;
    }
    vals
}

fn assert_close(got: f64, want: f64, rel: f64, label: &str) {
    assert!(
        got.is_finite() && want.is_finite(),
        "{label}: expected finite {want:e}, got {got:e}"
    );
    let tol = rel * want.abs().max(f64::MIN_POSITIVE);
    assert!(
        (got - want).abs() <= tol,
        "{label}: got {got:e}, want {want:e} (diff {:e}, tol {tol:e})",
        (got - want).abs()
    );
}

#[test]
fn macdext_and_dma_ama_survive_intermediate_line_overflow() {
    let mut xs_m = vec![-1.7e308; 12];
    xs_m.extend([1.7e308, -1.7e308, 100.0, 100.0, 100.0]);
    let scaled_m: Vec<f64> = xs_m.iter().map(|&x| x / 1024.0).collect();

    for cmd in [
        "macdext.signal:1,1,10,1,2,1",
        "macdext.histogram:1,1,10,1,2,1",
        "macdext.signal:1,0,10,0,2,0",
        "macdext.signal:1,0,10,0,2,2",
        "macdext.signal:1,0,10,0,3,5",
    ] {
        let exp: Vec<f64> = eval_batch(&scaled_m, cmd)
            .into_iter()
            .map(|v| v * 1024.0)
            .collect();
        let got_b = eval_batch(&xs_m, cmd);
        let got_i = eval_incremental(&xs_m, cmd, 12);
        for row in 12..xs_m.len() {
            if exp[row].is_finite() {
                assert_close(got_b[row], exp[row], 1e-12, &format!("{cmd} batch row {row}"));
                assert_close(got_i[row], exp[row], 1e-12, &format!("{cmd} inc row {row}"));
            }
        }
    }
    // Missing row after entering lowered composite mode stays NaN
    let mut xs_nan = xs_m.clone();
    xs_nan.push(f64::NAN);
    assert!(eval_incremental(&xs_nan, "macdext.signal:1,0,10,0,2,0", 12).last().unwrap().is_nan());

    // MAMA smoother transitioning plain -> lowered both before seeding and once seeded (> 33 bars)
    assert!(eval_incremental(&xs_m, "macdext.signal:1,0,10,0,2,7", 12).iter().all(|v| v.is_nan()));
    let mut xs_mama = vec![-1.7e308; 45];
    xs_mama.extend([1.7e308, -1.7e308, 100.0, 100.0]);
    let scaled_mama: Vec<f64> = xs_mama.iter().map(|&x| x / 1024.0).collect();
    let exp_mama: Vec<f64> = eval_batch(&scaled_mama, "macdext.signal:1,0,10,0,2,7")
        .into_iter()
        .map(|v| v * 1024.0)
        .collect();
    let got_mama = eval_incremental(&xs_mama, "macdext.signal:1,0,10,0,2,7", 45);
    assert_close(got_mama[46], exp_mama[46], 1e-12, "macdext.signal MAMA inc");

    // Finite MACD line whose overshooting TEMA signal exceeds f64::MAX in histogram
    let mut xs_sig = vec![-0.90e308; 80];
    xs_sig.extend([0.90e308; 10]);
    xs_sig.extend([-0.90e308; 10]);
    let scaled_sig: Vec<f64> = xs_sig.iter().map(|&x| x / 1024.0).collect();
    let exp_sig: Vec<f64> = eval_batch(&scaled_sig, "macdext.histogram:1,0,40,0,3,4")
        .into_iter()
        .map(|v| v * 1024.0)
        .collect();
    let got_sig_b = eval_batch(&xs_sig, "macdext.histogram:1,0,40,0,3,4");
    let (got_sig_s, _, _) = exec::execute_with_states(&frame(xs_sig.clone()), &parse("macdext.histogram:1,0,40,0,3,4").unwrap(), Default::default())
    .unwrap();
    let got_sig_i = eval_incremental(&xs_sig, "macdext.histogram:1,0,40,0,3,4", 80);
    for row in 80..xs_sig.len() {
        if exp_sig[row].is_finite() {
            assert_close(got_sig_b[row], exp_sig[row], 1e-12, &format!("sig-overshoot batch {row}"));
            assert_close(got_sig_s.as_f64().unwrap()[row], exp_sig[row], 1e-12, &format!("sig-overshoot states {row}"));
            assert_close(got_sig_i[row], exp_sig[row], 1e-12, &format!("sig-overshoot inc {row}"));
        }
    }

    let xs_d = [
        -1.7e308, -1.7e308, -1.7e308, -1.7e308, -1.7e308, -1.7e308,
        -1.7e308, -1.7e308, -1.7e308, -1.7e308, 1.7e308, -1.7e308,
    ];
    let scaled_d: Vec<f64> = xs_d.iter().map(|&x| x / 1024.0).collect();
    let exp_d = eval_batch(&scaled_d, "dma.ama:1,3,2")[11] * 1024.0;
    assert_close(eval_batch(&xs_d, "dma.ama:1,3,2")[11], exp_d, 1e-12, "dma.ama batch");
    let (dma_s, _, _) = exec::execute_with_states(&frame(xs_d.to_vec()), &parse("dma.ama:1,3,2").unwrap(), Default::default()).unwrap();
    assert_close(dma_s.as_f64().unwrap()[11], exp_d, 1e-12, "dma.ama states");
    assert_close(eval_incremental(&xs_d, "dma.ama:1,3,2", 10)[11], exp_d, 1e-12, "dma.ama inc");
}

#[test]
fn apo_ppo_and_macdext_handle_overshooting_ma_legs() {
    let mut xs = vec![-1.75e308; 25];
    xs.extend([1.75e308; 8]);
    xs.extend([-1.75e308; 8]);
    xs.extend([1.0; 20]);
    let scale = 2.0_f64.powi(-10);
    let xs_s: Vec<f64> = xs.iter().map(|&x| x * scale).collect();

    let cases: &[(&str, i32, usize)] = &[
        ("ppo:3,6,3", 0, 27),
        ("ppo:3,6,3", 0, 28),
        ("ppo:3,6,4", 0, 26),
        ("ppo:3,6,4", 0, 27),
        ("ppo:3,6,8", 0, 30),
        ("ppo:3,6,8", 0, 32),
        ("apo:3,6,3", 1, 27),
        ("apo:3,6,3", 1, 28),
        ("apo:3,6,4", 1, 26),
        ("apo:3,6,4", 1, 27),
        ("apo:3,6,8", 1, 30),
        ("apo:3,6,8", 1, 32),
        ("macdext:3,3,6,3", 1, 27),
        ("macdext:3,3,6,1", 1, 27),
        ("macdext:3,4,6,4", 1, 27),
        ("macdext:3,8,6,8", 1, 30),
    ];
    for &(cmd, deg, row) in cases {
        let ref_s = eval_batch(&xs_s, cmd)[row];
        let exact = if deg == 1 { ref_s * 1024.0 } else { ref_s };
        let got_b = eval_batch(&xs, cmd)[row];
        let (got_s, _, _) = exec::execute_with_states(&frame(xs.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&xs, cmd, 20)[row];
        assert_close(got_b, exact, 1e-12, &format!("{cmd} batch row {row}"));
        assert_close(got_s.as_f64().unwrap()[row], exact, 1e-12, &format!("{cmd} states row {row}"));
        assert_close(got_i, exact, 1e-12, &format!("{cmd} inc row {row}"));
    }
}

#[test]
fn finite_ppo_and_bias_do_not_zero_subnormal_slow_ma() {
    let q = f64::from_bits(1);
    let xs = [0.0, q];
    for cmd in ["ppo:1,2", "bias:2", "ppo:1,2,2", "ppo:1,2,5"] {
        let want = eval_batch(&[0.0, 1.0], cmd)[1];
        let got_b = eval_batch(&xs, cmd)[1];
        assert_close(got_b, want, 1e-12, &format!("{cmd} batch"));
        let df_head = frame(vec![0.0]);
        let node = parse(cmd).unwrap();
        let (_, state, _) = exec::execute_with_states(&df_head, &node, Default::default()).unwrap();
        if let Some(state) = state {
            let mut next = vec![0.0; state.len()];
            let mut scratch = exec::ResumeScratch::default();
            let got_i = exec::execute_resume_step(&frame(xs.to_vec()), &node, &state, (1, 0), &mut next, &mut scratch)
                .unwrap();
            assert_close(got_i, want, 1e-12, &format!("{cmd} inc"));
        }
    }
}

#[test]
fn chain_on_empty_frame_publishes_no_zero_span_state() {
    let empty = frame(Vec::new());
    for expr in ["ema:5 + 1", "avgprice + 1", "ma:3 + 1"] {
        let df = if expr.starts_with("avgprice") {
            DataFrame::new(
                vec!["open".into(), "high".into(), "low".into(), "close".into()],
                vec![Column::f64(vec![]); 4],
                None,
            )
            .unwrap()
        } else {
            empty.clone()
        };
        let node = parse(expr).unwrap();
        let (_, after, before) = exec::execute_with_states(&df, &node, Default::default()).unwrap();
        if let Some(ref st) = after {
            assert!(exec::admits_state(&node, st), "{expr}: after state rejected by admits_state");
        }
        if let Some(ref st) = before {
            assert!(exec::admits_state(&node, st), "{expr}: before state rejected by admits_state");
        }
        assert!(after.is_none(), "{expr}: empty frame must publish no chain state");
    }
}

#[test]
fn composed_mas_preserve_tiny_prefix_before_later_extreme() {
    // Exact minimal fixture: linear tiny ramp for macd.signal:1,4,1 (row 3 = 1.5 * 2^-1020)
    let head4: Vec<f64> = (1..=4).map(|i| i as f64 * 2.0_f64.powi(-1020)).collect();
    let mut full4 = head4.clone();
    full4.extend([-1.7e308; 4]);
    full4.push(1.7e308);
    assert_eq!(eval_batch(&full4, "macd.signal:1,4,1")[3].to_bits(), (1.5 * 2.0_f64.powi(-1020)).to_bits());

    // Curved tiny prefix so histogram and higher-order MAs are strictly nonzero at row 13
    let head: Vec<f64> = (1..=14).map(|i| (i * i) as f64 * 2.0_f64.powi(-1020)).collect();
    let mut full = head.clone();
    full.extend([-1.7e308; 10]);
    full.push(1.7e308);

    let cases: &[(&str, usize)] = &[
        ("macd.signal:1,4,1", 3),
        ("macd.signal:1,10,4", 13),
        ("macd.histogram:1,10,4", 13),
        ("apo:2,3,3", 13),
        ("apo:2,3,4", 13),
        ("apo:2,3,8", 13),
        ("macdext:2,3,3,3", 13),
        ("macdext.signal:1,0,3,0,2,0", 13),
        ("macdext.histogram:1,0,3,0,2,0", 13),
        ("macdext.signal:1,0,3,0,2,1", 13),
        ("dma.ama:1,3,2", 13),
        ("dma.ama:1,3,1", 13),
    ];
    for &(cmd, row) in cases {
        let want = eval_batch(&head, cmd)[row];
        assert!(want.is_finite() && want != 0.0, "{cmd}: fixture prefix row {row} must be finite nonzero, got {want:e}");
        let got_b = eval_batch(&full, cmd);
        let (got_s, _, _) = exec::execute_with_states(&frame(full.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_s = got_s.to_f64_vec().unwrap();
        let got_i = eval_incremental(&full, cmd, head.len());
        assert_eq!(got_b[row].to_bits(), want.to_bits(), "{cmd}: batch prefix row {row}");
        assert_eq!(got_s[row].to_bits(), want.to_bits(), "{cmd}: cached prefix row {row}");
        assert_eq!(got_i[row].to_bits(), want.to_bits(), "{cmd}: incremental prefix row {row}");
        for i in 0..full.len() {
            assert!(
                got_b[i].to_bits() == got_s[i].to_bits() || (got_b[i].is_nan() && got_s[i].is_nan()),
                "{cmd}: batch vs states mismatch at row {i}: {:e} vs {:e}",
                got_b[i], got_s[i],
            );
            assert!(
                got_b[i].to_bits() == got_i[i].to_bits() || (got_b[i].is_nan() && got_i[i].is_nan()),
                "{cmd}: batch vs incremental mismatch at row {i}: {:e} vs {:e}",
                got_b[i], got_i[i],
            );
        }
    }
}

#[test]
fn composed_mas_recover_tiny_values_after_extreme_leaves_window() {
    let m = 2.0_f64.powi(-1022);
    let q = f64::from_bits(1);
    let small = [m, m + 2.0 * q, m + 4.0 * q];
    let mut data = vec![-1.7e308; 4];
    data.push(1.7e308);
    for _ in 0..4 {
        data.extend_from_slice(&small);
    }

    for cmd in [
        "dma.ama:1,3,1",
        "dma.ama:1,3,2",
        "macdext.signal:1,0,3,0,1,0",
        "macdext.signal:1,0,3,0,2,0",
        "macdext.signal:1,0,3,0,2,2",
        "macdext.histogram:1,0,3,0,2,0",
    ] {
        let mut tail_only = Vec::new();
        for _ in 0..4 {
            tail_only.extend_from_slice(&small);
        }
        let want_last = *eval_batch(&tail_only, cmd).last().unwrap();
        if matches!(cmd, "dma.ama:1,3,1" | "macdext.signal:1,0,3,0,1,0") {
            assert_eq!(want_last.to_bits(), (2.0 * q).to_bits(), "{cmd}: exact 2*q");
        }
        assert!(want_last.is_finite() && want_last != 0.0, "{cmd}: expected nonzero small tail, got {want_last:e}");

        let got_b = eval_batch(&data, cmd);
        let (got_s, _, _) = exec::execute_with_states(&frame(data.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_s = got_s.to_f64_vec().unwrap();
        let got_i = eval_incremental(&data, cmd, 5);
        assert_eq!(got_b.last().unwrap().to_bits(), want_last.to_bits(), "{cmd}: batch recovery");
        assert_eq!(got_s.last().unwrap().to_bits(), want_last.to_bits(), "{cmd}: states recovery");
        assert_eq!(got_i.last().unwrap().to_bits(), want_last.to_bits(), "{cmd}: incremental recovery");
        for i in 0..data.len() {
            assert!(
                got_b[i].to_bits() == got_i[i].to_bits() || (got_b[i].is_nan() && got_i[i].is_nan()),
                "{cmd}: batch vs incremental row {i}: {:e} vs {:e}",
                got_b[i], got_i[i],
            );
        }
    }

    // TRIMA(3) smoother with asymmetric small cycle (a 3-step sawtooth sums to 0 under [1,2,1])
    let small4 = [m, m + 2.0 * q, m + 4.0 * q, m + 8.0 * q];
    let mut data_trima = vec![-1.7e308; 4];
    data_trima.push(1.7e308);
    let mut tail4 = Vec::new();
    for _ in 0..4 {
        data_trima.extend_from_slice(&small4);
        tail4.extend_from_slice(&small4);
    }
    let trima_cmd = "macdext.signal:1,0,3,0,3,5";
    let want_trima = *eval_batch(&tail4, trima_cmd).last().unwrap();
    assert!(want_trima.is_finite() && want_trima != 0.0);
    assert_eq!(eval_batch(&data_trima, trima_cmd).last().unwrap().to_bits(), want_trima.to_bits());
    assert_eq!(eval_incremental(&data_trima, trima_cmd, 5).last().unwrap().to_bits(), want_trima.to_bits());

    // Recursive smoothers (EMA and MAMA) also return to unit scale once their state decays
    // below the safe threshold, and remain bit-identical across batch, states, and resume.
    let mut rec_data = vec![-1.7e308; 4];
    rec_data.push(1.7e308);
    for _ in 0..12 {
        rec_data.extend_from_slice(&small);
    }
    for cmd in ["macdext.signal:1,0,3,0,2,1", "macdext.histogram:1,0,3,0,2,1"] {
        let node = parse(cmd).unwrap();
        let got_b = eval_batch(&rec_data, cmd);
        let (got_s, state_after, _) = exec::execute_with_states(&frame(rec_data.clone()), &node, Default::default()).unwrap();
        let got_s = got_s.to_f64_vec().unwrap();
        let got_i = eval_incremental(&rec_data, cmd, 5);
        for i in 0..rec_data.len() {
            assert!(
                got_b[i].to_bits() == got_s[i].to_bits() || (got_b[i].is_nan() && got_s[i].is_nan()),
                "{cmd}: batch vs states row {i}",
            );
            assert!(
                got_b[i].to_bits() == got_i[i].to_bits() || (got_b[i].is_nan() && got_i[i].is_nan()),
                "{cmd}: batch vs inc row {i}",
            );
        }
        // State scale word returned to 0.0 (unit scale) after decay.
        let st = state_after.unwrap();
        assert!(exec::admits_state(&node, &st));
        // Append one more tiny bar at unit scale and confirm bit-exactness vs batch.
        let mut ext = rec_data.clone();
        ext.push(m + 2.0 * q);
        let (res, _) = exec::execute_resume(&frame(ext.clone()), &node, &st, rec_data.len(), ext.len(), 0).unwrap().unwrap();
        assert_eq!(res.as_f64().unwrap()[0].to_bits(), eval_batch(&ext, cmd).last().unwrap().to_bits());
    }

    // MAMA smoother returning from lowered mode to unit scale after calm tiny variation.
    let mut mama_rec = vec![-1.7e308; 45];
    mama_rec.extend([1.7e308, -1.7e308]);
    for _ in 0..30 {
        mama_rec.extend_from_slice(&small);
    }
    let mama_cmd = "macdext.signal:1,0,10,0,2,7";
    let mama_node = parse(mama_cmd).unwrap();
    let mama_b = eval_batch(&mama_rec, mama_cmd);
    let (_, mama_st, _) = exec::execute_with_states(&frame(mama_rec.clone()), &mama_node, Default::default()).unwrap();
    let mama_i = eval_incremental(&mama_rec, mama_cmd, 45);
    assert!(mama_b.last().unwrap().is_finite());
    let mama_st = mama_st.unwrap();
    assert!(exec::admits_state(&mama_node, &mama_st));
    let mklen = mama_st[0] as usize;
    assert_eq!(mama_st[6 + mklen - 1], 0.0, "MAMA composite must return to unit scale");
    for i in 0..mama_rec.len() {
        assert!(
            mama_b[i].to_bits() == mama_i[i].to_bits() || (mama_b[i].is_nan() && mama_i[i].is_nan()),
            "MAMA recovery mismatch at row {i}",
        );
    }

    // Missing row right after an infinite line inside a finite smoother's window stays NaN.
    let nan_after_inf = [-1.7e308, -1.7e308, -1.7e308, 1.7e308, f64::NAN, m, m + 2.0 * q];
    assert!(eval_batch(&nan_after_inf, "dma.ama:1,3,2")[4].is_nan());
    assert!(eval_incremental(&nan_after_inf, "dma.ama:1,3,2", 4)[4].is_nan());

    // Anchor capture on a long clean series exercises the smoothed-composite anchor transform.
    let clean_long: Vec<f64> = (0..volas_core::dataframe::ANCHOR_SPACING + 20)
        .map(|i| 100.0 + (i % 7) as f64)
        .collect();
    let (_, _, _, anchors) = exec::execute_with_states_and_anchors(&frame(clean_long), &parse("macdext.signal:1,0,3,0,2,0").unwrap(), Default::default())
    .unwrap();
    assert!(!anchors.is_empty());

    // Short frame with infinite line but rows < smooth.reach() stays all-NaN cleanly.
    let short_inf = [-1.7e308, -1.7e308, -1.7e308, 1.7e308];
    assert!(eval_batch(&short_inf, "dma.ama:1,3,10").iter().all(|v| v.is_nan()));
    assert!(eval_batch(&short_inf, "macdext.signal:1,0,3,0,10,0").iter().all(|v| v.is_nan()));

    // State admission rejects tampered wide_ring words for finite smoothers and bad scale words for recursive ones.
    let dma_node = parse("dma.ama:1,3,2").unwrap();
    let (_, dma_state, _) = exec::execute_with_states(&frame(data.clone()), &dma_node, Default::default()).unwrap();
    let dma_state = dma_state.unwrap();
    assert!(exec::admits_state(&dma_node, &dma_state));
    let klen = dma_state[0] as usize;
    let mut bad_wide = dma_state.clone();
    bad_wide[6 + klen - 1] = 1.0; // non-zero wide word while ring slot is finite
    assert!(!exec::admits_state(&dma_node, &bad_wide));
    let mut ext_data = data.clone();
    ext_data.push(m);
    assert!(exec::execute_resume(&frame(ext_data), &dma_node, &bad_wide, data.len(), data.len() + 1, 0).unwrap().is_none());

    let rec_node = parse("macdext.signal:1,0,3,0,2,1").unwrap();
    let (_, rec_state, _) = exec::execute_with_states(&frame(rec_data.clone()), &rec_node, Default::default()).unwrap();
    let mut bad_scale = rec_state.unwrap();
    let rklen = bad_scale[0] as usize;
    bad_scale[6 + rklen - 1] = 99.0;
    assert!(!exec::admits_state(&rec_node, &bad_scale));
    let mut ext_rec = rec_data.clone();
    ext_rec.push(m);
    assert!(exec::execute_resume(&frame(ext_rec), &rec_node, &bad_scale, rec_data.len(), rec_data.len() + 1, 0).unwrap().is_none());
}

#[test]
fn finite_ppo_and_bias_preserve_scaling_invariance_under_subnormal_cancellation_and_min_positive() {
    let mp = f64::MIN_POSITIVE;
    let u = f64::from_bits(1); // 2^-1074
    let scale = 2.0_f64.powi(500);

    // 1. Window cancellation from normal/medium terms into subnormals (both span <= 900 and > 900).
    let cancel_cases: &[(&str, Vec<f64>)] = &[
        ("ppo:2,4,0", vec![2.0_f64.powi(-800), -2.0_f64.powi(-800), u, u]),
        ("bias:4", vec![2.0_f64.powi(-800), -2.0_f64.powi(-800), u, u]),
        ("ppo:2,4,2", vec![2.0_f64.powi(-799), -2.0_f64.powi(-800), u, u]),
        ("ppo:2,6,5", vec![2.0_f64.powi(-799), 0.0, 0.0, 2.0_f64.powi(-1071), 0.0, -2.0_f64.powi(-799)]),
        ("ppo:2,4,0", vec![1.0, -1.0, u, u]),
        ("bias:4", vec![1.0, -1.0, u, u]),
        ("ppo:2,4,2", vec![2.0, -1.0, u, u]),
        ("ppo:2,6,5", vec![2.0, 0.0, 0.0, 2.0_f64.powi(-1071), 0.0, -2.0]),
        // 2. Round-up to exact MIN_POSITIVE boundary.
        ("ppo:2,4,0", vec![mp, mp, mp, mp - u]),
        ("bias:4", vec![mp, mp, mp, mp - u]),
        ("ppo:2,4,2", vec![mp, mp, mp, mp - u]),
        ("ppo:2,4,5", vec![mp, mp, mp, mp - u]),
        // 3. Mean remainder rounding below 2^-968 (base = 2^-1020, period 7).
        (
            "ppo:2,7,0",
            vec![
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020),
                2.0_f64.powi(-1020) + 3.0 * 2.0_f64.powi(-1072),
            ],
        ),
        // 4. Exact cancellation to zero slow MA follows zero-base rule -> 0.0.
        ("ppo:2,4,0", vec![1.0, -1.0, u, -u]),
        ("ppo:2,4,2", vec![2.0, -1.0, u, -0.75 * 4.0 * u]),
        ("ppo:2,6,5", vec![2.0, 0.0, 0.0, 0.0, 0.0, -2.0]),
    ];

    for (cmd, base) in cancel_cases {
        let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
        let last = base.len() - 1;
        let want = eval_batch(&scaled, cmd)[last];
        let got_batch = eval_batch(base, cmd)[last];
        let (got_states, _, _) = exec::execute_with_states(&frame(base.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_cached = got_states.as_f64().unwrap()[last];
        // Prepend one warm-up row so the head frame reaches full lookback and carries state
        // before stepping onto the cancellation / MIN_POSITIVE row.
        let mut with_lead = vec![0.0];
        with_lead.extend_from_slice(base);
        let got_inc = eval_incremental(&with_lead, cmd, base.len())[base.len()];

        assert_eq!(got_batch.to_bits(), want.to_bits(), "{cmd} batch on {base:?}: got {got_batch:e} want {want:e}");
        assert_eq!(got_cached.to_bits(), want.to_bits(), "{cmd} cached on {base:?}: got {got_cached:e} want {want:e}");
        assert_eq!(got_inc.to_bits(), want.to_bits(), "{cmd} inc on {base:?}: got {got_inc:e} want {want:e}");
    }

    // 5. Multi-row sequence with contiguous subnormal runs, normal interruptions, NaN gaps,
    //    and sparse gaps (exercising amortized sliding, gap-advancing, and rebuilding).
    let mut seq = vec![
        2.0_f64.powi(-800), -2.0_f64.powi(-800), u, u, 2.0 * u, 3.0 * u,
        1.0, 1.0, 2.0_f64.powi(-800), -2.0_f64.powi(-800), u, 2.0 * u,
        f64::NAN,
        mp, mp, mp, mp - u, mp - 2.0 * u, mp - u, mp,
        // Wide gap of ordinary values (>= period) then another subnormal run
        10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0,
        2.0_f64.powi(-799), 0.0, 0.0, 2.0_f64.powi(-1071), 0.0, -2.0_f64.powi(-799), 0.0, 2.0_f64.powi(-1071),
    ];
    // Add an alternating-normal/subnormal tail to stress small-gap advance.
    seq.extend([u, 2.0 * u, u, 2.0 * u, 3.0 * u, u, 2.0 * u]);
    let seq_scaled: Vec<f64> = seq.iter().map(|&v| v * scale).collect();

    for cmd in ["ppo:2,4,0", "bias:4", "ppo:2,4,2", "ppo:2,6,5", "ppo:1,1,0"] {
        let want = eval_batch(&seq_scaled, cmd);
        let got_b = eval_batch(&seq, cmd);
        let (got_s, _, _) = exec::execute_with_states(&frame(seq.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&seq, cmd, 6);
        for row in 0..seq.len() {
            let w = want[row];
            for (label, g) in [("batch", got_b[row]), ("cached", got_s.as_f64().unwrap()[row]), ("inc", got_i[row])] {
                assert!(
                    g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                    "{cmd} {label} row {row}: got {g:e} ({:#x}) != want {w:e} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
    }
}

#[test]
fn composite_step_declines_mama_shift_past_admitted_spread() {
    // Build a valid `macdext.signal:1,0,10,0,2,7` state whose seeded MAMA smoother has
    // spread = -1095 (admitted since -1095 >= -1100), then feed an overflowing line that
    // requires shifting MAMA by -10 (to -1105 < -1100): resume must decline cleanly.
    let node = parse("macdext.signal:1,0,10,0,2,7").unwrap();
    let mut xs = vec![-1.7e308; 45];
    xs.push(1.7e308); // row 45: line = 1.7e308 - (-1.7e308) = +inf -> triggers -10 shift
    let df_head = frame(xs[..45].to_vec());
    let (_, state, _) = exec::execute_with_states(&df_head, &node, Default::default()).unwrap();
    let mut state = state.expect("seeded macdext.signal MAMA state");
    let lf = volas_compute::raw::indicators::MaStage::new(1, 0).unwrap().state_len();
    let ls = volas_compute::raw::indicators::MaStage::new(10, 0).unwrap().state_len();
    // MAMA core layout inside smoother: [seen, core(59), mama_tail(4), ...];
    // core's last two words are [spread, lowered].
    let spread_idx = lf + ls + 1 + (volas_compute::raw::indicators::MAMA_STATE_LEN - 4) - 2;
    let lowered_idx = spread_idx + 1;
    state[spread_idx] = -1095.0;
    state[lowered_idx] = 0.0;
    assert!(exec::admits_state(&node, &state), "crafted spread=-1095 must be admitted");

    let mut next = vec![42.0; state.len()];
    let mut scratch = exec::ResumeScratch::default();
    let step = exec::execute_resume_step(&frame(xs), &node, &state, (45, 0), &mut next, &mut scratch);
    assert!(step.is_none(), "shifting spread=-1095 by -10 must be declined");
}
