//! Purpose-built edge-case tests for composed moving-average overflow, small-magnitude
//! finite PPO/BIAS underflow, and empty-frame chain state admission.

use volas_core::{Column, DataFrame};
use volas_directive::{exec, parse};

fn frame(close: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap()
}

fn eval_batch(close: &[f64], expr: &str) -> Vec<f64> {
    let df = frame(close.to_vec());
    exec::execute(&df, &parse(expr).unwrap())
        .unwrap()
        .to_f64_vec()
        .unwrap()
}

fn eval_incremental(close: &[f64], expr: &str, cut: usize) -> Vec<f64> {
    let node = parse(expr).unwrap();
    let df_head = frame(close[..cut].to_vec());
    let (head_col, state, _) = exec::execute_with_states(&df_head, &node).unwrap();
    let mut vals = head_col.to_f64_vec().unwrap();
    let mut state = state.unwrap_or_else(|| panic!("{expr} carried state after cut={cut}"));
    assert!(exec::admits_state(&node, &state));
    let df_full = frame(close.to_vec());
    for row in cut..close.len() {
        let (col, next_state) = exec::execute_resume(&df_full, &node, &state, row, row + 1, 0)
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
    let (got_sig_s, _, _) = exec::execute_with_states(
        &frame(xs_sig.clone()),
        &parse("macdext.histogram:1,0,40,0,3,4").unwrap(),
    )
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
    let (dma_s, _, _) = exec::execute_with_states(&frame(xs_d.to_vec()), &parse("dma.ama:1,3,2").unwrap()).unwrap();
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
        let (got_s, _, _) = exec::execute_with_states(&frame(xs.clone()), &parse(cmd).unwrap()).unwrap();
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
        let (_, state, _) = exec::execute_with_states(&df_head, &node).unwrap();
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
        let (_, after, before) = exec::execute_with_states(&df, &node).unwrap();
        if let Some(ref st) = after {
            assert!(exec::admits_state(&node, st), "{expr}: after state rejected by admits_state");
        }
        if let Some(ref st) = before {
            assert!(exec::admits_state(&node, st), "{expr}: before state rejected by admits_state");
        }
        assert!(after.is_none(), "{expr}: empty frame must publish no chain state");
    }
}
