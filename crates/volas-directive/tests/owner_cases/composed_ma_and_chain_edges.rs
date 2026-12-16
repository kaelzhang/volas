//! Purpose-built edge-case tests for composed moving-average overflow, small-magnitude
//! finite PPO/BIAS underflow, and empty-frame chain state admission.

use crate::checkpoint_fixtures as checkpoints;

use volas_core::{Column, DataFrame, MemoryBudget};
use volas_directive::live::Checkpoint;
use volas_directive::Ast;
use volas_directive::{exec, parse};

fn execute_with_states(
    df: &DataFrame,
    node: &Ast,
    options: volas_compute::IndicatorOptions,
) -> volas_core::Result<exec::WithStates> {
    let (col, after, before, _) = crate::owner_cases::PeriodicCapture::new(df, node, options).run(&mut volas_core::MemoryBudget::host_default())?;
    Ok((col, after, before))
}

fn raw_state(df: &DataFrame, node: &Ast, since: usize, end: usize, words: &[f64]) -> Checkpoint {
    checkpoints::standalone_state(df, node, since, end, words)
}

fn frame(close: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap()
}

fn valid(node: &Ast, point: &Checkpoint) -> bool {
    let binding = point.binding();
    exec::validate_checkpoint_record(node, &binding.key, binding.options, binding.history_start, point).is_ok()
}

fn eval_batch(close: &[f64], expr: &str) -> Vec<f64> {
    eval_batch_column(close, expr).to_f64_vec().unwrap()
}

fn eval_batch_column(close: &[f64], expr: &str) -> Column {
    exec::execute(&frame(close.to_vec()), &parse(expr).unwrap(), Default::default()).unwrap()
}

fn cell(column: &Column, row: usize) -> Option<f64> {
    column.is_valid(row).then(|| column.get_f64(row))
}

fn same_cell(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
        _ => false,
    }
}

fn eval_incremental(close: &[f64], expr: &str, cut: usize) -> Vec<Option<f64>> {
    let node = parse(expr).unwrap();
    let df_full = frame(close.to_vec());
    let df_head = df_full.slice_data(0, cut).unwrap();
    let (head_col, state, _) = execute_with_states(&df_head, &node, Default::default()).unwrap();
    let mut vals: Vec<_> = (0..head_col.len()).map(|row| cell(&head_col, row)).collect();
    let words = state.unwrap_or_else(|| panic!("{expr} carried state after cut={cut}"));
    let mut state = raw_state(&df_full, &node, 0, cut, &words);
    assert!(valid(&node, &state));
    for row in cut..close.len() {
        let (col, next_state) = {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df_full, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, row..row + 1, 0, budget)
        }.unwrap()
            .unwrap_or_else(|| panic!("{expr} resume declined at row {row}"));
        vals.push(cell(&col, 0));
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
                assert_close(got_i[row].unwrap(), exp[row], 1e-12, &format!("{cmd} inc row {row}"));
            }
        }
    }
    // A valid NaN propagates after entering lowered composite mode.
    let mut xs_nan = xs_m.clone();
    xs_nan.push(f64::NAN);
    assert!(eval_incremental(&xs_nan, "macdext.signal:1,0,10,0,2,0", 12).last().unwrap().is_some_and(f64::is_nan));

    // MAMA smoother transitioning plain -> lowered both before seeding and once seeded (> 33 bars)
    assert!(eval_incremental(&xs_m, "macdext.signal:1,0,10,0,2,7", 12).iter().all(Option::is_none));
    let mut xs_mama = vec![-1.7e308; 45];
    xs_mama.extend([1.7e308, -1.7e308, 100.0, 100.0]);
    let scaled_mama: Vec<f64> = xs_mama.iter().map(|&x| x / 1024.0).collect();
    let exp_mama: Vec<f64> = eval_batch(&scaled_mama, "macdext.signal:1,0,10,0,2,7")
        .into_iter()
        .map(|v| v * 1024.0)
        .collect();
    let got_mama = eval_incremental(&xs_mama, "macdext.signal:1,0,10,0,2,7", 45);
    assert_close(got_mama[46].unwrap(), exp_mama[46], 1e-12, "macdext.signal MAMA inc");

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
    let (got_sig_s, _, _) = execute_with_states(&frame(xs_sig.clone()), &parse("macdext.histogram:1,0,40,0,3,4").unwrap(), Default::default())
    .unwrap();
    let got_sig_i = eval_incremental(&xs_sig, "macdext.histogram:1,0,40,0,3,4", 80);
    for row in 80..xs_sig.len() {
        if exp_sig[row].is_finite() {
            assert_close(got_sig_b[row], exp_sig[row], 1e-12, &format!("sig-overshoot batch {row}"));
            assert_close(cell(&got_sig_s, row).unwrap(), exp_sig[row], 1e-12, &format!("sig-overshoot states {row}"));
            assert_close(got_sig_i[row].unwrap(), exp_sig[row], 1e-12, &format!("sig-overshoot inc {row}"));
        }
    }

    let xs_d = [
        -1.7e308, -1.7e308, -1.7e308, -1.7e308, -1.7e308, -1.7e308,
        -1.7e308, -1.7e308, -1.7e308, -1.7e308, 1.7e308, -1.7e308,
    ];
    let scaled_d: Vec<f64> = xs_d.iter().map(|&x| x / 1024.0).collect();
    let exp_d = eval_batch(&scaled_d, "dma.ama:1,3,2")[11] * 1024.0;
    assert_close(eval_batch(&xs_d, "dma.ama:1,3,2")[11], exp_d, 1e-12, "dma.ama batch");
    let (dma_s, _, _) = execute_with_states(&frame(xs_d.to_vec()), &parse("dma.ama:1,3,2").unwrap(), Default::default()).unwrap();
    assert_close(cell(&dma_s, 11).unwrap(), exp_d, 1e-12, "dma.ama states");
    assert_close(eval_incremental(&xs_d, "dma.ama:1,3,2", 10)[11].unwrap(), exp_d, 1e-12, "dma.ama inc");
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
        let (got_s, _, _) = execute_with_states(&frame(xs.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&xs, cmd, 20)[row];
        assert_close(got_b, exact, 1e-12, &format!("{cmd} batch row {row}"));
        assert_close(cell(&got_s, row).unwrap(), exact, 1e-12, &format!("{cmd} states row {row}"));
        assert_close(got_i.unwrap(), exact, 1e-12, &format!("{cmd} inc row {row}"));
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
        let (_, state, _) = execute_with_states(&df_head, &node, Default::default()).unwrap();
        if let Some(state) = state {
            let full = frame(xs.to_vec());
            let point = raw_state(&full, &node, 0, 1, &state);
            let (one, _) = {
                let budget = &mut MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&full, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 1..2, 0, budget)
            }.unwrap().unwrap();
            assert!(one.is_valid(0));
            let got_i = one.get_f64(0);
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
        let (_, after, before) = execute_with_states(&df, &node, Default::default()).unwrap();
        assert!(after.is_none(), "{expr}: empty frame must publish no chain state");
        assert!(before.is_none(), "{expr}: empty frame must publish no prior chain state");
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
        let got_b = eval_batch_column(&full, cmd);
        let (got_s, _, _) = execute_with_states(&frame(full.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&full, cmd, head.len());
        assert_eq!(cell(&got_b, row).unwrap().to_bits(), want.to_bits(), "{cmd}: batch prefix row {row}");
        assert_eq!(cell(&got_s, row).unwrap().to_bits(), want.to_bits(), "{cmd}: cached prefix row {row}");
        assert_eq!(got_i[row].unwrap().to_bits(), want.to_bits(), "{cmd}: incremental prefix row {row}");
        for (i, incremental) in got_i.into_iter().enumerate() {
            let batch = cell(&got_b, i);
            let states = cell(&got_s, i);
            assert!(
                same_cell(batch, states),
                "{cmd}: batch vs states mismatch at row {i}: {batch:?} vs {states:?}",
            );
            assert!(
                same_cell(batch, incremental),
                "{cmd}: batch vs incremental mismatch at row {i}: {batch:?} vs {incremental:?}",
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

        let got_b = eval_batch_column(&data, cmd);
        let (got_s, _, _) = execute_with_states(&frame(data.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&data, cmd, 5);
        assert_eq!(cell(&got_b, data.len() - 1).unwrap().to_bits(), want_last.to_bits(), "{cmd}: batch recovery");
        assert_eq!(cell(&got_s, data.len() - 1).unwrap().to_bits(), want_last.to_bits(), "{cmd}: states recovery");
        assert_eq!(got_i.last().unwrap().unwrap().to_bits(), want_last.to_bits(), "{cmd}: incremental recovery");
        for (i, incremental) in got_i.into_iter().enumerate() {
            let batch = cell(&got_b, i);
            assert!(
                same_cell(batch, incremental),
                "{cmd}: batch vs incremental row {i}: {batch:?} vs {incremental:?}",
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
    assert_eq!(eval_incremental(&data_trima, trima_cmd, 5).last().unwrap().unwrap().to_bits(), want_trima.to_bits());

    // Recursive smoothers (EMA and MAMA) also return to unit scale once their state decays
    // below the safe threshold, and remain bit-identical across batch, states, and resume.
    let mut rec_data = vec![-1.7e308; 4];
    rec_data.push(1.7e308);
    for _ in 0..12 {
        rec_data.extend_from_slice(&small);
    }
    for cmd in ["macdext.signal:1,0,3,0,2,1", "macdext.histogram:1,0,3,0,2,1"] {
        let node = parse(cmd).unwrap();
        let got_b = eval_batch_column(&rec_data, cmd);
        let (got_s, state_after, _) = execute_with_states(&frame(rec_data.clone()), &node, Default::default()).unwrap();
        let got_i = eval_incremental(&rec_data, cmd, 5);
        for (i, incremental) in got_i.into_iter().enumerate() {
            assert!(
                same_cell(cell(&got_b, i), cell(&got_s, i)),
                "{cmd}: batch vs states row {i}",
            );
            assert!(
                same_cell(cell(&got_b, i), incremental),
                "{cmd}: batch vs inc row {i}",
            );
        }
        // State scale word returned to 0.0 (unit scale) after decay.
        let st = state_after.unwrap();
        // Append one more tiny bar at unit scale and confirm bit-exactness vs batch.
        let mut ext = rec_data.clone();
        ext.push(m + 2.0 * q);
        let source = frame(ext.clone());
        let prior = raw_state(&source, &node, 0, rec_data.len(), &st);
        assert!(valid(&node, &prior));
        let (res, _) = {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&source, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &prior, rec_data.len()..ext.len(), 0, budget)
        }.unwrap().unwrap();
        assert_eq!(cell(&res, 0).unwrap().to_bits(), eval_batch(&ext, cmd).last().unwrap().to_bits());
    }

    // MAMA smoother returning from lowered mode to unit scale after calm tiny variation.
    let mut mama_rec = vec![-1.7e308; 45];
    mama_rec.extend([1.7e308, -1.7e308]);
    for _ in 0..30 {
        mama_rec.extend_from_slice(&small);
    }
    let mama_cmd = "macdext.signal:1,0,10,0,2,7";
    let mama_node = parse(mama_cmd).unwrap();
    let mama_b = eval_batch_column(&mama_rec, mama_cmd);
    let (_, mama_st, _) = execute_with_states(&frame(mama_rec.clone()), &mama_node, Default::default()).unwrap();
    let mama_i = eval_incremental(&mama_rec, mama_cmd, 45);
    assert!(cell(&mama_b, mama_rec.len() - 1).unwrap().is_finite());
    let mama_st = mama_st.unwrap();
    let source = frame(mama_rec.clone());
    let prior = raw_state(&source, &mama_node, 0, mama_rec.len(), &mama_st);
    assert!(valid(&mama_node, &prior));
    assert_eq!(&mama_st[mama_st.len() - 2..], &[0.0, 0.0], "MAMA composite must return to unit scale");
    for (i, incremental) in mama_i.into_iter().enumerate() {
        assert!(
            same_cell(cell(&mama_b, i), incremental),
            "MAMA recovery mismatch at row {i}",
        );
    }

    // A valid NaN propagates just after an infinite line inside a finite smoother's window.
    let nan_after_inf = [-1.7e308, -1.7e308, -1.7e308, 1.7e308, f64::NAN, m, m + 2.0 * q];
    assert!(cell(&eval_batch_column(&nan_after_inf, "dma.ama:1,3,2"), 4).is_some_and(f64::is_nan));
    assert!(eval_incremental(&nan_after_inf, "dma.ama:1,3,2", 4)[4].is_some_and(f64::is_nan));

    // Anchor capture on a long clean series exercises the smoothed-composite anchor transform.
    let clean_long: Vec<f64> = (0..volas_directive::live::ANCHOR_SPACING + 20)
        .map(|i| 100.0 + (i % 7) as f64)
        .collect();
    let (_, _, _, anchors) = crate::owner_cases::PeriodicCapture::new(&frame(clean_long), &parse("macdext.signal:1,0,3,0,2,0").unwrap(), Default::default()).run(&mut volas_core::MemoryBudget::host_default())
    .unwrap();
    assert!(!anchors.is_empty());

    // Warm-up covers the entire short frame, including its infinite line.
    let short_inf = [-1.7e308, -1.7e308, -1.7e308, 1.7e308];
    assert_eq!(eval_batch_column(&short_inf, "dma.ama:1,3,10").null_count(), short_inf.len());
    assert_eq!(eval_batch_column(&short_inf, "macdext.signal:1,0,3,0,10,0").null_count(), short_inf.len());

    // State admission rejects tampered wide_ring words for finite smoothers and bad scale words for recursive ones.
    let dma_node = parse("dma.ama:1,3,2").unwrap();
    let (_, dma_state, _) = execute_with_states(&frame(data.clone()), &dma_node, Default::default()).unwrap();
    let dma_state = dma_state.unwrap();
    let mut ext_data = data.clone();
    ext_data.push(m);
    let ext_data = frame(ext_data);
    let point = raw_state(&ext_data, &dma_node, 0, data.len(), &dma_state);
    assert!(valid(&dma_node, &point));
    let mut bad_wide = dma_state.to_vec();
    // The last validity word belongs to the weighted signal's input window.
    *bad_wide.last_mut().unwrap() = f64::from(u32::MAX);
    let bad_wide = raw_state(&ext_data, &dma_node, 0, data.len(), &bad_wide);
    assert!(!valid(&dma_node, &bad_wide));
    assert!({
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&ext_data, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &dma_node, &bad_wide, data.len()..data.len() + 1, 0, budget)
    }.unwrap().is_none());

    let rec_node = parse("macdext.signal:1,0,3,0,2,1").unwrap();
    let (_, rec_state, _) = execute_with_states(&frame(rec_data.clone()), &rec_node, Default::default()).unwrap();
    let mut bad_scale = rec_state.unwrap().to_vec();
    *bad_scale.last_mut().unwrap() = 99.5;
    let mut ext_rec = rec_data.clone();
    ext_rec.push(m);
    let ext_rec = frame(ext_rec);
    let bad_scale = raw_state(&ext_rec, &rec_node, 0, rec_data.len(), &bad_scale);
    assert!(!valid(&rec_node, &bad_scale));
    assert!({
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&ext_rec, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &rec_node, &bad_scale, rec_data.len()..rec_data.len() + 1, 0, budget)
    }.unwrap().is_none());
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
        let (got_states, _, _) = execute_with_states(&frame(base.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_cached = cell(&got_states, last).unwrap();
        // Prepend one warm-up row so the head frame reaches full lookback and carries state
        // before stepping onto the cancellation / MIN_POSITIVE row.
        let mut with_lead = vec![0.0];
        with_lead.extend_from_slice(base);
        let got_inc = eval_incremental(&with_lead, cmd, base.len())[base.len()].unwrap();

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
        let want = eval_batch_column(&seq_scaled, cmd);
        let got_b = eval_batch_column(&seq, cmd);
        let (got_s, _, _) = execute_with_states(&frame(seq.clone()), &parse(cmd).unwrap(), Default::default()).unwrap();
        let got_i = eval_incremental(&seq, cmd, 6);
        for (row, incremental) in got_i.into_iter().enumerate() {
            let w = cell(&want, row);
            for (label, g) in [("batch", cell(&got_b, row)), ("cached", cell(&got_s, row)), ("inc", incremental)] {
                assert!(
                    same_cell(g, w),
                    "{cmd} {label} row {row}: got {g:?} ({:?}) != want {w:?} ({:?})",
                    g.map(f64::to_bits), w.map(f64::to_bits),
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
    let source = frame(xs);
    let prior = session::capture(&source, &node, 45, Default::default()).unwrap().unwrap();
    let mut state = prior.state.as_deref().unwrap().to_vec();
    // The last stage ends in the core scale pair and the adaptive MAMA tail
    // (value, following value, phase and its two scale words).
    let spread = state.len() - 5 - 4;
    state[spread..spread + 2].copy_from_slice(&volas_numeric::scale::ScalePower::from_exponent(1095).encode());
    state[spread + 2..spread + 4].fill(0.0);
    let point = Checkpoint::with_state_in(prior.binding().clone(), volas_compute::StateWords::from_vec_in(state, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(valid(&node, &point), "crafted spread=-1095 must be admitted");

    let mut budget = MemoryBudget::host_default();
    let previous: Vec<_> = point.state.as_deref().unwrap().iter().map(|word| word.to_bits()).collect();
    let step = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&source, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 45..46, 0, budget)
    }.unwrap();
    assert!(step.is_none(), "shifting spread=-1095 by -10 must be declined");
    assert_eq!(budget.committed(), 0);
    assert!(point.state.as_deref().unwrap().iter().map(|word| word.to_bits()).eq(previous));
}

use crate::session_fixtures as session;

#[test]
fn fast_stochastic_sma_and_ema_keep_their_distinct_smoothing_across_a_cut() {
    use volas_core::DType;
    use volas_directive::{LiveFrame, bind_live_frame};

    let prices: Vec<f64> = [0.0, 25.0, 50.0, 75.0, 100.0, 0.0, 50.0, 25.0]
        .into_iter().cycle().take(720).collect();
    let data = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(vec![100.0; prices.len()]), Column::f64(vec![0.0; prices.len()]),
             Column::f64(prices.clone())],
        None,
    ).unwrap();
    let options = Default::default();
    for (text, recursive) in [("stochf.d:2,3,0", false), ("stochf.d:2,3,1", true)] {
        let mut expected = vec![None; prices.len()];
        expected[3] = Some(50.0);
        for row in 4..prices.len() {
            expected[row] = Some(if recursive {
                (expected[row - 1].unwrap() + prices[row]) * 0.5
            } else {
                prices[row - 2..=row].iter().sum::<f64>() / 3.0
            });
        }
        let verify = |output: &Column, origin: usize| {
            assert_eq!(output.dtype(), DType::F64);
            for row in 0..output.len() {
                match expected[origin + row] {
                    Some(want) => {
                        assert!(output.is_valid(row), "{text} at {}", origin + row);
                        assert!((output.get_f64(row) - want).abs() < 1e-12, "{text} at {}", origin + row);
                    }
                    None => assert!(!output.is_valid(row) || output.get_f64(row).is_nan(), "{text} at {row}"),
                }
            }
        };
        let parsed = parse(text).unwrap();
        verify(&exec::execute(&data, &parsed, options).unwrap(), 0);
        let mut budget = MemoryBudget::host_default();
        let mut live = LiveFrame::new(data.slice_data(0, 600).unwrap()).unwrap();
        let bound = bind_live_frame(&live, &parsed).unwrap();
        live.install_computed(text, bound, options, &mut budget).unwrap();
        let mut tail = live.slice_rows(592, 600, &mut budget).unwrap();
        tail.append_rows(&data.slice_data(600, 720).unwrap(), &mut budget).unwrap();
        tail.refresh_cached(Some(text), &mut budget).unwrap();
        verify(tail.frame().column(text).unwrap(), tail.origin());
    }
}
