use super::*;
use volas_core::{Column, DataFrame};

fn short_passes(text: &str) {
    let node = crate::parse(text).unwrap();
    let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("{text}") };
    let cmd = super::super::bound(cmd);
    for n in 0..=cmd.reach().max(cmd.spec.lookback_of(cmd.args)) + 1 {
        let names = ["open", "high", "low", "close", "volume", "periods"];
        let cols = names.iter().map(|_| Column::f64(vec![3.0; n])).collect();
        let df = DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap();
        let ops = Operands::new(&df, cmd.series);
        let marks: Vec<_> = (1..n).collect();
        if let Some(pass) = compute(&ops, &cmd, &marks, super::super::anchor_plan::AnchorPlan::for_command_rows(&cmd, false, &marks, None).kernel_reserve(&cmd)).unwrap() {
            let want = crate::exec::execute(&df, &node).unwrap().to_f64_vec().unwrap();
            assert_eq!(pass.values.len(), want.len());
            assert!(pass.values.iter().zip(want).all(|(a, b)| *a == b || a.is_nan() && b.is_nan()), "{text} n={n}");
        }
    }
}

#[test]
fn stochrsi_k_declines_an_incomplete_rsi_tail() { short_passes("stochrsi.fastk:2,"); }

#[test]
fn stochrsi_d_declines_an_incomplete_smoothing_tail() { short_passes("stochrsi.d:2,1,8"); }

#[test]
fn averages_decline_an_incomplete_signal_tail() { short_passes("macdext.signal:2,1,3,1,8,0"); }

#[test]
fn stochastic_declines_an_incomplete_second_stage_tail() { short_passes("stoch.d:2,3,0,8,0"); }

#[test]
fn mavp_declines_empty_history_and_out_of_frame_stage_starts() { short_passes("mavp:2,8,1@close,periods"); }

#[test]
fn terminal_tail_publication_requires_the_before_last_reach() {
    for reach in 0..=8 {
        for n in 0..=reach + 1 {
            let values = vec![3.0; n];
            let got = tails(&values, reach);
            assert_eq!(got.is_some(), n > reach);
            if let Some((after, before)) = got {
                assert_eq!(after.len(), reach);
                assert_eq!(before.len(), reach);
            }
        }
    }
}

#[test]
fn marked_tail_publications_keep_only_complete_input_rings() {
    for reach in 0..=8 {
        let values = vec![3.0; 10];
        let mut points = volas_compute::pass::KernelPoints::default();
        for end in 1..=10 { points.try_capture(end, 1, |out| out.push(end as f64)).unwrap(); }
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), values.len()).unwrap();
        append_tail(Frame::from(&df), &mut points, &values, reach).unwrap();
        for end in 1..=10 {
            let state = points.at(end);
            assert_eq!(state.is_some(), end >= reach);
            if let Some(state) = state { assert_eq!(state.len(), 1 + reach); }
        }
    }
}

#[test]
fn batch_compute_and_recursive_pass_propagate_operand_memory_errors() {
    let huge = DataFrame::from_columns(Vec::new(), Vec::new(), (1usize << 53) - 10).unwrap();
    for expr in [
        "ma:5@(1)",
        "rocr100:5@(1)",
        "cmo:5@(1)",
        "crsi:3,2,10@(1)",
        "asi:1@(1),(1),(1),(1)",
        "sarext@(1),(1)",
        "stoch_momentum:5,3@(1),(1),(1)",
        "maxindex:5@(1)",
        "wma:5@(1)",
        "cci:5@(1),(1),(1)",
        "boll:5@(1)",
        "boll.upper:5@(1)",
        "bop@(1),(1),(1),(1)",
        "vwma:5@(1),(1)",
        "var:5@(1)",
        "linearreg:5@(1)",
        "mfi:5@(1),(1),(1),(1)",
        "accbands.upper:5@(1),(1)",
        "hv:5@(1)",
        "correl:5@(1),(1)",
        "vr:5@(1),(1)",
        "imi:5@(1),(1)",
        "emv:5@(1),(1),(1)",
        "cmf:5@(1),(1),(1),(1)",
        "ultosc:2,4,6@(1),(1),(1)",
        "wvad:5@(1),(1),(1),(1),(1)",
        "dkx@(1),(1),(1),(1)",
        "apo:2,5@(1)",
        "mavp:2,5,0@(1),(2)",
        "stoch.k:5,3,0,3,0@(1),(1),(1)",
        "stochrsi.k:5,5,3,0@(1)",
    ] {
        let node = crate::parse(expr).unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("{expr}") };
        let bc = super::super::bound(cmd);
        let ops = Operands::new(&huge, bc.series);
        assert!(
            matches!(compute(&ops, &bc, &[], 0), Err(volas_core::VolasError::Memory(_))),
            "{expr}: compute must propagate VolasError::Memory"
        );
    }

    let ema = crate::parse("ema:5@(1)").unwrap();
    let crate::types::Continuation::Own(cmd) = ema.continuation() else { panic!("ema") };
    let bc = super::super::bound(cmd);
    assert!(matches!(
        recursive_pass((&huge).into(), &bc, &[], Default::default(), false),
        Err(volas_core::VolasError::Memory(_))
    ));
}
