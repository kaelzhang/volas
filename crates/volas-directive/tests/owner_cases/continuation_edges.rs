//! Continuations preserve typed operands, warm-up history and decline foreign states.


use crate::session_fixtures as session;

use std::ops::Range;

use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_directive::{exec::{execute}, live::{Checkpoint, LiveFrame}, parse};
use volas_directive::exec::{checkpoint_key};
use session::capture;

fn resume(df: &DataFrame, node: &volas_directive::Ast, point: &Checkpoint, rows: Range<usize>) -> Result<Option<(Column, Checkpoint)>> {
    {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, node, point, rows, 0, budget)
    }
}

fn frame() -> DataFrame {
    DataFrame::new(
        ["close", "integer", "small", "flag", "text"].map(str::to_owned).to_vec(),
        vec![
            Column::f64((0..60).map(|i| 10.0 + (i as f64 * 0.7).sin()).collect()),
            Column::i64((0..60).map(|i| (1i64 << 53) + i).collect()),
            Column::i32((0..60).map(|i| i % 3).collect()),
            Column::bool((0..60).map(|i| i % 2 == 0).collect()),
            Column::str(vec!["x".to_owned(); 60]),
        ], None,
    ).unwrap()
}

fn value(col: &Column, row: usize) -> f64 {
    if col.as_bool().is_some() { col.truth_at(row).map_or(f64::NAN, |v| f64::from(u8::from(v))) }
    else { col.get_f64(row) }
}

#[test]
fn scalar_chains_preserve_integer_comparisons_and_typed_operands() {
    let df = frame();
    for text in [
        "(integer > 9007199254740993) & (close > ema:3)",
        "(integer > 1.5) & (close > ema:3)",
        "(1.5 < integer) & (close > ema:3)",
        "(small ^ flag) | (close > ema:3)",
        "ema:3@small + ema:3@flag",
    ] {
        let node = parse(text).unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        let mut state = capture(&df, &node, 30, Default::default()).unwrap().unwrap();
        for row in 30..60 {
            let (got, next) = resume(&df, &node, &state, row..row + 1).unwrap().unwrap();
            assert_eq!(got.is_valid(0), full.is_valid(row), "{text} at {row}");
            if got.is_valid(0) {
                assert_eq!(value(&got, 0).to_bits(), value(&full, row).to_bits(), "{text} at {row}");
            }
            state = next;
        }
    }
    // A string in the scalar remainder cannot be converted into a numeric operand.
    let node = parse("ema:3 + text").unwrap();
    let state = capture(&df, &parse("ema:3 + close").unwrap(), 30, Default::default()).unwrap().unwrap();
    assert!(execute(&df, &node, Default::default()).is_err());
    assert!(resume(&df, &node, &state, 30..31).unwrap().is_none());
}

#[test]
fn a_warmup_checkpoint_keeps_bounded_state_without_raw_columns() {
    let df = frame();
    let node = parse("ema:5 + 2").unwrap();
    let cp = capture(&df, &node, 2, Default::default()).unwrap().unwrap();
    assert!(cp.state.is_some());
    assert!(cp.raw.is_empty());
    let (got, next) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    let full = execute(&df, &node, Default::default()).unwrap();
    assert_eq!(got.to_f64_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        full.to_f64_vec().unwrap()[2..].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert!(next.state.is_some());
    assert!(next.raw.is_empty());
}

#[test]
fn a_continuation_declines_foreign_kernel_shapes_and_reversed_ranges() {
    let df = frame();
    let ma = parse("ma:5").unwrap();
    let state = capture(&df, &ma, 30, Default::default()).unwrap().unwrap();
    let reversed = Range { start: 31, end: 30 };
    assert!(matches!(resume(&df, &ma, &state, reversed), Err(VolasError::Shape(_))));
    // The envelope is sound, but these commands cannot consume an SMA kernel.
    for text in ["wma:5", "apo:5,10,1"] {
        assert!(resume(&df, &parse(text).unwrap(), &state, 30..60).unwrap().is_none(), "{text}");
    }
    let state = capture(&df, &parse("ma:5 + 1").unwrap(), 30, Default::default()).unwrap().unwrap();
    assert!(resume(&df, &parse("wma:5 + 1").unwrap(), &state, 30..31).unwrap().is_none());
}

#[test]
fn a_chain_declines_an_impossible_retained_span() {
    let df = frame();
    let node = parse("ma:5 + 1").unwrap();
    let state = capture(&df, &node, 30, Default::default()).unwrap().unwrap();
    let mut words = state.state.as_deref().unwrap().to_vec();
    words[0] = f64::INFINITY;
    let malformed = Checkpoint::with_state_in(state.binding().clone(), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(resume(&df, &node, &malformed, 30..60).unwrap().is_none());
}

#[test]
fn an_empty_history_has_no_terminal_states() {
    let df = frame().slice_data(0, 0).unwrap();
    let (values, after, before, _) = crate::owner_cases::PeriodicCapture::new(&df, &parse("ema:3").unwrap(), Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(values.len(), 0);
    assert!(after.is_none() && before.is_none());
}

#[test]
fn a_window_remainder_matches_single_and_multiple_row_ranges() {
    let df = frame();
    let node = parse("midpoint:2@(ema:3)").unwrap();
    let state = capture(&df, &node, 30, Default::default()).unwrap().unwrap();
    let (single, _) = resume(&df, &node, &state, 30..31).unwrap().unwrap();
    let (got, _) = resume(&df, &node, &state, 30..60).unwrap().unwrap();
    assert_eq!(single.is_valid(0), got.is_valid(0));
    assert_eq!(single.get_f64(0).to_bits(), got.get_f64(0).to_bits());
    let full = execute(&df, &node, Default::default()).unwrap();
    for i in 0..got.len() { assert_eq!(got.get_f64(i).to_bits(), full.get_f64(30 + i).to_bits()); }
}

#[test]
fn finite_warmup_checkpoints_keep_typed_operand_state_for_replay() {
    let df = frame();
    for text in ["-ma:5 + 2", "ma:5@(close + small)"] {
        let node = parse(text).unwrap();
        let cp = capture(&df, &node, 2, Default::default()).unwrap().unwrap();
        assert!(cp.state.is_some());
        assert!(cp.raw.is_empty());
        let (got, _) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        for i in 0..got.len() {
            assert_eq!(got.is_valid(i), full.is_valid(i + 2), "{text} at {i}");
            if got.is_valid(i) {
                assert_eq!(got.get_f64(i).to_bits(), full.get_f64(i + 2).to_bits(), "{text} at {i}");
            }
        }
    }
}

#[test]
fn cog_resume_declines_a_foreign_node_header() {
    let df = frame();
    let node = parse("cog:3").unwrap();
    // Two carried rows instead of the command's three, with a correctly framed buffer.
    let words = [7., 2., 1., 2., 3., 0., 0., 0., 0., 0., 0., 2., 1., 10., 20., 0., 0., 0.];
    let live = LiveFrame::new(df.clone()).unwrap();
    let key = checkpoint_key(&node, |name| df.column(name).ok().map(Column::dtype)).unwrap();
    let binding = live.checkpoint_binding(key, Default::default(), 0, 2).unwrap();
    let point = Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(resume(&df, &node, &point, 2..3).unwrap().is_none());
    assert_eq!(point.state.as_deref().unwrap(), &words);
}

#[test]
fn batch_resume_checks_command_header_even_for_a_shorter_valid_kernel_tail() {
    let df = frame();
    let live = LiveFrame::new(df.clone()).unwrap();
    let node = parse("cog:3").unwrap();
    let words = [7., 2., 1., 2., 3., 0., 0., 0., 0., 0., 0., 2., 0., 10., 20., 0., 0., 0.];
    let key = checkpoint_key(&node, |name| df.column(name).ok().map(Column::dtype)).unwrap();
    let binding = live.checkpoint_binding(key, Default::default(), 0, 2).unwrap();
    let point = Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(resume(&df, &node, &point, 2..3).unwrap().is_none());
}
