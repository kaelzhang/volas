//! State chains: a directive whose recursions sit below its top (inside `@` operands, or
//! combined with other values) carries a state per recursive node and continues new rows
//! from them — through the single-row step, the `Vec` resume over several rows, and the
//! computation with its states — bit for bit the full computation, on every data class,
//! and the chain it carries equals the one captured afresh.


#[allow(dead_code)] // the shared matrix module: this test reads its data classes only
use crate::fixture_matrix as matrix;

use crate::session_fixtures as session;

use volas_directive::exec::{execute};
use session::capture;
use volas_directive::live::{Checkpoint, History};
use volas_directive::parse;

fn state_words(df: &volas_core::DataFrame, node: &volas_directive::Ast, end: usize) -> Option<Vec<f64>> {
    capture(df, node, end, Default::default())
        .unwrap()
        .and_then(|cp| cp.state.map(|s| s.to_vec()))
}

const CHAINED: &[&str] = &[
    "ema:5@(ema:3)",
    "ema:2@(maxindex:2)",
    "ema:2@(minindex:2)",
    "rsi:2@(maxindex:2)",
    "ma:5@(ema:3)",
    "rsi:5@(ema:4@(close+open))",
    "ema:5@(kama:4)",
    "close-ma:5+obv",
    "close>ema:5",
    "ema:3-ema:5",
    "(ema:3 >< ema:5) & (close > ma:4)",
    "ema:4@(rsi:3)+sar",
    "atr:4@(ema:2@high),low,close",
    "ma:4@(maxindex:5)",
    "stddev:4@(macd.signal:5,9,3)",
    "-obv",
    "ema:3@(ema:2@(ema:2))",
    "ht_dcperiod > 20",
    "asi > 0",
    "mama.fama > close",
];

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_chain(a: Option<&[f64]>, b: Option<&[f64]>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(*x, *y)),
        (a, b) => a.is_none() && b.is_none(),
    }
}

#[test]
fn a_chain_continues_bit_for_bit() {
    let mut fails = Vec::new();
    let mut chains = 0;
    let n = 120;
    for data in matrix::classes(n) {
        let df = &data.frame;
        for &text in CHAINED {
            let node = parse(text).unwrap();
            let full = execute(df, &node, Default::default()).unwrap();
            let (col, after, before, _) = crate::owner_cases::PeriodicCapture::new(df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
            if matrix::output_diff(&col, &full, 0..n).is_some() {
                fails.push(format!("{text} [{}]: values with states differ", data.name));
            }
            if after.is_some() {
                chains += 1;
                if !same_chain(after.as_deref(), state_words(df, &node, n).as_deref())
                    || !same_chain(before.as_deref(), state_words(df, &node, n - 1).as_deref())
                {
                    fails.push(format!("{text} [{}]: chains differ from a fresh capture", data.name));
                }
            }
            for from in [40, 66, 75, 119] {
                let Some(mut chain) = capture(df, &node, from, Default::default()).unwrap() else {
                    fails.push(format!("{text} [{}] from {from}: no checkpoint", data.name));
                    continue;
                };
                for row in from..n {
                    match {
                        let budget = &mut volas_core::MemoryBudget::host_default();
                        let workspace = budget.workspace("directive resume");
                        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                        crate::exec_resume::resume::execute_resume_in(frame, &node, &chain, row..row + 1, 0, budget)
                    }.unwrap() {
                        Some((one, next)) if matrix::output_diff(&one, &full, row..row + 1).is_none() => chain = next,
                        other => {
                            fails.push(format!("{text} [{}] step at {row}: {other:?} did not match the expected row", data.name));
                            break;
                        }
                    }
                }
                if !same_chain(chain.state.as_deref(),
                    state_words(df, &node, n).as_deref()) {
                    fails.push(format!("{text} [{}] from {from}: stepped chain != fresh", data.name));
                }
                // several rows at once
                let start = capture(df, &node, from, Default::default()).unwrap().unwrap();
                match {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &start, from..n, 0, budget)
                }.unwrap() {
                    Some((tail, last)) => {
                        if matrix::output_diff(&tail, &full, from..n).is_some() {
                            fails.push(format!("{text} [{}] from {from}: vec resume differs", data.name));
                        }
                        if !same_chain(last.state.as_deref(), state_words(df, &node, n).as_deref()) {
                            fails.push(format!("{text} [{}] from {from}: vec chain != fresh", data.name));
                        }
                    }
                    None => fails.push(format!("{text} [{}] from {from}: the vec resume declined", data.name)),
                }
            }
        }
    }
    assert!(chains > 100, "only {chains} chains formed");
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails[..fails.len().min(40)].join("\n"));
}

/// A chain continues only forwards and only from a chain of its own layout: a range that
/// ends before it starts, or a chain longer than the directive's, declines.
#[test]
fn a_chain_declines_what_does_not_fit_it() {
    let data = matrix::classes(80).into_iter().next().unwrap();
    let df = &data.frame;
    let node = parse("ema:5@(ema:3)").unwrap();
    let chain = capture(df, &node, 60, Default::default()).unwrap().unwrap();
    let range = std::ops::Range { start: 61, end: 60 };
    assert!(matches!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &chain, range, 0, budget)
    }, Err(volas_core::VolasError::Shape(_))));
    let mut words = chain.state.as_deref().unwrap().to_vec();
    words.push(0.0);
    let longer = Checkpoint::with_state_in(chain.binding().clone(), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &longer, 60..80, 0, budget)
    }.unwrap().is_none());
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &chain, 60..80, 0, budget)
    }.unwrap().is_some());
}

/// CRSI now composes through the ordinary continuation plan.
#[test]
fn a_crsi_operand_carries_its_continuation() {
    let data = matrix::classes(120).remove(0);
    let node = parse("ema:4@(crsi:3,2,5)").unwrap();
    assert!(state_words(&data.frame, &node, 90).is_some());
    assert_eq!(volas_directive::lookback::history(&node), History::Recursive);
    assert_eq!(node.resume_rows(), 0);
}

#[test]
fn chains_replay_from_a_window_checkpoint() {

use session::capture;
    for data in matrix::classes(120) {
        for &text in CHAINED {
            let node = parse(text).unwrap();
            let whole = execute(&data.frame, &node, Default::default()).unwrap();
            for cut in [2, 40, 75, 100] {
                let cp = capture(&data.frame, &node, cut, Default::default()).unwrap().expect(text);
                let (got, _) = crate::owner_cases::CarriedReplay::new(&data.frame, &node, &cp).through(data.frame.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap_or_else(|| panic!("{text} [{}] {cut} replay declined", data.name));
                assert!(matrix::output_diff(&got, &whole, cut..whole.len()).is_none(), "{text} [{}] {cut}", data.name);
            }
        }
    }
}

#[test]
fn rows_only_chain_nodes_resume_single_row_ranges() {
    let df = matrix::classes(300).remove(0).frame;
    for text in ["kdj.k > 50", "ht_trendline > 20", "ht_dcphase > 0"] {
        let node = parse(text).unwrap();
        let state = capture(&df, &node, 200, Default::default()).unwrap().unwrap();
        let (one, _) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 200..201, 0, budget)
        }.unwrap().unwrap();
        let (got, _) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 200..300, 0, budget)
        }.unwrap().unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        assert!(matrix::output_diff(&one, &full, 200..201).is_none(), "{text}");
        assert!(matrix::output_diff(&got, &full, 200..full.len()).is_none(), "{text}");
    }
}
