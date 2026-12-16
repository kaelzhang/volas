//! Checkpoint-vs-full matrix: every resumable output line, on every data class,
//! from every cut, including carried recursions and finite-window nodes.
//!
//! A checkpoint captured over the rows before a cut, replayed over a frame that holds
//! only the rows from the cut on (less the rows its operands read before), must give the
//! full computation's values bit for bit — in one or chained through a second
//! checkpoint — and the classification must agree with what the kernels carry: a
//! recursion is `Carried` exactly when it has a carried state.

use crate::checkpoint_fixtures as checkpoints;
use crate::fixture_matrix as matrix;

use crate::session_fixtures as session;

use std::collections::BTreeSet;

use volas_core::{Column, DataFrame};
use volas_directive::exec::{execute};
use session::checkpoint;
use super::capture_prefix;
use volas_directive::live::{Checkpoint, History, LiveFrame};

thread_local! {
    static FROM_STATE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
use volas_directive::lookback::{history, lookback, reach};
use volas_directive::parse;
use volas_directive::types::Ast;

const ROWS: usize = 160;

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn first_diff(got: &[f64], want: &[f64]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("length {} != {}", got.len(), want.len()));
    }
    got.iter().zip(want).position(|(a, b)| !same(*a, *b)).map(|i| format!("row +{i}: {:?} != {:?}", got[i], want[i]))
}

/// Check one carried directive on one data class; returns each failure.
fn check(df: &DataFrame, node: &Ast, operands: usize) -> Vec<String> {
    let mut fails = Vec::new();
    let n = df.height();
    let whole = match execute(df, node, Default::default()) {
        Ok(column) => column,
        Err(error) => return vec![format!("fixture batch calculation failed: {error}")],
    };
    let lb = lookback(node);
    let cuts: BTreeSet<usize> = [1, 2, lb, lb + 1, lb + 2, n / 2, n - 2]
        .into_iter()
        .filter(|&c| c >= operands.max(1) && c + 1 < n)
        .collect();
    for cut in cuts {
        let Some(cp) = capture_prefix(df, node, cut, Default::default()).unwrap() else {
            fails.push(format!("no checkpoint at {cut}"));
            continue;
        };
        assert_eq!(cp.at, cut - 1);
        // the same history kept from a carried state
        if let Some(state) = cp.state.clone() {
            let kept = Checkpoint::with_state_in(cp.binding().clone(), state, &mut volas_core::MemoryBudget::host_default())
                .unwrap_or_else(|error| panic!("checkpoint at {cut} must restore: {error}"));
            FROM_STATE.with(|c| c.set(c.get() + 1));
            assert_eq!(kept.binding(), cp.binding());
            assert_eq!(kept.at, cut - 1);
            assert!(kept.state.as_deref().unwrap().iter().map(|word| word.to_bits()).eq(
                cp.state.as_deref().unwrap().iter().map(|word| word.to_bits()),
            ));
            match crate::owner_cases::CarriedReplay::new(df, node, &kept).through(n, 0, &mut volas_core::MemoryBudget::host_default()).unwrap() {
                Some((got, terminal)) => {
                    assert_eq!(terminal.at, n - 1);
                    assert_eq!(terminal.binding().covered.end, n);
                    if let Some(why) = matrix::output_diff(&got, &whole, cut..n) {
                        fails.push(format!("replay from a carried state at {cut}: {why}"));
                    }
                }
                None => fails.push(format!("replay from a carried state at {cut} declined")),
            }
        }
        match crate::owner_cases::CarriedReplay::new(df, node, &cp).through(n, 0, &mut volas_core::MemoryBudget::host_default()).unwrap() {
            Some((got, next)) => {
                if let Some(why) = matrix::output_diff(&got, &whole, cut..n) {
                    fails.push(format!("replay from {cut}: {why}"));
                }
                assert_eq!(next.at, n - 1);
            }
            None => fails.push(format!("replay from {cut} declined")),
        }
        // chained: up to the middle of the rest, then on from there
        let mid = cut + (n - cut) / 2;
        let Some((a, cp2)) = crate::owner_cases::CarriedReplay::new(df, node, &cp).through(mid, 0, &mut volas_core::MemoryBudget::host_default()).unwrap() else {
            fails.push(format!("replay {cut}..{mid} declined"));
            continue;
        };
        let Some((b, _)) = crate::owner_cases::CarriedReplay::new(df, node, &cp2).through(n, 0, &mut volas_core::MemoryBudget::host_default()).unwrap() else {
            fails.push(format!("replay {mid}.. declined"));
            continue;
        };
        if let Some(why) = matrix::output_diff(&a, &whole, cut..mid)
            .or_else(|| matrix::output_diff(&b, &whole, mid..n))
        {
            fails.push(format!("chained {cut}..{mid}..: {why}"));
        }
    }
    fails
}

#[test]
fn a_checkpoint_replays_every_carried_line_bit_exactly() {
    let classes = matrix::classes(ROWS);
    let mut carried = 0usize;
    let mut fails = Vec::new();
    let contracts = matrix::resume_contracts();
    let mut covered = BTreeSet::new();
    for line in &matrix::lines() {
        for text in matrix::variants(line) {
            let Ok(node) = parse(&text) else { panic!("{text} does not parse") };
            let expected = contracts.get_key_value(text.as_str()).and_then(|(&name, case)| {
                covered.insert(name);
                case.replay_inputs
            });
            let declared = (!matches!(node.continuation(), volas_directive::types::Continuation::None))
                .then(|| {
                    let reach = reach(&node);
                    if reach.history.recursive() { reach.resume } else { reach.lookback }
                });
            assert_eq!(declared, expected, "{text}");
            let Some(operands) = expected else { continue; };
            carried += 1;
            for data in &classes {
                let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&data.frame, &node, operands)))
                    .unwrap_or_else(|_| panic!("checkpoint replay panicked for {text} [{}]", data.name));
                for why in checked {
                    fails.push(format!("{text} [{}]: {why}", data.name));
                }
            }
        }
    }
    assert!(contracts.keys().all(|name| covered.contains(name)));
    assert!(carried > 40, "only {carried} carried lines — the matrix lost its reach");
    assert!(FROM_STATE.with(|c| c.get()) > 100, "checkpoints from a carried state were not exercised");
    assert!(fails.is_empty(), "{} checkpoint replay failure(s):\n{}", fails.len(), fails.join("\n"));
}

/// A recursion is kept through a checkpoint exactly when its command carries a state:
/// `Carried` agrees with the kernels on every recursive line.
#[test]
fn the_history_class_agrees_with_the_carried_states() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    for line in &matrix::lines() {
        for text in matrix::variants(line) {
            let node = parse(&text).unwrap();
            if execute(&frame, &node, Default::default()).is_err() {
                continue;
            }
            let state = capture_prefix(&frame, &node, frame.height(), Default::default()).unwrap().and_then(|cp| cp.state);
            if let History::Recursive = history(&node) {
                assert!(state.is_some(), "{text}: Carried without a state");
            }
        }
    }
}

/// The history class of every command, as the spec owns it: a change
/// to a command's class changes this table, deliberately.
#[test]
fn every_command_has_its_history_class() {
    use volas_directive::spec::{command_spec, ArgBound, History as Line, COMMANDS};
    use volas_directive::types::{ArgValue, Node};
    const ACCUMULATORS: &[&str] = &[
        "accbands", "apo", "bbi", "bbw", "beta", "bias", "boll", "cci", "cmf", "cog", "coppock",
        "correl", "dkx", "dma", "dpo", "emv", "hma", "hv", "imi", "kst", "linearreg",
        "linearreg_angle", "linearreg_intercept", "linearreg_slope", "ma", "macdext", "mavp", "mfi",
        "ppo", "relative_vigor", "stddev", "stoch", "sum", "trima", "tsf", "ttm_squeeze", "ultosc",
        "var", "vr", "vwma", "wma", "wvad",
    ];
    let mut seen = 0;
    for &name in COMMANDS {
        // the default arguments (no MA-type override; a required one at 2); the
        // stochastics' %D line
        let sub = match name {
            "stochf" | "stoch" | "stochrsi" | "kdj" => Some("d"),
            "vortex" => Some("plus"),
            "brar" => Some("ar"),
            "mike" => Some("weakr"),
            "ichimoku" => Some("tenkan"),
            "aroon" => Some("up"),
            "minmax" | "minmaxindex" => Some("min"),
            "style" => Some("doji"),
            _ => None,
        };
        let spec = command_spec(name, sub).unwrap_or_else(|| panic!("{name}"));
        let args: Vec<ArgValue> = spec
            .args
            .iter()
            .map(|a| {
                a.default.value().unwrap_or_else(|| match a.bound {
                    ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => ArgValue::Usize(m.max(2)),
                    _ => unreachable!(),
                })
            })
            .collect();
        let arg_tokens: Vec<Option<String>> = args.iter().map(|a| Some(a.to_token())).collect();
        let series: Vec<_> = spec.series.iter().map(|s| Node::Name(if s.is_empty() { "close".into() } else { (*s).into() })).collect();
        let bound = volas_directive::bind_command(name, sub, &arg_tokens, &series).unwrap();
        let class = history(&bound);
        let want = if name == "increase" {
            History::Counted
        } else if spec.history(&args) == Line::Recursive {
            History::Recursive
        } else if ACCUMULATORS.contains(&name) || name == "stochf" || name == "stoch" {
            History::Accumulating
        } else {
            History::Window
        };
        assert_eq!(class, want, "{name}");
        seen += 1;
    }
    assert_eq!(seen, COMMANDS.len());
    assert!(seen > 100);
    // an MA-type argument selecting a recursive average makes a recursion: `ma` runs as
    // that average and keeps its state; a composite carries every stage
    assert_eq!(history(&parse("ma:5,1").unwrap()), History::Recursive);
    assert_eq!(history(&parse("apo:5,9,1").unwrap()), History::Recursive);
    assert_eq!(parse("ma:5,1").unwrap().resume_rows(), 0);
    assert_eq!(parse("apo:5,9,1").unwrap().resume_rows(), 0);
}

#[test]
fn a_directive_takes_its_highest_class() {
    for (text, want) in [
        ("ema:5", History::Recursive),
        ("obv", History::Recursive),
        ("rsi:5@open", History::Recursive),
        ("rsi:4@(ma:3)", History::Recursive),
        ("ema:4@(high + low)", History::Recursive),
        ("ema:4@(increase:2)", History::Recursive),
        ("roc:5", History::Window),
        ("close > open", History::Window),
        ("maxindex:5", History::Window),
        ("psy", History::Window),
        ("ma:5", History::Accumulating),
        ("close > ma:3", History::Accumulating),
        ("increase:3", History::Counted),
        ("increase:2 & (close > ma:3)", History::Counted),
        ("ema:3@(rsi:5)", History::Recursive),
        ("ma:3@(ema:2)", History::Recursive),
        ("ema:3 - ema:5", History::Recursive),
        ("close > ema:5", History::Recursive),
        ("kcw", History::Recursive),
        ("crsi", History::Recursive),
        ("stoch_momentum", History::Recursive),
        ("ma:5,1", History::Recursive),
    ] {
        let h = history(&parse(text).unwrap());
        assert_eq!(h, want, "{text}");
        assert_eq!(h.class(), match want { History::Window => 1, History::Accumulating => 2, _ => 3 }, "{text}");
    }
    for (text, want) in [("ema:5", 0), ("obv", 0), ("rsi:5@open", 0),
        ("rsi:4@(ma:3)", 3), ("ema:4@(high + low)", 0), ("ema:4@(increase:2)", 2),
        ("ema:3@(rsi:5)", 0), ("ma:3@(ema:2)", 3), ("ema:3 - ema:5", 0),
        ("close > ema:5", 0), ("kcw", 0), ("crsi", 0), ("stoch_momentum", 0), ("ma:5,1", 0)] {
        assert_eq!(parse(text).unwrap().resume_rows(), want, "{text}");
    }
}

fn frame(close: Vec<f64>) -> DataFrame {
    let open: Vec<f64> = close.iter().map(|c| c - 0.5).collect();
    DataFrame::new(vec!["open".into(), "close".into()], vec![Column::f64(open), Column::f64(close)], None)
        .unwrap()
}

/// Warm-up checkpoints carry bounded complete seed rows in the continuation state.
#[test]
fn a_warm_up_checkpoint_keeps_bounded_seed_state() {
    let close: Vec<f64> = (0..40).map(|i| 50.0 + (i as f64 * 0.7).sin()).collect();
    let mut gappy = close.clone();
    gappy[1] = f64::NAN;
    let df = frame(gappy);
    let node = parse("ema:10").unwrap();
    let cp = capture_prefix(&df, &node, 4, Default::default()).unwrap().unwrap();
    assert!(cp.state.is_some());
    assert!(cp.raw.is_empty());
    let (got, next) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    let want = execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
    assert!(first_diff(&got.to_f64_vec().unwrap(), &want[4..]).is_none());
    assert!(next.state.is_some());
    // a replay with nothing after the checkpoint keeps it
    let (none, same_cp) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(4, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(none.len(), 0);
    assert_eq!(same_cp.at, cp.at);
    assert_eq!(same_cp.state.unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        cp.state.unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

/// A replay that cannot run declines: no continuation, a frame not holding the row
/// after the checkpoint, a malformed state, or an unreadable input.
#[test]
fn a_replay_that_cannot_run_declines() {
    let df = frame((0..40).map(|i| 50.0 + (i as f64 * 0.7).sin()).collect());
    let live = LiveFrame::new(df.clone()).unwrap();
    let ema = parse("ema:5").unwrap();
    let cp = capture_prefix(&df, &ema, 10, Default::default()).unwrap().unwrap();
    assert!(capture_prefix(&df, &parse("alma:5").unwrap(), 10, Default::default()).unwrap().is_none()); // no continuation
    assert!(capture_prefix(&df, &ema, 0, Default::default()).unwrap().is_none());
    assert!(capture_prefix(&df, &ema, 41, Default::default()).unwrap().is_none());
    assert!(crate::owner_cases::CarriedReplay::new(&df, &parse("alma:5").unwrap(), &cp).through(40, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none());
    let past = checkpoints::retained(&live, 11);
    assert!(past.origin() > cp.at);
    assert!(volas_directive::exec::checkpoint_cached(&past, "ema:5", &mut volas_core::MemoryBudget::host_default()).unwrap().is_none());
    assert!(crate::owner_cases::CarriedReplay::new(&df, &ema, &cp).through(41, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none()); // past the frame
    assert!(crate::owner_cases::CarriedReplay::new(&df, &ema, &cp).through(5, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none()); // ends before the checkpoint
    let atr = parse("atr:5").unwrap();
    assert!(matches!(crate::owner_cases::CarriedReplay::new(&df, &atr, &cp).through(40, 0, &mut volas_core::MemoryBudget::host_default()),
        Err(volas_core::VolasError::Directive(message)) if message == "column \"high\" not found"));
    let mut other = cp.clone();
    let mut malformed = other.state.take().unwrap().to_vec();
    malformed.push(0.0);
    other.state = Some(volas_compute::StateWords::from_vec_in(malformed, &mut volas_core::MemoryBudget::host_default()).unwrap());
    assert!(crate::owner_cases::CarriedReplay::new(&df, &ema, &other).through(40, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none()); // malformed serialized state
    assert!(matches!(capture_prefix(&df, &atr, 10, Default::default()),
        Err(volas_core::VolasError::Directive(message)) if message == "column \"high\" not found"));
    // A carried state includes its input tail; without a state, only whole history
    // can supply a warm-up checkpoint's raw rows.
    let state = cp.state.as_ref().map(|state| state.to_vec());
    let retained = checkpoints::retained(&live, 9);
    let kept = Checkpoint::with_state_in(checkpoints::binding(&live, &ema, 0, 10), cp.state.clone().unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(retained.proves_checkpoint(kept.binding()));
    assert!(crate::owner_cases::CarriedReplay::new(&df, &ema, &cp).through(df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_some());
    assert!(checkpoint(&df.slice_data(0, 40).unwrap(), &ema, None, 1, false, Default::default()).unwrap().is_none());
    assert_eq!(checkpoint(&df, &ema, None, 1, true, Default::default()).unwrap().unwrap().state, None);
    assert!(checkpoint(&df, &ema, state.clone(), 0, true, Default::default()).unwrap().is_none());
    assert!(checkpoint(&df, &ema, state.clone(), 41, true, Default::default()).unwrap().is_none());
    assert!(checkpoint(&df, &parse("alma:5").unwrap(), state.clone(), 10, true, Default::default()).unwrap().is_none());
    assert!(checkpoint(&df, &atr, state, 10, true, Default::default()).is_err());
    let foreign = frame(df.column("close").unwrap().to_f64_vec().unwrap());
    assert!(crate::owner_cases::CarriedReplay::new(&foreign, &atr, &kept).through(40, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none());
}

/// A line without a recursion depends on its lookback's rows alone: computed over just
/// the rows `[k - L, k]` (the frame's positions kept), its value at row `k` is the full
/// computation's — on every line and data class, at every row past the warm-up. This is
/// what lets a bounded window recompute it from the rows it keeps (a lookback that
/// under-states the rows a value reads fails here).
#[test]
fn a_window_line_depends_on_its_lookback_rows_alone() {
    let classes = matrix::classes(ROWS);
    let mut fails = Vec::new();
    for line in &matrix::lines() {
        for text in matrix::variants(line) {
            let node = parse(&text).unwrap();
            if history(&node) != History::Window {
                continue;
            }
            let l = lookback(&node);
            for data in &classes {
                let Ok(whole) = execute(&data.frame, &node, Default::default()) else { continue };
                let whole = whole.to_f64_vec().unwrap();
                for k in (l..ROWS).step_by(7).chain([ROWS - 1]) {
                    let window = data.frame.slice_data(k - l, k + 1).unwrap();
                    let got = if matches!(text.split(':').next(), Some("maxindex" | "minindex" | "minmaxindex.min" | "minmaxindex.max")) {
                        let mut live = checkpoints::with_origin(window, k - l);
                        let Ok(prepared) = volas_directive::PreparedCache::prepare_in(&live, &node, &text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()) else { continue };
                        prepared.publish_in(&mut live, &mut volas_core::MemoryBudget::host_default()).unwrap();
                        live.frame().column(&text).unwrap().to_f64_vec().unwrap()[l]
                    } else {
                        let Ok(part) = execute(&window, &node, Default::default()) else { continue };
                        part.to_f64_vec().unwrap()[l]
                    };
                    if !same(got, whole[k]) {
                        fails.push(format!("{text} [{}] row {k}: {got:?} != {:?}", data.name, whole[k]));
                        break;
                    }
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} line(s) read past their lookback:\n{}", fails.len(), fails.join("\n"));
}

/// A cross (`//`, `\\`, `><`) compares each operand with its previous row, so it reads one
/// row more than its operands, and its lookback counts that row.
#[test]
fn a_cross_reads_the_row_before_its_operands() {
    let classes = matrix::classes(ROWS);
    let mut fails = Vec::new();
    for text in ["open//close", "close\\\\open", "close><open", "(open)//(cdp@open)", "close//ma:3", "ma:2><roc:3"] {
        let node = parse(text).unwrap();
        let l = lookback(&node);
        for data in &classes {
            let whole = execute(&data.frame, &node, Default::default()).unwrap().to_f64_vec().unwrap();
            for (k, &want) in whole.iter().enumerate().skip(l) {
                let got = execute(&data.frame.slice_data(k - l, k + 1).unwrap(), &node, Default::default()).unwrap().to_f64_vec().unwrap()[l];
                if !same(got, want) {
                    fails.push(format!("{text} [{}] row {k}: {got:?} != {want:?}", data.name));
                    break;
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} cross(es) read past their lookback:\n{}", fails.len(), fails.join("\n"));
}

/// MACDEXT's fast WMA(5), type 2, and slow TEMA(10), type 4, both run on
/// complete closes. After close[80] is missing, the WMA at row 81 contains
/// rows 76,77,78,79,81 and has zero non-finite inputs. Sliding it over raw rows
/// would instead evict close[80] at row 85, subtracting a missing row it never saw.
#[test]
fn macdext_wma_tema_checkpoint_replays_the_complete_window() {
    let mut close: Vec<f64> = (0..160).map(|i| 50.0 + (i as f64 * 0.7).sin()).collect();
    close[80] = f64::NAN;
    let df = frame(close);
    let node = parse("macdext:5,2,10,4").unwrap();
    let full = execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
    let mut cp = capture_prefix(&df, &node, 82, Default::default()).unwrap().unwrap();
    assert!(cp.state.is_some());
    let mut from = 82;
    for end in [83, 90, 160] {
        let (got, next) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        assert_eq!(got.to_f64_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full[from..end].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "rows {from}..{end}");
        let fresh = capture_prefix(&df, &node, end, Default::default()).unwrap().unwrap();
        assert_eq!(next.state.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fresh.state.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "state at {end}");
        cp = next;
        from = end;
    }
}
