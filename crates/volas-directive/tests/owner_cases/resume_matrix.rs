//! Resume-vs-full matrix: every output line × data class × resume point.
//!
//! For each directive with a resume kernel, the carried state captured over a head
//! `[0, from)` must continue the recursion so that
//!
//! * the resumed tail equals a full recompute of the same rows, bit for bit, at every
//!   `from` in `{1, 2, lb-1, lb, lb+1, fv-1, fv, fv+1, n/2, n-1}` (`lb` the lookback,
//!   `fv` the first non-NaN row of the full output);
//! * the state the resume returns is fed through further chunks (one row, a few rows,
//!   the rest) and each chunk again equals the full recompute, and the final state
//!   equals the state captured from scratch over the whole frame;
//! * a forming row re-folded twice from the same anchor (the tf live path) equals the
//!   full recompute of each version, through both the Vec and the scalar resume.
//!
use crate::fixture_matrix as matrix;

use crate::session_fixtures as session;

use std::collections::{BTreeMap, BTreeSet};

use volas_core::{Column, DataFrame};
use volas_directive::exec::{execute};
use super::capture_prefix;
use matrix::output_diff;
use volas_directive::lookback::lookback;
use volas_directive::parse;
use volas_directive::types::Ast;

const ROWS: usize = 90;

#[test]
fn swing_continues_one_row_with_the_same_value_and_state() {
    check_single_row_continuation(&["asi"]);
}

#[test]
fn mama_and_fama_continue_one_row_with_the_same_values_and_state() {
    check_single_row_continuation(&["mama", "mama.fama"]);
}

fn check_single_row_continuation(lines: &[&str]) {
    const END: usize = 120;
    for data in matrix::classes(END) {
        let df = &data.frame;
        for &text in lines {
            let node = parse(text).unwrap();
            let mut state = capture_prefix(df, &node, 75, Default::default()).unwrap().unwrap();
            let full = execute(df, &node, Default::default()).unwrap();
            for row in 75..END {
                let (tail, next) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &state, row..row + 1, 0, budget)
                }.unwrap().unwrap();
                let want = full.slice(row, row + 1).unwrap();
                assert!(tail.equals(&want), "{text} on {} at {row}", data.name);
                if want.is_valid(0) {
                    assert_eq!(tail.get_f64(0).to_bits(), want.get_f64(0).to_bits());
                }
                let want_state = capture_prefix(df, &node, row + 1, Default::default()).unwrap().unwrap();
                assert!(next.state.as_deref().unwrap().iter().map(|x| x.to_bits())
                    .eq(want_state.state.as_deref().unwrap().iter().map(|x| x.to_bits())),
                    "{text} on {} at {row} changed its continuation state", data.name);
                state = next;
            }
        }
    }
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// The first row where `got` and `want` differ.
fn first_diff(got: &[f64], want: &[f64]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("length {} != {}", got.len(), want.len()));
    }
    got.iter().zip(want).position(|(a, b)| !same(*a, *b)).map(|i| format!("row +{i}: {:?} != {:?}", got[i], want[i]))
}

fn full(df: &DataFrame, node: &Ast) -> Option<Column> {
    execute(df, node, Default::default()).ok()
}

/// Check one directive on one data class; returns a description of each failure.
fn check(df: &DataFrame, node: &Ast, expected_inputs: Option<usize>) -> (Vec<String>, bool) {
    let mut fails = Vec::new();
    let n = df.height();
    let Some(whole) = full(df, node) else {
        if expected_inputs.is_some() {
            fails.push("declared continuation failed batch evaluation on the fixture".into());
        }
        return (fails, false);
    };
    let lb = lookback(node);
    let fv = (0..n).find(|&row| whole.is_valid(row) && !whole.get_f64(row).is_nan()).unwrap_or(n);
    let mut froms: BTreeSet<usize> = BTreeSet::new();
    for f in [1, 2, lb.saturating_sub(1), lb, lb + 1, fv.saturating_sub(1), fv, fv + 1, n / 2, n - 1] {
        if (1..n).contains(&f) {
            froms.insert(f);
        }
    }
    let mut completed = false;
    for from in froms {
        let required = expected_inputs.is_some_and(|inputs| from >= inputs);
        let head = df.slice_data(0, from).unwrap();
        if let Err(error) = execute(&head, node, Default::default()) {
            if required { fails.push(format!("from {from}: prefix failed: {error}")); }
            continue;
        }
        let Some(mut state) = capture_prefix(df, node, from, Default::default()).unwrap() else {
            if required { fails.push(format!("from {from}: no checkpoint")); }
            continue;
        };
        let mut at = from;
        for end in [from + 1, (from + 4).min(n), n] {
            if end <= at {
                continue;
            }
            let frame = df.slice_data(0, end).unwrap();
            let Some(want) = full(&frame, node) else {
                if required { fails.push(format!("from {from}: batch failed for chunk {at}..{end}")); }
                break;
            };
            let Some((tail, next)) = {
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, node, &state, at..frame.height(), 0, budget)
            }.unwrap() else {
                if required { fails.push(format!("from {from}: resume declined chunk {at}..{end}")); }
                break;
            };
            if let Some(d) = output_diff(&tail, &want, at..end) {
                fails.push(format!("from {from}: chunk [{at},{end}) {d}"));
                break;
            }
            state = next;
            at = end;
        }
        if at == n {
            completed = true;
            if let Some(fresh) = capture_prefix(df, node, df.height(), Default::default()).unwrap().and_then(|cp| cp.state) {
                if first_diff(state.state.as_deref().unwrap_or_default(), &fresh).is_some() {
                    fails.push(format!("from {from}: carried state {state:?} != fresh {fresh:?}"));
                }
            }
        }
        fails.extend(forming(df, node, from));
    }
    (fails, completed)
}

/// The live tf path: the forming row `from` is re-folded twice from one anchor (the
/// state over the closed rows `[0, from)`); each version equals its full recompute.
fn forming(df: &DataFrame, node: &Ast, from: usize) -> Vec<String> {
    let mut fails = Vec::new();
    let head = df.slice_data(0, from).unwrap();
    if execute(&head, node, Default::default()).is_err() {
        return fails;
    }
    let Some(anchor) = capture_prefix(df, node, from, Default::default()).unwrap() else { return fails };
    for bump in [1.01, 0.97] {
        let mut frame = df.slice_data(0, from).unwrap();
        let scaled = with_last_row_scaled(&df.slice_data(0, from + 1).unwrap(), bump);
        frame.append(&scaled.slice_data(from, from + 1).unwrap()).unwrap();
        let Ok(want) = execute(&frame, node, Default::default()) else { continue };
        let expected = want.is_valid(from).then(|| want.get_f64(from));
        if let Some((tail, _)) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, node, &anchor, from..frame.height(), 0, budget)
        }.unwrap() {
            if let Some(d) = output_diff(&tail, &want, from..frame.height()) {
                fails.push(format!("forming x{bump} at {from}: vec {d}"));
            }
        }
        if let Some((one, _)) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, node, &anchor, from..from + 1, 0, budget)
        }.unwrap() {
            let value = one.is_valid(0).then(|| one.get_f64(0));
            let matches = match (value, expected) {
                (Some(value), Some(expected)) => same(value, expected),
                (None, None) => true,
                _ => false,
            };
            if !matches {
                fails.push(format!("forming x{bump} at {from}: scalar {value:?} != {expected:?}"));
            }
        }
    }
    fails
}

/// A copy of `df` whose last row's high / close are moved (a later fine bar folded in).
fn with_last_row_scaled(df: &DataFrame, k: f64) -> DataFrame {
    let last = df.height() - 1;
    let cols = df
        .names()
        .iter()
        .zip(df.columns())
        .map(|(name, col)| {
            let mut v = col.to_f64_vec().unwrap();
            if name == "close" || name == "high" || name == "volume" {
                v[last] *= k;
            }
            Column::f64(v)
        })
        .collect();
    DataFrame::new(df.names().to_vec(), cols, None).expect("same shape")
}

#[test]
fn resume_equals_full_recompute_for_every_line_class_and_point() {
    use volas_directive::{spec::Resume, types::Node};
    let classes = matrix::classes(ROWS);
    let mut divergent: BTreeMap<(String, &'static str), String> = BTreeMap::new();
    let mut resumable = 0usize;
    let mut required = BTreeSet::new();
    let mut ran = BTreeSet::new();
    let contracts = matrix::resume_contracts();
    let mut covered = BTreeSet::new();
    let lines = matrix::lines();
    assert_eq!(lines.len(), 254, "canonical output inventory");
    for line in &lines {
        for text in matrix::variants(line) {
            let Ok(node) = parse(&text) else { panic!("{text} does not parse") };
            let expected_inputs = contracts.get_key_value(text.as_str()).and_then(|(&name, case)| {
                covered.insert(name);
                case.step_inputs
            });
            for data in &classes {
                let bound = volas_directive::bind_dataframe(&data.frame, &node).unwrap();
                let declared = matches!(bound.node(), Node::Command(command)
                    if command.args.spec().resume(&command.args) != Resume::Recompute);
                let declared_inputs = declared.then(|| bound.resume_inputs());
                assert_eq!(declared_inputs, expected_inputs, "{text} on {}", data.name);
                if expected_inputs.is_some() {
                    required.insert((text.clone(), data.name));
                }
                let (fails, completed) = check(&data.frame, &bound, expected_inputs);
                if completed { ran.insert((text.clone(), data.name)); }
                resumable += usize::from(completed);
                if let Some(first) = fails.first() {
                    divergent.entry((line.head.clone(), data.name)).or_insert(format!("{text}: {first}"));
                }
            }
        }
    }
    assert!(contracts.keys().all(|name| covered.contains(name)));
    eprintln!("{} lines, {resumable} resumable (directive, class) pairs", lines.len());
    assert!(resumable > 50, "only {resumable} resumable (line, class) pairs — the matrix lost its reach");
    let declined: Vec<_> = required.difference(&ran).collect();
    assert!(declined.is_empty(), "declared resume shapes completing no span: {declined:?}");
    assert!(divergent.is_empty(), "{} resume divergences:\n{divergent:#?}", divergent.len());
}

/// The computation together with its carried states (one pass for a recursion that
/// resumes) gives the full computation's values bit for bit, and the states a capture
/// after it gives — on every line, data class and a range of heights.
#[test]
fn a_computation_with_its_states_is_the_full_computation() {
    let mut fails = Vec::new();
    let mut one_pass = 0usize;
    for rows in [7, 40, 160] {
        for data in &matrix::classes(rows) {
            let df = &data.frame;
            let extra = ["ma:5,1", "ma:5,3", "ma:5,4", "ma:5,6", "ma:5,7", "ma:5,8", "kcw:7,4,1.5", "rsi:5@(ma:3)",
                "ema:4@(close+open)", "obv@(wma:3),volume", "ema:3@(ema:4)", "stochrsi.d:5,3,3,0"];
            let lines = matrix::lines();
            let texts = lines.iter().flat_map(matrix::variants).chain(extra.iter().map(|t| t.to_string()));
            for text in texts {
                {
                    let node = parse(&text).unwrap();
                    let Some(whole) = full(df, &node) else { continue };
                    let (col, state, before, _) = crate::owner_cases::PeriodicCapture::new(df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
                    if let Some(d) = output_diff(&col, &whole, 0..whole.len()) {
                        fails.push(format!("{text} [{} {rows}]: values {d}", data.name));
                    }
                    // A batch checkpoint, like a sealed prefix, can retain a
                    // finite seed before the public initial state is available.
                    let want = if text.starts_with("mavp") {
                        let (_, after, prev, _) = session::execute_for_cache(df, &node, Default::default()).unwrap();
                        (after, prev)
                    } else {
                        let endpoint = |end| capture_prefix(df, &node, end, Default::default()).unwrap()
                            .and_then(|point| point.state);
                        (endpoint(rows), endpoint(rows - 1))
                    };
                    let same_state = |a: Option<&[f64]>, b: Option<&[f64]>| match (a, b) {
                        (Some(a), Some(b)) => first_diff(a, b).is_none(),
                        (None, None) => true,
                        _ => false,
                    };
                    if !same_state(state.as_deref(), want.0.as_deref()) || (state.is_some() && !same_state(before.as_deref(), want.1.as_deref())) {
                        fails.push(format!("{text} [{} {rows}]: states {state:?} / {before:?} != {want:?}", data.name));
                    }
                    one_pass += usize::from(state.is_some());
                }
            }
        }
    }
    assert!(one_pass > 1000, "only {one_pass} computations carried states");
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails[..fails.len().min(30)].join("\n"));
}

/// Far into a long series a continuation reads only a trailing window of the frame: for
/// every line, the `Vec` resume and the single-row step from a carried state equal the
/// full recompute — and a line whose spec declares a resume never declines there, also
/// with a missing row inside or before the window.
#[test]
fn a_continuation_far_into_the_series_reads_a_window_exactly() {
    use volas_directive::spec::Resume;
    use volas_directive::types::Node;
    const LONG: usize = 400;
    let classes = matrix::classes(LONG);
    let mut fails = Vec::new();
    let mut stepped = 0usize;
    for line in &matrix::lines() {
        for text in matrix::variants(line) {
            let node = parse(&text).unwrap();
            let declared = match node.node() {
                Node::Command(c) => c.args.spec().resume(&c.args),
                _ => Resume::Recompute,
            };
            let picked = ["walk", "nan-close", "early-missing-bar", "constant"];
            for data in classes.iter().filter(|d| picked.contains(&d.name)) {
                let df = &data.frame;
                let Some(whole) = full(df, &node) else { continue };
                for from in [LONG - 40, LONG - 1] {
                    let head = df.slice_data(0, from).unwrap();
                    if execute(&head, &node, Default::default()).is_err() {
                        continue;
                    }
                    let Some(state) = capture_prefix(df, &node, from, Default::default()).unwrap() else {
                        if declared != Resume::Recompute {
                            fails.push(format!("{text} [{}] from {from}: no state", data.name));
                        }
                        continue;
                    };
                    match {
                        let budget = &mut volas_core::MemoryBudget::host_default();
                        let workspace = budget.workspace("directive resume");
                        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                        crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..df.height(), 0, budget)
                    }.unwrap() {
                        Some((tail, _)) => {
                            if let Some(d) = output_diff(&tail, &whole, from..df.height()) {
                                fails.push(format!("{text} [{}] from {from}: vec {d}", data.name));
                            }
                        }
                        None => fails.push(format!("{text} [{}] from {from}: the vec resume declined", data.name)),
                    }
                    match {
                        let budget = &mut volas_core::MemoryBudget::host_default();
                        let workspace = budget.workspace("directive resume");
                        let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                        crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..from + 1, 0, budget)
                    }.unwrap() {
                        Some((one, _)) => {
                            let v = one.get_f64(0);
                            stepped += 1;
                            if let Some(difference) = output_diff(&one, &whole, from..from + 1) {
                                fails.push(format!("{text} [{}] from {from}: step {v:?}: {difference}", data.name));
                            }
                        }
                        None if declared == Resume::Step => {
                            fails.push(format!("{text} [{}] from {from}: the step declined", data.name));
                        }
                        None => {}
                    }
                }
            }
        }
    }
    // `@` operands evaluated over the window (a pure window or an accumulator) or over
    // the frame (a recursion, a row position), under recursive and window commands
    for text in [
        "rsi:5@(ma:3)", "ema:4@(var:3)", "ma:4@(sum:3@(close-open))", "atr:5@(ma:2@high),low,close",
        "obv@(wma:3),volume", "kama:4@(close*volume)", "sum:3@(ema:4)", "ema:3@(maxindex:4)",
        "macd.signal:5,9,3@(boll.upper:6)", "stddev:5@(ma:3,1)",
    ] {
        let node = parse(text).unwrap();
        for data in classes.iter().filter(|d| ["walk", "nan-close", "early-missing-bar"].contains(&d.name)) {
            let df = &data.frame;
            let whole = full(df, &node).unwrap();
            for from in [LONG - 40, LONG - 1] {
                let state = capture_prefix(df, &node, from, Default::default()).unwrap().unwrap();
                let (tail, _) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..df.height(), 0, budget)
                }.unwrap().unwrap();
                if let Some(d) = output_diff(&tail, &whole, from..df.height()) {
                    fails.push(format!("{text} [{}] from {from}: vec {d}", data.name));
                }
                let (one, _) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(df, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &state, from..from + 1, 0, budget)
                }.unwrap().unwrap();
                let v = one.get_f64(0);
                if let Some(difference) = output_diff(&one, &whole, from..from + 1) {
                    fails.push(format!("{text} [{}] from {from}: step {v:?}: {difference}", data.name));
                }
            }
        }
    }
    assert!(stepped > 500, "only {stepped} steps ran");
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn every_recursive_composite_declares_and_captures_a_continuation() {
    use volas_directive::{spec::Resume, types::Node};
    let data = matrix::classes(400);
    for line in matrix::lines().iter().filter(|l| ["crsi", "stoch_momentum", "apo", "ppo", "macdext", "mavp", "stoch", "stochf", "stochrsi"].contains(&l.head.split('.').next().unwrap())) {
        for text in matrix::variants(line) {
            let node = parse(&text).unwrap();
            if let Node::Command(c) = node.node() {
                if c.args.spec().history(&c.args) == volas_directive::spec::History::Recursive {
                    assert_ne!(c.args.spec().resume(&c.args), Resume::Recompute, "{text}");
                    assert!(capture_prefix(&data[0].frame, &node, 399, Default::default()).unwrap().is_some(), "{text}");
                }
            }
        }
    }
}

/// Verify the language-wide invariant, including the Cartesian product of every MA
/// selector (not just equal-type or rotating mixed examples), at identity and normal
/// periods. This guards removal of the old unsupported-recursion history class.
#[test]
fn every_executable_recursive_line_and_ma_combination_has_a_resume() {
    use volas_directive::{spec::{ArgBound, History, Resume}, types::Node};
    fn check(node: &Ast, text: &str) -> bool {
        let (spec, args) = match node.node() {
            Node::Command(c) => (c.args.spec().clone(), &c.args[..]),
            Node::Name(name) => return check(&volas_directive::bind_command(name, None, &[], &[]).unwrap(), text),
            _ => panic!("inventory entry must name a command: {text}"),
        };
        if spec.history(args) != History::Recursive { return false; }
        assert_ne!(spec.resume(args), Resume::Recompute, "{text}");
        assert!(volas_directive::lookback::history(node).recursive(), "{text}");
        true
    }
    let mut checked = 0;
    for line in matrix::lines() {
        for period in [1, 5] {
            let base: Vec<String> = line.args.iter().map(|a| matrix::token(a, period, false)).collect();
            let slots: Vec<usize> = line.args.iter().enumerate()
                .filter_map(|(i, a)| (a.bound == ArgBound::IntRange(0, 8)).then_some(i)).collect();
            for mut choice in 0..9usize.pow(slots.len() as u32) {
                let mut args = base.clone();
                for &i in &slots { args[i] = (choice % 9).to_string(); choice /= 9; }
                let suffix = if args.is_empty() { String::new() } else { format!(":{}", args.join(",")) };
                let text = format!("{}{suffix}{}", line.head, line.series);
                let node = parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
                checked += usize::from(check(&node, &text));
            }
        }
        for text in matrix::variants(&line) {
            check(&parse(&text).unwrap(), &text);
        }
    }
    assert!(checked > 1500, "only {checked} recursive combinations checked");
}

/// A long undefined prefix still has sliding state, even if the final two rows are
/// inside the first window. Publishing a batch state must preserve that warm-up.
#[test]
fn batch_terminal_states_include_unseeded_and_poisoned_windows() {
    use volas_core::{Column, DataFrame};
    for present in [0, 1, 2, 5, 20, 60] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let x: Vec<f64> = (0..80).map(|i| if i < 80 - present { bad } else { 100.0 + i as f64 / 7.0 }).collect();
            let df = DataFrame::new(vec!["close".into()], vec![Column::f64(x)], None).unwrap();
            for text in ["ma:5", "wma:5", "trima:5", "trima:6", "hma:9", "bbi", "boll.upper:5", "stddev:5", "sum:5", "linearreg:5", "bias:5", "dma.ama:3,5,4", "macdext.signal:3,2,5,5,4,2"] {
                let node = parse(text).unwrap();
                let (col, after, before, _) = crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
                assert!(output_diff(&col, &full(&df, &node).unwrap(), 0..df.height()).is_none(), "{text} {present} {bad}: values");
                for (got, end) in [(after, 80), (before, 79)] {
                    let want = capture_prefix(&df, &node, end, Default::default()).unwrap().unwrap().state.unwrap();
                    let got = got.unwrap();
                    assert!(first_diff(&got, &want).is_none(), "{text} {present} {bad} at {end}: {got:?} != {want:?}");
                }
            }
        }
    }
}

#[test]
fn finite_resume_preserves_hand_calculated_values_at_every_supported_cut() {
    use volas_core::{DType, Validity};
    let prices = [2.0, 4.0, 0.0, 8.0, 16.0, 32.0];
    let validity = Validity::from_valid_iter(6, [true, true, false, true, true, true]).unwrap();
    let frame = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64_with(prices.to_vec(), validity).unwrap()],
        None,
    ).unwrap();
    let options = Default::default();
    for (text, expected) in [
        ("ma:2", [None, Some(3.0), None, Some(6.0), Some(12.0), Some(24.0)]),
        ("sum:2", [None, Some(6.0), None, Some(12.0), Some(24.0), Some(48.0)]),
        ("ema:2", [None, Some(3.0), None, Some(19.0 / 3.0), Some(115.0 / 9.0), Some(691.0 / 27.0)]),
    ] {
        let node = parse(text).unwrap();
        let batch = execute(&frame, &node, options).unwrap();
        assert_eq!(batch.dtype(), DType::F64);
        for (row, want) in expected.iter().copied().enumerate() {
            if let Some(want) = want {
                assert!(batch.is_valid(row));
                assert!((batch.get_f64(row) - want).abs() < 1e-13);
            } else if row == 2 {
                assert!(!batch.is_valid(row));
            } else {
                assert!(!batch.is_valid(row) || batch.get_f64(row).is_nan());
            }
        }
        for cut in [2, 3, 4, 5] {
            let mut budget = volas_core::MemoryBudget::with_cap(Some(1 << 20));
            let point = capture_prefix(&frame, &node, cut, options).unwrap().expect("supported continuation");
            let (tail, end) = {
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&frame, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, cut..6, 0, budget)
            }
                .unwrap().expect("supported continuation completes");
            assert_eq!(end.binding().covered.end, 6);
            assert_eq!(output_diff(&tail, &batch, cut..6), None, "{text} at {cut}");
            let mut cursor = point;
            for (row, expected) in expected.iter().copied().enumerate().skip(cut) {
                let workspace = budget.workspace("one-row continuation");
                let input = crate::operands::Frame::new(&frame, &workspace).with_options(options);
                let (one, next) = crate::exec_resume::resume::execute_resume_in(
                    input, &node, &cursor, row..row + 1, 0, &mut budget,
                ).unwrap().unwrap_or_else(|| panic!("{text}: required single row {row} after cut {cut}"));
                assert_eq!((one.dtype(), one.len()), (DType::F64, 1));
                assert_eq!(next.binding().covered.end, row + 1);
                match expected {
                    Some(want) => {
                        assert!(one.is_valid(0));
                        if text == "ema:2" {
                            assert!((one.get_f64(0) - want).abs() < 1e-13);
                        } else {
                            assert_eq!(one.get_f64(0).to_bits(), want.to_bits());
                        }
                    }
                    None => assert!(!one.is_valid(0)),
                }
                cursor = next;
            }
        }
    }
}

#[test]
fn comparison_distinguishes_output_validity_and_signed_zero() {
    let valid_nan = Column::f64(vec![f64::NAN]);
    let missing_nan = Column::f64_with(vec![f64::NAN], volas_core::Validity::from_valid_iter(1, [false]).unwrap()).unwrap();
    assert!(output_diff(&valid_nan, &missing_nan, 0..1).is_some());
    assert!(output_diff(&Column::f64(vec![-0.0]), &Column::f64(vec![0.0]), 0..1).is_some());
    assert!(output_diff(&Column::f32(vec![0.0]), &Column::f64(vec![0.0]), 0..1).is_some());
}

#[test]
fn replacing_the_forming_walk_bar_resumes_from_the_same_closed_seed() {
    use volas_core::{DType, MemoryBudget};
    let data = matrix::classes(90).into_iter().find(|data| data.name == "walk").unwrap().frame;
    let node = parse("ema:3").unwrap();
    let cut = 45;
    let options = Default::default();
    let point = capture_prefix(&data, &node, cut, options).unwrap().expect("closed EMA seed");
    let prices = data.column("close").unwrap().as_f64().unwrap();
    let seed = prices[..3].iter().sum::<f64>() / 3.0;
    let closed = prices[3..cut].iter().fold(seed, |previous, &price| {
        previous + (price - previous) * 0.5
    });
    let mut budget = MemoryBudget::host_default();
    for factor in [1.01, 0.97] {
        let forming = with_last_row_scaled(&data.slice_data(0, cut + 1).unwrap(), factor);
        let want = closed + (prices[cut] * factor - closed) * 0.5;
        let space = budget.workspace("forming EMA");
        let frame = crate::operands::Frame::new(&forming, &space).with_options(options);
        // Both calls must reach and publish the forming row.
        for end in [forming.height(), cut + 1] {
            let (value, next) = crate::exec_resume::resume::execute_resume_in(
                frame, &node, &point, cut..end, 0, &mut budget,
            ).unwrap().expect("supported forming-row continuation");
            assert_eq!((value.dtype(), value.len()), (DType::F64, 1));
            assert!(value.is_valid(0));
            assert_eq!(value.get_f64(0).to_bits(), want.to_bits(), "factor {factor}");
            assert_eq!(next.at, cut);
            assert_eq!(next.binding().covered, 0..cut + 1);
            assert_eq!(next.binding().phase, volas_directive::live::CheckpointPhase::Forming);
            let state = next.state.as_ref().expect("published continuation words");
            // Directive tag, smoothing schema, period, ready/options tag,
            // absolute cursor, unscaled EMA, finite scale tag, reserved words.
            let wire: [f64; 20] = [
                -271.0, 764_544.0, 3.0, 206_158_430_209.0, 0.0, 0.0,
                46.0, 0.0, 1.0, 45.0, 0.0, want, 0.0, 4_294_967_296.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ];
            assert_eq!(state.len(), wire.len());
            assert_eq!(state.iter().map(|word| word.to_bits()).collect::<Vec<_>>(),
                wire.map(f64::to_bits));
        }
    }
}
