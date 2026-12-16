//! A carried state is words a caller hands back, framed by the continuation layer: its
//! leading word names the length of the kernel's part, and the rest follows from the
//! line. Words that do not keep that frame — the length word changed, the state cut or
//! grown — are declined (the caller recomputes), never read past their end, and a
//! declined scalar step leaves its `next` untouched. Every resumable output line, by
//! both resumes and by a replay.

#[allow(dead_code)]
use crate::fixture_matrix as matrix;
use crate::checkpoint_fixtures as checkpoints;
use crate::session_fixtures as session;

use volas_core::{DataFrame, MemoryBudget};
use volas_directive::live::{Checkpoint, LiveFrame};
use volas_directive::types::{Ast, Continuation};

use session::capture;
use volas_directive::parse;

const ROWS: usize = 120;
const CUT: usize = 90;

/// `state` with its length word replaced by each hostile value, then cut short and
/// grown.
fn broken(state: &[f64]) -> Vec<Vec<f64>> {
    let hostile = [f64::NAN, f64::INFINITY, -1.0, 0.0, 1.0, 255.0, 1e9, 1.8446744073709552e19, 1e300];
    let mut out: Vec<Vec<f64>> = hostile.iter().filter(|bad| state.first().is_some_and(|w| w.to_bits() != bad.to_bits())).map(|&bad| {
        let mut s = state.to_vec();
        s[0] = bad;
        s
    }).collect();
    for len in [0, 1, 2, 5, 6, 7, state.len() / 2, state.len().saturating_sub(1), state.len() + 1, 2 * state.len() + 3] {
        if len != state.len() {
            let mut s = state.to_vec();
            s.resize(len, 0.0);
            out.push(s);
        }
    }
    out
}

fn point(frame: &DataFrame, node: &Ast, end: usize, words: &[f64]) -> Checkpoint {
    checkpoints::standalone_state(frame, node, 0, end, words)
}

fn state_words(frame: &DataFrame, node: &Ast, end: usize) -> Option<Vec<f64>> {
    capture(frame, node, end.min(frame.height()), Default::default())
        .unwrap()
        .and_then(|cp| cp.state.map(|s| s.to_vec()))
}

fn valid(node: &Ast, checkpoint: &Checkpoint) -> bool {
    let binding = checkpoint.binding();
    volas_directive::exec::validate_checkpoint_record(node, &binding.key, binding.options,
        binding.history_start, checkpoint).is_ok()
}

fn refuse_without_publication(frame: &DataFrame, node: &Ast, words: &[f64]) -> bool {
    let point = point(frame, node, CUT, words);
    let mut budget = MemoryBudget::host_default();
    let result = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, node, &point, CUT..CUT + 1, 0, budget)
    };
    matches!(result, Ok(Some(_))) ||
        (budget.committed() == 0 && point.state.as_deref().unwrap().iter().map(|v| v.to_bits())
            .eq(words.iter().map(|v| v.to_bits())))
}

#[test]
fn a_state_out_of_its_frame_is_declined_never_read_past_its_end() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    // keep the panics quiet, and where each was raised for the report
    static RAISED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        *RAISED.lock().unwrap() = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
    }));
    let (mut lines, mut tried, mut failures) = (0, 0, Vec::new());
    for line in &matrix::lines() {
        for text in matrix::variants(line) {
            let node = parse(&text).unwrap();
            let Some(state) = state_words(&frame, &node, CUT) else { continue };
            lines += 1;
            for words in broken(&state) {
                tried += 1;
                let run = || {
                    let _ = {
                        let budget = &mut volas_core::MemoryBudget::host_default();
                        let workspace = budget.workspace("directive resume");
                        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
                        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &words), CUT..ROWS, 0, budget)
                    };
                    let kept = refuse_without_publication(&frame, &node, &words);
                    let cp = point(&frame, &node, CUT, &words);
                    let _ = crate::owner_cases::CarriedReplay::new(&frame, &node, &cp).through(ROWS, 0, &mut volas_core::MemoryBudget::host_default());
                    kept
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                    Err(_) => failures.push(format!("{text}: a state of {} words ({:?}…) at {}", words.len(), &words[..words.len().min(8)], RAISED.lock().unwrap())),
                    Ok(false) => failures.push(format!("{text}: a declined step wrote `next` from a state of {} words", words.len())),
                    Ok(true) => {}
                }
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(lines > 150 && tried > 2_000, "{lines} lines, {tried} states");
    failures.dedup_by_key(|f| f.split(':').next().map(str::to_owned));
    assert!(failures.is_empty(), "{} line(s) panicked on a state out of its frame:\n{}", failures.len(), failures.join("\n"));
}

/// The Keltner bands and their width continue a pair of states (the EMA's, the ATR's):
/// handed the middle line's single state, they decline.
#[test]
fn a_pair_of_states_is_not_read_out_of_one() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let one = state_words(&frame, &parse("keltner").unwrap(), CUT).unwrap();
    for text in ["keltner.upper", "keltner.lower", "kcw"] {
        let node = parse(text).unwrap();
        assert_ne!(state_words(&frame, &node, CUT).unwrap().len(), one.len(), "{text}");
        assert!({
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &one), CUT..ROWS, 0, budget)
        }.unwrap().is_none(), "{text}: resumed from one state");
        let foreign = point(&frame, &node, CUT, &one);
        assert!({
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &foreign, CUT..CUT + 1, 0, budget)
        }.unwrap().is_none(), "{text}: stepped from one state");
    }
}

/// `state` as the same well-formed frame around a kernel part of `len` words, each
/// `fill` — the frame a state of another line, or one whose counters contradict the
/// rows, arrives in. `None` where `state` is not a single node's frame.
fn payload_start(node: &Ast) -> usize {
    // The wire-format fixtures retain the directive tag plus the current
    // kernel's binding and cursor before corrupting its math payload.
    match node.continuation() {
        Continuation::Own(cmd) if matches!((cmd.name.as_str(), cmd.sub.as_deref()),
            ("ema" | "smma" | "keltner", None)) => 11,
        _ => 32,
    }
}

fn reshaped(node: &Ast, state: &[f64], len: usize, fill: f64) -> Option<Vec<f64>> {
    let header = state.get(..payload_start(node))?;
    let mut words = header.to_vec();
    words.extend(std::iter::repeat_n(fill, len));
    Some(words)
}

/// A kernel takes the words of its state by position. A well-formed frame can hold a
/// kernel part of any length and any words — another line's state, or counters that
/// contradict the rows they count: it is declined, or resumed to some value, and never
/// read out of bounds nor counted past a counter's range. On clean rows and on rows
/// with missing values (whose windows count them), under overflow checks too.
#[test]
fn a_kernel_part_of_another_shape_is_never_read_out_of_bounds() {
    let frames: Vec<_> = matrix::classes(ROWS).into_iter().filter(|d| ["walk", "periodic-missing", "inf"].contains(&d.name)).collect();
    assert_eq!(frames.len(), 3);
    static RAISED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        *RAISED.lock().unwrap() = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
    }));
    let fills = [0.0, 1.0, 3.0, 0.5, -1.0, f64::NAN, 9007199254740993.0, 1.8446744073709552e19, 1e300];
    let (mut lines, mut tried, mut failures) = (0, 0, Vec::new());
    for data in &frames {
        for line in &matrix::lines() {
            for text in matrix::variants(line) {
                let node = parse(&text).unwrap();
                let Some(state) = state_words(&data.frame, &node, CUT) else { continue };
                let own = state.len().saturating_sub(payload_start(&node));
                lines += 1;
                for len in (0..=14).chain([own.saturating_sub(1), own, own + 1, own + 7, 2 * own + 3]) {
                    for fill in fills {
                        let Some(words) = reshaped(&node, &state, len, fill) else { continue };
                        tried += 1;
                        let run = || {
                            let _ = {
                                let budget = &mut volas_core::MemoryBudget::host_default();
                                let workspace = budget.workspace("directive resume");
                                let frame = crate::operands::Frame::new(&data.frame, &workspace).with_options(Default::default());
                                crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&data.frame, &node, CUT, &words), CUT..ROWS, 0, budget)
                            };
                            let kept = refuse_without_publication(&data.frame, &node, &words);
                            let cp = point(&data.frame, &node, CUT, &words);
                            let _ = crate::owner_cases::CarriedReplay::new(&data.frame, &node, &cp).through(ROWS, 0, &mut volas_core::MemoryBudget::host_default());
                            kept
                        };
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                            Err(_) => failures.push(format!("{text} on {}: a kernel part of {len} × {fill} (its own is {own} words) at {}", data.name, RAISED.lock().unwrap())),
                            Ok(false) => failures.push(format!("{text} on {}: a kernel part of {len} × {fill}: a declined step wrote `next` at the step", data.name)),
                            Ok(true) => {}
                        }
                    }
                }
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(lines > 450 && tried > 50_000, "{lines} lines, {tried} states");
    let total = failures.len();
    failures.sort();
    failures.dedup_by_key(|f| (f.split(" on ").next().map(str::to_owned), f.rsplit(" at ").next().map(str::to_owned)));
    assert!(failures.is_empty(), "{total} failure(s), {} distinct line × site:\n{}", failures.len(), failures.join("\n"));
}

/// A step stages its new state and publishes it only when every node of a chain and its
/// expression succeed: a state the first node, a later node or the expression declines
/// leaves `next` as the caller handed it in. Every word of each chain's own state, each
/// set to every hostile value; and a single node's kernel part of another shape.
#[test]
fn a_rejected_step_preserves_the_output_words() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let mut failures = Vec::new();
    let ema = parse("ema:3").unwrap();
    let state = state_words(&frame, &ema, CUT).unwrap();
    if !refuse_without_publication(&frame, &ema, &reshaped(&ema, &state, 2, 0.0).unwrap()) {
        failures.push("ema:3: a kernel part of two words".to_owned());
    }
    let (mut declined, mut stepped) = (0, 0);
    for text in ["ema:5@(ema:3)", "ma:5@(ema:3)", "ema:3-ema:5", "ema:4@(rsi:3)+sar", "rsi:5@(ema:4@(close+open))",
                 "ema:5@(kama:4)", "atr:4@(ema:2@high),low,close", "ema:3@(ema:2@(ema:2))"] {
        let node = parse(text).unwrap();
        let state = state_words(&frame, &node, CUT).unwrap();
        let original = point(&frame, &node, CUT, &state);
        if {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &original, CUT..CUT + 1, 0, budget)
        }.unwrap().is_none() {
            failures.push(format!("{text}: its own state does not step"));
        }
        for at in 0..state.len() {
            for value in [f64::NAN, f64::INFINITY, -1.0, 0.5, 1e300, state[at] + 1.0] {
                let mut words = state.clone();
                words[at] = value;
                let candidate = point(&frame, &node, CUT, &words);
                let mut budget = MemoryBudget::host_default();
                match {
                    let budget = &mut budget;
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &candidate, CUT..CUT + 1, 0, budget)
                }.unwrap() {
                    Some(_) => stepped += 1,
                    None if budget.committed() == 0 && candidate.state.as_deref().unwrap().iter().map(|v| v.to_bits())
                        .eq(words.iter().map(|v| v.to_bits())) => declined += 1,
                    None => failures.push(format!("{text}: word {at} = {value}")),
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} declined step(s) changed output words: {failures:?}", failures.len());
    assert!(declined > 100 && stepped > 100, "{declined} declined, {stepped} stepped");
}

#[test]
fn an_early_chain_cursor_cannot_resume_without_the_required_history() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("alma:20@(ema:3)").unwrap();
    let early = capture(&frame, &node, 5, Default::default()).unwrap().unwrap();
    assert!(valid(&node, &early));
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &early, 5..6, 0, budget)
    }.unwrap().is_some());
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &early, CUT..ROWS, 0, budget)
    }.unwrap().is_none());
}

#[test]
fn a_chain_cursor_must_hold_at_least_one_row() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("alma:20@(ema:3)").unwrap();
    let raw = capture(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    assert!(raw.state.is_none() && raw.observation_positions().is_some());
    assert!(valid(&node, &raw));
    assert_eq!(raw.at + 1, CUT);
    assert!(raw.raw_rows <= volas_directive::lookback::lookback(&node));
    let options = volas_compute::IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    let checkpoint = capture(&frame, &node, CUT, options).unwrap().unwrap();
    assert!(valid(&node, &checkpoint));
    let mut state = checkpoint.state.as_deref().unwrap().to_vec();
    let span = state[0] as usize;
    state[0] = 0.0;
    state.truncate(state.len() - span);
    let malformed = Checkpoint::with_state_in(checkpoint.binding().clone(), volas_compute::StateWords::from_vec_in(state, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!valid(&node, &malformed));
}

#[test]
fn a_missing_row_cannot_resume_a_kernel_of_the_wrong_shape() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("ema:3").unwrap();
    let state = state_words(&frame, &node, CUT).unwrap();
    let broken = reshaped(&node, &state, 1, 2.0).unwrap();
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &state), CUT..CUT + 1, 0, budget)
    }.unwrap().unwrap().0.to_f64_vec().unwrap()[0].is_nan());
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &broken), CUT..CUT + 1, 0, budget)
    }.unwrap().is_none());
}

#[test]
fn a_missing_row_cannot_step_a_kernel_of_the_wrong_shape() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("ema:3").unwrap();
    let state = state_words(&frame, &node, CUT).unwrap();
    let broken = reshaped(&node, &state, 1, 2.0).unwrap();
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let invalid = point(&frame, &node, CUT, &broken);
    let mut budget = MemoryBudget::host_default();
    assert!({
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &invalid, CUT..CUT + 1, 0, budget)
    }.unwrap().is_none());
    assert!(invalid.state.as_deref().unwrap().iter().map(|v| v.to_bits()).eq(broken.iter().map(|v| v.to_bits())));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn an_all_missing_tail_still_admits_the_variable_period_kernel() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("mavp:2,10,1@close,volume").unwrap();
    let state = state_words(&frame, &node, CUT).unwrap();
    let mut broken = state.clone();
    broken[6] = -1.0;
    assert!(!valid(&node, &point(&frame, &node, CUT, &broken)));
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT..].fill(f64::NAN);
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let (values, next) = {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &state), CUT..ROWS, 0, budget)
    }.unwrap().unwrap();
    assert!(values.to_f64_vec().unwrap().iter().all(|value| value.is_nan()));
            let fresh = capture(&frame, &node, ROWS, Default::default()).unwrap().unwrap();
    assert_eq!(next.binding(), fresh.binding());
    assert!(next.state.as_deref().unwrap().iter().map(|v| v.to_bits()).eq(fresh.state.as_deref().unwrap().iter().map(|v| v.to_bits())));
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &broken), CUT..ROWS, 0, budget)
    }.unwrap().is_none());
}

#[test]
fn missing_rows_preserve_a_valid_unseeded_cursor() {
    let frame = volas_core::DataFrame::new(vec!["close".into()],
        vec![volas_core::Column::f64_with(vec![1.0, 0.0], volas_core::Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap()], None).unwrap();
    let node = parse("ema:10").unwrap();
    let state = capture(&frame, &node, 1, Default::default()).unwrap().unwrap();
    let expected = capture(&frame, &node, 2, Default::default()).unwrap().unwrap();
    assert_eq!(state.at, 0);
    let words = |state: &Checkpoint| state.state.as_deref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (values, next) = {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 1..2, 0, budget)
    }.unwrap().unwrap();
    assert!(!values.is_valid(0));
    assert_eq!(words(&next), words(&expected));
    assert_eq!(next.binding().covered, 0..2);
}

#[test]
fn an_invalid_variable_period_cursor_cannot_restart_from_the_origin() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    for text in ["mavp:2,10,1@close,volume", "ema:2@(mavp:2,10,1@close,volume)"] {
        let node = parse(text).unwrap();
        let mut state = state_words(&frame, &node, CUT).unwrap();
        state[0] = -1.0;
        assert!(!valid(&node, &point(&frame, &node, CUT, &state)));
        assert!({
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &state), CUT..ROWS, 0, budget)
        }.unwrap().is_none(), "{text}");
    }
}

#[test]
fn an_idle_finite_window_accepts_missing_tail_rows() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[19] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let node = parse("ma:5").unwrap();
    let state = state_words(&frame, &node, 20).unwrap();
    let prefix = frame.slice_data(0, 20).unwrap();
    assert!(!valid(&node, &point(&frame, &node, CUT, &state)));
    let point = point(&prefix, &node, 20, &state);
    assert!(valid(&node, &point));
    let (values, next) = {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&prefix, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 20..20, 0, budget)
    }.unwrap().unwrap();
    assert!(values.is_empty());
    assert_eq!(next.binding(), point.binding());
    assert!(next.state.as_deref().unwrap().iter().map(|word| word.to_bits()).eq(state.iter().map(|word| word.to_bits())));
}

#[test]
fn an_idle_step_admits_only_its_own_kernel() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("wma:5").unwrap();
    let state = state_words(&frame, &node, CUT).unwrap();
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &state), CUT..CUT, 0, budget)
    }.unwrap().is_some());
    let unrelated = reshaped(&node, &state, 1, 999.0).unwrap();
    assert!(!valid(&node, &point(&frame, &node, CUT, &unrelated)));
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &unrelated), CUT..CUT, 0, budget)
    }.unwrap().is_none());
}

#[test]
fn a_stateless_kernel_never_carries_kernel_words() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    for text in ["avgprice", "medprice", "typprice", "wclprice", "tr", "bop",
                 "mom:3", "roc:3", "rocp:3", "rocr:3", "rocr100:3"] {
        let node = parse(text).unwrap();
        let state = state_words(&frame, &node, CUT).unwrap();
        assert!(valid(&node, &point(&frame, &node, CUT, &state)), "{text}");
        let unrelated = reshaped(&node, &state, 1, 0.0).unwrap();
        assert!(!valid(&node, &point(&frame, &node, CUT, &unrelated)), "{text}");
        assert!({
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point(&frame, &node, CUT, &unrelated), CUT..CUT + 1, 0, budget)
        }.unwrap().is_none(), "{text}");
    }
}

#[test]
fn an_early_mavp_chain_cursor_cannot_restart_a_later_suffix() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("llv:20@(mavp:2,10,1@close,periods)").unwrap();
    let early = capture(&frame, &node, 5, Default::default()).unwrap().unwrap();
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &early, 5..6, 0, budget)
    }.unwrap().is_some());
    assert!({
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &early, CUT..ROWS, 0, budget)
    }.unwrap().is_none());
}

#[test]
fn raw_checkpoint_replay_requires_the_full_prefix_even_with_an_empty_tail() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let _live = LiveFrame::new(frame.clone()).unwrap();
    let node = parse("ema:24").unwrap();
    let raw = frame.column("close").unwrap().clone();
    let valid = Checkpoint::with_raw_in(checkpoints::standalone_binding(&frame, &node, 0, 20), vec![("close".into(), raw.slice(0, 20).unwrap())], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(crate::owner_cases::CarriedReplay::new(&frame, &node, &valid).through(21, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_some());
    let short = Checkpoint::with_raw_in(checkpoints::standalone_binding(&frame, &node, 16, 20), vec![("close".into(), raw.slice(16, 20).unwrap())], &mut volas_core::MemoryBudget::host_default()).unwrap();
    for end in [20, 21] {
        assert!(crate::owner_cases::CarriedReplay::new(&frame, &node, &short).through(end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none(), "{end}");
    }
}

#[test]
fn a_rebuilt_mavp_chain_keeps_seeds_for_later_periods() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let mut periods = vec![2.0; ROWS];
    periods[90..100].fill(4.0);
    periods[100..].fill(8.0);
    frame.set_column("periods", volas_core::Column::f64(periods)).unwrap();
    let node = parse("mavp:2,10,1@close,periods+ema:3").unwrap();
    let early = capture(&frame, &node, 90, Default::default()).unwrap().unwrap();
    let (_, boundary) = {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &early, 90..100, 0, budget)
    }.unwrap().unwrap();
    let (tail, _) = {
        let budget = &mut volas_core::MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &node, &boundary, 100..frame.height(), 0, budget)
    }.unwrap().unwrap();
    let full = volas_directive::exec::execute(&frame, &node, Default::default()).unwrap();
    assert_eq!(tail.to_f64_vec().unwrap(), full.to_f64_vec().unwrap()[100..]);
}
