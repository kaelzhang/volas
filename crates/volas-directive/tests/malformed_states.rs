//! A carried state is words a caller hands back, framed by the continuation layer: its
//! leading word names the length of the kernel's part, and the rest follows from the
//! line. Words that do not keep that frame — the length word changed, the state cut or
//! grown — are declined (the caller recomputes), never read past their end, and a
//! declined scalar step leaves its `next` untouched. Every resumable output line, by
//! both resumes and by a replay.

#[allow(dead_code)]
mod matrix;

use volas_directive::exec::{execute_resume, execute_resume_step, initial_state, replay};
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

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

/// One scalar step from `words` into a `next` of sentinels: whether a declined step left
/// every word of `next` as handed in (a step that continues may write it).
fn step_keeps_next(frame: &volas_core::DataFrame, node: &volas_directive::types::Ast, words: &[f64]) -> bool {
    let mut next = vec![SENTINEL; words.len()];
    let stepped = execute_resume_step(frame, node, words, (CUT, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default());
    stepped.is_some() || next.iter().all(|x| x.to_bits() == SENTINEL.to_bits())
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
            let Some(state) = initial_state(&frame, &node, CUT, Default::default()).unwrap() else { continue };
            lines += 1;
            for words in broken(&state) {
                tried += 1;
                let run = || {
                    let _ = execute_resume(&frame, &node, &words, CUT, ROWS, 0);
                    let kept = step_keeps_next(&frame, &node, &words);
                    let cp = volas_core::Checkpoint::with_state(CUT - 1, words.clone().try_into().unwrap());
                    let _ = replay(&frame, &node, &cp, ROWS, frame.origin());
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
    let one = initial_state(&frame, &parse("keltner").unwrap(), CUT, Default::default()).unwrap().unwrap();
    for text in ["keltner.upper", "keltner.lower", "kcw"] {
        let node = parse(text).unwrap();
        assert_ne!(initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap().len(), one.len(), "{text}");
        assert!(execute_resume(&frame, &node, &one, CUT, ROWS, 0).unwrap().is_none(), "{text}: resumed from one state");
        let mut next = one.clone();
        assert!(execute_resume_step(&frame, &node, &one, (CUT, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default()).is_none(), "{text}: stepped from one state");
    }
}

/// `state` as the same well-formed frame around a kernel part of `len` words, each
/// `fill` — the frame a state of another line, or one whose counters contradict the
/// rows, arrives in. `None` where `state` is not a single node's frame.
fn reshaped(state: &[f64], len: usize, fill: f64) -> Option<Vec<f64>> {
    let own = *state.first()? as usize;
    let tails = state.get(6 + own..)?;
    let mut words = vec![len as f64];
    words.extend_from_slice(&state[1..6]);
    words.extend(std::iter::repeat_n(fill, len));
    words.extend_from_slice(tails);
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
                let Some(state) = initial_state(&data.frame, &node, CUT, Default::default()).unwrap() else { continue };
                let own = state[0] as usize;
                lines += 1;
                for len in (0..=14).chain([own.saturating_sub(1), own, own + 1, own + 7, 2 * own + 3]) {
                    for fill in fills {
                        let Some(words) = reshaped(&state, len, fill) else { continue };
                        tried += 1;
                        let run = || {
                            let _ = execute_resume(&data.frame, &node, &words, CUT, ROWS, 0);
                            let kept = step_keeps_next(&data.frame, &node, &words);
                            let cp = volas_core::Checkpoint::with_state(CUT - 1, words.clone().try_into().unwrap());
                            let _ = replay(&data.frame, &node, &cp, ROWS, data.frame.origin());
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
    let ema = initial_state(&frame, &parse("ema:3").unwrap(), CUT, Default::default()).unwrap().unwrap();
    if !step_keeps_next(&frame, &parse("ema:3").unwrap(), &reshaped(&ema, 2, 0.0).unwrap()) {
        failures.push("ema:3: a kernel part of two words".to_owned());
    }
    let (mut declined, mut stepped) = (0, 0);
    for text in ["ema:5@(ema:3)", "ma:5@(ema:3)", "ema:3-ema:5", "ema:4@(rsi:3)+sar", "rsi:5@(ema:4@(close+open))",
                 "ema:5@(kama:4)", "atr:4@(ema:2@high),low,close", "ema:3@(ema:2@(ema:2))"] {
        let node = parse(text).unwrap();
        let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
        let mut next = vec![SENTINEL; state.len()];
        if execute_resume_step(&frame, &node, &state, (CUT, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default()).is_none() {
            failures.push(format!("{text}: its own state does not step"));
        }
        for at in 0..state.len() {
            for value in [f64::NAN, f64::INFINITY, -1.0, 0.5, 1e300, state[at] + 1.0] {
                let mut words = state.clone();
                words[at] = value;
                let mut next = vec![SENTINEL; words.len()];
                match execute_resume_step(&frame, &node, &words, (CUT, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default()) {
                    Some(_) => stepped += 1,
                    None if next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()) => declined += 1,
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
    let node = parse("llv:20@(ema:3)").unwrap();
    let early = initial_state(&frame, &node, 5, Default::default()).unwrap().unwrap();
    assert!(volas_directive::exec::admits_state(&node, &early));
    assert!(execute_resume(&frame, &node, &early, 5, 6, 0).unwrap().is_some());
    assert!(execute_resume(&frame, &node, &early, CUT, ROWS, 0).unwrap().is_none());
}

#[test]
fn a_chain_cursor_must_hold_at_least_one_row() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("llv:20@(ema:3)").unwrap();
    let mut state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    let span = state[0] as usize;
    state[0] = 0.0;
    state.truncate(state.len() - span);
    assert!(!volas_directive::exec::admits_state(&node, &state));
}

#[test]
fn a_missing_row_cannot_resume_a_kernel_of_the_wrong_shape() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("ema:3").unwrap();
    let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    let broken = reshaped(&state, state[0] as usize + 1, 2.0).unwrap();
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    assert!(execute_resume(&frame, &node, &state, CUT, CUT + 1, 0).unwrap().unwrap().0.to_f64_vec().unwrap()[0].is_nan());
    assert!(execute_resume(&frame, &node, &broken, CUT, CUT + 1, 0).unwrap().is_none());
}

#[test]
fn a_missing_row_cannot_step_a_kernel_of_the_wrong_shape() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("ema:3").unwrap();
    let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    let broken = reshaped(&state, state[0] as usize + 1, 2.0).unwrap();
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let mut next = vec![SENTINEL; broken.len()];
    assert!(execute_resume_step(&frame, &node, &broken, (CUT, 0), &mut next,
        &mut volas_directive::exec::ResumeScratch::default()).is_none());
    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
}

#[test]
fn an_all_missing_tail_still_admits_the_variable_period_kernel() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("mavp:2,10,1@close,volume").unwrap();
    let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    let mut broken = state.clone();
    broken[6] = -1.0;
    assert!(!volas_directive::exec::admits_state(&node, &broken));
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[CUT..].fill(f64::NAN);
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let (values, next) = execute_resume(&frame, &node, &state, CUT, ROWS, 1).unwrap().unwrap();
    assert!(values.to_f64_vec().unwrap().iter().all(|value| value.is_nan()));
    assert_eq!(next, state);
    assert!(execute_resume(&frame, &node, &broken, CUT, ROWS, 1).unwrap().is_none());
}

#[test]
fn missing_rows_preserve_a_valid_unseeded_cursor() {
    let frame = volas_core::DataFrame::new(vec!["close".into()],
        vec![volas_core::Column::f64(vec![1.0, f64::NAN])], None).unwrap();
    let node = parse("ema:10").unwrap();
    let state = initial_state(&frame, &node, 1, Default::default()).unwrap().unwrap();
    assert_eq!(state[0], 0.0);
    let words = |state: &[f64]| state.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (values, next) = execute_resume(&frame, &node, &state, 1, 2, 0).unwrap().unwrap();
    assert!(values.to_f64_vec().unwrap()[0].is_nan());
    assert_eq!(words(&next), words(&state));
    let mut next = vec![SENTINEL; state.len()];
    let value = execute_resume_step(&frame, &node, &state, (1, 0), &mut next,
        &mut volas_directive::exec::ResumeScratch::default()).unwrap();
    assert!(value.is_nan());
    assert_eq!(words(&next), words(&state));
}

#[test]
fn an_invalid_variable_period_cursor_cannot_restart_from_the_origin() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    for text in ["mavp:2,10,1@close,volume", "ema:2@(mavp:2,10,1@close,volume)"] {
        let node = parse(text).unwrap();
        let mut state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
        state[0] = -1.0;
        assert!(!volas_directive::exec::admits_state(&node, &state));
        assert!(execute_resume(&frame, &node, &state, CUT, ROWS, frame.origin()).unwrap().is_none(), "{text}");
    }
}

#[test]
fn an_idle_finite_window_accepts_missing_tail_rows() {
    let mut frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let mut close = frame.column("close").unwrap().to_f64_vec().unwrap();
    close[19] = f64::NAN;
    frame.set_column("close", volas_core::Column::f64(close)).unwrap();
    let node = parse("ma:5").unwrap();
    let state = initial_state(&frame, &node, 20, Default::default()).unwrap().unwrap();
    let empty = frame.slice_data(20, 20).unwrap();
    assert!(volas_directive::exec::admits_state(&node, &state));
    assert!(execute_resume(&empty, &node, &state, 0, 0, 0).unwrap().is_some());
}

#[test]
fn an_idle_step_admits_only_its_own_kernel() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("wma:5").unwrap();
    let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
    assert!(execute_resume(&frame, &node, &state, CUT, CUT, 0).unwrap().is_some());
    let unrelated = reshaped(&state, 1, 999.0).unwrap();
    assert!(!volas_directive::exec::admits_state(&node, &unrelated));
    assert!(execute_resume(&frame, &node, &unrelated, CUT, CUT, 0).unwrap().is_none());
}

#[test]
fn a_stateless_kernel_never_carries_kernel_words() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    for text in ["avgprice", "medprice", "typprice", "wclprice", "tr", "bop",
                 "mom:3", "roc:3", "rocp:3", "rocr:3", "rocr100:3"] {
        let node = parse(text).unwrap();
        let state = initial_state(&frame, &node, CUT, Default::default()).unwrap().unwrap();
        assert!(volas_directive::exec::admits_state(&node, &state), "{text}");
        let unrelated = reshaped(&state, 1, 0.0).unwrap();
        assert!(!volas_directive::exec::admits_state(&node, &unrelated), "{text}");
        assert!(execute_resume(&frame, &node, &unrelated, CUT, CUT + 1, 0).unwrap().is_none(), "{text}");
    }
}

#[test]
fn an_early_mavp_chain_cursor_cannot_restart_a_later_suffix() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("llv:20@(mavp:2,10,1@close,periods)").unwrap();
    let early = initial_state(&frame, &node, 5, Default::default()).unwrap().unwrap();
    assert!(execute_resume(&frame, &node, &early, 5, 6, 0).unwrap().is_some());
    assert!(execute_resume(&frame, &node, &early, CUT, ROWS, 0).unwrap().is_none());
}

#[test]
fn raw_checkpoint_replay_requires_the_full_prefix_even_with_an_empty_tail() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("ema:5").unwrap();
    let raw = frame.column("close").unwrap().clone();
    let valid = volas_core::Checkpoint::with_raw(19, 20, vec![("close".into(), raw.slice(0, 20).unwrap())]);
    assert!(replay(&frame, &node, &valid, 21, 0).unwrap().is_some());
    let short = volas_core::Checkpoint::with_raw(19, 4, vec![("close".into(), raw.slice(16, 20).unwrap())]);
    for end in [20, 21] {
        assert!(replay(&frame, &node, &short, end, 0).unwrap().is_none(), "{end}");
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
    let early = initial_state(&frame, &node, 90, Default::default()).unwrap().unwrap();
    let (_, boundary) = execute_resume(&frame, &node, &early, 90, 100, 0).unwrap().unwrap();
    let retained = frame.slice_data(90, ROWS).unwrap();
    let (tail, _) = execute_resume(&retained, &node, &boundary, 10, retained.height(), 0).unwrap().unwrap();
    let full = volas_directive::exec::execute(&frame, &node, Default::default()).unwrap();
    assert_eq!(tail.to_f64_vec().unwrap(), full.to_f64_vec().unwrap()[100..]);
}
