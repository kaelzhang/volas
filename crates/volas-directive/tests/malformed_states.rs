//! A carried state is words a caller hands back, framed by the continuation layer: its
//! leading word names the length of the kernel's part, and the rest follows from the
//! line. Words that do not keep that frame — the length word changed, the state cut or
//! grown — are declined (the caller recomputes), never read past their end. Every
//! resumable output line, by both resumes and by a replay.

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
            let Some(state) = initial_state(&frame, &node, CUT) else { continue };
            lines += 1;
            for words in broken(&state) {
                tried += 1;
                let run = || {
                    let _ = execute_resume(&frame, &node, &words, CUT, ROWS, 0);
                    let mut next = words.clone();
                    let _ = execute_resume_step(&frame, &node, &words, (CUT, 0), &mut next);
                    let cp = volas_core::Checkpoint { at: CUT - 1, state: Some(words.clone().into()), raw: Vec::new() };
                    let _ = replay(&frame, &node, &cp, ROWS, frame.origin());
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err() {
                    failures.push(format!("{text}: a state of {} words ({:?}…) at {}", words.len(), &words[..words.len().min(8)], RAISED.lock().unwrap()));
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
    let one = initial_state(&frame, &parse("keltner").unwrap(), CUT).unwrap();
    for text in ["keltner.upper", "keltner.lower", "kcw"] {
        let node = parse(text).unwrap();
        assert_ne!(initial_state(&frame, &node, CUT).unwrap().len(), one.len(), "{text}");
        assert!(execute_resume(&frame, &node, &one, CUT, ROWS, 0).is_none(), "{text}: resumed from one state");
        let mut next = one.clone();
        assert!(execute_resume_step(&frame, &node, &one, (CUT, 0), &mut next).is_none(), "{text}: stepped from one state");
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
                let Some(state) = initial_state(&data.frame, &node, CUT) else { continue };
                let own = state[0] as usize;
                lines += 1;
                for len in (0..=14).chain([own.saturating_sub(1), own, own + 1, own + 7, 2 * own + 3]) {
                    for fill in fills {
                        let Some(words) = reshaped(&state, len, fill) else { continue };
                        tried += 1;
                        let run = || {
                            let _ = execute_resume(&data.frame, &node, &words, CUT, ROWS, 0);
                            let mut next = words.clone();
                            let _ = execute_resume_step(&data.frame, &node, &words, (CUT, 0), &mut next);
                            let cp = volas_core::Checkpoint { at: CUT - 1, state: Some(words.clone().into()), raw: Vec::new() };
                            let _ = replay(&data.frame, &node, &cp, ROWS, data.frame.origin());
                        };
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err() {
                            failures.push(format!("{text} on {}: a kernel part of {len} × {fill} (its own is {own} words) at {}", data.name, RAISED.lock().unwrap()));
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
    assert!(failures.is_empty(), "{total} panic(s), {} distinct line × site:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn an_early_chain_cursor_cannot_resume_without_the_required_history() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("llv:20@(ema:3)").unwrap();
    let early = initial_state(&frame, &node, 5).unwrap();
    assert!(volas_directive::exec::admits_state(&node, &early));
    assert!(execute_resume(&frame, &node, &early, 5, 6, 0).is_some());
    assert!(execute_resume(&frame, &node, &early, CUT, ROWS, 0).is_none());
}

#[test]
fn a_chain_cursor_must_hold_at_least_one_row() {
    let frame = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    let node = parse("llv:20@(ema:3)").unwrap();
    let mut state = initial_state(&frame, &node, CUT).unwrap();
    let span = state[0] as usize;
    state[0] = 0.0;
    state.truncate(state.len() - span);
    assert!(!volas_directive::exec::admits_state(&node, &state));
}
