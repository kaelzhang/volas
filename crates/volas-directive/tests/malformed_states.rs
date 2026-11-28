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
                    let _ = replay(&frame, &node, &cp, ROWS);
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
