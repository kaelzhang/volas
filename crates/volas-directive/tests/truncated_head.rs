//! A continuation over a frame that dropped the head of its history: the rows a line
//! reads before its first new row must be rows the frame holds. A frame holding fewer
//! of them declines — it never computes on a window missing rows its history has.

#[allow(dead_code)]
mod matrix;

use volas_core::{Column, DataFrame};
use volas_directive::exec::{capture, execute, execute_resume, execute_resume_step, initial_state, replay};
use volas_directive::lookback::{lookback, reach};
use volas_directive::parse;

const ROWS: usize = 80;
const CUT: usize = 40;

fn frame() -> DataFrame {
    let names = ["open", "high", "low", "close"];
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let cols = names.iter().enumerate().map(|(k, _)| Column::f64((0..ROWS).map(|i| wave(i, k)).collect())).collect();
    DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap()
}

fn bits(col: &Column) -> Vec<Option<u64>> {
    let values = col.to_f64_vec().unwrap();
    (0..col.len()).map(|i| col.is_valid(i).then(|| values[i].to_bits())).collect()
}

/// The rows of raw history a continuation of `text` reads before its first new row.
fn operands(text: &str) -> usize {
    let reach = reach(&parse(text).unwrap());
    assert!(reach.history.recursive(), "{text} carries no state");
    reach.resume
}

/// Lines whose continuation reads rows before the new one: an operator or a window over
/// a carried line, a carried line over a window, and both nested.
const LINES: [&str; 6] = [
    "ema:5 >< ema:10",
    "ema:5 >< close",
    "llv:5@(ema:3)",
    "ema:5@(llv:5)",
    "ema:5@(llv:5@(ema:3))",
    "ma:3@(ema:4) // hhv:6@(ema:2)",
];

#[test]
fn a_replay_over_a_frame_missing_the_rows_it_reads_declines() {
    let df = frame();
    for text in LINES {
        let node = parse(text).unwrap();
        let need = operands(text);
        assert!(need > 0, "{text} reads no row before its own");
        let whole = bits(&execute(&df, &node, Default::default()).unwrap());
        let cp = capture(&df, &node, CUT, Default::default()).unwrap().unwrap_or_else(|| panic!("{text}: no checkpoint"));
        // every lead shorter than the rows it reads: declined, never a wrong column
        for lead in 0..need {
            let short = df.slice_data(CUT - lead, ROWS).unwrap();
            if let Some((got, _)) = replay(&short, &node, &cp, short.height(), df.origin()).unwrap() {
                assert_eq!(bits(&got), whole[CUT..], "{text}: a replay with {lead} of {need} lead rows");
                panic!("{text}: a replay with {lead} of {need} lead rows must decline");
            }
        }
        // the rows it reads: exact, and so is the replay continued from its checkpoint
        let held = df.slice_data(CUT - need, ROWS).unwrap();
        let (got, next) = replay(&held, &node, &cp, held.height(), df.origin()).unwrap().unwrap_or_else(|| panic!("{text}: declined with its lead"));
        assert_eq!(bits(&got), whole[CUT..], "{text}");
        assert_eq!(next.at, ROWS - 1);
        let mid = CUT + 17;
        let (head, cp2) = replay(&held, &node, &cp, mid - (CUT - need), df.origin()).unwrap().unwrap();
        let (tail, _) = replay(&df.slice_data(mid - need, ROWS).unwrap(), &node, &cp2, ROWS - (mid - need), df.origin()).unwrap().unwrap();
        let joined: Vec<_> = bits(&head).into_iter().chain(bits(&tail)).collect();
        assert_eq!(joined, whole[CUT..], "{text}: chained");
    }
}

#[test]
fn a_resume_over_a_frame_missing_the_rows_it_reads_declines() {
    let df = frame();
    for text in LINES {
        let node = parse(text).unwrap();
        let need = operands(text);
        let whole = bits(&execute(&df, &node, Default::default()).unwrap());
        let state = initial_state(&df, &node, CUT, Default::default()).unwrap().unwrap_or_else(|| panic!("{text}: no state"));
        for lead in 0..=need {
            let part = df.slice_data(CUT - lead, ROWS).unwrap();
            let rows = execute_resume(&part, &node, &state, lead, part.height(), 0).unwrap();
            let mut next = state.clone();
            let one = execute_resume_step(&part, &node, &state, (lead, 0), &mut next, &mut volas_directive::exec::ResumeScratch::default());
            if lead < need {
                assert!(rows.is_none(), "{text}: a resume with {lead} of {need} lead rows must decline");
                assert!(one.is_none(), "{text}: a step with {lead} of {need} lead rows must decline");
                continue;
            }
            let (got, _) = rows.unwrap_or_else(|| panic!("{text}: declined with its lead"));
            assert_eq!(bits(&got), whole[CUT..], "{text}");
            if let Some(value) = one {
                let want = whole[CUT].map_or(f64::NAN, f64::from_bits);
                assert!(value.to_bits() == want.to_bits() || value.is_nan() && want.is_nan(), "{text}: step {value} != {want}");
            }
        }
    }
}

/// A history that starts at the frame's first row has no rows before it: the same short
/// frames continue it, with the warm-up a full computation has there.
#[test]
fn a_history_starting_at_the_frame_is_continued_from_its_first_rows() {
    let df = frame();
    for text in LINES {
        let node = parse(text).unwrap();
        let whole = bits(&execute(&df, &node, Default::default()).unwrap());
        let since = 0;
        for from in 1..=lookback(&node) + 2 {
            let Some(state) = initial_state(&df, &node, from, Default::default()).unwrap() else { continue };
            let Some((got, _)) = execute_resume(&df, &node, &state, from, ROWS, since).unwrap() else { continue };
            assert_eq!(bits(&got), whole[from..], "{text} from {from}");
        }
        // the same rows as a slice that is its own history: its origin is where it starts
        let own = df.slice_data(CUT, ROWS).unwrap();
        let alone = bits(&execute(&own, &node, Default::default()).unwrap());
        for from in 1..=lookback(&node) + 2 {
            let Some(state) = initial_state(&own, &node, from, Default::default()).unwrap() else { continue };
            let Some((got, _)) = execute_resume(&own, &node, &state, from, own.height(), own.origin()).unwrap() else { continue };
            assert_eq!(bits(&got), alone[from..], "{text} from {from} of its own history");
        }
    }
}

/// A replay over no rows gives no values — of the directive's own dtype: a truth line's
/// empty column is boolean, as its values are.
#[test]
fn a_replay_over_no_rows_keeps_the_directives_dtype() {
    let df = frame();
    for (text, dtype) in [("ema:5 >< ema:10", volas_core::DType::Bool), ("ema:5", volas_core::DType::F64), ("ema:5 > close", volas_core::DType::Bool)] {
        let node = parse(text).unwrap();
        assert_eq!(execute(&df, &node, Default::default()).unwrap().dtype(), dtype, "{text}");
        let cp = capture(&df, &node, CUT, Default::default()).unwrap().unwrap();
        let rest = df.slice_data(CUT - operands(text), ROWS).unwrap();
        let (none, same) = replay(&rest, &node, &cp, operands(text), df.origin()).unwrap().unwrap();
        assert_eq!((none.len(), none.dtype(), same.at), (0, dtype, cp.at), "{text}");
    }
}

/// The history of a cached column in a frame without rows has no checkpoint — and
/// none before the row it starts at.
#[test]
fn a_checkpoint_of_an_empty_or_later_history_is_none() {
    let node = parse("ema:5").unwrap();
    let cached = |df: &DataFrame| {
        let mut df = df.clone();
        df.set_column("ema:5", execute(&df, &node, Default::default()).unwrap()).unwrap();
        df.set_computed("ema:5", std::sync::Arc::new((*node).clone()), volas_directive::lookback::reach(&node)).unwrap();
        df
    };
    let empty = cached(&frame().slice_data(0, 0).unwrap());
    for at in [0, 1, 7] {
        assert_eq!(volas_directive::checkpoint_at(&empty, "ema:5", at).unwrap(), None, "an empty frame, row {at}");
    }
    assert_eq!(volas_directive::states_at(&empty, "ema:5", 0).unwrap(), None);
    // a history that starts at absolute row 40: no checkpoint as of a row before it
    let later = cached(&frame().slice_data(CUT, ROWS).unwrap());
    assert_eq!(later.origin(), CUT);
    for at in [0, CUT - 2, CUT - 1] {
        assert_eq!(volas_directive::checkpoint_at(&later, "ema:5", at).unwrap(), None, "row {at} before the history");
    }
    assert!(volas_directive::checkpoint_at(&later, "ema:5", CUT + 10).unwrap().is_some());
}

#[test]
fn every_resume_accepts_its_declared_input_reach() {
    const ROWS: usize = 480;
    const CUT: usize = 360;
    let mut df = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    df.set_column("periods", volas_core::Column::f64(vec![3.0; ROWS])).unwrap();
    let mut tested = 0;
    let mut failures = Vec::new();
    let lines = matrix::lines();
    let directives = lines.iter().flat_map(matrix::variants).chain(["adosc:1,1".into()]);
    for text in directives {
        let node = parse(&text).unwrap();
        let Some(state) = initial_state(&df, &node, CUT, Default::default()).unwrap() else { continue; };
        let lead = node.resume_inputs().min(CUT);
        let view = df.slice_data(CUT - lead, ROWS).unwrap();
        let whole = bits(&execute(&df, &node, Default::default()).unwrap());
        tested += 1;
        match execute_resume(&view, &node, &state, lead, view.height(), 0).unwrap() {
            Some((value, _)) if bits(&value) == whole[CUT..] => {}
            Some(_) => failures.push(format!("{text}: different values with {lead} lead rows")),
            None => failures.push(format!("{text}: declined with its {lead} lead rows")),
        }
    }
    assert!(tested > 180, "{tested} directives checked");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
