//! A continuation over a frame that dropped the head of its history: the rows a line
//! reads before its first new row must be rows the frame holds. A frame holding fewer
//! of them declines — it never computes on a window missing rows its history has.

#[path = "support/checkpoints.rs"]
mod checkpoints;

#[allow(dead_code)]
mod matrix;

#[path = "support/session.rs"]
mod session;

use volas_core::{Column, DataFrame, MemoryBudget};
use volas_compute::{Clock, IndicatorOptions};
use volas_directive::exec::{execute, execute_resume, replay_in_budget};
use session::capture;
use volas_directive::PreparedCache;
use volas_directive::live::{Checkpoint, LiveFrame};
use volas_directive::lookback::{lookback, reach};
use volas_directive::parse;
use volas_directive::types::Ast;

const ROWS: usize = 80;
const CUT: usize = 40;

fn clocks() -> [IndicatorOptions; 2] {
    [
        IndicatorOptions::default(),
        IndicatorOptions {
            window_clock: Clock::Positions,
            ..Default::default()
        },
    ]
}

fn frame() -> DataFrame {
    let names = ["open", "high", "low", "close"];
    let wave =
        |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let cols = names
        .iter()
        .enumerate()
        .map(|(k, _)| Column::f64((0..ROWS).map(|i| wave(i, k)).collect()))
        .collect();
    DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap()
}

fn bits(col: &Column) -> Vec<Option<u64>> {
    let values = col.to_f64_vec().unwrap();
    (0..col.len())
        .map(|i| col.is_valid(i).then(|| values[i].to_bits()))
        .collect()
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
    "alma:5@(ema:3)",
    "ema:5@(llv:5)",
    "ema:5@(llv:5@(ema:3))",
    "ma:3@(ema:4) // hhv:6@(ema:2)",
];

fn truncated_with_checkpoint(
    full: &LiveFrame,
    text: &str,
    node: &Ast,
    options: IndicatorOptions,
    cp: Checkpoint,
    cut: usize,
    lead: usize,
) -> LiveFrame {
    let mut short = checkpoints::retained(full, cut - lead);
    let r = reach(node);
    let values = Column::na_of(
        execute(full.frame(), node, options).unwrap().dtype(),
        short.height(),
    )
    .unwrap();
    let key = volas_directive::exec::checkpoint_key(node, |name| {
        full.frame().column(name).ok().map(Column::dtype)
    })
    .unwrap();
    let source_binding = short
        .checkpoint_binding(
            key.clone(),
            options,
            short.origin(),
            short.origin() + short.height(),
        )
        .unwrap();
    short
        .publish_computed_in(
            text,
            volas_directive::live::CachePublication::Install {
                values,
                directive: node.clone(),
                reach: r,
                states: [None, None],
                anchors: Vec::new(),
                options,
                binding_key: key,
                source_binding: Some(source_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut carried = short.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].since = 0;
    carried.computed[0].valid_rows = lead;
    carried.computed[0].checkpoint = Some(checkpoints::rebind(full, node, cp));
    carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    let plain = LiveFrame::new(
        DataFrame::new(
            short.frame().names().to_vec(),
            short.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap();
    plain
        .with_continuation(carried, |_| Ok((node.clone(), r)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
}

#[test]
fn a_replay_over_a_frame_missing_the_rows_it_reads_declines() {
    let df = frame();
    let full = LiveFrame::new(df.clone()).unwrap();
    for (options, text) in clocks()
        .into_iter()
        .flat_map(|options| LINES.map(|text| (options, text)))
    {
        let node = parse(text).unwrap();
        let need = operands(text);
        assert!(need > 0, "{text} reads no row before its own");
        let inputs = node.resume_inputs();
        if text.contains("hhv:") {
            assert_eq!(inputs, 1, "the cross needs one external lead row");
        }
        let whole = bits(&execute(&df, &node, options).unwrap());
        let cp = capture(&df, &node, CUT, options)
            .unwrap()
            .unwrap_or_else(|| panic!("{text}: no checkpoint"));
        let raw = options.window_clock == Clock::Observations && text.contains("alma:");
        assert_eq!(cp.state.is_none(), raw, "{text}");
        // A raw observation checkpoint supplies the complete prefix itself.
        for lead in 0..need {
            let mut short =
                truncated_with_checkpoint(&full, text, &node, options, cp.clone(), CUT, lead);
            let result = short.replay_cached(
                text,
                &node,
                (lead, short.height(), 0),
                None,
                &mut MemoryBudget::host_default(),
            );
            if raw || lead >= inputs {
                result.unwrap_or_else(|e| {
                    panic!("{text}: replay_in_budget declined with {lead} lead rows: {e}")
                });
                let got = short
                    .frame()
                    .column(text)
                    .unwrap()
                    .slice(lead, short.height())
                    .unwrap();
                assert_eq!(
                    bits(&got),
                    whole[CUT..],
                    "{text}: a replay_in_budget with {lead} of {need} lead rows"
                );
            } else {
                assert!(
                    result.is_err(),
                    "{text}: a replay_in_budget with {lead} of {need} lead rows must decline"
                );
            }
        }
        // the rows it reads: exact, and so is the replay_in_budget continued from its checkpoint
        let mut held =
            truncated_with_checkpoint(&full, text, &node, options, cp.clone(), CUT, need);
        held.replay_cached(
            text,
            &node,
            (need, held.height(), 0),
            None,
            &mut MemoryBudget::host_default(),
        )
        .unwrap_or_else(|e| panic!("{text}: declined with its lead: {e}"));
        let got = held
            .frame()
            .column(text)
            .unwrap()
            .slice(need, held.height())
            .unwrap();
        assert_eq!(bits(&got), whole[CUT..], "{text}");
        let mid = CUT + 17;
        let (head, cp2) = replay_in_budget(&df, &node, &cp, mid, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        let (tail, _) = replay_in_budget(&df, &node, &cp2, ROWS, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        let joined: Vec<_> = bits(&head).into_iter().chain(bits(&tail)).collect();
        assert_eq!(joined, whole[CUT..], "{text}: chained");
    }
}

#[test]
fn a_resume_over_a_frame_missing_the_rows_it_reads_declines() {
    let df = frame();
    let full = LiveFrame::new(df.clone()).unwrap();
    for (options, text) in clocks()
        .into_iter()
        .flat_map(|options| LINES.map(|text| (options, text)))
    {
        let node = parse(text).unwrap();
        let need = operands(text);
        let inputs = node.resume_inputs();
        if text.contains("hhv:") {
            assert_eq!(inputs, 1, "the cross needs one external lead row");
        }
        let whole = bits(&execute(&df, &node, options).unwrap());
        let state = capture(&df, &node, CUT, options)
            .unwrap()
            .unwrap_or_else(|| panic!("{text}: no state"));
        let raw = options.window_clock == Clock::Observations && text.contains("alma:");
        assert_eq!(state.state.is_none(), raw, "{text}");
        for lead in 0..=need {
            let mut part =
                truncated_with_checkpoint(&full, text, &node, options, state.clone(), CUT, lead);
            let refreshed =
                part.refresh_cached(Some(text), &mut volas_core::MemoryBudget::host_default());
            if lead < inputs && !raw {
                assert!(
                    refreshed.is_err(),
                    "{text}: a resume with {lead} of {need} lead rows must decline"
                );
                continue;
            }
            refreshed.unwrap_or_else(|e| panic!("{text}: declined with its lead: {e}"));
            let got = part
                .frame()
                .column(text)
                .unwrap()
                .slice(lead, part.height())
                .unwrap();
            assert_eq!(bits(&got), whole[CUT..], "{text}");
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
            let Some(state) = capture(&df, &node, from, Default::default()).unwrap() else {
                continue;
            };
            let Some((got, _)) = execute_resume(
                &df,
                &node,
                &state,
                from..ROWS,
                since,
                Default::default(),
                &mut volas_core::MemoryBudget::host_default(),
            )
            .unwrap() else {
                continue;
            };
            assert_eq!(bits(&got), whole[from..], "{text} from {from}");
        }
        // the same rows as a slice that is its own history: its origin is where it starts
        let own = df.slice_data(CUT, ROWS).unwrap();
        let alone = bits(&execute(&own, &node, Default::default()).unwrap());
        for from in 1..=lookback(&node) + 2 {
            let Some(state) = capture(&own, &node, from, Default::default()).unwrap() else {
                continue;
            };
            let Some((got, _)) = execute_resume(
                &own,
                &node,
                &state,
                from..own.height(),
                0,
                Default::default(),
                &mut volas_core::MemoryBudget::host_default(),
            )
            .unwrap() else {
                continue;
            };
            assert_eq!(
                bits(&got),
                alone[from..],
                "{text} from {from} of its own history"
            );
        }
    }
}

/// A replay_in_budget over no rows gives no values — of the directive's own dtype: a truth line's
/// empty column is boolean, as its values are.
#[test]
fn a_replay_over_no_rows_keeps_the_directives_dtype() {
    let df = frame();
    for (text, dtype) in [
        ("ema:5 >< ema:10", volas_core::DType::Bool),
        ("ema:5", volas_core::DType::F64),
        ("ema:5 > close", volas_core::DType::Bool),
    ] {
        let node = parse(text).unwrap();
        assert_eq!(
            execute(&df, &node, Default::default()).unwrap().dtype(),
            dtype,
            "{text}"
        );
        let cp = capture(&df, &node, CUT, Default::default())
            .unwrap()
            .unwrap();
        let (none, same) = replay_in_budget(&df, &node, &cp, CUT, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        assert_eq!(
            (none.len(), none.dtype(), same.at),
            (0, dtype, cp.at),
            "{text}"
        );
    }
}

/// The history of a cached column in a frame without rows has no checkpoint — and
/// none before the row it starts at.
#[test]
fn a_checkpoint_of_an_empty_or_later_history_is_none() {
    let node = parse("ema:5").unwrap();
    let cached = |mut df: LiveFrame| {
        let col = execute(df.frame(), &node, Default::default()).unwrap();
        df.set_data_column_in("ema:5", col, 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        checkpoints::publish_fixture(&mut df,
            "ema:5",
            (*node).clone(),
            volas_directive::lookback::reach(&node))
        .unwrap();
        df
    };
    let empty = cached(LiveFrame::new(frame().slice_data(0, 0).unwrap()).unwrap());
    for at in [0, 1, 7] {
        assert_eq!(
            volas_directive::checkpoint_at_in(&empty, "ema:5", at, &mut volas_core::MemoryBudget::host_default()).unwrap(),
            None,
            "an empty frame, row {at}"
        );
    }
    assert!(volas_directive::states_at_in(&empty, "ema:5", 0, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .is_none());
    // a history that starts at absolute row 40: no checkpoint as of a row before it
    let later = cached(checkpoints::with_origin(
        frame().slice_data(CUT, ROWS).unwrap(),
        CUT,
    ));
    assert_eq!(later.origin(), CUT);
    for at in [0, CUT - 2, CUT - 1] {
        assert_eq!(
            volas_directive::checkpoint_at_in(&later, "ema:5", at, &mut volas_core::MemoryBudget::host_default()).unwrap(),
            None,
            "row {at} before the history"
        );
    }
    assert!(volas_directive::checkpoint_at_in(&later, "ema:5", CUT + 10, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .is_some());
}

#[test]
fn every_resume_accepts_its_declared_input_reach() {
    const ROWS: usize = 480;
    const CUT: usize = 360;
    let mut df = matrix::classes(ROWS).into_iter().next().unwrap().frame;
    df.set_column("periods", volas_core::Column::f64(vec![3.0; ROWS]))
        .unwrap();
    let full = LiveFrame::new(df.clone()).unwrap();
    let mut tested = 0;
    let mut failures = Vec::new();
    let lines = matrix::lines();
    let directives = lines
        .iter()
        .flat_map(matrix::variants)
        .chain(["adosc:1,1".into()]);
    for text in directives {
        let node = parse(&text).unwrap();
        let Some(state) = capture(&df, &node, CUT, Default::default()).unwrap() else {
            continue;
        };
        let lead = node.resume_inputs().min(CUT);
        let mut head = LiveFrame::new(df.slice_data(0, CUT).unwrap()).unwrap();
        let bound =
            volas_directive::bind_frame(&node, &|name| head.frame().has_column(name))
                .unwrap();
        if PreparedCache::prepare_in(&head, &bound, &text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).is_err() {
            continue;
        }
        PreparedCache::prepare_in(&head, &bound, &text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .publish_in(&mut head, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let mut view = head.slice_rows(CUT - lead, CUT, &mut volas_core::MemoryBudget::host_default()).unwrap();
        view.append_rows(&df.slice_data(CUT, ROWS).unwrap(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let whole = bits(&execute(&df, &node, Default::default()).unwrap());
        let _ = (&full, state);
        tested += 1;
        match view.refresh_cached(Some(&text), &mut volas_core::MemoryBudget::host_default()) {
            Ok(()) => {
                let value = view
                    .frame()
                    .column(&text)
                    .unwrap()
                    .slice(lead, view.height())
                    .unwrap();
                if bits(&value) != whole[CUT..] {
                    failures.push(format!("{text}: different values with {lead} lead rows"));
                }
            }
            Err(err) => failures.push(format!("{text}: declined with its {lead} lead rows: {err}")),
        }
    }
    assert!(tested > 180, "{tested} directives checked");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
