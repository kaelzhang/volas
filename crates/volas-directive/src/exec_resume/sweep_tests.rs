//! Whole-inventory checks of the continuation layer: every output line of the command
//! table, bound here without the binder's last check so the kernels behind it are driven
//! with arguments no directive can carry.

use volas_core::{Column, DataFrame};

use crate::spec::{command_spec, ArgBound, CommandSpec, COMMANDS};
use crate::types::{ArgValue, Ast, Bound, Command, Node};

/// Every output line: each command with no sub-command and with every sub-command
/// token the table names.
fn every_line() -> Vec<(&'static str, Option<String>, CommandSpec)> {
    let src = include_str!("../spec/table.rs");
    let mut tokens: Vec<String> = Vec::new();
    for part in src.split('"').skip(1).step_by(2) {
        if !part.is_empty() && part.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') && !tokens.iter().any(|t| t == part) {
            tokens.push(part.to_string());
        }
    }
    let mut out = Vec::new();
    for &c in COMMANDS {
        for sub in std::iter::once(None).chain(tokens.iter().map(|t| Some(t.clone()))) {
            if let Some(spec) = command_spec(c, sub.as_deref()) {
                out.push((c, sub, spec));
            }
        }
    }
    out
}

/// A line's arguments at their defaults (a required one at a small in-domain value).
fn defaults(spec: &CommandSpec) -> Vec<ArgValue> {
    spec.args
        .iter()
        .map(|a| {
            a.default.value().unwrap_or_else(|| match a.bound {
                ArgBound::IntMin(m) | ArgBound::IntRange(m, _) => ArgValue::Usize(m.max(4)),
                _ => unreachable!("every required argument is an integer"), // LCOV_EXCL_LINE
            })
        })
        .collect()
}

/// The line as a directive over the frame's columns: its required operands filled.
fn directive(name: &str, sub: &Option<String>, spec: CommandSpec, values: Vec<ArgValue>) -> Ast {
    let series = spec.series.iter().map(|s| Node::Name(if s.is_empty() { "close".to_string() } else { String::new() })).collect();
    Ast::bound(Node::Command(Command {
        name: name.to_string(),
        sub: sub.clone(),
        args: Bound { values: values.into_boxed_slice(), spec, bare: None, slot: None },
        series,
    }))
}

fn frame(n: usize) -> DataFrame {
    let names = ["open", "high", "low", "close", "volume"];
    let cols = names.iter().enumerate().map(|(k, _)| {
        Column::f64((0..n).map(|i| 100.0 + ((i * 7 + k * 3) % 13) as f64 + if k == 1 { 20.0 } else if k == 2 { -20.0 } else { 0.0 }).collect())
    }).collect();
    DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap()
}

/// Periods at and past everything a frame can hold, up to the last `usize`.
const EXTREME: [usize; 8] = [
    crate::spec::MAX_LOOKBACK + 2,
    1 << 62,
    usize::MAX / 3 + 1,
    isize::MAX as usize,
    isize::MAX as usize + 1,
    isize::MAX as usize + 2,
    usize::MAX - 1,
    usize::MAX,
];

/// Every line with each of its period arguments (and all of them at once) at `extreme`.
fn extreme_lines(extreme: usize) -> Vec<(String, Ast)> {
    let mut out = Vec::new();
    for (name, sub, spec) in every_line() {
        let periods: Vec<usize> = (0..spec.args.len()).filter(|&i| matches!(spec.args[i].bound, ArgBound::IntMin(_))).collect();
        let mut sets: Vec<Vec<usize>> = periods.iter().map(|&i| vec![i]).collect();
        if periods.len() > 1 { sets.push(periods.clone()); }
        for set in sets {
            let mut values = defaults(&spec);
            for &i in &set { values[i] = ArgValue::Usize(extreme); }
            let text = format!("{name}.{sub:?} {values:?}");
            out.push((text, directive(name, &sub, spec.clone(), values)));
        }
    }
    out
}

/// What went wrong computing `node` over `df`, by every path a frame takes: the plain
/// computation, the computation that captures a cached column's states, the state alone,
/// and both resumes from it. A period no row can meet is a column of missing values or
/// an error — and a state no larger than the rows read.
fn faults(df: &DataFrame, node: &Ast) -> Vec<String> {
    let rows = df.height();
    // `kdj` seeds its recursion at row 0 and reads the window it has so far: it
    // publishes from the first row whatever its period.
    let seeded = matches!(node.node(), Node::Command(c) if c.name == "kdj");
    let unmet = crate::lookback::lookback(node) >= rows && !seeded;
    let state_bound = 64 + 16 * (rows + 2) * df.width();
    let missing = |what: &str, col: &Column| {
        let present = col.as_f64().map_or(0, |v| v.iter().filter(|x| !x.is_nan()).count());
        (unmet && present > 0).then(|| format!("{what}: {present} value(s) before the lookback"))
    };
    let sized = |what: &str, state: Option<&Vec<f64>>| {
        state.filter(|s| s.len() > state_bound).map(|s| format!("{what}: a state of {} words over {rows} rows", s.len()))
    };
    let mut faults = Vec::new();
    faults.extend(crate::exec::execute(df, node).ok().and_then(|col| missing("execute", &col)));
    let cached = super::execute_for_cache(df, node).ok();
    faults.extend(cached.iter().flat_map(|(col, after, before, _)| {
        [missing("execute_for_cache", col), sized("state", after.as_ref()), sized("state before", before.as_ref())]
    }).flatten());
    let state = super::initial_state(df, node, rows).unwrap();
    faults.extend(sized("initial_state", state.as_ref()));
    // a carried state continues over one more row, by both resumes
    let longer = frame(rows + 1);
    let resumed = state.as_ref().and_then(|state| super::execute_resume(&longer, node, state, rows, rows + 1, 0).unwrap());
    faults.extend(resumed.iter().flat_map(|(col, next)| [missing("execute_resume", col), sized("resumed state", Some(next))]).flatten());
    let stepped = state.as_ref().and_then(|state| super::execute_resume_step(&longer, node, state, (rows, 0), &mut state.clone(), &mut crate::exec::ResumeScratch::default()).unwrap());
    faults.extend(stepped.filter(|value| unmet && rows < crate::lookback::lookback(node) && !value.is_nan()).map(|value| format!("execute_resume_step: {value} before the lookback")));
    faults
}

/// No period — however far past what a frame can hold — makes a kernel wrap its row
/// arithmetic, read out of bounds, allocate by the period or publish a value: the
/// kernels are public, and are driven here past the binder's own refusal.
#[test]
fn an_unmeetable_period_is_missing_values_on_every_path() {
    let frames = [frame(0), frame(1), frame(2), frame(10)];
    // keep the panics quiet, and where each was raised for the report
    static RAISED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| *RAISED.lock().unwrap() = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default()));
    let (mut failures, mut cases) = (Vec::new(), 0);
    for extreme in EXTREME {
        for (text, node) in extreme_lines(extreme) {
            cases += 1;
            let all = || frames.iter().flat_map(|df| faults(df, &node)).collect::<Vec<_>>();
            let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(all)).unwrap_or_else(|_| vec![format!("PANIC at {}", RAISED.lock().unwrap())]);
            failures.extend(found.into_iter().map(|fault| format!("{text}: {fault}")));
        }
    }
    std::panic::set_hook(quiet);
    assert!(cases > 1000, "{cases}");
    assert!(failures.is_empty(), "{} of {cases} cases:\n{}", failures.len(), failures.join("\n"));
}

/// What a pickle carries back is admitted only as a state of its own line: every line's
/// own states — the carried pair and a history checkpoint's — are admitted, and no
/// alteration of a word that admission lets through makes a continuation panic or
/// allocate by it; it continues, or declines — leaving the step's `next` untouched — and
/// the caller recomputes.
#[test]
fn a_line_admits_its_own_states_and_no_admitted_alteration_panics() {
    // past every line's warm-up (the Hilbert transform's is the longest), so each
    // carries its seeded kernel words
    let (df, longer) = (frame(128), frame(129));
    static RAISED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| *RAISED.lock().unwrap() = format!("{info}")));
    let (mut failures, mut lines, mut admitted) = (Vec::new(), 0, 0);
    for (name, sub, spec) in every_line() {
        let node = directive(name, &sub, spec.clone(), defaults(&spec));
        let Ok((_, Some(after), before)) = super::execute_with_states(&df, &node) else { continue; };
        lines += 1;
        let sealed = super::capture(&df, &node, df.height()).unwrap().and_then(|point| point.state).map(|words| words.to_vec());
        for (what, own) in [("state", Some(&after)), ("state before", before.as_ref()), ("checkpoint", sealed.as_ref())] {
            if own.is_some_and(|words| !super::admits_state(&node, words)) {
                failures.push(format!("{name}.{sub:?}: its own {what} is refused"));
            }
        }
        // every word: the frame header and kernel words lead every state, the input tails follow
        for at in 0..after.len() {
            for value in [f64::NAN, f64::INFINITY, -1.0, 0.5, 1e15, 1e300, 0.0, after[at] + 1.0] {
                let mut words = after.clone();
                words[at] = value;
                if !super::admits_state(&node, &words) { continue; }
                admitted += 1;
                // a declined step leaves `next` as the caller handed it in
                let sentinel = f64::from_bits(0x7ff8_0000_0000_0042);
                let run = || {
                    let _ = super::execute_resume(&longer, &node, &words, 128, 129, 0);
                    let mut next = vec![sentinel; words.len()];
                    let stepped = super::execute_resume_step(&longer, &node, &words, (128, 0), &mut next, &mut crate::exec::ResumeScratch::default()).unwrap();
                    stepped.is_some() || next.iter().all(|x| x.to_bits() == sentinel.to_bits())
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                    Err(_) => failures.push(format!("{name}.{sub:?}: word {at} = {value}: PANIC {}", RAISED.lock().unwrap())),
                    Ok(false) => failures.push(format!("{name}.{sub:?}: word {at} = {value}: a declined step wrote `next`")),
                    Ok(true) => {}
                }
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(lines > 100 && admitted > 1000, "{lines} lines, {admitted} admitted alterations");
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Every resumable line across the entire command table — plus every MA type variant —
/// admits its own state and refuses a kernel widened by one word or shortened by one word.
#[test]
fn every_resumable_line_rejects_an_extra_or_short_kernel_word() {
    let df = frame(128);
    let mut nodes: Vec<(String, Ast)> = every_line()
        .into_iter()
        .map(|(name, sub, spec)| (format!("{name}.{sub:?}"), directive(name, &sub, spec.clone(), defaults(&spec))))
        .collect();
    // Cover all MA types 0..=8 for commands whose kernel layout depends on `matype`, plus a Chain.
    for expr in [
        "ma:4,0", "ma:4,1", "ma:4,2", "ma:4,3", "ma:4,4", "ma:4,5", "ma:4,6", "ma:4,7", "ma:4,8",
        "apo:2,4,0", "apo:2,4,1", "apo:2,4,2", "apo:2,4,3", "apo:2,4,4", "apo:2,4,5", "apo:2,4,6", "apo:2,4,7", "apo:2,4,8",
        "ppo:2,4,0", "ppo:2,4,1", "ppo:2,4,2", "ppo:2,4,3", "ppo:2,4,4", "ppo:2,4,5", "ppo:2,4,6", "ppo:2,4,7", "ppo:2,4,8",
        "macdext:2,0,4,1", "macdext.signal:2,3,4,4,3,5", "macdext.histogram:2,6,4,7,3,8",
        "stoch.k:4,2,0,2,1", "stoch.d:4,2,3,2,4", "stochf.d:4,2,6",
        "stochrsi.k:4,4,2,0", "stochrsi.d:4,4,2,1", "stochrsi.d:4,4,2,6",
        "mavp:2,5,0@close,volume", "mavp:2,5,1@close,volume", "mavp:2,5,2@close,volume",
        "mavp:2,5,3@close,volume", "mavp:2,5,4@close,volume", "mavp:2,5,5@close,volume",
        "mavp:2,5,6@close,volume", "mavp:2,5,7@close,volume", "mavp:2,5,8@close,volume",
        "ema:2 - ema:4",
    ] {
        let parsed = crate::parse(expr).unwrap();
        let bound = crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap();
        nodes.push((expr.to_string(), bound));
    }

    let mut checked = 0usize;
    let mut failures = Vec::new();
    for (label, node) in nodes {
        let Ok((_, Some(after), _)) = super::execute_with_states(&df, &node) else { continue; };
        checked += 1;
        if !super::admits_state(&node, &after) || !super::admits_state_by(&node, after.len(), |i| after[i]) {
            failures.push(format!("{label}: refused its own state"));
            continue;
        }
        let is_chain = matches!(super::continuation_for(node.node()), crate::Continuation::Chain(_));
        if is_chain {
            let n0 = after[1] as usize;
            let k = after[2] as usize;
            let mut wide_node = Vec::with_capacity(n0 + 1);
            wide_node.push((k + 1) as f64);
            wide_node.extend_from_slice(&after[3..2 + 6 + k]);
            wide_node.push(0.0);
            wide_node.extend_from_slice(&after[2 + 6 + k..2 + n0]);
            let mut wide = vec![after[0], wide_node.len() as f64];
            wide.extend_from_slice(&wide_node);
            wide.extend_from_slice(&after[2 + n0..]);
            if super::admits_state(&node, &wide) || super::admits_state_by(&node, wide.len(), |i| wide[i]) {
                failures.push(format!("{label}: admitted +1 kernel word in chain node 0"));
            }
        } else {
            let k = after[0] as usize;
            let mut wide = Vec::with_capacity(after.len() + 1);
            wide.push((k + 1) as f64);
            wide.extend_from_slice(&after[1..6 + k]);
            wide.push(0.0);
            wide.extend_from_slice(&after[6 + k..]);
            if super::admits_state(&node, &wide) || super::admits_state_by(&node, wide.len(), |i| wide[i]) {
                failures.push(format!("{label}: admitted +1 kernel word (k={k})"));
            }
            if k > 0 {
                let mut short = Vec::with_capacity(after.len() - 1);
                short.push((k - 1) as f64);
                short.extend_from_slice(&after[1..6 + k - 1]);
                short.extend_from_slice(&after[6 + k..]);
                if super::admits_state(&node, &short) || super::admits_state_by(&node, short.len(), |i| short[i]) {
                    failures.push(format!("{label}: admitted -1 kernel word (k={k})"));
                }
            }
        }
    }
    assert!(checked > 150, "checked {checked} resumable lines");
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Mechanical sweep across every resumable command and MA-type variant:
/// mutate every state word to out-of-domain values and verify that:
/// 1. Every state rejected by `admits_state` is also rejected by `execute_resume` and
///    `execute_resume_step` (leaving `next` untouched) — catching any drift between
///    admission and the kernel's own resume decoder.
/// 2. No admitted mutation panics, and bounded-domain indicators never emit out-of-domain
///    outputs on clean appended data.
#[test]
fn mechanical_state_word_sweep_matches_admission_and_never_poisons() {
    let (df, longer) = (frame(128), frame(129));
    let mut nodes: Vec<(String, Ast)> = every_line()
        .into_iter()
        .map(|(name, sub, spec)| (format!("{name}.{sub:?}"), directive(name, &sub, spec.clone(), defaults(&spec))))
        .collect();
    for expr in [
        "ma:4,0", "ma:4,1", "ma:4,2", "ma:4,3", "ma:4,4", "ma:4,5", "ma:4,6", "ma:4,7", "ma:4,8",
        "apo:2,4,1", "apo:2,4,3", "apo:2,4,4", "apo:2,4,6", "apo:2,4,7", "apo:2,4,8",
        "ppo:2,4,1", "ppo:2,4,3", "ppo:2,4,4", "ppo:2,4,6", "ppo:2,4,7", "ppo:2,4,8",
        "bias:4", "dma:2,4", "dma.ama:2,4,3",
        "macdext.signal:2,6,4,6,3,6", "macdext.histogram:2,7,4,7,3,7",
        "stoch.k:4,2,6", "stoch.d:4,2,6,2,6", "stochf.d:4,2,6",
        "stochrsi.k:4,4,2,0", "stochrsi.d:4,4,2,6", "stochrsi.d:4,4,2,7",
        "stoch_momentum:2,3", "stoch_momentum.signal:2,3,2",
        "mavp:2,5,0@close,volume", "mavp:2,5,1@close,volume", "mavp:2,5,2@close,volume",
        "mavp:2,5,3@close,volume", "mavp:2,5,4@close,volume", "mavp:2,5,5@close,volume",
        "mavp:2,5,6@close,volume", "mavp:2,5,7@close,volume", "mavp:2,5,8@close,volume",
        "sar:0.02,0.2", "sarext:0,0,0.02,0.02,0.2,0.02,0.02,0.2",
        "linearreg:5", "wma:5", "hma:6", "supertrend:5,3.0", "supertrend.direction:5,3.0",
        "ht_dcperiod", "ht_dcphase", "ht_trendline", "ht_sine", "ht_trendmode", "mama", "mama.fama",
    ] {
        let parsed = crate::parse(expr).unwrap();
        let bound = crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap();
        nodes.push((expr.to_string(), bound));
    }

    let probes = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -999.0, 999.0, 0.5, -1.0, 2.0, 1e300];
    let sentinel = f64::from_bits(0x7ff8_0000_0000_0042);
    let mut scratch = crate::exec::ResumeScratch::default();
    let mut failures = Vec::new();
    let mut checked_lines = 0usize;
    let mut checked_mutations = 0usize;

    for (label, node) in nodes {
        let Ok((_, Some(after), _)) = super::execute_with_states(&df, &node) else { continue; };
        checked_lines += 1;
        let sealed = super::capture(&df, &node, df.height()).unwrap().and_then(|point| point.state).map(|w| w.to_vec());
        let mut states = vec![("live", after)];
        if let Some(cp) = sealed {
            if cp != states[0].1 {
                states.push(("checkpoint", cp));
            }
        }
        let cmd_name = match node.node() {
            Node::Command(c) => (c.name.as_str(), c.sub.as_deref()),
            _ => ("", None),
        };
        for (kind, base) in states {
            assert!(super::admits_state(&node, &base), "{label} ({kind}): own state rejected");
            let kernel_len = base[0] as usize;
            let kernel_end = 6 + kernel_len;
            for at in 6..kernel_end {
                for &probe in &probes {
                    if base[at].to_bits() == probe.to_bits() { continue; }
                    checked_mutations += 1;
                    let mut words = base.clone();
                    words[at] = probe;
                    let admitted = super::admits_state(&node, &words);
                    let batch = super::execute_resume(&longer, &node, &words, 128, 129, 0).unwrap();
                    let mut next = vec![sentinel; words.len()];
                    let stepped = super::execute_resume_step(&longer, &node, &words, (128, 0), &mut next, &mut scratch).unwrap();
                    if !admitted {
                        if batch.is_some() {
                            failures.push(format!("{label} ({kind}) word {at}={probe}: rejected by admits_state but accepted by execute_resume"));
                        }
                        if stepped.is_some() {
                            failures.push(format!("{label} ({kind}) word {at}={probe}: rejected by admits_state but accepted by execute_resume_step"));
                        }
                        if !next.iter().all(|x| x.to_bits() == sentinel.to_bits()) {
                            failures.push(format!("{label} ({kind}) word {at}={probe}: rejected step mutated next"));
                        }
                        continue;
                    }
                    if let Some((col, _)) = batch {
                        let v = col.as_f64().unwrap()[0];
                        let domain_bad = match cmd_name {
                            ("ht_dcperiod", _) => !(0.0 < v && v <= 50.0),
                            ("rsi" | "dx" | "adx" | "adxr", _) => !(0.0..=100.0).contains(&v),
                            ("supertrend", Some("direction")) => !matches!(v, -1.0 | 1.0),
                            ("ht_trendmode", _) => !matches!(v, 0.0 | 1.0),
                            ("ht_sine", _) => !(-1.0..=1.0).contains(&v),
                            _ => false,
                        };
                        if domain_bad {
                            failures.push(format!("{label} ({kind}) word {at}={probe}: admitted mutation produced out-of-domain value {v}"));
                        }
                    }
                }
            }
        }
    }
    assert!(checked_lines > 150 && checked_mutations > 20_000, "{checked_lines} lines, {checked_mutations} mutations");
    assert!(failures.is_empty(), "{} sweep failure(s):\n{}", failures.len(), failures.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
}

/// Purpose-built regression for MAVP boundary / layout drift: forging `seen` or `stage_seen`
/// or zeroing a seeded kernel must be rejected by both `admits_state` and `replay`
/// (`advance_boundary`) across all recursive MA types, including MAMA.
#[test]
fn mavp_boundary_layout_and_admission_share_one_owner() {
    let df = frame(80);
    let longer = frame(85);
    for matype in [1usize, 3, 4, 6, 7, 8] {
        let expr = format!("mavp:2,5,{matype}@close,volume");
        let parsed = crate::parse(&expr).unwrap();
        let node = crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), &expr).unwrap();
        let point = super::capture(&df, &node, df.height()).unwrap().unwrap();
        let cp = point.state.as_deref().unwrap().to_vec();
        assert!(super::admits_state(&node, &cp), "matype={matype}: own checkpoint rejected");

        let tail_len = cp[6 + 1] as usize;
        let first_entry = 6 + 2 + tail_len;
        let hi_stage = volas_compute::raw::indicators::MaStage::new(5, matype).unwrap();
        let stride = 1 + (hi_stage.state_len() - hi_stage.carried_inputs());
        // 1. Forge stage_seen = 0 while outer seen > lookback and zero out first entry's kernel words.
        let mut forged_first = cp.clone();
        forged_first[first_entry + 1] = 0.0;
        for slot in &mut forged_first[first_entry + 2..first_entry + stride] {
            *slot = 0.0;
        }
        assert!(!super::admits_state(&node, &forged_first), "matype={matype}: forged stage_seen=0 admitted");
        let bad_point = volas_core::Checkpoint { at: point.at, state: Some(forged_first.try_into().unwrap()), raw_rows: 0, raw: Vec::new() };
        assert!(super::replay(&longer, &node, &bad_point, longer.height(), 0).unwrap().is_none(), "matype={matype}: replay accepted forged boundary");

        // 2. Forge outer seen = 1 while keeping seeded stage entries.
        let mut forged_seen = cp.clone();
        forged_seen[6] = 1.0;
        assert!(!super::admits_state(&node, &forged_seen), "matype={matype}: forged outer seen=1 admitted");
        let bad_seen = volas_core::Checkpoint { at: point.at, state: Some(forged_seen.try_into().unwrap()), raw_rows: 0, raw: Vec::new() };
        assert!(super::replay(&longer, &node, &bad_seen, longer.height(), 0).unwrap().is_none(), "matype={matype}: replay accepted forged outer seen");
    }
}

#[test]
fn indexed_state_admission_rejects_oversized_headers_without_reading_payload() {
    // Forged 25M-word header for ema:2 must fail on kernel_max_len without reading past word 5.
    let ema2 = crate::parse("ema:2").unwrap();
    assert!(!super::admits_state_by(&ema2, 25_000_000, |i| match i {
        0 => 24_999_993.0,
        2 | 4 => 1.0,
        1 | 3 | 5 => 0.0,
        _ => panic!("read payload word {i} past header"),
    }));
    assert!(!super::admits_state_by(&ema2, 3, |_| 0.0));

    // Stateless directive never reads a single word.
    let stateless = crate::parse("close + 1").unwrap();
    assert!(!super::admits_state_by(&stateless, 10, |_| panic!("stateless read")));

    // Chain edge cases: empty, invalid span, truncated node length, oversized node, trailing word.
    let chain = crate::parse("ema:3 - ema:5").unwrap();
    assert!(!super::admits_state_by(&chain, 0, |_| panic!("empty chain read")));
    assert!(!super::admits_state_by(&chain, 4, |i| if i == 0 { 0.5 } else { 0.0 }));
    assert!(!super::admits_state_by(&chain, 1, |_| 1.0));
    assert!(!super::admits_state_by(&chain, 2, |i| if i == 0 { 1.0 } else { f64::NAN }));
    assert!(!super::admits_state_by(&chain, 4, |i| if i == 0 { 1.0 } else { 100.0 }));

    // Incomplete recursive tail is rejected without copying the kernel.
    let df = frame(2);
    let atr = crate::parse("atr:5").unwrap();
    let (_, Some(mut state), _) = super::execute_with_states(&df, &atr).unwrap() else {
        panic!("atr state");
    };
    assert_eq!(state[0], 0.0);
    let last_high = 6 + state[1] as usize - 1;
    state[last_high] = f64::NAN;
    assert!(!super::admits_state_by(&atr, state.len(), |i| state[i]));

    // Large-period state (> 128 words) exercises the fallible heap path,
    // and a period exceeding host memory fails fallibly without panicking.
    let big_df = frame(400);
    let adxr_big = crate::parse("adxr:130").unwrap();
    let (_, Some(adxr_state), _) = super::execute_with_states(&big_df, &adxr_big).unwrap() else {
        panic!("adxr:130 state");
    };
    assert!(adxr_state[0] as usize > 128);
    assert!(super::admits_state_by(&adxr_big, adxr_state.len(), |i| adxr_state[i]));

    let over_host = usize::try_from(volas_core::host_memory() / 8).unwrap_or(usize::MAX).saturating_add(1);
    let adxr_huge = crate::parse(&format!("adxr:{over_host}")).unwrap();
    let huge_klen = volas_compute::raw::indicators::adxr_state_len(over_host).unwrap();
    let (reach, mask, stride) = (adxr_state[1] as usize, adxr_state[2] as usize, adxr_state[4] as usize);
    let tails = (reach + stride) * mask.count_ones() as usize;
    let total = 6 + huge_klen + tails;
    assert!(!super::admits_state_by(&adxr_huge, total, |i| match i {
        0 => huge_klen as f64,
        1..=5 => adxr_state[i],
        _ => 1.0,
    }));

    // Invalid stochrsi parameters fail state admission before reading kernel words.
    assert!(!volas_compute::raw::indicators::stochrsi_state_admits(0, false, 3, 0, &[]));
    assert!(!volas_compute::raw::indicators::stochrsi_state_admits(3, true, 3, 99, &[]));
}

/// Finite OHLC bars with default multiplier 3.0 can overflow Supertrend bands
/// to `±inf` before recovering on a narrower bar. Directive state admission,
/// batch resume, and scalar step must accept that state for both the line and
/// `.direction`, while still rejecting NaN bands, non-finite close, and bad
/// trend tags.
#[test]
fn supertrend_infinite_bands_admit_and_resume_in_directive() {
    use volas_core::{Column, DataFrame};
    let df3 = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            Column::f64(vec![1e308, 1e308, 1.25]),
            Column::f64(vec![0.0, 0.0, 0.75]),
            Column::f64(vec![1.0, 1.0, 1.0]),
        ],
        None,
    )
    .unwrap();
    let df2 = df3.slice_data(0, 2).unwrap();
    let mut scratch = crate::exec::ResumeScratch::default();

    for (expr, expected) in [("supertrend:1,3.0", 2.5_f64), ("supertrend.direction:1,3.0", -1.0_f64)] {
        let parsed = crate::parse(expr).unwrap();
        let node = crate::bind_frame_resolved(&parsed, &|n| df3.has_column(n).then(|| n.to_string()), expr).unwrap();
        let (_, Some(state2), _) = super::execute_with_states(&df2, &node).unwrap() else {
            panic!("{expr}: expected carried state at row 2");
        };
        assert_eq!(state2[6 + 1], f64::INFINITY, "{expr}: upper band should be +inf");
        assert_eq!(state2[6 + 2], f64::NEG_INFINITY, "{expr}: lower band should be -inf");
        assert!(super::admits_state(&node, &state2), "{expr}: own infinite-band state rejected");

        let (col, next_batch) = super::execute_resume(&df3, &node, &state2, 2, 3, 0).unwrap()
            .unwrap_or_else(|| panic!("{expr}: execute_resume refused own infinite-band state"));
        assert_eq!(col.as_f64().unwrap(), &[expected], "{expr}: batch value");

        let mut next_step = vec![0.0; state2.len()];
        let val = super::execute_resume_step(&df3, &node, &state2, (2, 0), &mut next_step, &mut scratch)
            .unwrap()
            .unwrap_or_else(|| panic!("{expr}: execute_resume_step refused own infinite-band state"));
        assert_eq!(val, expected, "{expr}: step value");
        assert_eq!(next_step, next_batch, "{expr}: step vs batch state");

        // Also check state_before_last on the 3-row frame carries the infinite bands and admits.
        let (_, Some(state3), Some(before3)) = super::execute_with_states(&df3, &node).unwrap() else {
            panic!("{expr}: expected both state and state_before_last");
        };
        assert!(super::admits_state(&node, &state3), "{expr}: state3");
        assert!(super::admits_state(&node, &before3), "{expr}: before3");
    }
}
