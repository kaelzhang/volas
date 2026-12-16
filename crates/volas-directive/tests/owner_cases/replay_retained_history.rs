//! Replay from retained checkpoints and history boundaries.

use crate::checkpoint_fixtures as checkpoints;
use crate::session_fixtures as session;

use volas_core::{Column, DataFrame, MemoryBudget};
use volas_directive::live::{CachePublication, CacheStates, Carried, Checkpoint, CheckpointRef, LiveFrame};
use volas_directive::{execute, parse};
use session::{capture, execute_for_cache};

fn state_words(df: &DataFrame, node: &volas_directive::Ast, end: usize) -> Option<Vec<f64>> {
    capture(df, node, end, Default::default()).unwrap().and_then(|cp| cp.state.map(|s| s.to_vec()))
}

fn published_states(frame: &LiveFrame, name: &str, budget: &mut MemoryBudget) -> [Option<Vec<f64>>; 2] {
    let (_, states) = frame.computed_tail_in(name, frame.height(), budget).unwrap();
    states.map(|state| state.map(|state| state.copy_snapshot(0, budget).unwrap().into_owned()))
}

fn closes(n: usize) -> DataFrame {
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap()
}

fn warming_integer_checkpoint() -> (LiveFrame, std::rc::Rc<volas_directive::Ast>) {
    let text = "ema:3+wma:600";
    let node = parse(text).unwrap();
    let raw_full = DataFrame::new(vec!["close".into()], vec![Column::i64((1..=580).collect())], None).unwrap();
    let full = LiveFrame::new(raw_full.clone()).unwrap();
    let point = checkpoints::rebind(
        &full,
        &node,
        session::raw_prefix(&raw_full, &node, 550, Default::default()).unwrap().unwrap(),
    );
    let values = execute(&raw_full, &node, Default::default()).unwrap().slice(550, 580).unwrap();
    let mut frame = checkpoints::retained(&full, 550);
    let reach = volas_directive::lookback::reach(&node);
    checkpoints::install_words(&mut frame, text, &node, values, [None, None], Vec::new());
    let mut snapshot = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    snapshot.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    snapshot.computed[0].since = 0;
    snapshot.computed[0].checkpoint = Some(point);
    let frame = LiveFrame::new(
        DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap(),
    ).unwrap().with_continuation(
        snapshot,
        |_| Ok(((*node).clone(), reach)),
        |_, carried| match carried {
            Carried::Checkpoint(point) => volas_directive::exec::validate_checkpoint_record(
                &node,
                &point.binding().key,
                point.binding().options,
                point.binding().history_start,
                point,
            ).is_ok(),
            Carried::State { .. } => false,
        }, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
    ).unwrap();
    (frame, node)
}

#[test]
fn cached_raw_and_deferred_replay_respect_the_request_cap() {
    use volas_core::{MemoryBudget, VolasError};

    for (text, lead, raw) in [
        ("ema:3+wma:600", 0, true),
        ("ema:3+wma:600", 10, true),
        ("mavp:2,32,3@close,p", 0, true),
        ("mavp:2,32,3@close,p", 0, false),
    ] {
        let node = parse(text).unwrap();
        let reach = volas_directive::lookback::reach(&node);
        let source_raw = if text.starts_with("mavp") {
            let mut frame = closes(640);
            frame.set_column("p", Column::f64((0..640).map(|i| if i < 580 { 2.0 } else { 32.0 }).collect())).unwrap();
            frame
        } else { closes(640) };
        let values = execute(&source_raw, &node, Default::default()).unwrap();
        // A dense MAVP prefix wider than its capture bound is a malformed
        // record. Keep the raw fixture inside warm-up and the typed fixture at
        // the long cut that needs the dormant recursive period.
        let start = if raw && text.starts_with("mavp") { 32 } else { 550 };
        let prefix = LiveFrame::new(source_raw.slice_data(0, 580).unwrap()).unwrap();
        let mut frame = checkpoints::retained(&prefix, start);
        checkpoints::install_words(
            &mut frame,
            text,
            &node,
            values.slice(start, 580).unwrap(),
            [None, None],
            Vec::new(),
        );
        let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let end = start - lead;
        let data_rows = |first, last| {
            source_raw.names().iter()
                .map(|name| { (name.clone(), source_raw.column(name).unwrap().slice(first, last).unwrap(),) }).collect()
        };
        if lead > 0 {
            carried.lead_rows = lead;
            carried.lead = data_rows(end, start);
        }
        let metadata = &mut carried.computed[0];
        metadata.since = 0;
        carried.source_history = prefix.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
        metadata.checkpoint = if raw {
            Some(Checkpoint::with_raw_in(checkpoints::binding(&prefix, &node, 0, end), data_rows(0, end), &mut volas_core::MemoryBudget::host_default()).unwrap())
        } else {
            session::capture(&source_raw, &node, end, Default::default()).unwrap()
                .map(|cp| checkpoints::rebind(&prefix, &node, cp))
        };
        assert_eq!(metadata.checkpoint.as_ref().unwrap().state.is_none(), raw);
        let plain = LiveFrame::new(
            DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap(),
        ).unwrap();
        let mut frame = plain.with_continuation(
                carried,
                |_| Ok(((*node).clone(), reach)),
                |_, input| match input {
                    Carried::Checkpoint(point) => {
                        volas_directive::exec::validate_checkpoint_record(
                            &node,
                            &point.binding().key,
                            Default::default(),
                            0,
                            point,
                        ).is_ok()
                    }
                    Carried::State { binding, words } => {
                        volas_directive::exec::validate_state_record_by(
                            &node,
                            &binding.key,
                            Default::default(),
                            0,
                            binding,
                            words.len(),
                            |i| words[i],
                        ).is_ok()
                    }
                }, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
            ).unwrap();
        frame.append_rows(&source_raw.slice_data(580, 640).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(frame.lead_rows(), lead);
        assert!(frame.has_stale_computed());
        let before = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let existing: Vec<_> = frame.frame().column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits())
            .collect();
        let cap = if lead == 0 { CheckpointRef::HEADER_BYTES as u64 + 32 } else { 4096 };
        let mut limited = MemoryBudget::with_cap(Some(cap));
        let result = frame.refresh_cached(Some(text), &mut limited);
        assert!(matches!(result, Err(VolasError::Memory(_))), "{text}, lead {lead}, raw {raw}");
        assert_eq!(limited.committed(), 0);
        assert_eq!(format!("{:?}", frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap()), format!("{before:?}"));
        assert_eq!(
            frame.frame().column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            existing
        );

        frame.refresh_cached(Some(text), &mut MemoryBudget::host_default()).unwrap();
        let want = &values.as_f64().unwrap()[start..];
        assert!(
            frame.frame().column(text).unwrap().as_f64().unwrap().iter().zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
            "{text}"
        );
        assert!(!frame.has_stale_computed());
    }
}

#[test]
fn numeric_widening_requires_a_new_raw_checkpoint_binding() {
    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    let checkpoint = frame.computed_checkpoint(text).unwrap().clone();
    assert!(!checkpoint.raw.is_empty());
    frame.assign_column_with_tf("close", Column::f64(vec![100.5; 30]), None, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(crate::owner_cases::CarriedReplay::new(frame.frame(), &node, &checkpoint).through(frame.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none());
    let mut widened = (1..=550).map(f64::from).collect::<Vec<_>>();
    widened.extend([100.5; 30]);
    let source = DataFrame::new(vec!["close".into()], vec![Column::f64(widened)], None).unwrap();
    let point = session::raw_prefix(&source, &node, 550, Default::default()).unwrap()
            .unwrap();
    let (values, _) = crate::owner_cases::CarriedReplay::new(&source, &node, &point).through(source.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(values.len(), 30);
    assert_eq!(values.null_count(), 30);
}

#[test]
fn refreshing_a_widened_suffix_rebinds_its_raw_boundary() {
    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    let extra = DataFrame::new(vec!["close".into()], vec![Column::i64((581..=620).collect())], None).unwrap();
    frame.append_rows(&extra, &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.refresh_cached(Some(text), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.computed_resume_buffer(text).is_some());
    let old = frame.computed_checkpoint(text).unwrap().binding().clone();

    let edit = frame.height() - 1;
    let mut prices: Vec<f64> = (1..620).map(f64::from).collect();
    prices.push(620.5);
    {
        let values = Column::f64(prices[550..].to_vec());
        let budget = &mut volas_core::MemoryBudget::host_default();
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, edit, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    let (published, refresh) =
        frame.refresh_cached_reporting(Some(text), &mut volas_core::MemoryBudget::host_default());
    refresh.unwrap();
    assert!(published);
    let boundary = frame.computed_checkpoint(text).unwrap();
    assert_ne!(boundary.binding().key, old.key);
    assert_eq!(boundary.binding().source, old.source);
    assert_eq!(boundary.binding().covered, old.covered);
    assert_eq!(boundary.raw[0].1.dtype(), volas_core::DType::F64);
    assert_eq!(frame.computed_state_binding(text, false).unwrap().key, boundary.binding().key);

    let full = DataFrame::new(vec!["close".into()], vec![Column::f64(prices)], None).unwrap();
    let expected = execute(&full, &node, Default::default()).unwrap().slice(550, 620).unwrap();
    assert!(frame.frame().column(text).unwrap().equals(&expected));
}

#[test]
fn replacing_a_raw_checkpoint_input_with_text_is_refused_before_writing() {
    let (mut frame, _) = warming_integer_checkpoint();
    assert_eq!(frame.lead_rows(), 0);
    assert!(frame.assign_column_with_tf("close", Column::str(vec!["bad".into(); 30]), None, &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(frame.frame().column("close").unwrap().dtype(), volas_core::DType::I64);
}

#[test]
fn a_directive_cannot_emit_rounded_absolute_extremum_positions() {
    let frame = checkpoints::with_origin(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1., 2.])], None).unwrap(),
        1usize << 53,
    );
    for text in ["maxindex:2", "minindex:2", "minmaxindex.min:2", "minmaxindex.max:2"] {
        let node = parse(text).unwrap();
        assert!(
            matches!(
                volas_directive::PreparedCache::prepare_in(&frame, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()),
                Err(volas_core::VolasError::Overflow(_))
            ),
            "{text}"
        );
    }
}

#[test]
fn data_writes_cannot_make_a_widened_raw_checkpoint_inexact() {
    let text = "ema:3+wma:600";
    let node = parse(text).unwrap();
    let raw = closes(580);
    let mut source = LiveFrame::new(raw.clone()).unwrap();
    let (values, _, _, anchors) = execute_for_cache(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut source, text, &node, values, [None, None], anchors);
    let mut frame = source.slice_rows(550, 580, &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.assign_column_with_tf("close", Column::i64(vec![1; 30]), None, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = frame.frame().clone();
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![(1i64 << 53) + 1])], None).unwrap();
    assert!(matches!(frame.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()), Err(volas_core::VolasError::PrecisionLoss(_))));
    assert!(frame.frame().equals(&before));
}

#[test]
fn recomputing_from_row_zero_retires_the_previous_historys_checkpoint() {
    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    assert!(frame.computed_checkpoint(text).is_some());
    let tail = Column::f64(vec![f64::NAN; frame.height()]);
    let source_binding = Some(checkpoints::binding(&frame, &node, frame.origin(), frame.origin() + frame.height(),));
    frame.publish_computed_in(
            text,
            CachePublication::Rows {
                source_binding,
                from: 0,
                tail: &tail,
                continues: false,
                states: CacheStates::Unchanged,
                anchors: Vec::new(),
                pending: None,
            },
         &mut volas_core::MemoryBudget::host_default()).unwrap();
    let continuation = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(continuation.computed[0].since, frame.origin());
    assert!(continuation.computed[0].checkpoint.is_none());
}

#[test]
fn replay_starts_from_the_newest_available_checkpoint() {
    let raw = closes(1200);
    let mut df = LiveFrame::new(raw.clone()).unwrap();
    let node = parse("ema:5").unwrap();
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    df.publish_anchor_batch_for_fixture(
        "ema:5",
        vec![checkpoints::rebind(&df, &node, capture(&raw, &node, 512, Default::default()).unwrap().unwrap(),)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    {
        let boundary = checkpoints::rebind(&df, &node, capture(&raw, &node, 901, Default::default()).unwrap().unwrap(),);
        crate::live::active_boundary_fixtures::seed(&mut df, "ema:5", boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut retained = df.slice_rows(511, 1100, &mut budget).unwrap();
    assert_eq!(retained.lead_rows(), 0);
    assert_eq!(retained.computed_anchors_ref("ema:5").unwrap().nearest(1100).unwrap().at, 511);
    assert_eq!(retained.computed_checkpoint("ema:5").unwrap().at, 900);
    retained.append_rows(&raw.slice_data(1100, 1101).unwrap(), &mut budget).unwrap();
    retained.refresh_cached(Some("ema:5"), &mut budget).unwrap();
    let [last, before_last] = published_states(&retained, "ema:5", &mut budget);
    assert_eq!(last, state_words(&raw, &node, 1101));
    assert_eq!(before_last, state_words(&raw, &node, 1100));
}

/// Checkpoints keep kernel inputs, while raw operands still retain the prefix needed
/// to evaluate the first new row after a checkpoint.
#[test]
fn checkpoint_replay_keeps_stateless_operand_prefix_rows() {
    for text in ["ema:20@(change:)", "ema:20@(roc:7)", "ema:20@(close//open)"] {
        let n = 1200;
        let close: Vec<_> = (0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
        let open: Vec<_> = (0..n).map(|i| 100.0 + (i as f64 * 0.5).cos()).collect();
        let raw = DataFrame::new(vec!["close".into(), "open".into()], vec![Column::f64(close), Column::f64(open)], None)
        .unwrap();
        let mut df = LiveFrame::new(raw.clone()).unwrap();
        let node = parse(text).unwrap();
        let (column, state, before, anchors) =
            crate::owner_cases::PeriodicCapture::new(&raw, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
        checkpoints::install_words(&mut df, text, &node, column, [state, before], anchors);
        let mut budget = MemoryBudget::host_default();
        let mut part = df.slice_rows(900, 1099, &mut budget).unwrap();
        part.append_rows(&raw.slice_data(1099, 1100).unwrap(), &mut budget).unwrap();
        part.refresh_cached(Some(text), &mut budget).unwrap();
        let [last, before_last] = published_states(&part, text, &mut budget);
        assert_eq!(format!("{:?}", last), format!("{:?}", state_words(&raw, &node, 1100)), "{text}");
        assert_eq!(format!("{:?}", before_last), format!("{:?}", state_words(&raw, &node, 1099)), "{text}");
    }
}

#[test]
fn default_series_classification_distinguishes_bound_data_and_explicit_operands() {
    use volas_directive::{bind_frame, parse, types::Node};
    fn uses_default_series(node: &volas_directive::Ast) -> bool {
        match node.node() {
            Node::Name(_) => true,
            Node::Command(cmd) => {
                cmd.series.is_empty() || cmd.series.iter().any(|s| matches!(s, Node::Name(n) if n.is_empty()))
            }
            _ => false,
        }
    }
    for text in ["close", "obv", "ema:2", "atr:14"] { assert!(uses_default_series(&parse(text).unwrap()), "{text}"); }
    for text in ["2", "close+1", "ema:2@close", "ema:2@(close+open)"] {
        assert!(!uses_default_series(&parse(text).unwrap()), "{text}");
    }
    let data = bind_frame(&parse("close").unwrap(), &|name| name == "close").unwrap();
    assert!(!uses_default_series(&data));
}

/// Persisted anchors share framed wire storage, while each borrowed range remains
/// independently resumable after the computing pass's temporary publication is gone.

#[test]
fn prior_bar_outputs_keep_joint_observations_after_dense_and_gapped_cuts() {
    let triples = [
        [Some(102.0), Some(98.0), Some(100.0)],
        [Some(109.0), Some(105.0), Some(107.0)],
        [Some(105.0), Some(101.0), None],
        [Some(112.0), Some(108.0), Some(110.0)],
        [Some(108.0), Some(104.0), Some(106.0)],
        [Some(104.0), Some(100.0), Some(102.0)],
        [Some(111.0), Some(107.0), Some(109.0)],
        [Some(107.0), None, Some(105.0)],
        [None, Some(99.0), Some(101.0)],
        [Some(110.0), Some(106.0), None],
        [Some(106.0), Some(102.0), None],
        [Some(102.0), Some(98.0), Some(100.0)],
    ];
    let data = DataFrame::new(
        ["high", "low", "close"].map(str::to_owned).into(),
        (0..3).map(|slot| {
            let values = triples.iter().map(|row| row[slot].unwrap_or(0.0)).collect();
            let valid = volas_core::Validity::from_valid_iter(
                triples.len(), triples.iter().map(|row| row[slot].is_some()),
            ).unwrap();
            Column::f64_with(values, valid).unwrap()
        }).collect(),
        None,
    ).unwrap();

    for (name, expected) in [("tr", 11.0_f64), ("cdp", 109.0), ("pivot_points", 109.0)] {
        let mut budget = volas_core::MemoryBudget::host_default();
        let opts = Default::default();
        let mut live = LiveFrame::bounded(data.slice_data(0, 6).unwrap(), 1, &[name], opts, &mut budget).unwrap();
        let batch = execute(&data, &parse(name).unwrap(), opts).unwrap();
        for row in 6..data.height() {
            live.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut budget).unwrap();
            live.refresh_cached(Some(name), &mut budget).unwrap();
            let col = live.frame().column(name).unwrap();
            let end = live.height() - 1;
            assert_eq!(col.is_valid(end), batch.is_valid(row), "{name} row {row}");
            if col.is_valid(end) {
                assert_eq!(col.get_f64(end).to_bits(), batch.get_f64(row).to_bits(), "{name} row {row}");
            }
        }
        assert!(live.origin() > 6);
        let col = live.frame().column(name).unwrap();
        assert!(col.is_valid(live.height() - 1));
        assert_eq!(col.get_f64(live.height() - 1).to_bits(), expected.to_bits());
    }
}
