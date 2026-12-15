use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_core::materialization::state::share_bytes;
use volas_compute::IndicatorOptions;

use crate::{execute, parse, Ast, PreparedCache};
use crate::live::{Checkpoint, CheckpointBinding, CheckpointRef, LiveFrame, ANCHOR_SPACING};
use crate::operands::Frame;
use crate::replay::{stage_checkpoint_at_in, stage_checkpoint_for_retention_in, stage_states_at_in, StagedCheckpoint};
use crate::test_allocation::{measure, measure_layout, refuse_next_layout, refuse_nth_layout};
use crate::checkpoint_fixtures as checkpoints;
use crate::session_fixtures::{capture, TestFrameExecution};

use crate::replay_oracles;
use crate::truncated_rows;

use replay_oracles::{state_words_at_origin, stored_anchors};
use truncated_rows::{frame, CUT, ROWS};

fn closes(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap()
}

fn state_words(df: &DataFrame, node: &Ast, end: usize) -> Option<Vec<f64>> {
    capture(df, node, end, Default::default()).unwrap().and_then(|cp| cp.state.map(|s| s.to_vec()))
}

const CACHE: &str = "average";

fn directive(text: &str) -> Ast {
    (*parse(text).unwrap()).clone()
}

fn install(frame: &mut LiveFrame, node: &Ast, options: IndicatorOptions) {
    let mut budget = MemoryBudget::host_default();
    PreparedCache::prepare_in(frame, node, CACHE, 0, options, &mut budget)
        .unwrap().publish_in(frame, &mut budget).unwrap();
}

#[test]
fn a_replayed_boundary_allocates_no_checkpoint_reference_until_publication() {
    let raw = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 6.0])], None).unwrap();
    let mut frame = LiveFrame::new(raw.clone()).unwrap();
    let text = "rsi:2";
    let node = parse(text).unwrap();
    let seed = capture(&raw, &node, 3, Default::default()).unwrap().unwrap();
    let expected = checkpoints::rebind(&frame, &node, capture(&raw, &node, 4, Default::default()).unwrap().unwrap());
    assert_ne!(std::mem::size_of_val(expected.state.as_deref().unwrap()), CheckpointRef::HEADER_BYTES);
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut frame, text, &node, values, [None, None], Vec::new());
    let retained = checkpoints::rebind(&frame, &node, seed.clone());
    {
        let boundary = retained;
        crate::live::active_boundary_fixtures::seed(&mut frame, text, boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    let replay = || {
        let mut budget = MemoryBudget::host_default();
        let workspace = budget.workspace("checkpoint staging");
        stage_checkpoint_at_in(&frame, text, Frame::live(&frame, &workspace), 3, &mut budget)
    };
    let expected_binding_allocs = usize::from(share_bytes::<CheckpointBinding>() == CheckpointRef::HEADER_BYTES);
    let word_owner = volas_core::materialization::state::StateShare::<Vec<f64>>::cold_allocation_layout();
    // The replay also owns its resulting word vector. Its cold header can
    // have the same allocation layout as a published checkpoint reference.
    let expected_word_allocs = usize::from(
        word_owner.size() == CheckpointRef::HEADER_BYTES && word_owner.align() == align_of::<usize>(),
    );
    let expected_stage_allocs = expected_binding_allocs + expected_word_allocs;
    let header = (CheckpointRef::HEADER_BYTES, align_of::<usize>());
    let (((result, fired), calls, bytes), matches, _) = measure_layout(header.0, header.1, || {
        measure(|| refuse_nth_layout(header.0, header.1, expected_stage_allocs + 1, replay))
    });
    eprintln!("staging a seeded boundary: {calls} allocations, {bytes} bytes, {matches} header-sized");
    assert!(!fired, "staging must keep the new checkpoint by value");
    assert_eq!(matches, expected_stage_allocs, "only the binding and owned words may match the reference header layout");
    let StagedCheckpoint { point, anchors, .. } = result.unwrap().unwrap();
    assert_eq!(point.at, 3);
    assert_eq!(point, expected);
    assert!(anchors.is_empty());
    assert!(frame.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());
    assert_eq!(frame.computed_checkpoint(text).unwrap().at, 2);

    let cold = CheckpointRef::COLD_ALLOCATION_LAYOUT;
    let ((result, cold_fired), cold_matches, _) = measure_layout(cold.size(), cold.align(), || {
        refuse_next_layout(cold.size(), cold.align(), replay)
    });
    assert!(!cold_fired && cold_matches == 0, "staging must not allocate a cold CheckpointRef");
    let StagedCheckpoint { point: staged, anchors, .. } = result.unwrap().unwrap();
    assert_eq!(staged.at, 3);
    assert_eq!(staged, expected);
    assert!(anchors.is_empty());
    assert!(frame.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());

    let mut budget = volas_core::MemoryBudget::host_default();
    let ((published, pub_fired), pub_matches, _) = measure_layout(cold.size(), cold.align(), || {
        refuse_next_layout(cold.size(), cold.align(), || CheckpointRef::admit_owned(point, 0, &mut budget))
    });
    assert!(pub_fired && pub_matches == 1, "cold publication must allocate the header and ledger");
    assert!(matches!(published, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let ledger = budget.share_state("checkpoint publication ledger", 0, ()).unwrap();
    let held = budget.committed();
    assert!(held > 0);
    let ((published, pub_fired), pub_matches, _) = measure_layout(header.0, header.1, || {
        refuse_next_layout(header.0, header.1, || CheckpointRef::admit_owned(staged, 0, &mut budget))
    });
    assert!(pub_fired && pub_matches == 1, "publication must allocate the CheckpointRef header");
    assert!(matches!(published, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), held);
    drop(ledger);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_single_row_without_continuation_publishes_no_replay_state() {
    let mut frame = LiveFrame::new(DataFrame::new(vec!["close".into()], vec![Column::f64(vec![100.0])], None).unwrap()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let node = parse("close + 1").unwrap();
    frame.install_computed("cache", (*node).clone(), Default::default(), &mut budget).unwrap();
    assert!(stage_states_at_in(&frame, "cache", 1, &mut budget).unwrap().is_none());
    let (_, states) = frame.computed_tail_in("cache", 1, &mut budget).unwrap();
    assert!(states.iter().all(Option::is_none));
    assert!(frame.computed_anchors_ref("cache").unwrap().nearest(0).is_none());
}

/// Every checkpoint carries the same framed state as a full prefix, including chains
/// and complete-row compaction at raw anchor boundaries.
#[test]
fn same_pass_anchors_match_prefix_continuations() {
    for origin in [0, 17] {
        for missing in [false, true] {
            let n = 1600;
            let close: Vec<f64> = (0..n).map(|i| {
                    if missing && (i % 19 == 0 || (490..530).contains(&i)) { f64::NAN } else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
            let df = DataFrame::new(
                ["close", "open", "high", "low", "volume"].map(String::from).to_vec(),
                vec![
                    Column::f64(close.clone()),
                    Column::f64(close.iter().map(|x| x - 0.5).collect()),
                    Column::f64(close.iter().map(|x| x + 1.0).collect()),
                    Column::f64(close.iter().map(|x| x - 1.0).collect()),
                    Column::f64(close.iter().map(|x| x * 10.0).collect()),
                ],
                None,
            ).unwrap();
            let base = checkpoints::with_origin(df.clone(), origin);
            for text in [
                "ema:20",
                "ma:20",
                "rocr100:20",
                "crsi",
                "close>ma:20",
                "ema:5@(ma:3)",
                "stochrsi.d:5,5,3,1",
                "dema:20",
                "tema:20",
                "t3:20",
                "kama:20",
                "rsi:20",
                "wma:20",
                "trima:20",
                "sum:20",
                "vwma:20",
                "cci:20",
                "boll.upper:20",
                "var:20",
                "stddev:20",
                "linearreg:20",
                "mfi:20",
                "hma:20",
                "bbi",
                "dpo:20",
                "kst",
                "coppock",
                "cog:20",
                "correl:20@close,open",
                "beta:20@close,open",
                "vr:20",
                "imi:20",
                "emv:20",
                "cmf:20",
                "ultosc",
                "relative_vigor",
                "relative_vigor.signal",
                "dkx",
                "dkx.ma",
                "wvad",
                "apo",
                "ppo",
                "bias",
                "dma",
                "macdext",
                "stoch.d",
                "stochf.d",
            ] {
                let node = parse(text).unwrap();
                let expected = base.execute_from(base.frame(), 0, &node, Default::default(), 0).unwrap();
                if origin == 0 {
                    let (col, state, before, anchors) =
                        crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
                    assert!(
                        col.to_f64_vec().unwrap().iter().zip(expected.to_f64_vec().unwrap())
                            .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
                        "{text}"
                    );
                    assert_eq!(anchors.len(), 3, "{text}, origin {origin}, missing {missing}");
                    for cp in anchors {
                        let end = cp.at + 1;
                        let want = state_words(&df, &node, end).unwrap();
                        assert_eq!(
                            format!("{:?}", cp.state.unwrap()),
                            format!("{want:?}"),
                            "{text} row {} origin {origin}, missing {missing}",
                            cp.at
                        );
                    }
                    assert_eq!(format!("{state:?}"), format!("{:?}", state_words(&df, &node, n)), "{text}");
                    assert_eq!(format!("{before:?}"), format!("{:?}", state_words(&df, &node, n - 1)), "{text}");
                }
                let mut live = base.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
                PreparedCache::prepare_in(&live, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut live, &mut volas_core::MemoryBudget::host_default()).unwrap();
                let col = live.frame().column(text).unwrap();
                assert!(
                    col.to_f64_vec().unwrap().iter().zip(expected.to_f64_vec().unwrap())
                        .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
                    "{text}, origin {origin}"
                );
                let anchors = stored_anchors(live.computed_anchors_ref(text).unwrap(), origin + n);
                for cp in &anchors {
                    let end = cp.at + 1 - origin;
                    let want = state_words_at_origin(&df, origin, text, &node, end).unwrap();
                    assert_eq!(
                        format!("{:?}", cp.state.as_ref().unwrap()),
                        format!("{want:?}"),
                        "{text} row {} origin {origin}, missing {missing}",
                        cp.at
                    );
                }
                if !anchors.is_empty() { assert_eq!(anchors.len(), 3, "{text}, origin {origin}, missing {missing}"); }
                let mut budget = MemoryBudget::host_default();
                let expected = [n, n - 1].map(|end| state_words_at_origin(&df, origin, text, &node, end));
                let staged = stage_states_at_in(&live, text, n, &mut budget).unwrap();
                if let Some((ends, _)) = staged {
                    assert_endpoint_words([ends.last.as_deref(), ends.before_last.as_deref()],
                        &expected, text, origin, missing);
                }
                let mut continued = live.slice_rows(0, n - 1, &mut budget).unwrap();
                continued.append_rows(&df.slice_data(n - 1, n).unwrap(), &mut budget).unwrap();
                continued.refresh_cached(Some(text), &mut budget).unwrap();
                let tail = continued.frame().column(text).unwrap();
                assert_eq!(tail.is_valid(n - 1), col.is_valid(n - 1), "{text}, origin {origin}");
                if tail.is_valid(n - 1) {
                    assert_eq!(tail.get_f64(n - 1).to_bits(), col.get_f64(n - 1).to_bits(), "{text}, origin {origin}");
                }
                let (_, states) = continued.computed_tail_in(text, n, &mut budget).unwrap();
                let words = states.map(|state| state.map(|state| state.copy_snapshot(0, &mut budget).unwrap().into_owned()));
                if !anchors.is_empty() || words[0].is_some() {
                    assert_endpoint_words(words.each_ref().map(|words| words.as_deref()),
                        &expected, text, origin, missing);
                }
            }
        }
    }
}

fn assert_endpoint_words(
    actual: [Option<&[f64]>; 2], expected: &[Option<Vec<f64>>; 2], text: &str, origin: usize, missing: bool,
) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{text}, origin {origin}, missing {missing}");
    }
}

#[test]
fn truncation_and_compaction_keep_absolute_anchors() {
    let raw = closes((1..=1600).map(f64::from).collect());
    let data = checkpoints::with_origin(raw.clone(), 100);
    let mut budget = MemoryBudget::host_default();
    let mut cached = data.try_clone(&mut budget).unwrap();
    let node = directive("ema:2");
    let opts = IndicatorOptions::default();
    let (full, _, _, _) = crate::owner_cases::PeriodicCapture::new(&raw, &node, opts).run(&mut budget).unwrap();
    install(&mut cached, &node, opts);
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(1023).is_some_and(|a| a.at == 1023));
    let mut retained = cached.slice_rows(500, 1300, &mut budget).unwrap();
    retained.compact_to(500, &mut budget).unwrap();
    assert_eq!(retained.origin(), 900);
    let checkpoint = retained.computed_anchors_ref(CACHE).unwrap().nearest(1023).unwrap();
    assert_eq!(checkpoint.at, 1023);
    let (point, _) = stage_checkpoint_for_retention_in(&retained, CACHE, 1023, 1024, &mut budget)
        .unwrap().expect("the retained anchor can seed replay");
    assert_eq!(point.at, 1023);
    assert!(retained.proves_checkpoint_record(&point));
    assert_eq!(&point, &*checkpoint);
    let mut check_tail = retained.slice_rows(123, 124, &mut budget).unwrap();
    check_tail.append_rows(&retained.data_slice_in_budget(124, 125, &mut budget).unwrap(), &mut budget).unwrap();
    let (published, result) = check_tail.refresh_cached_reporting(Some(CACHE), &mut budget);
    result.unwrap();
    assert!(published);
    let actual = check_tail.frame().column(CACHE).unwrap().slice(1, 2).unwrap();
    let expected = full.slice(924, 925).unwrap();
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.is_valid(0), expected.is_valid(0));
    assert_eq!(actual.get_f64(0).to_bits(), expected.get_f64(0).to_bits());
}

#[test]
fn staging_checkpoints_rebinds_without_publishing_anchors() {
    let end = ANCHOR_SPACING + 1;
    let at = ANCHOR_SPACING - 1;
    let mut cached = LiveFrame::new(closes(vec![2.0; end])).unwrap();
    let node = directive("ma:2");
    install(&mut cached, &node, IndicatorOptions::default());
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());

    let mut budget = MemoryBudget::host_default();
    cached.assign_column_with_tf("close", Column::i64(vec![2; end]), None, &mut budget).unwrap();
    let retained = cached.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let workspace = budget.workspace("checkpoint staging");
    let StagedCheckpoint { point, anchors, .. } =
        stage_checkpoint_at_in(&cached, CACHE, Frame::live(&cached, &workspace), at, &mut budget)
            .unwrap().unwrap();
    assert_eq!(anchors.len(), 1);
    assert!(cached.proves_checkpoint(point.binding()));
    let (actual, _) = stage_checkpoint_for_retention_in(&cached, CACHE, at, at + 1, &mut budget)
        .unwrap().unwrap();
    let expected = checkpoints::binding(&cached, &node, 0, at + 1);
    assert_eq!(actual.binding(), &expected);
    assert_eq!(actual.binding(), point.binding());
    assert!(actual.binding().key.contains("int64"));
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());
    assert_eq!(cached.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), retained);

    cached.assign_column_with_tf("close", Column::f64(vec![2.0; end]), None, &mut budget).unwrap();
    let workspace = budget.workspace("checkpoint staging");
    let StagedCheckpoint { point, anchors, .. } =
        stage_checkpoint_at_in(&cached, CACHE, Frame::live(&cached, &workspace), at, &mut budget)
            .unwrap().unwrap();
    assert_eq!(anchors.len(), 1);
    assert_eq!(point.binding(), &checkpoints::binding(&cached, &node, 0, at + 1));
    assert!(cached.proves_checkpoint(point.binding()));
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());
    cached.keep_computed_anchors_in(CACHE, anchors, &mut budget).unwrap();
    assert_eq!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).unwrap().binding(), point.binding());
    assert!(budget.committed() >= cached.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
}

/// The history of a cached column in a frame without rows has no checkpoint — and
/// none before the row it starts at.
#[test]
fn a_checkpoint_of_an_empty_or_later_history_is_none() {
    let node = parse("ema:5").unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let cached = |mut df: LiveFrame, budget: &mut volas_core::MemoryBudget| {
        let bound = volas_directive::bind_live_frame(&df, &node).unwrap();
        df.install_computed("ema:5", bound, Default::default(), budget).unwrap();
        df
    };
    let empty = cached(LiveFrame::new(frame().slice_data(0, 0).unwrap()).unwrap(), &mut budget);
    for at in [0, 1, 7] {
        assert_eq!(
            stage_checkpoint_for_retention_in(&empty, "ema:5", at, at + 1, &mut budget).unwrap(),
            None,
            "an empty frame, row {at}"
        );
        let through = empty.slice_rows(0, at + 1, &mut budget).unwrap();
        assert_eq!(
            volas_directive::exec::checkpoint_cached(&through, "ema:5", &mut budget).unwrap(),
            None,
            "an empty frame, row {at}"
        );
    }
    let snapshot = empty.continuation(&mut budget).unwrap();
    assert!(snapshot.computed[0].state.is_none() && snapshot.computed[0].state_before_last.is_none());
    // a history that starts at absolute row 40: no checkpoint as of a row before it
    let later = cached(checkpoints::with_origin(frame().slice_data(CUT, ROWS).unwrap(), CUT), &mut budget);
    assert_eq!(later.origin(), CUT);
    assert_eq!(later.height(), ROWS - CUT);
    for at in [0, CUT - 2, CUT - 1] {
        assert_eq!(
            stage_checkpoint_for_retention_in(&later, "ema:5", at, at + 1, &mut budget).unwrap(),
            None,
            "row {at} before the history"
        );
    }
    let (point, _) = stage_checkpoint_for_retention_in(&later, "ema:5", CUT + 10, CUT + 11, &mut budget)
        .unwrap().expect("the requested row is in the retained history");
    assert_eq!(point.at, CUT + 10);
    assert!(later.proves_checkpoint_record(&point));
    let through = cached(checkpoints::with_origin(frame().slice_data(CUT, CUT + 11).unwrap(), CUT), &mut budget);
    let boundary = volas_directive::exec::checkpoint_cached(&through, "ema:5", &mut budget).unwrap().unwrap();
    assert_eq!(boundary.at, CUT + 10);
}

use crate::memory_subprocess;
use memory_subprocess::{assert_memory_error, run_in_subprocess};

fn zero_col_frame(height: usize) -> DataFrame {
    DataFrame::from_columns(Vec::new(), Vec::new(), height).unwrap()
}

#[test]
fn raw_warmup_checkpoint_anchor_replay_refuses_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess(concat!(module_path!(), "::raw_warmup_checkpoint_anchor_replay_refuses_huge_zero_col_frame").split_once("::").unwrap().1);
        return;
    }
    let expr = "ema:5@(1)";
    let node = parse(expr).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    let origin = (1usize << 53) - 20;
    let small = zero_col_frame(10);
    let col = execute(&small, &node, Default::default()).unwrap();
    let mut cached = LiveFrame::new(small.clone()).unwrap();
    checkpoints::install_words(&mut cached, expr, &node, col.clone(), [None, None], Vec::new());
    let mut carried = cached.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.origin = origin;
    carried.computed[0].since = 0;
    carried.computed[0].valid_rows = 10;
    carried.computed[0].state = None;
    carried.computed[0].state_before_last = None;
    let full = LiveFrame::new(zero_col_frame(origin + 10)).unwrap();
    carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(checkpoints::binding(&full, &node, 0, origin), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());

    let base = LiveFrame::new(DataFrame::new(vec![expr.to_string()], vec![col.clone()], None).unwrap()).unwrap();
    let malformed = base.with_continuation(
        carried.clone(),
        |_| Ok(((*node).clone(), reach)),
        |_, _| true,
        volas_core::materialization::MemoryReservation::untracked(),
        &mut volas_core::MemoryBudget::host_default(),
    );
    assert!(matches!(malformed, Err(VolasError::Value(message)) if message.contains("checkpoint.raw")));

    // A valid, still-warming record fits its raw extent and resident storage.
    // Replaying it would materialize the literal operand and output together.
    let over_work = usize::try_from(volas_core::host_memory()).unwrap() / 24 + 16;
    let node = parse(&format!("ema:{}@(1)", over_work + 8)).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    carried.origin = over_work;
    let full = LiveFrame::new(zero_col_frame(over_work + 10)).unwrap();
    carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    let binding = checkpoints::binding(&full, &node, 0, over_work);
    carried.computed[0].binding_key = binding.key.clone();
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(
        binding, Vec::new(), &mut volas_core::MemoryBudget::host_default(),
    ).unwrap());
    let base2 = LiveFrame::new(DataFrame::new(vec![expr.to_string()], vec![col], None).unwrap()).unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let frame = base2
        .with_continuation(
            carried,
            |_| Ok(((*node).clone(), reach)),
            |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut budget
        )
        .expect("zero-column raw checkpoint within single-column budget");
    assert_eq!(frame.height(), 10);
    let result = stage_checkpoint_for_retention_in(&frame, expr, over_work + 5, over_work + 6, &mut budget);
    assert!(matches!(&result, Err(VolasError::Memory(message))
        if message.starts_with(&format!("cannot reserve {} checkpoint raw rows:", over_work + 6))), "{result:?}");
    assert_memory_error(
        result,
        "raw anchor replay over working-set budget must refuse without aborting",
    );
}
