//! The directive layer's half of a derived frame: the frame a cached directive is
//! computed over, and the replay of a recursion's states a middle selection asks for.

use crate::checkpoint_fixtures as checkpoints;
use crate::session_fixtures as session;

use std::borrow::Cow;

use volas_core::{Column, DataFrame, MemoryBudget};
use session::execute_for_cache;
use session::capture;
use volas_directive::live::{
    Checkpoint,
    LiveFrame, ANCHOR_SPACING,
};
use volas_directive::{execute, parse};
use session::refresh_frame;
use crate::replay_oracles;
use replay_oracles::{state_words_at_origin, stored_anchors};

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

#[test]
fn checkpoint_admission_rejects_a_finite_but_invalid_projection_payload() {
    use volas_compute::{metadata::MaStage, resume::{IndicatorCodec, IndicatorKernel}, ring::RingSeed};
    use volas_directive::exec::validate_checkpoint_record;

    let frame = closes(64);
    let live = LiveFrame::new(frame.clone()).unwrap();
    let node = parse("macdext.signal:1,0,3,0,7,5").unwrap();
    let words = state_words(&frame, &node, frame.height()).unwrap();
    let at = frame.height() - 1;
    let good = checkpoints::raw_state(&live, &node, 0, at + 1, &words);
    let valid = |point: &Checkpoint| {
        validate_checkpoint_record(&node, &good.binding().key, Default::default(), 0, point).is_ok()
    };
    assert!(valid(&good));

    // The finite difference and its signal now share a composed input ring.
    // Locate the position track through the current codec before corrupting
    // an ordered position, a fractional position, and the final validity word.
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference {
            fast: MaStage::new(1, 0).unwrap(),
            slow: MaStage::new(3, 0).unwrap(),
            signal: MaStage::new(7, 5),
            histogram: false,
        },
        Default::default(),
    ).unwrap();
    let mut rings = vec![RingSeed::default(); codec.ring_node_count().unwrap()];
    codec.seed_ring(&words[1..], &mut rings).unwrap();
    let positions = rings.last().unwrap().positions;
    assert!(positions.len() >= 7);
    let first_position = (positions.as_ptr().addr() - words.as_ptr().addr()) / size_of::<f64>();
    for (slot, malformed) in [(first_position + 1, 3.0), (first_position + 6, 0.5), (words.len() - 1, 1000.0)] {
        let mut invalid = words.clone();
        invalid[slot] = malformed;
        let bad = Checkpoint::with_state_in(good.binding().clone(), volas_compute::StateWords::from_vec_in(invalid, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(!valid(&bad), "invalid payload word {slot}");
    }
    assert!(valid(&good));
}

#[test]
fn an_unseeded_mavp_checkpoint_keeps_only_the_rows_read() {
    use volas_directive::exec::{replay_live_in_budget};
use session::capture;

    let mut df = closes(140);
    let periods = (0..df.height()).map(|row| if row < 80 { 2.0 } else { 32.0 });
    df.set_column("p", Column::f64(periods.collect())).unwrap();
    let node = parse("mavp:2,32,3@close,p").unwrap();
    let end = 10;
    let checkpoint = capture(&df, &node, end, Default::default()).unwrap().unwrap();
    let huge = parse("mavp:2,100000,3@close,p").unwrap();
    let huge_checkpoint = capture(&df, &huge, end, Default::default()).unwrap().unwrap();
    for point in [&checkpoint, &huge_checkpoint] {
        let state = point.state.as_ref().expect("a short prefix has a state checkpoint");
        assert!(point.raw.is_empty());
        const COVERED_HEADER: usize = 42; // directive tag and covered math framing
        assert!(state.len() <= COVERED_HEADER + 3 * end, "the state holds each absolute row and price once");
    }

    let warm_end = end + 3;
    let (warm, advanced) = crate::owner_cases::CarriedReplay::new(&df, &node, &checkpoint).through(warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(advanced, capture(&df, &node, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live_in_budget(&df, &node, &checkpoint, warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(live.as_deref(), state_words(&df, &node, warm_end).as_deref());
    for values in [warm, warm_live] {
        assert_eq!(values.len(), warm_end - end);
        assert!(values.to_f64_vec().unwrap().iter().all(|x| x.is_nan()));
    }
    let mut budget = volas_core::MemoryBudget::with_cap(Some(32_768));
    let (warm, advanced) = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &huge, &huge_checkpoint, end..warm_end, 0, budget)
    }.unwrap().unwrap();
    assert_eq!(warm.null_count(), warm_end - end);
    assert_eq!(advanced, capture(&df, &huge, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live_in_budget(&df, &huge, &huge_checkpoint, warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert!(warm_live.equals(&warm));
    assert_eq!(live.as_deref(), advanced.state.as_deref());

    let (tail, seeded) = crate::owner_cases::CarriedReplay::new(&df, &node, &checkpoint).through(df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert!(seeded.state.is_some());
    let full = execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
    assert_eq!(tail.len(), full.len() - end);
    assert!(tail.to_f64_vec().unwrap().iter().zip(&full[end..])
        .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()));
}

#[test]
fn a_frame_with_only_data_columns_is_its_own_refresh_frame() {
    let df = LiveFrame::new(closes(5)).unwrap();
    assert!(matches!(refresh_frame(&df), Cow::Borrowed(_)));
    let mut named = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    named.assign_column_with_tf("change", Column::f64(vec![0.0; 5]), None, &mut volas_core::MemoryBudget::host_default()).unwrap(); // a bare command's name
    assert_eq!(refresh_frame(&named).names(), &["close".to_string()]);
}

#[test]
fn a_replay_gives_the_states_a_full_computation_ends_with() {
    let raw = closes(30);
    let mut df = LiveFrame::new(raw.clone()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let node = volas_directive::bind_frame(&parse("ema:5").unwrap(), &|name| df.frame().has_column(name))
    .unwrap();
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    let mut prefix = df.slice_rows(0, 19, &mut budget).unwrap();
    prefix.append_rows(&raw.slice_data(19, 20).unwrap(), &mut budget).unwrap();
    prefix.refresh_cached(Some("ema:5"), &mut budget).unwrap();
    let [last, before_last] = published_states(&prefix, "ema:5", &mut budget);
    let (_, want_state, want_before, _) =
        execute_for_cache(&raw.slice_data(0, 20).unwrap(), &node, Default::default()).unwrap();
    assert_eq!(last.as_deref(), want_state.as_deref());
    assert_eq!(before_last.as_deref(), want_before.as_deref());
    // a selection's first row: replayed over its lead, with no state before it
    let mut sub = df.slice_rows(10, 11, &mut budget).unwrap();
    let changed = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![0.0])], None).unwrap();
    sub.append_folded(&changed, true, &mut budget).unwrap();
    sub.append_folded(&raw.slice_data(10, 11).unwrap(), true, &mut budget).unwrap();
    assert!(sub.has_stale_computed());
    sub.refresh_cached(Some("ema:5"), &mut budget).unwrap();
    let (_, first, _, _) = execute_for_cache(&raw.slice_data(0, 11).unwrap(), &node, Default::default()).unwrap();
    let [last, before_last] = published_states(&sub, "ema:5", &mut budget);
    assert_eq!(last.as_deref(), first.as_deref());
    assert!(before_last.is_none());

    let mut seven = df.slice_rows(0, 6, &mut budget).unwrap();
    seven.append_rows(&raw.slice_data(6, 7).unwrap(), &mut budget).unwrap();
    seven.refresh_cached(Some("ema:5"), &mut budget).unwrap();
    let boundary = seven.computed_state_binding("ema:5", false).unwrap();
    let [last, _] = published_states(&seven, "ema:5", &mut budget);
    let (_, want7, _, _) = execute_for_cache(&raw.slice_data(0, 7).unwrap(), &node, Default::default()).unwrap();
    assert_eq!((boundary.covered.end - 1, last.as_deref()), (6, want7.as_deref()));
    // a name that is not a cached column, or one that does not parse, has no history
    assert_eq!(seven.computed_checkpoint("close"), None);
    assert!(prefix.computed_state_binding("ema:", false).is_none());
}

/// A computation over a long history keeps the checkpoints of a recursion carried by its
/// state at the anchor rows it passes — each the one a capture there gives — and its
/// states are the full computation's; a frame whose row 0 is past position 0 keeps them
/// at the same absolute rows; a directive that is no such recursion keeps none.
#[test]
fn a_computation_over_a_long_history_keeps_its_anchors() {
    use ANCHOR_SPACING as S;
    let n = 3 * S + 7;
    let df = closes(n);
    for text in ["ema:5", "ema:5@(ma:3)"] {
        let node = parse(text).unwrap();
        let (_, state, before, anchors) = execute_for_cache(&df, &node, Default::default()).unwrap();
        let rows: Vec<usize> = anchors.iter().map(|cp| cp.at).collect();
        assert_eq!(rows, vec![S - 1, 2 * S - 1, 3 * S - 1], "{text}");
        for cp in &anchors {
            assert_eq!(Some(cp), capture(&df, &node, cp.at + 1, Default::default()).unwrap().as_ref(), "{text}");
        }
        assert_eq!(state.as_deref(), state_words(&df, &node, n).as_deref(), "{text}");
        assert_eq!(before.as_deref(), state_words(&df, &node, n - 1).as_deref(), "{text}");
    }
    let node = parse("ema:5").unwrap();
    let finite = parse("ma:5").unwrap();
    assert!(execute_for_cache(&df, &finite, Default::default()).unwrap().3.is_empty());
    assert_eq!(
        crate::owner_cases::PeriodicCapture::new(&df, &finite, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap().3.len(),
        3
    );
    // an anchor at the row before the last: the state before the last is the anchor's
    let short = closes(S + 1);
    let (_, state, before, anchors) = execute_for_cache(&short, &node, Default::default()).unwrap();
    assert_eq!(anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![S - 1]);
    assert_eq!(before.as_deref(), state_words(&short, &node, S).as_deref());
    assert_eq!(state.as_deref(), state_words(&short, &node, S + 1).as_deref());
}

#[test]
fn relative_vigor_uses_columns_with_a_known_input_band() {
    use volas_core::missing::InputFact;

    let names = ["open", "high", "low", "close"].map(String::from).to_vec();
    let columns = [10., 12., 8., 11.].map(|price| Column::f64(vec![price; 12]));
    let df = DataFrame::new(names, columns.into(), None).unwrap();
    for name in df.names() { assert_eq!(df.column(name).unwrap().input_fact_with_floor(), InputFact::WithinBand); }

    let node = parse("relative_vigor:3").unwrap();
    let direct = execute(&df, &node, Default::default()).unwrap();
    let (carried, state, _, _) = crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default())
            .unwrap();
    assert!(state.is_some());
    for column in [direct, carried] {
        assert!(column.as_f64().is_some());
        assert!((0..5).all(|row| !column.is_valid(row)));
        let values = column.to_f64_vec().unwrap();
        assert!(values[..5].iter().all(|value| value.is_nan()));
        assert_eq!(values[5..], [0.25; 7]);
    }
}

/// A newer retained boundary checkpoint wins over an older usable anchor.
#[test]
fn persisted_anchor_states_share_one_framed_word_pool() {
    let df = closes(1600);
    for text in ["ema:20", "ma:20", "crsi", "close>ma:20"] {
        let node = parse(text).unwrap();
        let (_, _, _, anchors) = crate::owner_cases::PeriodicCapture::new(&df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default())
                .unwrap();
        assert_eq!(anchors.len(), 3);
        for adjacent in anchors.windows(2) {
            let left = adjacent[0].state.as_ref().unwrap();
            let right = adjacent[1].state.as_ref().unwrap();
            assert_eq!(left.as_ptr().wrapping_add(left.len()), right.as_ptr(), "{text}");
        }
        let cp = anchors[0].clone();
        drop(anchors);
        let (_, replayed) = crate::owner_cases::CarriedReplay::new(&df, &node, &cp).through(1200, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        let expected = state_words(&df, &node, 1200).unwrap();
        assert_eq!(format!("{:?}", replayed.state.unwrap()), format!("{expected:?}"), "{text}");
    }
}

/// Periodic anchors start at the first grid boundary after structural warm-up.
/// Slices before it still carry the partial seed needed to resume.
#[test]
fn anchor_boundaries_before_a_long_seed_remain_resumable() {
    use volas_directive::PreparedCache;
    for origin in [0, 17] {
        for mode in ["clean", "leading", "interior"] {
            let n = 4096;
            let close: Vec<_> = (0..n).map(|i| {
                    if mode == "leading" && i < 1300 || mode == "interior" && (i % 7 == 0 || (490..1050).contains(&i))
                    { f64::NAN } else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
            let raw = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
            let source = checkpoints::with_origin(raw.clone(), origin);
            for (text, spacing) in [
                ("ema:1000", 512),
                ("rsi:1000", 512),
                ("crsi:3,2,1000", 2160),
                ("crsi:1000,2,100", 512),
            ] {
                let node = parse(text).unwrap();
                let mut cached = source.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
                PreparedCache::prepare_in(&cached, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default())
                    .unwrap();
                let anchors = stored_anchors(cached.computed_anchors_ref(text).unwrap(), origin + n);
                let seed = volas_directive::lookback::lookback(&node) + 1;
                let ends: Vec<_> = (spacing - origin % spacing..n).step_by(spacing).filter(|&end| {
                        (0..end).filter(|&row| raw.column("close").unwrap().is_valid(row)).count()
                            >= seed
                    }).collect();
                assert_eq!(
                    anchors.iter().map(|cp| cp.at + 1 - origin).collect::<Vec<_>>(),
                    ends,
                    "{text}, {mode}, origin {origin}"
                );
                for cp in &anchors {
                    let expected = state_words_at_origin(&raw, origin, text, &node, cp.at + 1 - origin).unwrap();
                    assert_eq!(
                        format!("{:?}", cp.state.as_ref().unwrap()),
                        format!("{expected:?}"),
                        "{text}, {mode}, origin {origin}, at{}",
                        cp.at
                    );
                }
                let expected = execute(&raw, &node, Default::default()).unwrap().to_f64_vec().unwrap();
                let mut budget = MemoryBudget::host_default();
                let mut boundary = cached.slice_rows(600, 899, &mut budget).unwrap();
                boundary.append_rows(&raw.slice_data(899, 900).unwrap(), &mut budget).unwrap();
                boundary.refresh_cached(Some(text), &mut budget).unwrap();
                let [carried, _] = published_states(&boundary, text, &mut budget);
                assert_eq!(
                    format!("{:?}", carried.unwrap()),
                    format!("{:?}", state_words_at_origin(&raw, origin, text, &node, 900).unwrap()),
                    "derived {text}, {mode}, origin {origin}"
                );
                let rows = DataFrame::new(
                    vec!["close".into()],
                    vec![raw.column("close").unwrap().slice(900, 1800).unwrap()],
                    None,
                ).unwrap();
                let mut part = cached.slice_rows(600, 900, &mut volas_core::MemoryBudget::host_default()).unwrap();
                part.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()).unwrap();
                let refreshed =
                    part.refresh_cached(Some(text), &mut volas_core::MemoryBudget::host_default());
                refreshed.unwrap();
                let tail = part.frame().column(text).unwrap().slice(300, part.height()).unwrap();
                assert!(
                    tail.to_f64_vec().unwrap().iter().zip(&expected[900..1800])
                        .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()),
                    "append {text}, {mode}, origin {origin}"
                );
                let next = part.copy_computed_checkpoint_words_in(text, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
                assert_eq!(
                    format!("{next:?}"),
                    format!("{:?}", state_words_at_origin(&raw, origin, text, &node, 1800).unwrap()),
                    "append state {text}, {mode}, origin {origin}"
                );
            }
        }
    }
}

#[test]
fn a_short_first_anchor_replays_when_the_frame_holds_its_nonzero_history_start() {
    let mut raw = closes(620);
    let close = raw.column("close").unwrap().to_f64_vec().unwrap();
    raw.set_column("high", Column::f64(close.iter().map(|x| x + 1.0).collect())).unwrap();
    raw.set_column("low", Column::f64(close.iter().map(|x| x - 1.0).collect())).unwrap();
    let mut frame = checkpoints::with_origin(raw.clone(), 511);
    let text = "ema:5@(willr:5)";
    let node = parse(text).unwrap();
    assert_eq!(node.resume_rows(), 4);
    volas_directive::PreparedCache::prepare_in(&frame, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap()
    .publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let want_at = |end: usize| {
        let mut f = checkpoints::with_origin(raw.slice_data(0, end).unwrap(), 511);
        volas_directive::PreparedCache::prepare_in(&f, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap()
        .publish_in(&mut f, &mut volas_core::MemoryBudget::host_default()).unwrap();
        f.copy_computed_checkpoint_words_in(text, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap()
    };
    let anchor = frame.computed_anchors_ref(text).unwrap().nearest(1023).unwrap();
    assert_eq!(anchor.at, 1023);
    let seed = want_at(1024 - frame.origin());
    assert_eq!(anchor.state.as_deref(), Some(seed.as_slice()));

    let end = 17;
    let absolute = frame.origin() + end - 1;
    let want = want_at(end);
    let want_before = want_at(end - 1);
    let mut budget = MemoryBudget::host_default();
    let mut prefix = frame.slice_rows(0, end - 1, &mut budget).unwrap();
    prefix.append_rows(&raw.slice_data(end - 1, end).unwrap(), &mut budget).unwrap();
    prefix.refresh_cached(Some(text), &mut budget).unwrap();
    let boundary = prefix.computed_state_binding(text, false).expect("the frame holds the start of the history");
    assert_eq!(boundary.covered.end - 1, absolute);
    assert_eq!(prefix.copy_computed_checkpoint_words_in(text, &mut budget).unwrap().unwrap(), want);
    assert_eq!(published_states(&prefix, text, &mut budget), [Some(want), Some(want_before)]);
}
