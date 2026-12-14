//! The directive layer's half of a derived frame: the frame a cached directive is
//! computed over, and the replay_in_budget of a recursion's states a middle selection asks for.

#[path = "support/checkpoints.rs"]
mod checkpoints;
#[path = "support/session.rs"]
mod session;
use session::TestFrameExecution;

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;

use volas_core::materialization::state::share_bytes;
use volas_core::{Column, DataFrame, VolasError};
use session::execute_for_cache;
use session::capture;
use volas_directive::live::{
    CachePublication, CacheStates, Carried, Checkpoint, CheckpointBinding, CheckpointRef,
    LiveFrame, ANCHOR_SPACING,
};
use session::{checkpoint_at, stage_checkpoint_at, states_at};
use volas_directive::{execute, parse};
use session::refresh_frame;

thread_local! {
    static COUNT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT_TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static MATCH_LAYOUT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static MATCH_COUNT: Cell<usize> = const { Cell::new(0) };
    static REFUSE_ON_MATCH: Cell<Option<usize>> = const { Cell::new(None) };
    static REFUSED_FIRED: Cell<bool> = const { Cell::new(false) };
}

struct LayoutWatchAllocator;

fn track_layout(size: usize, align: usize) -> bool {
    if COUNT_ACTIVE.try_with(Cell::get).unwrap_or(false) {
        COUNT_TOTAL.with(|v| {
            let (calls, total) = v.get();
            v.set((calls + 1, total + size));
        });
    }
    let matched = MATCH_LAYOUT
        .try_with(|target| target.get() == Some((size, align)))
        .unwrap_or(false);
    if !matched {
        return false;
    }
    let seen = MATCH_COUNT.with(|c| {
        let next = c.get() + 1;
        c.set(next);
        next
    });
    if REFUSE_ON_MATCH.with(Cell::get) == Some(seen) {
        REFUSE_ON_MATCH.with(|r| r.set(None));
        REFUSED_FIRED.with(|f| f.set(true));
        true
    } else {
        false
    }
}

unsafe impl GlobalAlloc for LayoutWatchAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if track_layout(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if track_layout(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if track_layout(new_size, layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: LayoutWatchAllocator = LayoutWatchAllocator;

fn watch_layout<T>(
    size: usize,
    align: usize,
    refuse_nth: usize,
    f: impl FnOnce() -> T,
) -> (T, usize, bool, usize, usize) {
    COUNT_TOTAL.with(|v| v.set((0, 0)));
    MATCH_COUNT.with(|c| c.set(0));
    REFUSED_FIRED.with(|f| f.set(false));
    MATCH_LAYOUT.with(|t| t.set(Some((size, align))));
    REFUSE_ON_MATCH.with(|r| r.set(Some(refuse_nth)));
    COUNT_ACTIVE.with(|a| a.set(true));
    let out = f();
    COUNT_ACTIVE.with(|a| a.set(false));
    MATCH_LAYOUT.with(|t| t.set(None));
    REFUSE_ON_MATCH.with(|r| r.set(None));
    let (calls, bytes) = COUNT_TOTAL.with(Cell::get);
    let matches = MATCH_COUNT.with(Cell::get);
    let fired = REFUSED_FIRED.with(Cell::get);
    (out, matches, fired, calls, bytes)
}

fn state_words(df: &DataFrame, node: &volas_directive::Ast, end: usize) -> Option<Vec<f64>> {
    capture(df, node, end, Default::default()).unwrap().and_then(|cp| cp.state.map(|s| s.to_vec()))
}

#[test]
fn a_replayed_boundary_allocates_no_checkpoint_reference_until_publication() {
    let raw = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 6.0])], None).unwrap();
    let mut frame = LiveFrame::new(raw.clone()).unwrap();
    let text = "rsi:2";
    let node = parse(text).unwrap();
    let seed = checkpoints::rebind(&frame, &node, capture(&raw, &node, 3, Default::default()).unwrap().unwrap());
    let expected = checkpoints::rebind(&frame, &node, capture(&raw, &node, 4, Default::default()).unwrap().unwrap());
    assert_ne!(std::mem::size_of_val(expected.state.as_deref().unwrap()), CheckpointRef::HEADER_BYTES);
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut frame, text, &node, values, [None, None], Vec::new());
    frame.set_computed_checkpoint(text, Ok(seed), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let expected_binding_allocs = usize::from(share_bytes::<CheckpointBinding>() == CheckpointRef::HEADER_BYTES);
    let (result, matches, fired, calls, bytes) = watch_layout(
        CheckpointRef::HEADER_BYTES,
        align_of::<usize>(),
        expected_binding_allocs + 1,
        || stage_checkpoint_at(&frame, text, 3),
    );
    eprintln!("staging a seeded boundary: {calls} allocations, {bytes} bytes, {matches} header-sized");
    assert!(!fired, "staging must keep the new checkpoint by value without allocating a CheckpointRef");
    assert_eq!(matches, expected_binding_allocs, "staging must allocate only the checkpoint binding share");
    let (point, anchors) = result.unwrap().unwrap();
    assert_eq!(point, expected);
    assert!(anchors.is_empty());
    assert_eq!(frame.computed_checkpoint(text).unwrap().at, 2);

    let cold = CheckpointRef::COLD_ALLOCATION_LAYOUT;
    let (staged, cold_matches, cold_fired, _, _) = watch_layout(cold.size(), cold.align(), 1, || {
        stage_checkpoint_at(&frame, text, 3)
    });
    assert!(!cold_fired && cold_matches == 0, "staging must not allocate a cold CheckpointRef");
    let (staged, anchors) = staged.unwrap().unwrap();
    assert_eq!(staged, expected);
    assert!(anchors.is_empty());

    let mut budget = volas_core::MemoryBudget::host_default();
    let (published, pub_matches, pub_fired, _, _) = watch_layout(cold.size(), cold.align(), 1, || {
        CheckpointRef::admit_owned(point, 0, &mut budget)
    });
    assert!(pub_fired && pub_matches == 1, "cold publication must allocate the header and ledger");
    assert!(matches!(published, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let _ledger = volas_core::materialization::MemoryReservation::try_reserve(
        &mut budget, 1, 0, "checkpoint publication ledger",
    ).unwrap();
    let (published, pub_matches, pub_fired, _, _) = watch_layout(
        CheckpointRef::HEADER_BYTES,
        align_of::<usize>(),
        1,
        || CheckpointRef::admit_owned(staged, 0, &mut budget),
    );
    assert!(pub_fired && pub_matches == 1, "publication must allocate the CheckpointRef header");
    assert!(matches!(published, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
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
fn a_single_row_without_continuation_publishes_no_replay_state() {
    let raw = closes(1);
    let mut frame = LiveFrame::new(raw.clone()).unwrap();
    let node = parse("close + 1").unwrap();
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut frame, "cache", &node, values, [None, None], Vec::new());
    assert!(states_at(&frame, "cache", 1).unwrap().is_none());
    assert!(frame.computed_anchors_ref("cache").unwrap().nearest(0).is_none());
}

#[test]
fn an_unseeded_mavp_checkpoint_keeps_only_the_rows_read() {
    use volas_directive::exec::{replay_in_budget, replay_live_in_budget};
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
        const COVERED_HEADER: usize = 40; // directive tag and covered math framing
        assert!(state.len() <= COVERED_HEADER + 3 * end, "the state holds each absolute row and price once");
    }

    let warm_end = end + 3;
    let (warm, advanced) = replay_in_budget(&df, &node, &checkpoint, warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(advanced, capture(&df, &node, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live_in_budget(&df, &node, &checkpoint, warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(live.as_deref(), state_words(&df, &node, warm_end).as_deref());
    for values in [warm, warm_live] {
        assert_eq!(values.len(), warm_end - end);
        assert!(values.to_f64_vec().unwrap().iter().all(|x| x.is_nan()));
    }
    let mut budget = volas_core::MemoryBudget::with_cap(Some(32_768));
    let (warm, advanced) = volas_directive::exec::execute_resume(
        &df,
        &huge,
        &huge_checkpoint,
        end..warm_end,
        0,
        Default::default(),
        &mut budget,
    ).unwrap().unwrap();
    assert_eq!(warm.null_count(), warm_end - end);
    assert_eq!(advanced, capture(&df, &huge, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live_in_budget(&df, &huge, &huge_checkpoint, warm_end, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    assert!(warm_live.equals(&warm));
    assert_eq!(live.as_deref(), advanced.state.as_deref());

    let (tail, seeded) = replay_in_budget(&df, &node, &checkpoint, df.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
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
    named.set_data_column_in("change", Column::f64(vec![0.0; 5]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap(); // a bare command's name
    assert_eq!(refresh_frame(&named).names(), &["close".to_string()]);
}

#[test]
fn a_replay_gives_the_states_a_full_computation_ends_with() {
    let raw = closes(30);
    let mut df = LiveFrame::new(raw.clone()).unwrap();
    let node = volas_directive::bind_frame(&parse("ema:5").unwrap(), &|name| df.frame().has_column(name))
    .unwrap();
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    let ends = states_at(&df, "ema:5", 20).unwrap().unwrap();
    let (_, want_state, want_before, _) =
        execute_for_cache(&raw.slice_data(0, 20).unwrap(), &node, Default::default()).unwrap();
    assert_eq!(ends.last.as_deref(), want_state.as_deref());
    assert_eq!(ends.before_last.as_deref(), want_before.as_deref());
    // a selection's first row: replayed over its lead, with no state before it
    let sub = df.slice_rows(10, 30, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let (_, first, _, _) = execute_for_cache(&raw.slice_data(0, 11).unwrap(), &node, Default::default()).unwrap();
    let sub_ends = states_at(&sub, "ema:5", 1).unwrap().unwrap();
    assert_eq!(sub_ends.last.as_deref(), first.as_deref());
    assert!(sub_ends.before_last.is_none());
    let boundary = checkpoint_at(&df, "ema:5", 6).unwrap().unwrap();
    let (_, want7, _, _) = execute_for_cache(&raw.slice_data(0, 7).unwrap(), &node, Default::default()).unwrap();
    assert_eq!((boundary.at, boundary.state.as_deref()), (6, want7.as_deref()));
    // states farther than the anchor spacing from the nearest point the frame keeps (a
    // history with no anchors) are not replayed
    let long_raw = closes(2 * ANCHOR_SPACING);
    let mut long = LiveFrame::new(long_raw.clone()).unwrap();
    long.set_data_column_in("ema:5", execute(&long_raw, &node, Default::default()).unwrap(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    checkpoints::publish_fixture(&mut long, "ema:5", node.clone(), volas_directive::lookback::reach(&node)).unwrap();
    assert!(states_at(&long, "ema:5", long.height()).unwrap().is_none());
    // a name that is not a cached column, or one that does not parse, has no history
    assert_eq!(checkpoint_at(&df, "close", 6).unwrap(), None);
    assert!(states_at(&df, "ema:", 20).unwrap().is_none());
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
        volas_directive::exec::execute_with_states_and_anchors_in(&df, &finite, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().3.len(),
        3
    );
    // an anchor at the row before the last: the state before the last is the anchor's
    let short = closes(S + 1);
    let (_, state, before, anchors) = execute_for_cache(&short, &node, Default::default()).unwrap();
    assert_eq!(anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![S - 1]);
    assert_eq!(before.as_deref(), state_words(&short, &node, S).as_deref());
    assert_eq!(state.as_deref(), state_words(&short, &node, S + 1).as_deref());
}

fn stored_anchors(anchors: &volas_directive::live::Anchors, end: usize) -> Vec<volas_directive::live::Checkpoint> {
    let mut out = Vec::new();
    let mut cursor = end;
    while let Some(cp) = anchors.nearest(cursor) {
        let at = cp.at;
        out.push(cp.try_clone_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
        if at == 0 { break; }
        cursor = at - 1;
    }
    out.reverse();
    out
}

fn state_words_at_origin(
    raw: &DataFrame,
    origin: usize,
    text: &str,
    node: &volas_directive::Ast,
    end: usize,
) -> Option<Vec<f64>> {
    let mut f = checkpoints::with_origin(raw.slice_data(0, end).unwrap(), origin);
    volas_directive::PreparedCache::prepare_in(&f, node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap()
        .publish_in(&mut f, &mut volas_core::MemoryBudget::host_default()).unwrap();
    f.copy_computed_checkpoint_words_in(text, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

/// Every checkpoint carries the same framed state as a full prefix, including chains
/// and complete-row compaction at raw anchor boundaries.
#[test]
fn same_pass_anchors_match_prefix_continuations() {
    use volas_directive::exec::execute_with_states_and_anchors_in;
    use volas_directive::PreparedCache;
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
                        execute_with_states_and_anchors_in(&df, &node, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap();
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
                if let Some(ends) = states_at(&live, text, n).unwrap() {
                    assert_eq!(
                        format!("{:?}", ends.last),
                        format!("{:?}", state_words_at_origin(&df, origin, text, &node, n)),
                        "{text}, origin {origin}"
                    );
                    assert_eq!(
                        format!("{:?}", ends.before_last),
                        format!("{:?}", state_words_at_origin(&df, origin, text, &node, n - 1)),
                        "{text}, origin {origin}"
                    );
                }
            }
        }
    }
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
    let (carried, state, _, _) = volas_directive::exec::execute_with_states_and_anchors_in(&df, &node, Default::default(), &mut volas_core::MemoryBudget::host_default())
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
fn replay_starts_from_the_newest_available_checkpoint() {
    let raw = closes(1200);
    let mut df = LiveFrame::new(raw.clone()).unwrap();
    let node = parse("ema:5").unwrap();
    let values = execute(&raw, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    df.keep_computed_anchors_in(
        "ema:5",
        vec![checkpoints::rebind(&df, &node, capture(&raw, &node, 512, Default::default()).unwrap().unwrap(),)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.set_computed_checkpoint(
        "ema:5",
        Ok(checkpoints::rebind(&df, &node, capture(&raw, &node, 901, Default::default()).unwrap().unwrap(),)), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let carried = states_at(&df, "ema:5", 1101).unwrap().unwrap();
    assert_eq!(carried.last, state_words(&raw, &node, 1101));
    assert_eq!(carried.before_last, state_words(&raw, &node, 1100));
}

/// Checkpoints keep kernel inputs, while raw operands still retain the prefix needed
/// to evaluate the first new row after a checkpoint.
#[test]
fn checkpoint_replay_keeps_stateless_operand_prefix_rows() {
    use volas_directive::exec::execute_with_states_and_anchors_in;
    for text in ["ema:20@(change:)", "ema:20@(roc:7)", "ema:20@(close//open)"] {
        let n = 1200;
        let close: Vec<_> = (0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
        let open: Vec<_> = (0..n).map(|i| 100.0 + (i as f64 * 0.5).cos()).collect();
        let raw = DataFrame::new(vec!["close".into(), "open".into()], vec![Column::f64(close), Column::f64(open)], None)
        .unwrap();
        let mut df = LiveFrame::new(raw.clone()).unwrap();
        let node = parse(text).unwrap();
        let (column, state, before, anchors) =
            execute_with_states_and_anchors_in(&raw, &node, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        checkpoints::install_words(&mut df, text, &node, column, [state, before], anchors);
        let part = df.slice_rows(900, 1100, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let got = states_at(&part, text, part.height()).unwrap().unwrap();
        assert_eq!(format!("{:?}", got.last), format!("{:?}", state_words(&raw, &node, 1100)), "{text}");
        assert_eq!(format!("{:?}", got.before_last), format!("{:?}", state_words(&raw, &node, 1099)), "{text}");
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
fn persisted_anchor_states_share_one_framed_word_pool() {
    let df = closes(1600);
    for text in ["ema:20", "ma:20", "crsi", "close>ma:20"] {
        let node = parse(text).unwrap();
        let (_, _, _, anchors) = volas_directive::exec::execute_with_states_and_anchors_in(&df, &node, Default::default(), &mut volas_core::MemoryBudget::host_default())
                .unwrap();
        assert_eq!(anchors.len(), 3);
        for adjacent in anchors.windows(2) {
            let left = adjacent[0].state.as_ref().unwrap();
            let right = adjacent[1].state.as_ref().unwrap();
            assert_eq!(left.as_ptr().wrapping_add(left.len()), right.as_ptr(), "{text}");
        }
        let cp = anchors[0].clone();
        drop(anchors);
        let (_, replayed) = volas_directive::exec::replay_in_budget(&df, &node, &cp, 1200, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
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
                let mut part = cached.slice_rows(600, 900, &mut volas_core::MemoryBudget::host_default()).unwrap();
                let carried = states_at(&part, text, part.height()).unwrap().unwrap();
                assert_eq!(
                    format!("{:?}", carried.last.unwrap()),
                    format!("{:?}", state_words_at_origin(&raw, origin, text, &node, 900).unwrap()),
                    "derived {text}, {mode}, origin {origin}"
                );
                let rows = DataFrame::new(
                    vec!["close".into()],
                    vec![raw.column("close").unwrap().slice(900, 1800).unwrap()],
                    None,
                ).unwrap();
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
    let boundary = checkpoint_at(&frame, text, absolute).unwrap().expect("the frame holds the start of the history");
    assert_eq!(boundary.at, absolute);
    assert_eq!(boundary.state.unwrap().to_vec(), want);
    let got = states_at(&frame, text, end).unwrap().unwrap();
    assert_eq!((got.last, got.before_last), (Some(want), Some(want_before)));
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
    let mut snapshot = frame.continuation().unwrap();
    snapshot.source_history = full.continuation().unwrap().source_history;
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
        },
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
        let start = 550;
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
        let mut carried = frame.continuation().unwrap();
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
        carried.source_history = prefix.continuation().unwrap().source_history;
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
                },
            ).unwrap();
        frame.append_rows(&source_raw.slice_data(580, 640).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(frame.lead_rows(), lead);
        assert!(frame.has_stale_computed());
        let before = frame.continuation().unwrap();
        let existing: Vec<_> = frame.frame().column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits())
            .collect();
        let span = (30, frame.height(), 0);
        let cap = if lead == 0 { CheckpointRef::HEADER_BYTES as u64 + 32 } else { 4096 };
        let mut limited = MemoryBudget::with_cap(Some(cap));
        let result = frame.replay_cached(text, &node, span, None, &mut limited);
        assert!(matches!(result, Err(VolasError::Memory(_))), "{text}, lead {lead}, raw {raw}");
        assert_eq!(limited.committed(), 0);
        assert_eq!(format!("{:?}", frame.continuation().unwrap()), format!("{before:?}"));
        assert_eq!(
            frame.frame().column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            existing
        );

        frame.replay_cached(text, &node, span, None, &mut MemoryBudget::host_default()).unwrap();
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
    frame.set_data_column_in("close", Column::f64(vec![100.5; 30]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(volas_directive::exec::replay_in_budget(frame.frame(), &node, &checkpoint, frame.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().is_none());
    let mut widened = (1..=550).map(f64::from).collect::<Vec<_>>();
    widened.extend([100.5; 30]);
    let source = DataFrame::new(vec!["close".into()], vec![Column::f64(widened)], None).unwrap();
    let point = session::raw_prefix(&source, &node, 550, Default::default()).unwrap()
            .unwrap();
    let (values, _) = volas_directive::exec::replay_in_budget(&source, &node, &point, source.height(), 0, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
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
    frame.set_data_column_in("close", Column::f64(prices[550..].to_vec()), edit, &mut volas_core::MemoryBudget::host_default()).unwrap();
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
    assert!(frame.set_data_column_in("close", Column::str(vec!["bad".into(); 30]), 0, &mut volas_core::MemoryBudget::host_default()).is_err());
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
    frame.set_data_column_in("close", Column::i64(vec![1; 30]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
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
    let continuation = frame.continuation().unwrap();
    assert_eq!(continuation.computed[0].since, frame.origin());
    assert!(continuation.computed[0].checkpoint.is_none());
}
