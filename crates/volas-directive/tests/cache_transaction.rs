//! A cached recurrence keeps one live session whose last-row record serves the
//! row before: a warm step advances it in place, a shared session is copied once,
//! and a refused copy leaves every frame exactly as it was.

#[path = "support/checkpoints.rs"]
mod checkpoints;

#[path = "../../volas-core/tests/support/allocation.rs"]
mod allocation;

use volas_core::{Column, DataFrame, Scalar, VolasError};
#[path = "support/session.rs"]
mod session;
use session::advance_cached_session;
use session::execute_for_live_cache;
use session::capture;
use volas_directive::live::{CachePublication, LiveFrame, StateBuffer};
use volas_directive::parse;

fn bars(prices: Vec<f64>) -> DataFrame {
    DataFrame::new(["high", "low", "close"].map(str::to_owned).into(), vec![Column::f64(prices); 3], None).unwrap()
}

fn cache(df: &mut LiveFrame, name: &str) {
    let node = parse(name).unwrap();
    let (values, state, before, _) = execute_for_live_cache(df.frame(), &node, Default::default()).unwrap();
    let proof = checkpoints::binding(df, &node, df.origin(), df.origin() + df.height());
    df.publish_computed_in(name, CachePublication::Install {
        values, directive: (*node).clone(), reach: volas_directive::lookback::reach(&node),
        states: [state, before], anchors: Vec::new(), options: Default::default(),
        binding_key: proof.key.clone(), source_binding: Some(proof),
    }, &mut volas_core::MemoryBudget::host_default()).unwrap();
}

/// Debug text compares NaN state words by their spelling.
fn carried(df: &LiveFrame) -> String {
    format!("{:?}", df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap())
}

fn resident(df: &LiveFrame, name: &str) -> u128 {
    df.computed_resume_buffer(name).map_or(0, StateBuffer::allocated_bytes)
}

fn scalar_bits(value: Scalar) -> Option<u64> {
    match value {
        Scalar::NA(volas_core::DType::F64) => None,
        Scalar::F64(value) => Some(value.to_bits()),
        other => panic!("expected a nullable F64, got {other:?}"),
    }
}

#[test]
fn a_warm_step_advances_one_session_in_place() {
    // EMA(3) seeds at 4 from 2, 4, 6; each close then moves it halfway.
    let name = "ema:3";
    let node = parse(name).unwrap();
    let mut df = LiveFrame::new(bars(vec![2.0, 4.0, 6.0, 8.0])).unwrap();
    cache(&mut df, name);
    // Both endpoints of the first cache are one allocation.
    assert_eq!(df.computed_state_bytes(name), resident(&df, name));
    for (row, close, value) in [(4, 10.0, 8.0), (5, 12.0, 10.0), (6, 14.0, 12.0)] {
        df.append_rows(&bars(vec![close]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let (stepped, calls, _) = allocation::measure(|| advance_cached_session(&mut df, None, name, &node, (row, 0)));
        assert_eq!(stepped.unwrap(), Some(value));
        assert_eq!(calls, 0, "a warm exclusive step allocates nothing");
        assert_eq!(df.computed_state_bytes(name), resident(&df, name));
    }
    // The previous row is the session's record: closes 2..12 leave EMA 10.
    let continuation = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let column = &continuation.computed[0];
    assert_eq!(column.state.as_ref().unwrap().binding.covered.end - 1, 6);
    let previous = capture(&df.data_frame().unwrap(), &node, 6, Default::default()).unwrap().unwrap().state.unwrap();
    assert_eq!(column.state_before_last.as_ref().map(|state| state.words.as_slice()), Some(&*previous));
}

/// A chain (an EMA of an RSI) and a state-word line (an RSI) advance through the same
/// one-row entry as a recurrence: their words become one live session at the first
/// step, every later warm step advances it in place, and the row before is that
/// session's own record. Each row equals a fresh compute bit for bit, and the carried
/// words equal a fresh capture.
#[test]
fn a_chain_advances_one_word_session_in_place() {
    let close = |rows: std::ops::Range<i32>| bars(rows.map(|i| 100.0 + f64::from(i % 7) - 1.5 * f64::from(i % 3)).collect());
    for name in ["ema:5@(rsi:5)", "rsi:5"] {
        let node = parse(name).unwrap();
        let mut df = LiveFrame::new(close(0..40)).unwrap();
        cache(&mut df, name);
        for row in 40..46 {
            df.append_rows(&close(row..row + 1), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let at = usize::try_from(row).unwrap();
            let (stepped, calls, _) = allocation::measure(|| advance_cached_session(&mut df, None, name, &node, (at, 0)));
            let expected = volas_directive::execute(&close(0..row + 1), &node, Default::default()).unwrap().get_f64(at);
            assert_eq!(stepped.unwrap().map(f64::to_bits), Some(expected.to_bits()), "{name} row {row}");
            assert!(!df.has_stale_computed());
            if row > 41 {
                assert_eq!(calls, 0, "{name}: a warm exclusive step allocates nothing");
            }
            let state = df.computed_resume_buffer(name).unwrap();
            assert_eq!(df.computed_state_bytes(name), state.allocated_bytes(), "{name}: one session; the row before is its record");
        }
        let continuation = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let column = &continuation.computed[0];
        let fresh = |end| capture(&close(0..46), &node, end, Default::default()).unwrap().unwrap().state.unwrap();
        let bits = |words: &[f64]| words.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&column.state.as_ref().unwrap().words), bits(&fresh(46)), "{name}");
        assert_eq!(column.state_before_last.as_ref().map(|state| state.words.as_slice()).map(bits), Some(bits(&fresh(45))), "{name}");
    }
}

/// The same through the frame runtime's refresh of an appended row: a chain's words are
/// one session whose row before is its own record, and a warm refresh steps it in place.
#[test]
fn a_refreshed_chain_steps_one_word_session_in_place() {
    use volas_directive::PreparedCache;
    let close = |rows: std::ops::Range<i32>| bars(rows.map(|i| 100.0 + f64::from(i % 7) - 1.5 * f64::from(i % 3)).collect());
    for name in ["ema:5@(rsi:5)", "rsi:5"] {
        let mut df = LiveFrame::new(close(0..40)).unwrap();
        let node = volas_directive::bind_frame(&parse(name).unwrap(), &|column| column == "close").unwrap();
        PreparedCache::prepare_in(&df, &node, name, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut budget = volas_core::MemoryBudget::host_default();
        for row in 40..46 {
            df.append_rows(&close(row..row + 1), &mut budget).unwrap();
            let ((published, result), calls, _) =
                allocation::measure(|| df.refresh_cached_reporting(Some(name), &mut budget));
            result.unwrap();
            assert!(published && !df.has_stale_computed(), "{name} row {row}");
            let at = usize::try_from(row).unwrap();
            let expected = volas_directive::execute(&close(0..row + 1), &node, Default::default()).unwrap().get_f64(at);
            assert_eq!(df.frame().column(name).unwrap().get_f64(at).to_bits(), expected.to_bits(), "{name} row {row}");
            if row > 41 {
                assert_eq!(calls, 0, "{name}: a warm exclusive refresh allocates nothing");
            }
            let state = df.computed_resume_buffer(name).unwrap();
            assert_eq!(df.computed_state_bytes(name), state.allocated_bytes(), "{name}: one session; the row before is its record");
        }
    }
}

#[test]
fn a_refused_copy_of_a_shared_session_keeps_both_frames() {
    // ATR(2) over 2, 4, 8, 16 is 5.5; the previous complete ATR was 3, so
    // replacing the last true range of 8 with 4 produces 3.5. The holder of
    // the copied session is refused (it carries a 16-byte aligned capacity).
    let name = "atr:2";
    let node = parse(name).unwrap();
    let mut df = LiveFrame::new(bars(vec![2.0, 4.0, 8.0, 16.0])).unwrap();
    cache(&mut df, name);
    let sibling = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let sibling_state = carried(&sibling);
    df.append_folded(&bars(vec![12.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = carried(&df);
    let (refused, fired) = allocation::refuse_next_layout(StateBuffer::FROZEN_HEADER_BYTES, align_of::<u128>(), || {
        advance_cached_session(&mut df, None, name, &node, (3, 0))
    });
    assert!(fired, "{refused:?}");
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(df.has_stale_computed());
    assert_eq!(df.frame().column(name).unwrap().get_f64(3), 5.5);
    assert_eq!(carried(&df), before);
    assert_eq!(carried(&sibling), sibling_state);

    assert_eq!(advance_cached_session(&mut df, None, name, &node, (3, 0)).unwrap(), Some(3.5));
    assert_eq!(df.frame().column(name).unwrap().get_f64(3), 3.5);
    assert!(!df.has_stale_computed());
    // The copy belongs to this frame alone; the sibling keeps its session.
    assert_eq!(carried(&sibling), sibling_state);
    assert_eq!(sibling.frame().column(name).unwrap().get_f64(3), 5.5);
}

#[test]
fn a_declined_replay_publication_keeps_the_cached_column() {
    // EMA(3) over closes 1..8 with a placeholder column of -10, a checkpoint at row 2
    // and a pending boundary at row 1: a replay_in_budget refused by a zero cap publishes
    // nothing, and the same replay_in_budget under the host budget writes rows 3..8.
    use volas_core::MemoryBudget;
    let name = "ema:3";
    let mut df = LiveFrame::new(DataFrame::new(vec!["close".into()], vec![Column::f64((1..=8).map(f64::from).collect())], None).unwrap()).unwrap();
    let node = volas_directive::bind_frame(&parse(name).unwrap(), &|column| df.frame().has_column(column)).unwrap();
    let state = capture(df.frame(), &node, 3, Default::default()).unwrap().unwrap().state.unwrap();
    let point = checkpoints::raw_state(&df, &node, 0, 3, &state);
    let pending = checkpoints::raw_state(&df, &node, 0, 2, &[10.0]);
    checkpoints::install_words(&mut df, name, &node, Column::f64(vec![-10.0; 8]),
        [Some(volas_compute::StateWords::from_vec_in(vec![12.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), Some(volas_compute::StateWords::from_vec_in(vec![11.0], &mut volas_core::MemoryBudget::host_default()).unwrap())], Vec::new());
    df.set_computed_checkpoint(name, Ok(point), &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.set_computed_pending(name, Some(pending), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = carried(&df);
    let mut refused = MemoryBudget::with_cap(Some(0));
    let error = df.replay_cached(name, &node, (3, 8, 0), Some(4), &mut refused);
    assert!(matches!(error, Err(VolasError::Memory(_))));
    assert_eq!(refused.committed(), 0);
    assert_eq!(carried(&df), before);
    assert!(df.has_computed_pending(name, 1));

    df.replay_cached(name, &node, (3, 8, 0), Some(4), &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(df.frame().column(name).unwrap().as_f64().unwrap(), &[-10., -10., -10., 3., 4., 5., 6., 7.]);
    assert!(df.has_computed_pending(name, 4));
}

/// A recurrence whose warm-up has not seeded it yet keeps one live session: the first
/// cache holds it live, a row with a missing input advances that session in place, and
/// it never becomes state words. Each row equals a fresh compute bit for bit, the
/// carried words equal a fresh capture, and every step allocates nothing.
#[test]
fn an_unseeded_recurrence_keeps_one_live_session() {
    for name in ["ema:5", "atr:5"] {
        let node = parse(name).unwrap();
        let mut closes = vec![2.0, 4.0, 6.0];
        let mut df = LiveFrame::new(bars(closes.clone())).unwrap();
        cache(&mut df, name);
        assert!(df.computed_resume_buffer(name).unwrap().words().is_none(), "{name}: the first cache holds a live session");
        for row in 3..6 {
            closes.push(f64::NAN);
            df.append_rows(&bars(vec![f64::NAN]), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let (stepped, calls, _) = allocation::measure(||
                volas_directive::advance_cached_in_budget(&mut df, name, &node, (row, 0), None, &mut volas_core::MemoryBudget::host_default()));
            let expected = volas_directive::execute(&bars(closes.clone()), &node, Default::default()).unwrap();
            let bits = expected.is_valid(row).then(|| expected.get_f64(row).to_bits());
            assert_eq!(stepped.unwrap().map(scalar_bits), Some(bits), "{name} row {row}");
            assert_eq!(calls, 0, "{name} row {row}: an unseeded step allocates nothing");
            let state = df.computed_resume_buffer(name).unwrap();
            assert!(state.words().is_none(), "{name} row {row}: one live session");
            assert_eq!(df.computed_state_bytes(name), state.allocated_bytes(), "{name}: the row before is its record");
        }
        let continuation = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let column = &continuation.computed[0];
        let fresh = |end| capture(&bars(closes.clone()), &node, end, Default::default()).unwrap().unwrap().state.unwrap();
        let bits = |words: &[f64]| words.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&column.state.as_ref().unwrap().words), bits(&fresh(6)), "{name}");
        assert_eq!(column.state_before_last.as_ref().map(|state| state.words.as_slice()).map(bits), Some(bits(&fresh(5))), "{name}");
    }
}

/// Through the frame runtime's refresh, a recurrence keeps one live session from its
/// warm-up through its seed, with missing inputs on either side; once seeded, a step
/// (a missing input included) allocates nothing.
#[test]
fn a_recurrence_keeps_one_live_session_through_its_warm_up() {
    use volas_directive::PreparedCache;
    let closes: Vec<f64> = (0..24).map(|i| if i % 4 == 3 { f64::NAN } else { 100.0 + f64::from(i % 7) }).collect();
    for name in ["ema:5", "atr:5"] {
        let mut df = LiveFrame::new(bars(closes[..3].to_vec())).unwrap();
        let node = volas_directive::bind_frame(&parse(name).unwrap(), &|column| ["high", "low", "close"].contains(&column)).unwrap();
        PreparedCache::prepare_in(&df, &node, name, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut budget = volas_core::MemoryBudget::host_default();
        for row in 3..24 {
            df.append_rows(&bars(vec![closes[row]]), &mut budget).unwrap();
            let ((published, result), calls, _) =
                allocation::measure(|| df.refresh_cached_reporting(Some(name), &mut budget));
            result.unwrap();
            assert!(published && !df.has_stale_computed(), "{name} row {row}");
            let expected = volas_directive::execute(&bars(closes[..=row].to_vec()), &node, Default::default()).unwrap().get_f64(row);
            assert_eq!(df.frame().column(name).unwrap().get_f64(row).to_bits(), expected.to_bits(), "{name} row {row}");
            let state = df.computed_resume_buffer(name).unwrap();
            assert!(state.words().is_none(), "{name} row {row}: one live session");
            if row >= 12 {
                assert_eq!(calls, 0, "{name} row {row}: a seeded step allocates nothing");
            }
        }
    }
}

/// A recurrence carried as frozen words, as a replay_in_budget or an unpickled frame leaves it,
/// becomes one live session at its first step, seeded or in its warm-up; its next step
/// advances that session in place and allocates nothing.
#[test]
fn frozen_recurrence_words_become_one_live_session_at_the_first_step() {
    for (name, mut closes) in [("ema:3", vec![2.0, 4.0, 6.0, 8.0]), ("ema:5", vec![2.0, 4.0, 6.0])] {
        let node = parse(name).unwrap();
        let mut df = LiveFrame::new(bars(closes.clone())).unwrap();
        cache(&mut df, name);
        let rows = closes.len();
        let words = |end| capture(&df.data_frame().unwrap(), &node, end, Default::default()).unwrap().unwrap().state.unwrap();
        let (state, before) = (words(rows), words(rows - 1));
        let values = df.frame().column(name).unwrap().clone();
        let mut frozen = LiveFrame::new(bars(closes.clone())).unwrap();
        checkpoints::install_words(&mut frozen, name, &node, values,
            [Some(state), Some(before)], Vec::new());
        df = frozen;
        assert!(df.computed_resume_buffer(name).unwrap().words().is_some(), "{name}: frozen words");
        for row in rows..rows + 2 {
            closes.push(f64::NAN);
            df.append_rows(&bars(vec![f64::NAN]), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let (stepped, calls, _) = allocation::measure(||
                volas_directive::advance_cached_in_budget(&mut df, name, &node, (row, 0), None, &mut volas_core::MemoryBudget::host_default()));
            let expected = volas_directive::execute(&bars(closes.clone()), &node, Default::default()).unwrap();
            let bits = expected.is_valid(row).then(|| expected.get_f64(row).to_bits());
            assert_eq!(stepped.unwrap().map(scalar_bits), Some(bits), "{name} row {row}");
            assert!(df.computed_resume_buffer(name).unwrap().words().is_none(), "{name} row {row}: one live session");
            if row > rows {
                assert_eq!(calls, 0, "{name} row {row}: the live session steps in place");
            }
        }
    }
}
