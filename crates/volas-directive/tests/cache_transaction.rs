//! A cached recurrence keeps one live session whose last-row record serves the
//! row before: a warm step advances it in place, a shared session is copied once,
//! and a refused copy leaves every frame exactly as it was.

#[path = "../../volas-core/tests/support/allocation.rs"]
mod allocation;

use std::sync::Arc;

use volas_core::dataframe::StateBuffer;
use volas_core::{Column, DataFrame, VolasError};
#[path = "support/session.rs"]
mod session;
use session::advance_cached_session;
use volas_directive::exec::execute_for_live_cache;
use volas_directive::parse;

fn bars(prices: Vec<f64>) -> DataFrame {
    DataFrame::new(["high", "low", "close"].map(str::to_owned).into(), vec![Column::f64(prices); 3], None).unwrap()
}

fn cache(df: &mut DataFrame, name: &str) {
    let node = parse(name).unwrap();
    let (values, state, before, _) = execute_for_live_cache(df, &node, 0).unwrap();
    df.set_computed_column(name, values, Arc::new(()), volas_directive::lookback::reach(&node)).unwrap();
    df.set_computed_buffers(name, state, before);
}

/// Debug text compares NaN state words by their spelling.
fn carried(df: &DataFrame) -> String {
    format!("{:?}", df.continuation().unwrap())
}

fn resident(df: &DataFrame, name: &str) -> u128 {
    df.computed_resume_buffer(name).map_or(0, StateBuffer::allocated_bytes)
}

#[test]
fn a_warm_step_advances_one_session_in_place() {
    // EMA(3) seeds at 4 from 2, 4, 6; each close then moves it halfway.
    let name = "ema:3";
    let node = parse(name).unwrap();
    let mut df = bars(vec![2.0, 4.0, 6.0, 8.0]);
    cache(&mut df, name);
    // Both endpoints of the first cache are one allocation.
    assert_eq!(df.computed_state_bytes(name), resident(&df, name));
    for (row, close, value) in [(4, 10.0, 8.0), (5, 12.0, 10.0), (6, 14.0, 12.0)] {
        df.append(&bars(vec![close])).unwrap();
        let (stepped, calls, _) = allocation::measure(|| advance_cached_session(&mut df, None, name, &node, (row, 0)));
        assert_eq!(stepped.unwrap(), Some(value));
        assert_eq!(calls, 0, "a warm exclusive step allocates nothing");
        assert_eq!(df.computed_state_bytes(name), resident(&df, name));
    }
    // The previous row is the session's record: closes 2..12 leave EMA 10.
    let continuation = df.continuation().unwrap();
    let column = &continuation.computed[0];
    assert_eq!(column.state.as_ref().unwrap().0, 6);
    let previous = volas_directive::exec::initial_state(&df, &node, 6).unwrap().unwrap();
    assert_eq!(column.state_before_last.as_deref(), Some(previous.as_slice()));
}

#[test]
fn a_refused_copy_of_a_shared_session_keeps_both_frames() {
    // ATR(2) over 2, 4, 8, 16 is 5.5; the previous complete ATR was 3, so
    // replacing the last true range of 8 with 4 produces 3.5. The holder of
    // the copied session is refused (it carries a 16-byte aligned capacity).
    let name = "atr:2";
    let node = parse(name).unwrap();
    let mut df = bars(vec![2.0, 4.0, 8.0, 16.0]);
    cache(&mut df, name);
    let sibling = df.clone();
    let sibling_state = carried(&sibling);
    df.replace_last_row(&bars(vec![12.0]), 0).unwrap();
    let before = carried(&df);
    let (refused, fired) = allocation::refuse_next_layout(StateBuffer::FROZEN_HEADER_BYTES, align_of::<u128>(), || {
        advance_cached_session(&mut df, None, name, &node, (3, 0))
    });
    assert!(fired, "{refused:?}");
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(df.has_stale_computed());
    assert_eq!(df.column(name).unwrap().get_f64(3), 5.5);
    assert_eq!(carried(&df), before);
    assert_eq!(carried(&sibling), sibling_state);

    assert_eq!(advance_cached_session(&mut df, None, name, &node, (3, 0)).unwrap(), Some(3.5));
    assert_eq!(df.column(name).unwrap().get_f64(3), 3.5);
    assert!(!df.has_stale_computed());
    // The copy belongs to this frame alone; the sibling keeps its session.
    assert_eq!(carried(&sibling), sibling_state);
    assert_eq!(sibling.column(name).unwrap().get_f64(3), 5.5);
}

#[test]
fn a_declined_replay_publication_keeps_the_cached_column() {
    // EMA(3) over closes 1..8 with a placeholder column of -10, a checkpoint at row 2
    // and a pending boundary at row 1: a replay refused by a zero cap publishes
    // nothing, and the same replay under the host budget writes rows 3..8.
    use volas_core::{Checkpoint, MemoryBudget};
    let name = "ema:3";
    let mut df = DataFrame::new(vec!["close".into()], vec![Column::f64((1..=8).map(f64::from).collect())], None).unwrap();
    let node = volas_directive::bind_frame(&parse(name).unwrap(), &|column| df.has_column(column), name).unwrap();
    let state = volas_directive::exec::initial_state(&df, &node, 3).unwrap().unwrap();
    df.set_computed_column(name, Column::f64(vec![-10.0; 8]), Arc::new(node.clone()), volas_directive::lookback::reach(&node)).unwrap();
    df.set_computed_states(name, Some(vec![12.0]), Some(vec![11.0])).unwrap();
    df.set_computed_checkpoint(name, Ok(Checkpoint::with_state(2, state.try_into().unwrap()))).unwrap();
    df.set_computed_pending(name, Some(Checkpoint::with_state(1, vec![10.0].try_into().unwrap()))).unwrap();
    let before = carried(&df);
    let mut refused = MemoryBudget::with_cap(Some(0));
    let error = volas_directive::frame_runtime::replay_cached(&mut df, name, &node, (3, 8, 0), Some(4), &mut refused);
    assert!(matches!(error, Err(VolasError::Memory(_))));
    assert_eq!(refused.committed(), 0);
    assert_eq!(carried(&df), before);
    assert!(df.has_computed_pending(name, 1));

    volas_directive::frame_runtime::replay_cached(&mut df, name, &node, (3, 8, 0), Some(4), &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(df.column(name).unwrap().as_f64().unwrap(), &[-10., -10., -10., 3., 4., 5., 6., 7.]);
    assert!(df.has_computed_pending(name, 4));
}
