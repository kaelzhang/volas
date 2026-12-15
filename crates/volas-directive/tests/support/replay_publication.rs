use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};

use crate::{bind_live_frame, parse, Ast};
use crate::checkpoint_fixtures as checkpoints;
use crate::live::{CachePublication, LiveFrame};
use crate::session_fixtures::{self as session, capture};

use super::replay_publish::replay_column_in;

fn assert_replay_publication_refusal(error: VolasError) {
    assert!(
        matches!(&error, VolasError::Memory(message)
            if message.contains("checkpoint replay publication")
                && message.contains("cannot reserve")
                && message.ends_with("the memory budget of 0 bytes")),
        "{error:?}"
    );
}

#[test]
fn a_declined_replay_publication_keeps_the_cached_column() {
    // EMA(3) over closes 1..8 with a placeholder column of -10, a checkpoint at row 2
    // and a pending boundary at row 1. Bounded refresh will also need a new pending
    // point at row 4. A refused refresh preserves the previous point and all values.
    let name = "ema:3";
    let mut df = LiveFrame::new(DataFrame::new(vec!["close".into()], vec![Column::f64((1..=8).map(f64::from).collect())], None).unwrap()).unwrap();
    let node = volas_directive::bind_frame(&parse(name).unwrap(), &|column| df.frame().has_column(column)).unwrap();
    let state = capture(df.frame(), &node, 3, Default::default()).unwrap().unwrap().state.unwrap();
    let point = checkpoints::raw_state(&df, &node, 0, 3, &state);
    let pending = checkpoints::raw_state(&df, &node, 0, 2, &[10.0]);
    checkpoints::install_words(&mut df, name, &node, Column::f64(vec![-10.0; 8]),
        [Some(volas_compute::StateWords::from_vec_in(vec![12.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), Some(volas_compute::StateWords::from_vec_in(vec![11.0], &mut volas_core::MemoryBudget::host_default()).unwrap())], Vec::new());
    {
        let boundary = point;
        crate::live::active_boundary_fixtures::seed(&mut df, name, boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    checkpoints::publish_pending(&mut df, name, pending, &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.install_window(volas_directive::live::WindowState::new(3, 2).unwrap(), &mut MemoryBudget::host_default()).unwrap();
    checkpoints::revisit_close_from(&mut df, 3, &mut MemoryBudget::host_default());
    let snapshot = |frame: &LiveFrame| format!("{:?}", frame.continuation(&mut MemoryBudget::host_default()).unwrap());
    let before = snapshot(&df);
    let values = df.frame().column(name).unwrap().clone();
    let old_pending = df.computed_pending_checkpoint(name, 1).unwrap().clone();
    let mut refused = MemoryBudget::with_cap(Some(0));
    let error = replay_column_in(&mut df, None, name, &node, (3, 8, 0), Some(4), Default::default(), &mut refused)
        .unwrap_err();
    assert_replay_publication_refusal(error);
    assert_eq!(refused.committed(), 0);
    assert_eq!(snapshot(&df), before);
    assert_eq!(*df.frame().column(name).unwrap(), values);
    assert!(df.has_computed_pending(name, 1));
    assert_eq!(df.computed_pending_checkpoint(name, 1), Some(&old_pending));
    assert!(!df.has_computed_pending(name, 4));

    replay_column_in(&mut df, None, name, &node, (3, 8, 0), Some(4), Default::default(), &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(df.frame().column(name).unwrap().as_f64().unwrap(), &[-10., -10., -10., 3., 4., 5., 6., 7.]);
    assert!(df.has_computed_pending(name, 4));
}

fn cached_replay_frame() -> (LiveFrame, Ast) {
    const NAME: &str = "ema:3";
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=8).map(f64::from).collect())],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let parsed = parse(NAME).unwrap();
    let node = bind_live_frame(&live, &parsed).unwrap();
    let options = IndicatorOptions::default();
    let (_, state, before, anchors) =
        session::execute_for_live_cache(live.frame(), &node, options).unwrap();
    let binding_key = volas_directive::exec::checkpoint_key(&node, |name| {
        live.frame().column(name).ok().map(Column::dtype)
    })
    .unwrap();
    let point = checkpoints::rebind(
        &live,
        &node,
        session::capture(live.frame(), &node, 3, options)
            .unwrap()
            .unwrap(),
    );
    let pending = checkpoints::rebind(
        &live,
        &node,
        session::capture(live.frame(), &node, 2, options)
            .unwrap()
            .unwrap(),
    );
    let source_binding = Some(
        live.checkpoint_binding(
            binding_key.clone(),
            options,
            live.origin(),
            live.origin() + live.frame().height(),
        )
        .unwrap(),
    );
    live.publish_computed_in(
        NAME,
        CachePublication::Install {
            values: Column::f64(vec![-10.0; 8]),
            directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [state, before],
            anchors,
            options,
            binding_key,
            source_binding,
        },
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    {
        let boundary = point;
        crate::live::active_boundary_fixtures::seed(&mut live, NAME, boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    checkpoints::publish_pending(&mut live, NAME, pending, &mut volas_core::MemoryBudget::host_default()).unwrap();
    live.install_window(volas_directive::live::WindowState::new(3, 2).unwrap(), &mut MemoryBudget::host_default()).unwrap();
    checkpoints::revisit_close_from(&mut live, 3, &mut MemoryBudget::host_default());
    (live, node)
}

#[test]
fn declined_replay_publication_returns_memory_error_and_leaves_frame_unchanged() {
    const NAME: &str = "ema:3";
    let (mut live, node) = cached_replay_frame();
    let before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let values = live.frame().column(NAME).unwrap().clone();
    let pending = live.computed_pending_checkpoint(NAME, 1).unwrap().clone();
    let mut budget = MemoryBudget::with_cap(Some(0));
    let error = replay_column_in(&mut live, None, NAME, &node, (3, 8, 0), Some(4), Default::default(), &mut budget)
        .unwrap_err();
    assert_replay_publication_refusal(error);
    assert_eq!(budget.committed(), 0);
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
    assert_eq!(*live.frame().column(NAME).unwrap(), values);
    assert!(live.has_computed_pending(NAME, 1));
    assert_eq!(live.computed_pending_checkpoint(NAME, 1), Some(&pending));
    assert!(!live.has_computed_pending(NAME, 4));
}

#[test]
fn compact_and_replay_header_failures_leave_checkpoints_and_pending_unchanged() {
    let mut host = MemoryBudget::host_default();
    let seed: Vec<f64> = (1..=24).map(|i| i as f64).collect();
    let mut live = LiveFrame::bounded(
        DataFrame::new(vec!["close".into()], vec![Column::f64(seed)], None).unwrap(),
        4,
        &["ema:3", "ema:4"],
        IndicatorOptions::default(),
        &mut host,
    )
    .unwrap();
    let before = live.frame().try_clone().unwrap();
    let cont_before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(128));
    let err = live.compact_to(6, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(tight.committed(), 0);
    assert!(live.frame().equals(&before));
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), cont_before);
    live.compact_to(8, &mut host).unwrap();
    checkpoints::revisit_close_from(&mut live, 0, &mut host);
    let r_before = live.frame().try_clone().unwrap();
    let r_cont = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let node = bind_live_frame(&live, &parse("ema:3").unwrap()).unwrap();
    let height = live.height();
    let pending = live.origin() + 2;
    let mut saw_replay_header_refusal = false;
    for cap in [0_u64, 64, 256, 512, 1024] {
        let mut b = MemoryBudget::with_cap(Some(cap));
        if let Err(VolasError::Memory(message)) =
            replay_column_in(&mut live, None, "ema:3", &node, (0, height, 0), Some(pending), Default::default(), &mut b)
        {
            saw_replay_header_refusal |= message.contains("checkpoint replay publication");
            assert_eq!(b.committed(), 0);
            assert!(live.frame().equals(&r_before));
            assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), r_cont);
        }
    }
    assert!(saw_replay_header_refusal);
}
