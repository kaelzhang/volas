use std::collections::HashSet;

use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryBudget, OwnerDescriptor, OwnerId};
use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_directive::{bind_live_frame, execute, parse, Continuation, LiveFrame};
use volas_time::{AggSpec, TimeFrame};

fn close_df(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap()
}

fn unique_bytes(owners: &[OwnerDescriptor]) -> u64 {
    let mut seen = HashSet::new();
    owners.iter().filter(|d| !d.excluded && seen.insert(d.owner_id)).map(|d| d.chargeable_bytes).sum()
}

fn unique_ids(owners: &[OwnerDescriptor]) -> HashSet<OwnerId> {
    owners.iter().filter(|d| !d.excluded && d.chargeable_bytes > 0).map(|d| d.owner_id).collect()
}

fn live_owners(live: &LiveFrame) -> Vec<OwnerDescriptor> {
    let mut out = Vec::new();
    live.collect_owners(&mut out).unwrap();
    out
}

fn frame_owners(df: &DataFrame) -> Vec<OwnerDescriptor> {
    let mut out = Vec::new();
    df.collect_owners(&mut out).unwrap();
    out
}

#[test]
fn live_frame_forming_bar_owners_are_collected_admitted_and_retained_across_compact() {
    let mut ts = vec![0i64, 10_000_000_000];
    let mut closes = vec![10.0, 11.0];
    let mut volumes = vec![1i64, 2];
    for sec in 0..32i64 {
        ts.push(60_000_000_000 + sec * 1_000_000_000);
        closes.push(20.0 + sec as f64);
        volumes.push(10 + sec);
    }
    let idx = Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap();
    let df = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(closes), Column::i64(volumes)],
        Some(idx),
    )
    .unwrap();

    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let mut live = LiveFrame::new_in_budget(df, &mut origin)
        .unwrap()
        .cumulate(TimeFrame::Min1, AggSpec::ohlcv(), &mut origin)
        .unwrap();

    let mut forming_owners = Vec::new();
    live.forming_bar().unwrap().collect_owners(&mut forming_owners).unwrap();
    let forming_ids = unique_ids(&forming_owners);
    let forming_bytes = unique_bytes(&forming_owners);
    assert!(!forming_ids.is_empty() && forming_bytes > 0);

    let owners = live_owners(&live);
    let live_ids = unique_ids(&owners);
    for id in &forming_ids {
        assert!(live_ids.contains(id), "LiveFrame::collect_owners missed FormingBar owner {id:?}");
    }
    let total_bytes = unique_bytes(&owners);
    assert!(total_bytes > forming_bytes);

    // Cross-ledger try_clone must refuse when cap < total owners (including FormingBar).
    let mut tight = MemoryBudget::with_cap_and_quantum(total_bytes - 1, 1);
    let err = live.try_clone(&mut tight).err().expect("tight cap must refuse");
    assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);

    // Sufficient cross-ledger serving budget charges FormingBar owners and refunds on drop.
    let mut serving = MemoryBudget::tracked_with_quantum(1);
    let cloned = live.try_clone(&mut serving).unwrap();
    assert!(serving.report().reserved_bytes >= total_bytes);
    drop(cloned);
    assert_eq!(serving.report().reserved_bytes, 0);

    // compact_to must also retain FormingBar serving leases on a foreign serving budget.
    let mut compact_serving = MemoryBudget::tracked_with_quantum(1);
    live.compact_to(1, &mut compact_serving).unwrap();
    assert!(compact_serving.report().reserved_bytes >= forming_bytes);
    drop(live);
    assert_eq!(compact_serving.report().reserved_bytes, 0);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn window_state_declarations_share_owner_on_clone_and_refund_on_prune() {
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = close_df((1..=8).map(|i| i as f64).collect());
    let mut live = LiveFrame::bounded(
        df,
        4,
        &["ma:2@close", "ema:3@close"],
        IndicatorOptions::default(),
        &mut origin,
    )
    .unwrap();

    let frame_ids = unique_ids(&frame_owners(live.frame()));
    let owners = live_owners(&live);

    let mut clone_budget = MemoryBudget::tracked_with_quantum(1);
    let cloned = live.try_clone(&mut clone_budget).unwrap();
    let cloned_ids = unique_ids(&live_owners(&cloned));

    let expected_two =
        (2 * std::mem::size_of::<String>() + "ma:2".len() + "ema:3".len()) as u64;
    let shared_window: Vec<_> = owners
        .iter()
        .filter(|d| {
            !frame_ids.contains(&d.owner_id)
                && cloned_ids.contains(&d.owner_id)
                && d.chargeable_bytes == expected_two
        })
        .copied()
        .collect();
    assert_eq!(shared_window.len(), 1);
    assert_eq!(shared_window[0].chargeable_bytes, expected_two);
    let initial_win_id = shared_window[0].owner_id;
    drop(cloned);
    assert_eq!(clone_budget.report().reserved_bytes, 0);

    // Demoting one declared computed column prunes its declaration and reallocates.
    live.assign_column("ma:2", Column::f64(vec![1.0; 4]), &mut origin).unwrap();
    let frame_after_one = unique_ids(&frame_owners(live.frame()));
    let after_one = live_owners(&live);
    let expected_one = (std::mem::size_of::<String>() + "ema:3".len()) as u64;
    assert!(!unique_ids(&after_one).contains(&initial_win_id));
    let one_win: Vec<_> = after_one
        .iter()
        .filter(|d| !frame_after_one.contains(&d.owner_id) && d.chargeable_bytes == expected_one)
        .copied()
        .collect();
    assert_eq!(one_win.len(), 1);
    let mid_win_id = one_win[0].owner_id;

    // Demoting the last declared column clears the window owner completely.
    live.assign_column("ema:3", Column::f64(vec![2.0; 4]), &mut origin).unwrap();
    assert!(!unique_ids(&live_owners(&live)).contains(&mid_win_id));
    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn computed_meta_spare_state_owners_remain_visible_after_last_row_invalidation() {
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = close_df((1..=8).map(|i| 10.0 + i as f64).collect());
    let mut live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:3@(ma:2)").unwrap()).unwrap();
    assert!(matches!(ast.continuation(), Continuation::Chain(_)));
    live.install_computed("ema:3@(ma:2)", ast, IndicatorOptions::default(), &mut origin).unwrap();

    let frame_before_ids = unique_ids(&frame_owners(live.frame()));
    let non_frame_before: HashSet<OwnerId> =
        unique_ids(&live_owners(&live)).difference(&frame_before_ids).copied().collect();
    // Includes SourceDirectory (1) + ChainState in `state` + `state_before_last` + stage tail(s).
    assert!(non_frame_before.len() >= 4, "expected chain endpoint owners");

    // Invalidate only the last row so `state` moves into `spare_state`.
    live.write_cells(
        &[CellWrite { col: 0, rows: vec![7], values: Column::f64(vec![99.0]) }],
        &mut origin,
    )
    .unwrap();

    let after_ids = unique_ids(&live_owners(&live));
    let preserved = non_frame_before.iter().filter(|id| after_ids.contains(id)).count();
    // Only SourceDirectory was replaced by bump_range_in; both state & spare_state stay reported.
    assert_eq!(preserved, non_frame_before.len() - 1);
    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn cross_ledger_partial_tail_refresh_tracks_next_col_and_reclaims_cleanly() {
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let mut live =
        LiveFrame::new_in_budget(close_df((1..=16).map(|i| i as f64).collect()), &mut origin)
            .unwrap();
    let ast = bind_live_frame(&live, &parse("ema:3@close").unwrap()).unwrap();
    live.install_computed("ema:3@close", ast.clone(), IndicatorOptions::default(), &mut origin)
        .unwrap();
    live.append_rows(&close_df((17..=24).map(|i| i as f64).collect()), &mut origin).unwrap();

    let mut serving = MemoryBudget::tracked_with_quantum(1);
    assert!(live.refresh_cached(None, &mut serving).unwrap().changed);
    let expected = execute(live.frame(), &ast, IndicatorOptions::default()).unwrap();
    let col = live.frame().column("ema:3@close").unwrap();
    assert!(col.equals(&expected));

    let mut col_owners = Vec::new();
    col.collect_owners(&mut col_owners).unwrap();
    assert!(!col_owners.is_empty());
    assert!(col_owners.iter().all(|d| d.ledger_id == Some(serving.ledger_id())));
    let col_bytes = unique_bytes(&col_owners);
    assert!(serving.report().reserved_bytes >= col_bytes);

    let mut third = MemoryBudget::tracked_with_quantum(1);
    let cloned = live.try_clone(&mut third).unwrap();
    assert!(third.report().reserved_bytes >= col_bytes);
    drop(cloned);
    assert_eq!(third.report().reserved_bytes, 0);

    drop(live);
    assert_eq!(serving.report().reserved_bytes, 0);
    assert_eq!(origin.report().reserved_bytes, 0);
}
