use std::collections::HashSet;

use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryBudget, OwnerDescriptor, OwnerId};
use volas_core::{CellWrite, Column, DataFrame, VolasError};
use volas_directive::{bind_live_frame, parse, LiveFrame, RowSelection, ServiceError};

fn close_df(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap()
}

fn unique_bytes(owners: &[OwnerDescriptor]) -> u64 {
    let mut seen = HashSet::new();
    owners
        .iter()
        .filter(|d| !d.excluded && seen.insert(d.owner_id))
        .map(|d| d.chargeable_bytes)
        .sum()
}

fn unique_ids(owners: &[OwnerDescriptor]) -> HashSet<OwnerId> {
    owners
        .iter()
        .filter(|d| !d.excluded && d.chargeable_bytes > 0)
        .map(|d| d.owner_id)
        .collect()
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

fn col_owners(col: &Column) -> Vec<OwnerDescriptor> {
    let mut out = Vec::new();
    col.collect_owners(&mut out).unwrap();
    out
}

fn f64_cells(col: &Column) -> Vec<Option<u64>> {
    (0..col.len())
        .map(|i| col.is_valid(i).then(|| col.get_f64(i).to_bits()))
        .collect()
}

#[test]
fn r2_01_write_cells_rolls_back_atomically_when_source_bump_exceeds_budget() {
    let build_live = |budget: &mut MemoryBudget| {
        let df = close_df((1..=32).map(|i| i as f64 * 10.0).collect());
        let mut live = LiveFrame::new_in_budget(df, budget).unwrap();
        // Fragment SourceDirectory across 16 disjoint single-row writes so
        // `source.bumped_range_in` dominates the post-staging peak.
        for row in (0..32).step_by(2) {
            live.write_cells(
                &[CellWrite {
                    col: 0,
                    rows: vec![row],
                    values: Column::f64(vec![100.0 + row as f64]),
                }],
                budget,
            )
            .unwrap();
        }
        let ast = bind_live_frame(&live, &parse("ma:2@close").unwrap()).unwrap();
        live.install_computed("ma:2@close", ast, IndicatorOptions::default(), budget)
            .unwrap();
        live
    };

    let writes = [CellWrite {
        col: 0,
        rows: vec![1],
        values: Column::f64(vec![999.0]),
    }];

    let mut probe_origin = MemoryBudget::tracked_with_quantum(1);
    let mut probe_live = build_live(&mut probe_origin);
    let mut probe = MemoryBudget::tracked_with_quantum(1);
    probe_live.write_cells(&writes, &mut probe).unwrap();
    let exact_peak = probe.report().peak_reserved_bytes;
    drop(probe_live);
    assert_eq!(probe.report().reserved_bytes, 0);
    assert_eq!(probe_origin.report().reserved_bytes, 0);

    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let mut live = build_live(&mut origin);
    let orig_close = f64_cells(live.frame().column("close").unwrap());
    let orig_ma = f64_cells(live.frame().column("ma:2@close").unwrap());

    let mut tight = MemoryBudget::with_cap_and_quantum(exact_peak - 1, 1);
    let err = live
        .write_cells(&writes, &mut tight)
        .expect_err("tight budget failing at source bump must refuse write_cells");
    assert!(
        matches!(err, ServiceError::Core(VolasError::Memory(_))),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert_eq!(f64_cells(live.frame().column("close").unwrap()), orig_close);
    assert_eq!(f64_cells(live.frame().column("ma:2@close").unwrap()), orig_ma);
    assert!(!live.has_stale_computed());
    assert!(!live.refresh_cached(None, &mut origin).unwrap().changed);
    assert_eq!(f64_cells(live.frame().column("ma:2@close").unwrap()), orig_ma);

    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r2_02_try_clone_charges_indicator_state_ring_on_foreign_ledger() {
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = close_df((1..=300).map(|i| i as f64).collect());
    let mut live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let ast = bind_live_frame(&live, &parse("ma:256@close").unwrap()).unwrap();
    live.install_computed("ma:256@close", ast, IndicatorOptions::default(), &mut origin)
        .unwrap();

    let frame_bytes = unique_bytes(&frame_owners(live.frame()));
    let total_bytes = unique_bytes(&live_owners(&live));
    let min_ring_bytes = (2 * 256 * std::mem::size_of::<f64>()) as u64;
    assert!(
        total_bytes >= frame_bytes + min_ring_bytes,
        "expected IndicatorState rings ({min_ring_bytes} B) in collect_owners: total={total_bytes}, frame={frame_bytes}"
    );

    let mut tight = MemoryBudget::with_cap_and_quantum(total_bytes - 1, 1);
    let err = live
        .try_clone(&mut tight)
        .err()
        .expect("cap below frame + IndicatorState must refuse try_clone");
    assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);

    let mut serving = MemoryBudget::tracked_with_quantum(1);
    let cloned = live.try_clone(&mut serving).unwrap();
    assert!(serving.report().reserved_bytes >= total_bytes);
    drop(cloned);
    assert_eq!(serving.report().reserved_bytes, 0);
    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r2_05_slice_rows_admits_carried_owners_and_select_rows_omits_dropped_window() {
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = close_df((1..=24).map(|i| 10.0 + i as f64).collect());
    let live = LiveFrame::bounded(
        df,
        4,
        &["ema:3@(ma:2@close)"],
        IndicatorOptions::default(),
        &mut origin,
    )
    .unwrap();
    assert!(live.is_windowed());

    let mut serving = MemoryBudget::tracked_with_quantum(1);
    let sliced = live.slice_rows(0, live.height(), &mut serving).unwrap();
    let sliced_owners = live_owners(&sliced);
    let sliced_frame_ids = unique_ids(&frame_owners(sliced.frame()));
    let foreign_non_frame: Vec<_> = sliced_owners
        .iter()
        .filter(|d| {
            !d.excluded
                && d.chargeable_bytes > 0
                && d.ledger_id == Some(origin.ledger_id())
                && !sliced_frame_ids.contains(&d.owner_id)
        })
        .copied()
        .collect();
    assert!(
        !foreign_non_frame.is_empty(),
        "sliced frame must carry over origin window/lead/ChainState owners"
    );
    let sliced_total = unique_bytes(&sliced_owners);
    assert!(
        serving.report().reserved_bytes >= sliced_total,
        "slice_rows must charge all carried owners on serving ledger"
    );
    drop(sliced);
    assert_eq!(serving.report().reserved_bytes, 0);

    let mut tight = MemoryBudget::with_cap_and_quantum(sliced_total - 1, 1);
    let err = live
        .slice_rows(0, live.height(), &mut tight)
        .err()
        .expect("tight cap below sliced live footprint must refuse slice_rows");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))));
    assert_eq!(tight.report().reserved_bytes, 0);

    // `select_rows` drops `window` before admitting, so no window lease is retained.
    let mut select_budget = MemoryBudget::tracked_with_quantum(1);
    let selected = live
        .select_rows(
            RowSelection::Contiguous(0..live.visible_view().height()),
            &mut select_budget,
        )
        .unwrap();
    assert!(!selected.is_windowed());
    let selected_total = unique_bytes(&live_owners(&selected));
    assert!(select_budget.report().reserved_bytes >= selected_total);
    drop(selected);
    assert_eq!(select_budget.report().reserved_bytes, 0);

    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r2_06_drop_columns_releases_dropped_column_lease_immediately() {
    const ROWS: usize = 16_384; // 128 KiB for f64 column
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = DataFrame::new(
        vec!["keep".into(), "drop_me".into()],
        vec![Column::bool(vec![true; ROWS]), Column::f64(vec![2.0; ROWS])],
        None,
    )
    .unwrap();
    let live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let keep_bytes = unique_bytes(&col_owners(live.frame().column("keep").unwrap()));
    let dropped_bytes = unique_bytes(&col_owners(live.frame().column("drop_me").unwrap()));
    assert!(dropped_bytes >= 128 * 1024);

    let mut serving = MemoryBudget::tracked_with_quantum(1);
    let next = live.drop_columns(&["drop_me"], &mut serving).unwrap();

    // Peak admitted the source frame, while post-drop reserved bytes immediately
    // released the 128 KiB dropped column's lease while `next` stays alive.
    assert!(serving.report().peak_reserved_bytes >= keep_bytes + dropped_bytes);
    assert!(
        serving.report().reserved_bytes < dropped_bytes,
        "dropped 128 KiB column lease leaked onto serving ledger: reserved={}, dropped={dropped_bytes}",
        serving.report().reserved_bytes
    );
    assert!(serving.report().reserved_bytes >= keep_bytes);

    drop(next);
    assert_eq!(serving.report().reserved_bytes, 0);
    drop(live);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r2_06_assign_column_and_write_cells_release_replaced_column_leases() {
    const ROWS: usize = 16_384; // 128 KiB for f64 column
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = DataFrame::new(
        vec!["keep".into(), "x".into()],
        vec![Column::bool(vec![true; ROWS]), Column::f64(vec![1.0; ROWS])],
        None,
    )
    .unwrap();
    let live_origin = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let keep_bytes = unique_bytes(&col_owners(live_origin.frame().column("keep").unwrap()));
    let x_bytes = unique_bytes(&col_owners(live_origin.frame().column("x").unwrap()));
    assert!(x_bytes >= 128 * 1024);

    // 1. `assign_column` through `FrameTransaction::publish_in` releases the replaced lease.
    let mut serving_assign = MemoryBudget::tracked_with_quantum(1);
    let mut live_assign = live_origin.try_clone(&mut serving_assign).unwrap();
    assert!(serving_assign.report().reserved_bytes >= keep_bytes + x_bytes);
    live_assign
        .assign_column("x", Column::bool(vec![false; ROWS]), &mut serving_assign)
        .unwrap();
    assert!(
        serving_assign.report().reserved_bytes < x_bytes,
        "replaced 128 KiB column lease leaked after assign_column: reserved={}, old_x={x_bytes}",
        serving_assign.report().reserved_bytes
    );
    assert!(serving_assign.report().reserved_bytes >= keep_bytes);
    drop(live_assign);
    assert_eq!(serving_assign.report().reserved_bytes, 0);

    // 2. COW `write_cells` (`StagedColumn::Replace`) releases the replaced 128 KiB lease.
    let mut serving_write = MemoryBudget::tracked_with_quantum(1);
    let mut live_write = live_origin.try_clone(&mut serving_write).unwrap();
    let old_x_snap = live_write.frame().column("x").unwrap().clone();
    let old_x_ids = unique_ids(&col_owners(&old_x_snap));
    live_write
        .write_cells(
            &[CellWrite {
                col: 1,
                rows: vec![0],
                values: Column::f64(vec![42.0]),
            }],
            &mut serving_write,
        )
        .unwrap();
    drop(old_x_snap);

    let new_x_owners = col_owners(live_write.frame().column("x").unwrap());
    assert_ne!(unique_ids(&new_x_owners), old_x_ids);
    let new_x_bytes = unique_bytes(&new_x_owners);
    let post_bytes = unique_bytes(&live_owners(&live_write));
    assert!(serving_write.report().peak_reserved_bytes >= keep_bytes + x_bytes + new_x_bytes);
    assert!(
        serving_write.report().reserved_bytes < post_bytes + x_bytes / 2,
        "replaced 128 KiB column lease leaked after COW write_cells: reserved={}, post={post_bytes}, old_x={x_bytes}",
        serving_write.report().reserved_bytes
    );
    assert!(serving_write.report().reserved_bytes >= keep_bytes + new_x_bytes);

    drop(live_write);
    assert_eq!(serving_write.report().reserved_bytes, 0);
    drop(live_origin);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r2_06_append_releases_reallocated_column_lease() {
    const ROWS: usize = 16_384; // 128 KiB f64 column with 0 spare capacity
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; ROWS])], None).unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let old_x_owners = col_owners(live.frame().column("x").unwrap());
    let old_x_ids = unique_ids(&old_x_owners);
    let old_x_bytes = unique_bytes(&old_x_owners);
    assert!(old_x_bytes >= 128 * 1024);

    let row = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    let mut serving = MemoryBudget::tracked_with_quantum(1);
    live.append_rows(&row, &mut serving).unwrap();

    let new_x_owners = col_owners(live.frame().column("x").unwrap());
    assert_ne!(
        unique_ids(&new_x_owners),
        old_x_ids,
        "append with 0 spare capacity must reallocate column"
    );
    let new_x_bytes = unique_bytes(&new_x_owners);
    let post_bytes = unique_bytes(&live_owners(&live));
    assert!(serving.report().peak_reserved_bytes >= old_x_bytes + new_x_bytes);
    assert!(
        serving.report().reserved_bytes < post_bytes + old_x_bytes / 2,
        "reallocated 128 KiB column lease leaked onto serving ledger: reserved={}, post={post_bytes}, old_x={old_x_bytes}",
        serving.report().reserved_bytes
    );
    assert!(serving.report().reserved_bytes >= new_x_bytes);
    assert!(
        origin.report().reserved_bytes < old_x_bytes,
        "origin ledger still pinned reallocated column: reserved={}, old_x={old_x_bytes}",
        origin.report().reserved_bytes
    );

    drop(live);
    assert_eq!(serving.report().reserved_bytes, 0);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r3_01_replace_sole_last_null_releases_collapsed_validity_bitmap_lease() {
    use volas_core::{Buffer, Index, IndexKind, Validity};

    const ROWS: usize = 131_072; // 16 KiB packed validity bitmap
    let col = Column::from_f64_buffer(
        Buffer::from_vec(vec![1.0; ROWS]),
        Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i != ROWS - 1)).unwrap(),
    )
    .unwrap();
    let idx = Index::new(None, IndexKind::Int64((0..ROWS as i64).collect::<Vec<_>>().into())).unwrap();
    let df = DataFrame::new(vec!["x".into()], vec![col], Some(idx)).unwrap();
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let mut live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    assert!(live.frame().column("x").unwrap().has_missing());

    // Replace the sole null at the last row on a foreign serving ledger.
    let rep_idx = Index::new(None, IndexKind::Int64(vec![(ROWS - 1) as i64].into())).unwrap();
    let rep = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.0])], Some(rep_idx)).unwrap();
    let mut serving = MemoryBudget::tracked_with_quantum(1);
    live.append_rows(&rep, &mut serving).unwrap();
    assert!(!live.frame().column("x").unwrap().has_missing());

    let post_bytes = unique_bytes(&live_owners(&live));
    assert_eq!(
        serving.report().reserved_bytes,
        post_bytes,
        "collapsed 16 KiB validity bitmap lease must not stay pinned on serving ledger"
    );
    drop(live);
    assert_eq!(serving.report().reserved_bytes, 0);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn r3_02_write_cells_and_replace_append_release_invalidated_computed_state_leases() {
    use volas_core::{Index, IndexKind};

    const ROWS: usize = 20_000;
    let idx = Index::new(None, IndexKind::Int64((0..ROWS as i64).collect::<Vec<_>>().into())).unwrap();
    let df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; ROWS])], Some(idx)).unwrap();
    let mut origin = MemoryBudget::tracked_with_quantum(1);
    let mut live = LiveFrame::new_in_budget(df, &mut origin).unwrap();
    let ast = bind_live_frame(&live, &parse("ma:16384@x").unwrap()).unwrap();
    live.install_computed("ma:16384@x", ast, IndicatorOptions::default(), &mut origin)
        .unwrap();
    let pre_bytes = unique_bytes(&live_owners(&live));

    // 1. write_cells invalidates cached ComputedMeta endpoints from row 0.
    let mut serving_write = MemoryBudget::tracked_with_quantum(1);
    let mut live_write = live.try_clone(&mut serving_write).unwrap();
    assert!(serving_write.report().reserved_bytes >= pre_bytes);
    let clone_overhead = serving_write.report().reserved_bytes - pre_bytes;
    live_write
        .write_cells(
            &[CellWrite {
                col: 0,
                rows: vec![0],
                values: Column::f64(vec![99.0]),
            }],
            &mut serving_write,
        )
        .unwrap();
    let post_write_bytes = unique_bytes(&live_owners(&live_write));
    assert!(post_write_bytes + 128 * 1024 < pre_bytes);
    assert!(
        serving_write.report().reserved_bytes <= post_write_bytes + clone_overhead,
        "invalidated ComputedMeta state lease leaked after write_cells: reserved={}, post={post_write_bytes}, overhead={clone_overhead}",
        serving_write.report().reserved_bytes
    );
    drop(live_write);
    assert_eq!(serving_write.report().reserved_bytes, 0);

    // 2. Non-compacting replacement append drops old `spare_state` (393 KiB) on step-back.
    let add_idx = Index::new(None, IndexKind::Int64(vec![ROWS as i64].into())).unwrap();
    let add_row = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], Some(add_idx)).unwrap();
    live.append_rows(&add_row, &mut origin).unwrap();
    live.refresh_cached(Some("ma:16384@x"), &mut origin).unwrap();
    let add_idx2 = Index::new(None, IndexKind::Int64(vec![(ROWS + 1) as i64].into())).unwrap();
    let add_row2 = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], Some(add_idx2)).unwrap();
    live.append_rows(&add_row2, &mut origin).unwrap();
    live.refresh_cached(Some("ma:16384@x"), &mut origin).unwrap();
    let add_idx3 = Index::new(None, IndexKind::Int64(vec![(ROWS + 2) as i64].into())).unwrap();
    let add_row3 = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], Some(add_idx3)).unwrap();
    live.append_rows(&add_row3, &mut origin).unwrap();
    live.refresh_cached(Some("ma:16384@x"), &mut origin).unwrap();
    // Now `state`, `state_before_last`, and `spare_state` are all populated; overwrite
    // the last row so old `spare_state` is dropped.
    let pre_rep_bytes = unique_bytes(&live_owners(&live));
    let rep_idx = Index::new(None, IndexKind::Int64(vec![(ROWS + 2) as i64].into())).unwrap();
    let rep = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![42.0])], Some(rep_idx)).unwrap();
    let mut serving_rep = MemoryBudget::tracked_with_quantum(1);
    live.append_rows(&rep, &mut serving_rep).unwrap();
    let post_rep_bytes = unique_bytes(&live_owners(&live));
    assert!(post_rep_bytes + 128 * 1024 < pre_rep_bytes);
    assert_eq!(
        serving_rep.report().reserved_bytes,
        post_rep_bytes,
        "invalidated ComputedMeta state lease leaked after replacement append"
    );
    drop(live);
    assert_eq!(serving_rep.report().reserved_bytes, 0);
    assert_eq!(origin.report().reserved_bytes, 0);
}
