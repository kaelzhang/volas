//! RAII memory-reservation, multi-object sharing, compaction-atomicity,
//! `append_folded` validation, `GlobalAlloc` upper-bound, and owner-gate tests
//! for `volas-directive::live`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use volas_compute::IndicatorOptions;
use volas_core::{
    CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError,
};
use volas_directive::{bind_live_frame, parse, LiveFrame};
use volas_time::{AggSpec, FormingBar, TimeFrame};

struct CountingAlloc;

static LIVE_HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE_HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_HEAP_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            if new_size >= layout.size() {
                LIVE_HEAP_BYTES.fetch_add(new_size - layout.size(), Ordering::Relaxed);
            } else {
                LIVE_HEAP_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        out
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn indexed_close_df(labels: &[i64], values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        Some(Index::new(None, IndexKind::Int64(labels.to_vec().into())).unwrap()),
    )
    .unwrap()
}

#[test]
fn try_clone_cow_divergence_never_exceeds_cap_and_refunds_on_drop() {
    let cap = 256 * 1024_u64;
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let seed: Vec<f64> = (1..=500).map(|i| i as f64).collect();
    let base = LiveFrame::bounded(
        close_df(&seed),
        200,
        &["ma:2"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    let base_bytes = base.retained_bytes();
    assert_eq!(budget.committed(), base_bytes);

    let mut clones = Vec::new();
    let mut hit_cap = false;
    for i in 0..64 {
        match base.try_clone(&mut budget) {
            Ok(mut forked) => {
                for step in 0..4 {
                    let row = close_df(&[(1000 + i * 10 + step) as f64]);
                    if forked.append_rows(&row, &mut budget).is_err() {
                        hit_cap = true;
                        break;
                    }
                    if forked.refresh_cached(None, &mut budget).is_err() {
                        hit_cap = true;
                        break;
                    }
                }
                assert!(
                    budget.committed() <= u128::from(cap),
                    "committed {} must never exceed cap {cap}",
                    budget.committed()
                );
                clones.push(forked);
            }
            Err(VolasError::Memory(_)) => {
                hit_cap = true;
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(hit_cap, "forking beyond cap must return VolasError::Memory");

    // Dropping all clones restores budget to exactly base's retained footprint.
    drop(clones);
    assert_eq!(budget.committed(), base.retained_bytes());
    drop(base);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn repeated_slice_rows_drop_refunds_without_leaking() {
    let cap = 128 * 1024_u64;
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let seed: Vec<f64> = (1..=60).map(|i| i as f64).collect();
    let live = LiveFrame::bounded(
        close_df(&seed),
        30,
        &["ema:5"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    let baseline = live.retained_bytes();
    assert_eq!(budget.committed(), baseline);

    for _ in 0..500 {
        let sliced = live.slice_rows(0, live.height(), &mut budget).unwrap();
        assert!(budget.committed() > baseline);
        drop(sliced);
        assert_eq!(budget.committed(), baseline);
    }

    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn append_rows_and_append_folded_compaction_oom_are_atomic() {
    let options = IndicatorOptions::default();

    // Scan tight caps across append_rows triggering compaction: on any Err, height & committed() are unchanged.
    let mut saw_oom = false;
    for cap in (1_500_u64..14_000).step_by(197) {
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let seed: Vec<f64> = (1..=24).map(|i| i as f64).collect();
        let Ok(mut live) = LiveFrame::bounded(close_df(&seed), 6, &["ema:5", "ma:4"], options, &mut budget) else {
            continue;
        };
        for step in 0..20 {
            let h_before = live.height();
            let c_before = budget.committed();
            match live.append_rows(&close_df(&[(100 + step) as f64]), &mut budget) {
                Ok(()) => assert_eq!(budget.committed(), live.retained_bytes()),
                Err(VolasError::Memory(_)) => {
                    saw_oom = true;
                    assert_eq!(live.height(), h_before, "OOM append_rows must not mutate height (cap={cap})");
                    assert_eq!(budget.committed(), c_before, "OOM append_rows must not change committed() (cap={cap})");
                    break;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        drop(live);
        assert_eq!(budget.committed(), 0);
    }
    assert!(saw_oom, "cap scan must exercise at least one append_rows OOM");

    // Same atomicity check for append_folded (replaces_forming = true).
    let mut saw_folded_oom = false;
    for cap in (1_500_u64..14_000).step_by(197) {
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let labels: Vec<i64> = (0..24).collect();
        let vals: Vec<f64> = (1..=24).map(|i| i as f64).collect();
        let Ok(mut live) = LiveFrame::bounded(indexed_close_df(&labels, &vals), 6, &["ema:5"], options, &mut budget) else {
            continue;
        };
        let mut next_label = 23_i64;
        for step in 0..20 {
            let h_before = live.height();
            let c_before = budget.committed();
            let batch = indexed_close_df(&[next_label, next_label + 1], &[99.0, (100 + step) as f64]);
            match live.append_folded(&batch, true, &mut budget) {
                Ok(()) => {
                    next_label += 1;
                    assert_eq!(budget.committed(), live.retained_bytes());
                }
                Err(VolasError::Memory(_)) => {
                    saw_folded_oom = true;
                    assert_eq!(live.height(), h_before, "OOM append_folded must not mutate height (cap={cap})");
                    assert_eq!(budget.committed(), c_before, "OOM append_folded must not change committed() (cap={cap})");
                    break;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        drop(live);
        assert_eq!(budget.committed(), 0);
    }
    assert!(saw_folded_oom, "cap scan must exercise at least one append_folded OOM");
}

#[test]
fn append_folded_validates_empty_batch_schema_and_forming_label_match() {
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(indexed_close_df(&[0, 1], &[10.0, 20.0])).unwrap();

    // Empty batch with unknown column must fail identically to append_rows.
    let bad_empty = DataFrame::new(vec!["other".into()], vec![Column::f64(vec![])], None).unwrap();
    let err_rows = live.append_rows(&bad_empty, &mut budget).unwrap_err();
    let err_folded_false = live.append_folded(&bad_empty, false, &mut budget).unwrap_err();
    let err_folded_true = live.append_folded(&bad_empty, true, &mut budget).unwrap_err();
    assert_eq!(err_folded_false, err_rows);
    assert_eq!(err_folded_true, err_rows);

    // replaces_forming=true with mismatched first-row label must return VolasError::Index.
    let mismatched = indexed_close_df(&[7, 8], &[99.0, 100.0]);
    let err = live.append_folded(&mismatched, true, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Index(_)), "expected VolasError::Index, got {err:?}");
    assert_eq!(live.height(), 2);
    assert_eq!(live.frame().column("close").unwrap().get_f64(1), 20.0);

    // Matching first-row label succeeds.
    let matching = indexed_close_df(&[1, 2], &[25.0, 30.0]);
    live.append_folded(&matching, true, &mut budget).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.frame().column("close").unwrap().get_f64(1), 25.0);
    assert_eq!(live.frame().column("close").unwrap().get_f64(2), 30.0);
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cell_writes_assign_column_with_tf_and_replay_cached_track_reservations() {
    let mut budget = MemoryBudget::with_cap(Some(2 * 1024 * 1024));
    let ts = vec![0_i64, 60_000_000_000, 120_000_000_000, 180_000_000_000];
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![10.0, 20.0, 30.0, 40.0])],
        Some(Index::new(None, IndexKind::Datetime(ts.clone().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut live = LiveFrame::new(df.clone()).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:2").unwrap()).unwrap();
    live.install_computed("ema:2", ast.clone(), IndicatorOptions::default(), &mut budget)
        .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    // apply_cell_writes tracks reservation cleanly.
    live.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![1],
            values: Column::f64(vec![22.0]),
        }],
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    // assign_column_with_tf tracks both LiveFrame and FormingBar reservations cleanly.
    let mut tf = Box::new(FormingBar::seeded(TimeFrame::Min1, AggSpec::ohlcv(), &df).unwrap());
    live.assign_column_with_tf(
        "extra",
        Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
        Some(&mut tf),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes() + tf.retained_bytes());

    drop(tf);
    assert_eq!(budget.committed(), live.retained_bytes());

    // Refresh after cell write, then verify replay_cached on a compacted frame tracks reservation.
    live.refresh_cached(Some("ema:2"), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());
    live.compact_to(2, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());
    live.replay_cached("ema:2", &ast, (0, 2, 0), None, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn retained_bytes_is_bounded_by_independent_global_alloc_delta() {
    let mut budget = MemoryBudget::host_default();
    let n = 4096usize;
    let seed: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
    let before_heap = LIVE_HEAP_BYTES.load(Ordering::Relaxed);
    let live = LiveFrame::bounded(
        close_df(&seed),
        n,
        &["ema:10", "ma:20"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    let after_heap = LIVE_HEAP_BYTES.load(Ordering::Relaxed);
    let retained = live.retained_bytes();
    assert_eq!(budget.committed(), retained);
    // Independent oracle: 3 f64 columns of 4096 rows = 98_304 bytes minimum.
    let min_expected = (3 * n * std::mem::size_of::<f64>()) as u128;
    assert!(
        retained >= min_expected,
        "retained_bytes {retained} must be at least raw column payload {min_expected}"
    );
    let heap_delta = after_heap.saturating_sub(before_heap) as u128;
    assert!(
        retained <= heap_delta.saturating_add(4096),
        "retained_bytes {retained} should not wildly exceed live heap growth {heap_delta}"
    );
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn owner_gate_every_budgeted_live_frame_entry_tracks_reservations_and_refunds_to_zero() {
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let opts = IndicatorOptions::default();

    let mut live = LiveFrame::bounded(
        indexed_close_df(&[0, 1, 2, 3, 4, 5], &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]),
        4,
        &["ema:3"],
        opts,
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.reservation_bytes() + budget.state_committed());
    assert_eq!(budget.committed(), live.retained_bytes());

    live.append_rows(&indexed_close_df(&[6], &[16.0]), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    live.append_folded(&indexed_close_df(&[6, 7], &[16.5, 17.0]), true, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    live.refresh_cached(None, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let expr_ast = bind_live_frame(&live, &parse("close + 1").unwrap()).unwrap();
    live.install_computed("close + 1", expr_ast, opts, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let mom_ast = bind_live_frame(&live, &parse("mom:1").unwrap()).unwrap();
    let _ = live.cache_new("mom:1", &mom_ast, opts, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let _ = live.materialize_refresh("ema:3", &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let _ = live
        .project_columns(&["close".into(), "ema:3".into()], None, &mut budget)
        .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let _ = live.evaluate_visible_in("close + 1", opts, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    live.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![live.height() - 1],
            values: Column::f64(vec![17.5]),
        }],
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    live.assign_column_with_tf(
        "tag",
        Column::f64(vec![1.0; live.logical_range().1]),
        None,
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let _ = live.maybe_compact_in(&mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    live.compact_to(live.height().saturating_sub(1), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let cloned = live.try_clone(&mut budget).unwrap();
    let sliced = live.slice_rows(0, live.height(), &mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        live.reservation_bytes()
            + cloned.reservation_bytes()
            + sliced.reservation_bytes()
            + budget.state_committed()
    );

    drop(sliced);
    drop(cloned);
    assert_eq!(budget.committed(), live.retained_bytes());
    drop(live);
    assert_eq!(budget.committed(), 0);
}
