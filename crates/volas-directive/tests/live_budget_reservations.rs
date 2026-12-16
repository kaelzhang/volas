//! Resident buffer accounting and transactional mutation of live frames.

#[path = "support/checkpoints.rs"]
mod checkpoints;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use volas_compute::IndicatorOptions;
use volas_core::{
    CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError,
};
use volas_directive::live::{namespace, WindowState};
use volas_directive::{bind_live_frame, parse, LiveFrame};
use volas_time::{AggSpec, FormingBar, TimeFrame};

struct CountingAlloc;
thread_local! {
    static THREAD_LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

fn thread_live_bytes() -> isize {
    THREAD_LIVE_BYTES.with(Cell::get)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_add(layout.size() as isize)));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_sub(layout.size() as isize)));
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            let delta = new_size as isize - layout.size() as isize;
            let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_add(delta)));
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
    let base_bytes = base.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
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
    assert_eq!(budget.committed(), base.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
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
    let baseline = live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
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
                Ok(()) => assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()),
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
                    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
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
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![1],
            values: Column::f64(vec![22.0]),
        }],
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let mut tf = Box::new(FormingBar::seeded(TimeFrame::Min1, AggSpec::ohlcv(), &df, &mut budget).unwrap());
    live.assign_column_with_tf(
        "extra",
        Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
        Some(&mut tf),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + tf.retained_bytes_in_budget(&mut volas_core::MemoryBudget::host_default()).unwrap());
    drop(tf);
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.refresh_cached(Some("ema:2"), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.compact_to(2, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    checkpoints::revisit_close_from(&mut live, 0, &mut budget);
    live.refresh_cached(Some("ema:2"), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn retained_bytes_is_bounded_by_independent_global_alloc_delta() {
    let mut budget = MemoryBudget::host_default();
    let n = 4096usize;
    let seed: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
    let before_heap = thread_live_bytes();
    let live = LiveFrame::bounded(
        close_df(&seed),
        n,
        &["ema:10", "ma:20"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    let after_heap = thread_live_bytes();
    let retained = live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(budget.committed(), retained);
    let min_expected = (3 * n * std::mem::size_of::<f64>()) as u128;
    assert!(
        retained >= min_expected,
        "retained_bytes {retained} must be at least raw column payload {min_expected}"
    );
    let heap_delta = (after_heap - before_heap).max(0) as u128;
    assert!(
        retained <= heap_delta.saturating_add(4096),
        "retained_bytes {retained} should not wildly exceed live heap growth {heap_delta}"
    );
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn streaming_mutations_refund_the_entire_shared_budget_on_drop() {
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
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.append_rows(&indexed_close_df(&[6], &[16.0]), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.append_folded(&indexed_close_df(&[6, 7], &[16.5, 17.0]), true, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.refresh_cached(None, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let expr_ast = bind_live_frame(&live, &parse("close + 1").unwrap()).unwrap();
    live.install_computed("close + 1", expr_ast, opts, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let mom_ast = bind_live_frame(&live, &parse("mom:1").unwrap()).unwrap();
    let _ = live.cache_new("mom:1", &mom_ast, opts, &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let _ = live.materialize_refresh_with("ema:3", &mut budget, |_, cached, _| Ok(cached), |error| error).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let _ = live
        .project_columns(&["close".into(), "ema:3".into()], None, &mut budget)
        .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let _ = live.with_evaluated_visible_in("close + 1", None, opts, &mut budget, |column, _| Ok(column), |error| error).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.apply_cell_writes(
        vec![CellWrite {
            col: 0,
            rows: vec![live.height() - 1],
            values: Column::f64(vec![17.5]),
        }],
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.assign_column_with_tf(
        "tag",
        Column::f64(vec![1.0; live.logical_range().1]),
        None,
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    let _ = live.maybe_compact_in(&mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    live.compact_to(live.height().saturating_sub(1), &mut budget).unwrap();
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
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
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn global_alloc_resident_heap_is_bounded_by_committed_after_appends_and_compaction() {
    let mut budget = MemoryBudget::host_default();
    let seed: Vec<f64> = (0..64).map(|i| 100.0 + i as f64).collect();
    let before_heap = thread_live_bytes();
    let mut live = LiveFrame::new(close_df(&seed)).unwrap();
    for expr in ["ema:10", "ma:20"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        live.install_computed(expr, ast, IndicatorOptions::default(), &mut budget)
            .unwrap();
    }
    for i in 0..1000 {
        live.append_rows(&close_df(&[200.0 + i as f64]), &mut budget)
            .unwrap();
        if i % 64 == 63 {
            live.refresh_cached(None, &mut budget).unwrap();
        }
    }
    live.refresh_cached(None, &mut budget).unwrap();
    let after_append_heap = thread_live_bytes();
    let append_delta = (after_append_heap - before_heap).max(0) as u128;
    let committed_append = budget.committed();
    assert_eq!(committed_append, live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    assert!(
        append_delta <= committed_append.saturating_add(8 * 1024),
        "live heap delta {append_delta} exceeded committed {committed_append} + slack after appends"
    );
    live.compact_to(256, &mut budget).unwrap();
    let after_compact_heap = thread_live_bytes();
    let compact_delta = (after_compact_heap - before_heap).max(0) as u128;
    let committed_compact = budget.committed();
    assert_eq!(committed_compact, live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    assert!(
        compact_delta <= committed_compact.saturating_add(8 * 1024),
        "live heap delta {compact_delta} exceeded committed {committed_compact} + slack after compact_to"
    );
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn shared_budget_multi_frame_and_forked_clones_never_under_count() {
    let opts = IndicatorOptions::default();
    // 1. Multi-frame shared budget: 120 ema:5 frames + up to 30 ma:4000 frames under one cap.
    let cap = 3_000_000_u64;
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let mut frames = Vec::new();
    let ema_seed: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    for _ in 0..120 {
        let f = LiveFrame::bounded(close_df(&ema_seed), 6, &["ema:5"], opts, &mut budget).unwrap();
        frames.push(f);
    }
    let ma_seed: Vec<f64> = (1..=4100).map(|i| i as f64).collect();
    let mut saw_oom = false;
    for _ in 0..30 {
        match LiveFrame::bounded(close_df(&ma_seed), 100, &["ma:4000"], opts, &mut budget) {
            Ok(f) => {
                frames.push(f);
                let sum_retained: u128 = frames.iter().map(|frame| frame.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()).sum();
                assert!(
                    budget.committed() >= sum_retained,
                    "committed {} < sum_retained {sum_retained}",
                    budget.committed()
                );
                assert!(sum_retained <= u128::from(cap));
            }
            Err(VolasError::Memory(_)) => {
                saw_oom = true;
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(saw_oom, "30 ma:4000 frames must hit 3MB cap");
    drop(frames);
    assert_eq!(budget.committed(), 0);
    // 2. Forked live clones on one cap: committed >= sum(retained), including after dropping base.
    let clone_cap = 65_536_u64;
    let mut clone_budget = MemoryBudget::with_cap(Some(clone_cap));
    let base = LiveFrame::bounded(close_df(&ema_seed), 6, &["ema:5"], opts, &mut clone_budget).unwrap();
    let mut clones = Vec::new();
    let mut hit_clone_cap = false;
    for i in 0..120 {
        match base.try_clone(&mut clone_budget) {
            Ok(mut forked) => {
                let row = close_df(&[100.0 + i as f64]);
                if forked.append_rows(&row, &mut clone_budget).is_err()
                    || forked.refresh_cached(None, &mut clone_budget).is_err()
                {
                    hit_clone_cap = true;
                    break;
                }
                clones.push(forked);
                let sum_retained = base.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()
                    + clones.iter().map(|frame| frame.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()).sum::<u128>();
                assert!(
                    clone_budget.committed() >= sum_retained,
                    "forked committed {} < sum_retained {sum_retained}",
                    clone_budget.committed()
                );
                assert!(sum_retained <= u128::from(clone_cap));
            }
            Err(VolasError::Memory(_)) => {
                hit_clone_cap = true;
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(hit_clone_cap, "forking clones must hit 64KiB cap");
    drop(base);
    let remaining_retained: u128 = clones.iter().map(|frame| frame.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()).sum();
    assert!(
        clone_budget.committed() >= remaining_retained,
        "after dropping base, committed {} < remaining_retained {remaining_retained}",
        clone_budget.committed()
    );
    drop(clones);
    assert_eq!(clone_budget.committed(), 0);
    // 3. Cross-budget ema:10: moving frame from budget_a to budget_b must not under-count.
    let mut budget_a = MemoryBudget::host_default();
    let mut budget_b = MemoryBudget::host_default();
    let mut cross = LiveFrame::bounded(close_df(&ema_seed), 6, &["ema:10"], opts, &mut budget_a).unwrap();
    cross.append_rows(&close_df(&[99.0]), &mut budget_b).unwrap();
    assert!(
        budget_b.committed() >= cross.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        "cross-budget committed {} < retained {}",
        budget_b.committed(),
        cross.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()
    );
    drop(cross);
    assert_eq!(budget_a.committed(), 0);
    assert_eq!(budget_b.committed(), 0);
}

#[test]
fn untracked_and_cross_budget_cap_sweep_atomicity_across_live_entries() {
    let opts = IndicatorOptions::default();
    let seed: Vec<f64> = (1..=64).map(|i| i as f64).collect();
    let caps: Vec<u64> = [0, 1, 64, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192].into();
    // 1. install_computed (untracked + cap=1 + cross-budget).
    let mut saw_install_oom = false;
    for &cap in &caps {
        for cross in [false, true] {
            let mut b_old = MemoryBudget::host_default();
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            if cross {
                live.append_rows(&close_df(&[65.0]), &mut b_old).unwrap();
            }
            let old_c = b_old.committed();
            let before = live.frame().try_clone().unwrap();
            let ast = bind_live_frame(&live, &parse("ema:5").unwrap()).unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) = live.install_computed("ema:5", ast, opts, &mut b) {
                saw_install_oom = true;
                assert!(!live.is_computed("ema:5"));
                assert!(live.frame().equals(&before));
                assert_eq!(b.committed(), 0);
                assert_eq!(b_old.committed(), old_c);
            }
            drop(live);
            assert_eq!(b.committed(), 0);
            assert_eq!(b_old.committed(), 0);
        }
    }
    assert!(saw_install_oom);
    // 2. cache_new (via cache_prepared_in), refresh_cached_reporting, assign_column_with_tf,
    //    apply_cell_writes, write_cells_with_tf, replay_cached, compact_to fast path, install_window.
    let mut saw_any = [false; 7];
    for &cap in &caps {
        // cache_new
        {
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let before = live.frame().try_clone().unwrap();
            let ast = bind_live_frame(&live, &parse("ma:5").unwrap()).unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) = live.cache_new("ma:5", &ast, opts, &mut b) {
                saw_any[0] = true;
                assert!(!live.is_computed("ma:5"));
                assert!(live.frame().equals(&before));
                assert_eq!(b.committed(), 0);
            }
        }
        // refresh_cached_reporting on cross-budget stale frame
        {
            let mut b_old = MemoryBudget::host_default();
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let ast = bind_live_frame(&live, &parse("ema:5").unwrap()).unwrap();
            live.install_computed("ema:5", ast, opts, &mut b_old).unwrap();
            live.append_rows(&close_df(&[65.0]), &mut b_old).unwrap();
            let old_c = b_old.committed();
            let before = live.frame().try_clone().unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            let (pubd, res) = live.refresh_cached_reporting(Some("ema:5"), &mut b);
            if let Err(VolasError::Memory(_)) = res {
                saw_any[1] = true;
                assert!(!pubd);
                assert!(live.frame().equals(&before));
                assert!(live.has_stale_computed());
                assert_eq!(b.committed(), 0);
                assert_eq!(b_old.committed(), old_c);
            }
            drop(live);
            assert_eq!(b.committed(), 0);
            assert_eq!(b_old.committed(), 0);
        }
        // Whole-column assignment.
        {
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let before = live.frame().try_clone().unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) =
                live.assign_column_with_tf("tag", Column::f64(vec![1.0; seed.len()]), None, &mut b)
            {
                saw_any[2] = true;
                assert!(live.frame().equals(&before));
                assert_eq!(b.committed(), 0);
            }
        }
        // apply_cell_writes & write_cells_with_tf
        {
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let before = live.frame().try_clone().unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) = live.write_cells_with_tf(
                vec![(0, vec![0], Column::f64(vec![999.0]))],
                None,
                &mut b,
            ) {
                saw_any[3] = true;
                assert!(live.frame().equals(&before));
                assert_eq!(b.committed(), 0);
            }
        }
        // Serving replay on a compacted frame funded by another ledger.
        {
            let mut b_old = MemoryBudget::host_default();
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let ast = bind_live_frame(&live, &parse("ema:5").unwrap()).unwrap();
            live.install_computed("ema:5", ast.clone(), opts, &mut b_old).unwrap();
            live.compact_to(16, &mut b_old).unwrap();
            checkpoints::revisit_close_from(&mut live, 0, &mut b_old);
            let old_c = b_old.committed();
            let before = live.frame().try_clone().unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) = live.refresh_cached(Some("ema:5"), &mut b) {
                saw_any[4] = true;
                assert!(live.frame().equals(&before));
                assert_eq!(b.committed(), 0);
                assert_eq!(b_old.committed(), old_c);
            }
            drop(live);
            assert_eq!(b.committed(), 0);
            assert_eq!(b_old.committed(), 0);
        }
        // compact_to fast path (no computed columns, in-place)
        {
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let before = live.frame().try_clone().unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) = live.compact_to(32, &mut b) {
                saw_any[5] = true;
                assert!(live.frame().equals(&before));
                assert_eq!(live.origin(), 0);
                assert_eq!(b.committed(), 0);
            }
        }
        // install_window on untracked frame
        {
            let mut live = LiveFrame::new(close_df(&seed)).unwrap();
            let mut b = MemoryBudget::with_cap(Some(cap));
            if let Err(VolasError::Memory(_)) =
                live.install_window(WindowState::new(8, 4).unwrap(), &mut b)
            {
                saw_any[6] = true;
                assert!(live.window().is_none());
                assert_eq!(b.committed(), 0);
            }
        }
    }
    assert!(saw_any.iter().all(|&hit| hit), "every entry must hit OOM in cap sweep: {saw_any:?}");
}

#[test]
fn validate_schema_and_identity_owner_resolve_computed_and_aliased_data_columns() {
    let raw_df = |names: &[&str]| {
        DataFrame::new(
            names.iter().map(|s| (*s).to_owned()).collect(),
            names.iter().map(|_| Column::f64(vec![1.0, 2.0])).collect(),
            None,
        )
        .unwrap()
    };
    let err = LiveFrame::new(raw_df(&["close", "ma:2", "MA:02"])).err().unwrap();
    assert!(err.to_string().contains("both own directive identity 'ma:2'"));
    let err = LiveFrame::new(raw_df(&["MA:02", "close", "ma:2"])).err().unwrap();
    assert!(err.to_string().contains("both own directive identity 'ma:2'"));
    let err = LiveFrame::new(raw_df(&[
        "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "1", "1.0",
    ]))
    .err()
    .unwrap();
    assert!(err.to_string().contains("both own directive identity '1'"));
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(raw_df(&["close", "1.0"])).unwrap();
    let ast = bind_live_frame(&live, &parse("ma:2").unwrap()).unwrap();
    live.install_computed("ma:2", ast, IndicatorOptions::default(), &mut budget)
        .unwrap();
    namespace::validate_schema(&live).unwrap();
    assert_eq!(namespace::identity_owner(&live, "ma:2").as_deref(), Some("ma:2"));
    assert_eq!(namespace::identity_owner(&live, "1").as_deref(), Some("1.0"));
    assert_eq!(namespace::identity_owner(&live, "rsi:14"), None);
}

#[test]
fn recursive_install_refunds_capacity_at_and_above_the_first_anchor() {
    let mut budget = MemoryBudget::host_default();
    for (expr, sizes, repetitions) in [
        ("ema:10", &[511, 512, 513][..], 1),
        ("ema:5", &[513, 1_000, 60_000][..], 100),
    ] {
        for &n in sizes {
            for _ in 0..repetitions {
                let baseline = thread_live_bytes();
                let mut live = LiveFrame::new(close_df(&vec![8.0; n])).unwrap();
                let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
                live.install_computed(expr, ast, IndicatorOptions::default(), &mut budget).unwrap();
                let bytes = budget.committed();
                assert_eq!(bytes, live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), "{expr}, {n} rows");
                assert!(bytes >= (2 * n * size_of::<f64>()) as u128);
                assert!((thread_live_bytes() - baseline) as u128 <= bytes + 8 * 1024);
                assert_eq!(live.frame().column(expr).unwrap().get_f64(n - 1), 8.0);
                drop(live);
                assert_eq!(budget.committed(), 0, "{expr}, {n} rows");
            }
        }
    }
}


#[test]
fn lazy_cache_and_explicit_install_admit_the_untracked_source() {
    let name = "repeat:2@close";
    let node = parse(name).unwrap();
    let data = close_df(&[1.0; 4_096]);
    let mut budget = MemoryBudget::with_cap(Some(32_767));
    let mut live = LiveFrame::new(data.try_clone().unwrap()).unwrap();
    let explicit = live.install_computed(name, (*node).clone(), Default::default(), &mut budget);
    let lazy = live.materialize_refresh_with(name, &mut budget, |_, cached, _| Ok(cached), |error| error);
    let projected = live.project_columns(&[name.to_owned()], None, &mut budget);
    assert!(matches!(explicit, Err(VolasError::Memory(_))));
    assert!(matches!(lazy, Err(volas_directive::live::ServiceError::Core(VolasError::Memory(_)))));
    assert!(matches!(projected, Err(volas_directive::live::ServiceError::Core(VolasError::Memory(_)))));
    assert_eq!(budget.committed(), 0);
    assert!(live.frame().equals(&data));
    assert_eq!(live.frame().width(), 1);
}

#[test]
fn repeat_install_fits_its_source_and_boolean_output_in_forty_thousand_bytes() {
    let mut budget = MemoryBudget::with_cap(Some(40_000));
    let mut live = LiveFrame::new(close_df(&[1.0; 4_096])).unwrap();
    let name = "repeat:2@close";
    live.install_computed(name, (*parse(name).unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();
    let output = live.frame().column(name).unwrap();
    assert!(!output.is_valid(0));
    for row in 1..4_096 {
        assert!(output.is_valid(row));
        assert!(output.as_bool().unwrap()[row]);
    }
    let source_bytes = 4_096 * size_of::<f64>() as u128;
    let value_bytes = 4_096 * size_of::<bool>() as u128;
    assert!(budget.committed() >= source_bytes + value_bytes);
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_staged_forming_write_keeps_both_holders_atomic_on_either_ledger() {
    for same_ledger in [true, false] {
        let source = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![2.0, 4.0, 8.0])],
            Some(Index::new(None, IndexKind::Datetime(
                vec![0, 60_000_000_000, 120_000_000_000].into(), Tz::Utc,
            )).unwrap()),
        ).unwrap();
        let mut home = MemoryBudget::with_cap(Some(1 << 20));
        let mut other = MemoryBudget::with_cap(Some(1 << 20));
        let mut live = LiveFrame::from_projected_in(source.clone(), None, &mut home).unwrap();
        let mut forming = Box::new(FormingBar::seeded(TimeFrame::Min1, AggSpec::ohlcv(), &source, &mut home).unwrap());
        let (before_home, before_other) = (home.committed(), other.committed());
        let budget = if same_ledger { &mut home } else { &mut other };
        let original = budget.transient(|scope| live.continuation(scope)).unwrap();
        let old_state = forming.raw_bars_or_seed().cloned();
        let mut tight = MemoryBudget::with_cap(Some(0));
        let invalid = vec![(0, vec![2], Column::i64(vec![13]))];
        assert!(matches!(live.write_cells_with_tf(invalid, Some(&mut forming), &mut tight),
            Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
        assert!(live.frame().equals(&source));
        assert_eq!(budget.transient(|scope| live.continuation(scope)).unwrap(), original);
        assert_eq!(forming.raw_bars_or_seed().map(|bars| bars.height()), old_state.as_ref().map(|bars| bars.height()));
        if let Some(old) = old_state.as_ref() {
            assert!(forming.raw_bars_or_seed().unwrap().equals(old));
        }
        assert_eq!(budget.committed(), if same_ledger { before_home } else { before_other });

        assert!(live.write_cells_with_tf(vec![(0, vec![2], Column::i64(vec![13]))], Some(&mut forming), budget).unwrap());
        let close = live.frame().column("close").unwrap();
        assert_eq!(close.as_f64().unwrap(), &[2.0, 4.0, 13.0]);
        assert_eq!(close.null_count(), 0);
        drop(forming);
        drop(live);
        assert_eq!((home.committed(), other.committed()), (0, 0));
    }
}
