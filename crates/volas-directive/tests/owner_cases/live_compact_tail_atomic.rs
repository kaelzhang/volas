//! Atomicity and fallible spare-capacity admission for live tail compaction.

use crate::checkpoint_fixtures as checkpoints;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use checkpoints::with_origin;
use volas_core::{
    host_memory, Buffer, Column, DataFrame, Index, IndexKind, MemoryBudget, StrBuffer, Tz,
    Validity, VolasError,
};
use volas_directive::live::{
    Checkpoint, CheckpointBinding, CheckpointPhase, History, LiveFrame, Reach, ANCHOR_CHUNK_POINTS,
    ANCHOR_SPACING,
};
use volas_directive::{parse, Ast};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static REMAINING: Cell<usize> = const { Cell::new(0) };
    static MIN_SIZE: Cell<usize> = const { Cell::new(0) };
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

struct FaultAlloc;

fn should_fail(size: usize) -> bool {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let (calls, bytes) = c.get();
            c.set((calls + 1, bytes + size));
        });
    }
    if !ARMED.try_with(Cell::get).unwrap_or(false) {
        return false;
    }
    if size < MIN_SIZE.try_with(Cell::get).unwrap_or(0) {
        return false;
    }
    let left = REMAINING.with(Cell::get);
    if left == 0 {
        ARMED.with(|a| a.set(false));
        FIRED.with(|f| f.set(true));
        true
    } else {
        REMAINING.with(|r| r.set(left - 1));
        false
    }
}

unsafe impl GlobalAlloc for FaultAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_fail(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_fail(new_size) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

static ALLOCATOR: FaultAlloc = FaultAlloc;

struct Disarm;
impl Drop for Disarm {
    fn drop(&mut self) {
        ARMED.with(|a| a.set(false));
        COUNTING.with(|c| c.set(false));
    }
}

fn fail_alloc<T>(min_size: usize, skip: usize, f: impl FnOnce() -> T) -> (T, bool) {
    let _guard = Disarm;
    FIRED.with(|flag| flag.set(false));
    MIN_SIZE.with(|m| m.set(min_size));
    REMAINING.with(|r| r.set(skip));
    ARMED.with(|a| a.set(true));
    let out = crate::test_allocation::with_allocator(&ALLOCATOR, f);
    ARMED.with(|a| a.set(false));
    (out, FIRED.with(Cell::get))
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let _guard = Disarm;
    ALLOCS.with(|c| c.set((0, 0)));
    COUNTING.with(|c| c.set(true));
    let out = crate::test_allocation::with_allocator(&ALLOCATOR, f);
    COUNTING.with(|c| c.set(false));
    let (calls, bytes) = ALLOCS.with(Cell::get);
    (out, calls, bytes)
}

fn dummy_ast() -> Ast {
    (*parse("close").unwrap()).clone()
}

fn state_at(frame: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    let binding = frame
        .checkpoint_binding(name.into(), Default::default(), 0, at + 1)
        .unwrap();
    Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

#[test]
fn a_declined_anchor_directory_leaves_compaction_unpublished() {
    let count = ANCHOR_CHUNK_POINTS + 4;
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["cache".into()],
            vec![Column::f64(vec![1.0; count])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    checkpoints::publish_fixture(&mut frame, "cache", (*parse("cache").unwrap()).clone(), reach)
        .unwrap();
    let points = (0..count - 1)
        .map(|at| state_at(&frame, "cache", at, vec![1.0]))
        .collect();
    frame.publish_anchor_batch_for_fixture("cache", points, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();

    // The computed map reserves first, then the selected directory's workspace.
    let (result, fired) = fail_alloc(1, 1, || {
        frame.compact_to(count - 1, &mut MemoryBudget::host_default())
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
    assert_eq!(frame.height(), count);
    assert_eq!(
        frame
            .computed_anchors_ref("cache")
            .unwrap()
            .nearest(count - 2)
            .unwrap()
            .at,
        count - 2
    );
    frame
        .compact_to(count - 1, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(frame.height(), count - 1);
}

#[test]
fn compact_tail_mid_column_alloc_failure_leaves_frame_and_columns_unchanged() {
    let sole_f64_vals: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let sole_f32_vals: Vec<f32> = (0..8).map(|i| (i * 2) as f32).collect();
    let shared_f64_vals: Vec<f64> = (10..18).map(|i| i as f64).collect();
    let shared_f64 = Column::f64(shared_f64_vals.clone());
    let _keep_shared = shared_f64.clone();
    let texts: Vec<String> = (0..8)
        .map(|i| format!("{i:02}{}", "x".repeat(510)))
        .collect();

    let mut frame = with_origin(
        DataFrame::new(
            vec![
                "sole_f64".into(),
                "sole_f32".into(),
                "shared_f64".into(),
                "text".into(),
            ],
            vec![
                Column::f64(sole_f64_vals.clone()),
                Column::f32(sole_f32_vals.clone()),
                shared_f64,
                Column::str(texts.clone()),
            ],
            None,
        )
        .unwrap(),
        10,
    );

    // Let the 64-byte shared_f64 slice succeed, then fail the 2048-byte StrBuffer
    // payload allocation for `text`.
    let (result, fired) = fail_alloc(1024, 0, || {
        frame.compact_to(4, &mut MemoryBudget::host_default())
    });
    assert!(
        fired,
        "expected the text column allocation fault to trigger"
    );
    assert!(
        matches!(result, Err(VolasError::Memory(_))),
        "expected Memory error, got {result:?}"
    );

    // Every invariant, length, origin, and cell value must remain untouched.
    assert_eq!(frame.height(), 8);
    assert_eq!(frame.origin(), 10);
    assert_eq!(frame.frame().index().len(), 8);
    assert_eq!(frame.frame().column("sole_f64").unwrap().len(), 8);
    assert_eq!(
        frame.frame().column("sole_f64").unwrap().as_f64().unwrap(),
        sole_f64_vals.as_slice()
    );
    assert_eq!(frame.frame().column("sole_f32").unwrap().len(), 8);
    assert!(frame
        .frame()
        .column("sole_f32")
        .unwrap()
        .equals(&Column::f32(sole_f32_vals)));
    assert_eq!(frame.frame().column("shared_f64").unwrap().len(), 8);
    assert_eq!(
        frame
            .frame()
            .column("shared_f64")
            .unwrap()
            .as_f64()
            .unwrap(),
        shared_f64_vals.as_slice()
    );
    assert_eq!(frame.frame().column("text").unwrap().len(), 8);
    for (i, expected) in texts.iter().enumerate() {
        assert_eq!(
            frame.frame().column("text").unwrap().str_at(i).unwrap(),
            expected
        );
    }
}

#[test]
fn retain_tail_and_compact_tail_admit_2x_float_spare_before_allocating() {
    let host = host_memory() as usize;

    // f64: 1x kept (~70% of host RAM) fits, 2x spare (~140%) exceeds host RAM.
    let kept_f64 = 1_000_000usize;
    let one_col_f64 = kept_f64 * 8;
    let ncols_f64 = (host * 7) / (one_col_f64 * 10) + 2;
    assert!(ncols_f64 * one_col_f64 < host);
    assert!(ncols_f64 * one_col_f64 * 2 > host);
    let shared_f64 = Column::f64(vec![1.0; kept_f64 * 2 + 2]);
    let names: Vec<String> = (0..ncols_f64).map(|i| format!("c{i}")).collect();
    let cols = vec![shared_f64.clone(); ncols_f64];
    let mut df_f64 = LiveFrame::new(DataFrame::new(names, cols, None).unwrap()).unwrap();

    // `slice_with_spare_bytes` matches exact 2x float and 1x non-float footprints.
    assert_eq!(shared_f64.slice_with_spare_bytes(0, 10, 10), 20 * 8);
    assert_eq!(
        Column::f32(vec![1.0; 10]).slice_with_spare_bytes(0, 10, 10),
        20 * 4
    );
    assert_eq!(
        Column::i64(vec![1; 10]).slice_with_spare_bytes(0, 10, 10),
        10 * 8
    );

    // No-op when rows >= height passes admission.
    assert!(df_f64
        .compact_to(df_f64.height(), &mut MemoryBudget::host_default())
        .is_ok());

    let (ret_res, _, ret_bytes) = measure_allocs(|| {
        df_f64.frame().slice_rows_in_budget(
            df_f64.height() - kept_f64,
            df_f64.height(),
            volas_core::SliceMode::LiveAppend,
            &mut MemoryBudget::host_default(),
        )
    });
    assert!(matches!(ret_res, Err(VolasError::Memory(m)) if m.contains("physical memory")));
    assert!(
        ret_bytes < 4096,
        "slice_rows must reject before allocating: {ret_bytes}"
    );

    let (cmp_res, _, cmp_bytes) =
        measure_allocs(|| df_f64.compact_to(kept_f64, &mut MemoryBudget::host_default()));
    assert!(matches!(cmp_res, Err(VolasError::Memory(m)) if m.contains("physical memory")));
    assert!(
        cmp_bytes < 4096,
        "compact_to must reject before allocating: {cmp_bytes}"
    );
    assert_eq!(df_f64.height(), kept_f64 * 2 + 2);
    assert_eq!(df_f64.origin(), 0);

    // f32: 1x kept (~70% of host RAM) fits, 2x spare (~140%) exceeds host RAM.
    let kept_f32 = 2_000_000usize;
    let one_col_f32 = kept_f32 * 4;
    let ncols_f32 = (host * 7) / (one_col_f32 * 10) + 2;
    assert!(ncols_f32 * one_col_f32 < host);
    assert!(ncols_f32 * one_col_f32 * 2 > host);
    let shared_f32 = Column::f32(vec![1.0; kept_f32 * 2 + 2]);
    let names_f32: Vec<String> = (0..ncols_f32).map(|i| format!("f{i}")).collect();
    let cols_f32 = vec![shared_f32; ncols_f32];
    let mut df_f32 = LiveFrame::new(DataFrame::new(names_f32, cols_f32, None).unwrap()).unwrap();

    assert!(matches!(
        df_f32.frame().slice_rows_in_budget(
            df_f32.height() - kept_f32,
            df_f32.height(),
            volas_core::SliceMode::LiveAppend,
            &mut MemoryBudget::host_default(),
        ),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert!(matches!(
        df_f32.compact_to(kept_f32, &mut MemoryBudget::host_default()),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert_eq!(df_f32.height(), kept_f32 * 2 + 2);
}

#[test]
fn a_staged_invalid_checkpoint_compacts_without_replaying_the_boundary() {
    let drop = ANCHOR_SPACING + 1;
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "m".into()],
            vec![
                Column::i64(vec![1; drop + 2]),
                Column::f64(vec![2.; drop + 2]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    checkpoints::publish_fixture(&mut frame,
            "m",
            (*parse("ema:2").unwrap()).clone(),
            Reach {
                lookback: 1,
                resume: 0,
                continuation: 1,
                history: History::Recursive,
            })
        .unwrap();
    let lost = VolasError::Overflow("input exceeds 2^53".into());
    crate::live::active_boundary_fixtures::transition(&mut frame, "m", Some(lost.clone()), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    frame
        .compact_to(2, &mut MemoryBudget::host_default())
        .unwrap();

    assert_eq!((frame.origin(), frame.height()), (drop, 2));
    assert_eq!(
        frame.frame().column("close").unwrap().as_i64(),
        Some(&[1, 1][..])
    );
    assert!(frame.computed_checkpoint("m").is_none());
    assert_eq!(frame.computed_history_lost("m"), Some(&lost));
}

#[test]
fn compact_tail_with_checkpoints_atomicity_and_transitions() {
    let reach = Reach {
        lookback: 2,
        resume: 0,
        continuation: 2,
        history: History::Recursive,
    };
    let texts: Vec<String> = (0..8)
        .map(|i| format!("{i:02}{}", "z".repeat(1022)))
        .collect();
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec![
                "close".into(),
                "ema_promote".into(),
                "ema_lost".into(),
                "text".into(),
            ],
            vec![
                Column::f64((1..=8).map(|i| i as f64).collect()),
                Column::f64(vec![1.0; 8]),
                Column::f64(vec![3.0; 8]),
                Column::str(texts.clone()),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();

    let ast = (*parse("ema:2").unwrap()).clone();
    for name in ["ema_promote", "ema_lost"] {
        checkpoints::publish_fixture(&mut frame, name, ast.clone(), reach).unwrap();
    }
    let old_promote = state_at(&frame, "ema_promote", 1, vec![1.0]);
    let pending_state = volas_compute::StateWords::from_vec_in(vec![30.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let pending_ptr = pending_state.as_ptr();
    let old_lost = VolasError::Value("lost history".into());

    {
        let boundary = old_promote.clone();
        crate::live::active_boundary_fixtures::seed(&mut frame, "ema_promote", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    let binding = frame.checkpoint_binding("ema_promote".into(), Default::default(), 0, 4).unwrap();
    let pending = Checkpoint::with_state_in(binding, pending_state, &mut MemoryBudget::host_default()).unwrap();
    checkpoints::publish_pending(&mut frame, "ema_promote", pending, &mut MemoryBudget::host_default()).unwrap();
    crate::live::active_boundary_fixtures::transition(&mut frame, "ema_lost", Some(old_lost.clone()), &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    // Start == 0 is a no-op.
    frame
        .compact_to(8, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(frame.height(), 8);
    assert!(frame.has_computed_pending("ema_promote", 3));

    // Mid-column failure on `text` (4096-byte payload) leaves checkpoints, pending, lost, and columns intact.
    let (res, fired) = fail_alloc(3072, 0, || {
        frame.compact_to(4, &mut MemoryBudget::host_default())
    });
    assert!(fired);
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(frame.height(), 8);
    assert_eq!(frame.origin(), 0);
    assert!(frame.has_computed_pending("ema_promote", 3));
    assert_eq!(frame.computed_checkpoint("ema_promote"), Some(&old_promote));
    assert_eq!(frame.computed_history_lost("ema_lost"), Some(&old_lost));
    assert_eq!(frame.frame().column("close").unwrap().len(), 8);

    // Without a fault, pending promotes and lost persists atomically with the compaction.
    frame
        .compact_to(4, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!((frame.height(), frame.origin()), (4, 4));
    assert!(!frame.has_computed_pending("ema_promote", 3));
    let promoted = frame.computed_checkpoint("ema_promote").unwrap();
    assert_eq!(promoted.at, 3);
    assert_eq!(promoted.state.as_ref().unwrap().as_ptr(), pending_ptr);
    assert!(frame.computed_checkpoint("ema_lost").is_none());
    assert_eq!(frame.computed_history_lost("ema_lost"), Some(&old_lost));
}

#[test]
fn compact_tail_sole_under_capacity_and_in_place_nan_facts_are_atomic() {
    // Sole-owned len=6, cap=6 compacted to kept=4 needs target_cap=8 (> 6):
    // must allocate fallibly without mutating the 6-row column on OOM.
    let vals_f64: Vec<f64> = (0..6).map(|i| i as f64).collect();
    let vals_f32: Vec<f32> = (0..6).map(|i| i as f32).collect();
    let mut under = LiveFrame::new(
        DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vals_f64.clone()), Column::f32(vals_f32.clone())],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let (res, fired) = fail_alloc(64, 0, || {
        under.compact_to(4, &mut MemoryBudget::host_default())
    });
    assert!(fired);
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(under.height(), 6);
    assert_eq!(
        under.frame().column("a").unwrap().as_f64().unwrap(),
        vals_f64.as_slice()
    );
    assert!(under
        .frame()
        .column("b")
        .unwrap()
        .equals(&Column::f32(vals_f32)));

    // Compacting clean and dirty columns preserves NaN facts after compaction.
    let clean_f64 = Column::f64((0..8).map(|i| i as f64).collect());
    assert!(!clean_f64.has_nan());
    let dirty_f64 = Column::f64(vec![f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    assert!(dirty_f64.has_nan());
    let clean_f32 = Column::f32((0..8).map(|i| i as f32).collect());
    assert!(!clean_f32.has_nan());
    let mut exact = LiveFrame::new(
        DataFrame::new(
            vec!["clean64".into(), "dirty64".into(), "clean32".into()],
            vec![clean_f64, dirty_f64, clean_f32],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    exact
        .compact_to(4, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(exact.height(), 4);
    assert_eq!(
        exact.frame().column("clean64").unwrap().known_has_nan(),
        Some(false)
    );
    assert!(!exact.frame().column("dirty64").unwrap().has_nan());
    assert_eq!(
        exact.frame().column("clean32").unwrap().known_has_nan(),
        Some(false)
    );
}

#[test]
fn slice_index_and_replacements_alloc_failures_return_memory_error_atomically() {
    // Buffer::slice and Column::slice across all dtypes fail cleanly on allocator NULL.
    let buf = Buffer::from_vec(vec![1.0_f64; 256]);
    let (res, fired) = fail_alloc(1024, 0, || buf.slice(0, 256));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));

    let valid_with_hole = Validity::from_valid_iter(128, (0..128).map(|i| i != 0)).unwrap();
    let cols = [
        Column::f64(vec![1.0; 256]),
        Column::f32(vec![1.0; 512]),
        Column::i64_with(vec![1; 128], valid_with_hole.clone()).unwrap(),
        Column::i32_with(vec![1; 256], Validity::dense()).unwrap(),
        Column::bool_with(vec![true; 1024], Validity::dense()).unwrap(),
        Column::datetime(vec![1; 256]).unwrap(),
        Column::str(vec!["a".repeat(16); 128]),
    ];
    for col in &cols {
        let (res, fired) = fail_alloc(1024, 0, || col.slice(0, col.len()));
        assert!(
            fired && matches!(res, Err(VolasError::Memory(_))),
            "col={col:?} res={res:?}"
        );
    }
    // Validity::try_slice and try_take_indices fail cleanly on bitmap word allocation NULL.
    let big_valid = Validity::from_valid_iter(8192, (0..8192).map(|i| i != 0)).unwrap();
    let col_null_bool = Column::bool_with(vec![true; 8192], big_valid).unwrap();
    let (res, fired) = fail_alloc(1024, 1, || col_null_bool.slice(0, 8192));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));
    let idx_all: Vec<usize> = (0..8192).collect();
    let (res, fired) = fail_alloc(1024, 0, || col_null_bool.take(&idx_all));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));

    // Index::try_slice fails cleanly on Int64, Datetime, and Str indexes during compact_to.
    let int_idx = Index::new(
        None,
        IndexKind::Int64((0..256).collect::<Vec<i64>>().into()),
    )
    .unwrap();
    let dt_idx = Index::new(
        None,
        IndexKind::Datetime((0..256).collect::<Vec<i64>>().into(), Tz::Utc),
    )
    .unwrap();
    let str_idx = Index::new(
        None,
        IndexKind::Str(StrBuffer::from_vec(
            (0..256)
                .map(|i| format!("{i:04}{}", "k".repeat(12)))
                .collect(),
        )),
    )
    .unwrap();
    for idx in [int_idx, dt_idx, str_idx] {
        let mut df = LiveFrame::new(
            DataFrame::new(
                vec!["x".into()],
                vec![Column::f64(vec![1.0; 256])],
                Some(idx),
            )
            .unwrap(),
        )
        .unwrap();
        let (res, fired) = fail_alloc(1024, 0, || {
            df.compact_to(128, &mut MemoryBudget::host_default())
        });
        assert!(fired && matches!(res, Err(VolasError::Memory(_))));
        assert_eq!(df.height(), 256);
        assert_eq!(df.origin(), 0);
    }

    // `replacements` vector reservation failure leaves the frame completely unchanged.
    let shared_col = Column::i64(vec![1; 4]);
    let wide_names: Vec<String> = (0..256).map(|i| format!("c{i}")).collect();
    let wide_cols = vec![shared_col; 256];
    let mut wide = LiveFrame::new(DataFrame::new(wide_names, wide_cols, None).unwrap()).unwrap();
    let (res, fired) = fail_alloc(1024, 0, || {
        wide.compact_to(2, &mut MemoryBudget::host_default())
    });
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(wide.height(), 4);
    assert_eq!(wide.origin(), 0);
    assert_eq!(wide.frame().column("c0").unwrap().len(), 4);
}

#[test]
fn lead_before_bytes_covers_older_lead_missing_cols_and_raw_checkpoints() {
    let reach_win = Reach {
        lookback: 5,
        resume: 6,
        continuation: 6,
        history: History::Window,
    };
    let reach_car = Reach {
        lookback: 5,
        resume: 14,
        continuation: 6,
        history: History::Recursive,
    };

    let mut base = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "tag".into(), "ma".into()],
            vec![
                Column::f64((1..=12).map(|i| i as f64).collect()),
                Column::str((0..12).map(|i| format!("t{i}")).collect()),
                Column::f64(vec![0.0; 12]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    checkpoints::publish_fixture(&mut base, "ma", dummy_ast(), reach_win).unwrap();

    // Slice [4..12]: origin=4, height=8, lead holds rows [0..4] (4 rows).
    let mut sub = base.slice_rows(4, 12, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((sub.origin(), sub.height(), sub.lead_rows()), (4, 8, 4));
    // Add columns absent from `sub`'s lead so `lead.tail_bytes` hits the `None` branch.
    sub.assign_column_with_tf("new_str", Column::str(vec!["a".into(); 8]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    sub.assign_column_with_tf("new_i64", Column::i64(vec![1; 8]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    sub.assign_column_with_tf("new_f64", Column::f64(vec![1.0; 8]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut sub_older = sub.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    sub_older
        .compact_to(6, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        (
            sub_older.origin(),
            sub_older.height(),
            sub_older.lead_rows()
        ),
        (6, 6, 6)
    );

    // Frame with raw checkpoint covering rows [2..6] (partial overlap needing NA padding for rows [0..2])
    // and rows [0..6] (exact overlap, no padding), plus an absent column (`extra`).
    let mut raw_frame = with_origin(
        DataFrame::new(
            vec![
                "close".into(),
                "tag".into(),
                "extra".into(),
                "ema_pad".into(),
                "ema_exact".into(),
            ],
            vec![
                Column::f64((7..=14).map(|i| i as f64).collect()),
                Column::str((7..=14).map(|i| format!("s{i}")).collect()),
                Column::i64(vec![1; 8]),
                Column::f64(vec![0.0; 8]),
                Column::f64(vec![0.0; 8]),
            ],
            None,
        )
        .unwrap(),
        6,
    );
    let ema_ast = (*parse("ema:7").unwrap()).clone();
    let ema_key = volas_directive::exec::checkpoint_key(&ema_ast, |n| {
        raw_frame.frame().column(n).ok().map(Column::dtype)
    })
    .unwrap();
    checkpoints::publish_fixture(&mut raw_frame, "ema_pad", ema_ast.clone(), reach_car)
        .unwrap();
    checkpoints::publish_fixture(&mut raw_frame, "ema_exact", ema_ast.clone(), reach_car)
        .unwrap();
    let mut cont = raw_frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    cont.source_history.spans[0].rows.start = 0;
    let source = cont.source_history.generation_at(5).unwrap();
    cont.computed[0].since = 2;
    cont.computed[0].binding_key = ema_key.clone();
    cont.computed[0].checkpoint = Some(
        Checkpoint::with_raw_in(
            CheckpointBinding {
                key: ema_key.clone(),
                options: Default::default(),
                source,
                history_start: 2,
                covered: 2..6,
                phase: CheckpointPhase::Closed,
            },
            vec![("close".into(), Column::f64(vec![1.0; 4]))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    cont.computed[1].since = 0;
    cont.computed[1].binding_key = ema_key.clone();
    cont.computed[1].checkpoint = Some(
        Checkpoint::with_raw_in(
            CheckpointBinding {
                key: ema_key,
                options: Default::default(),
                source,
                history_start: 0,
                covered: 0..6,
                phase: CheckpointPhase::Closed,
            },
            vec![("close".into(), Column::f64(vec![1.0; 6]))], &mut volas_core::MemoryBudget::host_default())
        .unwrap(),
    );
    let mut restored = LiveFrame::new(
        DataFrame::new(
            raw_frame.frame().names().to_vec(),
            raw_frame.frame().columns().to_vec(),
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .with_continuation(cont, |_| Ok((ema_ast.clone(), reach_car)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    .unwrap();

    restored
        .compact_to(6, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        (restored.origin(), restored.height(), restored.lead_rows()),
        (8, 6, 8)
    );
}
