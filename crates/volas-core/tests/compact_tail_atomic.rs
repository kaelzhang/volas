//! Atomicity and fallible spare-capacity admission for live tail compaction.

#[path = "support/checkpoints.rs"]
mod checkpoints;
use checkpoints::{binding, state_at};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_core::{
    host_memory, Buffer, CarriedStates, Checkpoint, Column, CombineOp, CompactionCheckpoint,
    DataFrame, History, Index, IndexKind, Reach, Replay, Result, RowGroups, StrBuffer, Tz,
    Validity, VolasError,
};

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

#[global_allocator]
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
    let out = f();
    ARMED.with(|a| a.set(false));
    (out, FIRED.with(Cell::get))
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let _guard = Disarm;
    ALLOCS.with(|c| c.set((0, 0)));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let (calls, bytes) = ALLOCS.with(Cell::get);
    (out, calls, bytes)
}

struct NoReplay;
impl Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<Checkpoint>> {
        Ok(None)
    }
    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<CarriedStates>> {
        Ok(None)
    }
}

#[test]
fn a_declined_anchor_directory_leaves_compaction_unpublished() {
    let count = volas_core::dataframe::ANCHOR_CHUNK_POINTS + 4;
    let mut frame = DataFrame::new(vec!["cache".into()], vec![Column::f64(vec![1.0; count])], None).unwrap();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    frame.set_computed("cache", Arc::new(()), reach).unwrap();
    let points = (0..count - 1).map(|at| state_at(&frame, "cache", at, vec![1.0])).collect();
    frame.keep_computed_anchors("cache", points).unwrap();
    let before = frame.continuation().unwrap();

    // The computed map reserves first, then the selected directory's workspace.
    let (result, fired) = fail_alloc(1, 1, || frame.compact_tail(count - 1, &NoReplay));
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("selected anchor directory")));
    assert_eq!(frame.continuation().unwrap(), before);
    assert_eq!(frame.height(), count);
    assert_eq!(frame.computed_anchors_ref("cache").unwrap().nearest(count - 2).unwrap().at, count - 2);
    frame.compact_tail(count - 1, &NoReplay).unwrap();
    assert_eq!(frame.height(), count - 1);
}

#[test]
fn compact_tail_mid_column_alloc_failure_leaves_frame_and_columns_unchanged() {
    let sole_f64_vals: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let sole_f32_vals: Vec<f32> = (0..8).map(|i| (i * 2) as f32).collect();
    let shared_f64_vals: Vec<f64> = (10..18).map(|i| i as f64).collect();
    let shared_f64 = Column::f64(shared_f64_vals.clone());
    let _keep_shared = shared_f64.clone();
    let texts: Vec<String> = (0..8).map(|i| format!("{i:02}{}", "x".repeat(510))).collect();

    let mut frame = DataFrame::new(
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
    .unwrap()
    .with_origin(10)
    .unwrap();

    // Let the 64-byte shared_f64 slice succeed, then fail the 2048-byte StrBuffer
    // payload allocation for `text`.
    let (result, fired) = fail_alloc(1024, 0, || frame.compact_tail(4, &NoReplay));
    assert!(fired, "expected the text column allocation fault to trigger");
    assert!(
        matches!(result, Err(VolasError::Memory(_))),
        "expected Memory error, got {result:?}"
    );

    // Every invariant, length, origin, and cell value must remain untouched.
    assert_eq!(frame.height(), 8);
    assert_eq!(frame.origin(), 10);
    assert_eq!(frame.index().len(), 8);
    assert_eq!(frame.column("sole_f64").unwrap().len(), 8);
    assert_eq!(frame.column("sole_f64").unwrap().as_f64().unwrap(), sole_f64_vals.as_slice());
    assert_eq!(frame.column("sole_f32").unwrap().len(), 8);
    assert!(frame.column("sole_f32").unwrap().equals(&Column::f32(sole_f32_vals)));
    assert_eq!(frame.column("shared_f64").unwrap().len(), 8);
    assert_eq!(frame.column("shared_f64").unwrap().as_f64().unwrap(), shared_f64_vals.as_slice());
    assert_eq!(frame.column("text").unwrap().len(), 8);
    for (i, expected) in texts.iter().enumerate() {
        assert_eq!(frame.column("text").unwrap().str_at(i).unwrap(), expected);
    }
}

#[test]
fn fold_reduce_with_spare_overflow_returns_memory_error() {
    let groups = [vec![0usize]];
    let rg = RowGroups::new(&groups, 1).unwrap();
    let f64_col = Column::f64(vec![1.0]);
    let f32_col = Column::f32(vec![1.0]);
    let i64_col = Column::i64(vec![1]);
    let i32_col = Column::i32(vec![1]);
    let bool_col = Column::bool(vec![true]);
    let dt_col = Column::datetime(vec![1]).unwrap();
    let over_host = (host_memory() / 8 + 2) as usize;

    for (col, op) in [
        (&f64_col, CombineOp::Sum),
        (&f64_col, CombineOp::Keep),
        (&f32_col, CombineOp::Sum),
        (&f32_col, CombineOp::Keep),
        (&i64_col, CombineOp::Sum),
        (&i64_col, CombineOp::Keep),
        (&i32_col, CombineOp::Sum),
        (&i32_col, CombineOp::Keep),
        (&bool_col, CombineOp::Keep),
        (&dt_col, CombineOp::Max),
        (&dt_col, CombineOp::Keep),
    ] {
        let err = rg.reduce_with_spare(col, op, usize::MAX, 0);
        assert!(
            matches!(err, Err((0, VolasError::Memory(_)))),
            "expected Memory error on spare overflow for {col:?} / {op:?}, got {err:?}"
        );
    }

    // Physical-memory refusal and allocator fault on finite and non-finite float endpoints.
    assert!(!f64_col.has_nonfinite());
    assert_eq!(rg.reduce_with_spare(&f64_col, CombineOp::Keep, 4, 0).unwrap().as_f64().unwrap(), &[1.0]);
    assert!(matches!(
        rg.reduce_with_spare(&f64_col, CombineOp::Keep, over_host, 0),
        Err((0, VolasError::Memory(m))) if m.contains("physical memory")
    ));
    let nan_f64 = Column::f64(vec![f64::NAN]);
    assert!(matches!(
        rg.reduce_with_spare(&nan_f64, CombineOp::Keep, over_host, 0),
        Err((0, VolasError::Memory(m))) if m.contains("physical memory")
    ));
    let (res, fired) = fail_alloc(32, 0, || rg.reduce_with_spare(&f64_col, CombineOp::Sum, 8, 0));
    assert!(fired);
    assert!(matches!(res, Err((0, VolasError::Memory(_)))));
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
    let mut df_f64 = DataFrame::new(names, cols, None).unwrap();

    // `slice_with_spare_bytes` matches exact 2x float and 1x non-float footprints.
    assert_eq!(shared_f64.slice_with_spare_bytes(0, 10, 10), 20 * 8);
    assert_eq!(Column::f32(vec![1.0; 10]).slice_with_spare_bytes(0, 10, 10), 20 * 4);
    assert_eq!(Column::i64(vec![1; 10]).slice_with_spare_bytes(0, 10, 10), 10 * 8);

    // No-op when rows >= height passes admission.
    assert!(df_f64.admit_compact_tail_bytes(df_f64.height()).is_ok());
    assert!(matches!(
        df_f64.admit_compact_tail_bytes(kept_f64),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));

    let (ret_res, _, ret_bytes) = measure_allocs(|| df_f64.retain_tail(kept_f64, &NoReplay));
    assert!(matches!(ret_res, Err(VolasError::Memory(m)) if m.contains("physical memory")));
    assert!(ret_bytes < 4096, "retain_tail must reject before allocating: {ret_bytes}");

    let (cmp_res, _, cmp_bytes) = measure_allocs(|| df_f64.compact_tail(kept_f64, &NoReplay));
    assert!(matches!(cmp_res, Err(VolasError::Memory(m)) if m.contains("physical memory")));
    assert!(cmp_bytes < 4096, "compact_tail must reject before allocating: {cmp_bytes}");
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
    let mut df_f32 = DataFrame::new(names_f32, cols_f32, None).unwrap();

    assert!(matches!(
        df_f32.retain_tail(kept_f32, &NoReplay),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert!(matches!(
        df_f32.compact_tail(kept_f32, &NoReplay),
        Err(VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert_eq!(df_f32.height(), kept_f32 * 2 + 2);
}

#[test]
fn a_staged_invalid_checkpoint_compacts_without_replaying_the_boundary() {
    struct UnreadableBoundary;

    impl Replay for UnreadableBoundary {
        fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<Checkpoint>> {
            Err(VolasError::Overflow("boundary read repeated".into()))
        }

        fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<CarriedStates>> {
            Ok(None)
        }
    }

    let drop = volas_core::dataframe::ANCHOR_SPACING + 1;
    let mut frame = DataFrame::new(
        vec!["close".into(), "m".into()],
        vec![Column::i64(vec![1; drop + 2]), Column::f64(vec![2.; drop + 2])],
        None,
    ).unwrap();
    frame.set_computed("m", Arc::new(()), Reach {
        lookback: 1, resume: 0, continuation: 1, history: History::Carried,
    }).unwrap();
    let lost = VolasError::Overflow("input exceeds 2^53".into());
    frame.compact_tail_with_checkpoints(2, &UnreadableBoundary, vec![
        ("m".into(), CompactionCheckpoint::Set(Err(Some(lost.clone())))),
    ]).unwrap();

    assert_eq!((frame.origin(), frame.height()), (drop, 2));
    assert_eq!(frame.column("close").unwrap().as_i64(), Some(&[1, 1][..]));
    assert!(frame.computed_checkpoint("m").is_none());
    assert_eq!(frame.computed_history_lost("m"), Some(&lost));
}

#[test]
fn compact_tail_with_checkpoints_atomicity_and_transitions() {
    let reach = Reach {
        lookback: 2,
        resume: 0,
        continuation: 2,
        history: History::Carried,
    };
    let texts: Vec<String> = (0..8).map(|i| format!("{i:02}{}", "z".repeat(1022))).collect();
    let mut frame = DataFrame::new(
        vec![
            "close".into(),
            "ema_promote".into(),
            "ema_set".into(),
            "ema_lost".into(),
            "ema_mismatch".into(),
            "text".into(),
        ],
        vec![
            Column::f64((1..=8).map(|i| i as f64).collect()),
            Column::f64(vec![1.0; 8]),
            Column::f64(vec![2.0; 8]),
            Column::f64(vec![3.0; 8]),
            Column::f64(vec![4.0; 8]),
            Column::str(texts.clone()),
        ],
        None,
    )
    .unwrap();

    for name in ["ema_promote", "ema_set", "ema_lost", "ema_mismatch"] {
        frame.set_computed(name, Arc::new(()), reach).unwrap();
    }
    let old_promote = state_at(&frame, "ema_promote", 1, vec![1.0]);
    let pending_state = volas_core::StateWords::try_from(vec![30.0]).unwrap();
    let pending_ptr = pending_state.as_ptr();
    let old_set = state_at(&frame, "ema_set", 1, vec![2.0]);
    let old_lost = state_at(&frame, "ema_lost", 1, vec![3.0]);
    let old_mismatch = state_at(&frame, "ema_mismatch", 1, vec![4.0]);

    frame.set_computed_checkpoint("ema_promote", Ok(old_promote.clone())).unwrap();
    frame.set_computed_pending("ema_promote", Some(Checkpoint::with_state(binding(&frame, "ema_promote", 0, 3), pending_state).unwrap())).unwrap();
    frame.set_computed_checkpoint("ema_set", Ok(old_set.clone())).unwrap();
    frame.set_computed_checkpoint("ema_lost", Ok(old_lost.clone())).unwrap();
    frame.set_computed_checkpoint("ema_mismatch", Ok(old_mismatch.clone())).unwrap();

    let new_set = state_at(&frame, "ema_set", 3, vec![20.0]);
    let updates = || {
        vec![
            ("ema_promote".into(), CompactionCheckpoint::PromotePending { at: 3 }),
            ("ema_set".into(), CompactionCheckpoint::Set(Ok(new_set.clone()))),
            (
                "ema_lost".into(),
                CompactionCheckpoint::Set(Err(Some(VolasError::Value("lost history".into())))),
            ),
            ("ema_mismatch".into(), CompactionCheckpoint::PromotePending { at: 99 }),
        ]
    };

    // Start == 0 is a no-op.
    frame.compact_tail_with_checkpoints(8, &NoReplay, updates()).unwrap();
    assert_eq!(frame.height(), 8);
    assert!(frame.has_computed_pending("ema_promote", 3));

    // Metadata reservation failure inside continued_columns_with leaves frame untouched.
    let (res, fired) = fail_alloc(1024, 0, || {
        frame.compact_tail_with_checkpoints(4, &NoReplay, updates())
    });
    assert!(fired);
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert!(frame.has_computed_pending("ema_promote", 3));
    assert_eq!(frame.computed_checkpoint("ema_set"), Some(&old_set));

    // Mid-column failure on `text` (4096-byte payload) leaves checkpoints, pending, lost, and columns intact.
    let (res, fired) = fail_alloc(3072, 0, || {
        frame.compact_tail_with_checkpoints(4, &NoReplay, updates())
    });
    assert!(fired);
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(frame.height(), 8);
    assert_eq!(frame.origin(), 0);
    assert!(frame.has_computed_pending("ema_promote", 3));
    assert_eq!(frame.computed_checkpoint("ema_promote"), Some(&old_promote));
    assert_eq!(frame.computed_checkpoint("ema_set"), Some(&old_set));
    assert_eq!(frame.computed_checkpoint("ema_lost"), Some(&old_lost));
    assert!(frame.computed_history_lost("ema_lost").is_none());
    assert_eq!(frame.computed_checkpoint("ema_mismatch"), Some(&old_mismatch));
    assert_eq!(frame.column("close").unwrap().len(), 8);

    // Without a fault, all staged checkpoints commit atomically with the compaction.
    frame.compact_tail_with_checkpoints(4, &NoReplay, updates()).unwrap();
    assert_eq!((frame.height(), frame.origin()), (4, 4));
    assert!(!frame.has_computed_pending("ema_promote", 3));
    let promoted = frame.computed_checkpoint("ema_promote").unwrap();
    assert_eq!(promoted.at, 3);
    assert_eq!(promoted.state.as_ref().unwrap().as_ptr(), pending_ptr);
    assert_eq!(frame.computed_checkpoint("ema_set"), Some(&new_set));
    assert!(frame.computed_checkpoint("ema_lost").is_none());
    assert_eq!(
        frame.computed_history_lost("ema_lost"),
        Some(&VolasError::Value("lost history".into()))
    );
    assert_eq!(frame.computed_checkpoint("ema_mismatch"), Some(&old_mismatch));
}

#[test]
fn compact_tail_sole_under_capacity_and_in_place_nan_facts_are_atomic() {
    // Sole-owned len=6, cap=6 compacted to kept=4 needs target_cap=8 (> 6):
    // must allocate fallibly without mutating the 6-row column on OOM.
    let vals_f64: Vec<f64> = (0..6).map(|i| i as f64).collect();
    let vals_f32: Vec<f32> = (0..6).map(|i| i as f32).collect();
    let mut under = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vals_f64.clone()), Column::f32(vals_f32.clone())],
        None,
    )
    .unwrap();
    let (res, fired) = fail_alloc(64, 0, || under.compact_tail(4, &NoReplay));
    assert!(fired);
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(under.height(), 6);
    assert_eq!(under.column("a").unwrap().as_f64().unwrap(), vals_f64.as_slice());
    assert!(under.column("b").unwrap().equals(&Column::f32(vals_f32)));

    // Sole-owned len=8, cap=8 compacted to kept=4 reuses in place with 0 allocations,
    // preserving NO_NAN on clean columns and clearing SOME_NAN on dirty columns.
    let clean_f64 = Column::f64((0..8).map(|i| i as f64).collect());
    assert!(!clean_f64.has_nan());
    let dirty_f64 = Column::f64(vec![f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    assert!(dirty_f64.has_nan());
    let clean_f32 = Column::f32((0..8).map(|i| i as f32).collect());
    assert!(!clean_f32.has_nan());
    let mut exact = DataFrame::new(
        vec!["clean64".into(), "dirty64".into(), "clean32".into()],
        vec![clean_f64, dirty_f64, clean_f32],
        None,
    )
    .unwrap();
    let (res, calls, bytes) = measure_allocs(|| exact.compact_tail(4, &NoReplay));
    res.unwrap();
    assert_eq!((calls, bytes), (0, 0));
    assert_eq!(exact.height(), 4);
    assert_eq!(exact.column("clean64").unwrap().known_has_nan(), Some(false));
    assert_eq!(exact.column("dirty64").unwrap().known_has_nan(), None);
    assert!(!exact.column("dirty64").unwrap().has_nan());
    assert_eq!(exact.column("clean32").unwrap().known_has_nan(), Some(false));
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
        assert!(fired && matches!(res, Err(VolasError::Memory(_))), "col={col:?} res={res:?}");
    }
    // Validity::try_slice and try_take_indices fail cleanly on bitmap word allocation NULL.
    let big_valid = Validity::from_valid_iter(8192, (0..8192).map(|i| i != 0)).unwrap();
    let col_null_bool = Column::bool_with(vec![true; 8192], big_valid).unwrap();
    let (res, fired) = fail_alloc(1024, 1, || col_null_bool.slice(0, 8192));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));
    let idx_all: Vec<usize> = (0..8192).collect();
    let (res, fired) = fail_alloc(1024, 0, || col_null_bool.take(&idx_all));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));

    // Index::try_slice fails cleanly on Int64, Datetime, and Str indexes during compact_tail.
    let int_idx = Index::new(None, IndexKind::Int64((0..256).collect::<Vec<i64>>().into())).unwrap();
    let dt_idx = Index::new(None, IndexKind::Datetime((0..256).collect::<Vec<i64>>().into(), Tz::Utc)).unwrap();
    let str_idx = Index::new(
        None,
        IndexKind::Str(StrBuffer::from_vec((0..256).map(|i| format!("{i:04}{}", "k".repeat(12))).collect())),
    )
    .unwrap();
    for idx in [int_idx, dt_idx, str_idx] {
        let mut df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; 256])], Some(idx)).unwrap();
        let (res, fired) = fail_alloc(1024, 0, || df.compact_tail(128, &NoReplay));
        assert!(fired && matches!(res, Err(VolasError::Memory(_))));
        assert_eq!(df.height(), 256);
        assert_eq!(df.origin(), 0);
    }

    // `replacements` vector reservation failure leaves the frame completely unchanged.
    let shared_col = Column::i64(vec![1; 4]);
    let wide_names: Vec<String> = (0..256).map(|i| format!("c{i}")).collect();
    let wide_cols = vec![shared_col; 256];
    let mut wide = DataFrame::new(wide_names, wide_cols, None).unwrap();
    // Each i64 slice(2, 4) allocates 16 bytes; replacements Vec grows past 1024 bytes.
    let (res, fired) = fail_alloc(1024, 0, || wide.compact_tail(2, &NoReplay));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(wide.height(), 4);
    assert_eq!(wide.origin(), 0);
    assert_eq!(wide.column("c0").unwrap().len(), 4);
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
        resume: 6,
        continuation: 6,
        history: History::Carried,
    };

    // Build a frame that retains a lead (`older > 0`), then add new data columns not present
    // in the lead (exercising `na_storage_bytes` for Utf8, I64, F64) and attach a raw
    // checkpoint covering rows before the lead (exercising `raw_checkpoint_prefix_bytes` for
    // padded, exact, and absent columns).
    let mut base = DataFrame::new(
        vec!["close".into(), "tag".into(), "ma".into()],
        vec![
            Column::f64((1..=12).map(|i| i as f64).collect()),
            Column::str((0..12).map(|i| format!("t{i}")).collect()),
            Column::f64(vec![0.0; 12]),
        ],
        None,
    )
    .unwrap();
    base.set_computed("ma", Arc::new(()), reach_win).unwrap();

    // Slice [4..12]: origin=4, height=8, lead holds rows [0..4] (4 rows).
    let mut sub = base.rows(4, 12, &NoReplay).unwrap();
    assert_eq!((sub.origin(), sub.height(), sub.lead_rows()), (4, 8, 4));
    // Add columns absent from `sub`'s lead so `lead.tail_bytes` hits the `None` branch.
    sub.set_column("new_str", Column::str(vec!["a".into(); 8])).unwrap();
    sub.set_column("new_i64", Column::i64(vec![1; 8])).unwrap();
    sub.set_column("new_f64", Column::f64(vec![1.0; 8])).unwrap();
    // Add a cached column at the end and compact to 6 rows (start=2, wanted=6 -> own=2, older=4).
    let mut sub_older = sub.clone();
    sub_older.compact_tail(6, &NoReplay).unwrap();
    assert_eq!((sub_older.origin(), sub_older.height(), sub_older.lead_rows()), (6, 6, 6));

    // Frame with raw checkpoint covering rows [2..6] (partial overlap needing NA padding for rows [0..2])
    // and rows [0..6] (exact overlap, no padding), plus an absent column (`new_str`).
    let mut raw_frame = DataFrame::new(
        vec!["close".into(), "tag".into(), "extra".into(), "ema_pad".into(), "ema_exact".into()],
        vec![
            Column::f64((7..=14).map(|i| i as f64).collect()),
            Column::str((7..=14).map(|i| format!("s{i}")).collect()),
            Column::i64(vec![1; 8]),
            Column::f64(vec![0.0; 8]),
            Column::f64(vec![0.0; 8]),
        ],
        None,
    )
    .unwrap()
    .with_origin(6)
    .unwrap();
    raw_frame.set_computed("ema_pad", Arc::new(()), reach_car).unwrap();
    raw_frame.set_computed("ema_exact", Arc::new(()), reach_car).unwrap();
    let mut cont = raw_frame.continuation().unwrap();
    cont.source_history.spans[0].rows.start = 0;
    let source = cont.source_history.generation_at(5).unwrap();
    cont.computed[0].since = 2;
    cont.computed[0].checkpoint = Some(Checkpoint::with_raw(
        volas_core::CheckpointBinding {
            key: "ema_pad".into(), options: Default::default(), source,
            history_start: 2, covered: 2..6, phase: volas_core::CheckpointPhase::Closed,
        },
        vec![("close".into(), Column::f64(vec![1.0; 4]))],
    ).unwrap());
    cont.computed[1].since = 0;
    cont.computed[1].checkpoint = Some(Checkpoint::with_raw(
        volas_core::CheckpointBinding {
            key: "ema_exact".into(), options: Default::default(), source,
            history_start: 0, covered: 0..6, phase: volas_core::CheckpointPhase::Closed,
        },
        vec![("tag".into(), Column::str(vec!["p".into(); 6]))],
    ).unwrap());
    let mut restored = DataFrame::new(
        raw_frame.names().to_vec(),
        raw_frame.columns().to_vec(),
        None,
    )
    .unwrap()
    .with_continuation(cont, |_| Ok((Arc::new(()), reach_car)), |_, _| true)
    .unwrap();

    // Advance by 2 rows with a state checkpoint at row 7 (so resume=6 reaches back to row 2,
    // reading 2 own rows [6..8] + 4 raw_older rows [2..6]: padded for close, exact for tag, None for extra).
    restored
        .compact_tail_with_checkpoints(
            6,
            &NoReplay,
            vec![
                ("ema_pad".into(), CompactionCheckpoint::Set(Ok(Checkpoint::with_state(binding(&restored, "ema_pad", 2, 7), vec![1.0].try_into().unwrap()).unwrap()))),
                ("ema_exact".into(), CompactionCheckpoint::Set(Ok(Checkpoint::with_state(binding(&restored, "ema_exact", 0, 7), vec![1.0].try_into().unwrap()).unwrap()))),
            ],
        )
        .unwrap();
    assert_eq!((restored.origin(), restored.height(), restored.lead_rows()), (8, 6, 6));
}
