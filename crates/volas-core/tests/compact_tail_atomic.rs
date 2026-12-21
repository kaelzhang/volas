//! Fallible spare-capacity and slice allocation failure tests for `RowGroups`, `Buffer`,
//! `Column`, `Validity`, `Index`, and `DataFrame::slice_rows_in_budget`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::{
    host_memory, Buffer, Column, CombineOp, DataFrame, Index, IndexKind, RowGroups, SliceMode,
    StrBuffer, Tz, Validity, VolasError,
};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static REMAINING: Cell<usize> = const { Cell::new(0) };
    static MIN_SIZE: Cell<usize> = const { Cell::new(0) };
    static FIRED: Cell<bool> = const { Cell::new(false) };
}

struct FaultAlloc;

fn should_fail(size: usize) -> bool {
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

#[test]
fn fold_reduce_with_spare_distinguishes_arithmetic_from_allocation_failure() {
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
            matches!(err, Err((0, VolasError::Overflow(_)))),
            "expected Overflow on spare size overflow for {col:?} / {op:?}, got {err:?}"
        );
    }

    // Physical-memory refusal and allocator fault on finite and non-finite float endpoints.
    assert!(!f64_col.has_nonfinite());
    assert_eq!(rg.reduce_with_spare(&f64_col, CombineOp::Keep, 4, 0).unwrap().as_f64().unwrap(), &[1.0]);
    assert!(matches!(
        rg.reduce_with_spare(&f64_col, CombineOp::Keep, over_host, 0),
        Err((0, VolasError::Memory(m))) if m.message.contains("physical memory")
    ));
    let nan_f64 = Column::f64(vec![f64::NAN]);
    assert!(matches!(
        rg.reduce_with_spare(&nan_f64, CombineOp::Keep, over_host, 0),
        Err((0, VolasError::Memory(m))) if m.message.contains("physical memory")
    ));
    let (res, fired) = fail_alloc(32, 0, || rg.reduce_with_spare(&f64_col, CombineOp::Sum, 8, 0));
    assert!(fired);
    assert!(matches!(res, Err((0, VolasError::Memory(_)))));
}

#[test]
fn slice_index_and_column_alloc_failures_return_memory_error_atomically() {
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
        let (res, fired) = fail_alloc(1024, 0, || col.slice_in_budget(0, col.len(), &mut volas_core::MemoryBudget::tracked()));
        assert!(fired && matches!(res, Err(VolasError::Memory(_))), "col={col:?} res={res:?}");
    }
    // Validity::try_slice and try_take_indices fail cleanly on bitmap word allocation NULL.
    let big_valid = Validity::from_valid_iter(8192, (0..8192).map(|i| i != 0)).unwrap();
    let col_null_bool = Column::bool_with(vec![true; 8192], big_valid).unwrap();
    let (res, fired) = fail_alloc(1024, 1, || col_null_bool.slice_in_budget(0, 8192, &mut volas_core::MemoryBudget::tracked()));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));
    let idx_all: Vec<usize> = (0..8192).collect();
    let (res, fired) = fail_alloc(1024, 0, || col_null_bool.take(&idx_all));
    assert!(fired && matches!(res, Err(VolasError::Memory(_))));

    // Index slicing fails cleanly on Int64, Datetime, and Str indexes during slice_rows.
    let int_idx = Index::new(None, IndexKind::Int64((0..256).collect::<Vec<i64>>().into())).unwrap();
    let dt_idx = Index::new(None, IndexKind::Datetime((0..256).collect::<Vec<i64>>().into(), Tz::Utc)).unwrap();
    let str_idx = Index::new(
        None,
        IndexKind::Str(StrBuffer::from_vec((0..256).map(|i| format!("{i:04}{}", "k".repeat(12))).collect())),
    )
    .unwrap();
    for idx in [int_idx, dt_idx, str_idx] {
        let (res, fired) = fail_alloc(1024, 0, || idx.try_slice_in_budget(128, 256, &mut volas_core::MemoryBudget::tracked()));
        assert!(fired && matches!(res, Err(VolasError::Memory(_))));
        let df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; 256])], Some(idx)).unwrap();
        let (res, fired) = fail_alloc(1024, 0, || df.slice_rows_in_budget(128, 256, SliceMode::LiveAppend, &mut volas_core::MemoryBudget::tracked()));
        assert!(fired && matches!(res, Err(VolasError::Memory(_))));
        assert_eq!(df.height(), 256);
    }
}
