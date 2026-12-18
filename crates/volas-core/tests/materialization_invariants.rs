//! Materialization refusal, ownership lifetimes, and retry at module boundaries.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::materialization::{arc_bytes, buffer_bytes, vec_bytes, MemoryBudget};
use volas_core::{
    Buffer, CastTarget, CellWrite, Column, DType, DataFrame, Index, IndexKind, Label, Scalar,
    Validity, VolasError,
};

thread_local! {
    static HEAP: Cell<Option<(isize, usize)>> = const { Cell::new(None) };
    static REFUSE_AT_LEAST: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct TrackingAllocator;

fn track(delta: isize, allocated: bool) {
    let _ = HEAP.try_with(|heap| {
        if let Some((previous, calls)) = heap.get() {
            heap.set(Some((previous + delta, calls + usize::from(allocated))));
        }
    });
}

fn refuse(size: usize) -> bool {
    REFUSE_AT_LEAST.try_with(|min| {
        if size < min.get() {
            return false;
        }
        min.set(usize::MAX);
        true
    }).unwrap_or(false)
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            return std::ptr::null_mut();
        }
        let data = unsafe { System.alloc(layout) };
        if !data.is_null() {
            track(layout.size() as isize, true);
        }
        data
    }

    unsafe fn realloc(&self, data: *mut u8, old: Layout, size: usize) -> *mut u8 {
        if refuse(size) {
            return std::ptr::null_mut();
        }
        let result = unsafe { System.realloc(data, old, size) };
        if !result.is_null() {
            track(size as isize - old.size() as isize, true);
        }
        result
    }

    unsafe fn dealloc(&self, data: *mut u8, layout: Layout) {
        track(-(layout.size() as isize), false);
        unsafe { System.dealloc(data, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

struct StopTracking;

impl Drop for StopTracking {
    fn drop(&mut self) {
        HEAP.with(|bytes| bytes.set(None));
        REFUSE_AT_LEAST.with(|minimum| minimum.set(usize::MAX));
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, isize, usize) {
    let _reset = StopTracking;
    HEAP.with(|heap| heap.set(Some((0, 0))));
    let result = work();
    let (delta, calls) = HEAP.with(Cell::get).unwrap();
    (result, delta, calls)
}

fn refuse_large<T>(minimum: usize, work: impl FnOnce() -> T) -> (T, bool) {
    let _reset = StopTracking;
    REFUSE_AT_LEAST.with(|current| current.set(minimum));
    let result = work();
    (result, REFUSE_AT_LEAST.with(Cell::get) == usize::MAX)
}

#[test]
fn refused_growth_preserves_values_and_actual_peak_succeeds_after_scratch_drops() {
    let mut budget = MemoryBudget::with_cap(Some(64));
    let scope = budget.scope();
    let workspace = scope.workspace("values");
    let mut values = workspace.vec(2).unwrap();
    values.try_extend_from_slice(&[17u64, 29], &workspace).unwrap();
    let scratch = workspace.vec::<u8>(17).unwrap();
    assert!(matches!(values.try_reserve_exact(2, &workspace), Err(VolasError::Memory(_))));
    assert_eq!(values.as_slice(), [17, 29]);
    assert_eq!(scope.committed(), 33);
    drop(scratch);

    values.try_reserve_exact(2, &workspace).unwrap();
    assert_eq!(scope.committed(), 32);
    assert_eq!(values.as_slice(), [17, 29]);
    let (storage, owner) = values.into_parts();
    assert_eq!(owner.bytes(), 32);
    assert_eq!(scope.committed(), 32);
    let ((), physical_release, _) = measure(|| drop(storage));
    assert_eq!(physical_release, -32);
    drop(owner);
    assert_eq!(scope.committed(), 0);
}

#[test]
fn funded_reservation_and_scope_settlement_do_not_allocate_on_the_hot_path() {
    let mut budget = MemoryBudget::with_cap(Some(128));
    let workspace = budget.scope().workspace("scratch");
    drop(workspace.reserve(1, 128).unwrap());
    let ((), delta, calls) = measure(|| {
        let scope = budget.scope();
        let scratch = workspace.reserve(1, 128).unwrap();
        assert_eq!(scope.committed(), 128);
        drop(scratch);
        scope.commit();
    });
    assert_eq!((delta, calls), (0, 0));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cold_and_promoted_state_charges_release_with_the_last_view() {
    let budget = MemoryBudget::host_default();
    let ws = budget.workspace("cold arc");
    let expected = arc_bytes::<u64>();
    let (cold, cold_bytes, calls) = measure(|| ws.arc(17u64).unwrap());
    assert_eq!(calls, 1);
    assert_eq!(cold_bytes as u128, expected);
    assert_eq!(budget.committed(), expected);
    let old_view = cold.clone();
    let scratch = ws.vec::<u64>(3).unwrap();
    assert_eq!(budget.committed(), expected + vec_bytes::<u64>(3));
    drop(cold);
    assert_eq!(*old_view, 17);
    assert_eq!(budget.committed(), expected + vec_bytes::<u64>(3));
    let ((), released, _) = measure(|| drop(old_view));
    assert_eq!(released, -cold_bytes);
    assert_eq!(budget.committed(), vec_bytes::<u64>(3));
    drop(scratch);
    assert_eq!(budget.committed(), 0);

    let short = MemoryBudget::with_cap(Some(expected as u64 - 1));
    assert!(matches!(
        short.workspace("cold arc").arc(17u64),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);
}

#[test]
fn eager_capacity_has_no_64_budget_slab_cliff() {
    // AR3-05 regression: creating >64 live MemoryBudgets must show identical
    // allocation counts for every budget (no 64-slot static slab cliff).
    let mut budgets = Vec::with_capacity(80);
    let mut first_calls = None;
    for _ in 0..80 {
        let (budget, _delta, calls) = measure(|| MemoryBudget::with_cap(Some(4096)));
        assert!(calls >= 1);
        match first_calls {
            None => first_calls = Some(calls),
            Some(expected) => assert_eq!(
                calls, expected,
                "every MemoryBudget must allocate identically with no 64-slot cliff"
            ),
        }
        budgets.push(budget);
    }
    // Every budget's first AdmittedArc allocation does exactly 1 heap allocation.
    for budget in &budgets {
        let ws = budget.workspace("arc");
        let (arc, delta, calls) = measure(|| ws.arc(7u64).unwrap());
        assert_eq!(calls, 1);
        assert_eq!(delta as u128, arc_bytes::<u64>());
        drop(arc);
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn releasing_a_shared_vector_refunds_its_spare_and_retains_values_on_unwrap() {
    let budget = MemoryBudget::host_default();
    let ws = budget.workspace("buffer values");
    let mut values = ws.vec::<u64>(7).unwrap();
    values.try_extend_from_slice(&[23u64, 29], &ws).unwrap();
    let payload = vec_bytes::<u64>(7);
    let (buf, header, _) = measure(|| Buffer::from_admitted(values, &ws).unwrap());
    assert_eq!(budget.committed(), buffer_bytes::<u64>(7));
    assert_eq!(header as u128, Buffer::<u64>::VEC_OWNER_BYTES as u128);
    let view = buf.clone();
    assert_eq!(view.as_slice(), [23, 29]);
    drop(view);
    let (unwrapped, released_header, _) = measure(|| buf.into_admitted_vec(&ws).unwrap());
    assert_eq!(released_header, -header);
    assert_eq!(unwrapped.as_slice(), [23, 29]);
    assert_eq!(budget.committed(), payload);
    let ((), released_payload, _) = measure(|| drop(unwrapped));
    assert_eq!(released_payload, -(payload as isize));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn nullable_columns_preserve_invalid_cells_through_slices_and_copy_on_write() {
    for (rows, missing) in [(0, 0), (64, 0), (64, 3), (65, 65), (128, 64), (256, 3)] {
        let validity = Validity::from_valid_iter(rows, (0..rows).map(|row| row >= missing)).unwrap();
        let column = Column::f64_with(vec![7.0; rows], validity).unwrap();
        assert_eq!(column.null_count(), missing);
        assert_eq!(column.len(), rows);
        assert!((0..rows).all(|row| column.is_valid(row) == (row >= missing)));
    }
    let validity = Validity::from_valid_iter(130, (0..130).map(|row| row >= 65)).unwrap();
    let mut column = Column::f64_with(vec![7.0; 130], validity).unwrap();
    let slice = column.slice(63, 67).unwrap();
    let snapshot = column.clone();
    column.scatter(&[0, 129], &Column::f64(vec![9.0, f64::NAN])).unwrap();
    assert_eq!(slice.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    assert_eq!(slice.numeric_scalar_at(2).unwrap(), Scalar::F64(7.0));
    assert_eq!(column.numeric_scalar_at(0).unwrap(), Scalar::F64(9.0));
    assert!(column.is_valid(129));
    assert!(column.get_f64(129).is_nan());
    assert_eq!(snapshot.numeric_scalar_at(0).unwrap(), Scalar::NA(DType::F64));
    assert_eq!(snapshot.numeric_scalar_at(129).unwrap(), Scalar::F64(7.0));
    column.append(&Column::f64(vec![12.0])).unwrap();
    assert_eq!(column.numeric_scalar_at(130).unwrap(), Scalar::F64(12.0));
    assert_eq!(column.null_count(), 64);
}

#[test]
fn exact_column_sums_survive_output_refusal_and_retry() {
    let separated: Vec<_> = (0..17).map(|i| 2f64.powi(60 * i)).collect();
    let huge = 2f64.powi(1023);
    for (mut values, expected) in [(separated, 2f64.powi(960)), (vec![huge; 2], f64::INFINITY)] {
        values.resize(8192, 0.0);
        let col = Column::f64(values.clone());
        let sum = col.reduce(volas_core::Reduction::Sum, None, Default::default(), &mut MemoryBudget::host_default());
        assert_eq!(sum.unwrap(), Scalar::F64(expected));
        let (result, fired) = refuse_large(values.len() * size_of::<f64>(), || col.cumsum());
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(col.as_f64().unwrap(), values);
        assert_eq!(col.cumsum().unwrap().get_f64(values.len() - 1), expected);
    }
}

#[test]
fn string_gather_preserves_large_values_and_empty_strings() {
    let payload = "a".repeat(65_537);
    let original = Column::str(vec![payload.clone(), String::new()]);
    let selected = original.take(&[1, 0, 1]).unwrap();
    assert_eq!(selected.str_at(0), Some(""));
    assert_eq!(selected.str_at(1), Some(payload.as_str()));
    assert_eq!(selected.str_at(2), Some(""));
    let empty = Column::str(vec![String::new(); 1024]);
    let rows: Vec<_> = (0..1024).rev().collect();
    assert_eq!(empty.take(&rows).unwrap().len(), rows.len());
}

#[test]
fn a_text_cast_refuses_a_cap_below_its_formatted_payload_then_retries() {
    let original = Column::f64(vec![1e308; 1024]);
    let target = CastTarget::DType(DType::Utf8);
    let mut short = MemoryBudget::with_cap(Some(64 * 1024));
    let (result, fired) = refuse_large(64 * 1024, || original.astype_in_budget(target, &mut short));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(!fired);
    assert_eq!(short.committed(), 0);
    assert_eq!(original.as_f64().unwrap(), vec![1e308; 1024]);
    let result = original.astype_in_budget(target, &mut MemoryBudget::host_default()).unwrap();
    let formatted = 1e308_f64.to_string();
    assert_eq!(result.str_at(0), Some(formatted.as_str()));

    let frame = DataFrame::new(
        vec!["x".into(), "y".into()], vec![original.clone(), original], None,
    ).unwrap();
    let mut short = MemoryBudget::with_cap(Some(512 * 1024));
    let casts = [(0, target), (1, target)];
    assert!(matches!(frame.cast_columns(&casts, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    assert!(frame.columns().iter().all(|column| column.dtype() == DType::F64));
    let result = frame.cast_columns(&casts, &mut MemoryBudget::host_default()).unwrap();
    assert!(result.columns().iter().all(|column| column.str_at(0) == Some(formatted.as_str())));
}

#[test]
fn a_gather_allocator_refusal_leaves_source_available_for_retry() {
    let original = Column::f64(vec![1.0; 16]);
    let positions = vec![0usize; 16_384];
    let (result, fired) = refuse_large(65_536, || original.take(&positions));
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(original.as_f64().unwrap(), [1.0; 16]);
    let retry = original.take(&positions).unwrap();
    assert_eq!(retry.len(), positions.len());
    assert!(retry.as_f64().unwrap().iter().all(|&value| value == 1.0));
}

#[test]
fn interpolation_recovery_refusal_preserves_na_and_valid_floats() {
    let column = Column::f64_with(
        vec![f64::MAX, 0.0, f64::from_bits(1)],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    ).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(32));
    assert!(matches!(column.interpolate(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(column.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    let out = column.interpolate(&mut MemoryBudget::host_default()).unwrap();
    assert_eq!(out.get_f64(0).to_bits(), f64::MAX.to_bits());
    assert_eq!(out.get_f64(2).to_bits(), 1);
    assert!(out.is_valid(1));
    let frame = DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    assert!(matches!(frame.interpolate_in_budget(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(frame.columns()[0].numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
}

#[test]
fn a_refused_frame_append_preserves_columns_labels_and_views() {
    for with_labels in [false, true] {
        let index = |start: i64, len: usize| with_labels.then(|| {
            Index::new(None, IndexKind::Int64((start..start + len as i64).collect::<Vec<_>>().into())).unwrap()
        });
        let mut target = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![2.0])],
            index(0, 1),
        ).unwrap();
        let incoming = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![3.0; 8192]), Column::f64(vec![4.0; 8192])],
            index(1, 8192),
        ).unwrap();
        let view = target.clone();
        let mut short = MemoryBudget::with_cap(Some(65_536));
        assert!(matches!(target.append_in_window(&incoming, 0, 1, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.committed(), 0);
        assert!(target.equals(&view));
        target.append_in_window(&incoming, 0, 1, &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(target.height(), 8193);
        assert_eq!(target.column("a").unwrap().get_f64(8192), 3.0);
        assert_eq!(target.column("b").unwrap().get_f64(8192), 4.0);
        assert_eq!(view.height(), 1);
        if with_labels {
            assert_eq!(target.index().label_at(8192), Label::I64(8192));
            assert_eq!(view.index().label_at(0), Label::I64(0));
        }
    }
}

#[test]
fn refused_and_abandoned_text_writes_preserve_the_frame_and_its_views() {
    let mut target = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::str(vec!["x".into()]), Column::str(vec!["y".into()])],
        None,
    ).unwrap();
    let view = target.clone();
    let writes = [
        CellWrite { col: 0, rows: vec![0], values: Column::str(vec!["a".repeat(65_536)]) },
        CellWrite { col: 1, rows: vec![0], values: Column::str(vec!["b".repeat(65_536)]) },
    ];
    let mut short = MemoryBudget::with_cap(Some(64));
    assert!(matches!(target.stage_cell_writes(&writes, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let mut budget = MemoryBudget::host_default();
    drop(target.stage_cell_writes(&writes, &mut budget).unwrap());
    assert!(target.equals(&view));
    assert_eq!(budget.committed(), 0);
    target.stage_cell_writes(&writes, &mut budget).unwrap().land();
    assert_eq!(target.column("a").unwrap().str_at(0).unwrap().len(), 65_536);
    assert_eq!(target.column("b").unwrap().str_at(0).unwrap().len(), 65_536);
    assert_eq!(view.column("a").unwrap().str_at(0), Some("x"));
    assert_eq!(view.column("b").unwrap().str_at(0), Some("y"));
}

#[test]
fn progressive_hash_and_order_refusal_leave_inputs_available() {
    let col = Column::i32((0..2048).collect());
    let mut tight = MemoryBudget::with_cap(Some(1024));
    assert!(matches!(col.group_records_in_budget(&tight), Err(VolasError::Memory(_))));
    assert!(matches!(col.argsort_in_budget(volas_core::SortOptions::default(), &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);

    let ample = MemoryBudget::with_cap(Some(4096));
    let ample_ws = ample.workspace("labels");
    let mut labels = ample_ws.hash_set::<i64>(3).unwrap();
    for key in [10, 20, 30] {
        labels.try_insert(key, &ample_ws).unwrap();
    }
    let tight = MemoryBudget::with_cap(Some(1));
    let tight_ws = tight.workspace("labels");
    assert!(matches!(
        labels.try_insert(40, &tight_ws),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(labels.len(), 3);
    assert!([10, 20, 30].iter().all(|key| labels.contains(key)));
    assert!(!labels.contains(&40));
    for key in [40, 50, 60] {
        labels.try_insert(key, &ample_ws).unwrap();
    }
    assert_eq!(labels.len(), 6);
}
