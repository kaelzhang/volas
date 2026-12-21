//! Materialization refusal, ownership lifetimes, and retry at module boundaries.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::budget::{
    try_alloc_exact_vec, try_grow_exact_vec, MemoryBudget, ReservationHashSet, TrackedHandle,
};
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
    REFUSE_AT_LEAST
        .try_with(|min| {
            if size < min.get() {
                return false;
            }
            min.set(usize::MAX);
            true
        })
        .unwrap_or(false)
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
    let budget = MemoryBudget::with_cap_and_quantum(64, 1);
    let mut res = budget.try_reserve(0, "values").unwrap();
    let mut values = try_alloc_exact_vec::<u64>(2, &mut res, "values").unwrap();
    values.extend_from_slice(&[17u64, 29]);
    let scratch = try_alloc_exact_vec::<u8>(17, &mut res, "scratch").unwrap();
    assert!(matches!(
        try_grow_exact_vec(&mut values, 4, &mut res, "values"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(values.as_slice(), [17, 29]);
    assert_eq!(budget.report().reserved_bytes, 33);
    assert!(budget.report().refusal_count >= 1);
    drop(scratch);
    res.shrink(17);

    try_grow_exact_vec(&mut values, 4, &mut res, "values").unwrap();
    assert_eq!(budget.report().reserved_bytes, 32);
    assert_eq!(values.as_slice(), [17, 29]);
    let hold = res.into_hold().unwrap();
    assert_eq!(hold.held_bytes(), 32);
    assert_eq!(budget.report().reserved_bytes, 32);
    let ((), physical_release, _) = measure(|| drop(values));
    assert_eq!(physical_release, -32);
    drop(hold);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn funded_reservation_and_scope_settlement_do_not_allocate_on_the_hot_path() {
    let budget = MemoryBudget::with_cap_and_quantum(128, 1);
    drop(budget.try_reserve(128, "scratch").unwrap());
    let ((), delta, calls) = measure(|| {
        let scratch = budget.try_reserve(128, "scratch").unwrap();
        assert_eq!(budget.report().reserved_bytes, 128);
        drop(scratch);
    });
    assert_eq!((delta, calls), (0, 0));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn cold_and_promoted_state_charges_release_with_the_last_view() {
    // weaken-guard: allow AR7-19 M20 excludes control-block header from ledger debit; exact payload held until last view
    let budget = MemoryBudget::tracked_with_quantum(1);
    let expected = std::mem::size_of::<u64>() as u64;
    let scratch_bytes = (3 * std::mem::size_of::<u64>()) as u64;
    let res = budget.try_reserve(u128::from(expected), "cold handle").unwrap();
    let (cold, cold_bytes, calls) =
        measure(|| TrackedHandle::try_new(17u64, res, expected, "cold handle").unwrap());
    assert_eq!(calls, 1);
    assert!(cold_bytes > 0);
    assert_eq!(budget.report().reserved_bytes, expected);
    let old_view = cold.clone();
    let mut scratch_res = budget.try_reserve(0, "scratch").unwrap();
    let scratch = try_alloc_exact_vec::<u64>(3, &mut scratch_res, "scratch").unwrap();
    assert_eq!(budget.report().reserved_bytes, expected + scratch_bytes);
    drop(cold);
    assert_eq!(*old_view, 17);
    assert_eq!(budget.report().reserved_bytes, expected + scratch_bytes);
    let ((), released, _) = measure(|| drop(old_view));
    assert_eq!(released, -cold_bytes);
    assert_eq!(budget.report().reserved_bytes, scratch_bytes);
    drop(scratch);
    drop(scratch_res);
    assert_eq!(budget.report().reserved_bytes, 0);

    let short = MemoryBudget::with_cap_and_quantum(expected - 1, 1);
    assert!(matches!(
        short.try_reserve(u128::from(expected), "cold handle"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
}

#[test]
fn eager_capacity_has_no_64_budget_slab_cliff() {
    // AR3-05 regression: creating >64 live MemoryBudgets must show identical
    // allocation counts for every budget (no 64-slot static slab cliff).
    let mut budgets = Vec::with_capacity(80);
    let mut first_calls = None;
    for _ in 0..80 {
        let (budget, _delta, calls) = measure(|| MemoryBudget::with_cap_and_quantum(4096, 1));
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
    // Every budget's first TrackedHandle allocation does exactly 1 heap allocation.
    let mut first_handle_delta = None;
    for budget in &budgets {
        let res = budget.try_reserve(8, "handle").unwrap();
        let (handle, delta, calls) =
            measure(|| TrackedHandle::try_new(7u64, res, 8, "handle").unwrap());
        assert_eq!(calls, 1);
        match first_handle_delta {
            None => first_handle_delta = Some(delta),
            Some(expected) => assert_eq!(delta, expected),
        }
        assert_eq!(budget.report().reserved_bytes, 8);
        drop(handle);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn releasing_a_shared_vector_refunds_its_spare_and_retains_values_on_unwrap() {
    // weaken-guard: allow AR7-19 M20 excludes buffer header from ledger debit; physical header release still verified
    let budget = MemoryBudget::tracked_with_quantum(1);
    let payload = (7 * std::mem::size_of::<u64>()) as u64;
    let mut res = budget.try_reserve(0, "buffer values").unwrap();
    let mut values = try_alloc_exact_vec::<u64>(7, &mut res, "buffer values").unwrap();
    values.extend_from_slice(&[23u64, 29]);
    let carved = res.carve_retained(payload, "buffer values").unwrap();
    let (buf, header, _) = measure(|| Buffer::try_from_vec_with_reservation(values, carved).unwrap());
    assert_eq!(budget.report().reserved_bytes, payload);
    assert!(header > 0);
    let view = buf.clone();
    assert_eq!(view.as_slice(), [23, 29]);
    drop(view);
    let ((unwrapped, hold), released_header, _) =
        measure(|| buf.try_into_vec_funded(&mut res, "buffer values").unwrap());
    assert_eq!(released_header, -header);
    assert_eq!(unwrapped.as_slice(), [23, 29]);
    assert_eq!(budget.report().reserved_bytes, payload);
    let ((), released_payload, _) = measure(|| drop(unwrapped));
    assert_eq!(released_payload, -(payload as isize));
    drop(hold);
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn nullable_columns_preserve_invalid_cells_through_slices_and_copy_on_write() {
    for (rows, missing) in [(0, 0), (64, 0), (64, 3), (65, 65), (128, 64), (256, 3)] {
        let validity =
            Validity::from_valid_iter(rows, (0..rows).map(|row| row >= missing)).unwrap();
        let column = Column::f64_with(vec![7.0; rows], validity).unwrap();
        assert_eq!(column.null_count(), missing);
        assert_eq!(column.len(), rows);
        assert!((0..rows).all(|row| column.is_valid(row) == (row >= missing)));
    }
    let validity = Validity::from_valid_iter(130, (0..130).map(|row| row >= 65)).unwrap();
    let mut column = Column::f64_with(vec![7.0; 130], validity).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    let slice = column.slice_in_ar7_budget(63, 67, &budget).unwrap();
    let snapshot = column.clone();
    column
        .scatter_funded(&[0, 129], &Column::f64(vec![9.0, f64::NAN]), &budget)
        .unwrap();
    assert_eq!(slice.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    assert_eq!(slice.numeric_scalar_at(2).unwrap(), Scalar::F64(7.0));
    assert_eq!(column.numeric_scalar_at(0).unwrap(), Scalar::F64(9.0));
    assert!(column.is_valid(129));
    assert!(column.get_f64(129).is_nan());
    assert_eq!(
        snapshot.numeric_scalar_at(0).unwrap(),
        Scalar::NA(DType::F64)
    );
    assert_eq!(snapshot.numeric_scalar_at(129).unwrap(), Scalar::F64(7.0));
    column.append_funded(&Column::f64(vec![12.0]), &budget).unwrap();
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
        let sum = col.reduce_funded(
            volas_core::Reduction::Sum,
            Default::default(),
            &MemoryBudget::tracked(),
        );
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
    let short = MemoryBudget::with_cap_and_quantum(64 * 1024, 1);
    let (result, fired) = refuse_large(64 * 1024, || original.astype_funded(target, &short));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(!fired);
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
    assert_eq!(original.as_f64().unwrap(), vec![1e308; 1024]);
    let result = original
        .astype_funded(target, &MemoryBudget::tracked())
        .unwrap();
    let formatted = 1e308_f64.to_string();
    assert_eq!(result.str_at(0), Some(formatted.as_str()));

    let frame = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![original.clone(), original],
        None,
    )
    .unwrap();
    let short = MemoryBudget::with_cap_and_quantum(512 * 1024, 1);
    let casts = [(0, target), (1, target)];
    assert!(matches!(
        frame.cast_columns_funded(&casts, &short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
    assert!(frame
        .columns()
        .iter()
        .all(|column| column.dtype() == DType::F64));
    let result = frame
        .cast_columns_funded(&casts, &MemoryBudget::tracked())
        .unwrap();
    assert!(result
        .columns()
        .iter()
        .all(|column| column.str_at(0) == Some(formatted.as_str())));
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
    )
    .unwrap();
    let budget = MemoryBudget::with_cap_and_quantum(32, 1);
    assert!(matches!(
        column.interpolate_funded_ar7(None, &budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
    assert_eq!(column.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    let out = column
        .interpolate_funded_ar7(None, &MemoryBudget::tracked())
        .unwrap();
    assert_eq!(out.get_f64(0).to_bits(), f64::MAX.to_bits());
    assert_eq!(out.get_f64(2).to_bits(), 1);
    assert!(out.is_valid(1));
    let frame = DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    assert!(matches!(
        frame.interpolate_funded(&budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(
        frame.columns()[0].numeric_scalar_at(1).unwrap(),
        Scalar::NA(DType::F64)
    );
}

#[test]
fn a_refused_frame_append_preserves_columns_labels_and_views() {
    for with_labels in [false, true] {
        let index = |start: i64, len: usize| {
            with_labels.then(|| {
                Index::new(
                    None,
                    IndexKind::Int64((start..start + len as i64).collect::<Vec<_>>().into()),
                )
                .unwrap()
            })
        };
        let mut target = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![2.0])],
            index(0, 1),
        )
        .unwrap();
        let incoming = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![3.0; 8192]), Column::f64(vec![4.0; 8192])],
            index(1, 8192),
        )
        .unwrap();
        let view = target.clone();
        let short = MemoryBudget::with_cap_and_quantum(65_536, 1);
        assert!(matches!(
            target.append_in_window_funded(&incoming, 0, 1, &short),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(short.report().reserved_bytes, 0);
        assert!(short.report().refusal_count >= 1);
        assert!(target.equals(&view));
        target
            .append_in_window_funded(&incoming, 0, 1, &MemoryBudget::tracked())
            .unwrap();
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
        vec![
            Column::str(vec!["x".into()]),
            Column::str(vec!["y".into()]),
        ],
        None,
    )
    .unwrap();
    let view = target.clone();
    let writes = [
        CellWrite {
            col: 0,
            rows: vec![0],
            values: Column::str(vec!["a".repeat(65_536)]),
        },
        CellWrite {
            col: 1,
            rows: vec![0],
            values: Column::str(vec!["b".repeat(65_536)]),
        },
    ];
    let short = MemoryBudget::with_cap_and_quantum(64, 1);
    assert!(matches!(
        target.stage_cell_writes_funded(&writes, &short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
    let budget = MemoryBudget::tracked_with_quantum(1);
    drop(target.stage_cell_writes_funded(&writes, &budget).unwrap());
    assert!(target.equals(&view));
    assert_eq!(budget.report().reserved_bytes, 0);
    target
        .stage_cell_writes_funded(&writes, &budget)
        .unwrap()
        .land();
    assert_eq!(target.column("a").unwrap().str_at(0).unwrap().len(), 65_536);
    assert_eq!(target.column("b").unwrap().str_at(0).unwrap().len(), 65_536);
    assert_eq!(view.column("a").unwrap().str_at(0), Some("x"));
    assert_eq!(view.column("b").unwrap().str_at(0), Some("y"));
}

#[test]
fn progressive_hash_and_order_refusal_leave_inputs_available() {
    let col = Column::i32((0..2048).collect());
    let tight = MemoryBudget::with_cap_and_quantum(1024, 1);
    assert!(matches!(
        col.unique_indices_funded(&tight),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        col.argsort_funded(volas_core::SortOptions::default(), &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 2);

    // Measure initial 3-entry ReservationHashSet table size, then cap tightly so rehash refuses
    // while preserving all existing entries.
    let probe = MemoryBudget::tracked_with_quantum(1);
    let probe_set = ReservationHashSet::<i64>::try_with_capacity(3, &probe, "labels").unwrap();
    let initial_bytes = probe_set.logical_bytes();
    drop(probe_set);
    assert_eq!(probe.report().reserved_bytes, 0);

    let capped = MemoryBudget::with_cap_and_quantum(initial_bytes, 1);
    let mut labels = ReservationHashSet::<i64>::try_with_capacity(3, &capped, "labels").unwrap();
    for key in [10, 20, 30] {
        labels.try_insert(key).unwrap();
    }
    assert!(matches!(
        labels.try_insert(40),
        Err(VolasError::Memory(_))
    ));
    assert!(capped.report().refusal_count >= 1);
    assert_eq!(labels.len(), 3);
    assert!([10, 20, 30].iter().all(|key| labels.contains(key)));
    assert!(!labels.contains(&40));
    drop(labels);
    assert_eq!(capped.report().reserved_bytes, 0);

    let ample = MemoryBudget::with_cap_and_quantum(4096, 1);
    let mut ample_labels =
        ReservationHashSet::<i64>::try_with_capacity(3, &ample, "labels").unwrap();
    for key in [10, 20, 30, 40, 50, 60] {
        ample_labels.try_insert(key).unwrap();
    }
    assert_eq!(ample_labels.len(), 6);
    drop(ample_labels);
    assert_eq!(ample.report().reserved_bytes, 0);
}

#[test]
fn counting_allocator_single_backend_only() {
    use std::fs;
    use std::path::Path;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let test_support = fs::read_to_string(manifest_dir.join("src/budget/test_support.rs"))
        .expect("read test_support.rs");
    let alloc_fixture = fs::read_to_string(manifest_dir.join("tests/support/allocation.rs"))
        .expect("read tests/support/allocation.rs");

    for (name, src) in [
        ("src/budget/test_support.rs", &test_support),
        ("tests/support/allocation.rs", &alloc_fixture),
    ] {
        for forbidden in ["AtomicPtr", "set_backend", "swap_backend", "dyn GlobalAlloc", "BACKEND"] {
            assert!(
                !src.contains(forbidden),
                "{name} must not introduce backend swapping ({forbidden})"
            );
        }
        for required in ["System.alloc(", "System.alloc_zeroed(", "System.realloc(", "System.dealloc("] {
            assert!(
                src.contains(required),
                "{name} must delegate directly to System ({required})"
            );
        }
        assert_eq!(
            src.matches("impl GlobalAlloc for ").count(),
            1,
            "{name} must define exactly one GlobalAlloc implementation"
        );
    }
    assert!(test_support.contains("pub struct CountingAllocator;"));
    assert!(test_support.contains("unsafe impl GlobalAlloc for CountingAllocator"));
    assert_eq!(
        alloc_fixture.matches("#[global_allocator]").count(),
        1,
        "tests/support/allocation.rs must install exactly one global allocator"
    );

    // Ensure no second fixture allocator is introduced in src/ or tests/support/.
    fn walk_rs(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                walk_rs(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk_rs(&manifest_dir.join("src"), &mut files);
    walk_rs(&manifest_dir.join("tests/support"), &mut files);
    let allowed = [
        manifest_dir.join("src/budget/test_support.rs"),
        manifest_dir.join("tests/support/allocation.rs"),
    ];
    for file in files {
        if allowed.contains(&file) {
            continue;
        }
        let src = fs::read_to_string(&file).expect("read source file");
        assert!(
            !src.contains("impl GlobalAlloc for "),
            "unexpected GlobalAlloc implementation in {}",
            file.display()
        );
    }
}
