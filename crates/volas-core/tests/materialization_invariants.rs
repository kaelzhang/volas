//! Materialization refusal, ownership lifetimes, and retry at module boundaries.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::materialization::{
    AllocLayout, ArcLayout, BufferLayout, MemoryBudget, VecLayout,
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
    let h = volas_core::BudgetLedgerHandle::with_cap(64);
    let mut budget = h.open_budget();
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("values");
        let mut values = sink.vec(2).unwrap();
        values
            .try_extend_from_slice(&[17u64, 29], &mut sink)
            .unwrap();
        let scratch = sink.vec::<u8>(17).unwrap();
        assert!(matches!(
            values.try_reserve_exact(2, &mut sink),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(values.as_slice(), [17, 29]);
        assert_eq!(h.committed(), 33);
        drop(scratch);

        values.try_reserve_exact(2, &mut sink).unwrap();
        assert_eq!(h.committed(), 32);
        assert_eq!(values.as_slice(), [17, 29]);
        let (storage, owner) = values.into_parts();
        assert_eq!(owner.bytes(), 32);
        assert_eq!(h.committed(), 32);
        let ((), physical_release, _) = measure(|| drop(storage));
        assert_eq!(physical_release, -32);
        drop(owner);
        assert_eq!(h.committed(), 0);
        drop(sink);
    }
    scope.commit();
}

#[test]
fn funded_reservation_and_scope_settlement_do_not_allocate_on_the_hot_path() {
    let h = volas_core::BudgetLedgerHandle::with_cap(128);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("scratch");
        drop(sink.reserve(1, 128).unwrap());
        drop(sink);
        scope.commit();
    }
    let ((), delta, calls) = measure(|| {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("scratch");
            let scratch = sink.reserve(1, 128).unwrap();
            assert_eq!(h.committed(), 128);
            drop(scratch);
        }
        scope.commit();
    });
    assert_eq!((delta, calls), (0, 0));
    assert_eq!(h.committed(), 0);
}

#[test]
fn cold_and_promoted_state_charges_release_with_the_last_view() {
    let h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = h.open_budget();
    let expected = ArcLayout::<u64>::new().exact_bytes().unwrap();
    let scratch_bytes = VecLayout::<u64>::new(3).exact_bytes().unwrap();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("cold arc");
            let (cold, cold_bytes, calls) = measure(|| sink.arc(17u64).unwrap());
            assert_eq!(calls, 1);
            assert_eq!(cold_bytes as u128, expected);
            assert_eq!(h.committed(), expected);
            let old_view = cold.clone();
            let scratch = sink.vec::<u64>(3).unwrap();
            assert_eq!(h.committed(), expected + scratch_bytes);
            drop(cold);
            assert_eq!(*old_view, 17);
            assert_eq!(h.committed(), expected + scratch_bytes);
            let ((), released, _) = measure(|| drop(old_view));
            assert_eq!(released, -cold_bytes);
            assert_eq!(h.committed(), scratch_bytes);
            drop(scratch);
            assert_eq!(h.committed(), 0);
        }
        scope.commit();
    }

    let short_h = volas_core::BudgetLedgerHandle::with_cap(expected as u64 - 1);
    let mut short = short_h.open_budget();
    {
        let mut scope = short.scope();
        {
            let mut sink = scope.sink("cold arc");
            assert!(matches!(sink.arc(17u64), Err(VolasError::Memory(_))));
        }
        scope.commit();
    }
    assert_eq!(short_h.committed(), 0);
}

#[test]
fn eager_capacity_has_no_64_budget_slab_cliff() {
    // AR3-05 regression: creating >64 live MemoryBudgets must show identical
    // allocation counts for every budget (no 64-slot static slab cliff).
    let expected_arc = ArcLayout::<u64>::new().exact_bytes().unwrap();
    let mut budgets = Vec::with_capacity(80);
    let mut first_calls = None;
    for _ in 0..80 {
        let (budget, _delta, calls) = measure(|| MemoryBudget::with_cap(4096));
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
    for budget in &mut budgets {
        let handle = budget.ledger();
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("arc");
            let (arc, delta, calls) = measure(|| sink.arc(7u64).unwrap());
            assert_eq!(calls, 1);
            assert_eq!(delta as u128, expected_arc);
            drop(arc);
        }
        scope.commit();
        assert_eq!(handle.committed(), 0);
    }
}

#[test]
fn releasing_a_shared_vector_refunds_its_spare_and_retains_values_on_unwrap() {
    let h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = h.open_budget();
    let payload = VecLayout::<u64>::new(7).exact_bytes().unwrap();
    let total_buf = BufferLayout::<u64>::new(7).exact_bytes().unwrap();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("buffer values");
            let mut values = sink.vec::<u64>(7).unwrap();
            values
                .try_extend_from_slice(&[23u64, 29], &mut sink)
                .unwrap();
            let (buf, header, _) = measure(|| Buffer::from_admitted(values, &mut sink).unwrap());
            assert_eq!(h.committed(), total_buf);
            assert_eq!(header as u128, total_buf - payload);
            let view = buf.clone();
            assert_eq!(view.as_slice(), [23, 29]);
            drop(view);
            let (unwrapped, released_header, _) =
                measure(|| buf.into_admitted_vec(&mut sink).unwrap());
            assert_eq!(released_header, -header);
            assert_eq!(unwrapped.as_slice(), [23, 29]);
            assert_eq!(h.committed(), payload);
            let ((), released_payload, _) = measure(|| drop(unwrapped));
            assert_eq!(released_payload, -(payload as isize));
            assert_eq!(h.committed(), 0);
        }
        scope.commit();
    }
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
    let mut budget = volas_core::MemoryBudget::tracked();
    let slice = column.slice_in_budget(63, 67, &mut budget).unwrap();
    let snapshot = column.clone();
    column
        .scatter_in_budget(&[0, 129], &Column::f64(vec![9.0, f64::NAN]), &mut budget)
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
    column.append_in_budget(&Column::f64(vec![12.0]), &mut budget).unwrap();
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
        let sum = col.reduce(
            volas_core::Reduction::Sum,
            None,
            Default::default(),
            &mut MemoryBudget::tracked(),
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
    let short_h = volas_core::BudgetLedgerHandle::with_cap(64 * 1024);
    let mut short = short_h.open_budget();
    let (result, fired) = refuse_large(64 * 1024, || original.astype_in_budget(target, &mut short));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(!fired);
    assert_eq!(short_h.committed(), 0);
    assert_eq!(original.as_f64().unwrap(), vec![1e308; 1024]);
    let result = original
        .astype_in_budget(target, &mut MemoryBudget::tracked())
        .unwrap();
    let formatted = 1e308_f64.to_string();
    assert_eq!(result.str_at(0), Some(formatted.as_str()));

    let frame = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![original.clone(), original],
        None,
    )
    .unwrap();
    let short_h = volas_core::BudgetLedgerHandle::with_cap(512 * 1024);
    let mut short = short_h.open_budget();
    let casts = [(0, target), (1, target)];
    assert!(matches!(
        frame.cast_columns(&casts, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short_h.committed(), 0);
    assert!(frame
        .columns()
        .iter()
        .all(|column| column.dtype() == DType::F64));
    let result = frame
        .cast_columns(&casts, &mut MemoryBudget::tracked())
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
    let budget_h = volas_core::BudgetLedgerHandle::with_cap(32);
    let mut budget = budget_h.open_budget();
    assert!(matches!(
        column.interpolate(&mut budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget_h.committed(), 0);
    assert_eq!(column.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    let out = column.interpolate(&mut MemoryBudget::tracked()).unwrap();
    assert_eq!(out.get_f64(0).to_bits(), f64::MAX.to_bits());
    assert_eq!(out.get_f64(2).to_bits(), 1);
    assert!(out.is_valid(1));
    let frame = DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    assert!(matches!(
        frame.interpolate_in_budget(&mut budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget_h.committed(), 0);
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
        let short_h = volas_core::BudgetLedgerHandle::with_cap(65_536);
        let mut short = short_h.open_budget();
        assert!(matches!(
            target.append_in_window(&incoming, 0, 1, &mut short),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(short_h.committed(), 0);
        assert!(target.equals(&view));
        target
            .append_in_window(&incoming, 0, 1, &mut MemoryBudget::tracked())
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
    let short_h = volas_core::BudgetLedgerHandle::with_cap(64);
    let mut short = short_h.open_budget();
    assert!(matches!(
        target.stage_cell_writes(&writes, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short_h.committed(), 0);
    let budget_h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    drop(target.stage_cell_writes(&writes, &mut budget).unwrap());
    assert!(target.equals(&view));
    assert_eq!(budget_h.committed(), 0);
    target
        .stage_cell_writes(&writes, &mut budget)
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
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(1024);
    let mut tight = tight_h.open_budget();
    assert!(matches!(
        col.group_records_in_budget(&mut tight),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        col.argsort_in_budget(volas_core::SortOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_h.committed(), 0);

    let mut ample = MemoryBudget::with_cap(4096);
    let mut ample_scope = ample.scope();
    let mut ample_sink = ample_scope.sink("labels");
    let mut labels = ample_sink
        .hash_set::<i64, volas_core::SeededHashBuilder>(3)
        .unwrap();
    for key in [10, 20, 30] {
        labels.try_insert(key, &mut ample_sink).unwrap();
    }
    let mut tight = MemoryBudget::with_cap(1);
    {
        let mut tight_scope = tight.scope();
        {
            let mut tight_sink = tight_scope.sink("labels");
            assert!(matches!(
                labels.try_insert(40, &mut tight_sink),
                Err(VolasError::Memory(_))
            ));
        }
        tight_scope.commit();
    }
    assert_eq!(labels.len(), 3);
    assert!([10, 20, 30].iter().all(|key| labels.contains(key)));
    assert!(!labels.contains(&40));
    for key in [40, 50, 60] {
        labels.try_insert(key, &mut ample_sink).unwrap();
    }
    assert_eq!(labels.len(), 6);
    drop(ample_sink);
    ample_scope.commit();
}

#[test]
fn counting_allocator_single_backend_only() {
    use std::fs;
    use std::path::Path;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let test_support = fs::read_to_string(manifest_dir.join("src/materialization/test_support.rs"))
        .expect("read test_support.rs");
    let alloc_fixture = fs::read_to_string(manifest_dir.join("tests/support/allocation.rs"))
        .expect("read tests/support/allocation.rs");

    for (name, src) in [
        ("src/materialization/test_support.rs", &test_support),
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
        manifest_dir.join("src/materialization/test_support.rs"),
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
