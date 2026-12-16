//! Materialization accounting, resident capacity, and fallible allocation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use volas_core::{
    host_memory, Column, ColumnView, DType, DataFrame, Index, IndexKind, MaterializationPlan, MemoryBudget,
    Validity, VolasError,
};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static REMAINING: Cell<usize> = const { Cell::new(0) };
    static MIN_SIZE: Cell<usize> = const { Cell::new(0) };
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static NET_LIVE: Cell<isize> = const { Cell::new(0) };
}

struct TrackingAlloc;

fn on_alloc(size: usize) -> bool {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let (calls, bytes) = c.get();
            c.set((calls + 1, bytes + size));
        });
        let _ = LARGEST.try_with(|m| m.set(m.get().max(size)));
        let _ = NET_LIVE.try_with(|n| n.set(n.get() + size as isize));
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

fn on_dealloc(size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = NET_LIVE.try_with(|n| n.set(n.get() - size as isize));
    }
}

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if on_alloc(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if on_alloc(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if on_alloc(new_size) {
            return std::ptr::null_mut();
        }
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            on_dealloc(layout.size());
        }
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        on_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAlloc = TrackingAlloc;

struct Disarm;
impl Drop for Disarm {
    fn drop(&mut self) {
        ARMED.with(|a| a.set(false));
        COUNTING.with(|c| c.set(false));
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    let _guard = Disarm;
    ALLOCS.with(|c| c.set((0, 0)));
    LARGEST.with(|m| m.set(0));
    NET_LIVE.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let (calls, bytes) = ALLOCS.with(Cell::get);
    let largest = LARGEST.with(Cell::get);
    (out, calls, bytes, largest)
}

fn measure_resident_heap<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let _guard = Disarm;
    ALLOCS.with(|c| c.set((0, 0)));
    LARGEST.with(|m| m.set(0));
    NET_LIVE.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let resident = NET_LIVE.with(Cell::get).max(0) as u128;
    (out, resident)
}

#[test]
fn fixed_column_realization_prices_the_value_and_validity_owners() {
    use volas_core::{
        BufferKind, Lifetime, MaterializationPlan, MemoryBudget, SharingMode, ValiditySpec,
    };

    for (rows, missing) in [(0, 0), (64, 0), (64, 3), (65, 65), (256, 3)] {
        let validity = if missing == 0 {
            ValiditySpec::None
        } else {
            ValiditySpec::Bitmap { rows }
        };
        let kind = BufferKind::FixedColumn {
            dtype: DType::F64,
            rows,
            spare: 0,
            validity,
        };
        let owners = kind.vec_column_owner_bytes().unwrap();
        let plan = || {
            let (mut plan, slot) =
                MaterializationPlan::single("fixed column realization", rows, kind);
            let owner_slot = plan.push(
                BufferKind::Overhead { bytes: owners },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            (plan, slot, owner_slot)
        };
        let (too_small, _, _) = plan();
        let quoted = too_small.peak_bytes();
        let mut budget = MemoryBudget::with_cap(Some(quoted as u64 - 1));
        {
            let mut scope = budget.scope();
            assert!(matches!(
                too_small.admit(&mut scope),
                Err(VolasError::Memory(_))
            ));
        }
        assert_eq!(budget.committed(), 0);

        let (plan, slot, owner_slot) = plan();
        let mut budget = MemoryBudget::with_cap(Some(quoted as u64));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let (values, payload_allocs, payload_bytes, _) =
            measure_allocs(|| admitted.alloc_repeat(slot, 7.0, rows).unwrap());
        let (mask, mask_allocs, mask_bytes, _) = measure_allocs(|| {
            if missing == 0 {
                volas_core::Validity::dense()
            } else {
                admitted
                    .alloc_validity_from_iter(slot, rows, (0..rows).map(|row| row >= missing))
                    .unwrap()
            }
        });
        let (column, value_allocs, value_bytes, _) =
            measure_allocs(|| Column::f64_with(values, mask).unwrap());
        assert_eq!(column.null_count(), missing);
        assert_eq!(column.len(), rows);
        assert_eq!(payload_allocs, usize::from(rows != 0));
        assert_eq!(mask_allocs, if missing == 0 { 0 } else { 3 });
        assert_eq!(value_allocs, 1);
        let measured = (payload_bytes + mask_bytes + value_bytes) as u128;
        assert_eq!(quoted, measured, "{rows} rows, {missing} missing. Payload {payload_bytes}, validity {mask_bytes}, value owner {value_bytes}");
        admitted.claim_external(
            owner_slot,
            (mask_bytes + value_bytes) as u128 - validity.bytes(),
        );
        admitted.finish();
        scope.commit();
    }
}

#[test]
fn admitted_f64_prefix_result_allocates_only_values() {
    use volas_core::{BufferKind, MaterializationPlan, MemoryBudget};

    for (rows, missing) in [(0, 0), (64, 0), (64, 3), (65, 65), (128, 64), (256, 3)] {
        let kind = BufferKind::f64_with_missing_prefix(rows);
        let payload = (8 * rows) as u64;
        assert_eq!(kind.vec_column_owner_bytes(), Some(0));
        assert_eq!(kind.bytes(), u128::from(payload));
        let plan = || MaterializationPlan::single("F64 prefix result", rows, kind);
        if let Some(cap) = payload.checked_sub(1) {
            let (plan, _) = plan();
            let mut budget = MemoryBudget::with_cap(Some(cap));
            {
                let mut scope = budget.scope();
                assert!(matches!(
                    plan.admit(&mut scope),
                    Err(VolasError::Memory(_))
                ));
            }
            assert_eq!(budget.committed(), 0);
        }

        let (plan, slot) = plan();
        let mut budget = MemoryBudget::with_cap(Some(payload));
        let (column, calls, bytes, _) = measure_allocs(|| {
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let values = admitted.alloc_repeat(slot, 7.0, rows).unwrap();
            let column =
                Column::from_admitted_f64_with_missing_prefix(&mut admitted, slot, values, missing)
                    .unwrap();
            admitted.finish();
            scope.commit();
            assert_eq!(
                column.validity().bitmap().map(|mask| mask.null_count()),
                (missing != 0).then_some(missing)
            );
            assert!((0..rows).all(|row| column.is_valid(row) == (row >= missing)));
            column
        });
        assert_eq!(calls, usize::from(rows != 0));
        assert_eq!(bytes, payload as usize);
        assert_eq!(budget.committed(), u128::from(payload));
        assert_eq!(column.allocated_bytes(), u128::from(payload));
        assert_eq!(column.len(), rows);
    }
}

#[test]
fn prefix_result_preserves_slice_sharing_and_copy_on_write() {
    use volas_core::{BufferKind, MaterializationPlan, MemoryBudget, Scalar};

    let (plan, slot) = MaterializationPlan::single(
        "F64 prefix result",
        130,
        BufferKind::f64_with_missing_prefix(130),
    );
    let mut budget = MemoryBudget::with_cap(Some(1040));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let values = admitted.alloc_repeat(slot, 7.0, 130).unwrap();
    let ptr = values.as_ptr();
    let mut column =
        Column::from_admitted_f64_with_missing_prefix(&mut admitted, slot, values, 65).unwrap();
    admitted.finish();
    scope.commit();

    let slice = column.slice(63, 67).unwrap();
    assert_eq!(slice.null_count(), 2);
    assert_eq!(slice.numeric_scalar_at(1).unwrap(), Scalar::NA(DType::F64));
    assert_eq!(slice.numeric_scalar_at(2).unwrap(), Scalar::F64(7.0));
    assert_eq!(column.slice(65, 130).unwrap().null_count(), 0);
    assert_eq!(column.slice(0, 64).unwrap().null_count(), 64);

    let ColumnView::F64(buf, _) = column.view() else {
        unreachable!()
    };
    let export = buf.keepalive();
    let (snapshot, calls, _, _) = measure_allocs(|| column.clone());
    assert_eq!(calls, 0);
    assert_eq!(snapshot.storage_identity(), column.storage_identity());
    assert_eq!(snapshot.as_f64().unwrap().as_ptr(), ptr);

    column
        .scatter(&[0, 129], &Column::f64(vec![9.0, f64::NAN]))
        .unwrap();
    assert_ne!(column.as_f64().unwrap().as_ptr(), ptr);
    assert_eq!(column.numeric_scalar_at(0).unwrap(), Scalar::F64(9.0));
    assert!(column.valid_float_facts().has_nan);
    assert_eq!(
        snapshot.numeric_scalar_at(0).unwrap(),
        Scalar::NA(DType::F64)
    );
    assert_eq!(snapshot.numeric_scalar_at(129).unwrap(), Scalar::F64(7.0));
    assert!(!snapshot.valid_float_facts().has_nan);
    drop(snapshot);
    assert_eq!(unsafe { *ptr.add(129) }, 7.0);
    drop(export);

    column.append(&Column::f64(vec![12.0])).unwrap();
    assert_eq!(column.numeric_scalar_at(130).unwrap(), Scalar::F64(12.0));
    assert_eq!(column.null_count(), 64);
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
fn exact_column_sums_allocate_no_expansion_storage() {
    let separated: Vec<_> = (0..17).map(|i| 2f64.powi(60 * i)).collect();
    let huge = 2f64.powi(1023);
    for (values, expected) in [(separated, 2f64.powi(960)), (vec![huge; 2], f64::INFINITY)] {
        let col = Column::f64(values.clone());
        let (sum, sum_calls, sum_bytes, _) = measure_allocs(|| col.reduce(volas_core::Reduction::Sum, None, Default::default(), &mut MemoryBudget::host_default()));
        let (cumulative, cum_calls, cum_bytes, _) = measure_allocs(|| col.cumsum());
        let (_, output_calls, output_bytes, _) = measure_allocs(|| Column::f64(values.clone()));
        assert!(matches!(sum.unwrap(), volas_core::Scalar::F64(value) if value == expected));
        assert_eq!(cumulative.unwrap().get_f64(values.len() - 1), expected);
        assert_eq!((sum_calls, sum_bytes), (0, 0), "{} rows", values.len());
        assert_eq!(
            (cum_calls, cum_bytes),
            (output_calls, output_bytes),
            "{} rows",
            values.len()
        );

        let (result, fired) = fail_alloc(1, 0, || col.cumsum());
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(col.to_f64_vec().unwrap(), values);
        assert_eq!(col.cumsum().unwrap().get_f64(values.len() - 1), expected);
    }
}

#[test]
fn string_gather_allocates_exact_capacity_without_power_of_two_rounding() {
    // 65_537 bytes (2^16 + 1): power-of-two rounding would allocate 131_072 bytes.
    let payload_len = 65_537usize;
    let col = Column::str(vec!["a".repeat(payload_len), "b".into()]);
    let (gathered, _, _, largest) = measure_allocs(|| col.take(&[0]));
    let gathered = gathered.unwrap();
    assert_eq!(gathered.str_at(0).unwrap().len(), payload_len);
    assert!(
        largest <= payload_len + 64,
        "string gather must allocate exact payload ({payload_len} B), got largest={largest}"
    );

    // 1024 empty strings: exact offsets are 1025 * 8 = 8200 B; power-of-two rounding allocates 16392 B.
    let empty_col = Column::str(vec![String::new(); 1024]);
    let idx: Vec<usize> = (0..1024).collect();
    let exact_offsets = (1024 + 1) * std::mem::size_of::<i64>();
    let (gathered_empty, _, _, largest_offsets) = measure_allocs(|| empty_col.take(&idx));
    assert_eq!(gathered_empty.unwrap().len(), 1024);
    assert!(
        largest_offsets <= exact_offsets + 64,
        "string gather offsets must be exact ({exact_offsets} B), got largest={largest_offsets}"
    );
}

#[test]
fn dataframe_astype_utf8_admits_formatted_width_before_allocating() {
    // 1_000_000 cells of 1e308 format to ~309 bytes each (~317 MB/col), while a
    // fixed 9-byte placeholder estimates only ~9 MB/col.
    let nrows = 1_000_000usize;
    let col = Column::f64(vec![1e308; nrows]);
    let formatted_per_col = nrows * 317;
    let ncols = (host_memory() as usize) / formatted_per_col + 2;
    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let targets: std::collections::HashMap<String, DType> = names
        .iter()
        .map(|name| (name.clone(), DType::Utf8))
        .collect();
    let df = DataFrame::new(names, vec![col; ncols], None).unwrap();

    let (res, fired) = fail_alloc(4 * 1024 * 1024, 0, || {
        let casts = targets.iter().map(|(name, &dtype)| {
            (df.require_column_pos(name).unwrap(), volas_core::CastTarget::DType(dtype))
        }).collect::<Vec<_>>();
        df.cast_columns(&casts, &mut MemoryBudget::host_default())
    });
    assert!(
        !fired,
        "astype(Utf8) must reject over-budget formatted size before any large allocation"
    );
    assert!(
        matches!(res, Err(VolasError::Memory(ref m)) if m.contains("physical memory")),
        "expected physical memory refusal, got {res:?}"
    );
}

#[test]
fn column_take_optional_returns_memory_error_on_allocator_failure() {
    let col = Column::f64(vec![1.0; 16]);
    let positions = vec![Some(0usize); 16_384];
    let positions = positions.iter().copied();
    let kind = col.optional_gather_kind(positions.clone());
    let (plan, slot) = volas_core::MaterializationPlan::single("column values", positions.len(), kind);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let (res, fired) = fail_alloc(65_536, 0, || {
        col.optional_gather_admitted(positions, kind, &mut admitted, slot)
    });
    assert!(fired, "expected allocator fault to fire for 128 KiB output");
    assert!(
        matches!(res, Err(VolasError::Memory(_))),
        "take_optional must return Memory error instead of aborting, got {res:?}"
    );
}

#[test]
fn shared_plan_reports_spill_allocation_failure_without_charging_the_budget() {
    use volas_core::{
        BufferKind, Lifetime, MaterializationPlan, MemoryBudget, ShareKey, SharingMode,
    };

    fn add(plan: &mut MaterializationPlan, ptr: usize) {
        plan.push(
            BufferKind::RawWords {
                count: 1,
                elem_bytes: 1,
            },
            SharingMode::Shared(ShareKey::ExternalPtr {
                tag: 0,
                ptr,
                len: 1,
            }),
            Lifetime::Persistent,
        );
    }

    let mut budget = MemoryBudget::with_cap(Some(5));
    let mut plan = MaterializationPlan::new("shared buffers", 1);
    for ptr in 0..4 {
        add(&mut plan, ptr);
    }

    // The fifth distinct key spills the sharing index while slot storage is still inline.
    let (result, fired) = fail_alloc(1, 0, || {
        add(&mut plan, 4);
        let mut scope = budget.scope();
        plan.admit(&mut scope)
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn plan_admit_and_scope_rollback_perform_zero_heap_allocations() {
    use volas_core::materialization::StateWorkspace;
    use volas_core::{BufferKind, MaterializationPlan, MemoryBudget};

    let make_plan = || {
        MaterializationPlan::single(
            "zero-alloc admit",
            16,
            BufferKind::RawWords { count: 16, elem_bytes: 8 },
        )
    };

    // 1. Inline budget (no state_capacity): admit + drop rollback and admit + commit allocate 0 times.
    let mut budget = MemoryBudget::with_cap(Some(1024));
    let ((), rollback_calls, rollback_bytes, _) = measure_allocs(|| {
        let mut scope = budget.scope();
        let (plan, _slot) = make_plan();
        let admitted = plan.admit(&mut scope).unwrap();
        assert_eq!(scope.committed(), 128);
        drop(admitted);
    });
    assert_eq!((rollback_calls, rollback_bytes), (0, 0));
    assert_eq!(budget.committed(), 0);

    let ((), commit_calls, commit_bytes, _) = measure_allocs(|| {
        let mut scope = budget.scope();
        let (plan, slot) = make_plan();
        let mut admitted = plan.admit(&mut scope).unwrap();
        admitted.claim_external(slot, 128);
        admitted.finish();
        scope.commit();
    });
    assert_eq!((commit_calls, commit_bytes), (0, 0));
    assert_eq!(budget.committed(), 128);

    // 2. Budget with materialized state_capacity: admit + rollback and admit + commit still allocate 0 times.
    let share_cost = volas_core::materialization::state::share_bytes::<u64>() as u128;
    let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
    let mut claim = ws.claim(1, share_cost).unwrap();
    let held = claim.share(7u64).unwrap();
    let base = budget.committed();

    let ((), state_rollback_calls, state_rollback_bytes, _) = measure_allocs(|| {
        let mut scope = budget.scope();
        let (plan, _slot) = make_plan();
        let admitted = plan.admit(&mut scope).unwrap();
        assert_eq!(scope.committed(), base + 128);
        drop(admitted);
    });
    assert_eq!((state_rollback_calls, state_rollback_bytes), (0, 0));
    assert_eq!(budget.committed(), base);

    let ((), state_commit_calls, state_commit_bytes, _) = measure_allocs(|| {
        let mut scope = budget.scope();
        let (plan, slot) = make_plan();
        let mut admitted = plan.admit(&mut scope).unwrap();
        admitted.claim_external(slot, 128);
        admitted.finish();
        scope.commit();
    });
    assert_eq!((state_commit_calls, state_commit_bytes), (0, 0));
    assert_eq!(budget.committed(), base + 128);
    drop(held);
    assert_eq!(budget.committed(), 256);
}

#[test]
fn state_workspace_and_admitted_workspace_exhaustion_report_real_caller_cap() {
    use volas_core::materialization::StateWorkspace;
    use volas_core::MaterializationPlan;

    let memory = |message: &str| VolasError::Memory(message.into());

    // A real ledger failure reports its actual committed bytes plus the claim.
    let mut budget = MemoryBudget::with_cap(Some(1000));
    let mut ws = StateWorkspace::admit("indicator state", 0, 800, &mut budget).unwrap();
    let mut scope = budget.scope();
    scope.charge_persistent(1, 500, "sibling buffer").unwrap();
    scope.commit();
    assert_eq!(
        ws.claim(1, 800).err().unwrap(),
        memory("cannot reserve 1 indicator state: 1300 bytes exceed the memory budget of 1000 bytes"),
    );

    // A workspace can run out even when the caller has no committed bytes.
    let mut budget = MemoryBudget::with_cap(Some(1000));
    let mut ws = StateWorkspace::admit("indicator state", 0, 200, &mut budget).unwrap();
    assert_eq!(
        ws.claim(1, 300).err().unwrap(),
        memory("cannot reserve 1 indicator state: exceeds the memory budget of 1000 bytes"),
    );
    assert_eq!(budget.committed(), 0);

    let mut host_ws = StateWorkspace::admit("host state", 0, 64, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(
        host_ws.claim(1, 128).err().unwrap(),
        memory(&format!(
            "cannot reserve 1 host state: exceeds the host's physical memory of {} bytes",
            host_memory(),
        )),
    );

    let mut budget = MemoryBudget::with_cap(Some(1000));
    let mut plan = MaterializationPlan::new("continuation workspace", 4);
    let slot = plan.push_workspace(128, 128);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();

    let expected = memory("cannot reserve 4 continuation workspace: exceeds the memory budget of 1000 bytes");
    assert_eq!(workspace.check(4, 512).unwrap_err(), expected);
    assert_eq!(workspace.with_resident(300).check(4, 1).unwrap_err(), expected);
    assert_eq!(
        workspace.over_budget_for_spill("spill buffer"),
        memory("cannot reserve 1 spill buffer: exceeds the memory budget of 1000 bytes"),
    );
}

#[test]
fn interpolation_declines_exact_recovery_when_only_output_fits() {
    // Three f64s and one 64-bit validity word exhaust the 32-byte budget.
    let column = Column::f64_with(
        vec![f64::MAX, 0.0, f64::from_bits(1)],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    ).unwrap();
    let expected = VolasError::Memory(
        "cannot reserve 3 linear interpolation recovery: exceeds the memory budget of 32 bytes".into(),
    );
    let mut budget = MemoryBudget::with_cap(Some(32));
    assert_eq!(column.interpolate(&mut budget).unwrap_err(), expected);
    assert_eq!(budget.committed(), 0);

    let frame = DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    assert_eq!(frame.interpolate_in_budget(&mut budget).unwrap_err(), expected);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn failed_frame_append_releases_earlier_column_growth() {
    const ADDED: usize = 8192;
    for with_labels in [false, true] {
        let index = |start: i64, len: usize| with_labels.then(|| {
            Index::new(None, IndexKind::Int64((start..start + len as i64).collect::<Vec<_>>().into())).unwrap()
        });
        let mut target = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![2.0])],
            index(0, 1),
        ).unwrap();
        let rows = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![Column::f64(vec![3.0; ADDED]), Column::f64(vec![4.0; ADDED])],
            index(1, ADDED),
        ).unwrap();
        let expected_bytes = if with_labels { 24 } else { 16 };
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), expected_bytes);
        let mut budget = MemoryBudget::host_default();
        let height = target.height();
        let (result, fired) = fail_alloc(65_536, 1, || {
            target.append_in_window(&rows, 0, height, &mut budget)
        });
        assert!(fired, "second column's value reserve must fail");
        assert!(matches!(result, Err(VolasError::Memory(_))), "{result:?}");
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), expected_bytes);
        assert_eq!(target.height(), 1);
        assert_eq!(target.column("a").unwrap().as_f64().unwrap(), [1.0]);
        assert_eq!(target.column("b").unwrap().as_f64().unwrap(), [2.0]);
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn failed_and_abandoned_fold_reserves_keep_original_string_capacity() {
    use volas_core::column::fold::FoldValue;
    use volas_core::dataframe::FoldTargetPlan;
    use volas_core::{CombineOp, MaterializationPlan};

    let mut target = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::str(vec!["x".into()]), Column::str(vec!["y".into()])],
        None,
    ).unwrap();
    let before = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
    let text_a = "a".repeat(65_536);
    let text_b = "b".repeat(65_536);
    let values = [FoldValue::Text(&text_a), FoldValue::Text(&text_b)];
    let ops = [(0, 0, CombineOp::Replace), (1, 1, CombineOp::Replace)];
    let mut budget = MemoryBudget::host_default();
    for fail in [true, false] {
        let mut scope = budget.scope();
        let mut plan = MaterializationPlan::new("fold writes", 1);
        let targets = FoldTargetPlan::new(&target, ops, values, &mut plan).unwrap();
        let mut admitted = plan.admit(&mut scope).unwrap();
        if fail {
            let (error, fired) = fail_alloc(65_536, 1, || {
                targets.reserve(&mut target, &ops, &mut admitted).err()
            });
            assert!(fired);
            assert!(matches!(error, Some(VolasError::Memory(_))));
            drop(admitted);
        } else {
            drop(targets.reserve(&mut target, &ops, &mut admitted).unwrap());
            admitted.finish();
        }
        drop(scope);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), before);
        assert_eq!(target.column("a").unwrap().str_at(0), Some("x"));
        assert_eq!(target.column("b").unwrap().str_at(0), Some("y"));
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn frame_growth_prices_new_buffers_while_old_buffers_are_live() {
    let frame = |label, value| {
        DataFrame::new(
            vec!["a".into()],
            vec![Column::f64(vec![value])],
            Some(Index::new(None, IndexKind::Int64(vec![label].into())).unwrap()),
        ).unwrap()
    };
    let mut target = frame(10, 1.0);
    let incoming = frame(11, 2.0);
    // Each old allocation holds one 8-byte element, and each new allocation holds four.
    let layout = target.row_growth_layout_in_budget(&incoming, false, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(layout.retained_bytes, 64);
    assert_eq!(layout.peak_bytes, 80);

    let mut short = MemoryBudget::with_cap(Some(79));
    let mut baseline = volas_core::MemoryReservation::try_reserve(&mut short, 1, 16, "frame").unwrap();
    assert!(matches!(baseline.stage_growth(&mut short, 2, layout.peak_bytes, "frame"), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 16);
    assert_eq!(baseline.bytes(), 16);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 16);
    assert_eq!(target.columns()[0].as_f64().unwrap(), [1.0]);
    assert_eq!(target.index().label_at(0), volas_core::Label::I64(10));

    let mut budget = MemoryBudget::with_cap(Some(80));
    let mut reservation = volas_core::MemoryReservation::try_reserve(&mut budget, 1, 16, "frame").unwrap();
    let stage = reservation.stage_growth(&mut budget, 2, 80, "frame").unwrap();
    let mut mutation_budget = stage.mutation_budget(&budget, 16);
    target.append_in_window(&incoming, 0, 1, &mut mutation_budget).unwrap();
    reservation.commit_stage(stage, volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 2, "frame").unwrap();
    assert_eq!(target.column("a").unwrap().as_f64().unwrap(), [1.0, 2.0]);
    assert_eq!(budget.committed(), 64);
    assert_eq!(target.columns()[0].allocated_bytes(), 32);
    assert_eq!(target.index().allocated_bytes(), 32);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 64);
}

#[test]
fn cold_state_prices_one_allocation_and_releases_it_while_the_budget_survives() {
    let mut control = MemoryBudget::host_default();
    let (state, calls, allocated, _) = measure_allocs(|| control.share_state("state owner", 0, 17u64).unwrap());
    assert_eq!(calls, 1);
    assert_eq!(state.allocated_header_bytes(), allocated);
    assert_eq!(control.state_bytes(&state), allocated as u128);
    assert_eq!(control.committed(), allocated as u128);
    drop(state);
    assert_eq!(control.committed(), 0);

    let mut short = MemoryBudget::with_cap(Some(allocated as u64 - 1));
    assert!(matches!(short.share_state("state owner", 0, 17u64), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let mut budget = MemoryBudget::with_cap(Some(allocated as u64));
    let (state, live) = measure_resident_heap(|| budget.share_state("state owner", 0, 17u64).unwrap());
    assert_eq!(live, allocated as u128);
    assert_eq!(budget.state_committed(), live);
    let copy = state.clone();
    measure_allocs(|| drop(state));
    assert_eq!(NET_LIVE.with(Cell::get), 0);
    assert_eq!(budget.committed(), live);
    assert_eq!(*copy.get(), 17);
    measure_allocs(|| drop(copy));
    assert_eq!(NET_LIVE.with(Cell::get), -(live as isize));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn adopting_a_cold_vec_charges_spare_slots_and_its_physical_owner() {
    let mut budget = MemoryBudget::host_default();
    let mut values = Vec::with_capacity(7);
    values.push(23u64);
    let payload = 7 * size_of::<u64>();
    let (state, calls, header, _) = measure_allocs(|| budget.adopt_state_vec("state values", values).unwrap());
    assert_eq!(calls, 1);
    assert_eq!(state.get().as_slice(), [23]);
    assert_eq!(state.get().capacity(), 7);
    assert_eq!(budget.committed(), (header + payload) as u128);
    measure_allocs(|| drop(state));
    assert_eq!(NET_LIVE.with(Cell::get), -((header + payload) as isize));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn materialization_error_formatters_own_cap_sources_and_overflow() {
    use prod_source::{production_rs_files, prod_source};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in production_rs_files(&root) {
        let relative = path.strip_prefix(&root).unwrap();
        let source = prod_source(&fs::read_to_string(&path).unwrap());
        if relative != Path::new("materialization/budget.rs") {
            assert!(!source.contains("CapSource::HostPhysical("), "{relative:?}");
        }
        for (start, _) in source.match_indices("VolasError::Memory(") {
            let argument = source[start + "VolasError::Memory(".len()..].trim_start();
            let literal = argument.strip_prefix("format!(").unwrap_or(argument).trim_start();
            assert!(
                !literal.strip_prefix('"').and_then(|text| text.split_once('"'))
                    .is_some_and(|(message, _)| message.contains("overflow")),
                "{relative:?}: {argument}",
            );
        }
        if relative == Path::new("materialization/state.rs") {
            assert!(!source.contains("MemoryBudget::host_default()"));
            assert!(!source.contains("limit - "));
            assert!(!source.contains("from_derived("));
        }
        if matches!(relative.to_str(), Some("materialization/alloc.rs" | "materialization/reservation.rs")) {
            let functions = source.split(" fn ");
            for function in functions.skip(1).filter(|function| function.contains("from_derived(")) {
                let (name, _) = function.split_once('(').unwrap();
                assert!(matches!(name, "sub_budget" | "derive_budget" | "mutation_budget"), "{relative:?}: {name}");
            }
        }
    }
}

#[test]
fn promotion_retains_the_first_credit_but_does_not_pin_the_first_allocation() {
    use volas_core::{materialization::state::StateShare, MemoryReservation};

    let (control, warm_header) = measure_resident_heap(|| StateShare::try_new(23u64, None, "warm state").unwrap());
    drop(control);
    let mut budget = MemoryBudget::host_default();
    let (cold, old_bytes) = measure_resident_heap(|| budget.share_state("state", 0, 17u64).unwrap());
    let (warm, calls, allocated, _) = measure_allocs(|| budget.share_state("state", 0, 23u64).unwrap());
    assert_eq!(calls, 2);
    assert!(allocated as u128 > warm_header); // promotion also allocates the shared ledger
    assert_eq!(budget.state_bytes(&cold), old_bytes);
    assert_eq!(budget.state_bytes(&warm), warm_header);
    assert_eq!(budget.committed(), old_bytes + warm_header);
    measure_allocs(|| drop(cold));
    assert_eq!(NET_LIVE.with(Cell::get), -(old_bytes as isize));
    assert_eq!(budget.committed(), warm_header);
    assert_eq!(*warm.get(), 23);
    measure_allocs(|| drop(warm));
    assert_eq!(NET_LIVE.with(Cell::get), -(warm_header as isize));
    assert_eq!(budget.committed(), 0);

    let mut budget = MemoryBudget::with_cap(Some((old_bytes + warm_header) as u64));
    let cold = budget.share_state("state", 0, 17u64).unwrap();
    let warm = budget.share_state("state", 0, 23u64).unwrap();
    assert!(matches!(budget.share_state("state", 0, 5u64), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), old_bytes + warm_header);
    drop(cold);
    drop(warm);
    assert_eq!(budget.committed(), 0);

    let mut source = MemoryBudget::host_default();
    let mut target = MemoryBudget::with_cap(Some(old_bytes as u64));
    let mut state = source.share_state("state", 0, 31u64).unwrap();
    let mut holder = MemoryReservation::try_reserve(&mut target, 1, old_bytes, "target").unwrap();
    let alias = state.clone();
    holder.settle_state_credit(&mut state);
    assert_eq!(source.state_bytes(&state), old_bytes);
    drop(alias);
    holder.settle_state_credit(&mut state);
    assert_eq!(source.state_bytes(&state), 0);
    assert_eq!(source.committed(), 0);
    assert_eq!(target.committed(), old_bytes);
    assert_eq!(*state.get(), 31);
    drop(state);
    drop(holder);
    assert_eq!(target.committed(), 0);
}

#[test]
fn dropping_shared_words_frees_the_header_and_payload_while_unwrapping_transfers_the_payload() {
    use volas_core::materialization::state::StateShare;
    let header = StateShare::<Vec<u64>>::cold_allocation_layout().size();
    let payload = 7 * size_of::<u64>();
    for unwrap in [false, true] {
        let mut words = Vec::with_capacity(7);
        words.extend([23u64, 29]);
        let mut budget = MemoryBudget::host_default();
        let share = budget.adopt_state_vec("state words", words).unwrap();
        assert_eq!(budget.committed(), (header + payload) as u128);
        if unwrap {
            let (words, _, _, _) = measure_allocs(|| share.try_unwrap().unwrap());
            assert_eq!(NET_LIVE.with(Cell::get), -(header as isize));
            assert_eq!(words, [23, 29]);
            assert_eq!(words.capacity(), 7);
            measure_allocs(|| drop(words));
            assert_eq!(NET_LIVE.with(Cell::get), -(payload as isize));
        } else {
            measure_allocs(|| drop(share));
            assert_eq!(NET_LIVE.with(Cell::get), -((header + payload) as isize));
        }
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn an_expended_grant_and_foreign_phase_report_protocol_errors() {
    use volas_core::materialization::StateWorkspace;
    let phase = || {
        let mut plan = MaterializationPlan::new("continuation", 1);
        let slot = plan.push_workspace(0, 128);
        let mut budget = MemoryBudget::with_cap(Some(128));
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let phase = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();
        phase
    };
    let first = phase();
    let other = phase();
    let mut grant = first.state_credit("continuation", 0, 128).unwrap();
    let redeemed = StateWorkspace::admit_in(&mut grant).unwrap();
    assert!(matches!(StateWorkspace::admit_in(&mut grant), Err(VolasError::Value(message))
        if message == "continuation: state grant already redeemed"));
    assert!(matches!(first.state_credit("continuation", 0, 128), Err(VolasError::Memory(_))));
    drop(redeemed);
    assert!(first.state_credit("continuation", 0, 128).is_ok());
    let mut bound = StateWorkspace::within("continuation", &first).unwrap();
    assert!(matches!(bound.set_phase(&other), Err(VolasError::Value(message))
        if message == "continuation: phase belongs to a different state ledger"));
    bound.set_phase(&first).unwrap();
}

#[test]
fn materialization_admission_takes_a_scope_in_each_owner_module() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut violations = Vec::new();
    for path in prod_source::materialization_admission_files(&src) {
        let rel = path.strip_prefix(&src).unwrap().to_string_lossy();
        let content = fs::read_to_string(&path).unwrap();
        violations.extend(prod_source::check_materialization_admission_signatures(&rel, &content));
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
    let sibling = "impl Example { pub fn admit_on_wrong_owner(state: &mut crate::MemoryBudget) {} }";
    assert_eq!(
        prod_source::check_materialization_admission_signatures("materialization/reservation.rs", sibling).len(),
        1
    );
}
