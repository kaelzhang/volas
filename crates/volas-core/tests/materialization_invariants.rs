//! Materialization accounting, resident capacity, fallible allocation, and
//! comparison-dtype invariants.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::Path;

use volas_core::{
    host_memory, CmpOp, Column, ColumnView, DType, DataFrame, Index, MemoryBudget, Tz, VolasError,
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
        let (sum, sum_calls, sum_bytes, _) = measure_allocs(|| col.sum());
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

    let (res, fired) = fail_alloc(4 * 1024 * 1024, 0, || df.astype(&targets));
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
    let (res, fired) = fail_alloc(65_536, 0, || col.take_optional(&positions));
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
fn dataframe_and_index_allocated_bytes_cover_doubled_capacity_after_appends() {
    const SHELL_ALLOWANCE: u128 = 4096;

    // 1. DataFrame with Datetime index and 3 columns appended past a power-of-two boundary
    //    (1026 rows -> geometric doubling to capacity 2048).
    let (df, resident_heap) = measure_resident_heap(|| {
        let idx = Index::from_column_tz(&Column::datetime(vec![0]).unwrap(), Tz::Utc).unwrap();
        let mut df = DataFrame::new(
            vec!["a".into(), "b".into(), "s".into()],
            vec![
                Column::f64(vec![1.0]),
                Column::i64(vec![10]),
                Column::str(vec!["x".into()]),
            ],
            Some(idx),
        )
        .unwrap();
        for i in 1..1026i64 {
            let step_idx =
                Index::from_column_tz(&Column::datetime(vec![i * 1_000_000_000]).unwrap(), Tz::Utc)
                    .unwrap();
            let row = DataFrame::new(
                vec!["a".into(), "b".into(), "s".into()],
                vec![
                    Column::f64(vec![i as f64]),
                    Column::i64(vec![i]),
                    Column::str(vec![format!("r{i}")]),
                ],
                Some(step_idx),
            )
            .unwrap();
            df.append(&row).unwrap();
        }
        df
    });

    let allocated = df.allocated_bytes();
    let logical = df.storage_bytes();
    let idx_alloc = df.index().allocated_bytes();
    let idx_logical = volas_core::index_storage_bytes(df.index());
    assert_eq!(
        idx_alloc,
        volas_core::materialization::index_allocated_bytes(df.index())
    );
    assert!(
        idx_alloc > idx_logical,
        "index allocated_bytes ({idx_alloc}) must exceed logical storage_bytes ({idx_logical}) after doubling"
    );
    assert!(
        allocated > logical,
        "dataframe allocated_bytes ({allocated}) must exceed logical storage_bytes ({logical}) after doubling"
    );
    assert!(
        resident_heap <= allocated + SHELL_ALLOWANCE,
        "resident heap ({resident_heap}) must be bounded by allocated_bytes ({allocated}) + shell ({SHELL_ALLOWANCE}); logical was {logical}"
    );
    drop(df);

    // 2. Range, Int64, and Str indexes: Range holds 0 backing buffer bytes; Int64 and Str cover doubled capacity.
    let range_idx = Index::positional(1026).unwrap();
    assert_eq!(range_idx.allocated_bytes(), 0);
    assert_eq!(volas_core::materialization::index_allocated_bytes(&range_idx), 0);

    let (str_idx, str_resident) = measure_resident_heap(|| {
        let mut idx = Index::from_column(&Column::str(vec!["k0".into()])).unwrap();
        for i in 1..1026usize {
            let next = Index::from_column(&Column::str(vec![format!("k{i}")])).unwrap();
            idx.extend(&next).unwrap();
        }
        idx
    });
    assert!(str_idx.allocated_bytes() > volas_core::index_storage_bytes(&str_idx));
    assert!(
        str_resident <= str_idx.allocated_bytes() + SHELL_ALLOWANCE,
        "str index resident heap ({str_resident}) exceeds allocated_bytes ({}) + shell",
        str_idx.allocated_bytes()
    );
}

#[test]
fn state_workspace_and_admitted_workspace_exhaustion_report_real_caller_cap() {
    use volas_core::materialization::StateWorkspace;
    use volas_core::MaterializationPlan;

    // 1. StateWorkspace::claim hitting parent MemoryBudget cap reports real cap and total.
    let mut budget = MemoryBudget::with_cap(Some(1000));
    let mut ws = StateWorkspace::admit("indicator state", 0, 800, &mut budget).unwrap();
    let mut scope = budget.scope();
    scope.charge_persistent(1, 500, "sibling buffer").unwrap();
    scope.commit();
    let err = ws.claim(1, 800).err().expect("claim must fail over cap");
    assert!(
        matches!(&err, VolasError::Memory(msg)
            if msg.contains("cannot reserve 1 indicator state:")
                && msg.contains("1300 bytes exceed the memory budget of 1000 bytes")),
        "expected real budget cap error, got {err:?}"
    );

    // 2. StateWorkspace::claim hitting local workspace cap still reports real caller cap.
    let mut budget2 = MemoryBudget::with_cap(Some(1000));
    let mut ws2 = StateWorkspace::admit("indicator state", 0, 200, &mut budget2).unwrap();
    let err2 = ws2.claim(1, 300).err().expect("claim must fail over workspace cap");
    assert!(
        matches!(&err2, VolasError::Memory(msg)
            if msg.contains("cannot reserve 1 indicator state:")
                && msg.contains("memory budget of 1000 bytes")),
        "expected real budget cap error, got {err2:?}"
    );

    // 3. StateWorkspace::admit_host claim exhaustion reports host physical memory.
    let mut host_ws = StateWorkspace::admit_host("host state", 0, 64).unwrap();
    let host_err = host_ws.claim(1, 128).err().expect("claim must fail over host workspace cap");
    assert!(
        matches!(&host_err, VolasError::Memory(msg)
            if msg.contains("cannot reserve 1 host state:")
                && msg.contains("host's physical memory")),
        "expected host physical memory error, got {host_err:?}"
    );

    // 4. AdmittedWorkspace::check with state_capacity present reports real caller cap
    //    both when bytes > remaining and when with_resident exhausted remaining to None.
    let mut budget3 = MemoryBudget::with_cap(Some(1000));
    let mut plan = MaterializationPlan::new("continuation workspace", 4);
    let slot = plan.push_workspace(128, 128);
    let mut scope3 = budget3.scope();
    let mut admitted = plan.admit(&mut scope3).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope3.commit();

    let err_over = workspace.check(4, 512).unwrap_err();
    assert!(
        matches!(&err_over, VolasError::Memory(msg)
            if msg.contains("cannot reserve 4 continuation workspace:")
                && msg.contains("memory budget of 1000 bytes")),
        "expected real budget cap from AdmittedWorkspace::check, got {err_over:?}"
    );

    let depleted = workspace.with_resident(300);
    let err_none = depleted.check(4, 1).unwrap_err();
    assert!(
        matches!(&err_none, VolasError::Memory(msg)
            if msg.contains("cannot reserve 4 continuation workspace:")
                && msg.contains("memory budget of 1000 bytes")),
        "expected real budget cap from depleted AdmittedWorkspace::check, got {err_none:?}"
    );
}

#[test]
fn check_comparable_dtypes_full_matrix_matches_compare_and_isin() {
    fn sample(dtype: DType) -> Column {
        match dtype {
            DType::F64 => Column::f64(vec![1.0]),
            DType::F32 => Column::f32(vec![1.0]),
            DType::I64 => Column::i64(vec![1]),
            DType::I32 => Column::i32(vec![1]),
            DType::Bool => Column::bool(vec![true]),
            DType::Utf8 => Column::str(vec!["a".into()]),
            DType::Datetime => Column::datetime(vec![0]).unwrap(),
        }
    }

    let is_numeric_or_bool = |dt: DType| {
        matches!(dt, DType::F64 | DType::F32 | DType::I64 | DType::I32 | DType::Bool)
    };
    let mut budget = MemoryBudget::host_default();
    for left in DType::ALL {
        let lcol = sample(left);
        for right in DType::ALL {
            let rcol = sample(right);
            let expected_ok =
                left == right || (is_numeric_or_bool(left) && is_numeric_or_bool(right));
            let owner = volas_core::column::pair::check_comparable_dtypes(left, right);
            let cmp_res = lcol.compare(&rcol, CmpOp::Eq);
            let isin_res = lcol.isin(&rcol, &mut budget);
            assert_eq!(owner.is_ok(), expected_ok, "({left}, {right})");
            assert_eq!(cmp_res.is_ok(), expected_ok, "compare ({left}, {right})");
            assert_eq!(isin_res.is_ok(), expected_ok, "isin ({left}, {right})");
            if let Err(expected_err) = owner {
                assert_eq!(cmp_res.unwrap_err(), expected_err, "compare ({left}, {right})");
                assert_eq!(isin_res.unwrap_err(), expected_err, "isin ({left}, {right})");
            }
        }
    }
}

fn prod_source_lines(rel_path: &str) -> Vec<(usize, String)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
    let source = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel_path}: {e}"));
    let mut out = Vec::new();
    let mut in_cfg_test = false;
    let mut brace_depth = 0usize;
    let mut saw_open_brace = false;
    for (idx, line) in source.lines().enumerate() {
        let trimmed = line.trim();
        if !in_cfg_test && trimmed.starts_with("#[cfg(test)]") {
            in_cfg_test = true;
            brace_depth = 0;
            saw_open_brace = false;
            continue;
        }
        if in_cfg_test {
            for ch in trimmed.chars() {
                if ch == '{' {
                    brace_depth += 1;
                    saw_open_brace = true;
                } else if ch == '}' {
                    brace_depth = brace_depth.saturating_sub(1);
                }
            }
            if saw_open_brace && brace_depth == 0 {
                in_cfg_test = false;
            }
            continue;
        }
        if trimmed.starts_with("//") {
            continue;
        }
        out.push((idx + 1, trimmed.to_owned()));
    }
    out
}

#[test]
fn owner_gate_state_materialization_has_no_host_default_or_bare_limit_subtraction() {
    let lines = prod_source_lines("src/materialization/state.rs");
    let host_default_hits: Vec<String> = lines
        .iter()
        .filter(|(_, line)| line.contains("MemoryBudget::host_default()"))
        .map(|(n, line)| format!("state.rs:{n}: {line}"))
        .collect();
    assert!(
        host_default_hits.is_empty(),
        "materialization/state.rs must not construct MemoryBudget::host_default():\n{}",
        host_default_hits.join("\n")
    );

    let bare_sub_hits: Vec<String> = lines
        .iter()
        .filter(|(_, line)| line.contains("limit - "))
        .map(|(n, line)| format!("state.rs:{n}: {line}"))
        .collect();
    assert!(
        bare_sub_hits.is_empty(),
        "materialization/state.rs must use saturating_sub instead of bare `limit - ...`:\n{}",
        bare_sub_hits.join("\n")
    );
}
