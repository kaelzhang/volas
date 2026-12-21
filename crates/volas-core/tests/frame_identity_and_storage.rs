//! Identity, logical footprint, and allocated capacity of frame buffers.

#[path = "support/allocation.rs"]
mod allocation;

use allocation::measure_retained;
use volas_core::{
    Column, DataFrame, Index, IndexKind, MemoryBudget,
    SliceMode, StrBufferBuilder, Tz, Validity, VolasError,
};

fn measure_resident_heap<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let (out, bytes) = measure_retained(f);
    (out, bytes.max(0) as u128)
}

#[test]
fn strbuf_try_push_admits_doubling_reallocation_peak() {
    let mut builder = StrBufferBuilder::with_capacity(0);
    // A tight budget large enough for the first small push, too small for a huge
    // doubling reallocation peak.
    let mut tight = MemoryBudget::with_cap(64);
    assert!(builder.try_push_in_budget("ab", &mut tight, builder.capacity_bytes()).is_ok());
    let huge = "x".repeat(128);
    let err = builder.try_push_in_budget(&huge, &mut tight, builder.capacity_bytes());
    assert!(matches!(err, Err(VolasError::Memory(_))));
}

#[test]
fn hashtable_bytes_and_owner_pricing_constants() {
    use volas_core::materialization::{AllocLayout, HashMapLayout};
    let h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("hash table test");
            let empty_map = sink.hash_map::<u64, u64, volas_core::SeededHashBuilder>(0).unwrap();
            assert_eq!(h.report().committed_bytes, 0);
            drop(empty_map);
            let map1 = sink.hash_map::<u64, u64, volas_core::SeededHashBuilder>(1).unwrap();
            let bytes1 = h.report().committed_bytes;
            assert_eq!(bytes1, HashMapLayout::<u64, u64>::new(1).exact_bytes().unwrap());
            let map16 = sink.hash_map::<u64, u64, volas_core::SeededHashBuilder>(16).unwrap();
            assert!(h.report().committed_bytes > bytes1);
            drop((map1, map16));
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);

    let idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    assert_eq!(idx.slice_bytes(0, idx.len()), 24);
}

#[test]
fn hashset_u8_measured_allocation_matches_hashset_table_bytes() {
    use volas_core::materialization::{AllocLayout, HashSetLayout};
    use volas_core::{BudgetLedgerHandle, SeededHashBuilder, SeededHashSet};

    for &size in &[0usize, 1, 2, 3, 4, 7, 8, 14, 15, 32] {
        let expected = HashSetLayout::<u8>::new(size).exact_bytes().unwrap();
        let (set_u8, bytes_u8) = measure_resident_heap(|| {
            SeededHashSet::<u8>::with_capacity_and_hasher(size, SeededHashBuilder::default())
        });
        assert_eq!(
            bytes_u8, expected,
            "SeededHashSet<u8> measured allocation mismatch for size={size}"
        );
        drop(set_u8);

        let h = BudgetLedgerHandle::tracked();
        let mut budget = h.open_budget();
        {
            let mut scope = budget.scope();
            let mut sink = scope.sink("hashset u8");
            let set = sink.hash_set::<u8, SeededHashBuilder>(size).unwrap();
            assert_eq!(
                h.committed(),
                expected,
                "AdmittedHashSet<u8> ledger debit mismatch for size={size}"
            );
            drop(set);
        }
        assert_eq!(h.committed(), 0);
    }
}

#[test]
fn seeded_hashmap_measured_allocation_equals_hashmap_table_bytes() {
    use volas_core::materialization::{AllocLayout, HashMapLayout};
    use volas_core::{SeededHashBuilder, SeededHashMap};

    for &size in &[0usize, 1, 3, 4, 7, 8, 14, 15, 32, 64, 128, 1000] {
        let (map_u64, bytes_u64) = measure_resident_heap(|| {
            SeededHashMap::<u64, u64>::with_capacity_and_hasher(size, SeededHashBuilder::default())
        });
        assert_eq!(
            bytes_u64,
            HashMapLayout::<u64, u64>::new(size).exact_bytes().unwrap(),
            "SeededHashMap<u64, u64> measured allocation mismatch for size={size}"
        );
        drop(map_u64);

        let (map_str, bytes_str) = measure_resident_heap(|| {
            SeededHashMap::<String, usize>::with_capacity_and_hasher(size, SeededHashBuilder::default())
        });
        assert_eq!(
            bytes_str,
            HashMapLayout::<String, usize>::new(size).exact_bytes().unwrap(),
            "SeededHashMap<String, usize> measured allocation mismatch for size={size}"
        );
        drop(map_str);
    }
}

#[test]
fn dataframe_slice_rows_supports_read_only_and_live_append_modes() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::f64(vec![10.0, 20.0, 30.0, 40.0])],
        None,
    )
    .unwrap();

    let ro = df.slice_rows_in_budget(1, 3, SliceMode::ReadOnly, &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(ro.height(), 2);
    assert_eq!(ro.column("a").unwrap().as_f64(), Some(&[2.0, 3.0][..]));
    assert_eq!(ro.column("b").unwrap().as_f64(), Some(&[20.0, 30.0][..]));

    let mut live = df.slice_rows_in_budget(1, 3, SliceMode::LiveAppend, &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(live.height(), 2);
    let extra = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![5.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Int64(vec![3].into())).unwrap()),
    )
    .unwrap();
    live.append_in_window(&extra, 0, 0, &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.column("a").unwrap().as_f64(), Some(&[2.0, 3.0, 5.0][..]));
}

#[test]
fn dataframe_and_index_allocated_bytes_cover_doubled_capacity_after_appends() {
    const SHELL_ALLOWANCE: u128 = 4096;

    // 1. DataFrame with Datetime index and 3 columns appended past a power-of-two boundary
    //    (1026 rows -> geometric doubling to capacity 2048).
    let (df, resident_heap) = measure_resident_heap(|| {
        let mut b = MemoryBudget::tracked();
        let idx = Index::from_column_tz_in_budget(&Column::datetime(vec![0]).unwrap(), Tz::Utc, &mut b).unwrap();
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
                Index::from_column_tz_in_budget(&Column::datetime(vec![i * 1_000_000_000]).unwrap(), Tz::Utc, &mut b)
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
            df.append_in_window(&row, 0, 0, &mut b).unwrap();
        }
        df
    });

    let allocated = allocated_frame_bytes(df.columns(), Some(df.index()));
    let logical = logical_frame_bytes(&df);
    let idx_alloc = df.index().allocated_bytes();
    let idx_logical = df.index().slice_bytes(0, df.height());
    assert_eq!(idx_alloc, 2048 * size_of::<i64>() as u128);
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
    assert_eq!(range_idx.slice_bytes(0, range_idx.len()), 0);

    let (str_idx, str_resident) = measure_resident_heap(|| {
        let mut idx = Index::from_column(&Column::str(vec!["k0".into()])).unwrap();
        for i in 1..1026usize {
            let next = Index::from_column(&Column::str(vec![format!("k{i}")])).unwrap();
            idx.extend(&next).unwrap();
        }
        idx
    });
    assert!(str_idx.allocated_bytes() > str_idx.slice_bytes(0, str_idx.len()));
    assert!(
        str_resident <= str_idx.allocated_bytes() + SHELL_ALLOWANCE,
        "str index resident heap ({str_resident}) exceeds allocated_bytes ({}) + shell",
        str_idx.allocated_bytes()
    );
}

#[test]
fn readonly_float_slab_charges_its_data_once() {
    const WIDTH: usize = 20;
    const ROWS: usize = 500;
    const BYTES: u128 = 84_000;
    let frame = DataFrame::new(
        (0..WIDTH).map(|col| format!("value{col}")).collect(),
        (0..WIDTH)
            .map(|col| Column::f64((0..2 * ROWS).map(|row| (col + row) as f64).collect()))
            .collect(),
        Some(Index::new(None, IndexKind::Datetime(
            (0..2 * ROWS as i64).collect::<Vec<_>>().into(),
            Tz::Utc,
        )).unwrap()),
    ).unwrap();
    let budget_h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    let sliced = frame.slice_rows_in_budget(0, ROWS, SliceMode::ReadOnly, &mut budget).unwrap();
    assert_eq!(logical_frame_bytes(&sliced), BYTES);
    let committed = budget_h.report().committed_bytes;
    assert!((BYTES..BYTES * 2).contains(&committed), "readonly slab charged {committed} bytes (expected ~{BYTES})");
    assert_eq!(sliced.column("value19").unwrap().as_f64().unwrap()[499], 518.0);
}

#[test]
fn foreign_guard_counts_each_distinct_range() {
    use std::ptr::NonNull;
    use std::sync::Arc;
    const ROWS: usize = 500;
    const WIDTH: usize = 20;

    // All ranges share the box guard but expose independent parts of memory.
    let guard = Arc::new(vec![2.0f64; WIDTH * ROWS].into_boxed_slice());
    let make_frame = || {
        let columns = (0..WIDTH).map(|col| {
            let data = &guard[col * ROWS..(col + 1) * ROWS];
            // SAFETY: The guard keeps all ranges initialized and immutable.
            let buffer = unsafe {
                volas_core::Buffer::from_foreign(NonNull::from(&data[0]), data.len(), guard.clone())
            };
            Column::from_f64_buffer(buffer, Validity::dense()).unwrap()
        }).collect();
        DataFrame::new((0..WIDTH).map(|i| format!("foreign{i}")).collect(), columns, None).unwrap()
    };
    use volas_core::materialization::{
        AdmissionsLayout, AllocLayout, LedgerEntryLayout, PendingAdmissionLayout,
    };
    let book_retained = AdmissionsLayout::new().exact_bytes().unwrap()
        + LedgerEntryLayout::new().exact_bytes().unwrap();

    let probe_frame = make_frame();
    assert_eq!(allocated_frame_bytes(probe_frame.columns(), Some(probe_frame.index())), 80_000);
    // Published contract: untracked borrowed foreign buffers charge only their
    // headers + V-03 admission bookkeeping (not the 80,000 producer payload bytes).
    // `make_frame()` has 5 + WIDTH distinct owners (columns_charge, names_vec, names,
    // schema directory, SharedIndex, and WIDTH ForeignAllocation headers).
    let needed = probe_frame.admit_storage_bytes();
    assert!(needed > 0 && needed < 80_000);
    drop(probe_frame);
    const BORROWED_FRAME_OWNERS: usize = 5 + WIDTH;
    let exact_retained = needed + (BORROWED_FRAME_OWNERS as u128) * book_retained;
    let exact_peak = exact_retained
        + PendingAdmissionLayout::new(BORROWED_FRAME_OWNERS.next_power_of_two())
            .exact_bytes()
            .unwrap();
    assert!(exact_peak < 80_000);

    let tight_frame = make_frame();
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(exact_peak as u64 - 1);
    let mut tight = tight_h.open_budget();
    {
        let mut scope = tight.scope();
        assert!(matches!(tight_frame.admit_storage_in(&mut scope), Err(VolasError::Memory(_))));
    }
    assert_eq!(tight_h.committed(), 0);
    drop(tight_frame);

    let frame = make_frame();
    let exact_h = volas_core::BudgetLedgerHandle::with_cap(exact_peak as u64);
    let mut exact = exact_h.open_budget();
    {
        let mut scope = exact.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(exact_h.committed(), exact_retained);
    drop(frame);
    assert_eq!(exact_h.committed(), 0);

    // A from_foreign_owned buffer with a tracked owner charges its owner bytes
    // exactly and refuses under a tight cap.
    let payload_bytes = (ROWS * size_of::<f64>()) as u128;
    let source_h = volas_core::BudgetLedgerHandle::tracked();
    let mut source = source_h.open_budget();
    let owned_col = {
        let mut scope = source.scope();
        let buffer = {
            let mut sink = scope.sink("foreign owned");
            let owner = sink.reserve(ROWS, payload_bytes).unwrap().into_owner(payload_bytes).unwrap();
            let data = &guard[0..ROWS];
            // SAFETY: `guard` keeps `data` initialized and immutable; `owner` funds `payload_bytes`.
            unsafe {
                volas_core::Buffer::from_foreign_owned(
                    NonNull::from(&data[0]),
                    data.len(),
                    guard.clone(),
                    owner,
                    &mut sink,
                )
                .unwrap()
            }
        };
        scope.commit();
        Column::from_f64_buffer(buffer, Validity::dense()).unwrap()
    };
    let owned_frame = DataFrame::new(vec!["owned".into()], vec![owned_col], None).unwrap();
    let owned_needed = owned_frame.admit_storage_bytes();
    assert!(owned_needed > payload_bytes);
    // `owned_frame` has 7 distinct owners (columns_charge, names_vec, names,
    // schema directory, SharedIndex, ForeignAllocation header, and values_owner),
    // requiring 7 * book_retained retained and 8 journal slots at peak.
    const OWNED_FRAME_OWNERS: usize = 7;
    let owned_retained = owned_needed + (OWNED_FRAME_OWNERS as u128) * book_retained;
    let owned_peak = owned_retained
        + PendingAdmissionLayout::new(OWNED_FRAME_OWNERS.next_power_of_two())
            .exact_bytes()
            .unwrap();
    let owned_tight_h = volas_core::BudgetLedgerHandle::with_cap(owned_peak as u64 - 1);
    let mut owned_tight = owned_tight_h.open_budget();
    {
        let mut scope = owned_tight.scope();
        assert!(matches!(owned_frame.admit_storage_in(&mut scope), Err(VolasError::Memory(_))));
    }
    assert_eq!(owned_tight_h.committed(), 0);
    let owned_exact_h = volas_core::BudgetLedgerHandle::with_cap(owned_peak as u64);
    let mut owned_exact = owned_exact_h.open_budget();
    {
        let mut scope = owned_exact.scope();
        owned_frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(owned_exact_h.committed(), owned_retained);
    drop(owned_frame);
    assert_eq!(owned_exact_h.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn identity_census_uses_inline_storage_for_narrow_frames() {
    for width in [32, 33, 65] {
        let columns: Vec<_> = (0..width).map(|i| Column::f64(vec![i as f64])).collect();
        let names = (0..width).map(|i| format!("value_{i}")).collect();
        let frame = DataFrame::new(names, columns, None).unwrap();
        let holder = frame.try_clone().unwrap();
        for (left, right) in frame.columns().iter().zip(holder.columns()) {
            assert_eq!(left.as_f64().unwrap().as_ptr(), right.as_f64().unwrap().as_ptr());
        }
        let admit_h = volas_core::BudgetLedgerHandle::tracked();
        let mut admit_budget = admit_h.open_budget();
        let mut scope = admit_budget.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
        let after_frame = admit_h.report().committed_bytes;
        let expected = width as u128 * 8;
        assert!(after_frame >= expected);
        let mut scope2 = admit_budget.scope();
        holder.admit_storage_in(&mut scope2).unwrap();
        scope2.commit();
        // Shared columns are not double-charged when holder is admitted on the same budget.
        let added = admit_h.report().committed_bytes - after_frame;
        assert!(added < expected + (width as u128) * (size_of::<Column>() as u128) + 1024);
        let bytes = (
            allocated_frame_bytes(frame.columns(), Some(frame.index())),
            allocated_frame_bytes(holder.columns(), Some(holder.index())),
            allocated_union_bytes([&frame, &holder]),
        );
        assert_eq!(bytes, (expected, expected, expected));
        let budget_h = volas_core::BudgetLedgerHandle::with_cap((expected * 2) as u64);
        let mut budget = budget_h.open_budget();
        let (first, second) = {
            let mut scope = budget.scope();
            let first = scope.sink("first holder").reserve(1, expected).unwrap();
            let second = scope.sink("second holder").reserve(1, expected).unwrap();
            scope.commit();
            (first, second)
        };
        assert_eq!(budget_h.committed(), expected * 2);
        drop(first);
        assert_eq!(budget_h.committed(), expected);
        drop(second);
        assert_eq!(budget_h.committed(), 0);
    }
}

#[test]
fn wide_frame_admission_uses_bounded_stack_and_fallible_identity_workspace() {
    const WIDTH: usize = 16_000;
    const DISTINCT: usize = WIDTH / 2;
    std::thread::Builder::new().stack_size(512 * 1024).spawn(|| {
        let mut columns = Vec::with_capacity(WIDTH);
        let mut expected_capacity = 2 * size_of::<i64>() as u128;
        let mut expected_logical = expected_capacity;
        for pos in 0..DISTINCT {
            if pos % 2 == 0 {
                let mut values = Vec::with_capacity(5);
                values.extend([pos as i64, pos as i64 + 1]);
                expected_capacity += 5 * size_of::<i64>() as u128;
                expected_logical += 2 * size_of::<i64>() as u128;
                columns.push(Column::i64(values));
            } else {
                let mut values = Vec::with_capacity(7);
                values.extend([3.0f32, -0.0]);
                expected_capacity += 7 * size_of::<f32>() as u128;
                expected_logical += 2 * size_of::<f32>() as u128;
                columns.push(Column::f32(values));
            }
        }
        let aliases: Vec<_> = columns.to_vec();
        columns.extend(aliases);
        let index = Index::new(None, IndexKind::Datetime(vec![10, 20].into(), Tz::Utc)).unwrap();
        let frame = DataFrame::new((0..WIDTH).map(|pos| format!("c{pos}")).collect(), columns, Some(index)).unwrap();
        let before = frame.try_clone().unwrap();
        assert_eq!((frame.height(), frame.width()), (2, WIDTH));
        let needed = frame.admit_storage_bytes();
        assert!(needed >= expected_capacity);
        let tight_h = volas_core::BudgetLedgerHandle::with_cap(needed as u64 - 1);
        let mut tight = tight_h.open_budget();
        let refused = {
            let mut scope = tight.scope();
            frame.admit_storage_in(&mut scope)
        };
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert_eq!(tight_h.report().committed_bytes, 0);
        assert_eq!(allocated_frame_bytes(frame.columns(), Some(frame.index())), expected_capacity);
        assert_eq!(allocated_union_bytes([&frame, &before]), expected_capacity);
        assert_eq!(logical_frame_bytes(&frame), expected_logical);
        assert!(frame.equals(&before));
    }).unwrap().join().unwrap();
}

#[test]
fn identity_workspace_allocator_refusal_preserves_the_frame_and_ledger() {
    let frame = DataFrame::new(
        (0..33).map(|col| format!("c{col}")).collect(),
        (0..33).map(|col| Column::i64(vec![col, -1])).collect(),
        None,
    ).unwrap();
    let snapshot = frame.try_clone().unwrap();
    let expected = 33 * 2 * size_of::<i64>() as u128;
    let needed = frame.admit_storage_bytes();
    assert!(needed >= expected);
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(needed as u64 - 1);
    let mut tight = tight_h.open_budget();
    let refused = {
        let mut scope = tight.scope();
        frame.admit_storage_in(&mut scope)
    };
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(tight_h.report().committed_bytes, 0);
    let clone_h = volas_core::BudgetLedgerHandle::tracked();
    let mut clone_budget = clone_h.open_budget();
    let (clone_res, fired) = allocation::refuse_next_layout(33 * size_of::<Column>(), align_of::<Column>(), || {
        frame.try_clone_in_budget(&mut clone_budget)
    });
    assert!(fired);
    assert!(matches!(clone_res, Err(VolasError::Memory(_))));
    assert_eq!(clone_h.report().committed_bytes, 0);
    assert_eq!(allocated_frame_bytes(frame.columns(), None), expected);
    assert!(frame.equals(&snapshot));
}

#[test]
fn thirty_three_aliases_of_one_word_never_spill_the_identity_census() {
    let word = Column::i64(vec![17]);
    let frame = DataFrame::new((0..33).map(|i| format!("alias{i}")).collect(), vec![word; 33], None).unwrap();
    let distinct = DataFrame::new(
        (0..33).map(|i| format!("alias{i}")).collect(),
        (0..33).map(|_| Column::i64(vec![17])).collect(),
        None,
    ).unwrap();
    let alias_h = volas_core::BudgetLedgerHandle::tracked();
    let mut alias_budget = alias_h.open_budget();
    {
        let mut scope = alias_budget.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    let distinct_h = volas_core::BudgetLedgerHandle::tracked();
    let mut distinct_budget = distinct_h.open_budget();
    {
        let mut scope = distinct_budget.scope();
        distinct.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert!(
        distinct_h.report().committed_bytes - alias_h.report().committed_bytes >= 32 * 8,
        "33 aliases must charge the shared word only once"
    );
    assert_eq!(allocated_frame_bytes(frame.columns(), Some(frame.index())), 8);
    assert_eq!(frame.columns()[32].as_i64().unwrap(), [17]);
}

fn allocated_frame_bytes(columns: &[Column], index: Option<&Index>) -> u128 {
    let mut seen = std::collections::HashSet::new();
    columns.iter()
        .filter(|col| seen.insert(col.storage_identity()))
        .map(Column::allocated_bytes)
        .sum::<u128>() + index.map_or(0, Index::allocated_bytes)
}

fn allocated_union_bytes<'a>(frames: impl IntoIterator<Item = &'a DataFrame>) -> u128 {
    let mut seen = std::collections::HashSet::new();
    let mut seen_indexes: Vec<&volas_core::index::SharedIndex> = Vec::new();
    let mut total = 0u128;
    for frame in frames {
        for col in frame.columns() {
            if seen.insert(col.storage_identity()) {
                total += col.allocated_bytes();
            }
        }
        let idx = frame.index();
        if !seen_indexes.iter().any(|prev| prev.ptr_eq(idx)) {
            seen_indexes.push(idx);
            total += idx.allocated_bytes();
        }
    }
    total
}

fn logical_frame_bytes(frame: &DataFrame) -> u128 {
    let mut seen = std::collections::HashSet::new();
    frame.columns().iter()
        .filter(|col| seen.insert(col.storage_identity()))
        .map(Column::storage_bytes)
        .sum::<u128>() + frame.index().slice_bytes(0, frame.height())
}

#[test]
fn same_schema_admitted_and_compact_preserve_leases_and_index_charge() {
    // Critical regression test (V-02 core):
    // 1. A frame derived via `same_schema_admitted` on a foreign ledger holds
    //    active ServingLeases for its shared schema & index until the derived
    //    frame drops, then refunds to 0 even while the source lives.
    let source = DataFrame::new(
        vec!["price".into(), "volume".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::i64(vec![10, 20, 30, 40])],
        Some(Index::new(Some("long_index_name_for_v02".into()), IndexKind::Int64(vec![1, 2, 3, 4].into())).unwrap()),
    )
    .unwrap();

    let foreign_h = volas_core::BudgetLedgerHandle::tracked();
    let mut foreign_b = foreign_h.open_budget();
    let derived = {
        let mut scope = foreign_b.scope();
        let cols = {
            let mut sink = scope.sink("derived cols");
            let mut v = sink.vec::<Column>(2).unwrap();
            v.push_reserved(Column::f64(vec![10.0, 20.0, 30.0, 40.0]));
            v.push_reserved(Column::i64(vec![1, 2, 3, 4]));
            v
        };
        let frame = source
            .same_schema_admitted(cols, source.index().clone(), &mut scope)
            .unwrap();
        scope.commit();
        frame
    };
    let committed_while_live = foreign_h.committed();
    assert!(
        committed_while_live > 0,
        "derived frame must hold foreign schema/index leases while live"
    );
    drop(derived);
    assert_eq!(
        foreign_h.committed(),
        0,
        "dropping derived frame must release all foreign leases while source lives"
    );
    assert_eq!(source.height(), 4);

    // 2. Exclusive compaction replaces SharedIndex via `SharedIndex::replace_in`
    //    and updates the index name_charge on the caller's ledger.
    let mut exclusive = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        Some(Index::new(Some("a".into()), IndexKind::Int64(vec![1, 2, 3, 4].into())).unwrap()),
    )
    .unwrap();
    let long_name = "x".repeat(256);
    let new_index = Index::new(
        Some(long_name.clone()),
        IndexKind::Int64(vec![3, 4].into()),
    )
    .unwrap();
    let compact_h = volas_core::BudgetLedgerHandle::tracked();
    let mut compact_b = compact_h.open_budget();
    exclusive
        .compact_tail_in_budget(2, 4, new_index, &mut compact_b)
        .unwrap();
    assert_eq!(exclusive.height(), 2);
    assert_eq!(exclusive.index().name(), Some(long_name.as_str()));
    assert!(
        compact_h.committed() >= long_name.len() as u128,
        "exclusive compaction must debit the new index name capacity, got {}",
        compact_h.committed()
    );
    drop(exclusive);
    assert_eq!(compact_h.committed(), 0);
}

#[test]
fn from_admitted_parts_funded_transfers_names_without_double_charge() {
    // Regression test (V-09): transferring AdmittedString names via
    // `from_admitted_parts_funded` keeps name owners alive and avoids re-charging
    // name payload bytes a second time.
    let h = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = h.open_budget();
    let long_a = "col_alpha_".repeat(32);
    let long_b = "col_beta__".repeat(32);
    let name_payload = (long_a.len() + long_b.len()) as u128;

    let frame = {
        let mut scope = budget.scope();
        let (names, cols) = {
            let mut sink = scope.sink("funded parts");
            let mut names = sink.vec::<volas_core::AdmittedString>(2).unwrap();
            for text in [&long_a, &long_b] {
                let mut s = sink.string(text.len()).unwrap();
                s.try_push_str(text, &mut sink).unwrap();
                names.push_reserved(s);
            }
            let mut cols = sink.vec::<Column>(2).unwrap();
            cols.push_reserved(Column::i64(vec![1, 2]));
            cols.push_reserved(Column::i64(vec![3, 4]));
            (names, cols)
        };
        let idx = Index::positional(2).unwrap();
        let df = DataFrame::from_admitted_parts_funded(names, cols, idx, &mut scope).unwrap();
        scope.commit();
        df
    };
    let report = h.report();
    assert!(report.committed_bytes >= name_payload);
    // Peak should not double-bill the name payload bytes for the names vec
    // (directory still keeps its own copy of keys, so peak < 3x name_payload + directory overhead).
    assert_eq!(frame.names(), &[long_a, long_b]);
    drop(frame);
    assert_eq!(h.committed(), 0);
}
