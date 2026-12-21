//! Identity, logical footprint, and allocated capacity of frame buffers.

#[path = "support/allocation.rs"]
mod allocation;

use allocation::measure_retained;
use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, FundedStrBuilder, KeepAlive, LeaseBag,
    MemoryHold, ReservationHashMap, ReservationHashSet,
};
use volas_core::{
    Column, DataFrame, Index, IndexKind, MemoryBudget, SliceMode, Tz, Validity, VolasError,
};

fn measure_resident_heap<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let (out, bytes) = measure_retained(f);
    (out, bytes.max(0) as u128)
}

#[test]
fn strbuf_try_push_admits_doubling_reallocation_peak() {
    let tight = MemoryBudget::with_cap_and_quantum(64, 1);
    let mut res = tight.try_reserve(0, "strbuf").unwrap();
    let mut builder = FundedStrBuilder::try_with_capacity(0, 0, &mut res).unwrap();
    assert!(builder.try_push("ab").is_ok());
    let huge = "x".repeat(128);
    let err = builder.try_push(&huge);
    assert!(matches!(err, Err(VolasError::Memory(_))));
    drop(builder);
    drop(res);
    assert_eq!(tight.report().reserved_bytes, 0);
}

#[test]
fn hashtable_bytes_and_owner_pricing_constants() {
    // weaken-guard: allow AR7-19 HashMapLayout deleted under AR7-03; verify ReservationHashMap allocation & reclamation
    let budget = MemoryBudget::tracked_with_quantum(1);
    let empty_map =
        ReservationHashMap::<u64, u64>::try_with_capacity(0, &budget, "hash table test").unwrap();
    assert_eq!(budget.report().reserved_bytes, 0);
    drop(empty_map);
    let map1 =
        ReservationHashMap::<u64, u64>::try_with_capacity(1, &budget, "hash table test").unwrap();
    let bytes1 = budget.report().reserved_bytes;
    assert!(bytes1 > 0);
    let map16 =
        ReservationHashMap::<u64, u64>::try_with_capacity(16, &budget, "hash table test").unwrap();
    assert!(budget.report().reserved_bytes > bytes1);
    drop((map1, map16));
    assert_eq!(budget.report().reserved_bytes, 0);

    let idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    assert_eq!(idx.slice_bytes(0, idx.len()), 24);
}

#[test]
fn hashset_u8_measured_allocation_matches_hashset_table_bytes() {
    use volas_core::{SeededHashBuilder, SeededHashSet};

    for &size in &[0usize, 1, 2, 3, 4, 7, 8, 14, 15, 32] {
        let (set_u8, bytes_u8) = measure_resident_heap(|| {
            SeededHashSet::<u8>::with_capacity_and_hasher(size, SeededHashBuilder::default())
        });
        drop(set_u8);

        let budget = MemoryBudget::tracked_with_quantum(1);
        let set = ReservationHashSet::<u8>::try_with_capacity(size, &budget, "hashset u8").unwrap();
        assert_eq!(
            u128::from(budget.report().reserved_bytes),
            bytes_u8,
            "ReservationHashSet<u8> ledger debit mismatch for size={size}"
        );
        drop(set);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn seeded_hashmap_measured_allocation_equals_hashmap_table_bytes() {
    use volas_core::{SeededHashBuilder, SeededHashMap};

    for &size in &[0usize, 1, 3, 4, 7, 8, 14, 15, 32, 64, 128, 1000] {
        let (map_u64, bytes_u64) = measure_resident_heap(|| {
            SeededHashMap::<u64, u64>::with_capacity_and_hasher(size, SeededHashBuilder::default())
        });
        drop(map_u64);
        let b1 = MemoryBudget::tracked_with_quantum(1);
        let rmap_u64 =
            ReservationHashMap::<u64, u64>::try_with_capacity(size, &b1, "map u64").unwrap();
        assert_eq!(
            u128::from(b1.report().reserved_bytes),
            bytes_u64,
            "ReservationHashMap<u64, u64> measured allocation mismatch for size={size}"
        );
        drop(rmap_u64);
        assert_eq!(b1.report().reserved_bytes, 0);

        let (map_str, bytes_str) = measure_resident_heap(|| {
            SeededHashMap::<String, usize>::with_capacity_and_hasher(
                size,
                SeededHashBuilder::default(),
            )
        });
        drop(map_str);
        let b2 = MemoryBudget::tracked_with_quantum(1);
        let rmap_str =
            ReservationHashMap::<String, usize>::try_with_capacity(size, &b2, "map str").unwrap();
        assert_eq!(
            u128::from(b2.report().reserved_bytes),
            bytes_str,
            "ReservationHashMap<String, usize> measured allocation mismatch for size={size}"
        );
        drop(rmap_str);
        assert_eq!(b2.report().reserved_bytes, 0);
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
    let budget = MemoryBudget::tracked();

    let ro = df.slice_rows_funded(1, 3, SliceMode::ReadOnly, &budget).unwrap();
    assert_eq!(ro.height(), 2);
    assert_eq!(ro.column("a").unwrap().as_f64(), Some(&[2.0, 3.0][..]));
    assert_eq!(ro.column("b").unwrap().as_f64(), Some(&[20.0, 30.0][..]));

    let mut live = df.slice_rows_funded(1, 3, SliceMode::LiveAppend, &budget).unwrap();
    assert_eq!(live.height(), 2);
    let extra = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![5.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Int64(vec![3].into())).unwrap()),
    )
    .unwrap();
    live.append_in_window_funded(&extra, 0, 0, &budget).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.column("a").unwrap().as_f64(), Some(&[2.0, 3.0, 5.0][..]));
}

#[test]
fn dataframe_and_index_allocated_bytes_cover_doubled_capacity_after_appends() {
    const SHELL_ALLOWANCE: u128 = 4096;

    // 1. DataFrame with Datetime index and 3 columns appended past a power-of-two boundary
    //    (1026 rows -> geometric doubling to capacity 2048).
    let (df, resident_heap) = measure_resident_heap(|| {
        let b = MemoryBudget::tracked();
        let idx = Index::from_column_tz_funded(&Column::datetime(vec![0]).unwrap(), Tz::Utc, &b).unwrap();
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
                Index::from_column_tz_funded(&Column::datetime(vec![i * 1_000_000_000]).unwrap(), Tz::Utc, &b)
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
            df.append_in_window_funded(&row, 0, 0, &b).unwrap();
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
    let budget = MemoryBudget::tracked_with_quantum(1);
    let sliced = frame.slice_rows_funded(0, ROWS, SliceMode::ReadOnly, &budget).unwrap();
    assert_eq!(logical_frame_bytes(&sliced), BYTES);
    let reserved = u128::from(budget.report().reserved_bytes);
    assert!((BYTES..BYTES * 2).contains(&reserved), "readonly slab charged {reserved} bytes (expected ~{BYTES})");
    assert_eq!(sliced.column("value19").unwrap().as_f64().unwrap()[499], 518.0);
    drop(sliced);
    assert_eq!(budget.report().reserved_bytes, 0);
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
            let keepalive = KeepAlive::try_new(
                Arc::clone(&guard),
                MemoryHold::empty(),
                LeaseBag::empty(),
                "foreign test",
            )
            .unwrap();
            // SAFETY: The guard keeps all ranges initialized and immutable.
            let buffer = unsafe {
                volas_core::Buffer::try_from_foreign_excluded(
                    NonNull::from(&data[0]),
                    data.len(),
                    keepalive,
                )
                .unwrap()
            };
            Column::from_f64_buffer(buffer, Validity::dense()).unwrap()
        }).collect();
        DataFrame::new((0..WIDTH).map(|i| format!("foreign{i}")).collect(), columns, None).unwrap()
    };

    let mut probe_frame = make_frame();
    assert_eq!(allocated_frame_bytes(probe_frame.columns(), Some(probe_frame.index())), 80_000);
    // M10 contract: excluded external producer buffers charge 0 payload bytes on admit_on.
    let probe_b = MemoryBudget::tracked_with_quantum(1);
    probe_frame.admit_on(&probe_b, "foreign excluded").unwrap();
    let excluded_reserved = probe_b.report().reserved_bytes;
    assert!(excluded_reserved < 80_000);
    drop(probe_frame);
    assert_eq!(probe_b.report().reserved_bytes, 0);

    // A try_from_foreign_tracked buffer charges its chargeable_bytes on serving admission
    // and refuses under a cap below payload_bytes.
    let payload_bytes = (ROWS * size_of::<f64>()) as u64;
    let source = MemoryBudget::tracked_with_quantum(1);
    let owned_col = {
        let res = source.try_reserve(u128::from(payload_bytes), "foreign tracked").unwrap();
        let data = &guard[0..ROWS];
        let keepalive = KeepAlive::try_new(
            Arc::clone(&guard),
            MemoryHold::empty(),
            LeaseBag::empty(),
            "foreign tracked",
        )
        .unwrap();
        // SAFETY: `guard` keeps `data` initialized and immutable; `res` funds `payload_bytes`.
        let buffer = unsafe {
            volas_core::Buffer::try_from_foreign_tracked(
                NonNull::from(&data[0]),
                data.len(),
                keepalive,
                res,
                payload_bytes,
            )
            .unwrap()
        };
        Column::from_f64_buffer(buffer, Validity::dense()).unwrap()
    };
    let mut owned_frame = DataFrame::new(vec!["owned".into()], vec![owned_col], None).unwrap();
    let owned_needed = owned_frame.admit_storage_bytes() as u64;
    assert!(owned_needed > payload_bytes);
    let owned_tight = MemoryBudget::with_cap_and_quantum(owned_needed - 1, 1);
    assert!(matches!(owned_frame.admit_on(&owned_tight, "foreign owned"), Err(VolasError::Memory(_))));
    assert_eq!(owned_tight.report().reserved_bytes, 0);

    let owned_serving = MemoryBudget::tracked_with_quantum(1);
    owned_frame.admit_on(&owned_serving, "foreign owned").unwrap();
    assert_eq!(owned_serving.report().reserved_bytes, owned_needed);
    drop(owned_frame);
    assert_eq!(owned_serving.report().reserved_bytes, 0);
    assert_eq!(source.report().reserved_bytes, 0);
}

#[test]
fn identity_census_uses_inline_storage_for_narrow_frames() {
    for width in [32, 33, 65] {
        let columns: Vec<_> = (0..width).map(|i| Column::f64(vec![i as f64])).collect();
        let names = (0..width).map(|i| format!("value_{i}")).collect();
        let mut frame = DataFrame::new(names, columns, None).unwrap();
        let mut holder = frame.try_clone().unwrap();
        for (left, right) in frame.columns().iter().zip(holder.columns()) {
            assert_eq!(left.as_f64().unwrap().as_ptr(), right.as_f64().unwrap().as_ptr());
        }
        let admit_budget = MemoryBudget::tracked_with_quantum(1);
        frame.admit_on(&admit_budget, "frame").unwrap();
        let after_frame = u128::from(admit_budget.report().reserved_bytes);
        let expected = width as u128 * 8;
        assert!(after_frame >= expected);
        holder.admit_on(&admit_budget, "holder").unwrap();
        // Shared columns are not double-charged when holder is admitted on the same budget.
        let added = u128::from(admit_budget.report().reserved_bytes) - after_frame;
        assert!(added < expected + (width as u128) * (size_of::<Column>() as u128) + 1024);
        let bytes = (
            allocated_frame_bytes(frame.columns(), Some(frame.index())),
            allocated_frame_bytes(holder.columns(), Some(holder.index())),
            allocated_union_bytes([&frame, &holder]),
        );
        assert_eq!(bytes, (expected, expected, expected));
        let budget = MemoryBudget::with_cap_and_quantum((expected * 2) as u64, 1);
        let first = budget.try_reserve(expected, "first holder").unwrap();
        let second = budget.try_reserve(expected, "second holder").unwrap();
        assert_eq!(u128::from(budget.report().reserved_bytes), expected * 2);
        drop(first);
        assert_eq!(u128::from(budget.report().reserved_bytes), expected);
        drop(second);
        assert_eq!(budget.report().reserved_bytes, 0);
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
        let mut frame = DataFrame::new((0..WIDTH).map(|pos| format!("c{pos}")).collect(), columns, Some(index)).unwrap();
        let before = frame.try_clone().unwrap();
        assert_eq!((frame.height(), frame.width()), (2, WIDTH));
        let tight = MemoryBudget::with_cap_and_quantum(expected_capacity as u64 - 1, 1);
        let refused = frame.admit_on(&tight, "wide frame");
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert_eq!(allocated_frame_bytes(frame.columns(), Some(frame.index())), expected_capacity);
        assert_eq!(allocated_union_bytes([&frame, &before]), expected_capacity);
        assert_eq!(logical_frame_bytes(&frame), expected_logical);
        assert!(frame.equals(&before));
    }).unwrap().join().unwrap();
}

#[test]
fn identity_workspace_allocator_refusal_preserves_the_frame_and_ledger() {
    let mut frame = DataFrame::new(
        (0..33).map(|col| format!("c{col}")).collect(),
        (0..33).map(|col| Column::i64(vec![col, -1])).collect(),
        None,
    ).unwrap();
    let snapshot = frame.try_clone().unwrap();
    let expected = 33 * 2 * size_of::<i64>() as u128;
    let tight = MemoryBudget::with_cap_and_quantum(expected as u64 - 1, 1);
    let refused = frame.admit_on(&tight, "frame");
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(tight.report().reserved_bytes, 0);
    let clone_budget = MemoryBudget::tracked_with_quantum(1);
    let (clone_res, fired) = allocation::refuse_next_layout(33 * size_of::<Column>(), align_of::<Column>(), || {
        frame.try_clone_funded(&clone_budget)
    });
    assert!(fired);
    assert!(matches!(clone_res, Err(VolasError::Memory(_))));
    assert_eq!(clone_budget.report().reserved_bytes, 0);
    assert_eq!(allocated_frame_bytes(frame.columns(), None), expected);
    assert!(frame.equals(&snapshot));
}

#[test]
fn thirty_three_aliases_of_one_word_never_spill_the_identity_census() {
    let word = Column::i64(vec![17]);
    let mut frame = DataFrame::new((0..33).map(|i| format!("alias{i}")).collect(), vec![word; 33], None).unwrap();
    let mut distinct = DataFrame::new(
        (0..33).map(|i| format!("alias{i}")).collect(),
        (0..33).map(|_| Column::i64(vec![17])).collect(),
        None,
    ).unwrap();
    let alias_budget = MemoryBudget::tracked_with_quantum(1);
    frame.admit_on(&alias_budget, "alias").unwrap();
    let distinct_budget = MemoryBudget::tracked_with_quantum(1);
    distinct.admit_on(&distinct_budget, "distinct").unwrap();
    assert!(
        distinct_budget.report().reserved_bytes - alias_budget.report().reserved_bytes >= 32 * 8,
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
    // 1. A frame derived via `same_schema_funded` on a foreign ledger holds
    //    active serving leases for its shared schema & index until the derived
    //    frame drops, then refunds to 0 even while the source lives.
    let source = DataFrame::new(
        vec!["price".into(), "volume".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::i64(vec![10, 20, 30, 40])],
        Some(Index::new(Some("long_index_name_for_v02".into()), IndexKind::Int64(vec![1, 2, 3, 4].into())).unwrap()),
    )
    .unwrap();

    let foreign_b = MemoryBudget::tracked_with_quantum(1);
    let derived = {
        let mut res = foreign_b.try_reserve(0, "derived cols").unwrap();
        let mut cols = try_alloc_exact_vec::<Column>(2, &mut res, "derived cols").unwrap();
        cols.push(Column::f64(vec![10.0, 20.0, 30.0, 40.0]));
        cols.push(Column::i64(vec![1, 2, 3, 4]));
        let cols_bytes = (cols.capacity() * size_of::<Column>()) as u64;
        let cols_hold = res.carve_retained(cols_bytes, "derived cols").unwrap().into_hold().unwrap();
        drop(res);
        source
            .same_schema_funded(cols, cols_hold, source.index().clone(), &foreign_b)
            .unwrap()
    };
    let reserved_while_live = foreign_b.report().reserved_bytes;
    assert!(
        reserved_while_live > 0,
        "derived frame must hold foreign schema/index leases while live"
    );
    drop(derived);
    assert_eq!(
        foreign_b.report().reserved_bytes,
        0,
        "dropping derived frame must release all foreign leases while source lives"
    );
    assert_eq!(source.height(), 4);

    // 2. Exclusive compaction replaces SharedIndex via `compact_tail_funded`
    //    and admits the new index name capacity on the caller's ledger.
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
    let compact_b = MemoryBudget::tracked_with_quantum(1);
    exclusive
        .compact_tail_funded(2, 4, new_index, &compact_b)
        .unwrap();
    assert_eq!(exclusive.height(), 2);
    assert_eq!(exclusive.index().name(), Some(long_name.as_str()));
    assert!(
        compact_b.report().reserved_bytes >= long_name.len() as u64,
        "exclusive compaction must debit the new index name capacity, got {}",
        compact_b.report().reserved_bytes
    );
    drop(exclusive);
    assert_eq!(compact_b.report().reserved_bytes, 0);
}

#[test]
fn from_admitted_parts_funded_transfers_names_without_double_charge() {
    // Regression test (V-09): transferring funded names via
    // `try_from_funded_parts_with_funded_names` keeps holds alive and reclaims on drop.
    let budget = MemoryBudget::tracked_with_quantum(1);
    let long_a = "col_alpha_".repeat(32);
    let long_b = "col_beta__".repeat(32);
    let name_payload = (long_a.len() + long_b.len()) as u64;

    let frame = {
        let mut res = budget.try_reserve(0, "funded parts").unwrap();
        let mut names = try_alloc_exact_vec::<String>(2, &mut res, "funded parts").unwrap();
        for text in [&long_a, &long_b] {
            let mut s = try_alloc_exact_string(text.len(), &mut res, "funded parts").unwrap();
            s.push_str(text);
            names.push(s);
        }
        let mut cols = try_alloc_exact_vec::<Column>(2, &mut res, "funded parts").unwrap();
        cols.push(Column::i64(vec![1, 2]));
        cols.push(Column::i64(vec![3, 4]));
        let cols_bytes = (cols.capacity() * size_of::<Column>()) as u64;
        let cols_hold = res.carve_retained(cols_bytes, "funded parts").unwrap().into_hold().unwrap();
        let idx = volas_core::index::SharedIndex::try_new_funded(Index::positional(2).unwrap()).unwrap();
        DataFrame::try_from_funded_parts_with_funded_names(names, cols, cols_hold, idx, Some(2), &mut res, &budget)
            .unwrap()
    };
    let report = budget.report();
    assert!(report.reserved_bytes >= name_payload);
    assert_eq!(frame.names(), &[long_a, long_b]);
    drop(frame);
    assert_eq!(budget.report().reserved_bytes, 0);
}
