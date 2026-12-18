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
    let tight = MemoryBudget::with_cap(Some(64));
    assert!(builder.try_push_in_budget("ab", &tight, builder.capacity_bytes()).is_ok());
    let huge = "x".repeat(128);
    let err = builder.try_push_in_budget(&huge, &tight, builder.capacity_bytes());
    assert!(matches!(err, Err(VolasError::Memory(_))));
}

#[test]
fn hashtable_bytes_and_owner_pricing_constants() {
    let budget = MemoryBudget::host_default();
    let ws = budget.workspace("hash table test");
    let empty_map = ws.hash_map::<u64, u64>(0).unwrap();
    assert_eq!(budget.report().committed_bytes, 0);
    drop(empty_map);
    let map1 = ws.hash_map::<u64, u64>(1).unwrap();
    let bytes1 = budget.report().committed_bytes;
    assert_eq!(bytes1, 4 * (size_of::<(u64, u64)>() as u128 + 1) + 16);
    let map16 = ws.hash_map::<u64, u64>(16).unwrap();
    assert!(budget.report().committed_bytes > bytes1);
    drop((map1, map16));
    assert_eq!(budget.report().committed_bytes, 0);

    let idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    assert_eq!(idx.slice_bytes(0, idx.len()), 24);
}

#[test]
fn dataframe_slice_rows_supports_read_only_and_live_append_modes() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::f64(vec![10.0, 20.0, 30.0, 40.0])],
        None,
    )
    .unwrap();

    let ro = df.slice_rows_in_budget(1, 3, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(ro.height(), 2);
    assert_eq!(ro.column("a").unwrap().as_f64(), Some(&[2.0, 3.0][..]));
    assert_eq!(ro.column("b").unwrap().as_f64(), Some(&[20.0, 30.0][..]));

    let mut live = df.slice_rows_in_budget(1, 3, SliceMode::LiveAppend, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(live.height(), 2);
    let extra = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![5.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Int64(vec![3].into())).unwrap()),
    )
    .unwrap();
    live.append(&extra).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.column("a").unwrap().as_f64(), Some(&[2.0, 3.0, 5.0][..]));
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
    let mut budget = MemoryBudget::host_default();
    let sliced = frame.slice_rows_in_budget(0, ROWS, SliceMode::ReadOnly, &mut budget).unwrap();
    assert_eq!(logical_frame_bytes(&sliced), BYTES);
    let committed = budget.report().committed_bytes;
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
    let columns = (0..WIDTH).map(|col| {
        let data = &guard[col * ROWS..(col + 1) * ROWS];
        // SAFETY: The guard keeps all ranges initialized and immutable.
        let buffer = unsafe {
            volas_core::Buffer::from_foreign(NonNull::from(&data[0]), data.len(), guard.clone())
        };
        Column::from_f64_buffer(buffer, Validity::dense()).unwrap()
    }).collect();
    let frame = DataFrame::new((0..WIDTH).map(|i| format!("foreign{i}")).collect(), columns, None).unwrap();
    assert_eq!(allocated_frame_bytes(frame.columns(), Some(frame.index())), 80_000);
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
        let mut admit_budget = MemoryBudget::host_default();
        let mut scope = admit_budget.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
        let after_frame = admit_budget.report().committed_bytes;
        let expected = width as u128 * 8;
        assert!(after_frame >= expected);
        let mut scope2 = admit_budget.scope();
        holder.admit_storage_in(&mut scope2).unwrap();
        scope2.commit();
        // Shared columns are not double-charged when holder is admitted on the same budget.
        let added = admit_budget.report().committed_bytes - after_frame;
        assert!(added < expected + (width as u128) * (size_of::<Column>() as u128) + 1024);
        let bytes = (
            allocated_frame_bytes(frame.columns(), Some(frame.index())),
            allocated_frame_bytes(holder.columns(), Some(holder.index())),
            allocated_union_bytes([&frame, &holder]),
        );
        assert_eq!(bytes, (expected, expected, expected));
        let mut budget = MemoryBudget::with_cap(Some((expected * 2) as u64));
        let scope = budget.scope();
        let first = scope.workspace("first holder").reserve(1, expected).unwrap();
        let second = scope.workspace("second holder").reserve(1, expected).unwrap();
        scope.commit();
        assert_eq!(budget.committed(), expected * 2);
        drop(first);
        assert_eq!(budget.committed(), expected);
        drop(second);
        assert_eq!(budget.committed(), 0);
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
        let mut probe = MemoryBudget::host_default();
        {
            let mut scope = probe.scope();
            frame.admit_storage_in(&mut scope).unwrap();
            scope.commit();
        }
        let needed = probe.report().committed_bytes;
        assert!(needed >= expected_capacity);
        let mut tight = MemoryBudget::with_cap(Some(needed as u64 - 1));
        let refused = {
            let mut scope = tight.scope();
            frame.admit_storage_in(&mut scope)
        };
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert_eq!(tight.report().committed_bytes, 0);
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
    let mut probe = MemoryBudget::host_default();
    {
        let mut scope = probe.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    let needed = probe.report().committed_bytes;
    assert!(needed >= expected);
    let mut tight = MemoryBudget::with_cap(Some(needed as u64 - 1));
    let refused = {
        let mut scope = tight.scope();
        frame.admit_storage_in(&mut scope)
    };
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(tight.report().committed_bytes, 0);
    let mut clone_budget = MemoryBudget::host_default();
    let (clone_res, fired) = allocation::refuse_next_layout(33 * size_of::<Column>(), align_of::<Column>(), || {
        frame.try_clone_in_budget(&mut clone_budget)
    });
    assert!(fired);
    assert!(matches!(clone_res, Err(VolasError::Memory(_))));
    assert_eq!(clone_budget.report().committed_bytes, 0);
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
    let mut alias_budget = MemoryBudget::host_default();
    {
        let mut scope = alias_budget.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    let mut distinct_budget = MemoryBudget::host_default();
    {
        let mut scope = distinct_budget.scope();
        distinct.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert!(
        distinct_budget.report().committed_bytes - alias_budget.report().committed_bytes >= 32 * 8,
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
