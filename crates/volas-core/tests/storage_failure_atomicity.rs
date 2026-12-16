//! Failed or abandoned storage reservations preserve the published frame.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use volas_core::{
    CellWrite, Column, DataFrame, Index, IndexKind, Label, MemoryBudget, Tz, Validity, VolasError,
};
thread_local! {
    static FAIL_EXACT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static FAIL_LARGE: Cell<usize> = const { Cell::new(0) };
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static LARGEST_ALIGN: Cell<usize> = const { Cell::new(0) };
    static WORD_COPIES: Cell<usize> = const { Cell::new(0) };
}
fn record(size: usize, align: usize) {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        if size > LARGEST.get() {
            LARGEST.set(size);
            LARGEST_ALIGN.set(align);
        }
        if size == SHARED_WORD_BYTES { WORD_COPIES.with(|n| n.set(n.get() + 1)); }
    }
}
fn start_recording() {
    ALLOCATIONS.with(|n| n.set(0));
    LARGEST.with(|n| n.set(0));
    WORD_COPIES.with(|n| n.set(0));
    TRACK.with(|n| n.set(true));
}
fn stop_recording() -> (usize, usize) {
    TRACK.with(|n| n.set(false));
    (ALLOCATIONS.with(Cell::get), LARGEST.with(Cell::get))
}
struct FailReservation;
fn fail(size: usize, align: usize) -> bool {
    if FAIL_EXACT.try_with(|wanted| {
        if wanted.get() == Some((size, align)) { wanted.set(None); true } else { false }
    }).unwrap_or(false) {
        return true;
    }
    if size < 65536 { return false; }
    FAIL_LARGE.try_with(|left| {
        let n = left.get();
        if n == 0 { return false; }
        left.set(n - 1);
        n == 1
    }).unwrap_or(false)
}
unsafe impl GlobalAlloc for FailReservation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), layout.align());
        if fail(layout.size(), layout.align()) { ptr::null_mut() } else { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size, layout.align());
        if fail(size, layout.align()) { ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), layout.align());
        if fail(layout.size(), layout.align()) { ptr::null_mut() } else { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { System.dealloc(ptr, layout); }
}
#[global_allocator]
static ALLOCATOR: FailReservation = FailReservation;

#[test]
fn cell_write_cow_reservation_failure_preserves_frame() {
    let mut target = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.; 8192]), Column::f64(vec![2.; 8192])],
        None,
    )
    .unwrap();
    let before = target.clone();

    // Fixed-width copy for col 0 succeeds first; col 1 fails second inside check_writes.
    FAIL_LARGE.with(|n| n.set(2));
    let result = target
        .check_writes(vec![
            CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![9.]) },
            CellWrite { col: 1, rows: vec![0], values: Column::f64(vec![8.]) },
        ], &mut volas_core::MemoryBudget::host_default())
        .map(|_| ());
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(matches!(result, Err(VolasError::Memory(_))), "got {result:?}");
    assert!(target.equals(&before));

    // Once checked, CellWrites::land commits with zero allocations.
    let writes = target
        .check_writes(vec![
            CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![9.]) },
            CellWrite { col: 1, rows: vec![0], values: Column::f64(vec![8.]) },
        ], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    start_recording();
    writes.land();
    let (allocations, _) = stop_recording();
    assert_eq!(allocations, 0, "CellWrites::land must not allocate after check_writes");
    assert_eq!(target.column("a").unwrap().get_f64(0), 9.0);
    assert_eq!(target.column("b").unwrap().get_f64(0), 8.0);
}

#[test]
fn dropping_prepared_rows_refunds_growth_and_preserves_capacity_and_labels() {
    let frame = |label, value| {
        DataFrame::new(
            vec!["value".into()],
            vec![Column::i64(vec![value])],
            Some(Index::new(None, IndexKind::Int64(vec![label].into())).unwrap()),
        ).unwrap()
    };
    let mut target = frame(10, 15);
    let incoming = frame(20, 25);
    let old_values = target.columns()[0].as_i64().unwrap().as_ptr();
    let mut budget = volas_core::MemoryBudget::with_cap(Some(128));
    let plan = target.index().admit_input(incoming.index()).unwrap().row_plan(0, 0).unwrap();
    let prepared = target.prepare_row_append(&incoming, true, plan, &mut budget).unwrap();
    assert_eq!(budget.committed(), 64);
    drop(prepared);
    assert_eq!(budget.committed(), 0);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 16);
    assert_eq!(target.columns()[0].as_i64().unwrap().as_ptr(), old_values);
    assert_eq!(target.columns()[0].as_i64().unwrap(), [15]);
    assert_eq!(target.index().label_at(0), Label::I64(10));

    let plan = target.index().admit_input(incoming.index()).unwrap().row_plan(0, 0).unwrap();
    target.prepare_row_append(&incoming, true, plan, &mut budget).unwrap().land();
    assert_eq!(target.columns()[0].as_i64().unwrap(), [15, 25]);
    assert_eq!(target.index().label_at(1), Label::I64(20));
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 64);
}

#[test]
fn zero_payload_growth_releases_old_utf8_value_and_label_capacity() {
    let text = |label, value: String| {
        DataFrame::new(
            vec!["text".into()],
            vec![Column::str(vec![value])],
            Some(Index::new(None, IndexKind::Datetime(vec![label].into(), Tz::Utc)).unwrap()),
        ).unwrap()
    };
    let mut source = text(0, "x".repeat(5000));
    source.append(&text(0, String::new())).unwrap();
    let mut sibling = source.try_clone().unwrap();
    sibling.append(&text(1, "x".into())).unwrap();
    drop(sibling);
    let mut draft = source.try_clone().unwrap();
    let incoming = text(1, String::new());
    let layout = draft.row_growth_layout_in_budget(&incoming, false, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(layout.retained_bytes, 64);
    assert!(layout.peak_bytes >= 5000 + 64);
    draft.append(&incoming).unwrap();
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            draft.columns(), Some(draft.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 64);
    assert_eq!(source.columns()[0].allocated_bytes() - draft.columns()[0].allocated_bytes(), 5000);
    assert_eq!(draft.columns()[0].str_at(0), Some(""));
    assert_eq!(draft.columns()[0].str_at(1), Some(""));

    let indexed = |labels, values| {
        DataFrame::new(
            vec!["value".into()],
            vec![Column::f64(values)],
            Some(Index::new(None, IndexKind::Str(labels)).unwrap()),
        ).unwrap()
    };
    let reserved = volas_core::StrBufferBuilder::try_with_total(0, 5000).unwrap().finish();
    let original = indexed(reserved, vec![]);
    let mut sibling = original.try_clone().unwrap();
    sibling.append(&indexed(volas_core::StrBuffer::from_vec(vec!["abc".into()]), vec![1.0])).unwrap();
    drop(sibling);

    let incoming = indexed(volas_core::StrBuffer::from_vec(vec![String::new()]), vec![2.0]);
    let mut draft = original.try_clone().unwrap();
    let layout = draft.row_growth_layout_in_budget(&incoming, false, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(layout.retained_bytes, 64);
    assert_eq!(layout.peak_bytes, 5000 + 8 + 64);
    draft.append(&incoming).unwrap();
    assert_eq!(draft.index().allocated_bytes(), 32);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            draft.columns(), Some(draft.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), 64);
    assert_eq!(original.index().allocated_bytes(), 5008);
    assert_eq!(draft.index().label_at(0), Label::Str(String::new()));
}

const SHARED_WORD_BYTES: usize = 2_056;

#[test]
fn last_row_replacement_prepares_each_changed_shared_validity_buffer() {
    const ROWS: usize = 16_385;
    assert_eq!(SHARED_WORD_BYTES, ROWS.div_ceil(64) * size_of::<u64>());
    for (width, flip) in [(1usize, false), (1, true), (2, true)] {
        let mask = Validity::from_valid_iter(ROWS, (0..ROWS).map(|row| row != 1)).unwrap();
        let source = Column::i64_with(vec![3; ROWS], mask).unwrap();
        let names: Vec<_> = (0..width).map(|pos| format!("value_{pos}")).collect();
        let mut target = DataFrame::new(
            names.clone(), vec![source; width],
            Some(Index::new(None, IndexKind::Datetime((0..ROWS as i64).collect::<Vec<_>>().into(), Tz::Utc)).unwrap()),
        ).unwrap();
        let snapshot = target.try_clone().unwrap();
        let incoming = DataFrame::new(
            names, vec![Column::i64_from_options([(!flip).then_some(9)]); width],
            Some(Index::new(None, IndexKind::Datetime(vec![ROWS as i64 - 1].into(), Tz::Utc)).unwrap()),
        ).unwrap();
        let value_bytes = ROWS * size_of::<i64>();
        let mask_bytes = SHARED_WORD_BYTES;
        let copies = if flip { width } else { 0 };
        let growth = (width * value_bytes + copies * mask_bytes) as u64;
        let initial = (2 * value_bytes + mask_bytes) as u128;
        let mut short = MemoryBudget::with_cap(Some(growth - 1));
        let layout = target.row_growth_layout_in_budget(&incoming, true, &mut short).unwrap();
        assert_eq!(layout.peak_bytes, initial + u128::from(growth));
        start_recording();
        let refused = target.append_in_window(&incoming, 0, 0, &mut short);
        let (_, largest) = stop_recording();
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert!(largest < SHARED_WORD_BYTES);
        assert_eq!(short.committed(), 0);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), initial);
        assert!(target.equals(&snapshot));

        let mut exact = MemoryBudget::with_cap(Some(growth));
        let (rows, leads, plan) = target.plan_append_in_window(&incoming, 0, 0, &mut exact).unwrap();
        start_recording();
        let prepared = target.prepare_row_append(&rows, leads, plan, &mut exact).unwrap();
        stop_recording();
        assert_eq!(WORD_COPIES.with(Cell::get), copies);
        assert_eq!(exact.committed(), u128::from(growth));
        start_recording();
        prepared.land();
        assert_eq!(stop_recording(), (0, 0));
        let retained_masks = if flip { width * mask_bytes } else { mask_bytes };
        let retained = ((width + 1) * value_bytes + retained_masks) as u128;
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), retained);
        assert_eq!(layout.retained_bytes, retained);
        assert_eq!(exact.committed(), u128::from(growth));
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            snapshot.columns(), Some(snapshot.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), initial);
        assert_eq!(snapshot.index().label_at(ROWS - 1), target.index().label_at(ROWS - 1));
        for (old, new) in snapshot.columns().iter().zip(target.columns()) {
            assert!(old.is_valid(ROWS - 1));
            assert!(!old.is_valid(1));
            assert_eq!(old.as_i64().unwrap()[ROWS - 1], 3);
            assert_eq!(new.is_valid(ROWS - 1), !flip);
            assert!(!new.is_valid(1));
            if !flip {
                assert_eq!(new.as_i64().unwrap()[ROWS - 1], 9);
            }
        }
    }
}


fn refuse<T>(size: usize, align: usize, run: impl FnOnce() -> T) -> T {
    assert_eq!(FAIL_EXACT.replace(Some((size, align))), None);
    let result = run();
    assert_eq!(FAIL_EXACT.replace(None), None, "the requested layout was not attempted");
    result
}

#[test]
fn schema_directory_reservation_failure_is_reported_before_frame_creation() {
    // Measure the standard table's layout independently of frame construction.
    let mut directory = std::collections::HashMap::<String, usize>::new();
    start_recording();
    directory.try_reserve(33).unwrap();
    let (calls, directory_bytes) = stop_recording();
    assert_eq!(calls, 1);
    let directory_align = LARGEST_ALIGN.get();
    let parts = || {
        let names = (0..33).map(|n| format!("column_{n}")).collect::<Vec<_>>();
        let columns = (0..33).map(|n| Column::i64(vec![n])).collect::<Vec<_>>();
        (names, columns)
    };
    let (names, columns) = parts();
    assert!(matches!(
        refuse(directory_bytes, directory_align, || DataFrame::new(names, columns, None)),
        Err(VolasError::Memory(message)) if message == "cannot reserve 33 frame schema directory",
    ));
    let (names, columns) = parts();
    let frame = DataFrame::new(names, columns, None).unwrap();
    assert_eq!(frame.height(), 1);
    assert_eq!(frame.width(), 33);
    assert_eq!(frame.index().to_i64_labels().unwrap(), [0]);
    assert_eq!(frame.column("column_32").unwrap().as_i64().unwrap(), [32]);
}

#[test]
fn a_census_spills_at_the_thirty_third_distinct_identity_and_refunds_scratch() {
    let columns = (0..33).map(|i| Column::i64(vec![i])).collect::<Vec<_>>();
    let index = Index::positional(1).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));
    assert_eq!(DataFrame::allocated_storage_bytes_in_budget(&columns[..32], Some(&index), &mut zero).unwrap(), 256);
    assert_eq!(DataFrame::allocated_storage_bytes_in_budget(columns[..32].iter().chain(&columns[..1]), Some(&index), &mut zero).unwrap(), 256);
    assert!(matches!(DataFrame::allocated_storage_bytes_in_budget(&columns[..], Some(&index), &mut zero), Err(VolasError::Memory(message))
        if message.contains("frame storage identities") && message.contains("memory budget")));
    assert_eq!(zero.committed(), 0);

    let mut budget = MemoryBudget::with_cap(Some(4096));
    start_recording();
    let wide = DataFrame::allocated_storage_bytes_in_budget(&columns[..], Some(&index), &mut budget);
    let (calls, table_bytes) = stop_recording();
    assert_eq!(wide.unwrap(), 264);
    assert_eq!(calls, 1);
    assert_eq!(budget.committed(), 0);
    let table_align = LARGEST_ALIGN.get();
    assert!(matches!(refuse(table_bytes, table_align, || {
        DataFrame::allocated_storage_bytes_in_budget(&columns[..], Some(&index), &mut budget)
    }), Err(VolasError::Memory(message)) if message == "cannot reserve 33 frame storage identities"));
    assert_eq!(budget.committed(), 0);
    assert_eq!(DataFrame::allocated_storage_bytes_in_budget(&columns[..], Some(&index), &mut budget).unwrap(), 264);
}

#[test]
fn gather_settles_only_the_sixteen_retained_value_and_label_bytes() {
    let column = Column::i64_from_options([None, Some(10), Some(11)]);
    let index = Index::new(None, IndexKind::Int64(vec![1, 3, 7].into())).unwrap();
    let source = DataFrame::new(vec!["value".into()], vec![column], Some(index)).unwrap();
    let mut short = MemoryBudget::with_cap(Some(24));
    assert!(matches!(source.take_in_budget(&[1], &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let mut budget = MemoryBudget::with_cap(Some(24 + size_of::<Column>() as u64));
    let out = source.take_in_budget(&[1], &mut budget).unwrap();
    assert_eq!(out.index().to_i64_labels().unwrap(), [3]);
    assert_eq!(out.height(), 1);
    assert_eq!(out.columns()[0].as_i64().unwrap(), [10]);
    assert!(out.columns()[0].is_valid(0));
    assert_eq!(budget.committed(), 16);
}

#[test]
fn narrow_and_text_cell_preparation_refunds_on_refusal_and_abandon() {
    let make = || DataFrame::new(
        vec!["narrow".into(), "text".into()],
        vec![Column::i32(vec![1, 2, 3]), Column::str(vec!["a".into(), "b".into(), "c".into()])],
        None,
    ).unwrap();
    for text in [false, true] {
        let mut target = make();
        let held = target.clone();
        let col = usize::from(text);
        let writes = || vec![CellWrite {
            col, rows: vec![1],
            values: if text { Column::str(vec!["replacement".into()]) } else { Column::i32(vec![9]) },
        }];
        let baseline = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(4096));
        let resident = volas_core::MemoryReservation::try_reserve(&mut budget, 3, baseline, "current frame").unwrap();
        let storage = target.columns()[col].storage_identity();
        let (bytes, alignment) = if text { (13, align_of::<u8>()) } else { (12, align_of::<i32>()) };
        let input = writes();
        let err = refuse(bytes, alignment, || target.check_writes(input, &mut budget)).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(budget.committed(), baseline);
        assert!(target.equals(&held));
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), baseline);
        assert_eq!(target.columns()[col].storage_identity(), storage);

        let token = target.check_writes(writes(), &mut budget).unwrap();
        assert!(token.frame().equals(&held));
        drop(token);
        assert!(target.equals(&held));
        assert_eq!(target.columns()[col].storage_identity(), storage);
        assert_eq!(budget.committed(), baseline);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            target.columns(), Some(target.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), baseline);

        target.check_writes(writes(), &mut budget).unwrap().land();
        assert_eq!(target.height(), 3);
        assert_eq!(target.index().to_i64_labels().unwrap(), [0, 1, 2]);
        assert_eq!(target.columns()[0], Column::i32(if text { vec![1, 2, 3] } else { vec![1, 9, 3] }));
        assert_eq!(target.columns()[1].str_at(1), Some(if text { "replacement" } else { "b" }));
        assert_eq!(budget.committed(), baseline + if text { 32 + 13 } else { 12 });
        assert_eq!(held.columns()[0], Column::i32(vec![1, 2, 3]));
        assert_eq!(held.columns()[1].str_at(1), Some("b"));
        drop(resident);
    }
}

#[test]
fn a_slice_admits_its_descriptor_even_when_all_data_is_shared() {
    let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
    for (end, values) in [(1, &[1i64][..]), (2, &[1i64, 2][..])] {
        let bytes = size_of::<Column>() + if end == 1 { size_of::<i64>() } else { 0 };
        let mut short = MemoryBudget::with_cap(Some((bytes - 1) as u64));
        assert!(matches!(source.slice_rows_in_budget(0, end, volas_core::SliceMode::ReadOnly, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.committed(), 0);
        let mut exact = MemoryBudget::with_cap(Some(bytes as u64));
        let out = source.slice_rows_in_budget(0, end, volas_core::SliceMode::ReadOnly, &mut exact).unwrap();
        assert_eq!(out.columns()[0].as_i64().unwrap(), values);
        assert_eq!(out.height(), end);
        assert_eq!(exact.committed(), bytes as u128);
    }
}

#[test]
fn a_wide_strided_gather_cannot_publish_before_its_census_fits() {
    let names = (0..32).map(|pos| format!("v{pos}")).collect();
    let columns = (0..32).map(|pos| Column::i64(vec![pos, pos + 1])).collect();
    let index = Index::new(None, IndexKind::Int64(vec![5, 9].into())).unwrap();
    let source = DataFrame::new(names, columns, Some(index)).unwrap();
    let stride = volas_core::index::RowStride::new(1, 1, 1);
    let mut unpriced = MemoryBudget::with_cap(Some(272));
    assert!(matches!(source.take_data_stride_in_budget(stride, &mut unpriced), Err(VolasError::Memory(_))));
    assert_eq!(unpriced.committed(), 0);
    let mut short = MemoryBudget::with_cap(Some(272 + (32 * size_of::<Column>()) as u64));
    assert!(matches!(source.take_data_stride_in_budget(stride, &mut short),
        Err(VolasError::Memory(message)) if message.contains("frame storage identities")));
    assert_eq!(short.committed(), 0);
    assert_eq!(source.index().to_i64_labels().unwrap(), [5, 9]);
    assert_eq!(source.height(), 2);
    assert_eq!(source.columns()[31].as_i64().unwrap(), [31, 32]);

    let mut budget = MemoryBudget::with_cap(Some(4096 + (32 * size_of::<Column>()) as u64));
    let gathered = source.take_data_stride_in_budget(stride, &mut budget).unwrap();
    assert_eq!(budget.committed(), 264);
    assert_eq!(gathered.height(), 1);
    assert_eq!(gathered.index().to_i64_labels().unwrap(), [9]);
    assert_eq!(gathered.columns()[31].as_i64().unwrap(), [32]);
}

#[test]
fn cached_tail_storage_refusal_keeps_fixed_and_text_cells_unchanged() {
    for (before, tail, bytes, align) in [
        (Column::i32(vec![1, 2, 3]), Column::i32(vec![9]), 12, align_of::<i32>()),
        (Column::str(vec!["a".into(), "b".into(), "c".into()]),
            Column::str(vec!["replacement".into()]), 13, align_of::<u8>()),
    ] {
        let mut frame = DataFrame::new(vec!["cell".into()], vec![before.clone()], None).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(4096));
        let start = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            frame.columns(), Some(frame.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
        let debit = volas_core::MemoryReservation::try_reserve(&mut budget, 3, start, "published frame").unwrap();
        let identity = frame.columns()[0].storage_identity();
        assert!(matches!(refuse(bytes, align, || frame.write_column_rows(0, 1, &tail, &budget)),
            Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), start);
        assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            frame.columns(), Some(frame.index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), start);
        assert_eq!(frame.columns()[0].storage_identity(), identity);
        assert_eq!(frame.columns()[0], before);
        assert_eq!(frame.height(), 3);
        assert_eq!(frame.index().to_i64_labels().unwrap(), [0, 1, 2]);

        frame.write_column_rows(0, 1, &tail, &budget).unwrap();
        let expected = if tail.dtype() == volas_core::DType::I32 {
            Column::i32(vec![1, 9, 3])
        } else {
            Column::str(vec!["a".into(), "replacement".into(), "c".into()])
        };
        assert_eq!(frame.columns()[0], expected);
        assert_eq!(budget.committed(), start);
        drop(debit);
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn a_held_cell_write_keeps_conversion_storage_on_its_starting_ledger() {
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.; 4])], None).unwrap();
    let mut original_cap = MemoryBudget::with_cap(Some(64));
    let mut first = MemoryBudget::host_default();
    let mut second = MemoryBudget::host_default();
    let writes = || vec![CellWrite { col: 0, rows: vec![0, 1, 2, 3], values: Column::i64(vec![2; 4]) }];
    assert!(matches!(frame.check_writes(writes(), &mut original_cap), Err(VolasError::Memory(_))));
    assert_eq!(original_cap.committed(), 0);
    let prepared = frame.prepare_cell_writes(writes(), &mut first).unwrap();
    assert_eq!(first.committed(), 32 + size_of::<CellWrite>() as u128);
    assert_eq!(second.committed(), 0);
    assert_eq!(prepared.writes()[0].values.as_f64().unwrap(), [2.; 4]);
    let staged = frame.stage_prepared_writes(prepared, &mut second).unwrap();
    assert_eq!(staged.frame().columns()[0].as_f64().unwrap(), [1.; 4]);
    assert_eq!(first.committed(), 32 + size_of::<CellWrite>() as u128);
    assert!(second.committed() > first.committed());
    drop(staged);
    assert_eq!(first.committed(), 0);
    assert_eq!(second.committed(), 0);

    frame.check_writes(writes(), &mut second).unwrap().land();
    assert_eq!(frame.columns()[0].as_f64().unwrap(), [2.; 4]);
    assert_eq!(first.committed(), 0);
    assert_eq!(second.committed(), 0);
}

#[test]
fn a_strided_axis_with_a_step_wider_than_i64_budgets_its_explicit_labels() {
    let index = Index::integer_range(None, i64::MIN, 1i128 << 62, 3).unwrap();
    let source = DataFrame::new(Vec::new(), Vec::new(), Some(index)).unwrap();
    let stride = volas_core::index::RowStride::new(0, 2, 2);
    let mut short = MemoryBudget::with_cap(Some(31));
    assert!(matches!(source.take_data_stride_in_budget(stride, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    let mut exact = MemoryBudget::with_cap(Some(32));
    let out = source.take_data_stride_in_budget(stride, &mut exact).unwrap();
    assert_eq!(out.height(), 2);
    assert_eq!(out.index().to_i64_labels().unwrap(), [i64::MIN, 0]);
    assert_eq!(exact.committed(), 16);
}

#[test]
fn refusing_a_shared_index_keeps_an_empty_frame_unpublished() {
    let layout = std::alloc::Layout::new::<(Index, usize, usize)>();
    assert!(matches!(
        refuse(layout.size(), layout.align(), || DataFrame::new(Vec::new(), Vec::new(), None)),
        Err(VolasError::Memory(message)) if message.contains("frame shared index")
    ));
    let mut frame = DataFrame::new(Vec::new(), Vec::new(), None).unwrap();
    let old = frame.index().clone();
    let mut budget = MemoryBudget::host_default();
    let column = Column::i64(vec![42]);
    assert!(matches!(
        refuse(layout.size(), layout.align(), || frame.set_column_in_budget("x", column, &mut budget)),
        Err(VolasError::Memory(message)) if message.contains("frame shared index")
    ));
    assert_eq!((frame.width(), frame.height(), budget.committed()), (0, 0, 0));
    assert!(frame.index().ptr_eq(&old));
}

#[test]
fn schema_siblings_propagate_shared_holder_and_directory_refusals() {
    use volas_core::materialization::state::share_bytes;

    let source = DataFrame::new(vec!["one".into()], vec![Column::i64(vec![42])], None).unwrap();
    let size = share_bytes::<Vec<String>>();
    let align = align_of::<usize>();
    assert!(matches!(
        refuse(size, align, || DataFrame::new(Vec::new(), Vec::new(), None)),
        Err(VolasError::Memory(message)) if message.contains("frame shared names")
    ));
    let names = ["one".into()];
    let mut budget = MemoryBudget::host_default();
    let identity = source.columns()[0].storage_identity();
    let mut projection_source = source.try_clone().unwrap();
    projection_source.set_column("unselected", Column::i64(vec![11])).unwrap();
    let mut table = std::collections::HashMap::<String, usize>::new();
    start_recording();
    table.try_reserve(2).unwrap();
    let (calls, table_bytes) = stop_recording();
    assert_eq!(calls, 1);
    let table_align = LARGEST_ALIGN.get();
    let mut target = source.try_clone().unwrap();
    let old = target.names_owner().identity();
    for (size, align, role) in [
        (size, align, "frame shared names"),
        (table_bytes, table_align, "frame schema directory"),
        (share_bytes::<volas_core::SeededHashMap<String, usize>>(), align, "frame shared name directory"),
    ] {
        let projected = refuse(size, align, || projection_source.project_in_budget(&names, 0, 1, &mut budget));
        assert!(matches!(projected, Err(VolasError::Memory(message)) if message.contains(role)));
        assert_eq!(budget.committed(), 0);

        let incoming = Column::i64(vec![7]);
        assert!(matches!(
            refuse(size, align, || target.set_column("two", incoming)),
            Err(VolasError::Memory(message)) if message.contains(role)
        ));
    }
    assert_eq!(target.names(), ["one"]);
    assert_eq!(target.names_owner().identity(), old);
    assert_eq!(target.index().to_i64_labels().unwrap(), [0]);
    assert_eq!(target.columns()[0].storage_identity(), identity);
    assert_eq!(target.columns()[0].as_i64().unwrap(), [42]);

    let projected = projection_source.project_in_budget(&names, 0, 1, &mut budget).unwrap();
    assert_eq!(projected.names(), ["one"]);
    assert_eq!(projected.columns()[0].storage_identity(), identity);
    assert_eq!(projection_source.names(), ["one", "unselected"]);
    assert_eq!(projection_source.columns()[1].as_i64().unwrap(), [11]);
    target.set_column("two", Column::i64(vec![7])).unwrap();
    assert_eq!(target.names(), ["one", "two"]);
    assert_eq!(target.columns()[1].as_i64().unwrap(), [7]);
    assert_eq!(source.names(), ["one"]);
}

#[test]
fn refusing_the_converted_cell_buffer_leaves_both_write_entries_unchanged() {
    let mut frame = DataFrame::new(
        vec!["x".into()], vec![Column::f64(vec![1.; 257])], None,
    ).unwrap();
    let writes = || vec![CellWrite { col: 0, rows: (0..257).collect(), values: Column::i64(vec![7; 257]) }];
    let identity = frame.columns()[0].storage_identity();
    let mut budget = MemoryBudget::host_default();
    let input = writes();
    let error = refuse(257 * size_of::<f64>(), align_of::<f64>(), || frame.prepare_cell_writes(input, &mut budget)).unwrap_err();
    assert!(matches!(error, VolasError::Memory(_)));
    let input = writes();
    let error = refuse(257 * size_of::<f64>(), align_of::<f64>(), || frame.check_writes(input, &mut budget)).unwrap_err();
    assert!(matches!(error, VolasError::Memory(_)));
    assert_eq!(frame.names(), ["x"]);
    assert_eq!(frame.index().label_at(256), Label::I64(256));
    assert_eq!(frame.columns()[0].storage_identity(), identity);
    assert_eq!(frame.columns()[0].as_f64().unwrap(), [1.; 257]);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn ordinary_and_range_stride_gather_admit_descriptors_but_settle_only_value_bytes() {
    let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![4, 8, 12])], None).unwrap();
    let stride = volas_core::index::RowStride::new(1, 1, 1);
    for positional in [true, false] {
        let gather = |budget: &mut MemoryBudget| {
            if positional { source.take_in_budget(&[1], budget) }
            else { source.take_data_stride_in_budget(stride, budget) }
        };
        let mut low = MemoryBudget::with_cap(Some(8));
        assert!(matches!(gather(&mut low), Err(VolasError::Memory(_))));
        assert_eq!(low.committed(), 0);
        let mut enough = MemoryBudget::host_default();
        let refused = refuse(size_of::<Column>(), align_of::<Column>(), || gather(&mut enough));
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert_eq!(enough.committed(), 0);
        let out = gather(&mut enough).unwrap();
        assert_eq!(out.names(), ["x"]);
        assert_eq!(out.index().to_i64_labels().unwrap(), [1]);
        assert_eq!(out.columns()[0].as_i64().unwrap(), [8]);
        assert_eq!(enough.committed(), if positional { 16 } else { 8 });
    }
}
