//! Failed reservations are ordinary errors before any logical frame publication.
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use std::sync::Arc;
use volas_core::{
    CellWrite, Column, DataFrame, Index, IndexKind, Label, MemoryBudget, SliceBound, Tz, Validity, VolasError,
};
thread_local! {
    static FAIL_LARGE: Cell<usize> = const { Cell::new(0) };
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static WORD_COPIES: Cell<usize> = const { Cell::new(0) };
}
fn record(size: usize) {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        LARGEST.with(|n| n.set(n.get().max(size)));
        if size == SHARED_WORD_BYTES {
            WORD_COPIES.with(|n| n.set(n.get() + 1));
        }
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
fn fail(size: usize) -> bool {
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
        record(layout.size());
        if fail(layout.size()) { ptr::null_mut() } else { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        if fail(size) { ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { System.dealloc(ptr, layout); }
}
#[global_allocator]
static ALLOCATOR: FailReservation = FailReservation;

#[test]
fn lossless_cast_reports_reservation_failure() {
    const CHILD: &str = "VOLAS_TEST_LOSSLESS_CAST_RESERVATION";
    if std::env::var_os(CHILD).is_some() {
        // 8,192 cells request exactly 64 KiB of f64 output. Only that
        // output reservation runs while the test allocator rejects growth.
        let source = Column::i64(vec![3; 8192]);
        FAIL_LARGE.with(|n| n.set(1));
        let mut budget = volas_core::MemoryBudget::host_default();
        let result = source.convert_lossless(volas_core::DType::F64, &mut budget);
        let remaining = FAIL_LARGE.with(|n| n.replace(0));
        assert_eq!(remaining, 0);
        assert!(matches!(result, Err(VolasError::Memory(_))), "{result:?}");
        assert_eq!(source.as_i64().unwrap()[0], 3);
        return;
    }

    // Catch an infallible allocation abort without ending the test runner.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lossless_cast_reports_reservation_failure", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn later_column_reservation_error_publishes_no_index_values_or_cache() {
    let mut target = DataFrame::new(vec!["a".into(), "b".into()], vec![Column::i64(vec![1]), Column::f64(vec![2.])], None).unwrap();
    let before = target.clone();
    let rows = DataFrame::from_columns(vec![], vec![], 8192).unwrap();
    // The first value buffer and its first missing bitmap are prepared; the
    // second value reservation fails. All logical state must remain unchanged.
    FAIL_LARGE.with(|n| n.set(2));
    let error = target.append(&rows).unwrap_err();
    FAIL_LARGE.with(|n| n.set(0));
    assert!(matches!(error, VolasError::Memory(_)));
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (1, 1));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    assert_eq!(target.series("a").unwrap().data().null_count(), 0);
    // A retry uses the prepared capacity safely, including the restored mask.
    target.append(&rows).unwrap();
    assert_eq!(target.height(), 8193);
    assert_eq!(target.column("a").unwrap().null_count(), 8192);
}

#[test]
fn replacement_reserves_later_string_payload_before_the_first_value_write() {
    let mut target = DataFrame::new(vec!["x".into(), "s".into()], vec![Column::f64(vec![1.]), Column::str(vec!["a".into()])], None).unwrap();
    let source = DataFrame::new(vec!["x".into(), "s".into()], vec![Column::f64(vec![2.]), Column::str(vec!["b".repeat(65536)])], None).unwrap();
    let before = target.clone();
    FAIL_LARGE.with(|n| n.set(1));
    let result = append_replacement(&mut target, &source, 0);
    FAIL_LARGE.with(|n| n.set(0));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    append_replacement(&mut target, &source, 0).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(0), 2.);
    assert_eq!(target.column("s").unwrap().str_at(0).unwrap().len(), 65536);
}

#[test]
fn warmed_shared_computed_append_does_not_allocate_again() {
    let mut target = DataFrame::new(vec!["x".into(), "cached".into()], vec![Column::f64(vec![1.; 128]), Column::f64(vec![7.; 128])], None).unwrap();
    let snapshot = target.series("cached").unwrap();
    let row = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.])], None).unwrap();
    target.append(&row).unwrap();
    start_recording();
    let result = target.append(&row);
    let (allocations, _) = stop_recording();
    result.unwrap();
    assert_eq!(allocations, 0, "the warm COW append must retain the next append's spare capacity");
    assert_eq!(snapshot.data().len(), 128);
    assert_eq!(snapshot.data().get_f64(127), 7.);
    assert_eq!(target.height(), 130);
}

#[test]
fn last_string_replacement_reserves_only_its_net_payload_growth() {
    let mut target = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["a".repeat(2048); 32])], None).unwrap();
    let source = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["b".repeat(2048)])], None).unwrap();
    let snapshot = target.series("s").unwrap();
    start_recording();
    let result = append_replacement(&mut target, &source, 0);
    let (_, largest) = stop_recording();
    result.unwrap();
    assert!(largest <= 65536, "a replacement that fits the original payload reserved {largest} bytes");
    assert_eq!(snapshot.data().str_at(31).unwrap(), "a".repeat(2048));
    assert_eq!(target.column("s").unwrap().str_at(31).unwrap(), "b".repeat(2048));
}

#[test]
fn warm_range_materialization_keeps_the_next_labels_spare() {
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.; 128])], None).unwrap();
    let snapshot = target.series("x").unwrap();
    let row = |label| DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.])], Some(Index::new(None, IndexKind::Int64(vec![label].into())).unwrap())).unwrap();
    let warm = row(128);
    let next = row(129);
    target.append(&warm).unwrap();
    start_recording();
    let result = target.append(&next);
    let (allocations, _) = stop_recording();
    result.unwrap();
    assert_eq!(allocations, 0, "materializing Range labels must retain the next append's spare capacity");
    assert_eq!(snapshot.index().len(), 128);
    assert_eq!(target.index().len(), 130);
    assert!(matches!(target.index().kind(), IndexKind::Int64(v) if v.last() == Some(&129)));
}

#[test]
fn a_failed_range_label_reservation_keeps_the_frame_ready_for_retry() {
    let index = Index::new(None, IndexKind::Int64(vec![-1].into())).unwrap();
    let mut target = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    let before = target.clone();
    let rows = DataFrame::from_columns(vec![], vec![], 8192).unwrap();

    FAIL_LARGE.with(|n| n.set(1));
    let result = target.append(&rows);
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0, "the label reservation must use the allocator");
    assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("integer index labels")));
    assert!(target.equals(&before));
    assert_eq!(target.index(), before.index());
    assert_eq!(target.height(), 1);

    target.append(&rows).unwrap();
    assert_eq!(target.height(), 8193);
    let IndexKind::Int64(labels) = target.index().kind() else {
        panic!("expected materialized integer labels");
    };
    assert!(labels.iter().copied().eq(-1..8192));
}

#[test]
fn a_run_of_appends_that_cannot_grow_panics_and_leaves_the_rows_readable() {
    use volas_core::Buffer;
    let mut buffer = Buffer::from_vec(vec![7u8; 8]);
    let snapshot = buffer.clone();
    FAIL_LARGE.with(|n| n.set(1));
    let grown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buffer.extend(std::iter::repeat_n(1u8, 1 << 17))));
    FAIL_LARGE.with(|n| n.set(0));
    let message = *grown.unwrap_err().downcast::<String>().unwrap();
    assert!(message.contains("cannot reserve") && message.contains("column growth"), "{message}");
    assert_eq!(snapshot.as_slice(), &[7; 8]);
    assert!(buffer.len() >= 8 && buffer.as_slice()[..8] == [7; 8]);
}

/// A string buffer's offsets end at its data's length — the bound its unchecked
/// readers rely on — also when a rewrite of its last cell cannot grow and unwinds:
/// the cells are then exactly as before.
#[test]
fn a_last_string_rewrite_that_cannot_grow_panics_and_keeps_the_cells() {
    use volas_core::StrBuffer;
    let mut cells = StrBuffer::from_vec(vec!["a".into(), "bc".into()]);
    let long = "x".repeat(1 << 17);
    FAIL_LARGE.with(|n| n.set(1));
    let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last(&long)));
    FAIL_LARGE.with(|n| n.set(0));
    let message = *rewritten.unwrap_err().downcast::<String>().unwrap();
    assert!(message.contains("cannot reserve") && message.contains("column growth"), "{message}");
    let (offsets, data) = cells.buffers();
    assert_eq!(offsets.as_slice().last().copied(), Some(data.len() as i64));
    assert_eq!(cells.to_vec(), ["a", "bc"]);
}

/// A run of string appends whose offsets cannot grow unwinds with every cell before
/// the refused one whole and no stray bytes past the last offset.
#[test]
fn a_string_append_whose_offsets_cannot_grow_panics_and_keeps_whole_cells() {
    use volas_core::StrBuffer;
    let mut cells = StrBuffer::from_vec(vec!["a".into()]);
    FAIL_LARGE.with(|n| n.set(1));
    let grown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.extend(std::iter::repeat_n("b", 1 << 14))));
    FAIL_LARGE.with(|n| n.set(0));
    let message = *grown.unwrap_err().downcast::<String>().unwrap();
    assert!(message.contains("cannot reserve") && message.contains("column growth"), "{message}");
    let (offsets, data) = cells.buffers();
    assert_eq!(offsets.as_slice().last().copied(), Some(data.len() as i64));
    assert!(cells.len() > 1 && cells.len() < 1 + (1 << 14));
    assert!(cells.iter().skip(1).all(|cell| cell == "b") && cells.get(0) == "a");
    // The buffer appends again from its last whole cell.
    cells.extend(["cd"]);
    assert_eq!(cells.get(cells.len() - 1), "cd");
}

/// A rewrite of the last cell of a string buffer a snapshot shares copies the shared
/// offsets before any byte changes: when that copy is refused the rewrite unwinds
/// with every cell (its own and the snapshot's) as before — shorter or longer, ASCII
/// or not — instead of leaving the last offset past the data or inside a character.
#[test]
fn a_shared_last_string_rewrite_whose_offsets_cannot_copy_panics_and_keeps_the_cells() {
    use volas_core::StrBuffer;
    for (old, new) in [("a".repeat(10), "x"), ("aa".into(), "a中")] {
        // 8192 cells: the offsets copy is 65544 bytes, the only refused size.
        let cells_before: Vec<String> = std::iter::repeat_n("b".to_string(), 8191).chain([old]).collect();
        let mut cells = StrBuffer::from_vec(cells_before.clone());
        let snapshot = cells.clone();
        FAIL_LARGE.with(|n| n.set(1));
        let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last(new)));
        let remaining = FAIL_LARGE.with(|n| n.replace(0));
        assert_eq!(remaining, 0, "the offsets copy must use the allocator");
        let message = *rewritten.unwrap_err().downcast::<String>().unwrap();
        assert!(message.contains("cannot reserve") && message.contains("column growth"), "{message}");
        let (offsets, data) = cells.buffers();
        assert_eq!(offsets.as_slice().last().copied(), Some(data.len() as i64));
        assert_eq!(cells.to_vec(), cells_before);
        assert_eq!(snapshot.to_vec(), cells_before);
        // The refused rewrite left nothing half-done: it succeeds once memory allows.
        cells.set_last(new);
        assert_eq!(cells.get(8191), new);
        assert_eq!(snapshot.to_vec(), cells_before);
    }
}

/// Two views of a string buffer whose last cell is empty both end where its bytes
/// do, so the sibling can win that end first (replayed in order, no timing). The
/// rewrite then needs a copy of its data; when that copy is refused it unwinds with
/// both views' cells as before, and it rewrites once memory allows.
#[test]
fn a_last_string_rewrite_after_a_sibling_wins_the_end_panics_and_keeps_both_views() {
    use volas_core::StrBuffer;
    let mut cells = StrBuffer::from_vec(vec!["a".repeat(40_000)]);
    cells.extend(["a".repeat(30_000), String::new()]);
    let before = cells.to_vec();
    let mut sibling = cells.clone();
    sibling.extend(["d"]);
    FAIL_LARGE.with(|n| n.set(1));
    let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last("cc")));
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0, "the data copy must use the allocator");
    let message = *rewritten.unwrap_err().downcast::<String>().unwrap();
    assert!(message.contains("cannot reserve") && message.contains("column growth"), "{message}");
    let (offsets, data) = cells.buffers();
    assert_eq!(offsets.as_slice().last().copied(), Some(data.len() as i64));
    assert_eq!(cells.to_vec(), before);
    assert_eq!(sibling.get(3), "d");
    cells.set_last("cc");
    assert_eq!(cells.get(2), "cc");
    assert_eq!(sibling.to_vec()[..3], before[..]);
    assert_eq!(sibling.get(3), "d");
}

#[test]
fn datetime_index_append_and_replace_append_reservation_failure_preserves_frame() {
    let mut target = DataFrame::new(
        vec!["x".into(), "b".into()],
        vec![Column::f64(vec![1.]), Column::f64(vec![7.])],
        Some(Index::new(None, IndexKind::Datetime(vec![1_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let stamps: Vec<i64> = (2..=8193).map(|s| s * 1_000_000_000).collect();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![2.; 8192])],
        Some(Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    // Columns x and b reserve 64 KiB each (first and second); Datetime index reservation (third) fails.
    FAIL_LARGE.with(|n| n.set(3));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0, "the datetime index reservation must use the allocator");
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("datetime index labels")),
        "{error:?}"
    );
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (1, 1));
    assert!(Arc::ptr_eq(target.index(), before.index()));

    target.append(&rows).unwrap();
    assert_eq!((target.height(), target.index().len()), (8193, 8193));

    // Replace + append: row 0 repeats the last timestamp; index reservation fails before row 0 changes.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.])],
        Some(Index::new(None, IndexKind::Datetime(vec![1_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let mut stamps = vec![1_000_000_000i64];
    stamps.extend((2..=8193).map(|s| s * 1_000_000_000));
    let mut vals = vec![99.0];
    vals.extend(std::iter::repeat_n(2.0, 8192));
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vals)],
        Some(Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(2));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("datetime index labels")),
        "{error:?}"
    );
    assert_eq!(target.column("x").unwrap().get_f64(0), 1.0);
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));

    target.append(&rows).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(0), 99.0);
    assert_eq!((target.height(), target.index().len()), (8193, 8193));
}

#[test]
fn int64_index_append_and_replace_append_reservation_failure_preserves_frame() {
    // Decreasing labels so an inexact order mutation before failure breaks ordered slicing.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1., 2.])],
        Some(Index::new(None, IndexKind::Int64(vec![10, 5].into())).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let incoming: Vec<i64> = (100..100 + 8192).collect();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![3.; 8192])],
        Some(Index::new(None, IndexKind::Int64(incoming.into())).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(2));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("integer index labels")),
        "{error:?}"
    );
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    assert_eq!(
        target
            .index()
            .label_slice(Some(&SliceBound::exact(Label::I64(10))), Some(&SliceBound::exact(Label::I64(6))))
            .unwrap(),
        (0, 1)
    );
    target.append(&rows).unwrap();
    assert_eq!((target.height(), target.index().len()), (8194, 8194));

    // Replace + append on Int64 index.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1., 2.])],
        Some(Index::new(None, IndexKind::Int64(vec![10, 5].into())).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let mut labels = vec![5i64];
    labels.extend(100..100 + 8192);
    let mut vals = vec![99.0];
    vals.extend(std::iter::repeat_n(3.0, 8192));
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vals)],
        Some(Index::new(None, IndexKind::Int64(labels.into())).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(2));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(matches!(error, VolasError::Memory(ref m) if m.contains("integer index labels")));
    assert_eq!(target.column("x").unwrap().get_f64(1), 2.0);
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    target.append(&rows).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(1), 99.0);
    assert_eq!((target.height(), target.index().len()), (8194, 8194));

    // RangeIndex materialization failure keeps Range kind and index Arc identity intact.
    let mut range_target = DataFrame::from_columns(vec![], vec![], 8192).unwrap();
    let range_before = range_target.clone();
    let explicit = DataFrame::new(
        vec![],
        vec![],
        Some(Index::new(None, IndexKind::Int64(vec![9999].into())).unwrap()),
    )
    .unwrap();
    FAIL_LARGE.with(|n| n.set(1));
    let error = range_target.append(&explicit).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(matches!(error, VolasError::Memory(ref m) if m.contains("integer index labels")));
    assert!(Arc::ptr_eq(range_target.index(), range_before.index()));
    assert!(matches!(range_target.index().kind(), IndexKind::Range { start: 0, len: 8192 }));
    range_target.append(&explicit).unwrap();
    assert_eq!(range_target.height(), 8193);
}

#[test]
fn str_index_append_and_replace_append_reservation_failure_preserves_frame() {
    // Failure in string index offsets reservation.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1., 2.])],
        Some(Index::new(None, IndexKind::Str(["z", "y"].into_iter().collect())).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let labels: Vec<String> = (0..8192).map(|i| format!("a{i:04}")).collect();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![3.; 8192])],
        Some(Index::new(None, IndexKind::Str(labels.into())).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(2));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("string index labels")),
        "{error:?}"
    );
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (2, 2));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    assert_eq!(
        target
            .index()
            .label_slice(
                Some(&SliceBound::exact(Label::Str("z".into()))),
                Some(&SliceBound::exact(Label::Str("y5".into()))),
            )
            .unwrap(),
        (0, 1)
    );
    target.append(&rows).unwrap();
    assert_eq!((target.height(), target.index().len()), (8194, 8194));

    // Failure in string index data payload reservation after an earlier small cell.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1., 2.])],
        Some(Index::new(None, IndexKind::Str(["b", "a"].into_iter().collect())).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![3., 4.])],
        Some(Index::new(None, IndexKind::Str(vec!["c".into(), "d".repeat(70_000)].into())).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(1));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(
        matches!(error, VolasError::Memory(ref m) if m.contains("string index labels")),
        "{error:?}"
    );
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (2, 2));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    target.append(&rows).unwrap();
    assert_eq!((target.height(), target.index().len()), (4, 4));

    // Replace + append where string index data payload reservation fails.
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1., 2.])],
        Some(Index::new(None, IndexKind::Str(["b", "a"].into_iter().collect())).unwrap()),
    )
    .unwrap();
    let before = target.clone();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![99., 4.])],
        Some(Index::new(None, IndexKind::Str(vec!["a".into(), "d".repeat(70_000)].into())).unwrap()),
    )
    .unwrap();

    FAIL_LARGE.with(|n| n.set(1));
    let error = target.append(&rows).unwrap_err();
    let remaining = FAIL_LARGE.with(|n| n.replace(0));
    assert_eq!(remaining, 0);
    assert!(matches!(error, VolasError::Memory(ref m) if m.contains("string index labels")));
    assert_eq!(target.column("x").unwrap().get_f64(1), 2.0);
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
    target.append(&rows).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(1), 99.0);
    assert_eq!((target.height(), target.index().len()), (3, 3));
}

#[test]
fn index_extend_reservation_failure_preserves_labels_and_order() {
    // Datetime extend failure.
    let mut dt = Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap();
    let dt_before = dt.clone();
    let dt_tail = Index::new(None, IndexKind::Datetime((2..=8193).collect::<Vec<i64>>().into(), Tz::Utc)).unwrap();
    FAIL_LARGE.with(|n| n.set(1));
    let err = dt.extend(&dt_tail).unwrap_err();
    assert_eq!(FAIL_LARGE.with(|n| n.replace(0)), 0);
    assert!(matches!(err, VolasError::Memory(ref m) if m.contains("datetime index labels")));
    assert_eq!(dt, dt_before);
    dt.extend(&dt_tail).unwrap();
    assert_eq!(dt.len(), 8193);

    // Int64 extend failure preserves decreasing LabelOrder.
    let mut ints = Index::new(None, IndexKind::Int64(vec![10, 5].into())).unwrap();
    let ints_before = ints.clone();
    let ints_tail = Index::new(None, IndexKind::Int64((100..100 + 8192).collect::<Vec<i64>>().into())).unwrap();
    FAIL_LARGE.with(|n| n.set(1));
    let err = ints.extend(&ints_tail).unwrap_err();
    assert_eq!(FAIL_LARGE.with(|n| n.replace(0)), 0);
    assert!(matches!(err, VolasError::Memory(ref m) if m.contains("integer index labels")));
    assert_eq!(ints, ints_before);
    assert_eq!(
        ints.label_slice(Some(&SliceBound::exact(Label::I64(10))), Some(&SliceBound::exact(Label::I64(6)))).unwrap(),
        (0, 1)
    );
    ints.extend(&ints_tail).unwrap();
    assert_eq!(ints.len(), 8194);

    // Str extend failure (data payload) preserves decreasing LabelOrder and avoids partial cells.
    let mut strs = Index::new(None, IndexKind::Str(["z", "y"].into_iter().collect())).unwrap();
    let strs_before = strs.clone();
    let strs_tail = Index::new(None, IndexKind::Str(vec!["a".into(), "b".repeat(70_000)].into())).unwrap();
    FAIL_LARGE.with(|n| n.set(1));
    let err = strs.extend(&strs_tail).unwrap_err();
    assert_eq!(FAIL_LARGE.with(|n| n.replace(0)), 0);
    assert!(matches!(err, VolasError::Memory(ref m) if m.contains("string index labels")));
    assert_eq!(strs, strs_before);
    assert_eq!(
        strs.label_slice(
            Some(&SliceBound::exact(Label::Str("z".into()))),
            Some(&SliceBound::exact(Label::Str("y5".into()))),
        )
        .unwrap(),
        (0, 1)
    );
    strs.extend(&strs_tail).unwrap();
    assert_eq!(strs.len(), 4);
}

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
    assert_eq!(target.allocated_bytes(), 16);
    assert_eq!(target.columns()[0].as_i64().unwrap().as_ptr(), old_values);
    assert_eq!(target.columns()[0].as_i64().unwrap(), [15]);
    assert_eq!(target.index().label_at(0), Label::I64(10));

    let plan = target.index().admit_input(incoming.index()).unwrap().row_plan(0, 0).unwrap();
    target.prepare_row_append(&incoming, true, plan, &mut budget).unwrap().land();
    assert_eq!(target.columns()[0].as_i64().unwrap(), [15, 25]);
    assert_eq!(target.index().label_at(1), Label::I64(20));
    assert_eq!(target.allocated_bytes(), 64);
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
    assert_eq!(draft.allocated_bytes(), 64);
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
    assert_eq!(draft.allocated_bytes(), 64);
    assert_eq!(original.index().allocated_bytes(), 5008);
    assert_eq!(draft.index().label_at(0), Label::Str(String::new()));
}

#[test]
fn weak_index_observers_cannot_block_range_or_datetime_appends() {
    for datetime in [false, true] {
        let frame = |mut labels: Vec<i64>, values| {
            let index = datetime.then(|| {
                let mut stamps = Vec::with_capacity(16);
                stamps.append(&mut labels);
                Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()
            });
            DataFrame::new(vec!["value".into()], vec![Column::i64(values)], index).unwrap()
        };
        let mut target = frame(vec![10, 20], vec![1, 2]);
        let incoming = frame(vec![30], vec![3]);
        let weak = Arc::downgrade(target.index());
        let old_capacity = target.allocated_bytes();
        let mut tight = MemoryBudget::with_cap(Some(0));
        assert!(matches!(target.append_in_window(&incoming, 0, 0, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.committed(), 0);
        assert_eq!(target.allocated_bytes(), old_capacity);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2]);
        assert_eq!(weak.upgrade().unwrap().len(), 2);

        let mut budget = MemoryBudget::with_cap(Some(4096));
        let layout = target.row_growth_layout_in_budget(&incoming, false, &mut budget).unwrap();
        target.append_in_window(&incoming, 0, 0, &mut budget).unwrap();
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert_eq!(target.index().len(), 3);
        assert_eq!(target.allocated_bytes(), layout.retained_bytes);
        assert!(weak.upgrade().is_none());
    }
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
        assert_eq!(target.allocated_bytes(), initial);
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
        assert_eq!(target.allocated_bytes(), retained);
        assert_eq!(layout.retained_bytes, retained);
        assert_eq!(exact.committed(), u128::from(growth));
        assert_eq!(snapshot.allocated_bytes(), initial);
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
