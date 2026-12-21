//! Failed reservations are ordinary errors before any logical frame publication.
#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use volas_core::{
    BudgetLedgerHandle, Column, DataFrame, Index, IndexKind, Label, MemoryBudget, SliceBound, Tz,
    VolasError,
};
thread_local! {
    static REFUSE_LARGE: Cell<bool> = const { Cell::new(false) };
}

struct FailReservation;

fn fail(size: usize) -> bool {
    size >= 65536 && REFUSE_LARGE.try_with(Cell::get).unwrap_or(false)
}

unsafe impl GlobalAlloc for FailReservation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if fail(layout.size()) { ptr::null_mut() } else { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if fail(size) { ptr::null_mut() } else { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { System.dealloc(ptr, layout); }
}
#[global_allocator]
static ALLOCATOR: FailReservation = FailReservation;

#[test]
fn lossless_cast_reports_reservation_failure() {
    let source = Column::i64(vec![3; 8192]);
    let budget_h = BudgetLedgerHandle::tracked();
    let mut budget = budget_h.open_budget();
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let result = source.convert_lossless(volas_core::DType::F64, &mut budget);
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget_h.committed(), 0);
    assert_eq!(source.as_i64().unwrap()[0], 3);
    assert_eq!(source.convert_lossless(volas_core::DType::F64, &mut budget).unwrap().get_f64(0), 3.0);
}

#[test]
fn later_column_reservation_error_publishes_no_index_values_or_cache() {
    let mut target = DataFrame::new(vec!["a".into(), "b".into()], vec![Column::i64(vec![1]), Column::f64(vec![2.])], None).unwrap();
    let before = target.clone();
    let rows = DataFrame::from_columns(vec![], vec![], 8192).unwrap();
    let budget_h = BudgetLedgerHandle::with_cap(80_000);
    let mut budget = budget_h.open_budget();
    let error = target.append_in_window(&rows, 0, 0, &mut budget).unwrap_err();
    assert_eq!(budget_h.committed(), 0);
    assert!(matches!(error, VolasError::Memory(_)));
    assert!(target.equals(&before));
    assert_eq!((target.height(), target.index().len()), (1, 1));
    assert_eq!(target.series("a").unwrap().data().null_count(), 0);
    // A retry uses the prepared capacity safely, including the restored mask.
    target.append_in_window(&rows, 0, 0, &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(target.height(), 8193);
    assert_eq!(target.column("a").unwrap().null_count(), 8192);
}

#[test]
fn replacement_reserves_later_string_payload_before_the_first_value_write() {
    let mut target = DataFrame::new(vec!["x".into(), "s".into()], vec![Column::f64(vec![1.]), Column::str(vec!["a".into()])], None).unwrap();
    let source = DataFrame::new(vec!["x".into(), "s".into()], vec![Column::f64(vec![2.]), Column::str(vec!["b".repeat(65536)])], None).unwrap();
    let before = target.clone();
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let result = append_replacement(&mut target, &source, 0);
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(target.equals(&before));
    append_replacement(&mut target, &source, 0).unwrap();
    assert_eq!(target.column("x").unwrap().get_f64(0), 2.);
    assert_eq!(target.column("s").unwrap().str_at(0).unwrap().len(), 65536);
}

#[test]
fn warmed_shared_computed_append_does_not_allocate_again() {
    let mut target = DataFrame::new(vec!["x".into(), "cached".into()], vec![Column::f64(vec![1.; 128]), Column::f64(vec![7.; 128])], None).unwrap();
    let snapshot = target.series("cached").unwrap();
    let row = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.])], None).unwrap();
    target.append_in_window(&row, 0, 0, &mut MemoryBudget::tracked()).unwrap();
    let warm_h = BudgetLedgerHandle::with_cap(0);
    let mut warm_only = warm_h.open_budget();
    target.append_in_window(&row, 0, 0, &mut warm_only).unwrap();
    assert_eq!(warm_h.committed(), 0);
    assert_eq!(snapshot.data().len(), 128);
    assert_eq!(snapshot.data().get_f64(127), 7.);
    assert_eq!(target.height(), 130);
}

#[test]
fn last_string_replacement_reserves_only_its_net_payload_growth() {
    let mut target = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["a".repeat(2048); 32])], None).unwrap();
    let source = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["b".repeat(2048)])], None).unwrap();
    let snapshot = target.series("s").unwrap();
    let label = Index::new(None, IndexKind::Int64(vec![31].into())).unwrap();
    let replacement = DataFrame::new(source.names().to_vec(), source.columns().to_vec(), Some(label)).unwrap();
    let mut budget = MemoryBudget::with_cap(70_000);
    target.append_in_window(&replacement, 0, 0, &mut budget).unwrap();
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
    target.append_in_window(&warm, 0, 0, &mut MemoryBudget::tracked()).unwrap();
    target.append_in_window(&next, 0, 0, &mut MemoryBudget::with_cap(0)).unwrap();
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

    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let result = target.append_in_window(&rows, 0, 0, &mut MemoryBudget::tracked());
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(result, Err(VolasError::Memory(message)) if message.message.contains("integer index labels")));
    assert!(target.equals(&before));
    assert_eq!(target.index(), before.index());
    assert_eq!(target.height(), 1);

    target.append_in_window(&rows, 0, 0, &mut MemoryBudget::tracked()).unwrap();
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
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let grown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buffer.extend(std::iter::repeat_n(1u8, 1 << 17))));
    REFUSE_LARGE.with(|refuse| refuse.set(false));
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
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last(&long)));
    REFUSE_LARGE.with(|refuse| refuse.set(false));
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
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let grown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.extend(std::iter::repeat_n("b", 1 << 14))));
    REFUSE_LARGE.with(|refuse| refuse.set(false));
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
            let cells_before: Vec<String> = std::iter::repeat_n("b".to_string(), 8191).chain([old]).collect();
        let mut cells = StrBuffer::from_vec(cells_before.clone());
        let snapshot = cells.clone();
        REFUSE_LARGE.with(|refuse| refuse.set(true));
        let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last(new)));
        REFUSE_LARGE.with(|refuse| refuse.set(false));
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
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let rewritten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cells.set_last("cc")));
    REFUSE_LARGE.with(|refuse| refuse.set(false));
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
fn index_growth_refusal_preserves_append_and_replace_for_each_label_domain() {
    for kind in ["integer", "datetime", "text", "range"] {
        let make_index = |labels: Vec<i64>, initial| {
            let kind = match kind {
                "range" if initial => IndexKind::Range { start: labels[0], len: labels.len() },
                "integer" | "range" => IndexKind::Int64(labels.into()),
                "datetime" => IndexKind::Datetime(labels.into(), Tz::Utc),
                _ => IndexKind::Str(volas_core::StrBuffer::from_vec(
                    labels.iter().map(|n| format!("label {n}")).collect(),
                )),
            };
            Index::new(None, kind).unwrap()
        };
        for replaces in [false, true] {
            let mut target = DataFrame::new(
                vec!["value".into(), "missing".into()],
                vec![Column::i64(vec![1]), Column::i64(vec![7])],
                Some(make_index(vec![10], true)),
            ).unwrap();
            let old = target.clone();
            let labels: Vec<_> = if replaces { (10..139).collect() } else { (11..139).collect() };
            let rows = DataFrame::new(
                vec!["value".into()], vec![Column::i64(vec![2; labels.len()])],
                Some(make_index(labels, false)),
            ).unwrap();
            let tight_h = BudgetLedgerHandle::with_cap(0);
            let mut tight = tight_h.open_budget();
            assert!(matches!(target.append_in_window(&rows, 0, 0, &mut tight), Err(VolasError::Memory(_))));
            assert!(target.equals(&old));
            assert_eq!(tight_h.committed(), 0);
            target.append_in_window(&rows, 0, 0, &mut MemoryBudget::tracked()).unwrap();
            assert_eq!(target.height(), 129);
            assert_eq!(target.columns()[0].as_i64().unwrap()[0], if replaces { 2 } else { 1 });
            assert_eq!(target.columns()[0].as_i64().unwrap()[128], 2);
            assert_eq!(target.columns()[1].null_count(), if replaces { 129 } else { 128 });
            assert_eq!(old.columns()[1].as_i64().unwrap(), [7]);
            assert_eq!(old.index().len(), 1);
        }
    }
}

#[test]
fn index_extend_reservation_failure_preserves_labels_and_order() {
    // Datetime extend failure.
    let mut dt = Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap();
    let dt_before = dt.clone();
    let dt_tail = Index::new(None, IndexKind::Datetime((2..=8193).collect::<Vec<i64>>().into(), Tz::Utc)).unwrap();
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let err = dt.extend(&dt_tail).unwrap_err();
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(err, VolasError::Memory(ref m) if m.message.contains("datetime index labels")));
    assert_eq!(dt, dt_before);
    dt.extend(&dt_tail).unwrap();
    assert_eq!(dt.len(), 8193);

    // Int64 extend failure preserves decreasing LabelOrder.
    let mut ints = Index::new(None, IndexKind::Int64(vec![10, 5].into())).unwrap();
    let ints_before = ints.clone();
    let ints_tail = Index::new(None, IndexKind::Int64((100..100 + 8192).collect::<Vec<i64>>().into())).unwrap();
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let err = ints.extend(&ints_tail).unwrap_err();
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(err, VolasError::Memory(ref m) if m.message.contains("integer index labels")));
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
    REFUSE_LARGE.with(|refuse| refuse.set(true));
    let err = strs.extend(&strs_tail).unwrap_err();
    REFUSE_LARGE.with(|refuse| refuse.set(false));
    assert!(matches!(err, VolasError::Memory(ref m) if m.message.contains("string index labels")));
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
