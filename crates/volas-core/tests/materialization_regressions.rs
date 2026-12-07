//! Red-first regression tests for fold column mapping, checkpoint refold
//! transactions, exact lead joins, exact string gather sizing, astype string
//! admission, and fallible column ordering/grouping.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_core::{
    host_memory, CarriedStates, Checkpoint, Column, ColumnView, CombineOp, DType, DataFrame,
    FoldLayout, History, Index, IndexKind, Reach, Replay, Result, Tz, VolasError,
};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static REMAINING: Cell<usize> = const { Cell::new(0) };
    static MIN_SIZE: Cell<usize> = const { Cell::new(0) };
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct TrackingAlloc;

fn on_alloc(size: usize) -> bool {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let (calls, bytes) = c.get();
            c.set((calls + 1, bytes + size));
        });
        let _ = LARGEST.try_with(|m| m.set(m.get().max(size)));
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
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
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
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let (calls, bytes) = ALLOCS.with(Cell::get);
    let largest = LARGEST.with(Cell::get);
    (out, calls, bytes, largest)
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
        assert_eq!((cum_calls, cum_bytes), (output_calls, output_bytes), "{} rows", values.len());

        let (result, fired) = fail_alloc(1, 0, || col.cumsum());
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(col.to_f64_vec().unwrap(), values);
        assert_eq!(col.cumsum().unwrap().get_f64(values.len() - 1), expected);
    }
}

struct NoReplay;
impl Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<Checkpoint>> {
        Ok(None)
    }
    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<CarriedStates>> {
        Ok(None)
    }
}

fn check_mapped_fold_checkpoint(replace: bool) {
    let one = |v| DataFrame::new(vec!["x".into()], vec![Column::i64(vec![v])], None).unwrap();
    let mut current = one(10);
    let mut before = one(3);
    let source = DataFrame::new(
        vec!["unused".into(), "x".into()],
        vec![Column::i64(vec![100]), Column::i64(vec![5])],
        None,
    )
    .unwrap();

    current
        .fold_with_checkpoint(
            &mut before,
            &source,
            &[(0, 1, CombineOp::Sum)],
            &[false, false],
            replace,
        )
        .unwrap();

    assert_eq!(
        current.column("x").unwrap().as_i64().unwrap(),
        &[if replace { 8 } else { 15 }],
    );
    assert_eq!(
        before.column("x").unwrap().as_i64().unwrap(),
        &[if replace { 3 } else { 10 }],
    );
}

#[test]
fn fold_with_checkpoint_mapped_new_bar() {
    check_mapped_fold_checkpoint(false);
}

#[test]
fn fold_with_checkpoint_mapped_replacement() {
    check_mapped_fold_checkpoint(true);
}

#[test]
fn refold_replace_string_avoids_before_copy_and_dead_na_payload() {
    let big = "A".repeat(65_536);
    let mut before = DataFrame::new(vec!["s".into()], vec![Column::str(vec![big])], None).unwrap();
    let mut current =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["x".into()])], None).unwrap();
    let src_short =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["y".into()])], None).unwrap();
    let src_na =
        DataFrame::new(vec!["s".into()], vec![Column::str_from_options([None])], None).unwrap();
    let ops = [(0, 0, CombineOp::Replace)];

    // Replacing a short string with another short string must never copy `before`'s 64 KiB payload.
    let (res, _, _, largest) = measure_allocs(|| {
        current.fold_with_checkpoint(&mut before, &src_short, &ops, &[false], true)
    });
    res.unwrap();
    assert!(
        largest < 4096,
        "replace=true Replace must not copy before's 64 KiB payload (largest={largest})"
    );
    assert_eq!(current.column("s").unwrap().str_at(0).unwrap(), "y");

    // Replacing with <NA> must clear `current`'s stored payload rather than copying `before`.
    let (res, _, _, largest) = measure_allocs(|| {
        current.fold_with_checkpoint(&mut before, &src_na, &ops, &[false], true)
    });
    res.unwrap();
    assert!(
        largest < 4096,
        "replace=true Replace with NA must not copy before's 64 KiB payload (largest={largest})"
    );
    assert!(!current.column("s").unwrap().is_valid(0));
    let ColumnView::Str(buf, _) = current.column("s").unwrap().view() else {
        unreachable!()
    };
    assert_eq!(buf.buffers().1.as_slice(), b"");
}

#[test]
fn refold_keep_new_bar_does_not_overreserve_incoming_string() {
    let mut current =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["first".into()])], None).unwrap();
    let mut before =
        DataFrame::new(vec!["s".into()], vec![Column::str(vec!["init".into()])], None).unwrap();
    let incoming = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["B".repeat(70_000)])],
        None,
    )
    .unwrap();
    let ops = [(0, 0, CombineOp::Keep)];

    let (res, _, _, largest) = measure_allocs(|| {
        current.fold_with_checkpoint(&mut before, &incoming, &ops, &[false], false)
    });
    res.unwrap();
    assert!(
        largest < 4096,
        "replace=false Keep must not reserve unused incoming string payload (largest={largest})"
    );
    assert_eq!(current.column("s").unwrap().str_at(0).unwrap(), "first");
}

#[test]
fn checkpoint_refold_publishes_target_without_second_admission_or_dead_payload() {
    let big = "A".repeat(70_000);
    let idx = Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap();
    let mut target = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["x".into()])],
        Some(idx.clone()),
    )
    .unwrap();
    let mut current = target.clone();
    let mut before = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![big])],
        Some(idx.clone()),
    )
    .unwrap();
    let incoming = DataFrame::new(
        vec!["s".into()],
        vec![Column::str_from_options([None])],
        Some(idx),
    )
    .unwrap();
    let layout = FoldLayout::new(&target, |_| CombineOp::Replace).unwrap();
    let admitted = layout.admit(&target, &incoming).unwrap();
    let bar = admitted.bar(0).unwrap();
    let mut cache = None;
    let plan = bar
        .prepare_checkpoint(&mut current, &mut before, &mut cache, &[false], true, || Ok(()))
        .unwrap();

    // No 64 KiB+ allocation should occur when refolding a short cell to <NA> with a large `before`.
    let (res, fired) = fail_alloc(65_536, 0, || plan.refold(&mut target, true));
    assert!(
        !fired && res.is_ok(),
        "refold with NA replacement must not allocate before's 70 KiB string (fired={fired}, res={res:?})"
    );
    assert!(!target.column("s").unwrap().is_valid(0));
    let ColumnView::Str(buf, _) = current.column("s").unwrap().view() else {
        unreachable!()
    };
    assert_eq!(buf.buffers().1.as_slice(), b"");
}

#[test]
fn lead_history_join_allocates_exact_single_capacity() {
    let n = 4096usize;
    let reach = Reach {
        lookback: n,
        resume: 0,
        continuation: n + 1,
        history: History::Window,
    };
    let mut base = DataFrame::new(
        vec!["x".into(), "ma".into()],
        vec![
            Column::f64((0..2 * n + 2).map(|i| i as f64).collect()),
            Column::f64(vec![0.0; 2 * n + 2]),
        ],
        None,
    )
    .unwrap();
    base.set_computed("ma", Arc::new(()), reach).unwrap();

    // First slice creates a shared lead of n + 1 rows; second slice joins n older rows + 1 own row.
    let sub1 = base.rows(n + 1, 2 * n + 2, &NoReplay).unwrap();
    assert_eq!(sub1.lead_rows(), n + 1);

    let exact_bytes = (n + 1) * std::mem::size_of::<f64>();
    let (sub2, _, _, largest) = measure_allocs(|| sub1.rows(1, 2, &NoReplay));
    let sub2 = sub2.unwrap();
    assert_eq!(sub2.lead_rows(), n + 1);
    assert!(
        largest <= exact_bytes + 64,
        "lead_before join must allocate exact 1x ({exact_bytes} B), not doubled (largest={largest})"
    );

    // DataFrame::led must also allocate exact 1x when joining lead + visible rows.
    let vis = sub1.slice_data(0, 1).unwrap();
    let exact_led = (n + 1 + 1) * std::mem::size_of::<f64>();
    let (joined, _, _, largest_led) = measure_allocs(|| sub1.led(&vis, n + 1));
    let joined = joined.unwrap();
    assert_eq!(joined.height(), n + 2);
    assert!(
        largest_led <= exact_led + 64,
        "led join must allocate exact 1x ({exact_led} B), not doubled (largest={largest_led})"
    );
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
    let targets: std::collections::HashMap<String, DType> =
        names.iter().map(|name| (name.clone(), DType::Utf8)).collect();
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
    use volas_core::{BufferKind, Lifetime, MaterializationPlan, MemoryBudget, ShareKey, SharingMode};

    fn add(plan: &mut MaterializationPlan, ptr: usize) {
        plan.push(
            BufferKind::RawWords { count: 1, elem_bytes: 1 },
            SharingMode::Shared(ShareKey::ExternalPtr { tag: 0, ptr, len: 1 }),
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
        plan.admit(&mut budget)
    });
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
}
