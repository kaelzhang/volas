//! Round-3 red-first regression tests for `volas-core` (`CA-I2`, `CA-I3`, `AR-04`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use volas_core::column::CastPlan;
use volas_core::datetime::EpochUnit;
use volas_core::index::SharedIndex;
use volas_core::{
    Buffer, CastTarget, Column, DType, DataFrame, DatetimeParseErrors, FloatNaNMode, Index,
    IndexKind, MemoryBudget, Reduction, ReductionOptions, Scalar, Tz, VolasError,
};

struct TestAllocator;

static FAULT_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_THREAD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_TAG: Cell<u8> = const { Cell::new(0) };
    static REFUSE_TARGET: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static WATCH_LAYOUT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static WATCH_STATE: RefCell<Option<(MemoryBudget, Arc<AtomicU64>)>> =
        const { RefCell::new(None) };
}

fn current_thread_tag() -> usize {
    THREAD_TAG
        .try_with(|cell| cell.as_ptr() as usize)
        .unwrap_or(0)
}

fn should_refuse(layout: Layout) -> bool {
    let active = ACTIVE_THREAD.load(Ordering::Relaxed);
    if active == 0 || active != current_thread_tag() || std::thread::panicking() {
        return false;
    }
    REFUSE_TARGET
        .try_with(|cell| {
            let Some((wanted_size, rem)) = cell.get() else {
                return false;
            };
            if layout.size() != wanted_size {
                return false;
            }
            if rem <= 1 {
                cell.set(None);
                true
            } else {
                cell.set(Some((wanted_size, rem - 1)));
                false
            }
        })
        .unwrap_or(false)
}

// SAFETY: Delegates directly to `System` with unchanged layouts and pointers.
unsafe impl GlobalAlloc for TestAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_refuse(layout) {
            return std::ptr::null_mut();
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_refuse(layout) {
            return std::ptr::null_mut();
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_layout = Layout::from_size_align_unchecked(new_size, layout.align());
        if should_refuse(new_layout) {
            return std::ptr::null_mut();
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !ptr.is_null() {
            let matches = WATCH_LAYOUT
                .try_with(|w| w.get() == Some((layout.size(), layout.align())))
                .unwrap_or(false);
            if matches {
                let _ = WATCH_STATE.try_with(|s| {
                    if let Ok(guard) = s.try_borrow() {
                        if let Some((budget, min_observed)) = guard.as_ref() {
                            min_observed.fetch_min(budget.report().reserved_bytes, Ordering::SeqCst);
                        }
                    }
                });
            }
        }
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: TestAllocator = TestAllocator;

struct RefusalGuard;

impl RefusalGuard {
    fn install(wanted_size: usize, ordinal: usize) -> Self {
        assert!(ordinal > 0);
        let tag = current_thread_tag();
        assert_ne!(tag, 0);
        REFUSE_TARGET.with(|c| {
            assert!(c.replace(Some((wanted_size, ordinal))).is_none());
        });
        ACTIVE_THREAD.store(tag, Ordering::SeqCst);
        Self
    }

    fn disarm(self) -> bool {
        ACTIVE_THREAD.store(0, Ordering::SeqCst);
        let fired = REFUSE_TARGET.with(|c| c.replace(None)).is_none();
        std::mem::forget(self);
        fired
    }
}

impl Drop for RefusalGuard {
    fn drop(&mut self) {
        ACTIVE_THREAD.store(0, Ordering::SeqCst);
        let _ = REFUSE_TARGET.try_with(|c| c.set(None));
    }
}

fn refuse_nth_size<T>(wanted_size: usize, ordinal: usize, f: impl FnOnce() -> T) -> (T, bool) {
    let guard = RefusalGuard::install(wanted_size, ordinal);
    let out = f();
    let fired = guard.disarm();
    (out, fired)
}

struct DeallocLayoutWatch;

impl DeallocLayoutWatch {
    fn install(layout: Layout, budget: MemoryBudget, min_observed: Arc<AtomicU64>) -> Self {
        WATCH_STATE.with(|s| {
            *s.borrow_mut() = Some((budget, min_observed));
        });
        WATCH_LAYOUT.with(|w| w.set(Some((layout.size(), layout.align()))));
        Self
    }
}

impl Drop for DeallocLayoutWatch {
    fn drop(&mut self) {
        WATCH_LAYOUT.with(|w| w.set(None));
        let prev = WATCH_STATE.with(|s| s.borrow_mut().take());
        drop(prev);
    }
}

fn assert_col_vec_drops_before_refund<S, T>(
    label: &str,
    width: usize,
    budget: &MemoryBudget,
    mut prepare: impl FnMut() -> S,
    mut op: impl FnMut(S) -> volas_core::Result<T>,
) {
    let _fault_guard = FAULT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let layout = Layout::array::<Column>(width).expect("column vec layout");
    let col_vec_bytes = layout.size() as u64;
    let shared_index_bytes = SharedIndex::BYTES as usize;
    assert!(col_vec_bytes > 0);
    assert!(shared_index_bytes > 0);
    let base = budget.report().reserved_bytes;

    let mut saw_error = false;
    let mut completed = false;
    for ord in 1..=16 {
        let state = prepare();
        let min_observed = Arc::new(AtomicU64::new(u64::MAX));
        let watch = DeallocLayoutWatch::install(layout, budget.clone(), Arc::clone(&min_observed));
        let (res, fired) = refuse_nth_size(shared_index_bytes, ord, || op(state));
        drop(watch);

        if !fired {
            let out = res.unwrap_or_else(|err| {
                panic!("{label}: expected Ok once refusal no longer fires (ord={ord}), got {err:?}")
            });
            drop(out);
            assert_eq!(
                budget.report().reserved_bytes,
                base,
                "{label}: ledger must return to baseline after success"
            );
            completed = true;
            break;
        }

        match res {
            Err(err) => {
                saw_error = true;
                assert!(
                    matches!(err, VolasError::Memory(_)),
                    "{label} (ord={ord}): expected Memory error on SharedIndex OOM, got {err:?}"
                );
                let observed = min_observed.load(Ordering::SeqCst);
                if observed != u64::MAX {
                    assert!(
                        observed >= base + col_vec_bytes,
                        "{label} (ord={ord}): AR7 §5.2 drop-before-refund violation: \
                         Vec<Column> ({col_vec_bytes} B) deallocated when budget.reserved_bytes \
                         was already {observed} (< baseline {base} + {col_vec_bytes})"
                    );
                }
                assert_eq!(
                    budget.report().reserved_bytes,
                    base,
                    "{label} (ord={ord}): ledger must return to baseline after OOM"
                );
            }
            Ok(out) => {
                drop(out);
                assert_eq!(budget.report().reserved_bytes, base);
            }
        }
    }
    assert!(
        completed,
        "{label}: SharedIndex OOM sweep did not exhaust matching allocations within 16 steps"
    );
    assert!(saw_error, "{label}: OOM sweep never observed a SharedIndex Memory refusal");
}

// ── CA-I2: DataFrame::reduce_all_funded mixed I64 + F64 float64 domain guard ─

#[test]
fn ca_i2_reduce_all_mixed_i64_f64_rejects_out_of_f64_domain_power_of_two() {
    let budget = MemoryBudget::with_cap_and_quantum(64 * 1024, 64);
    let df = DataFrame::new(
        vec!["i".into(), "f".into()],
        vec![Column::i64(vec![1i64 << 54]), Column::f64(vec![1.0])],
        None,
    )
    .unwrap();

    for op in [
        Reduction::Mean,
        Reduction::Sum,
        Reduction::Std { ddof: 1 },
        Reduction::Var { ddof: 1 },
        Reduction::Std { ddof: 0 },
        Reduction::Var { ddof: 0 },
    ] {
        let res = df.reduce_all_funded(op, ReductionOptions::default(), &budget);
        assert!(
            matches!(res, Err(VolasError::PrecisionLoss(_))),
            "reduce_all_funded({op:?}) on mixed i64 (2^54) + f64 (1.0) must reject with PrecisionLoss, got {res:?}"
        );
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // Negative power of two outside |x| <= 2^53 must also be rejected.
    let neg_df = DataFrame::new(
        vec!["i".into(), "f".into()],
        vec![Column::i64(vec![-(1i64 << 54)]), Column::f64(vec![1.0])],
        None,
    )
    .unwrap();
    for op in [Reduction::Mean, Reduction::Sum] {
        let res = neg_df.reduce_all_funded(op, ReductionOptions::default(), &budget);
        assert!(
            matches!(res, Err(VolasError::PrecisionLoss(_))),
            "reduce_all_funded({op:?}) on mixed i64 (-2^54) + f64 (1.0) must reject with PrecisionLoss, got {res:?}"
        );
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn ca_i2_reduce_all_mixed_i64_f64_preserves_minmax_and_in_domain_reductions() {
    let budget = MemoryBudget::with_cap_and_quantum(64 * 1024, 64);

    // Min / Max compare exact values and return representable extremes without float64 arithmetic.
    let extreme_df = DataFrame::new(
        vec!["i".into(), "f".into()],
        vec![Column::i64(vec![1i64 << 54]), Column::f64(vec![1.0])],
        None,
    )
    .unwrap();
    assert_eq!(
        extreme_df
            .reduce_all_funded(Reduction::Min, ReductionOptions::default(), &budget)
            .unwrap(),
        Scalar::F64(1.0)
    );
    assert_eq!(
        extreme_df
            .reduce_all_funded(Reduction::Max, ReductionOptions::default(), &budget)
            .unwrap(),
        Scalar::F64((1i64 << 54) as f64)
    );
    assert_eq!(budget.report().reserved_bytes, 0);

    // Mixed I64 + F64 with every integer inside |x| <= 2^53 must continue to succeed.
    let in_domain_df = DataFrame::new(
        vec!["i".into(), "f".into()],
        vec![
            Column::i64(vec![1i64 << 53, -(1i64 << 53)]),
            Column::f64(vec![2.0, 4.0]),
        ],
        None,
    )
    .unwrap();
    assert_eq!(
        in_domain_df
            .reduce_all_funded(Reduction::Sum, ReductionOptions::default(), &budget)
            .unwrap(),
        Scalar::F64(6.0)
    );
    assert_eq!(
        in_domain_df
            .reduce_all_funded(Reduction::Mean, ReductionOptions::default(), &budget)
            .unwrap(),
        Scalar::F64(1.5)
    );
    let var = in_domain_df
        .reduce_all_funded(Reduction::Var { ddof: 1 }, ReductionOptions::default(), &budget)
        .unwrap();
    assert!(matches!(var, Scalar::F64(v) if v.is_finite() && v > 0.0));
    let std = in_domain_df
        .reduce_all_funded(Reduction::Std { ddof: 1 }, ReductionOptions::default(), &budget)
        .unwrap();
    assert!(matches!(std, Scalar::F64(s) if s.is_finite() && s > 0.0));
    assert_eq!(budget.report().reserved_bytes, 0);
}

// ── CA-I3: CastPlan::for_layout_bytes for non-Coerce Utf8 -> Datetime ────────

fn non_coerce_utf8_dt_targets() -> [CastTarget<'static>; 3] {
    [
        CastTarget::DType(DType::Datetime),
        CastTarget::Datetime { unit: EpochUnit::Nanoseconds },
        CastTarget::Ingest {
            unit: EpochUnit::Nanoseconds,
            format: None,
            tz: &Tz::Utc,
            errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        },
    ]
}

#[test]
fn ca_i3_utf8_to_datetime_layout_bytes_includes_validity_bitmap_for_non_coerce_targets() {
    let targets = non_coerce_utf8_dt_targets();
    for len in [1usize, 2, 64, 65, 130] {
        let expected_bitmap_bytes = (len.div_ceil(64) as u128) * 8;
        let expected_total = (len as u128) * 8 + expected_bitmap_bytes;
        for target in targets {
            let dense_plan = CastPlan::for_layout_bytes(DType::Utf8, len, false, target).unwrap();
            let nullable_plan = CastPlan::for_layout_bytes(DType::Utf8, len, true, target).unwrap();
            assert_eq!(
                dense_plan, expected_total,
                "for_layout_bytes(Utf8, len={len}, has_nulls=false, {target:?}) must include validity bitmap ({expected_bitmap_bytes} B)"
            );
            assert_eq!(
                dense_plan, nullable_plan,
                "Utf8 -> Datetime worst-case layout must match nullable plan even when source has no nulls ({target:?}, len={len})"
            );
        }

        // Formatted Ingest{Raise} also treats "NaT"/whitespace as missing.
        let formatted_raise = CastTarget::Ingest {
            unit: EpochUnit::Nanoseconds,
            format: Some("%Y-%m-%d"),
            tz: &Tz::Utc,
            errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        };
        let dense_fmt = CastPlan::for_layout_bytes(DType::Utf8, len, false, formatted_raise).unwrap();
        let nullable_fmt = CastPlan::for_layout_bytes(DType::Utf8, len, true, formatted_raise).unwrap();
        assert_eq!(
            dense_fmt, nullable_fmt,
            "formatted Ingest{{Raise}} Utf8 -> Datetime must include validity bitmap (len={len})"
        );
    }
}

#[test]
fn ca_i3_utf8_to_datetime_with_nat_or_whitespace_fits_for_layout_bytes_budget() {
    let targets = non_coerce_utf8_dt_targets();
    for missing_token in ["NaT", "   "] {
        // Put valid timestamps first and the missing token at row 64 so
        // FundedValidityBuilder allocates a 2-word (16 B) packed bitmap.
        let mut cells = vec!["2024-01-02".to_string(); 64];
        cells.push(missing_token.to_string());
        let col = Column::str(cells);
        assert!(!col.has_missing());

        for target in targets {
            let planned =
                CastPlan::for_layout_bytes(DType::Utf8, col.len(), col.has_missing(), target)
                    .unwrap();
            let budget = MemoryBudget::with_cap_and_quantum(planned as u64, 1);
            let out = col.astype_funded(target, &budget).unwrap_or_else(|err| {
                panic!(
                    "astype_funded({target:?}) with token {missing_token:?} OOM'd under \
                     CastPlan::for_layout_bytes cap ({planned} B): {err:?}"
                )
            });
            assert_eq!(out.dtype(), DType::Datetime);
            assert!(out.is_valid(0));
            assert!(!out.is_valid(64));
            drop(out);
            assert_eq!(budget.report().reserved_bytes, 0);
        }
    }
}

// ── AR-04: DataFrame drop-before-refund on SharedIndex::try_new_funded failure ─

#[test]
fn ar04_set_column_funded_drops_columns_vec_before_hold_on_shared_index_oom() {
    let budget = MemoryBudget::with_cap_and_quantum(1024 * 1024, 1);
    let mut col = Column::f64(vec![1.0, 2.0]);
    col.admit_on(&budget, "pre-admit").unwrap();

    assert_col_vec_drops_before_refund(
        "set_column_funded",
        1,
        &budget,
        || DataFrame::try_new_funded(vec![], vec![], None, None, &budget).unwrap(),
        |mut df| {
            df.set_column_funded("a", col.clone(), &budget)?;
            Ok(df)
        },
    );

    drop(col);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn ar04_reset_index_funded_drops_columns_vec_before_hold_on_shared_index_oom() {
    let budget = MemoryBudget::with_cap_and_quantum(1024 * 1024, 1);
    let idx = Index::new_funded(None, IndexKind::Int64(Buffer::from_vec(vec![10, 20])), &budget).unwrap();
    let df = DataFrame::try_new_funded(
        vec!["a".into(), "b".into(), "c".into()],
        vec![Column::i64(vec![1, 2]), Column::i64(vec![3, 4]), Column::i64(vec![5, 6])],
        Some(idx),
        None,
        &budget,
    )
    .unwrap();

    assert_col_vec_drops_before_refund(
        "reset_index_funded",
        3,
        &budget,
        || (),
        |()| df.reset_index_funded(None, &budget),
    );

    drop(df);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn ar04_mode_funded_drops_columns_vec_before_hold_on_shared_index_oom() {
    let budget = MemoryBudget::with_cap_and_quantum(1024 * 1024, 1);
    let df = DataFrame::try_new_funded(
        vec!["a".into(), "b".into(), "c".into()],
        vec![Column::i64(vec![1, 1, 2]), Column::i64(vec![3, 3, 4]), Column::i64(vec![5, 5, 6])],
        None,
        None,
        &budget,
    )
    .unwrap();

    assert_col_vec_drops_before_refund(
        "mode_funded",
        3,
        &budget,
        || (),
        |()| df.mode_funded(true, &budget),
    );

    drop(df);
    assert_eq!(budget.report().reserved_bytes, 0);
}
