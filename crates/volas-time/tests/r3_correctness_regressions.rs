//! Round-3 correctness regression tests for `volas-time` (`CB-I1`, `AR-02`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, CombineOp, Cumulator, FormingBar, FormingEdit, TimeError, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

#[derive(Clone, Copy)]
enum RefusalMode {
    OnNthName(usize),
    NextAfterNames(usize),
}

#[derive(Clone, Copy)]
struct ProbeState {
    budget: *const MemoryBudget,
    col_vec_layout: (usize, usize),
    name_layout: (usize, usize),
    mode: RefusalMode,
    names_seen: usize,
    arm_next: bool,
    refused: bool,
    reserved_at_col_dealloc: Option<u64>,
}

thread_local! {
    static PROBE: Cell<Option<ProbeState>> = const { Cell::new(None) };
}

struct ProbeAllocator;

#[global_allocator]
static ALLOCATOR: ProbeAllocator = ProbeAllocator;

fn should_refuse(layout: Layout) -> bool {
    PROBE
        .try_with(|cell| {
            let Some(mut state) = cell.get() else {
                return false;
            };
            let mut refuse = false;
            if state.arm_next {
                state.arm_next = false;
                state.refused = true;
                refuse = true;
            } else if !state.refused && (layout.size(), layout.align()) == state.name_layout {
                state.names_seen += 1;
                match state.mode {
                    RefusalMode::OnNthName(target) if state.names_seen == target => {
                        state.refused = true;
                        refuse = true;
                    }
                    RefusalMode::NextAfterNames(target) if state.names_seen == target => {
                        state.arm_next = true;
                    }
                    _ => {}
                }
            }
            cell.set(Some(state));
            refuse
        })
        .unwrap_or(false)
}

// SAFETY: Delegates directly to `System` with unchanged layouts and pointers.
unsafe impl GlobalAlloc for ProbeAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_refuse(layout) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_refuse(layout) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = PROBE.try_with(|cell| {
            if let Some(mut state) = cell.get() {
                if state.refused
                    && state.reserved_at_col_dealloc.is_none()
                    && (layout.size(), layout.align()) == state.col_vec_layout
                {
                    // Disarm temporarily while querying the budget report.
                    cell.set(None);
                    // SAFETY: `state.budget` points to a live `MemoryBudget` clone owned by
                    // `run_with_probe`'s stack frame, cleared on drop by `ProbeGuard`.
                    let reserved = unsafe { &*state.budget }.report().reserved_bytes;
                    state.reserved_at_col_dealloc = Some(reserved);
                    cell.set(Some(state));
                }
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct ProbeGuard;

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        let _ = PROBE.try_with(|cell| cell.set(None));
    }
}

fn run_with_probe<R>(
    observer: &MemoryBudget,
    col_vec_layout: (usize, usize),
    name_layout: (usize, usize),
    mode: RefusalMode,
    f: impl FnOnce() -> R,
) -> (R, ProbeState) {
    let initial = ProbeState {
        budget: observer as *const MemoryBudget,
        col_vec_layout,
        name_layout,
        mode,
        names_seen: 0,
        arm_next: false,
        refused: false,
        reserved_at_col_dealloc: None,
    };
    assert!(
        PROBE.with(|cell| cell.replace(Some(initial))).is_none(),
        "nested probe not supported"
    );
    let _guard = ProbeGuard;
    let result = f();
    let final_state = PROBE.with(|cell| cell.replace(None)).unwrap();
    (result, final_state)
}

fn f64_frame(ts: &[i64], vals: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vals.to_vec())],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn wide_named_frame(width: usize, name_len: usize, ts: &[i64]) -> DataFrame {
    let names: Vec<String> = (0..width)
        .map(|i| {
            let prefix = format!("c{i:03}_");
            let pad = name_len.checked_sub(prefix.len()).unwrap();
            format!("{prefix}{}", "k".repeat(pad))
        })
        .collect();
    let cols: Vec<Column> = (0..width)
        .map(|i| Column::f64(vec![i as f64 + 1.0; ts.len()]))
        .collect();
    DataFrame::new(
        names,
        cols,
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

/// `CB-I1`: Multi-row cross-ledger rollover via `Cumulator::append` -> `stage_grouped`
/// must prune dead owner leases from prior periods on other ledgers instead of cloning
/// `forming.leases` verbatim and leaking old-period charges indefinitely.
#[test]
fn cb_i1_cumulator_stage_grouped_rollover_prunes_dead_cross_ledger_leases() {
    let mut budget_a = MemoryBudget::with_cap_and_quantum(1 << 22, 1);
    let mut budget_b = MemoryBudget::with_cap_and_quantum(1 << 22, 1);
    let mut budget_c = MemoryBudget::with_cap_and_quantum(1 << 22, 1);

    // Step 1 (ledger A): start Period 0 with 4096 rows (~64 KiB backing buffers on ledger A).
    let ts_p0: Vec<i64> = (0..4096).collect();
    let vals_p0 = vec![1.0; 4096];
    let p0 = f64_frame(&ts_p0, &vals_p0);
    let mut cum = Cumulator::from_frame_in_budget(
        &p0,
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Sum, []),
        &mut budget_a,
    )
    .unwrap();

    // Step 2 (ledger A): 1-row same-period append doubles capacity on ledger A (~128 KiB),
    // leaving ample spare slots for in-place append.
    cum.append(&f64_frame(&[4096], &[1.0]), &mut budget_a)
        .unwrap();

    // Step 3 (ledger B): 1-row same-period append writes in-place into ledger A's backing
    // buffers, acquiring a cross-ledger serving lease on ledger B inside `forming.leases`.
    cum.append(&f64_frame(&[4097], &[1.0]), &mut budget_b)
        .unwrap();
    let b_during_p0 = budget_b.report().reserved_bytes;
    assert!(
        b_during_p0 >= 64 * 1024,
        "expected ledger B to hold cross-ledger serving lease for period-0 bars, got {b_during_p0}"
    );

    // Step 4 (ledger C): multi-row append into Period 1 forces `stage_grouped` rollover,
    // dropping Period 0's raw bars and replacing the open state with Period 1 on ledger C.
    cum.append(&f64_frame(&[MIN, MIN + 1], &[2.0, 3.0]), &mut budget_c)
        .unwrap();

    assert_eq!(
        budget_b.report().reserved_bytes,
        0,
        "CB-I1: stage_grouped rollover leaked dead period-0 owner leases on ledger B \
         (still {} bytes live; had {b_during_p0} bytes before rollover)",
        budget_b.report().reserved_bytes
    );

    // Verify cumulated values remain intact and all ledgers reclaim cleanly on drop.
    let frame = cum.frame(&mut budget_c).unwrap();
    assert_eq!(frame.height(), 2);
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap(), &[4098.0, 5.0]);
    drop(frame);
    drop(cum);
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(budget_b.report().reserved_bytes, 0);
    assert_eq!(budget_c.report().reserved_bytes, 0);
}

/// `AR-02`: On OOM during column-name or `SharedIndex` allocation in `concat_snapshot`
/// (`cumulate.rs:308-409`) and `own_slice_funded` / `FrameParts::into_frame`
/// (`fold_plan.rs:31-54, 195-298`), `Vec<Column>` must free its heap buffer strictly
/// BEFORE `cols_hold` refunds its reservation to the budget (AR7 §5.2).
#[test]
fn ar_02_concat_snapshot_and_own_slice_drop_columns_before_refunding_hold() {
    const WIDTH: usize = 64;
    const NAME_LEN: usize = 257;

    let col_layout = Layout::array::<Column>(WIDTH).unwrap();
    let col_vec_layout = (col_layout.size(), col_layout.align());
    let col_vec_bytes = col_layout.size() as u64;
    let name_layout = (NAME_LEN, 1usize);

    // Part 1: `concat_snapshot` via `Cumulator::frame`.
    {
        let two_periods = wide_named_frame(WIDTH, NAME_LEN, &[0, MIN]);
        let mut budget = MemoryBudget::with_cap_and_quantum(1 << 24, 1);
        let cum = Cumulator::from_frame_in_budget(
            &two_periods,
            TimeFrame::Min1,
            AggSpec::new(CombineOp::Replace, []),
            &mut budget,
        )
        .unwrap();

        let base = budget.report().reserved_bytes;
        // Measure the exact footprint of `open = self.last_funded(budget)` held by
        // `Cumulator::frame` while `concat_snapshot` unwinds.
        let open_bytes = {
            let open = cum.last(&mut budget).unwrap().unwrap();
            let bytes = budget.report().reserved_bytes - base;
            drop(open);
            bytes
        };
        assert_eq!(budget.report().reserved_bytes, base);

        let observer = budget.clone();
        for (label, mode) in [
            ("concat_snapshot names OOM", RefusalMode::OnNthName(WIDTH)),
            (
                "concat_snapshot SharedIndex OOM",
                RefusalMode::NextAfterNames(WIDTH),
            ),
        ] {
            let (result, probe) =
                run_with_probe(&observer, col_vec_layout, name_layout, mode, || {
                    cum.frame(&mut budget)
                });
            let err = result.err();
            assert!(
                matches!(&err, Some(VolasError::Memory(_))),
                "{label}: expected Memory refusal, got {err:?}"
            );
            assert!(probe.refused, "{label}: refusal did not fire");
            let reserved_at_dealloc = probe
                .reserved_at_col_dealloc
                .expect("expected to observe Vec<Column> dealloc during unwind");
            let expected_floor = base + open_bytes + col_vec_bytes;
            assert!(
                reserved_at_dealloc >= expected_floor,
                "AR-02 ({label}): AR7 §5.2 refund-before-drop violation: Vec<Column> ({col_vec_bytes}B) \
                 was freed when budget held {reserved_at_dealloc}B (expected >= {expected_floor}B = \
                 base {base}B + open {open_bytes}B + cols_hold {col_vec_bytes}B)"
            );
            assert_eq!(
                budget.report().reserved_bytes,
                base,
                "{label}: leaked reservation bytes on unwind"
            );
        }

        drop(cum);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // Part 2: `own_slice_funded` & `FrameParts::into_frame` via `FormingBar::prepare`
    // on a non-strict (duplicate-timestamp) batch that enters `own_run` -> `own_slice`.
    {
        let empty = wide_named_frame(WIDTH, NAME_LEN, &[]);
        let dup_batch = wide_named_frame(WIDTH, NAME_LEN, &[0, 1_000_000_000]);
        let mut budget = MemoryBudget::with_cap_and_quantum(1 << 24, 1);
        let mut fb = FormingBar::seeded(
            TimeFrame::Min1,
            AggSpec::new(CombineOp::Replace, []),
            &empty,
            &mut budget,
        )
        .unwrap();

        let base = budget.report().reserved_bytes;
        let observer = budget.clone();
        for (label, mode) in [
            ("own_slice names OOM", RefusalMode::OnNthName(WIDTH)),
            (
                "own_slice SharedIndex OOM",
                RefusalMode::NextAfterNames(WIDTH),
            ),
        ] {
            let (result, probe) =
                run_with_probe(&observer, col_vec_layout, name_layout, mode, || {
                    fb.prepare(
                        FormingEdit::Append {
                            fine: &dup_batch,
                            tz: &Tz::Utc,
                            index_name: None,
                        },
                        |_, _| Ok(()),
                        &mut budget,
                    )
                });
            let err = result.err();
            assert!(
                matches!(&err, Some(TimeError::Core(VolasError::Memory(_)))),
                "{label}: expected Memory refusal, got {err:?}"
            );
            assert!(probe.refused, "{label}: refusal did not fire");
            let reserved_at_dealloc = probe
                .reserved_at_col_dealloc
                .expect("expected to observe Vec<Column> dealloc during unwind");
            let expected_floor = base + col_vec_bytes;
            assert!(
                reserved_at_dealloc >= expected_floor,
                "AR-02 ({label}): AR7 §5.2 refund-before-drop violation: Vec<Column> ({col_vec_bytes}B) \
                 was freed when budget held {reserved_at_dealloc}B (expected >= {expected_floor}B = \
                 base {base}B + cols_hold {col_vec_bytes}B)"
            );
            assert_eq!(
                budget.report().reserved_bytes,
                base,
                "{label}: leaked reservation bytes on unwind"
            );
        }

        drop(fb);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}
