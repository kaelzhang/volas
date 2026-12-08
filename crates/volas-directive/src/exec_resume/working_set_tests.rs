use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_compute::window::WindowMetric;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use super::resume::execute_resume_in;
use crate::exec::{
    DirectiveExecPlan, execute, execute_with_resident,
    execute_with_states_and_anchors_in, initial_state,
};
use crate::frame_runtime::{advance_cached_in, PreparedCache};
use crate::operands::Frame;
use crate::{Ast, parse};

#[derive(Clone, Copy, Default)]
struct Heap {
    live: i128,
    peak: u128,
    largest: usize,
}

thread_local! {
    static HEAP: Cell<Option<Heap>> = const { Cell::new(None) };
}

struct Allocator;

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

fn account(added: usize, removed: usize) {
    let _ = HEAP.try_with(|counter| {
        if let Some(mut heap) = counter.get() {
            heap.live += added as i128 - removed as i128;
            heap.peak = heap.peak.max(heap.live.max(0) as u128);
            heap.largest = heap.largest.max(added);
            counter.set(Some(heap));
        }
    });
}

// SAFETY: the same pointer and layout are passed to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() { account(layout.size(), 0); }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        let result = unsafe { System.realloc(ptr, layout, bytes) };
        if !result.is_null() { account(bytes, layout.size()); }
        result
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        account(0, layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, Heap) {
    assert!(HEAP.replace(Some(Heap::default())).is_none());
    let value = f();
    (value, HEAP.replace(None).unwrap())
}

fn frame(rows: usize, missing: impl Fn(usize) -> bool) -> DataFrame {
    let column = |shift: f64| Column::f64((0..rows).map(|i| {
        if missing(i) { f64::NAN } else { 50.0 + (i % 41) as f64 / 4.0 + shift }
    }).collect());
    DataFrame::new(
        ["high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        vec![column(2.0), column(-2.0), column(0.0), column(100.0)],
        None,
    ).unwrap()
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|value| value.to_bits()).collect()
}

fn resume_cap(input: &DataFrame, node: &Ast, seed: &[f64], from: usize) -> u64 {
    let bytes = DirectiveExecPlan::continuation_peak(Frame::from(input), node, seed, from..input.height());
    u64::try_from(bytes).unwrap()
}

fn assert_admission_refused<T>(result: Result<T, VolasError>, role: &str, cap: u64, expression: &str) {
    assert!(matches!(result, Err(VolasError::Memory(message))
        if message.ends_with(&format!(
            "{role}: {} bytes exceed the memory budget of {cap} bytes", cap + 1,
        ))),
        "{expression}: expected {role} admission to refuse cap {cap}");
}

#[test]
fn resume_only_prices_storage_it_materializes() {
    const CUT: usize = 128;
    const ROWS: usize = 32_768;
    for (expression, sparse, unseeded) in [
        ("ma:20", false, false),
        ("cci:14", false, false),
        ("ema:9", false, false),
        ("ema:9", true, false),
        ("ema:9", false, true),
        ("ema:9 + ma:20", false, false),
    ] {
        let raw = frame(ROWS, |i| sparse && i >= CUT && i % 257 == 0 || unseeded && i < CUT - 4);
        let node = parse(expression).unwrap();
        let seed = initial_state(&raw, &node, CUT).unwrap().unwrap();
        let original = bits(&seed);
        let trim = if unseeded { CUT - 7 } else { 0 };
        let input = raw.slice_data(trim, ROWS).unwrap();
        let from = CUT - trim;
        let expected = execute(&raw, &node).unwrap();
        let expected_state = initial_state(&raw, &node, ROWS).unwrap().unwrap();
        let run = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_resume_in(&input, &node, &seed, from..input.height(), 0, &mut budget);
            assert_eq!(budget.committed(), 0);
            result
        };
        let cap = resume_cap(&input, &node, &seed, from);
        let (refusal, refused_heap) = measure(|| run(cap - 1));
        assert_admission_refused(refusal, "directive continuation", cap - 1, expression);
        let (result, heap) = measure(|| run(cap));
        let (tail, endpoint) = result.unwrap().unwrap();
        let live = heap.peak + size_of_val(seed.as_slice()) as u128;
        assert!(live * 100 <= u128::from(cap) * 101, "{expression}: measured {live}, cap {cap}");
        assert!(live <= u128::from(cap), "{expression}: measured {live}, cap {cap}");
        assert!(u128::from(cap) * 10 <= live * 11, "{expression}: measured {live}, cap {cap}");
        assert!(refused_heap.largest <= cap as usize, "{expression}");
        assert!(refused_heap.largest < (input.height() - from) * size_of::<f64>(), "{expression}");
        assert_eq!(bits(&seed), original, "{expression}");
        assert_eq!(bits(tail.as_f64().unwrap()), bits(&expected.as_f64().unwrap()[CUT..]), "{expression}");
        assert_eq!(bits(&endpoint), bits(&expected_state), "{expression}");
    }
}

#[test]
fn dispatch_and_capture_use_the_inspected_workspace() {
    let data = frame(4096, |_| false);
    let input = data.column("close").unwrap().as_f64().unwrap();
    let node = parse("median:37").unwrap();
    let plan = WindowMetric::Median.plan_f64(input, 37, 37).unwrap();
    let bytes = u64::try_from(plan.peak_bytes()).unwrap();
    let mut admission = volas_core::MaterializationPlan::new("direct window", input.len());
    let slot = admission.push_workspace(0, plan.peak_bytes());
    let mut admitted = admission.admit(&mut MemoryBudget::with_cap(Some(bytes))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    let direct = plan.run(input, &workspace, 0).unwrap();
    let run = |cap| execute_with_resident(&data, &node, (volas_core::host_memory() - cap) as u128);
    assert_eq!(bits(run(bytes).unwrap().as_f64().unwrap()), bits(&direct));
    assert!(matches!(run(bytes - 1), Err(VolasError::Memory(_))));

    for expression in ["sum:20", "ma:20", "vr:14", "cci:14"] {
        let node = parse(expression).unwrap();
        let cap = u64::try_from(DirectiveExecPlan::checkpoint_capture_peak(&data, &node)).unwrap();
        let mut short = MemoryBudget::with_cap(Some(cap - size_of::<f64>() as u64));
        let (result, heap) = measure(|| execute_with_states_and_anchors_in(&data, &node, &mut short));
        assert!(matches!(result, Err(VolasError::Memory(_))), "{expression}");
        assert_eq!(short.committed(), 0);
        assert!(heap.largest < size_of_val(input));
        let ((output, after, before, anchors), measured) = measure(|| {
            execute_with_states_and_anchors_in(&data, &node, &mut MemoryBudget::with_cap(Some(cap))).unwrap()
        });
        assert!(u128::from(cap) * 10 <= measured.peak * 11, "{expression}: planned {cap}, measured {}", measured.peak);
        assert_eq!(bits(output.as_f64().unwrap()), bits(execute(&data, &node).unwrap().as_f64().unwrap()));
        let width = after.as_ref().unwrap()[0].to_bits();
        assert_eq!(before.unwrap()[0].to_bits(), width);
        assert!(anchors.len() >= 2);
        assert!(anchors.iter().all(|point| point.state.as_ref().unwrap()[0].to_bits() == width));
    }
}

#[test]
fn a_refused_cache_workspace_keeps_the_row_and_endpoints() {
    const NAME: &str = "average";
    let mut data = frame(256, |_| false);
    let node: Arc<Ast> = Arc::new(parse("ma:20").unwrap().as_ref().clone());
    PreparedCache::prepare(&data, &node, NAME, 0).unwrap().publish(&mut data).unwrap();
    data.append(&frame(1, |_| false)).unwrap();
    let (old_tail, old_state) = data.computed_tail(NAME, 255).unwrap();
    let old_values = bits(old_tail.as_f64().unwrap());
    let old_state = old_state.map(|state| state.map(|state| {
        bits(state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref())
    }));
    let mut plan = volas_core::MaterializationPlan::new("cache row", 1);
    let slot = plan.push_workspace(0, 1);
    let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(1))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    assert!(matches!(advance_cached_in(&mut data, NAME, &node, (256, 0), None, &workspace), Err(VolasError::Memory(_))));
    let (tail, state) = data.computed_tail(NAME, 255).unwrap();
    assert_eq!(bits(tail.as_f64().unwrap()), old_values);
    assert_eq!(state.map(|state| state.map(|state| {
        bits(state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref())
    })), old_state);
    assert!(data.has_stale_computed());
}

#[test]
fn recovery_respects_the_request_during_capture_and_continuation() {
    // Exact expansions draw on conditional workspace. Give them a fixed request
    // allowance after independently checking each structural admission boundary.
    const RECOVERY_ALLOWANCE: u64 = 1 << 20;
    let n = 72;
    let spread: Vec<_> = (0..n).map(|row| 2.0f64.powi(-1020 + (row % 35) * 60)).collect();
    let turns: Vec<_> = (0..n).map(|row| [0.5, 1.25, 1.5, 0.5][row as usize % 4]).collect();
    let mut quotients = vec![1.0; n as usize];
    let d = 2.0f64.powi(-600);
    let b = 2.0f64.powi(600);
    quotients[n as usize - 8..].copy_from_slice(&[3.0*d, 12.0*d, d, 8.0*d, b, b, 0.0, -b]);
    for (expression, close) in [
        ("sum:36", &spread), ("cci:36", &spread), ("cmf:20", &turns), ("cmf:4", &turns),
        ("vr:14", &turns), ("coppock:4,4,4", &quotients),
    ] {
        let data = DataFrame::new(
            ["high", "low", "close", "volume"].map(str::to_owned).to_vec(),
            vec![Column::f64(vec![2.0; close.len()]), Column::f64(vec![0.0; close.len()]),
                Column::f64(close.clone()), Column::f64(vec![f64::MAX; close.len()])],
            None,
        ).unwrap();
        let node = parse(expression).unwrap();
        let expected = execute(&data, &node).unwrap();
        let cut = data.height() - 1;
        let seed = initial_state(&data, &node, cut).unwrap().unwrap();
        let original = bits(&seed);
        let resume = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_resume_in(&data, &node, &seed, cut..data.height(), 0, &mut budget);
            assert_eq!(budget.committed(), 0);
            result
        };
        let cap = resume_cap(&data, &node, &seed, cut);
        let (refusal, heap) = measure(|| resume(cap - 1));
        assert_admission_refused(refusal, "directive continuation", cap - 1, expression);
        assert!(heap.largest < size_of_val(close.as_slice()), "{expression}");
        if expression == "cmf:4" {
            // The compact volume FIFO alone needs more than the structural room
            // left after the row, previous kernel and staged kernel are resident.
            assert!(matches!(resume(cap), Err(VolasError::Memory(message))
                if message == "cannot reserve 4 directive continuation"));
        }
        let (result, heap) = measure(|| resume(cap + RECOVERY_ALLOWANCE));
        assert!(heap.peak + size_of_val(seed.as_slice()) as u128 <= u128::from(cap + RECOVERY_ALLOWANCE), "{expression}");
        let (tail, state) = result.unwrap().unwrap();
        assert_eq!(bits(&seed), original);
        assert_eq!(tail.get_f64(0).to_bits(), expected.get_f64(cut).to_bits(), "{expression}");

        let capture = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_with_states_and_anchors_in(&data, &node, &mut budget);
            if result.is_err() { assert_eq!(budget.committed(), 0); }
            result
        };
        let cap = u64::try_from(DirectiveExecPlan::checkpoint_capture_peak(&data, &node)).unwrap();
        let (refusal, heap) = measure(|| capture(cap - 1));
        assert_admission_refused(refusal, "directive working values", cap - 1, expression);
        assert!(heap.largest < size_of_val(close.as_slice()), "{expression}");
        let (result, heap) = measure(|| capture(cap + RECOVERY_ALLOWANCE));
        assert!(heap.peak <= u128::from(cap + RECOVERY_ALLOWANCE), "{expression}");
        let (output, after, before, _) = result.unwrap();
        assert_eq!(bits(output.as_f64().unwrap()), bits(expected.as_f64().unwrap()), "{expression}");
        assert_eq!(bits(&state), bits(after.as_deref().unwrap()), "{expression}");
        assert_eq!(original, bits(before.as_deref().unwrap()), "{expression}");
    }
}
