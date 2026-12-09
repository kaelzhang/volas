use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_compute::window::WindowMetric;
use volas_core::{Checkpoint, Column, DataFrame, MemoryBudget, Validity, VolasError};
use crate::exec::{
    DirectiveExecPlan, execute, execute_with_resident,
    capture, execute_resume, execute_with_states_and_anchors_in, initial_state,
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
    let column = |shift: f64| Column::f64_with(
        (0..rows).map(|i| if missing(i) { 0.0 } else { 50.0 + (i % 41) as f64 / 4.0 + shift }).collect(),
        Validity::from_valid_iter(rows, (0..rows).map(|i| !missing(i))).unwrap(),
    ).unwrap();
    DataFrame::new(
        ["high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        vec![column(2.0), column(-2.0), column(0.0), column(100.0)],
        None,
    ).unwrap()
}

fn value_bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len()).map(|row| column.is_valid(row).then(|| column.get_f64(row).to_bits())).collect()
}

fn checkpoint_bits(point: &Checkpoint) -> Vec<u64> {
    bits(point.state.as_deref().unwrap())
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|value| value.to_bits()).collect()
}

fn resume_cap(input: &DataFrame, node: &Ast, seed: &Checkpoint, from: usize) -> u64 {
    let bound = crate::bind::bind_for_execution(input, node).unwrap();
    let bytes = DirectiveExecPlan::continuation_peak(
        Frame::from(input), &bound, seed.state.as_deref().unwrap(), from..input.height(),
    );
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
        let seed = capture(&raw, &node, CUT, Default::default()).unwrap().unwrap();
        let original = checkpoint_bits(&seed);
        let trim = if unseeded { CUT - 7 } else { 0 };
        let input = raw.slice_data(trim, ROWS).unwrap();
        let from = CUT - trim;
        let expected = execute(&raw, &node, Default::default()).unwrap();
        let expected_state = initial_state(&raw, &node, ROWS, Default::default()).unwrap().unwrap();
        let run = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_resume(&input, &node, &seed, from..input.height(), 0, Default::default(), &mut budget);
            if result.is_err() { assert_eq!(budget.committed(), 0); }
            result
        };
        let cap = resume_cap(&input, &node, &seed, from);
        let (refusal, refused_heap) = measure(|| run(cap - 1));
        assert_admission_refused(refusal, "directive continuation", cap - 1, expression);
        let (result, heap) = measure(|| run(cap));
        let (tail, endpoint) = result.unwrap_or_else(|error| panic!("{expression}: {error}")).unwrap();
        let live = heap.peak + size_of_val(seed.state.as_deref().unwrap()) as u128;
        assert!(live * 100 <= u128::from(cap) * 101, "{expression}: measured {live}, cap {cap}");
        assert!(live <= u128::from(cap), "{expression}: measured {live}, cap {cap}");
        assert!(u128::from(cap) * 10 <= live * 11, "{expression}: measured {live}, cap {cap}");
        assert!(refused_heap.largest <= cap as usize, "{expression}");
        assert!(refused_heap.largest < (input.height() - from) * size_of::<f64>(), "{expression}");
        assert_eq!(checkpoint_bits(&seed), original, "{expression}");
        assert_eq!(value_bits(&tail), value_bits(&expected)[CUT..], "{expression}");
        assert_eq!(checkpoint_bits(&endpoint), bits(&expected_state), "{expression}");
    }
}

#[test]
fn dispatch_and_capture_use_the_inspected_workspace() {
    let data = frame(4096, |_| false);
    let input = data.column("close").unwrap().as_f64().unwrap();
    let node = parse("median:37").unwrap();
    let source = data.column("close").unwrap();
    let request = volas_compute::window::WindowRequest::Trailing {
        window: 37, min_periods: 37, center: false, metric: WindowMetric::Median,
        options: Default::default(),
    };
    let bytes = u64::try_from(request.peak_bytes(source, None).unwrap()).unwrap();
    let direct = request.run(source, None, &mut MemoryBudget::with_cap(Some(bytes))).unwrap();
    let run = |cap| execute_with_resident(&data, &node, Default::default(), (volas_core::host_memory() - cap) as u128);
    let result = run(bytes).unwrap();
    assert_eq!(result.validity_mask(true), direct.validity_mask(true));
    for row in 0..result.len() {
        if result.is_valid(row) {
            assert_eq!(result.get_f64(row).to_bits(), direct.get_f64(row).to_bits(), "row {row}");
        }
    }
    assert!(matches!(run(bytes - 1), Err(VolasError::Memory(_))));

    for expression in ["sum:20", "ma:20", "vr:14", "cci:14"] {
        let node = parse(expression).unwrap();
        let cap = u64::try_from(DirectiveExecPlan::checkpoint_capture_peak(&data, &node)).unwrap();
        let mut short = MemoryBudget::with_cap(Some(cap - size_of::<f64>() as u64));
        let (result, heap) = measure(|| execute_with_states_and_anchors_in(&data, &node, Default::default(), &mut short));
        assert!(matches!(result, Err(VolasError::Memory(_))), "{expression}");
        assert_eq!(short.committed(), 0);
        assert!(heap.largest < size_of_val(input));
        let ((output, after, before, anchors), measured) = measure(|| {
            execute_with_states_and_anchors_in(&data, &node, Default::default(), &mut MemoryBudget::with_cap(Some(cap))).unwrap()
        });
        assert!(u128::from(cap) * 10 <= measured.peak * 11, "{expression}: planned {cap}, measured {}", measured.peak);
        assert_eq!(value_bits(&output), value_bits(&execute(&data, &node, Default::default()).unwrap()));
        let tag = after.as_ref().unwrap()[0].to_bits();
        assert_eq!(before.unwrap()[0].to_bits(), tag);
        assert!(anchors.len() >= 2);
        assert!(anchors.iter().all(|point| point.state.as_ref().unwrap()[0].to_bits() == tag));
    }
}

#[test]
fn a_refused_cache_workspace_keeps_the_row_and_endpoints() {
    const NAME: &str = "average";
    let mut data = frame(256, |_| false);
    let node: Arc<Ast> = Arc::new(crate::bind_frame(
        &parse("ma:20").unwrap(), &|name| name == "close", NAME,
    ).unwrap());
    PreparedCache::prepare(&data, &node, NAME, 0, Default::default()).unwrap().publish(&mut data).unwrap();
    data.append(&frame(1, |_| false)).unwrap();
    let (old_tail, old_state) = data.computed_tail(NAME, 255).unwrap();
    let old_values = value_bits(&old_tail);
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
    assert_eq!(value_bits(&tail), old_values);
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
    let mut cmf_structural_refusal = None;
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
        let expected = execute(&data, &node, Default::default()).unwrap();
        let cut = data.height() - 1;
        let seed = capture(&data, &node, cut, Default::default()).unwrap().unwrap();
        assert!(seed.state.is_some(), "{expression}: expected a carried state");
        let original = checkpoint_bits(&seed);
        let resume = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_resume(&data, &node, &seed, cut..data.height(), 0, Default::default(), &mut budget);
            if result.is_err() { assert_eq!(budget.committed(), 0); }
            result
        };
        let cap = resume_cap(&data, &node, &seed, cut);
        if expression == "cmf:4" {
            // A single-point proof now reserves one slot, leaving space for
            // recovery in the same fixed budget.
            let (tail, _) = resume(4_464).unwrap().unwrap();
            assert_eq!(tail.get_f64(0).to_bits(), expected.get_f64(cut).to_bits(), "{expression}");
        }
        if expression == "cmf:20" {
            assert!(matches!(resume(5_104), Err(VolasError::Memory(_))), "{expression}");
        }
        let (refusal, heap) = measure(|| resume(cap - 1));
        assert_admission_refused(refusal, "directive continuation", cap - 1, expression);
        assert!(heap.largest < size_of_val(close.as_slice()), "{expression}");
        if expression == "cmf:4" {
            // The compact volume FIFO alone needs more than the structural room
            // left after the row, previous kernel and staged kernel are resident.
            cmf_structural_refusal = Some((cap, resume(cap).map(|_| ())));
        }
        assert_eq!(checkpoint_bits(&seed), original);
        let (result, heap) = measure(|| resume(cap + RECOVERY_ALLOWANCE));
        assert!(heap.peak + size_of_val(seed.state.as_deref().unwrap()) as u128 <= u128::from(cap + RECOVERY_ALLOWANCE), "{expression}");
        let (tail, state) = result.unwrap().unwrap();
        assert_eq!(checkpoint_bits(&seed), original);
        assert_eq!(tail.get_f64(0).to_bits(), expected.get_f64(cut).to_bits(), "{expression}");

        let capture = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = execute_with_states_and_anchors_in(&data, &node, Default::default(), &mut budget);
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
        assert_eq!(value_bits(&output), value_bits(&expected), "{expression}");
        assert_eq!(checkpoint_bits(&state), bits(after.as_deref().unwrap()), "{expression}");
        assert_eq!(original, bits(before.as_deref().unwrap()), "{expression}");
    }
    let (cap, exact) = cmf_structural_refusal.expect("CMF:4 was exercised");
    assert!(matches!(&exact, Err(VolasError::Memory(message))
        if message == "cannot reserve 4 directive continuation"), "cmf:4 at {cap}: {exact:?}");
}

#[test]
fn wide_i64_hhv_observation_window_drops_compact_before_mapping() {
    const ROWS: usize = 8192;
    let base = (1i64 << 53) + 1;
    let high = Column::i64_from_options(
        (0..ROWS).map(|row| (row != 0).then_some(base + row as i64)),
    );
    let data = DataFrame::new(vec!["high".into()], vec![high], None).unwrap();
    let node = parse("hhv:3").unwrap();
    let (result, heap) = measure(|| execute(&data, &node, Default::default()));
    let output = result.unwrap();

    assert!(!output.is_valid(0));
    assert!(!output.is_valid(1));
    assert!(!output.is_valid(2));
    assert_eq!(output.as_i64().unwrap()[3], base + 3);
    assert_eq!(output.as_i64().unwrap()[ROWS - 1], base + (ROWS - 1) as i64);

    let present = ROWS - 1;
    let values_bytes = present * size_of::<i64>() + present.div_ceil(8);
    let mapping_bytes = ROWS * size_of::<Option<usize>>();
    let output_bytes = ROWS * size_of::<i64>() + ROWS.div_ceil(8);
    // Peak occurs while values, mapping, and either positions or output are live;
    // compact (present * 8 = 65_528 B) must already be dropped before mapping is allocated.
    let expected_peak_upper = (values_bytes + mapping_bytes + output_bytes + 8192) as u128;
    assert!(
        heap.peak <= expected_peak_upper,
        "peak {} exceeded {} (compact was not dropped before mapping)",
        heap.peak,
        expected_peak_upper,
    );
}
