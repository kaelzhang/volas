//! Admission and publication of window state and checkpoint words.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use volas_compute::metadata::{BollLine, LinregLine};
use volas_compute::resume::{KernelPoints, StepOutcome};
use volas_compute::{Clock, IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AllocLayout, VecLayout, WideSpillLayout};
use volas_core::{MemoryBudget, VolasError};

fn vec_bytes<T>(n: usize) -> u128 {
    VecLayout::<T>::new(n).exact_bytes().unwrap()
}

#[derive(Clone, Copy)]
struct Buffers {
    positions: usize,
    values: usize,
    fail_values: bool,
    fail_after_prefix: Option<usize>,
    allocations: usize,
    refusals: usize,
    live: isize,
    peak: isize,
}

thread_local! {
    static BUFFERS: Cell<Option<Buffers>> = const { Cell::new(None) };
}

struct Allocator;

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let mut refused = false;
        BUFFERS.with(|probe| {
            if let Some(mut buffers) = probe.get() {
                let bytes = layout.size();
                if bytes > buffers.positions && buffers.allocations > 0 {
                    if let Some(remaining) = buffers.fail_after_prefix.as_mut() {
                        if *remaining == 1 {
                            buffers.fail_after_prefix = None;
                            buffers.refusals += 1;
                            refused = true;
                        } else {
                            *remaining -= 1;
                        }
                    }
                }
                if !refused && layout.align() == 8 && (bytes == buffers.positions || bytes == buffers.values) {
                    if bytes == buffers.values && buffers.fail_values {
                        buffers.fail_values = false;
                        buffers.refusals += 1;
                        refused = true;
                    } else {
                        buffers.allocations += 1;
                        buffers.live += bytes as isize;
                        buffers.peak = buffers.peak.max(buffers.live);
                    }
                }
                probe.set(Some(buffers));
            }
        });
        if refused { return std::ptr::null_mut(); }
        // SAFETY: forwards the caller's layout unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        BUFFERS.with(|probe| {
            if let Some(mut buffers) = probe.get() {
                if layout.align() == 8 && (layout.size() == buffers.positions || layout.size() == buffers.values) {
                    buffers.live -= layout.size() as isize;
                    probe.set(Some(buffers));
                }
            }
        });
        // SAFETY: forwards the original pointer and layout unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }
}

fn probe<T>(extent: usize, fail_values: bool, run: impl FnOnce() -> T) -> (T, Buffers) {
    BUFFERS.set(Some(Buffers {
        positions: vec_bytes::<usize>(extent) as usize,
        values: vec_bytes::<Option<f64>>(extent) as usize,
        fail_values,
        fail_after_prefix: None,
        allocations: 0,
        refusals: 0,
        live: 0,
        peak: 0,
    }));
    let result = run();
    (result, BUFFERS.replace(None).unwrap())
}

fn checkpoint(codec: &IndicatorCodec, state: &volas_compute::resume::IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

#[test]
fn window_growth_admits_both_moves_and_preserves_capacity_on_refusal() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::Bollinger { period: 4, times: 2.0, line: BollLine::Upper },
        Default::default(),
    ).unwrap();
    let row_bytes = (vec_bytes::<usize>(1) + vec_bytes::<Option<f64>>(1)) as usize;
    let (budget_h, mut budget) = volas_core::test_support::capped_budget((3 * row_bytes) as u64 + 80);
    let mut scope = budget.scope();
    let mut storage = scope.sink("growing window");
    let mut state = codec.start(0, &mut storage).unwrap();
    assert_eq!(
        codec.advance_row(&mut state, 0, &[Some(1.0)], Clock::Observations, &mut storage).unwrap(),
        StepOutcome::Value(None),
    );
    let original = checkpoint(&codec, &state);
    let committed_before = budget_h.committed();
    let cursor = state.cursor();
    let mut too_small_budget = MemoryBudget::with_cap((3 * row_bytes - 1) as u64);
    let mut too_small_scope = too_small_budget.scope();
    let mut too_small = too_small_scope.sink("growing window");
    let (refused, bytes) = probe(2, false, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &mut too_small)
    });
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(bytes.live, 0);
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(state.cursor().next_row, cursor.next_row);

    let (refused, bytes) = probe(2, true, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &mut storage)
    });
    assert!(matches!(refused, Err(VolasError::Memory(message)) if message.message.contains("reserve 2 window entries")));
    assert_eq!((bytes.allocations, bytes.refusals, bytes.live), (1, 1, 0));
    assert_eq!(bytes.peak as u128, vec_bytes::<usize>(2));
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(state.cursor().next_row, cursor.next_row);
    assert_eq!(budget_h.committed(), committed_before);

    let (retry, bytes) = probe(2, false, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &mut storage)
    });
    // The deallocated old value buffer has the same size as the new
    // position buffer, so only the allocation peak is used on success.
    assert_eq!(bytes.peak as usize, 2 * row_bytes);
    assert_eq!(retry.unwrap(), StepOutcome::Value(None));

    let mut ample_budget = MemoryBudget::with_cap(1024);
    let mut ample_scope = ample_budget.scope();
    let mut ample = ample_scope.sink("growing window");
    for row in 2..5 {
        let got = codec.advance_row(&mut state, row, &[Some((row + 1) as f64)], Clock::Observations, &mut ample).unwrap();
        let expected = (row >= 3).then(|| (row as f64 - 0.5) + 5.0_f64.sqrt());
        assert_eq!(got, StepOutcome::Value(expected));
    }
    drop(state);
    drop(storage);
    drop(scope);
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn projection_refusal_discards_both_candidate_buffers() {
    const PERIOD: usize = 32;
    let row_bytes = (vec_bytes::<usize>(1) + vec_bytes::<Option<f64>>(1)) as usize;
    let cap = ((2 * PERIOD - 1) * row_bytes) as u64
        + WideSpillLayout::new().exact_bytes().unwrap() as u64;
    let (budget_h, mut budget) = volas_core::test_support::capped_budget(cap);
    let mut scope = budget.scope();
    let mut storage = scope.sink("regression projection");
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period: PERIOD, line: LinregLine::Slope },
        Default::default(),
    ).unwrap();
    let mut state = codec.start(0, &mut storage).unwrap();
    let input = |row| 2.0_f64.powi(1000 - 64 * row as i32);
    for row in 0..PERIOD - 1 {
        assert_eq!(
            codec.advance_row(&mut state, row, &[Some(input(row))], Clock::Observations, &mut storage).unwrap(),
            StepOutcome::Value(None),
        );
    }
    let original = checkpoint(&codec, &state);
    let committed_before = budget_h.committed();
    let last = PERIOD - 1;
    let (refused, bytes) = probe(PERIOD, false, || {
        codec.advance_row(&mut state, last, &[Some(input(last))], Clock::Observations, &mut storage)
    });
    assert!(matches!(refused, Err(VolasError::Memory(message)) if message.message.contains("linear regression recovery")));
    assert_eq!((bytes.refusals, bytes.live), (0, 0));
    assert!(bytes.allocations <= 4, "unexpected allocations: {}", bytes.allocations);
    assert!(bytes.peak as usize <= 2 * PERIOD * row_bytes + 512, "peak {}", bytes.peak);
    assert_eq!(state.cursor().next_row, last);
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(budget_h.committed(), committed_before);

    let mut ample_budget = MemoryBudget::with_cap(64 << 10);
    let mut ample_scope = ample_budget.scope();
    let mut ample = ample_scope.sink("regression projection");
    let value = codec.advance_row(&mut state, last, &[Some(input(last))], Clock::Observations, &mut ample).unwrap();
    // The first price contributes -6*2^1000 / (32*33). The remaining
    // terms alter it by less than 2^-63 relative, below the midpoint margin.
    assert_eq!(value, StepOutcome::Value(Some(-2.0_f64.powi(1000) / 176.0)));
    drop(state);
    drop(storage);
    drop(scope);
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn an_overwide_capture_cannot_grow_the_admitted_buffer() {
    let bytes = KernelPoints::uniform_capture_bytes(1, 1);
    let (budget_h, mut budget) = volas_core::test_support::capped_budget(bytes as u64);
    let mut points = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("one checkpoint");
        let pts = KernelPoints::try_with_uniform_in(1, 1, &mut sink).unwrap();
        drop(sink);
        scope.commit();
        pts
    };
    let mut called = false;
    assert!(matches!(
        points.try_capture(1, 2, |_| called = true),
        Err(VolasError::Value(_)),
    ));
    assert!(!called && points.is_empty());
    assert_eq!(points.allocated_bytes(), bytes);
    points.try_capture(1, 1, |words| words[0] = -0.0).unwrap();
    assert_eq!(points.at(1).unwrap()[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(budget_h.committed(), bytes);
    drop(points);
    assert_eq!(budget_h.committed(), 0);
}

#[cfg(volas_test_work)]
#[test]
fn bollinger_extreme_windows_advance_moments_with_linear_work() {
    use volas_compute::resume::{CaptureRequest, IndicatorInput};
    use volas_core::{Column, PhysicalRow, Validity};

    const ROWS: usize = 2_401;
    const PERIOD: usize = 801;
    let high = 2.0_f64.powi(600);
    let price = |i| if i % 2 == 0 { high } else { 1.0 };
    let mut budget = MemoryBudget::with_cap(64 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Bollinger { period: PERIOD, times: 2.0, line: BollLine::Upper },
        Default::default(),
    ).unwrap();
    let expected = |i| {
        if i + 1 < PERIOD { return None; }
        let highs = if i % 2 == 0 { PERIOD.div_ceil(2) } else { PERIOD / 2 };
        let width = PERIOD as f64;
        let variance = (highs * (PERIOD - highs)) as f64 / (width * width);
        Some(high * (highs as f64 / width + 2.0 * variance.sqrt()))
    };

    let validity = Validity::from_valid_iter(2 * ROWS, (0..2 * ROWS).map(|i| i % 2 == 0)).unwrap();
    let sparse = Column::f64_with((0..2 * ROWS).map(|i| price(i / 2)).collect(), validity).unwrap();
    let column = codec.column(&[&sparse], PhysicalRow(0), &mut budget).unwrap();
    for row in 0..ROWS {
        assert_eq!(column.is_valid(2 * row).then(|| column.get_f64(2 * row)), expected(row));
        assert!(!column.is_valid(2 * row + 1));
    }

    let mut scope = budget.scope();
    let mut storage = scope.sink("wide Bollinger");
    let mut owned = codec.start(0, &mut storage).unwrap();
    for row in 0..ROWS {
        let output = codec.advance_row(&mut owned, row, &[Some(price(row))], Clock::Observations, &mut storage).unwrap();
        assert_eq!(output, StepOutcome::Value(expected(row)), "owned row {row}");
    }

    let input = Column::f64((0..PERIOD).map(price).collect());
    let pass = codec
        .prepare_capture(CaptureRequest {
            input: IndicatorInput { columns: &[&input], origin: PhysicalRow(0) },
            rows: PhysicalRow(0)..PhysicalRow(PERIOD),
            marks: &[],
            initial: None,
        })
        .unwrap()
        .capture(&mut storage)
        .unwrap();
    let mut words = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut words).unwrap();
    let mut resumed = codec.restore(&words, &mut storage).unwrap();
    for row in PERIOD..ROWS {
        let output = codec.advance_row(&mut resumed, row, &[Some(price(row))], Clock::Observations, &mut storage).unwrap();
        assert_eq!(output, StepOutcome::Value(expected(row)), "resumed row {row}");
    }
}

#[test]
fn checkpoint_layout_overflow_precedes_budget_and_fixed_plan_refusal() {
    let (budget_h, mut budget) = volas_core::test_support::capped_budget(32);
    let width = isize::MAX as usize / size_of::<f64>() + 1;
    {
        let mut scope = budget.scope();
        let mut storage = scope.sink("checkpoint layout");
        assert!(matches!(
            KernelPoints::try_with_uniform_in(1, width, &mut storage),
            Err(VolasError::Overflow(_))
        ));
    }
    let mut room_budget = MemoryBudget::with_cap(128);
    let mut room_scope = room_budget.scope();
    let mut room = room_scope.sink("fixed checkpoint overflow");
    let mut points = KernelPoints::try_with_uniform_in(1, 1, &mut room).unwrap();
    assert!(matches!(
        points.try_capture(1, width, |_| panic!("impossible layout reached the encoder")),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        points.try_capture(1, 2, |_| panic!("plan contradiction reached the encoder")),
        Err(VolasError::Value(_))
    ));
    assert!(points.is_empty());
    assert_eq!(budget_h.committed(), 0);
}
