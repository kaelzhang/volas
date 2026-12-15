//! Admission and publication of window state and checkpoint words.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use volas_compute::metadata::{BollLine, LinregLine};
use volas_compute::resume::{KernelPoints, StepOutcome};
use volas_compute::{Clock, IndicatorCodec, IndicatorKernel};
use volas_core::{MemoryBudget, VolasError};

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
        positions: extent * size_of::<usize>(),
        values: extent * size_of::<Option<f64>>(),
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
    let row_bytes = size_of::<usize>() + size_of::<Option<f64>>();
    let budget = MemoryBudget::with_cap(Some((3 * row_bytes) as u64));
    let storage = budget.workspace("growing window");
    let mut state = codec.start(0, &storage).unwrap();
    assert_eq!(
        codec.advance_row(&mut state, 0, &[Some(1.0)], Clock::Observations, &storage).unwrap(),
        StepOutcome::Value(None),
    );
    let original = checkpoint(&codec, &state);
    let cursor = state.cursor();
    let too_small = MemoryBudget::with_cap(Some((3 * row_bytes - 1) as u64)).workspace("growing window");
    let (refused, bytes) = probe(2, false, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &too_small)
    });
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(bytes.live, 0);
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(state.cursor().next_row, cursor.next_row);

    let (refused, bytes) = probe(2, true, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &storage)
    });
    assert!(matches!(refused, Err(VolasError::Memory(message)) if message.contains("reserve 2 window entries")));
    assert_eq!((bytes.allocations, bytes.refusals, bytes.live), (1, 1, 0));
    assert_eq!(bytes.peak as usize, 2 * size_of::<usize>());
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(state.cursor().next_row, cursor.next_row);
    assert_eq!(budget.committed(), 0);

    let (retry, bytes) = probe(2, false, || {
        codec.advance_row(&mut state, 1, &[Some(2.0)], Clock::Observations, &storage)
    });
    // The deallocated old value buffer has the same size as the new
    // position buffer, so only the allocation peak is used on success.
    assert_eq!(bytes.peak as usize, 2 * row_bytes);
    assert_eq!(retry.unwrap(), StepOutcome::Value(None));

    let ample = MemoryBudget::with_cap(Some(1024)).workspace("growing window");
    for row in 2..5 {
        let got = codec.advance_row(&mut state, row, &[Some((row + 1) as f64)], Clock::Observations, &ample).unwrap();
        let expected = (row >= 3).then(|| (row as f64 - 0.5) + 5.0_f64.sqrt());
        assert_eq!(got, StepOutcome::Value(expected));
    }
}

#[test]
fn projection_refusal_discards_both_candidate_buffers() {
    const PERIOD: usize = 32;
    let row_bytes = size_of::<usize>() + size_of::<Option<f64>>();
    let cap = ((2 * PERIOD - 1) * row_bytes) as u64;
    let budget = MemoryBudget::with_cap(Some(cap));
    let storage = budget.workspace("regression projection");
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period: PERIOD, line: LinregLine::Slope },
        Default::default(),
    ).unwrap();
    let mut state = codec.start(0, &storage).unwrap();
    let input = |row| 2.0_f64.powi(1000 - 64 * row as i32);
    for row in 0..PERIOD - 1 {
        assert_eq!(
            codec.advance_row(&mut state, row, &[Some(input(row))], Clock::Observations, &storage).unwrap(),
            StepOutcome::Value(None),
        );
    }
    let original = checkpoint(&codec, &state);
    let last = PERIOD - 1;
    let (refused, bytes) = probe(PERIOD, false, || {
        codec.advance_row(&mut state, last, &[Some(input(last))], Clock::Observations, &storage)
    });
    assert!(matches!(refused, Err(VolasError::Memory(message)) if message.contains("linear regression recovery")));
    assert_eq!((bytes.allocations, bytes.refusals, bytes.live), (2, 0, 0));
    assert_eq!(bytes.peak as usize, PERIOD * row_bytes);
    assert_eq!(state.cursor().next_row, last);
    assert_eq!(checkpoint(&codec, &state), original);
    assert_eq!(budget.committed(), 0);

    let ample = MemoryBudget::with_cap(Some(64 << 10)).workspace("regression projection");
    let value = codec.advance_row(&mut state, last, &[Some(input(last))], Clock::Observations, &ample).unwrap();
    // The first price contributes -6*2^1000 / (32*33). The remaining
    // terms alter it by less than 2^-63 relative, below the midpoint margin.
    assert_eq!(value, StepOutcome::Value(Some(-2.0_f64.powi(1000) / 176.0)));
}

#[test]
fn an_overwide_capture_cannot_grow_the_admitted_buffer() {
    let bytes = size_of::<(usize, std::ops::Range<usize>)>() + size_of::<f64>();
    let budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut points = KernelPoints::try_with_uniform_workspace(1, 1, budget.workspace("one checkpoint")).unwrap();
    let mut called = false;
    assert!(matches!(
        points.try_capture(1, 2, |_| called = true),
        Err(VolasError::Value(_)),
    ));
    assert!(!called && points.is_empty());
    assert_eq!(points.allocated_bytes(), bytes as u128);
    points.try_capture(1, 1, |words| words[0] = -0.0).unwrap();
    assert_eq!(points.at(1).unwrap()[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(budget.committed(), 0);
}

#[cfg(volas_test_work)]
#[test]
fn bollinger_extreme_windows_advance_moments_with_linear_work() {
    use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
    use volas_core::{Column, Scalar, Validity, materialization::StateWorkspace};
    use volas_numeric::exact::work::measure_work;

    const ROWS: usize = 2_401;
    const PERIOD: usize = 801;
    let high = 2.0_f64.powi(600);
    let price = |i| if i % 2 == 0 { high } else { 1.0 };
    let mut budget = MemoryBudget::with_cap(Some(64 << 20));
    let storage = budget.workspace("wide Bollinger");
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
    let (column, _) = measure_work(48 * ROWS, || codec.column(&[&sparse], 0, &mut budget).unwrap());
    for row in 0..ROWS {
        assert_eq!(column.is_valid(2 * row).then(|| column.get_f64(2 * row)), expected(row));
        assert!(!column.is_valid(2 * row + 1));
    }

    let mut owned = codec.start(0, &storage).unwrap();
    let (_, work) = measure_work(48 * ROWS, || {
        for row in 0..ROWS {
            let output = codec.advance_row(&mut owned, row, &[Some(price(row))], Clock::Observations, &storage).unwrap();
            assert_eq!(output, StepOutcome::Value(expected(row)), "owned row {row}");
        }
    });
    assert!(work >= ROWS);

    let input = Column::f64((0..PERIOD).map(price).collect());
    let pass = codec.capture_pass(&[&input], 0, 0..PERIOD, &[], &storage).unwrap();
    let mut layouts = [RingLayout::default()];
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    let mut seeds = [RingSeed::default()];
    codec.seed_ring(&pass.after, &mut seeds).unwrap();
    let bytes = RingBuffer::required_bytes(&layouts).unwrap();
    let mut ring_workspace = StateWorkspace::admit("wide Bollinger ring", 0, bytes, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut admitted = ring_workspace.claim(1, bytes).unwrap();
    let write = |snapshot: RingSnapshot<'_>, words: &mut [f64]| {
        volas_compute::write_ring_state(snapshot, 0..1, words)
    };
    let mut ring = RingBuffer::open(&layouts, &seeds, pass.after.len(), write, &mut admitted).unwrap().unwrap();
    let width = codec.ring_state_words().unwrap();
    let (_, work) = measure_work(48 * ROWS, || {
        for row in PERIOD..ROWS {
            let resident = ring.allocated_bytes();
            let mut step = ring.step(RingRow::Last, width);
            let output = codec.advance_scalar_ring(
                &mut step, 0, row, &[Scalar::F64(price(row))], Clock::Observations, &storage, resident,
            ).unwrap();
            assert_eq!(output, StepOutcome::Value(expected(row)), "borrowed row {row}");
            assert!(step.prepare());
            assert!(ring.commit_staged());
        }
    });
    assert!(work >= ROWS - PERIOD);
}

#[test]
fn declined_and_failed_capture_keep_fixed_capacity_and_prior_words() {
    let bytes = 2 * size_of::<(usize, std::ops::Range<usize>)>() + 24 * size_of::<f64>();
    let budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut points = KernelPoints::try_with_workspace(2, 16, budget.workspace("two checkpoints")).unwrap();
    points.try_capture(2, 8, |words| words.fill(-0.0)).unwrap();
    let resident = (2 * size_of::<(usize, std::ops::Range<usize>)>() + 16 * size_of::<f64>()) as u128;
    assert_eq!(points.allocated_bytes(), resident);

    points.try_capture_if(3, 8, |words| {
        words.extend_from_slice(&[1.0; 8])?;
        Ok(false)
    }).unwrap();
    assert!(matches!(
        points.try_capture_if(3, 8, |words| {
            words.extend_from_slice(&[2.0; 9])?;
            Ok(true)
        }),
        Err(VolasError::Value(_))
    ));
    assert_eq!(points.allocated_bytes(), resident);
    assert_eq!(points.len(), 1);
    assert!(points.at(2).unwrap().iter().all(|word| word.to_bits() == (-0.0_f64).to_bits()));
    assert!(points.at(3).is_none());
    points.try_capture(3, 8, |words| words.fill(3.0)).unwrap();
    assert_eq!(points.at(3), Some(&[3.0; 8][..]));
}

#[test]
fn checkpoint_layout_overflow_precedes_budget_and_fixed_plan_refusal() {
    let budget = MemoryBudget::with_cap(Some(32));
    let width = isize::MAX as usize / size_of::<f64>() + 1;
    let storage = budget.workspace("checkpoint layout");
    assert!(matches!(
        KernelPoints::try_with_uniform_workspace(1, width, storage.clone()),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        volas_compute::StateWordArena::try_with_uniform_workspace(1, width, storage),
        Err(VolasError::Overflow(_))
    ));
    let room = MemoryBudget::with_cap(Some(128)).workspace("fixed checkpoint overflow");
    let mut points = KernelPoints::try_with_uniform_workspace(1, 1, room).unwrap();
    assert!(matches!(
        points.try_capture(1, width, |_| panic!("impossible layout reached the encoder")),
        Err(VolasError::Overflow(_))
    ));
    assert!(matches!(
        points.try_capture(1, 2, |_| panic!("plan contradiction reached the encoder")),
        Err(VolasError::Value(_))
    ));
    assert!(points.is_empty());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn covered_mavp_refusals_discard_staged_prefix_and_candidate_capacity() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_core::Column;

    let budget = MemoryBudget::with_cap(Some(1 << 20));
    let ample = budget.workspace("covered MAVP");
    let prices = Column::f64(vec![20.0, 21.0, 22.0, 23.0]);
    let periods = Column::f64(vec![2.0; 4]);
    let source = MavpSource { prices: &prices, selectors: &periods, coverage: 0..4, keep_from: 0 };
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 3, matype: MaKind::from_matype(1).unwrap() },
        Default::default(),
    ).unwrap();
    let pass = codec.capture_mavp_pass(&source, 0..2, &[], &ample).unwrap();
    let mut state = codec.restore(&pass.after, &ample).unwrap();
    for (row, expected) in [(2, 21.5), (3, 22.5)] {
        let before = checkpoint(&codec, &state);
        let cursor = state.cursor();
        let quote = codec.quote_mavp_retention(&state, &source).unwrap();
        let evict = MavpSource { keep_from: row, coverage: source.coverage.clone(), ..source };
        let next_quote = codec.quote_mavp_retention(&state, &evict).unwrap();
        let expected_words = codec.quote_mavp_step(&state, &evict).unwrap().words;
        // The old allocation and the replacement prefix fit concurrently.
        // The next allocation, for the first lane or its preview, cannot fit.
        let cap = next_quote.peak_state_bytes + next_quote.retained_price_bytes;
        let restricted = MemoryBudget::with_cap(Some(cap as u64));
        assert!(matches!(
            codec.advance_mavp(&mut state, &evict, &restricted.workspace("MAVP prefix and candidates")),
            Err(VolasError::Memory(_))
        ));
        let after = codec.quote_mavp_retention(&state, &source).unwrap();
        assert_eq!(cursor, state.cursor());
        assert_eq!(before, checkpoint(&codec, &state));
        assert_eq!((after.words, after.peak_state_bytes, after.retained_price_bytes),
            (quote.words, quote.peak_state_bytes, quote.retained_price_bytes));
        assert_eq!(restricted.committed(), 0);

        assert_eq!(codec.advance_mavp(&mut state, &evict, &ample).unwrap(), Some(expected));
        assert_eq!(state.word_len(), expected_words);
    }
    assert_eq!(budget.committed(), 0);
}

#[test]
fn covered_mavp_allocator_refusal_after_prefix_growth_preserves_the_old_state() {
    use volas_compute::resume::{MaKind, MavpSource};
    use volas_core::Column;

    let budget = MemoryBudget::with_cap(Some(1 << 20));
    let workspace = budget.workspace("covered MAVP allocator");
    let prices = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let periods = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 3.0]);
    let source = MavpSource { prices: &prices, selectors: &periods, coverage: 0..5, keep_from: 0 };
    let evict = MavpSource { prices: &prices, selectors: &periods, coverage: 0..5, keep_from: 2 };
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 4, matype: MaKind::from_matype(1).unwrap() },
        Default::default(),
    ).unwrap();
    let pass = codec.capture_mavp_pass(&source, 0..4, &[], &workspace).unwrap();
    // The eviction covers two observations, each with an absolute row and a value.
    let prefix_bytes = 2 * size_of::<(usize, f64)>();
    for fail in [1, 2] {
        let mut state = codec.restore(&pass.after, &workspace).unwrap();
        let checkpoint_before = checkpoint(&codec, &state);
        let quote = || codec.quote_mavp_step(&state, &evict).map(|quote| (
            quote.words, quote.peak_state_bytes, quote.retained_price_bytes
        )).unwrap();
        let before = quote();
        let cursor = state.cursor();
        BUFFERS.set(Some(Buffers {
            positions: prefix_bytes, values: 0, fail_values: false, fail_after_prefix: Some(fail),
            allocations: 0, refusals: 0, live: 0, peak: 0,
        }));
        let result = codec.advance_mavp(&mut state, &evict, &workspace);
        let allocation = BUFFERS.replace(None).unwrap();
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(allocation.refusals, 1, "allocation {fail} after the prefix");
        assert!(allocation.peak >= prefix_bytes as isize);
        assert_eq!(allocation.live, 0);
        assert_eq!(state.cursor(), cursor);
        assert_eq!(checkpoint(&codec, &state), checkpoint_before);
        let after = codec.quote_mavp_step(&state, &evict).unwrap();
        assert_eq!((after.words, after.peak_state_bytes, after.retained_price_bytes), before);
        assert_eq!(budget.committed(), 0);
        // EMA(3) seeds at the mean of 1,2,3 and then advances with alpha 1/2.
        assert_eq!(codec.advance_mavp(&mut state, &evict, &workspace).unwrap(), Some(4.0));
        assert_eq!(state.word_len(), before.0);
    }
}
