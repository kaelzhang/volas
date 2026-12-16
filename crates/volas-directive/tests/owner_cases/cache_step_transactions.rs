use crate::session_fixtures as session;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use volas_compute::ring::{RingLayout, RingSnapshot, RingTail};
use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Result, VolasError};
use volas_compute::{Clock, IndicatorOptions};

use session::capture;
use crate::frame_runtime::advance_cached_fixture;
use volas_directive::PreparedCache;
use volas_directive::live::{CachePublication, Checkpoint, ComputedContinuation, LiveFrame};
use volas_directive::{Ast, parse};

const CACHE: &str = "indicator";
const POSITIONS: IndicatorOptions = IndicatorOptions {
    window_clock: Clock::Positions, recursive_clock: Clock::Observations, nan_policy: NanPolicy::Propagate,
};

thread_local! {
    static WIDE_ALLOCS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static STATE_ALLOCS: Cell<Option<[(usize, usize); 2]>> = const { Cell::new(None) };
}

struct Allocator;

static ALLOCATOR: Allocator = Allocator;

// SAFETY: allocation and deallocation forward the original layout to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = STATE_ALLOCS.try_with(|counter| {
                if let Some(mut allocations) = counter.get() {
                    for (bytes, count) in &mut allocations {
                        *count += usize::from(layout.size() == *bytes);
                    }
                    counter.set(Some(allocations));
                }
            });
            let _ = WIDE_ALLOCS.try_with(|counter| {
                if let Some((threshold, count)) = counter.get().filter(|(threshold, _)| layout.size() >= *threshold) {
                    counter.set(Some((threshold, count + 1)));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn frame(start: usize, end: usize, missing: Option<usize>) -> DataFrame {
    let column = |offset: f64| Column::f64((start..end).map(|row| {
        if Some(row) == missing { f64::NAN } else { 40.0 + (row % 31) as f64 / 8.0 + offset }
    }).collect());
    DataFrame::new(
        ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        vec![column(-0.25), column(2.0), column(-2.0), column(0.0), column(100.0)],
        None,
    ).unwrap()
}

fn bound(frame: &LiveFrame, expression: &str) -> Ast {
    volas_directive::bind_frame(&parse(expression).unwrap(), &|name| frame.frame().has_column(name)).unwrap()
}

fn prepare(frame: &mut LiveFrame, node: &Ast) {
    PreparedCache::prepare_in(frame, node, CACHE, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
}

fn words_bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

fn values_bits(frame: &LiveFrame) -> Vec<u64> {
    words_bits(frame.frame().column(CACHE).unwrap().as_f64().unwrap())
}

fn endpoints(frame: &LiveFrame) -> ComputedContinuation {
    frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.into_iter().find(|state| state.name == CACHE).unwrap()
}

fn assert_endpoints(left: &ComputedContinuation, right: &ComputedContinuation) {
    assert_eq!(left.valid_rows, right.valid_rows);
    assert_eq!(left.since, right.since);
    let after = |state: &ComputedContinuation| state.state.as_ref().map(|state| (state.binding.covered.end - 1, words_bits(&state.words)));
    let before = |state: &ComputedContinuation| state.state_before_last.as_ref().map(|state| words_bits(&state.words));
    assert_eq!(after(left), after(right));
    assert_eq!(before(left), before(right));
}

fn assert_fresh(frame: &LiveFrame, source: &DataFrame, node: &Ast) {
    let options = frame.computed_options(CACHE).unwrap();
    let (values, after, before, _) = crate::owner_cases::PeriodicCapture::new(source, node, options).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(values_bits(frame), words_bits(values.as_f64().unwrap()));
    let got = endpoints(frame);
    assert_eq!(got.valid_rows, frame.height());
    assert_eq!(got.state.as_ref().map(|state| state.binding.covered.end - 1), after.as_ref().map(|_| frame.height() - 1));
    assert_eq!(got.state.as_ref().map(|state| words_bits(&state.words)), after.as_deref().map(words_bits));
    assert_eq!(got.state_before_last.as_ref().map(|state| words_bits(&state.words)), before.as_deref().map(words_bits));
}

#[test]
fn cache_step_covers_slots_seeding_and_long_chains() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let long = (2..=10).map(|period| format!("ema:{period}")).collect::<Vec<_>>().join(" + ");
        for (expr, seed, seed_missing) in [
            ("cci:14", 64, false),
            ("willr:14", 64, false),
            ("willr:14", 64, true),
            ("willr:1", 64, false),
            ("accbands.upper:14", 64, false),
            ("rsi:14", 64, true),
            ("ema:5", 4, true),
            (long.as_str(), 64, false),
            ("ema:5 + ma:3@(ema:4)", 64, true),
        ] {
            let mut cached = LiveFrame::new(frame(0, seed, None)).unwrap();
            let node = bound(&cached, expr);
            prepare(&mut cached, &node);
            for (replace, missing) in [(false, seed_missing), (true, false)] {
                let mut input = frame(seed, seed + 1, missing.then_some(seed));
                let mut source = LiveFrame::new(frame(0, seed + 1, missing.then_some(seed))).unwrap();
                if replace {
                    if !seed_missing {
                        let before = endpoints(&cached);
                        cached.append_folded(&input, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
                        if !cached.has_stale_computed() {
                            assert_endpoints(&endpoints(&cached), &before);
                            assert_fresh(&cached, source.frame(), &node);
                        }
                        input = frame(seed + 1, seed + 2, None);
                        source.append_folded(&input, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
                    }
                    cached.append_folded(&input, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
                } else {
                    cached.append_rows(&input, &mut volas_core::MemoryBudget::host_default()).unwrap();
                }
                assert!(cached.has_stale_computed(), "{expr}");
                if expr.starts_with("willr:") {
                    let mut refreshed = cached.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
                    refreshed
                        .refresh_cached(Some(CACHE), &mut volas_core::MemoryBudget::host_default())
                        .unwrap();
                    assert_fresh(&refreshed, source.frame(), &node);
                }
                let before_step = endpoints(&cached);
                let before_values = values_bits(&cached);
                let refresh = (expr == "ema:5" && replace).then(|| cached.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap());
                let stepped = advance_cached_fixture(&mut cached, CACHE, &node, (seed, 0), None, &mut volas_core::MemoryBudget::host_default()).unwrap();
                if let Some(mut refreshed) = refresh {
                    // The fifth complete input seeds the existing live session.
                    let expected = volas_directive::execute(source.frame(), &node, Default::default()).unwrap();
                    assert!(matches!(stepped, Some(volas_core::Scalar::F64(value))
                        if value.to_bits() == expected.get_f64(seed).to_bits()));
                    assert_eq!(values_bits(&cached)[..seed], before_values[..seed]);
                    let seeded = endpoints(&cached);
                    assert_eq!(
                        seeded.state_before_last.as_ref().map(|state| words_bits(&state.words)),
                        before_step.state.as_ref().map(|state| words_bits(&state.words)),
                    );
                    let (published, result) = refreshed.refresh_cached_reporting(
                        Some(CACHE),
                        &mut volas_core::MemoryBudget::host_default(),
                    );
                    result.unwrap();
                    assert!(published);
                    assert_fresh(&refreshed, source.frame(), &node);
                } else {
                    assert!(stepped.is_some(), "{expr}, replace={replace}, missing={missing}");
                }
                assert_fresh(&cached, source.frame(), &node);
            }
        }
    });
}

fn stale_frozen_chain(width: usize) -> (LiveFrame, Ast) {
    // The child can advance, but the top-level window has no scalar row evaluator.
    let expression = format!("midpoint:2@(ma:{width})");
    let n = 3 * width;
    let mut cached = LiveFrame::new(frame(0, n, None)).unwrap();
    let node = bound(&cached, &expression);
    // The physical window is reproducible from the child's carried output ring.
    PreparedCache::prepare_in(&cached, &node, CACHE, 0, POSITIONS, &mut volas_core::MemoryBudget::host_default())
        .unwrap().publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default()).unwrap();
    cached.append_rows(&frame(n, n + 1, None), &mut volas_core::MemoryBudget::host_default()).unwrap();
    (cached, node)
}

fn decline_frozen(width: usize) -> usize {
    let n = 3 * width;
    let (mut cached, node) = stale_frozen_chain(width);
    let before = endpoints(&cached);
    let values = values_bits(&cached);
    assert_eq!(before.valid_rows, n);
    WIDE_ALLOCS.set(Some((width * size_of::<f64>(), 0)));
    let value = advance_cached_fixture(&mut cached, CACHE, &node, (n, 0), None, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let (_, calls) = WIDE_ALLOCS.replace(None).unwrap();
    assert_eq!(value, None);
    assert_endpoints(&endpoints(&cached), &before);
    assert_eq!(values_bits(&cached), values);
    calls
}

#[test]
fn a_declined_frozen_step_opens_the_tail_once() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        for width in [128, 1024, 8192] {
            assert_eq!(decline_frozen(width), 1, "width {width}");
        }
    });
}

#[test]
fn refresh_of_a_declined_frozen_step_allocates_only_the_new_chain_state() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        for width in [128, 1024, 8192] {
            let (mut cached, node) = stale_frozen_chain(width);
            let prior = endpoints(&cached).state.unwrap().words;
            // The rolling trial allocates one backing array for the MA node and
            // its output ring. The replay allocates the new canonical endpoint.
            let output = RingLayout { reach: prior[0] as usize, slots: 1, kernel_words: 2 };
            use volas_compute::metadata::MaStage;
            use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
            let codec = IndicatorCodec::new(
                IndicatorKernel::MovingAverage(MaStage::new(width, 0).unwrap()), Default::default(),
            ).unwrap();
            let mut math = vec![RingLayout::default(); codec.ring_node_count().unwrap()];
            codec.ring_layouts_for_prefix(usize::MAX, &mut math).unwrap();
            // A single backing holds the mirrored position and payload lanes plus
            // three kernel lanes for every typed node. Validity has its own buffer.
            let ring_words: usize = math.iter().chain(std::iter::once(&output)).map(|layout| {
                2 * (layout.reach + 3) * (usize::from(layout.slots) + 1) + 3 * layout.kernel_words
            }).sum();
            let mut budget = volas_core::MemoryBudget::host_default();
            STATE_ALLOCS.set(Some([(ring_words * size_of::<f64>(), 0), (size_of_val(prior.as_slice()), 0)]));
            let (published, result) = cached.refresh_cached_reporting(Some(CACHE), &mut budget);
            let [(_, ring_opens), (_, endpoints_allocated)] = STATE_ALLOCS.replace(None).unwrap();

            result.unwrap();
            assert!(published, "width {width}");
            assert_eq!(ring_opens, 1, "width {width}");
            assert_eq!(endpoints_allocated, 1, "width {width}");
            assert_fresh(&cached, &frame(0, cached.height(), None), &node);
        }
    });
}

#[test]
fn one_row_resume_propagates_recovery_memory_without_advancing_checkpoint() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        const PERIOD: usize = 19;
        const ROW: usize = 39;
        let close = (0..=ROW).map(|row| [0.5, 1.25, 1.5, 0.5][row % 4]).collect();
        let data = DataFrame::new(
            ["high", "low", "close", "volume"].map(str::to_owned).to_vec(),
            vec![Column::f64(vec![2.0; ROW + 1]), Column::f64(vec![0.0; ROW + 1]),
                Column::f64(close), Column::f64(vec![f64::MAX; ROW + 1])],
            None,
        ).unwrap();
        let node = parse("cmf:19").unwrap();
        let options = Default::default();
        let prior = capture(&data, &node, ROW, options).unwrap().unwrap();
        let original = words_bits(prior.state.as_deref().unwrap());
        let run = |point: &Checkpoint, budget: &mut MemoryBudget| {
            {
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&data, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, point, ROW..ROW + 1, 0, budget)
            }
        };
        let (value, next) = run(&prior, &mut MemoryBudget::host_default()).unwrap().unwrap();
        let (fresh, after, _, _) = crate::owner_cases::PeriodicCapture::new(&data, &node, options).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(value.is_valid(0) && fresh.is_valid(ROW));
        assert_eq!(value.get_f64(0).to_bits(), fresh.get_f64(ROW).to_bits());
        assert_eq!(words_bits(next.state.as_deref().unwrap()), words_bits(&after.unwrap()));

        // The typed route must propagate an admission failure before publishing.
        let mut short = MemoryBudget::with_cap(Some(0));
        assert!(matches!(run(&prior, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.committed(), 0);
        assert_eq!(words_bits(prior.state.as_deref().unwrap()), original);

        let broken = Checkpoint::with_state_in(prior.binding().clone(), volas_compute::StateWords::from_vec_in(vec![0.0; PERIOD], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut budget = MemoryBudget::host_default();
        assert!(run(&broken, &mut budget).unwrap().is_none());
        assert_eq!(budget.committed(), 0);
    });
}

#[test]
fn cache_transaction_contracts_have_independent_behavioral_checks() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        assert_eq!(decline_frozen(2048), 1);
        let mut cached = LiveFrame::new(frame(0, 64, None)).unwrap();
        let node = bound(&cached, "ma:20");
        prepare(&mut cached, &node);
        cached.append_rows(&frame(64, 65, None), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = endpoints(&cached);
        let value = values_bits(&cached);
        let error = cached.advance_computed_in(CACHE, &mut volas_core::MemoryBudget::host_default(), |_, _| Err(VolasError::Value("discard candidate".into())));
        assert!(matches!(error, Err(VolasError::Value(_))));
        assert_endpoints(&endpoints(&cached), &before);
        assert_eq!(values_bits(&cached), value);
        assert!(advance_cached_fixture(&mut cached, CACHE, &node, (64, 0), None, &mut volas_core::MemoryBudget::host_default()).unwrap().is_some());
        assert_fresh(&cached, &frame(0, 65, None), &node);
    });
}

#[test]
fn declined_prepare_cannot_publish_partially_written_words() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let mut cached = LiveFrame::new(frame(0, 128, None)).unwrap();
        let node = bound(&cached, "midpoint:2@(ma:32)");
        PreparedCache::prepare_in(&cached, &node, CACHE, 0, POSITIONS, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let checkpoint = capture(cached.frame(), &node, 128, POSITIONS).unwrap().unwrap().state.unwrap();
        let binding = cached.computed_state_binding(CACHE, false).unwrap().clone();
        {
            let boundary = Checkpoint::with_state_in(binding, checkpoint, &mut volas_core::MemoryBudget::host_default()).unwrap();
            crate::live::active_boundary_fixtures::seed(&mut cached, CACHE, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        cached.append_rows(&frame(128, 136, None), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = endpoints(&cached);
        let values = values_bits(&cached);
        assert_eq!(before.valid_rows, 128);
        assert_eq!(advance_cached_fixture(&mut cached, CACHE, &node, (128, 0), None, &mut volas_core::MemoryBudget::host_default()).unwrap(), None);
        let mut cap = MemoryBudget::with_cap(Some(1));
        WIDE_ALLOCS.set(Some((32 * size_of::<f64>(), 0)));
        let result = cached.refresh_cached(Some(CACHE), &mut cap);
        let (_, allocations) = WIDE_ALLOCS.replace(None).unwrap();
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(allocations, 0, "a refresh outside the cap allocated a staged tail");
        assert_eq!(cap.committed(), 0);
        assert_eq!(cached.height(), 136);
        assert_endpoints(&endpoints(&cached), &before);
        assert_eq!(values_bits(&cached), values);
        cached.refresh_cached(Some(CACHE), &mut MemoryBudget::host_default()).unwrap();
        assert_fresh(&cached, &frame(0, 136, None), &node);
    });
}

#[test]
fn framed_tail_slots_are_validated_without_renumbering() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        const LAYOUT: RingLayout = RingLayout { reach: 2, slots: 3, kernel_words: 0 };
        fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> volas_core::Result<()> {
            let node = snapshot.node(0).unwrap();
            for (slot, output) in words.chunks_exact_mut(2).enumerate() {
                let tail = node.tails[slot].unwrap();
                for (i, value) in output.iter_mut().enumerate() {
                    *value = tail.get(i).flatten().unwrap();
                }
            }
            Ok(())
        }
        let mut cached = LiveFrame::new(frame(0, 2, None)).unwrap();
        let node = bound(&cached, "cci:2");
        let binding_key = volas_directive::exec::checkpoint_key(&node, |name| cached.frame().column(name).ok().map(Column::dtype)).unwrap();
        let source_binding = Some(cached.checkpoint_binding(binding_key.clone(), Default::default(), 0, 2).unwrap());
        cached.publish_computed_in(CACHE, CachePublication::Install {
            options: Default::default(), binding_key, source_binding,
            values: Column::f64(vec![-0.0, 0.0]), directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [Some(volas_directive::live::StateBuffer::try_from_in(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
            anchors: Vec::new(),
        }, &mut volas_core::MemoryBudget::host_default()).unwrap();
        cached.append_rows(&frame(2, 3, None), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = endpoints(&cached);
        let attempt = |cached: &mut LiveFrame, malformed: bool| -> Result<Option<volas_core::Scalar>> {
            cached.advance_computed_in(CACHE, &mut volas_core::MemoryBudget::host_default(), |data, session| {
                session.step_ring_words_in(data, &[LAYOUT], 6, |words, seeds| {
                    seeds[0].positions = &[0.0, 1.0];
                    for (slot, tail) in words.chunks_exact(2).enumerate() {
                        if !malformed || slot != 1 { seeds[0].tails[slot] = Some(RingTail::from_snapshot(tail, &[3.0]).unwrap()); }
                    }
                    Some(())
                }, encode, |_, ring, _, _| {
                    assert!(!malformed, "an invalid seed reached the transition");
                    ring.push_row(0, 2, [Some(7.0), Some(8.0), Some(9.0), None, None, None, None, None])?;
                    Ok(Some(volas_core::Scalar::F64(42.0)))
                }).map(drop)
            })
        };
        assert_eq!(attempt(&mut cached, true).unwrap(), None);
        assert_endpoints(&endpoints(&cached), &before);
        assert_eq!(attempt(&mut cached, false).unwrap(), Some(volas_core::Scalar::F64(42.0)));
        assert_eq!(&*endpoints(&cached).state.unwrap().words, &[2.0, 7.0, 4.0, 8.0, 6.0, 9.0]);
    });
}
