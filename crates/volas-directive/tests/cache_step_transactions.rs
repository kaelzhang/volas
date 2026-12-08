use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_core::dataframe::{CachePublication, ComputedContinuation, RingLayout, RingSnapshot};
use volas_core::{Checkpoint, Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_directive::exec::{capture, execute_resume, execute_with_states, initial_state};
use volas_directive::frame_runtime::{advance_cached, refresh_cached, replay_cached, PreparedCache};
use volas_directive::{Ast, parse};

const CACHE: &str = "indicator";

thread_local! {
    static WIDE_ALLOCS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static STATE_ALLOCS: Cell<Option<[(usize, usize); 2]>> = const { Cell::new(None) };
}

struct Allocator;

#[global_allocator]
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

fn bound(frame: &DataFrame, expression: &str) -> Arc<Ast> {
    Arc::new(volas_directive::bind_frame(&parse(expression).unwrap(), &|name| frame.has_column(name), expression).unwrap())
}

fn prepare(frame: &mut DataFrame, node: &Arc<Ast>) {
    PreparedCache::prepare(frame, node, CACHE, 0).unwrap().publish(frame).unwrap();
}

fn words_bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

fn values_bits(frame: &DataFrame) -> Vec<u64> {
    words_bits(frame.column(CACHE).unwrap().as_f64().unwrap())
}

fn endpoints(frame: &DataFrame) -> ComputedContinuation {
    frame.continuation().unwrap().computed.into_iter().find(|state| state.name == CACHE).unwrap()
}

fn assert_endpoints(left: &ComputedContinuation, right: &ComputedContinuation) {
    assert_eq!(left.valid_rows, right.valid_rows);
    assert_eq!(left.since, right.since);
    let after = |state: &ComputedContinuation| state.state.as_ref().map(|(row, words)| (*row, words_bits(words)));
    let before = |state: &ComputedContinuation| state.state_before_last.as_deref().map(words_bits);
    assert_eq!(after(left), after(right));
    assert_eq!(before(left), before(right));
}

fn assert_fresh(frame: &DataFrame, source: &DataFrame, node: &Ast) {
    let (values, after, before) = execute_with_states(source, node, Default::default()).unwrap();
    assert_eq!(values_bits(frame), words_bits(values.as_f64().unwrap()));
    let got = endpoints(frame);
    assert_eq!(got.valid_rows, frame.height());
    assert_eq!(got.state.as_ref().map(|(row, _)| *row), after.as_ref().map(|_| frame.height() - 1));
    assert_eq!(got.state.as_ref().map(|(_, words)| words_bits(words)), after.as_deref().map(words_bits));
    assert_eq!(got.state_before_last.as_deref().map(words_bits), before.as_deref().map(words_bits));
}

#[test]
fn cache_step_covers_slots_seeding_and_long_chains() {
    let long = (2..=10).map(|period| format!("ema:{period}")).collect::<Vec<_>>().join(" + ");
    for (expr, seed, missing) in [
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
        let mut cached = frame(0, seed, None);
        let node = bound(&cached, expr);
        prepare(&mut cached, &node);
        for (replace, missing) in [(false, missing), (true, false)] {
            let input = frame(seed, seed + 1, missing.then_some(seed));
            if replace { cached.replace_last_row(&input, 0).unwrap(); }
            else { cached.append(&input).unwrap(); }
            assert!(cached.has_stale_computed(), "{expr}");
            let source = frame(0, seed + 1, missing.then_some(seed));
            if expr.starts_with("willr:") {
                let mut refreshed = cached.clone();
                refresh_cached(&mut refreshed, Some(CACHE), None).1.unwrap();
                assert_fresh(&refreshed, &source, &node);
            }
            let before_step = endpoints(&cached);
            let before_values = values_bits(&cached);
            let stepped = advance_cached(&mut cached, CACHE, &node, (seed, 0), None).unwrap();
            if expr == "ema:5" && replace {
                // The replacement is the fifth complete input. A warm-up state
                // cannot publish a seeded endpoint through the shape-preserving
                // step, so refresh must run the seed and publish both endpoints.
                assert_eq!(stepped, None);
                assert_endpoints(&endpoints(&cached), &before_step);
                assert_eq!(values_bits(&cached), before_values);
                let (published, result) = refresh_cached(&mut cached, Some(CACHE), None);
                result.unwrap();
                assert!(published);
            } else {
                assert!(stepped.is_some(), "{expr}, replace={replace}, missing={missing}");
            }
            assert_fresh(&cached, &source, &node);
        }
    }
}

fn stale_frozen_chain(width: usize) -> (DataFrame, Arc<Ast>) {
    // The child can advance, but the top-level window has no scalar row evaluator.
    let expression = format!("minmax.max:2@(ma:{width})");
    let n = 3 * width;
    let mut cached = frame(0, n, None);
    let node = bound(&cached, &expression);
    PreparedCache::prepare(&cached, &node, CACHE, 0, Default::default())
        .unwrap().publish(&mut cached).unwrap();
    cached.append(&frame(n, n + 1, None)).unwrap();
    (cached, node)
}

fn decline_frozen(width: usize) -> usize {
    let n = 3 * width;
    let (mut cached, node) = stale_frozen_chain(width);
    let before = endpoints(&cached);
    let values = values_bits(&cached);
    assert_eq!(before.valid_rows, n);
    WIDE_ALLOCS.set(Some((width * size_of::<f64>(), 0)));
    let value = advance_cached(&mut cached, CACHE, &node, (n, 0), None).unwrap();
    let (_, calls) = WIDE_ALLOCS.replace(None).unwrap();
    assert_eq!(value, None);
    assert_endpoints(&endpoints(&cached), &before);
    assert_eq!(values_bits(&cached), values);
    calls
}

#[test]
fn a_declined_frozen_step_opens_the_tail_once() {
    for width in [128, 1024, 8192] {
        assert_eq!(decline_frozen(width), 1, "width {width}");
    }
}

#[test]
fn refresh_of_a_declined_frozen_step_allocates_only_the_new_chain_state() {
    for width in [128, 1024, 8192] {
        let (mut cached, node) = stale_frozen_chain(width);
        let prior = endpoints(&cached).state.unwrap().words;
        // The rolling trial allocates one backing array for the MA node and
        // its output ring. The replay allocates the new canonical endpoint.
        let output = RingLayout { reach: prior[0] as usize, slots: 1, kernel_words: 2 };
        use volas_compute::raw::indicators::MaStage;
        use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverage(MaStage::new(width, 0).unwrap()), Default::default(),
        ).unwrap();
        let mut math = vec![RingLayout::default(); codec.ring_node_count().unwrap()];
        codec.ring_layouts(&mut math).unwrap();
        // A single backing holds the mirrored position and payload lanes plus
        // three kernel lanes for every typed node. Validity has its own buffer.
        let ring_words: usize = math.iter().chain(std::iter::once(&output)).map(|layout| {
            2 * (layout.reach + 3) * (usize::from(layout.slots) + 1) + 3 * layout.kernel_words
        }).sum();
        STATE_ALLOCS.set(Some([(ring_words * size_of::<f64>(), 0), (size_of_val(prior.as_slice()), 0)]));
        let (published, result) = refresh_cached(&mut cached, Some(CACHE), None);
        let [(_, ring_opens), (_, endpoints_allocated)] = STATE_ALLOCS.replace(None).unwrap();

        result.unwrap();
        assert!(published, "width {width}");
        assert_eq!(ring_opens, 1, "width {width}");
        assert_eq!(endpoints_allocated, 1, "width {width}");
        assert_fresh(&cached, &frame(0, cached.height(), None), &node);
    }
}

#[test]
fn one_row_resume_propagates_recovery_memory_without_advancing_checkpoint() {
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
        execute_resume(&data, &node, point, ROW..ROW + 1, 0, options, budget)
    };
    let (value, next) = run(&prior, &mut MemoryBudget::host_default()).unwrap().unwrap();
    let (fresh, after, _) = execute_with_states(&data, &node, options).unwrap();
    assert!(value.is_valid(0) && fresh.is_valid(ROW));
    assert_eq!(value.get_f64(0).to_bits(), fresh.get_f64(ROW).to_bits());
    assert_eq!(words_bits(next.state.as_deref().unwrap()), words_bits(&after.unwrap()));

    // The typed route must propagate an admission failure before publishing.
    let mut short = MemoryBudget::with_cap(Some(0));
    assert!(matches!(run(&prior, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    assert_eq!(words_bits(prior.state.as_deref().unwrap()), original);

    let broken = Checkpoint::with_state(prior.binding().clone(), vec![0.0; PERIOD].try_into().unwrap()).unwrap();
    let mut budget = MemoryBudget::host_default();
    assert!(run(&broken, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cache_transaction_contracts_have_independent_behavioral_checks() {
    assert_eq!(decline_frozen(2048), 1);
    let mut cached = frame(0, 64, None);
    let node = bound(&cached, "ma:20");
    prepare(&mut cached, &node);
    cached.append(&frame(64, 65, None)).unwrap();
    let before = endpoints(&cached);
    let value = values_bits(&cached);
    let error = cached.advance_computed(CACHE, |_, _| Err(VolasError::Value("discard candidate".into())));
    assert!(matches!(error, Err(VolasError::Value(_))));
    assert_endpoints(&endpoints(&cached), &before);
    assert_eq!(values_bits(&cached), value);
    assert!(advance_cached(&mut cached, CACHE, &node, (64, 0), None).unwrap().is_some());
    assert_fresh(&cached, &frame(0, 65, None), &node);
}

#[test]
fn declined_prepare_cannot_publish_partially_written_words() {
    let mut cached = frame(0, 128, None);
    let node = bound(&cached, "minmax.max:2@(ma:32)");
    prepare(&mut cached, &node);
    let checkpoint = initial_state(&cached, &node, 128, Default::default()).unwrap().unwrap();
    cached.set_computed_checkpoint(CACHE, Ok(Checkpoint::with_state(127, checkpoint.try_into().unwrap()))).unwrap();
    cached.append(&frame(128, 136, None)).unwrap();
    let before = endpoints(&cached);
    let values = values_bits(&cached);
    assert_eq!(before.valid_rows, 128);
    assert_eq!(advance_cached(&mut cached, CACHE, &node, (128, 0), None).unwrap(), None);
    let mut cap = MemoryBudget::with_cap(Some(1));
    WIDE_ALLOCS.set(Some((32 * size_of::<f64>(), 0)));
    let result = replay_cached(&mut cached, CACHE, &node, (128, 136, 0), None, &mut cap);
    let (_, allocations) = WIDE_ALLOCS.replace(None).unwrap();
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(allocations, 0, "a replay outside the cap allocated a staged tail");
    assert_eq!(cap.committed(), 0);
    assert_eq!(cached.height(), 136);
    assert_endpoints(&endpoints(&cached), &before);
    assert_eq!(values_bits(&cached), values);
    replay_cached(&mut cached, CACHE, &node, (128, 136, 0), None, &mut MemoryBudget::host_default()).unwrap();
    assert_fresh(&cached, &frame(0, 136, None), &node);
}

#[test]
fn framed_tail_slots_are_validated_without_renumbering() {
    const LAYOUT: RingLayout = RingLayout { reach: 2, slots: 3, kernel_words: 0 };
    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        let node = snapshot.node(0).unwrap();
        for (slot, output) in words.chunks_exact_mut(2).enumerate() {
            output.copy_from_slice(node.tails[slot].unwrap());
        }
    }
    let mut cached = frame(0, 2, None);
    let node = bound(&cached, "cci:2");
    cached.publish_computed(CACHE, CachePublication::Install {
        values: Column::f64(vec![-0.0, 0.0]), directive: node.clone(),
        reach: volas_directive::lookback::reach(&node),
        states: [Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0].try_into().unwrap()), None],
        anchors: Vec::new(),
    }).unwrap();
    cached.append(&frame(2, 3, None)).unwrap();
    let before = endpoints(&cached);
    let attempt = |cached: &mut DataFrame, malformed: bool| -> Result<Option<f64>> {
        cached.advance_computed(CACHE, |data, session| {
            session.step_ring_words(data, &[LAYOUT], 6, |words, seeds| {
                for (slot, tail) in words.chunks_exact(2).enumerate() {
                    if !malformed || slot != 1 { seeds[0].tails[slot] = Some(tail); }
                }
                Some(())
            }, encode, |_, ring| {
                assert!(!malformed, "an invalid seed reached the transition");
                ring.push_row(0, [7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
                Ok(Some(42.0))
            }).map(drop)
        })
    };
    assert_eq!(attempt(&mut cached, true).unwrap(), None);
    assert_endpoints(&endpoints(&cached), &before);
    assert_eq!(attempt(&mut cached, false).unwrap(), Some(42.0));
    assert_eq!(&*endpoints(&cached).state.unwrap().1, &[2.0, 7.0, 4.0, 8.0, 6.0, 9.0]);
}
