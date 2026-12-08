use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use volas_core::dataframe::{CachePublication, Carried, ComputedContinuation, RingLayout, RingSnapshot, RingStep};
use volas_core::{Checkpoint, Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_directive::exec::{ResumeScratch, admits_checkpoint, admits_state, execute_resume_step, initial_state, replay};
use volas_directive::frame_runtime::{PreparedCache, advance_cached};
use volas_directive::{Ast, Replayer, parse};

#[derive(Clone, Copy, Default)]
struct Allocations {
    threshold: usize,
    calls: usize,
    live: i128,
    peak: i128,
}

thread_local! {
    static ALLOCATIONS: Cell<Allocations> = Cell::new(Allocations::default());
}

struct Counter;

// SAFETY: layouts and pointers are forwarded unchanged to System. The counter
// uses allocation-free thread-local storage.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(layout.size(), true);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(layout.size(), false);
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counter = Counter;

fn record(bytes: usize, allocation: bool) {
    let _ = ALLOCATIONS.try_with(|cell| {
        let mut stats = cell.get();
        if stats.threshold == 0 || bytes < stats.threshold {
            return;
        }
        if allocation {
            stats.live += bytes as i128;
            stats.calls += 1;
            stats.peak = stats.peak.max(stats.live);
        } else {
            stats.live -= bytes as i128;
        }
        cell.set(stats);
    });
}

fn allocations<T>(threshold: usize, f: impl FnOnce() -> T) -> (T, Allocations) {
    ALLOCATIONS.set(Allocations { threshold, ..Allocations::default() });
    let result = f();
    (result, ALLOCATIONS.replace(Allocations::default()))
}

fn input(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap()
}

fn history(width: usize) -> DataFrame {
    input((0..3 * width + 9).map(|i| 30.0 + (i % 29) as f64 * 0.125).collect())
}

fn cached(mut frame: DataFrame, node: &Arc<Ast>, name: &str) -> DataFrame {
    PreparedCache::prepare(&frame, node, name, 0).unwrap().publish(&mut frame).unwrap();
    frame
}

fn advance(frame: &mut DataFrame, name: &str, node: &Ast) -> Option<f64> {
    let at = frame.height() - 1;
    advance_cached(frame, name, node, (at, 0), None).unwrap()
}

fn advance_words(frame: &mut DataFrame, name: &str, node: &Ast, scratch: &mut ResumeScratch) -> Option<f64> {
    let row = frame.height() - 1;
    frame.advance_computed(name, |frame, session| {
        session.step_words(frame, |frame, prev, _, next| {
            execute_resume_step(frame, node, prev, (row, 0), next, scratch)
        }).map(drop)
    }).unwrap()
}

#[test]
fn word_sessions_keep_two_committed_rows() {
    let width = 50_000;
    let node = Arc::new(parse("ma:50000").unwrap().as_ref().clone());
    let raw = history(width);
    let checkpoint = initial_state(&raw, &node, raw.height()).unwrap().unwrap();
    let row_bytes = (checkpoint.len() * size_of::<f64>()) as u128;
    let mut words = input(vec![1.0, 2.0]);
    let names: Vec<_> = (0..8).map(|i| format!("average_{i}")).collect();
    for name in &names {
        words.publish_computed(name, CachePublication::Install {
            values: Column::f64(vec![1.0, 2.0]),
            directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [Some(checkpoint.clone().try_into().unwrap()), Some(checkpoint.clone().try_into().unwrap())],
            anchors: Vec::new(),
        }).unwrap();
    }
    let step = |df: &mut DataFrame, name: &str| {
        df.advance_computed(name, |frame, session| {
            session.step_words(frame, |_, previous, _, trial| {
                trial.copy_from_slice(previous);
                Some(2.0)
            }).map(drop)
        }).unwrap()
    };
    words.append(&input(vec![3.0])).unwrap();
    let (value, cold) = allocations(row_bytes as usize, || step(&mut words, &names[0]));
    assert_eq!(value, Some(2.0));
    for name in names.iter().skip(1) {
        assert_eq!(step(&mut words, name), Some(2.0));
    }
    let resident: u128 = names.iter().map(|name| words.computed_state_bytes(name)).sum();
    assert!((2 * row_bytes * 8..=(2 * row_bytes + 256) * 8).contains(&resident));
    assert_eq!(cold.calls, 2, "two committed rows and a separate trial allocation");
    assert_eq!(cold.peak as u128, 3 * row_bytes);
    words.append(&input(vec![4.0])).unwrap();
    let ((), steady) = allocations(row_bytes as usize, || {
        for name in &names {
            assert_eq!(step(&mut words, name), Some(2.0));
        }
    });
    assert_eq!(steady.calls, 0);
    assert_eq!(steady.peak, 0);

    let mut ring = cached(raw, &node, "rolling");
    ring.append(&input(vec![4.0])).unwrap();
    assert!(advance(&mut ring, "rolling", &node).is_some());
    let reach = checkpoint[1] as u128;
    let slots = (checkpoint[2] as u8).count_ones() as u128;
    let kernel = checkpoint[0] as u128 + 1;
    let payload = (2 * (reach + 3) * slots + 3 * kernel) * 8;
    let ring_bytes = ring.computed_state_bytes("rolling");
    assert!((payload..=payload + 512).contains(&ring_bytes), "{ring_bytes} bytes for {payload} bytes of ring words");
    ring.append(&input(vec![5.0])).unwrap();
    let (value, steady) = allocations(row_bytes as usize / 4, || advance(&mut ring, "rolling", &node));
    assert!(value.is_some());
    assert_eq!(steady.calls, 0);
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

fn endpoints(frame: &DataFrame) -> ComputedContinuation {
    frame.continuation().unwrap().computed.remove(0)
}

fn assert_endpoints(frame: &DataFrame, oracle: &DataFrame) {
    let (live, frozen) = (endpoints(frame), endpoints(oracle));
    assert_eq!(live.valid_rows, frozen.valid_rows);
    assert_eq!(live.first_present, frozen.first_present);
    assert_eq!(live.since, frozen.since);
    assert_eq!(live.state.map(|(row, words)| (row, bits(&words))), frozen.state.map(|(row, words)| (row, bits(&words))));
    assert_eq!(live.state_before_last.map(|words| bits(&words)), frozen.state_before_last.map(|words| bits(&words)));
}

fn freeze(frame: &DataFrame, node: &Arc<Ast>, name: &str) -> DataFrame {
    let columns = ["close", name].map(|name| frame.column(name).unwrap().clone()).to_vec();
    DataFrame::new(vec!["close".into(), name.into()], columns, None).unwrap()
        .with_continuation(
            frame.continuation().unwrap(),
            |_| Ok((node.clone(), volas_directive::lookback::reach(node))),
            |_, carried| match carried {
                Carried::State(words) => admits_state(node, words),
                Carried::Checkpoint(point) => admits_checkpoint(node, point),
            },
        ).unwrap()
}

#[test]
fn steady_updates_do_not_copy_window_width() {
    let runtime = include_str!("../src/frame_runtime.rs");
    let advance_source = runtime.split("pub fn advance_cached(").nth(1).unwrap()
        .split("pub fn refresh_cached(").next().unwrap();
    let scalar_codec = include_str!("../src/exec_resume/state.rs");
    assert!(!(advance_source.contains("None => session.step_words")
        && scalar_codec.contains("stored.copy_from_slice(&words[..scratch_at])")),
        "finite and chained live paths stage the entire canonical tail on each row");

    for case in 0..3 {
        #[cfg(debug_assertions)]
        let mut reference_traffic = None;
        for width in [32, 256, 50_000] {
            let expression = match case {
                0 => format!("ma:{width}"),
                1 => format!("sum:{width}"),
                _ => format!("ma:{width}@(ema:3) + 1"),
            };
            let node = Arc::new(parse(&expression).unwrap().as_ref().clone());
            let mut frame = cached(history(width), &node, &expression);
            frame.append(&input(vec![35.0])).unwrap();
            assert!(advance(&mut frame, &expression, &node).is_some());
            let mut oracle = freeze(&frame, &node, &expression);
            let mut scratch = ResumeScratch::default();
            #[cfg(debug_assertions)]
            let mut traffic = Vec::new();
            for (value, replace) in [(33.0, false), (34.0, true), (f64::NAN, false), (32.0, true), (37.0, false)] {
                let row = input(vec![value]);
                for target in [&mut frame, &mut oracle] {
                    if replace {
                        target.replace_last_row(&row, 0).unwrap();
                    } else {
                        target.append(&row).unwrap();
                    }
                }
                let (actual, allocs) = allocations(width * 8, || {
                    #[cfg(debug_assertions)]
                    {
                        let (result, words) = volas_core::dataframe::measure_ring_traffic(|| advance(&mut frame, &expression, &node));
                        assert!(words[0] > 0 && words[1] > 0);
                        traffic.push(words);
                        result
                    }
                    #[cfg(not(debug_assertions))]
                    advance(&mut frame, &expression, &node)
                });
                if width > 32 {
                    assert_eq!(allocs.calls, 0, "{expression} allocated a window-sized buffer");
                }
                let expected = advance_words(&mut oracle, &expression, &node, &mut scratch);
                assert!(actual.is_some());
                assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits), "{expression}");
                assert_endpoints(&frame, &oracle);
            }
            #[cfg(debug_assertions)]
            {
                assert!(traffic.windows(2).all(|pair| pair[0] == pair[1]),
                    "{expression} changed its write or read count between append and replacement");
                if let Some(expected) = &reference_traffic {
                    assert_eq!(&traffic, expected, "{expression} changed its steady storage traffic");
                } else {
                    reference_traffic = Some(traffic);
                }
            }

            let mut restored = freeze(&frame, &node, &expression);
            frame = frame.retain_tail(width + 12, &Replayer).unwrap();
            restored = restored.retain_tail(width + 12, &Replayer).unwrap();
            assert_endpoints(&frame, &restored);
            let (at, words) = endpoints(&frame).state.unwrap();
            let point = Checkpoint::with_state(at, words.try_into().unwrap());
            assert!(admits_checkpoint(&node, &point));
            for target in [&mut frame, &mut restored] {
                target.append(&input(vec![39.0])).unwrap();
            }
            let value = advance(&mut frame, &expression, &node);
            assert!(value.is_some());
            assert_eq!(value.map(f64::to_bits), advance(&mut restored, &expression, &node).map(f64::to_bits));
            assert_endpoints(&frame, &restored);
            let recorded = endpoints(&frame).state.unwrap();
            assert!(admits_state(&node, &recorded.1));
            if case == 0 {
                let (values, replayed) = replay(&frame, &node, &point, frame.height(), 0).unwrap().unwrap();
                assert_eq!(values.get_f64(0).to_bits(), value.unwrap().to_bits());
                assert_eq!(bits(replayed.state.as_deref().unwrap()), bits(&recorded.1));
            }
            assert_eq!(
                frame.computed_resume_buffer(&expression).unwrap()
                    .snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref().iter()
                    .map(|word| word.to_bits()).collect::<Vec<_>>(),
                bits(&recorded.1),
            );
        }
    }

    // The final expression declines after the supported child has staged its row.
    let expression = "minmax.max:2@(ma:32)";
    let node = Arc::new(parse(expression).unwrap().as_ref().clone());
    let mut frame = cached(history(32), &node, expression);
    frame.append(&input(vec![36.0])).unwrap();
    let before = freeze(&frame, &node, expression);
    assert_eq!(advance(&mut frame, expression, &node), None);
    assert_endpoints(&frame, &before);
    assert_eq!(advance(&mut frame, expression, &node), None);
    assert_endpoints(&frame, &before);
    transactional_ring_preserves_its_endpoints();
}

fn transactional_ring_preserves_its_endpoints() {
    const LAYOUT: RingLayout = RingLayout { reach: 2, slots: 1, kernel_words: 0 };

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        words.copy_from_slice(snapshot.node(0).unwrap().tails[0].unwrap());
    }

    fn update(
        frame: &mut DataFrame, allow_decode: bool,
        step: impl FnOnce(&mut RingStep<'_>) -> Result<Option<f64>>,
        fail: bool,
    ) -> Result<Option<f64>> {
        frame.advance_computed("probe", |frame, session| {
            session.step_ring_words(frame, &[LAYOUT], 2, |words, seeds| {
                assert!(allow_decode, "a live source reopens from its logical spans");
                seeds[0].tails[0] = Some(words);
                Some(())
            }, encode, |_, ring| step(ring))?;
            if fail {
                return Err(VolasError::Value("discard staged row".into()));
            }
            Ok(())
        })
    }

    fn enter(ring: &mut RingStep<'_>, value: f64) -> Result<Option<f64>> {
        let mut inputs = [0.0; 8];
        inputs[0] = value;
        ring.push_row(0, inputs)?;
        let tail = ring.operands(0).unwrap().tails[0].unwrap();
        Ok(Some(tail[tail.len() - 2] + tail[tail.len() - 1]))
    }

    let node = Arc::new(parse("ma:2").unwrap().as_ref().clone());
    let mut frame = input(vec![2.0, 3.0]);
    frame.publish_computed("probe", CachePublication::Install {
        values: Column::f64(vec![f64::NAN, 2.5]),
        directive: node.clone(),
        reach: volas_directive::lookback::reach(&node),
        states: [Some(vec![2.0, 3.0].try_into().unwrap()), None],
        anchors: Vec::new(),
    }).unwrap();
    frame.append(&input(vec![5.0])).unwrap();
    let frozen = endpoints(&frame);
    let malformed = frame.advance_computed("probe", |frame, session| {
        session.step_ring_words(frame, &[LAYOUT], 2, |words, seeds| {
            seeds[0].tails[0] = Some(words);
            seeds[0].tails[1] = Some(words);
            Some(())
        }, encode, |_, _| panic!("a malformed seed cannot reach the step")).map(drop)
    });
    assert_eq!(malformed.unwrap(), None);
    assert_eq!(endpoints(&frame), frozen);
    assert_eq!(update(&mut frame, true, |ring| enter(ring, 5.0), false).unwrap(), Some(8.0));

    // Both committed endpoints survive refusal and unwinding from the exclusive trial.
    frame.append(&input(vec![7.0])).unwrap();
    let before = endpoints(&frame);
    assert_eq!(update(&mut frame, false, |ring| {
        enter(ring, 7.0)?;
        Ok(None)
    }, false).unwrap(), None);
    assert!(matches!(update(&mut frame, false, |ring| enter(ring, 7.0), true), Err(VolasError::Value(_))));
    assert!(catch_unwind(AssertUnwindSafe(|| {
        update(&mut frame, false, |ring| {
            enter(ring, 7.0)?;
            panic!("failed while staging a tail")
        }, false)
    })).is_err());
    assert_eq!(endpoints(&frame), before);
    // Opening a shared live ring also avoids decoding its canonical words.
    let held = frame.clone();
    assert_eq!(update(&mut frame, false, |ring| enter(ring, 7.0), false).unwrap(), Some(12.0));
    assert_eq!(endpoints(&held), before);

    frame.replace_last_row(&input(vec![11.0]), 0).unwrap();
    let before = endpoints(&frame);
    assert!(matches!(update(&mut frame, false, |ring| enter(ring, 11.0), true), Err(VolasError::Value(_))));
    assert_eq!(endpoints(&frame), before);
    assert_eq!(update(&mut frame, false, |ring| enter(ring, 11.0), false).unwrap(), Some(16.0));
    assert_eq!(endpoints(&frame).state_before_last, Some(vec![3.0, 5.0]));
    assert_eq!(endpoints(&frame).state.unwrap().1, [5.0, 11.0]);
    let state = frame.computed_resume_buffer("probe").unwrap();
    let exact = u64::try_from(state.allocated_bytes()).unwrap() + 16;
    assert!(matches!(state.snapshot(0, &mut MemoryBudget::with_cap(Some(exact - 1))), Err(VolasError::Memory(_))));
    assert_eq!(state.snapshot(0, &mut MemoryBudget::with_cap(Some(exact))).unwrap().as_ref(), &[5.0, 11.0]);
}
