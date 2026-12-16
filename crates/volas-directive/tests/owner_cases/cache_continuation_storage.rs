use crate::checkpoint_fixtures as checkpoints;
use crate::session_fixtures as session;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use volas_compute::ring::{RingLayout, RingSnapshot, RingStep, RingTail};
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_directive::exec::{checkpoint_cached, validate_checkpoint_record, validate_state_record_by};
use session::capture;
use volas_directive::PreparedCache;
use volas_directive::live::{CachePublication, CacheStates, Carried, Checkpoint, ComputedContinuation, LiveFrame};
use volas_directive::{Ast, parse};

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

fn cached(frame: DataFrame, node: &Ast, name: &str) -> LiveFrame {
    let mut frame = LiveFrame::new(frame).unwrap();
    PreparedCache::prepare_in(&frame, node, name, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame
}

fn advance(frame: &mut LiveFrame, name: &str, node: &Ast) -> Option<f64> {
    let at = frame.height() - 1;
    crate::owner_cases::advance_cached_session(frame, None, name, node, (at, 0)).unwrap()
}

fn advance_words(frame: &mut LiveFrame, name: &str, node: &Ast) -> Option<f64> {
    let row = frame.height() - 1;
    let prior = checkpoint_cached(frame, name, &mut volas_core::MemoryBudget::host_default()).unwrap()?;
    let data = frame.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let standalone = checkpoints::standalone_state(&data, node, 0, row, prior.state.as_deref().unwrap());
    let (tail, next) = {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&data, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, node, &standalone, row..row + 1, 0, budget)
    }.unwrap()?;
    let value = tail.get_f64(0);
    let source_binding = checkpoints::binding(frame, node, 0, row + 1);
    frame.publish_computed_in(name, CachePublication::Rows {
        from: row, tail: &tail, continues: true, anchors: Vec::new(), pending: None,
        states: CacheStates::Words([
            next.state.as_deref().map(<[f64]>::to_vec), prior.state.as_deref().map(<[f64]>::to_vec),
        ]),
        source_binding: Some(source_binding),
    }, &mut volas_core::MemoryBudget::host_default()).unwrap();
    Some(value)
}

#[test]
fn word_sessions_keep_two_committed_rows() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let width = 50_000;
        let node = parse("ma:50000").unwrap().as_ref().clone();
        let raw = history(width);
        let checkpoint = capture(&raw, &node, raw.height(), Default::default()).unwrap().unwrap().state.unwrap().to_vec();
        let row_bytes = (checkpoint.len() * size_of::<f64>()) as u128;
        let mut words = LiveFrame::new(input(vec![1.0, 2.0])).unwrap();
        let names: Vec<_> = (0..8).map(|i| format!("average_{i}")).collect();
        for name in &names {
            let proof = checkpoints::binding(&words, &node, 0, words.height());
            words.publish_computed_in(name, CachePublication::Install {
                options: Default::default(), binding_key: proof.key.clone(), source_binding: Some(proof),
                values: Column::f64(vec![1.0, 2.0]),
                directive: node.clone(),
                reach: volas_directive::lookback::reach(&node),
                states: [Some(volas_directive::live::StateBuffer::try_from_in(&checkpoint, &mut volas_core::MemoryBudget::host_default()).unwrap()), Some(volas_directive::live::StateBuffer::try_from_in(&checkpoint, &mut volas_core::MemoryBudget::host_default()).unwrap())],
                anchors: Vec::new(),
            }, &mut volas_core::MemoryBudget::host_default()).unwrap();
        }
        let step = |df: &mut LiveFrame, name: &str| {
            df.advance_computed_in(name, &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                session.step_words(frame, |_, previous, _, trial| {
                    trial.copy_from_slice(previous);
                    Ok(Some(volas_core::Scalar::F64(2.0)))
                }).map(drop)
            }).unwrap()
        };
        words.append_rows(&input(vec![3.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let (value, cold) = allocations(row_bytes as usize, || step(&mut words, &names[0]));
        assert_eq!(value, Some(volas_core::Scalar::F64(2.0)));
        for name in names.iter().skip(1) {
            assert_eq!(step(&mut words, name), Some(volas_core::Scalar::F64(2.0)));
        }
        let resident: u128 = names.iter().map(|name| session::endpoint_storage(&words, name)).sum();
        assert!((2 * row_bytes * 8..=(2 * row_bytes + 256) * 8).contains(&resident));
        assert_eq!(cold.calls, 2, "two committed rows and a separate trial allocation");
        assert_eq!(cold.peak as u128, 3 * row_bytes);
        words.append_rows(&input(vec![4.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let ((), steady) = allocations(row_bytes as usize, || {
            for name in &names {
                assert_eq!(step(&mut words, name), Some(volas_core::Scalar::F64(2.0)));
            }
        });
        assert_eq!(steady.calls, names.len(), "each wide word step allocates only its transient trial scratch");
        assert_eq!(steady.peak as u128, row_bytes, "steady word step reuses its two committed rows in place");
        assert_eq!(names.iter().map(|name| session::endpoint_storage(&words, name)).sum::<u128>(), resident);

        let mut ring = cached(raw, &node, "rolling");
        ring.append_rows(&input(vec![4.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(advance(&mut ring, "rolling", &node).is_some());
        let kernel = volas_compute::resume::IndicatorKernel::MovingAverage(
            volas_compute::metadata::MaStage::new(width, 0).unwrap(),
        );
        let codec = volas_compute::resume::IndicatorCodec::new(kernel, Default::default()).unwrap();
        let mut layouts = vec![RingLayout::default(); codec.ring_node_count().unwrap()];
        codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
        let payload = layouts.iter().map(|layout| layout.live_bytes().unwrap()).sum::<u128>();
        let ring_bytes = session::endpoint_storage(&ring, "rolling");
        assert!((payload..=payload + 512).contains(&ring_bytes), "{ring_bytes} bytes for {payload} bytes of ring words");
        ring.append_rows(&input(vec![5.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let (value, steady) = allocations(row_bytes as usize / 4, || advance(&mut ring, "rolling", &node));
        assert!(value.is_some());
        assert_eq!(steady.calls, 0);
        assert_eq!(session::endpoint_storage(&ring, "rolling"), ring_bytes);
    });
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn wide_atr_installs_both_rows_in_one_live_session() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        fn bars(rows: impl Iterator<Item = usize>) -> DataFrame {
            let close: Vec<_> = rows.map(|i| 30.0 + (i % 29) as f64 * 0.125).collect();
            let high = close.iter().map(|value| value + 2.0).collect();
            let low = close.iter().map(|value| value - 1.0).collect();
            DataFrame::new(
                vec!["high".into(), "low".into(), "close".into()],
                vec![Column::f64(high), Column::f64(low), Column::f64(close)], None,
            ).unwrap()
        }
        let name = "atr:64";
        let node = parse(name).unwrap().as_ref().clone();
        let raw = bars(0..128);
        let (_, last, before, _) = session::execute_for_cache(&raw, &node, Default::default()).unwrap();
        let mut frame = cached(raw, &node, name);
        let session = frame.computed_resume_buffer(name).unwrap();
        assert!(session.words().is_none());
        assert!(session.previous().is_some());
        assert_eq!(session::endpoint_storage(&frame, name), session.allocated_bytes());
        let carried = endpoints(&frame);
        assert_eq!(bits(&carried.state.unwrap().words), bits(&last.unwrap()));
        assert_eq!(bits(&carried.state_before_last.unwrap().words), bits(&before.unwrap()));

        let resend = bars(std::iter::once(140));
        frame.append_folded(&resend, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let (value, steady) = allocations(64 * 8, || advance(&mut frame, name, &node));
        let oracle = cached(bars((0..127).chain(std::iter::once(140))), &node, name);
        assert_eq!(value.map(f64::to_bits), Some(oracle.frame().column(name).unwrap().get_f64(127).to_bits()));
        assert_eq!(steady.calls, 0);
        let session = frame.computed_resume_buffer(name).unwrap();
        assert_eq!(session::endpoint_storage(&frame, name), session.allocated_bytes());
        assert_endpoints(&frame, &oracle);
    });
}

fn endpoints(frame: &LiveFrame) -> ComputedContinuation {
    frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.remove(0)
}

fn assert_endpoints(frame: &LiveFrame, oracle: &LiveFrame) {
    let (live, frozen) = (endpoints(frame), endpoints(oracle));
    assert_eq!(live.valid_rows, frozen.valid_rows);
    assert_eq!(live.first_present, frozen.first_present);
    assert_eq!(live.since, frozen.since);
    assert_eq!(live.state.map(|state| (state.binding.covered, bits(&state.words))), frozen.state.map(|state| (state.binding.covered, bits(&state.words))));
    assert_eq!(live.state_before_last.map(|state| bits(&state.words)), frozen.state_before_last.map(|state| bits(&state.words)));
}

fn freeze(frame: &LiveFrame, node: &Ast, name: &str) -> LiveFrame {
    restore(frame, node, name, frame.continuation(&mut MemoryBudget::host_default()).unwrap())
}

fn restore(frame: &LiveFrame, node: &Ast, name: &str, carried: volas_directive::live::LiveContinuation) -> LiveFrame {
    let columns = ["close", name].map(|name| frame.frame().column(name).unwrap().clone()).to_vec();
    LiveFrame::new(DataFrame::new(vec!["close".into(), name.into()], columns, None).unwrap()).unwrap()
        .with_continuation(
            carried,
            |_| Ok((node.clone(), volas_directive::lookback::reach(node))),
            |_, carried| match carried {
                Carried::State { binding, words } => validate_state_record_by(node, &binding.key,
                    binding.options, binding.history_start, binding, words.len(), |i| words[i]).is_ok(),
                Carried::Checkpoint(point) => validate_checkpoint_record(node, &point.binding().key,
                    point.binding().options, point.binding().history_start, point).is_ok(),
            }, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
        ).unwrap()
}

#[test]
fn steady_updates_do_not_copy_window_width() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        for case in 0..5 {
            #[cfg(volas_test_work)]
            let mut reference_traffic = None;
            for width in [32, 256, 50_000] {
                let expression = match case {
                    0 => format!("ma:{width}"),
                    1 => format!("sum:{width}"),
                    2 => format!("ma:{width}@(ema:3) + 1"),
                    3 => "macdext.signal:12,0,26,0,9,0".into(),
                    _ => "dma.ama:10,50,10".into(),
                };
                let node = parse(&expression).unwrap().as_ref().clone();
                let mut frame = cached(history(width), &node, &expression);
                frame.append_rows(&input(vec![35.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
                assert!(advance(&mut frame, &expression, &node).is_some());
                let mut oracle = freeze(&frame, &node, &expression);
                #[cfg(volas_test_work)]
                let mut traffic = Vec::new();
                for (value, replace) in [(33.0, false), (34.0, true), (f64::NAN, false), (32.0, true), (37.0, false)] {
                    let row = input(vec![value]);
                    for target in [&mut frame, &mut oracle] {
                        if replace {
                            target.append_folded(&row, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
                        } else {
                            target.append_rows(&row, &mut volas_core::MemoryBudget::host_default()).unwrap();
                        }
                    }
                    let (actual, allocs) = allocations(width * 8, || {
                        #[cfg(volas_test_work)]
                        {
                            let (result, words) = volas_compute::ring::measure_ring_traffic(|| advance(&mut frame, &expression, &node));
                            assert!(words[0] > 0 && words[1] > 0);
                            traffic.push(words);
                            result
                        }
                        #[cfg(not(volas_test_work))]
                        advance(&mut frame, &expression, &node)
                    });
                    if width > 32 {
                        assert_eq!(allocs.calls, 0, "{expression} allocated a window-sized buffer");
                    }
                    let expected = advance_words(&mut oracle, &expression, &node);
                    assert!(actual.is_some());
                    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits), "{expression}");
                    assert_endpoints(&frame, &oracle);
                }
                #[cfg(volas_test_work)]
                {
                    assert!(traffic.windows(2).all(|pair| pair[0] == pair[1]),
                        "{expression} changed its write or read count between append and replacement: {traffic:?}");
                    assert!(traffic.iter().all(|[reads, writes]| *reads <= 1024 && *writes <= 1024),
                        "{expression} did not keep append and replacement within the steady traffic budget");
                    if let Some(expected) = &reference_traffic {
                        assert_eq!(&traffic, expected, "{expression} changed its steady storage traffic");
                    } else {
                        reference_traffic = Some(traffic);
                    }
                }

                let mut restored = freeze(&frame, &node, &expression);
                frame.compact_to(width + 12, &mut MemoryBudget::host_default()).unwrap();
                restored.compact_to(width + 12, &mut MemoryBudget::host_default()).unwrap();
                assert_endpoints(&frame, &restored);
                let state = endpoints(&frame).state.unwrap();
                let point = Checkpoint::with_state_in(state.binding, volas_compute::StateWords::from_vec_in(state.words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
                assert!(validate_checkpoint_record(&node, &point.binding().key,
                    Default::default(), point.binding().history_start, &point).is_ok());
                for target in [&mut frame, &mut restored] {
                    target.append_rows(&input(vec![39.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
                }
                let value = advance(&mut frame, &expression, &node);
                assert!(value.is_some());
                assert_eq!(value.map(f64::to_bits), advance(&mut restored, &expression, &node).map(f64::to_bits));
                assert_endpoints(&frame, &restored);
                let recorded = endpoints(&frame).state.unwrap();
                assert!(validate_state_record_by(&node, &recorded.binding.key, Default::default(),
                    recorded.binding.history_start, &recorded.binding, recorded.words.len(), |i| recorded.words[i]).is_ok());
                if case == 0 {
                    let mut budget = MemoryBudget::host_default();
                    let mut carried = frame.continuation(&mut budget).unwrap();
                    carried.lead_rows = 0;
                    carried.lead.clear();
                    let saved = &mut carried.computed[0];
                    saved.state = None;
                    saved.state_before_last = None;
                    let last_row = frame.height() - 1;
                    let mut replayed_frame = restore(&frame, &node, &expression, carried);
                    assert_eq!(replayed_frame.origin(), frame.origin());
                    assert_eq!(replayed_frame.height(), frame.height());
                    assert_eq!(replayed_frame.lead_rows(), 0);
                    {
                        let boundary = point.clone();
                        crate::live::active_boundary_fixtures::seed(&mut replayed_frame, &expression, boundary, &mut budget)
                    }.unwrap();
                    checkpoints::revisit_close_from(&mut replayed_frame, last_row, &mut budget);
                    let stale = endpoints(&replayed_frame);
                    assert_eq!(stale.valid_rows, last_row);
                    assert!(stale.state.is_none() && stale.state_before_last.is_none());
                    assert_eq!(replayed_frame.computed_checkpoint(&expression), Some(&point));

                    // A raw-window refresh can recover the value, but only the saved
                    // record lets this stale cache recover its continuation words.
                    let mut without_checkpoint = replayed_frame.try_clone(&mut budget).unwrap();
                    crate::live::active_boundary_fixtures::transition(&mut without_checkpoint, &expression, None, &mut budget).unwrap();
                    without_checkpoint.refresh_cached(Some(&expression), &mut budget).unwrap();
                    assert_eq!(without_checkpoint.frame().column(&expression).unwrap().get_f64(last_row).to_bits(), value.unwrap().to_bits());
                    let rebuilt = endpoints(&without_checkpoint);
                    assert!(rebuilt.state.is_none() && rebuilt.state_before_last.is_none());

                    replayed_frame.refresh_cached(Some(&expression), &mut budget).unwrap();
                    assert_eq!(replayed_frame.frame().column(&expression).unwrap().get_f64(last_row).to_bits(), value.unwrap().to_bits());
                    assert_eq!(bits(&endpoints(&replayed_frame).state.unwrap().words), bits(&recorded.words));
                }
                assert_eq!(
                    frame.computed_resume_buffer(&expression).unwrap()
                        .snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref().iter()
                        .map(|word| word.to_bits()).collect::<Vec<_>>(),
                    bits(&recorded.words),
                );
            }
        }

        // The final expression declines after the supported child has staged its row.
        let expression = "midpoint:2@(ma:32)";
        let node = parse(expression).unwrap().as_ref().clone();
        let mut frame = cached(history(32), &node, expression);
        frame.append_rows(&input(vec![36.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = freeze(&frame, &node, expression);
        let (value, cold) = allocations(64 * 8, || advance(&mut frame, expression, &node));
        assert_eq!(value, None);
        assert!(cold.calls <= 1, "a declined row reopened its frozen tail");
        assert_endpoints(&frame, &before);
        assert_eq!(advance(&mut frame, expression, &node), None);
        assert_endpoints(&frame, &before);
    });
}

#[test]
fn transactional_ring_preserves_its_endpoints() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        const LAYOUT: RingLayout = RingLayout { reach: 2, slots: 1, kernel_words: 0 };

        fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> Result<()> {
            let tail = snapshot.node(0).unwrap().tails[0].unwrap();
            for (i, word) in words.iter_mut().enumerate() {
                *word = tail.get(i).flatten().unwrap();
            }
            Ok(())
        }

        fn update(
            frame: &mut LiveFrame, allow_decode: bool,
            step: impl FnOnce(&mut RingStep<'_>, usize) -> Result<Option<f64>>,
            fail: bool,
        ) -> Result<Option<volas_core::Scalar>> {
            frame.advance_computed_in("probe", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                session.step_ring_words_in(frame, &[LAYOUT], 2, |words, seeds| {
                    assert!(allow_decode, "a live source reopens from its logical spans");
                    seeds[0].tails[0] = Some(RingTail::from_snapshot(words, &[3.0]).unwrap());
                    seeds[0].positions = &[0.0, 1.0];
                    Some(())
                }, encode, |df, ring, _, _| step(ring, df.origin() + df.height() - 1).map(|value| value.map(volas_core::Scalar::F64)))?;
                if fail {
                    return Err(VolasError::Value("discard staged row".into()));
                }
                Ok(())
            })
        }

        fn enter(ring: &mut RingStep<'_>, row: usize, value: f64) -> Result<Option<f64>> {
            let mut inputs = [None; 8];
            inputs[0] = Some(value);
            ring.push_row(0, row, inputs)?;
            let tail = ring.operands(0).unwrap().tails[0].unwrap();
            Ok(Some(tail.get(tail.len() - 2).flatten().unwrap() + tail.get(tail.len() - 1).flatten().unwrap()))
        }

        let node = parse("ma:2").unwrap().as_ref().clone();
        let mut frame = LiveFrame::new(input(vec![2.0, 3.0])).unwrap();
        let proof = checkpoints::binding(&frame, &node, 0, frame.height());
        frame.publish_computed_in("probe", CachePublication::Install {
            options: Default::default(), binding_key: proof.key.clone(), source_binding: Some(proof),
            values: Column::f64(vec![f64::NAN, 2.5]),
            directive: node.clone(),
            reach: volas_directive::lookback::reach(&node),
            states: [Some(volas_directive::live::StateBuffer::try_from_in(&[2.0, 3.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
            anchors: Vec::new(),
        }, &mut volas_core::MemoryBudget::host_default()).unwrap();
        frame.append_rows(&input(vec![5.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let frozen = endpoints(&frame);
        let malformed = frame.advance_computed_in("probe", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
            session.step_ring_words_in(frame, &[LAYOUT], 2, |words, seeds| {
                seeds[0].tails[0] = Some(RingTail::from_snapshot(words, &[3.0]).unwrap());
                    seeds[0].positions = &[0.0, 1.0];
                seeds[0].tails[1] = Some(RingTail::from_snapshot(words, &[3.0]).unwrap());
                Some(())
            }, encode, |_, _, _, _| panic!("a malformed seed cannot reach the step")).map(drop)
        });
        assert_eq!(malformed.unwrap(), None);
        assert_eq!(endpoints(&frame), frozen);
        assert_eq!(update(&mut frame, true, |ring, row| enter(ring, row, 5.0), false).unwrap(), Some(volas_core::Scalar::F64(8.0)));

        // Both committed endpoints survive refusal and unwinding from the exclusive trial.
        frame.append_rows(&input(vec![7.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = endpoints(&frame);
        assert_eq!(update(&mut frame, false, |ring, row| {
            enter(ring, row, 7.0)?;
            Ok(None)
        }, false).unwrap(), None);
        assert!(matches!(update(&mut frame, false, |ring, row| enter(ring, row, 7.0), true), Err(VolasError::Value(_))));
        assert!(catch_unwind(AssertUnwindSafe(|| {
            update(&mut frame, false, |ring, row| {
                enter(ring, row, 7.0)?;
                panic!("failed while staging a tail")
            }, false)
        })).is_err());
        assert_eq!(endpoints(&frame), before);
        // Opening a shared live ring also avoids decoding its canonical words.
        let held = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(update(&mut frame, false, |ring, row| enter(ring, row, 7.0), false).unwrap(), Some(volas_core::Scalar::F64(12.0)));
        assert_eq!(endpoints(&held), before);

        frame.append_folded(&input(vec![11.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let before = endpoints(&frame);
        assert!(matches!(update(&mut frame, false, |ring, row| enter(ring, row, 11.0), true), Err(VolasError::Value(_))));
        assert_eq!(endpoints(&frame), before);
        assert_eq!(update(&mut frame, false, |ring, row| enter(ring, row, 11.0), false).unwrap(), Some(volas_core::Scalar::F64(16.0)));
        assert_eq!(endpoints(&frame).state_before_last.unwrap().words, vec![3.0, 5.0]);
        assert_eq!(endpoints(&frame).state.unwrap().words, [5.0, 11.0]);
        let state = frame.computed_resume_buffer("probe").unwrap();
        let exact = u64::try_from(state.allocated_bytes()).unwrap() + 16;
        assert!(matches!(state.snapshot(0, &mut MemoryBudget::with_cap(Some(exact - 1))), Err(VolasError::Memory(_))));
        assert_eq!(state.snapshot(0, &mut MemoryBudget::with_cap(Some(exact))).unwrap().as_ref(), &[5.0, 11.0]);
    });
}

#[test]
fn a_frozen_endpoint_snapshot_admits_the_measured_shared_pair_and_copy() {
    use volas_core::MemoryReservation;
    use volas_directive::live::StateBuffer;

    let name = "ema:3";
    let node = parse(name).unwrap();
    let data = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], None).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let mut owner = MemoryBudget::host_default();
    drop(MemoryReservation::try_reserve(&mut owner, 1, 0, "endpoint allocation ledger").unwrap());
    let last = vec![6.0];
    let before = vec![4.0];
    let payload = (last.capacity() + before.capacity()) * size_of::<f64>();
    let (pair, holder) = crate::test_allocation::measure_retained(|| {
        StateBuffer::word_pair_in_budget([Some(last), Some(before)], 0, &mut owner).unwrap()
    });
    assert!(holder > 0);
    let (shared, header) = crate::test_allocation::measure_retained(|| {
        owner.adopt_state("word copy allocation", 0, 0, Vec::<f64>::new()).unwrap()
    });
    assert!(header > 0);
    drop(shared);
    let proof = checkpoints::binding(&live, &node, 0, 4);
    live.publish_computed_in(name, CachePublication::Install {
        values: Column::f64(vec![f64::NAN, f64::NAN, 4.0, 6.0]),
        directive: node.as_ref().clone(),
        reach: volas_directive::lookback::reach(&node),
        states: pair,
        anchors: Vec::new(),
        options: Default::default(),
        binding_key: proof.key.clone(),
        source_binding: Some(proof),
    }, &mut owner).unwrap();

    let cap = (payload + holder as usize + header as usize + size_of::<f64>()) as u64;
    let mut short = MemoryBudget::with_cap(Some(cap - 1));
    assert!(matches!(live.copy_computed_checkpoint_words_in(name, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(cap));
    let snapshot = live.copy_computed_checkpoint_words_in(name, &mut exact).unwrap().unwrap();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].to_bits(), 6.0_f64.to_bits());
    assert_eq!(exact.committed(), 0);
}
