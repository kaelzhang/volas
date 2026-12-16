//! Live state buffer, checkpoint, anchor, and word-session materialization tests.


use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use volas_compute::ring::{RingLayout, RingSnapshot};
use volas_core::materialization::MemoryBudget;
use volas_core::{Column, DataFrame, Scalar, VolasError};
use volas_directive::live::{
    Anchors, CachePublication, CacheStates, Checkpoint, CheckpointBinding, CheckpointPhase,
    History, LiveFrame, Reach, SourceGeneration, StateBuffer,
};
use volas_directive::{parse, Ast};

#[derive(Clone, Copy, Default)]
struct Allocations {
    count: usize,
    fail_at: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Allocations> = const { Cell::new(Allocations { count: 0, fail_at: 0 }) };
    static ENCODES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let failed = ALLOCATIONS.with(|counter| {
            let mut counts = counter.get();
            counts.count += 1;
            counter.set(counts);
            counts.count == counts.fail_at
        });
        if failed {
            std::ptr::null_mut()
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }
}

static ALLOCATOR: CountingAllocator = CountingAllocator;

fn dummy_ast() -> Ast {
    (*parse("close").unwrap()).clone()
}

fn binding(frame: &LiveFrame, name: &str, since: usize, at: usize) -> CheckpointBinding {
    frame
        .checkpoint_binding(name.into(), Default::default(), since, at + 1)
        .unwrap()
}

fn state_at(frame: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    Checkpoint::with_state_in(binding(frame, name, 0, at), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn anchor_binding(at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: "ema".into(),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

fn install_ema(frame: &mut LiveFrame, values: Column, states: [Option<StateBuffer>; 2]) {
    let binding = frame
        .checkpoint_binding("ema".into(), Default::default(), 0, values.len())
        .unwrap();
    frame
        .publish_computed_in(
            "ema",
            CachePublication::Install {
                values,
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states,
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: Arc::from("ema"),
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
}

fn encode_counting(snapshot: RingSnapshot<'_>, output: &mut [f64]) -> volas_core::Result<()> {
    ENCODES.set(ENCODES.get() + 1);
    output.copy_from_slice(snapshot.node(0).unwrap().kernel);
    Ok(())
}

fn make_ring_buffer(count: usize, value: f64) -> StateBuffer {
    let make = |v| DataFrame::new(vec!["close".into()], vec![Column::f64(vec![v])], None).unwrap();
    let mut frame = LiveFrame::new(make(1.0)).unwrap();
    install_ema(
        &mut frame,
        Column::f64(vec![1.0]),
        [Some(freeze_words(vec![value; count]).unwrap()), None],
    );
    frame.append_rows(&make(2.0), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: count,
    }];
    frame
        .advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |df, session| {
            session
                .step_ring_words_in(
                    df,
                    &layout,
                    count,
                    |words, seeds| {
                        seeds[0].kernel = words;
                        Some(())
                    },
                    encode_counting,
                    |_, ring, _, _| {
                        ring.hold_row(0)?;
                        Ok(Some(Scalar::F64(2.0)))
                    },
                )
                .map(drop)
        })
        .unwrap();
    frame.computed_resume_buffer("ema").unwrap().clone()
}

fn freeze_words(words: Vec<f64>) -> volas_core::Result<StateBuffer> {
    let bytes = StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * size_of::<f64>() as u128;
    let mut budget = volas_core::MemoryBudget::host_default();
    let mut workspace = volas_core::materialization::StateWorkspace::admit(
        "frozen continuation state", 0, bytes, &mut budget,
    )?;
    StateBuffer::from_words_in(words, &mut workspace)
}

#[test]
fn observing_words_does_not_implicitly_encode_live_state() {
    ENCODES.set(0);
    let queue = make_ring_buffer(1, 2.0);
    assert!(queue.words().is_none());
    assert_eq!(ENCODES.get(), 0);
    let frozen = queue
        .snapshot(0, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(frozen.as_ref(), &[2.0]);
    assert_eq!(ENCODES.get(), 1);
}

#[test]
fn sharing_deduplicates_only_the_same_physical_state_and_copy_charges_both() {
    let old = make_ring_buffer(1, 2.0);
    let clone = old.clone();
    let bytes = old.allocated_bytes();
    assert_eq!(
        StateBuffer::resident_bytes([Some(&old), Some(&clone)]),
        bytes
    );
    let distinct = make_ring_buffer(1, 3.0);
    assert_eq!(
        StateBuffer::resident_bytes([Some(&old), Some(&distinct)]),
        2 * bytes
    );
    assert_eq!(
        old.snapshot(0, &mut MemoryBudget::host_default())
            .unwrap()
            .as_ref(),
        &[2.0]
    );
    assert_eq!(
        distinct
            .snapshot(0, &mut MemoryBudget::host_default())
            .unwrap()
            .as_ref(),
        &[3.0]
    );
}

#[test]
fn freezing_counts_the_live_queue_and_snapshot_at_the_exact_boundary() {
    ENCODES.set(0);
    let queue = make_ring_buffer(500, -0.0);
    let bytes = queue.allocated_bytes() as u64;
    let mut short = MemoryBudget::with_cap(Some(bytes + 3999));
    assert!(matches!(
        queue.snapshot(0, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);
    assert_eq!(ENCODES.get(), 0);
    let mut exact = MemoryBudget::with_cap(Some(bytes + 4000));
    let frozen = queue.snapshot(0, &mut exact).unwrap();
    assert_eq!(frozen[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(frozen.len(), 500);
    assert!(frozen
        .iter()
        .all(|word| word.to_bits() == (-0.0f64).to_bits()));
    assert_eq!(exact.committed(), 4000);
    assert_eq!(ENCODES.get(), 1);
    drop(frozen);
    assert_eq!(exact.committed(), 0);
    let frozen =
        freeze_words(queue.copy_snapshot(0, &mut exact).unwrap().into_owned()).unwrap();
    let encodes = ENCODES.get();
    assert_eq!(
        frozen
            .snapshot(0, &mut MemoryBudget::with_cap(Some(0)))
            .unwrap()
            .as_ptr(),
        frozen.words().unwrap().as_ptr()
    );
    assert_eq!(ENCODES.get(), encodes);
}

#[test]
fn frozen_endpoints_without_a_caller_budget_share_one_owner() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let words = [Some(vec![-0.0]), Some(vec![2.0])];
        ALLOCATIONS.set(Allocations::default());
        let pair = StateBuffer::word_pair_in_budget(words, 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let measured = ALLOCATIONS.replace(Allocations::default());
        let [after, before] = pair;
        let (after, before) = (after.unwrap(), before.unwrap());
        assert_eq!(after.words().unwrap()[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(before.words(), Some(&[2.0][..]));
        assert_eq!(
            StateBuffer::resident_bytes([Some(&after), Some(&before)]),
            after.allocated_bytes()
        );
        // One state holder and its account. The payloads already exist.
        assert_eq!(measured.count, 2);
    });
}

#[test]
fn failed_checkpoint_header_allocation_does_not_replace_the_old_checkpoint() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let mut frame = LiveFrame::new(
            DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap(),
        )
        .unwrap();
        install_ema(&mut frame, Column::f64(vec![2.0; 4]), [None, None]);
        {
            let boundary = Checkpoint::with_raw_in(binding(&frame, "ema", 0, 0), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            crate::live::active_boundary_fixtures::seed(&mut frame, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
        }
            .unwrap();
        let checkpoint = state_at(&frame, "ema", 2, vec![-0.0]);

        ALLOCATIONS.set(Allocations {
            fail_at: 1,
            ..Allocations::default()
        });
        let result = {
            let boundary = checkpoint;
            crate::live::active_boundary_fixtures::seed(&mut frame, "ema", boundary, &mut volas_core::MemoryBudget::host_default())
        };
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(frame.computed_checkpoint("ema").unwrap().at, 0);
    });
}

#[test]
fn failed_anchor_reservations_do_not_commit_values_or_the_directory() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let make_frame = || {
            let mut frame = LiveFrame::new(
                DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap(),
            )
            .unwrap();
            install_ema(&mut frame, Column::f64(vec![2.0; 4]), [None, None]);
            frame
                .publish_anchor_batch_for_fixture(
                    "ema",
                    vec![Checkpoint::with_raw_in(binding(&frame, "ema", 0, 0), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap()], &mut volas_core::MemoryBudget::host_default())
                .unwrap();
            frame
        };
        let new_anchors = |frame: &LiveFrame| {
            [1, 2]
                .map(|at| Checkpoint::with_raw_in(binding(frame, "ema", 0, at), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap())
                .to_vec()
        };
        let tail = Column::f64(vec![9.0]);
        let publish = |frame: &mut LiveFrame, anchors, source_binding| {
            frame.publish_computed_in(
                "ema",
                CachePublication::Rows {
                    from: 3,
                    tail: &tail,
                    continues: false,
                    states: CacheStates::Unchanged,
                    anchors,
                    pending: None,
                    source_binding,
                },
             &mut volas_core::MemoryBudget::host_default())
        };
        let mut measured = make_frame();
        let points = new_anchors(&measured);
        let proof = binding(&measured, "ema", 0, 3);
        ALLOCATIONS.set(Allocations::default());
        publish(&mut measured, points, Some(proof)).unwrap();
        let steps = ALLOCATIONS.replace(Allocations::default()).count;
        assert!(steps >= 4);
        assert_eq!(
            measured
                .computed_anchors_ref("ema")
                .unwrap()
                .nearest(2)
                .unwrap()
                .at,
            2
        );

        for fail_at in 1..=steps {
            let mut frame = make_frame();
            let points = new_anchors(&frame);
            let proof = binding(&frame, "ema", 0, 3);
            ALLOCATIONS.set(Allocations {
                fail_at,
                ..Allocations::default()
            });
            let result = publish(&mut frame, points, Some(proof));
            ALLOCATIONS.set(Allocations::default());
            assert!(matches!(result, Err(VolasError::Memory(_))));
            assert_eq!(
                frame
                    .computed_anchors_ref("ema")
                    .unwrap()
                    .nearest(2)
                    .unwrap()
                    .at,
                0
            );
            assert_eq!(
                frame.frame().column("ema").unwrap().get_f64(3),
                2.0,
                "no value is written before the anchors are reserved"
            );
        }
    });
}

#[test]
fn copying_a_borrowed_frozen_snapshot_preserves_its_bits() {
    let frozen = freeze_words(vec![-0.0, f64::from_bits(0x7ff8000000000123)]).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    let snapshot = frozen.snapshot(0, &mut budget).unwrap();
    assert_eq!(snapshot.as_ptr(), frozen.words().unwrap().as_ptr());
    drop(snapshot);
    let values = frozen
        .copy_snapshot(0, &mut MemoryBudget::host_default())
        .unwrap()
        .into_owned();
    assert_ne!(values.as_ptr(), frozen.words().unwrap().as_ptr());
    assert_eq!(values[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(values[1].to_bits(), 0x7ff8000000000123);
}

#[test]
fn a_cached_word_step_snapshots_the_live_state_until_publication() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 2])], None).unwrap(),
    )
    .unwrap();
    install_ema(&mut frame, Column::f64(vec![2.0; 2]), [None, None]);
    let tail = Column::f64(vec![2.0]);
    let proof = binding(&frame, "ema", 0, 1);
    frame
        .publish_computed_in(
            "ema",
            CachePublication::Rows {
                from: 1,
                tail: &tail,
                continues: false,
                states: CacheStates::Endpoints([
                    Some(make_ring_buffer(1, 2.0)),
                    Some(make_ring_buffer(1, 1.0)),
                ]),
                anchors: Vec::new(),
                pending: None,
                source_binding: Some(proof),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        frame.copy_computed_checkpoint_words_in("ema", &mut volas_core::MemoryBudget::host_default()).unwrap(),
        Some(vec![2.0])
    );
    let bar = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    frame.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let step = frame
        .advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |df, session| {
            session
                .step_words(df, |_, previous, _, next| {
                    assert_eq!(previous, [1.0]);
                    next[0] = 3.0;
                    Ok(Some(Scalar::F64(3.0)))
                })
                .map(drop)
        })
        .unwrap();
    assert_eq!(step, Some(Scalar::F64(3.0)));
    assert_eq!(
        frame.frame().column("ema").unwrap().as_f64().unwrap(),
        &[2.0, 3.0]
    );
    assert_eq!(
        frame.copy_computed_checkpoint_words_in("ema", &mut volas_core::MemoryBudget::host_default()).unwrap(),
        Some(vec![3.0])
    );
}

#[test]
fn continuation_export_and_frozen_adoption_propagate_a_declined_workspace() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let mut frame = LiveFrame::new(
            DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap(),
        )
        .unwrap();
        let words = vec![2.0];
        ALLOCATIONS.set(Allocations {
            fail_at: 1,
            ..Allocations::default()
        });
        let result = freeze_words(words);
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))));

        // A name that is not a cached column carries no state to export.
        let tail = Column::f64(Vec::new());
        let refused = frame.publish_computed_in(
            "unknown",
            CachePublication::Rows {
                from: 0,
                tail: &tail,
                continues: false,
                states: CacheStates::Endpoints([Some(freeze_words(vec![2.0]).unwrap()), None]),
                anchors: Vec::new(),
                pending: None,
                source_binding: None,
            },
         &mut volas_core::MemoryBudget::host_default());
        assert!(matches!(refused, Err(VolasError::ColumnNotFound(_))));
        assert!(frame.computed_since("unknown").is_none());
        assert!(!frame.has_computed_pending("unknown", 0));
        let mut budget = volas_core::MemoryBudget::host_default();
        ALLOCATIONS.set(Allocations {
            fail_at: 1,
            ..Allocations::default()
        });
        let result = frame.continuation(&mut budget);
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert!(frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.is_empty());
    });
}

#[test]
fn a_refused_directory_growth_preserves_the_shared_raw_anchor() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let anchors = Anchors::default();
        anchors
            .keep_all_in(vec![
                Checkpoint::with_raw_in(
                    anchor_binding(0),
                    vec![("close".into(), Column::f64(vec![2.0]))], &mut volas_core::MemoryBudget::host_default())
                .unwrap()], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let held = anchors.nearest(0).unwrap();
        let next = Checkpoint::with_raw_in(
                anchor_binding(1),
                vec![("close".into(), Column::f64(vec![2.0, 3.0]))], &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let points = vec![next.clone()];
        let mut budget = volas_core::MemoryBudget::host_default();
        let _session = volas_core::materialization::MemoryReservation::try_reserve(&mut budget, 1, 0, "anchor session").unwrap();
        ALLOCATIONS.set(Allocations {
            fail_at: 3,
            ..Allocations::default()
        });
        let result = anchors.keep_all_in(points, &mut budget);
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert!(std::ptr::eq(&*anchors.nearest(1).unwrap(), &*held));
        anchors.keep_all_in(vec![next.clone()], &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(*anchors.nearest(1).unwrap(), next);
    });
}

#[test]
fn a_refused_word_session_copy_keeps_the_cached_column() {
    let make = || {
        let mut frame = LiveFrame::new(
            DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 2])], None).unwrap(),
        )
        .unwrap();
        let states = StateBuffer::word_pair_in_budget([Some(vec![2.0; 37]), Some(vec![1.0; 37])], 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        install_ema(&mut frame, Column::f64(vec![2.0; 2]), states);
        frame
            .append_rows(
                &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap(),
             &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let held = frame.computed_resume_buffer("ema").unwrap().clone();
        (frame, held)
    };
    let step = |_: &LiveFrame, prior: &[f64], _: usize, next: &mut [f64]| {
        next.copy_from_slice(prior);
        next[0] += 1.0;
        Ok(Some(Scalar::F64(next[0])))
    };
    let workspace = || MemoryBudget::with_cap(Some(8192));
    let steps = std::thread::spawn(move || crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let (mut measured, _held) = make();
        let mut budget = workspace();
        ALLOCATIONS.set(Allocations::default());
        assert_eq!(
            measured
                .advance_computed_in("ema", &mut budget, |df, s| s.step_words(df, step).map(drop))
                .unwrap(),
            Some(Scalar::F64(3.0))
        );
        ALLOCATIONS.replace(Allocations::default()).count
    }))
    .join()
    .unwrap();
    assert!(
        steps >= 2,
        "the first step copies the shared frozen words once: {steps}"
    );
    for fail_at in 1..=steps {
        std::thread::spawn(move || crate::test_allocation::with_allocator(&ALLOCATOR, || {
            let (mut frame, held) = make();
            let before = format!("{:?}", frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap());
            let mut budget = workspace();
            ALLOCATIONS.set(Allocations {
                fail_at,
                ..Allocations::default()
            });
            let result = frame.advance_computed_in("ema", &mut budget, |df, s| s.step_words(df, step).map(drop));
            ALLOCATIONS.set(Allocations::default());
            assert!(
                matches!(result, Err(VolasError::Memory(_))),
                "allocation {fail_at}: {result:?}"
            );
            assert_eq!(
                format!("{:?}", frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap()),
                before,
                "allocation {fail_at}"
            );
            assert!(frame.has_stale_computed());
            assert_eq!(held.words(), Some(&[2.0; 37][..]));
        }))
        .join()
        .unwrap();
    }
}
