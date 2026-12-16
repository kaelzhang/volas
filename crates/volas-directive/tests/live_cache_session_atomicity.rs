use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use volas_compute::ring::{RingLayout, RingSnapshot};
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Result, Scalar, VolasError};
use volas_directive::live::{
    CachePublication, CacheStates, Checkpoint, ComputedContinuation, History, LiveFrame, Reach,
    StateBuffer,
};
use volas_directive::{parse, Ast};

fn dummy_ast() -> Ast {
    (*parse("close").unwrap()).clone()
}

fn input(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap()
}

fn install(last: StateBuffer, before: StateBuffer) -> LiveFrame {
    let mut frame = LiveFrame::new(input(vec![1.0, 2.0])).unwrap();
    let binding = frame
        .checkpoint_binding("total".into(), Default::default(), 0, 2)
        .unwrap();
    frame
        .publish_computed_in(
            "total",
            CachePublication::Install {
                values: Column::f64(vec![1.0, 3.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states: [Some(last), Some(before)],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: "total".into(),
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    frame
}

fn frozen(last: Vec<f64>, before: Vec<f64>) -> LiveFrame {
    install(volas_directive::live::StateBuffer::try_from_in(&last, &mut volas_core::MemoryBudget::host_default()).unwrap(), volas_directive::live::StateBuffer::try_from_in(&before, &mut volas_core::MemoryBudget::host_default()).unwrap())
}

fn endpoints(frame: &LiveFrame) -> ComputedContinuation {
    frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.remove(0)
}

fn sum_step(
    frame: &LiveFrame,
    prior: &[f64],
    _: usize,
    next: &mut [f64],
) -> Result<Option<Scalar>> {
    next[0] = prior[0] + frame.frame().column("x")?.get_f64(frame.height() - 1);
    Ok(Some(Scalar::F64(next[0])))
}

fn advance(frame: &mut LiveFrame) -> Result<Option<Scalar>> {
    frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, sum_step).map(drop)
    })
}

#[test]
fn repeated_same_label_append_republishes_one_row_with_both_source_proofs() {
    let labeled = |labels: Vec<i64>, values| {
        let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let mut frame = LiveFrame::new(labeled(vec![10, 20], vec![1.0, 2.0])).unwrap();
    let key = Arc::<str>::from("total");
    let options = Default::default();
    let binding = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    frame
        .publish_computed_in(
            "total",
            CachePublication::Install {
                values: Column::f64(vec![1.0, 3.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states: StateBuffer::word_pair_in_budget([Some(vec![3.0]), Some(vec![1.0])], 0, &mut volas_core::MemoryBudget::host_default()).unwrap(),
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    frame.append_rows(&labeled(vec![30], vec![4.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(7.0)));
    let previous = frame.computed_state_binding("total", true).unwrap().clone();
    let mut last = frame
        .computed_state_binding("total", false)
        .unwrap()
        .clone();
    for (value, changed) in [(4.0, false), (6.0, true), (6.0, false)] {
        frame.append_rows(&labeled(vec![30], vec![value]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(frame.height(), 3);
        assert_eq!(frame.proves_checkpoint(&last), !changed);
        assert_eq!(
            frame.computed_state_binding("total", false),
            Some(&previous)
        );
        assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(3.0 + value)));
        assert_eq!(
            frame.frame().column("total").unwrap().as_f64(),
            Some(&[1.0, 3.0, 3.0 + value][..])
        );
        assert_eq!(frame.computed_state_binding("total", true), Some(&previous));
        last = frame
            .computed_state_binding("total", false)
            .unwrap()
            .clone();
        assert_eq!(last.covered, 0..3);
        assert!(frame.proves_checkpoint(&last));
    }
}

fn total_step(frame: &mut LiveFrame) -> Result<Option<Scalar>> {
    const LAYOUT: RingLayout = RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 1,
    };
    fn encode(snapshot: RingSnapshot<'_>, out: &mut [f64]) -> Result<()> {
        out[0] = snapshot.node(0).unwrap().kernel[0];
        Ok(())
    }
    frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session
            .step_ring_words_in(
                frame,
                &[LAYOUT],
                1,
                |words, seeds| {
                    if words.len() != 1 {
                        return None;
                    }
                    seeds[0].kernel = words;
                    Some(())
                },
                encode,
                |input, ring, _, _| {
                    ring.hold_row(0)?;
                    let prior = ring.kernel_word(0, 0).unwrap();
                    let next = prior + input.frame().column("x")?.get_f64(input.height() - 1);
                    ring.set_kernel_word(0, 0, next)?;
                    Ok(Some(Scalar::F64(next)))
                },
            )
            .map(drop)
    })
}

#[test]
fn publication_requires_a_decided_source() {
    let mut frame = frozen(vec![3.0], vec![1.0]);
    frame.append_rows(&input(vec![4.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Declining a staged ring step leaves endpoints unchanged; a subsequent step commits cleanly.
    let before_ring = endpoints(&frame);
    let declined_ring = frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        const LAYOUT: RingLayout = RingLayout {
            reach: 0,
            slots: 0,
            kernel_words: 1,
        };
        fn encode(snapshot: RingSnapshot<'_>, out: &mut [f64]) -> Result<()> {
            out[0] = snapshot.node(0).unwrap().kernel[0];
            Ok(())
        }
        session.step_ring_words_in(
            frame,
            &[LAYOUT],
            1,
            |words, seeds| {
                if words.len() != 1 {
                    return None;
                }
                seeds[0].kernel = words;
                Some(())
            },
            encode,
            |_, ring, _, _| {
                ring.hold_row(0)?;
                ring.set_kernel_word(0, 0, 999.0)?;
                Ok(None)
            },
        )?;
        Ok(())
    });
    assert_eq!(declined_ring.unwrap(), None);
    assert_eq!(endpoints(&frame), before_ring);
    assert_eq!(total_step(&mut frame).unwrap(), Some(Scalar::F64(7.0))); // copied committed activity
    assert_eq!(
        endpoints(&frame)
            .state_before_last
            .map(|record| record.words),
        Some(vec![3.0])
    );

    frame.append_rows(&input(vec![5.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(total_step(&mut frame).unwrap(), Some(Scalar::F64(12.0))); // exclusive staged activity
    let shared = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.append_rows(&input(vec![6.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(18.0))); // staged in a word copy
    assert_eq!(
        endpoints(&shared)
            .state
            .map(|record| (record.binding.covered.end - 1, record.words)),
        Some((3, vec![12.0]))
    );
    assert_eq!(
        endpoints(&shared)
            .state_before_last
            .map(|record| record.words),
        Some(vec![7.0])
    );

    frame.append_rows(&input(vec![7.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = endpoints(&frame);
    assert_eq!(
        frame
            .advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                assert_eq!(
                    session.step_words(frame, |_, _, _, next| {
                        next[0] = 99.0;
                        Ok(None)
                    })?,
                    None
                );
                Ok(())
            })
            .unwrap(),
        None
    );
    assert_eq!(endpoints(&frame), before);
    let error = frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        assert_eq!(
            session.step_words(frame, sum_step)?,
            Some(Scalar::F64(25.0))
        );
        Err(VolasError::Value("declined publication".into()))
    });
    assert!(matches!(error, Err(VolasError::Value(_))));
    assert_eq!(endpoints(&frame), before);
    let panic = catch_unwind(AssertUnwindSafe(|| {
        frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
            assert_eq!(
                session.step_words(frame, sum_step)?,
                Some(Scalar::F64(25.0))
            );
            panic!("failed after staging")
        })
    }));
    assert!(panic.is_err());
    assert_eq!(endpoints(&frame), before);

    let mut nested = frozen(vec![3.0], vec![1.0]);
    nested.append_rows(&input(vec![8.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        frame
            .advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                session
                    .step_words(frame, |_, prior, _, next| {
                        next[0] = prior[0] + 7.0;
                        assert_eq!(advance(&mut nested).unwrap(), Some(Scalar::F64(11.0)));
                        Ok(Some(Scalar::F64(next[0])))
                    })
                    .map(drop)
            })
            .unwrap(),
        Some(Scalar::F64(25.0))
    );
    assert_eq!(
        endpoints(&frame)
            .state_before_last
            .map(|record| record.words),
        Some(vec![18.0])
    );

    frame.append_folded(&input(vec![10.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        frame
            .advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
                std::thread::scope(|scope| {
                    scope
                        .spawn(move || session.step_words(frame, sum_step).map(drop))
                        .join()
                        .unwrap()
                })
            })
            .unwrap(),
        Some(Scalar::F64(28.0))
    );
    assert_eq!(
        endpoints(&frame)
            .state_before_last
            .map(|record| record.words),
        Some(vec![18.0])
    );
    let mut budget = MemoryBudget::host_default();
    let state = volas_compute::StateWords::from_vec_in(vec![28.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let prior = volas_compute::StateWords::from_vec_in(vec![18.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let binding = frame
        .checkpoint_binding("total".into(), Default::default(), 0, 6)
        .unwrap();
    frame
        .publish_computed_in(
            "total",
            CachePublication::Rows {
                from: 5,
                tail: &Column::f64(vec![28.0]),
                continues: true,
                states: CacheStates::Replay {
                    states: [Some(&state), Some(&prior)],
                    pending: None,
                },
                anchors: Vec::new(),
                pending: None,
                source_binding: Some(binding),
            },
            &mut budget,
        )
        .unwrap();
    let replayed = endpoints(&frame);
    assert_eq!(
        replayed
            .state
            .map(|record| (record.binding.covered.end - 1, record.words)),
        Some((5, vec![28.0]))
    );
    assert_eq!(
        replayed.state_before_last.map(|record| record.words),
        Some(vec![18.0])
    );
    assert_eq!(replayed.first_present, Some(0));
    assert_eq!(
        frame.frame().column("total").unwrap().as_f64().unwrap(),
        &[1.0, 3.0, 7.0, 12.0, 18.0, 28.0]
    );
}

fn staged_tape(frame: &mut LiveFrame, width: usize, decline: bool) -> Result<Option<Scalar>> {
    fn encode(snapshot: RingSnapshot<'_>, out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(snapshot.node(0).unwrap().kernel);
        Ok(())
    }
    let layout = RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: width,
    };
    frame.advance_computed_in("total", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_ring_words_in(
            frame,
            &[layout],
            width,
            |words, seeds| {
                if words.len() != width {
                    return None;
                }
                seeds[0].kernel = words;
                Some(())
            },
            encode,
            |_, ring, _, _| {
                ring.hold_row(0)?;
                Ok(Some(Scalar::F64(8.0)))
            },
        )?;
        if decline {
            return Err(VolasError::Value("discarded copied state".into()));
        }
        Ok(())
    })
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn replay_budget_refuses_retained_anchors_before_publishing_rows() {
    let mut frame = frozen(vec![3.0], vec![1.0]);
    frame.append_rows(&input(vec![4.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = endpoints(&frame);
    let tail = Column::f64(vec![7.0]);
    let state = volas_compute::StateWords::from_vec_in(vec![7.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let prior = volas_compute::StateWords::from_vec_in(vec![3.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let point = Checkpoint::with_state_in(
        frame
            .checkpoint_binding("total".into(), Default::default(), 0, 2)
            .unwrap(),
        volas_compute::StateWords::from_vec_in(vec![3.0; 1024], &mut volas_core::MemoryBudget::host_default()).unwrap(),
        &mut volas_core::MemoryBudget::host_default(),
    )
    .unwrap();
    let publish = |frame: &mut LiveFrame, anchors, budget: &mut MemoryBudget| {
        let binding = frame
            .checkpoint_binding("total".into(), Default::default(), 0, 3)
            .unwrap();
        frame.publish_computed_in(
            "total",
            CachePublication::Rows {
                from: 2,
                tail: &tail,
                continues: true,
                states: CacheStates::Replay {
                    states: [Some(&state), Some(&prior)],
                    pending: None,
                },
                anchors,
                pending: None,
                source_binding: Some(binding),
            },
            budget,
        )
    };
    let mut short = MemoryBudget::with_cap(Some(2048));
    publish(
        &mut frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        Vec::new(),
        &mut MemoryBudget::with_cap(Some(2048)),
    )
    .unwrap();
    assert!(matches!(
        publish(&mut frame, vec![point.clone()], &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);
    assert_eq!(endpoints(&frame), before);
    assert!(frame
        .computed_anchors_ref("total")
        .unwrap()
        .nearest(1)
        .is_none());
    publish(
        &mut frame,
        vec![point],
        &mut MemoryBudget::with_cap(Some(1 << 20)),
    )
    .unwrap();
    assert_eq!(
        frame.frame().column("total").unwrap().as_f64().unwrap(),
        &[1.0, 3.0, 7.0]
    );
    assert_eq!(
        endpoints(&frame)
            .state
            .map(|record| (record.binding.covered.end - 1, record.words)),
        Some((2, vec![7.0]))
    );
    assert_eq!(
        frame
            .computed_anchors_ref("total")
            .unwrap()
            .nearest(1)
            .unwrap()
            .at,
        1
    );
}

#[test]
fn frozen_state_seeds_every_storage_word() {
    let values = [11.0, -0.0, f64::from_bits(0x7ff8_0000_0000_1024)];
    let mut frame = frozen(values.to_vec(), vec![0.0; 3]);
    frame.append_rows(&input(vec![9.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        staged_tape(&mut frame, 3, true),
        Err(VolasError::Value(_))
    ));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(
        endpoints(&frame)
            .state_before_last
            .map(|record| record.words),
        Some(vec![0.0; 3])
    );

    for width in [2, 4] {
        assert_eq!(staged_tape(&mut frame, width, false).unwrap(), None);
        assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
        assert_eq!(
            endpoints(&frame)
                .state_before_last
                .map(|record| record.words),
            Some(vec![0.0; 3])
        );
    }
    assert!(matches!(
        staged_tape(&mut frame, usize::MAX, false),
        Err(VolasError::Overflow(_))
    ));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(
        staged_tape(&mut frame, 3, false).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));

    let held = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.append_rows(&input(vec![10.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(staged_tape(&mut frame, 4, false).unwrap(), None);
    assert!(matches!(
        staged_tape(&mut frame, 3, true),
        Err(VolasError::Value(_))
    ));
    assert_eq!(
        staged_tape(&mut frame, 3, false).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(bits(&endpoints(&held).state.unwrap().words), bits(&values));

    let mut frame = frozen(Vec::new(), Vec::new());
    frame.append_rows(&input(vec![9.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        staged_tape(&mut frame, 0, false).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert!(endpoints(&frame).state.unwrap().words.is_empty());
}

#[test]
fn single_column_projection_refusal_preserves_both_new_and_stale_cache_state() {
    use volas_core::materialization::MemoryReservation;
    use volas_directive::live::{CachedColumn, ServiceError};

    let rows = |from: usize, to: usize, price| {
        let labels = (from..to).map(|row| format!("{row:03}{}", "x".repeat(2048))).collect();
        let index = Index::from_column(&Column::str(labels)).unwrap();
        DataFrame::new(
            vec!["close".into()], vec![Column::f64(vec![price; to - from])], Some(index),
        ).unwrap()
    };
    for (name, stale) in [("close+1", false), ("median:3", true)] {
        let mut budget = MemoryBudget::with_cap(Some(2 << 20));
        let mut live = LiveFrame::bounded(rows(0, 100, 5.0), 64, &["median:3"], Default::default(), &mut budget).unwrap();
        if stale {
            live.append_rows(&rows(100, 103, 7.0), &mut budget).unwrap();
        }
        let saved = budget.transient(|scope| live.continuation(scope)).unwrap();
        let origin = live.origin();
        let committed = budget.committed();
        let old = live.frame().column("median:3").unwrap();
        assert_eq!(old.get_f64(99), 5.0);
        let old = old.clone();
        let mut reached = false;
        let present = |frame: &LiveFrame, cached: CachedColumn, budget: &mut MemoryBudget| {
            let CachedColumn::Frame(name) = cached else { panic!("expected a cached column"); };
            let (start, len) = frame.logical_range();
            frame.project(&[name], start, start + len, budget).map_err(ServiceError::from)
        };
        let refused = live.materialize_refresh_with(
            name, &mut budget,
            |staged, cached, workspace| {
                reached = true;
                let CachedColumn::Frame(ref slot) = cached else { panic!("expected staged cache"); };
                let col = staged.frame().column(slot).unwrap();
                assert_eq!(col.get_f64(col.len() - 1), if stale { 7.0 } else { 6.0 });
                let ballast = workspace.remaining().checked_sub(32).unwrap();
                let _held = MemoryReservation::try_reserve(workspace, 1, ballast, "projection test headroom")?;
                present(staged, cached, workspace)
            },
            |error| error,
        );
        assert!(reached);
        assert!(matches!(refused, Err(ServiceError::Core(VolasError::Memory(_)))));
        assert_eq!(live.origin(), origin);
        assert_eq!(budget.committed(), committed);
        let current = live.frame().column("median:3").unwrap();
        assert_eq!(current.validity(), old.validity());
        assert!(current.as_f64().unwrap().iter().zip(old.as_f64().unwrap())
            .all(|(left, right)| left.to_bits() == right.to_bits()));
        assert_eq!(budget.transient(|scope| live.continuation(scope)).unwrap(), saved);
        assert_eq!(live.has_stale_computed(), stale);

        let (presented, changed) = live.materialize_refresh_with(name, &mut budget, present, |e| e).unwrap();
        assert!(changed);
        assert_eq!(presented.height(), 64);
        let col = &presented.columns()[0];
        assert_eq!(col.get_f64(0), if stale { 5.0 } else { 6.0 });
        assert_eq!(col.get_f64(63), if stale { 7.0 } else { 6.0 });
        assert!(!live.has_stale_computed());
    }
}
