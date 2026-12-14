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
    install(last.try_into().unwrap(), before.try_into().unwrap())
}

fn endpoints(frame: &LiveFrame) -> ComputedContinuation {
    frame.continuation().unwrap().computed.remove(0)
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
    frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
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
                states: StateBuffer::word_pair([Some(vec![3.0]), Some(vec![1.0])], 0).unwrap(),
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
    frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
        session
            .step_ring_words(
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
                |input, ring| {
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
    let declined_ring = frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
        const LAYOUT: RingLayout = RingLayout {
            reach: 0,
            slots: 0,
            kernel_words: 1,
        };
        fn encode(snapshot: RingSnapshot<'_>, out: &mut [f64]) -> Result<()> {
            out[0] = snapshot.node(0).unwrap().kernel[0];
            Ok(())
        }
        session.step_ring_words(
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
            |_, ring| {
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
            .advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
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
    let error = frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
        assert_eq!(
            session.step_words(frame, sum_step)?,
            Some(Scalar::F64(25.0))
        );
        Err(VolasError::Value("declined publication".into()))
    });
    assert!(matches!(error, Err(VolasError::Value(_))));
    assert_eq!(endpoints(&frame), before);
    let panic = catch_unwind(AssertUnwindSafe(|| {
        frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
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
            .advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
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
            .advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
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
    frame.advance_computed_in("total", &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
        session.step_ring_words(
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
            |_, ring| {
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
