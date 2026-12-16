use std::sync::Arc;

use volas_compute::ring::{RingLayout, RingSnapshot, RingStep, RingTail};
use volas_core::{Column, DataFrame, MemoryBudget, Scalar, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{CachePublication, History, LiveFrame, Reach};
use volas_directive::{parse, Ast};

fn dummy_ast() -> Ast {
    (*parse("close").unwrap()).clone()
}

#[test]
fn growing_ring_preserves_each_endpoints_snapshot_width() {
    const LAYOUT: RingLayout = RingLayout {
        reach: 3,
        slots: 1,
        kernel_words: 0,
    };

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> volas_core::Result<()> {
        let node = snapshot.node(0).unwrap();
        assert_eq!(words.len(), 2 * node.count + 1);
        let (values, rest) = words.split_at_mut(node.count);
        let (positions, bitmap) = rest.split_at_mut(node.count);
        let tail = node.tails[0].unwrap();
        let mut validity = 0_u32;
        for (i, word) in values.iter_mut().enumerate() {
            let value = tail.get(i).unwrap();
            *word = value.unwrap_or(0.0);
            validity |= u32::from(value.is_some()) << i;
        }
        positions.copy_from_slice(node.positions);
        bitmap[0] = f64::from(validity);
        Ok(())
    }

    let make =
        |value| DataFrame::new(vec!["x".into()], vec![Column::f64(vec![value])], None).unwrap();
    let mut frame = LiveFrame::new(make(10.0)).unwrap();
    let key: Arc<str> = "growing".into();
    let options = IndicatorOptions::default();
    let binding = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    frame
        .publish_computed_in(
            &key,
            CachePublication::Install {
                values: Column::f64(vec![10.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states: [Some(volas_directive::live::StateBuffer::try_from_in(&[10.0, 0.0, 1.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    let step = |frame: &mut LiveFrame, row: usize, value: f64, reject| {
        assert_eq!(
            frame.computed_tail_in(&key, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().1[0]
                .as_ref()
                .unwrap()
                .snapshot(0, &mut MemoryBudget::host_default())
                .unwrap()
                .len(),
            2 * row + 1
        );
        frame.advance_computed_in(&key, &mut volas_core::MemoryBudget::host_default(), |data, session| {
            session.step_ring_words_in(
                data,
                &[LAYOUT],
                2 * (row + 1) + 1,
                |words, seeds| {
                    let (values, rest) = words.split_at(row);
                    let (positions, validity) = rest.split_at(row);
                    seeds[0].tails[0] = Some(RingTail::from_snapshot(values, validity).ok()?);
                    seeds[0].positions = positions;
                    Some(())
                },
                encode,
                |_, ring, _, _| {
                    let mut values = [None; 8];
                    values[0] = Some(value);
                    ring.push_row(0, row, values)?;
                    Ok(Some(Scalar::F64(value)))
                },
            )?;
            if reject {
                return Err(VolasError::Value("reject growing ring".into()));
            }
            Ok(())
        })
    };
    let endpoints = |frame: &LiveFrame| {
        frame.computed_tail_in(&key, 0, &mut volas_core::MemoryBudget::host_default()).unwrap().1.map(|state| {
            state.map(|state| {
                state
                    .copy_snapshot(0, &mut MemoryBudget::host_default())
                    .unwrap()
                    .into_owned()
            })
        })
    };
    frame.append_rows(&make(20.0), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        step(&mut frame, 1, 20.0, false).unwrap(),
        Some(Scalar::F64(20.0))
    );
    let saved = [
        Some(vec![10.0, 20.0, 0.0, 1.0, 3.0]),
        Some(vec![10.0, 0.0, 1.0]),
    ];
    assert_eq!(endpoints(&frame), saved);
    let shared = frame.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.append_rows(&make(30.0), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(
        step(&mut frame, 2, 30.0, true),
        Err(VolasError::Value(_))
    ));
    assert_eq!(endpoints(&frame), saved);
    assert_eq!(endpoints(&shared), saved);
    drop(shared);
    assert_eq!(
        step(&mut frame, 2, 30.0, false).unwrap(),
        Some(Scalar::F64(30.0))
    );
    assert_eq!(
        endpoints(&frame),
        [
            Some(vec![10.0, 20.0, 30.0, 0.0, 1.0, 2.0, 7.0]),
            saved[0].clone()
        ]
    );
    frame.append_folded(&make(40.0), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        step(&mut frame, 2, 40.0, false).unwrap(),
        Some(Scalar::F64(40.0))
    );
    assert_eq!(
        endpoints(&frame),
        [
            Some(vec![10.0, 20.0, 40.0, 0.0, 1.0, 2.0, 7.0]),
            saved[0].clone()
        ]
    );
}

#[test]
fn borrowed_ring_snapshot_can_be_encoded_twice() {
    const WIDTH: usize = 6;
    const LAYOUT: RingLayout = RingLayout {
        reach: 2,
        slots: 1,
        kernel_words: 1,
    };

    fn write_snapshot(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
        let node = snapshot.node(0).unwrap();
        assert_eq!(node.count, 2);
        let tail = node.tails[0].unwrap();
        let mut validity = 0_u32;
        for (index, word) in words[..2].iter_mut().enumerate() {
            let value = tail.get(index).unwrap();
            *word = value.unwrap_or(0.0);
            validity |= u32::from(value.is_some()) << index;
        }
        words[2..4].copy_from_slice(node.positions);
        words[4] = f64::from(validity);
        words[5] = node.kernel[0];
    }

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> volas_core::Result<()> {
        write_snapshot(snapshot, words);
        let mut second = [f64::INFINITY; WIDTH];
        write_snapshot(snapshot, &mut second);
        assert!(words
            .iter()
            .zip(second)
            .all(|(first, second)| first.to_bits() == second.to_bits()));
        Ok(())
    }

    let make =
        |value| DataFrame::new(vec!["x".into()], vec![Column::f64(vec![value])], None).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0123);
    let mut frame = LiveFrame::new(make(nan)).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let binding = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![1.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 1,
                    resume: 0,
                    continuation: 2,
                    history: History::Recursive,
                },
                states: [
                    Some(volas_directive::live::StateBuffer::try_from_in(&[nan, 0.0, 0.0, 0.0, 1.0, 7.0], &mut volas_core::MemoryBudget::host_default()).unwrap()),
                    None,
                ],
                anchors: Vec::new(),
                options,
                binding_key: key,
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    frame.append_rows(&make(2.0), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let published = frame
        .advance_computed_in("y", &mut volas_core::MemoryBudget::host_default(), |data, session| {
            session
                .step_ring_words_in(
                    data,
                    &[LAYOUT],
                    WIDTH,
                    |words, seeds| {
                        seeds[0].tails[0] =
                            Some(RingTail::from_snapshot(&words[..1], &words[4..5]).ok()?);
                        seeds[0].positions = &words[2..3];
                        seeds[0].kernel = &words[5..];
                        Some(())
                    },
                    encode,
                    |_, ring, _, _| {
                        ring.push_row(0, 1, [None; 8])?;
                        ring.operands(0).unwrap().next_kernel[0] = -0.0;
                        Ok(Some(Scalar::F64(2.0)))
                    },
                )
                .map(drop)
        })
        .unwrap();
    assert_eq!(published, Some(Scalar::F64(2.0)));
    let words = frame.copy_computed_checkpoint_words_in("y", &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    let expected = [nan, 0.0, 0.0, 1.0, 1.0, -0.0].map(f64::to_bits);
    assert_eq!(
        words.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn rejected_incremental_kernel_step_preserves_both_queue_endpoints() {
    const WIDTH: usize = 10;
    const LAYOUT: RingLayout = RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: WIDTH,
    };

    fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> volas_core::Result<()> {
        words.copy_from_slice(snapshot.node(0).unwrap().kernel);
        Ok(())
    }

    fn advance(
        frame: &mut LiveFrame,
        update: impl FnOnce(&mut RingStep<'_>) -> volas_core::Result<Option<Scalar>>,
        reject: bool,
    ) -> volas_core::Result<Option<Scalar>> {
        frame.advance_computed_in("queue", &mut volas_core::MemoryBudget::host_default(), |data, session| {
            session.step_ring_words_in(
                data,
                &[LAYOUT],
                WIDTH,
                |words, seeds| {
                    seeds[0].kernel = words;
                    Some(())
                },
                encode,
                |_, ring, _, _| {
                    ring.hold_row(0)?;
                    update(ring)
                },
            )?;
            if reject {
                return Err(VolasError::Value("reject queue update".into()));
            }
            Ok(())
        })
    }

    fn endpoints(frame: &LiveFrame) -> [Vec<u64>; 2] {
        let (_, states) = frame.computed_tail_in("queue", 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        states.map(|state| {
            state
                .unwrap()
                .snapshot(0, &mut MemoryBudget::host_default())
                .unwrap()
                .iter()
                .map(|word| word.to_bits())
                .collect()
        })
    }

    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = LiveFrame::new(make(vec![3.0, -0.0, -1.0, -2.0])).unwrap();
    let options = IndicatorOptions::default();
    let key: Arc<str> = Arc::from("queue");
    let binding = frame
        .checkpoint_binding(key.clone(), options, 0, 4)
        .unwrap();
    // A full deque wrapped at slot three, with head, length and four (row, value) pairs.
    let seed: [f64; WIDTH] = [3.0, 4.0, 1.0, -0.0, 2.0, -1.0, 3.0, -2.0, 0.0, 3.0];
    frame
        .publish_computed_in(
            "queue",
            CachePublication::Install {
                values: Column::f64(vec![3.0; 4]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 3,
                    resume: 0,
                    continuation: 4,
                    history: History::Recursive,
                },
                states: [Some(volas_directive::live::StateBuffer::try_from_in(seed.as_slice(), &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
                anchors: Vec::new(),
                options,
                binding_key: key,
                source_binding: Some(binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    frame.append_rows(&make(vec![-3.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        advance(
            &mut frame,
            |ring| {
                ring.operands_prefix(0, 2).unwrap().next_kernel[0] = 0.0;
                ring.set_kernel_word(0, 8, 4.0)?;
                ring.set_kernel_word(0, 9, -3.0)?;
                Ok(Some(Scalar::F64(-0.0)))
            },
            false
        )
        .unwrap(),
        Some(Scalar::F64(-0.0))
    );
    let last: [f64; WIDTH] = [0.0, 4.0, 1.0, -0.0, 2.0, -1.0, 3.0, -2.0, 4.0, -3.0];
    let original = [
        last.map(f64::to_bits).to_vec(),
        seed.map(f64::to_bits).to_vec(),
    ];
    assert_eq!(endpoints(&frame), original);

    let replace_queue = |ring: &mut RingStep<'_>| {
        ring.set_kernel_word(0, 0, 1.0)?;
        ring.set_kernel_word(0, 1, 1.0)?;
        for word in 2..WIDTH {
            ring.set_kernel_word(0, word, 0.0)?;
        }
        ring.set_kernel_word(0, 4, 5.0)?;
        ring.set_kernel_word(0, 5, 9.0)?;
        assert_eq!(ring.kernel_word(0, 5), Some(9.0));
        Ok(Some(Scalar::F64(9.0)))
    };
    frame.append_rows(&make(vec![9.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        advance(
            &mut frame,
            |ring| {
                replace_queue(ring)?;
                Ok(None)
            },
            false
        )
        .unwrap(),
        None
    );
    assert_eq!(endpoints(&frame), original);
    assert!(matches!(
        advance(&mut frame, replace_queue, true),
        Err(VolasError::Value(_))
    ));
    assert_eq!(endpoints(&frame), original);
    assert_eq!(
        advance(&mut frame, replace_queue, false).unwrap(),
        Some(Scalar::F64(9.0))
    );
    let popped: [f64; WIDTH] = [1.0, 1.0, 0.0, 0.0, 5.0, 9.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        endpoints(&frame),
        [popped.map(f64::to_bits).to_vec(), original[0].clone()]
    );

    frame.append_folded(&make(vec![-4.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        advance(
            &mut frame,
            |ring| {
                assert_eq!(
                    ring.kernel_word(0, 3).map(f64::to_bits),
                    Some((-0.0_f64).to_bits())
                );
                ring.set_kernel_word(0, 2, 5.0)?;
                ring.set_kernel_word(0, 3, -4.0)?;
                let queue = ring.operands_prefix(0, 4).unwrap();
                assert_eq!(&*queue.next_kernel, &[0.0, 4.0, 5.0, -4.0]);
                queue.next_kernel[0] = 1.0;
                Ok(Some(Scalar::F64(-1.0)))
            },
            false
        )
        .unwrap(),
        Some(Scalar::F64(-1.0))
    );
    let retry: [f64; WIDTH] = [1.0, 4.0, 5.0, -4.0, 2.0, -1.0, 3.0, -2.0, 4.0, -3.0];
    assert_eq!(
        endpoints(&frame),
        [retry.map(f64::to_bits).to_vec(), original[0].clone()]
    );
}
