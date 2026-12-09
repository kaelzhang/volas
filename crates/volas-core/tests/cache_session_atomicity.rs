use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use volas_core::dataframe::{CachePublication, CacheStates, ComputedContinuation, LiveState, StateBuffer, StateWords};
use volas_core::{Column, DataFrame, History, Index, IndexKind, MemoryBudget, Reach, Result, Scalar, VolasError};

fn input(values: Vec<f64>) -> DataFrame {
    DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap()
}

fn install(last: StateBuffer, before: StateBuffer) -> DataFrame {
    let mut frame = input(vec![1.0, 2.0]);
    frame.publish_computed("total", CachePublication::Install {
        values: Column::f64(vec![1.0, 3.0]),
        directive: Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: [Some(last), Some(before)],
        anchors: Vec::new(), options: Default::default(), binding_key: "total".into(),
        source_binding: Some(frame.checkpoint_binding("total".into(), Default::default(), 0, 2).unwrap()),
    }).unwrap();
    frame
}

fn frozen(last: Vec<f64>, before: Vec<f64>) -> DataFrame {
    install(last.try_into().unwrap(), before.try_into().unwrap())
}

fn endpoints(frame: &DataFrame) -> ComputedContinuation {
    frame.continuation().unwrap().computed.remove(0)
}

fn sum_step(frame: &DataFrame, prior: &[f64], _: usize, next: &mut [f64]) -> Result<Option<Scalar>> {
    next[0] = prior[0] + frame.column("x")?.get_f64(frame.height() - 1);
    Ok(Some(Scalar::F64(next[0])))
}

fn advance(frame: &mut DataFrame) -> Result<Option<Scalar>> {
    frame.advance_computed("total", |frame, session| session.step_words(frame, sum_step).map(drop))
}

#[test]
fn repeated_same_label_append_republishes_one_row_with_both_source_proofs() {
    let labeled = |labels: Vec<i64>, values| {
        let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let mut frame = labeled(vec![10, 20], vec![1.0, 2.0]);
    let key = Arc::<str>::from("total");
    let options = Default::default();
    frame.publish_computed("total", CachePublication::Install {
        values: Column::f64(vec![1.0, 3.0]), directive: Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: StateBuffer::word_pair([Some(vec![3.0]), Some(vec![1.0])], 0).unwrap(),
        anchors: Vec::new(), options, binding_key: key.clone(),
        source_binding: Some(frame.checkpoint_binding(key, options, 0, 2).unwrap()),
    }).unwrap();
    frame.append(&labeled(vec![30], vec![4.0])).unwrap();
    assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(7.0)));
    let previous = frame.computed_state_binding("total", true).unwrap().clone();
    let mut last = frame.computed_state_binding("total", false).unwrap().clone();
    for (value, changed) in [(4.0, false), (6.0, true), (6.0, false)] {
        frame.append(&labeled(vec![30], vec![value])).unwrap();
        assert_eq!(frame.height(), 3);
        assert_eq!(frame.proves_checkpoint(&last), !changed);
        assert_eq!(frame.computed_state_binding("total", false), Some(&previous));
        assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(3.0 + value)));
        assert_eq!(frame.column("total").unwrap().as_f64(), Some(&[1.0, 3.0, 3.0 + value][..]));
        assert_eq!(frame.computed_state_binding("total", true), Some(&previous));
        last = frame.computed_state_binding("total", false).unwrap().clone();
        assert_eq!(last.covered, 0..3);
        assert!(frame.proves_checkpoint(&last));
    }
}

#[derive(Clone, Copy)]
struct Total(f64, Option<f64>);

impl LiveState for Total {
    type Item = ();

    fn snapshot_len(&self) -> usize { 1 }

    fn write_snapshot(&self, _: &[()], out: &mut [f64]) { out[0] = self.0; }

    fn previous(&self) -> Option<Self> { self.1.map(|value| Self(value, None)) }

    fn storage_len(&self) -> usize { 0 }

    fn seed_storage(&self, _: &[f64], storage: &mut [()]) -> Option<()> {
        storage.is_empty().then_some(())
    }
}

fn total_step(frame: &mut DataFrame) -> Result<Option<Scalar>> {
    frame.advance_computed("total", |frame, session| {
        session.step_live(frame, |buffer| {
            buffer.live().or_else(|| Some(Total(*buffer.words()?.first()?, None)))
        }, |input, next| {
            next.1 = Some(next.0);
            next.0 += input.column("x")?.get_f64(input.height() - 1);
            Ok(Some(Scalar::F64(next.0)))
        }).map(drop)
    })
}

#[test]
fn publication_requires_a_decided_source() {
    let publication = include_str!("../src/dataframe/publish.rs");
    assert!(publication.lines().filter(|line| line.trim_end().ends_with(".commit_staged();"))
        .all(|line| line.trim_start().starts_with("let ")), "a required staged commit must be checked");
    let mut frame = frozen(vec![3.0], vec![1.0]);
    frame.append(&input(vec![4.0])).unwrap();
    assert_eq!(total_step(&mut frame).unwrap(), Some(Scalar::F64(7.0))); // copied committed activity
    assert_eq!(endpoints(&frame).state_before_last.map(|record| record.words), Some(vec![3.0]));

    frame.append(&input(vec![5.0])).unwrap();
    assert_eq!(total_step(&mut frame).unwrap(), Some(Scalar::F64(12.0))); // exclusive staged activity
    let shared = frame.clone();
    frame.append(&input(vec![6.0])).unwrap();
    assert_eq!(advance(&mut frame).unwrap(), Some(Scalar::F64(18.0))); // staged in a word copy
    assert_eq!(endpoints(&shared).state.map(|record| (record.binding.covered.end - 1, record.words)), Some((3, vec![12.0])));
    assert_eq!(endpoints(&shared).state_before_last.map(|record| record.words), Some(vec![7.0]));

    frame.append(&input(vec![7.0])).unwrap();
    let before = endpoints(&frame);
    assert_eq!(frame.advance_computed("total", |frame, session| {
        assert_eq!(session.step_words(frame, |_, _, _, next| {
            next[0] = 99.0;
            Ok(None)
        })?, None);
        Ok(())
    }).unwrap(), None);
    assert_eq!(endpoints(&frame), before);
    let error = frame.advance_computed("total", |frame, session| {
        assert_eq!(session.step_words(frame, sum_step)?, Some(Scalar::F64(25.0)));
        Err(VolasError::Value("declined publication".into()))
    });
    assert!(matches!(error, Err(VolasError::Value(_))));
    assert_eq!(endpoints(&frame), before);
    let panic = catch_unwind(AssertUnwindSafe(|| frame.advance_computed("total", |frame, session| {
        assert_eq!(session.step_words(frame, sum_step)?, Some(Scalar::F64(25.0)));
        panic!("failed after staging")
    })));
    assert!(panic.is_err());
    assert_eq!(endpoints(&frame), before);

    let mut nested = frozen(vec![3.0], vec![1.0]);
    nested.append(&input(vec![8.0])).unwrap();
    assert_eq!(frame.advance_computed("total", |frame, session| {
        session.step_words(frame, |_, prior, _, next| {
            next[0] = prior[0] + 7.0;
            assert_eq!(advance(&mut nested).unwrap(), Some(Scalar::F64(11.0)));
            Ok(Some(Scalar::F64(next[0])))
        }).map(drop)
    }).unwrap(), Some(Scalar::F64(25.0)));
    assert_eq!(endpoints(&frame).state_before_last.map(|record| record.words), Some(vec![18.0]));

    frame.replace_last_row(&input(vec![10.0]), 0).unwrap();
    assert_eq!(frame.advance_computed("total", |frame, session| {
        std::thread::scope(|scope| {
            scope.spawn(move || session.step_words(frame, sum_step).map(drop)).join().unwrap()
        })
    }).unwrap(), Some(Scalar::F64(28.0)));
    assert_eq!(endpoints(&frame).state_before_last.map(|record| record.words), Some(vec![18.0]));
    let mut budget = MemoryBudget::host_default();
    let state = StateWords::try_from(vec![28.0]).unwrap();
    let prior = StateWords::try_from(vec![18.0]).unwrap();
    frame.publish_computed("total", CachePublication::Rows {
        from: 5,
        tail: &Column::f64(vec![28.0]),
        continues: true,
        states: CacheStates::Replay { states: [Some(&state), Some(&prior)], pending: None, budget: &mut budget },
        anchors: Vec::new(),
        pending: None,
        source_binding: Some(frame.checkpoint_binding("total".into(), Default::default(), 0, 6).unwrap()),
    }).unwrap();
    let replayed = endpoints(&frame);
    assert_eq!(replayed.state.map(|record| (record.binding.covered.end - 1, record.words)), Some((5, vec![28.0])));
    assert_eq!(replayed.state_before_last.map(|record| record.words), Some(vec![18.0]));
    assert_eq!(replayed.first_present, Some(0));
    assert_eq!(frame.column("total").unwrap().as_f64().unwrap(), &[1.0, 3.0, 7.0, 12.0, 18.0, 28.0]);
}

#[derive(Clone, Copy)]
struct Tape(usize);

impl LiveState for Tape {
    type Item = f64;

    fn snapshot_len(&self) -> usize { self.0 }

    fn write_snapshot(&self, storage: &[f64], out: &mut [f64]) { out.copy_from_slice(storage); }

    fn storage_len(&self) -> usize { self.0 }

    fn seed_storage(&self, words: &[f64], storage: &mut [f64]) -> Option<()> {
        if self.0 != words.len() || self.0 != storage.len() {
            return None;
        }
        storage.copy_from_slice(words);
        Some(())
    }
}

fn staged_tape(frame: &mut DataFrame, width: usize, decline: bool) -> Result<Option<Scalar>> {
    frame.advance_computed("total", |frame, session| {
        session.step_live(frame, |_| Some(Tape(width)), |_, _| Ok(Some(Scalar::F64(8.0))))?;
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
    frame.append(&input(vec![4.0])).unwrap();
    let before = endpoints(&frame);
    let tail = Column::f64(vec![7.0]);
    let state = StateWords::try_from(vec![7.0]).unwrap();
    let prior = StateWords::try_from(vec![3.0]).unwrap();
    let point = volas_core::Checkpoint::with_state(frame.checkpoint_binding("total".into(), Default::default(), 0, 2).unwrap(), StateWords::try_from(vec![3.0; 1024]).unwrap()).unwrap();
    let publish = |frame: &mut DataFrame, anchors, budget: &mut MemoryBudget| {
        frame.publish_computed("total", CachePublication::Rows {
            from: 2, tail: &tail, continues: true,
            states: CacheStates::Replay { states: [Some(&state), Some(&prior)], pending: None, budget },
            anchors, pending: None,
            source_binding: Some(frame.checkpoint_binding("total".into(), Default::default(), 0, 3).unwrap()),
        })
    };
    let mut short = MemoryBudget::with_cap(Some(2048));
    publish(&mut frame.clone(), Vec::new(), &mut MemoryBudget::with_cap(Some(2048))).unwrap();
    assert!(matches!(publish(&mut frame, vec![point.clone()], &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    assert_eq!(endpoints(&frame), before);
    assert!(frame.computed_anchors_ref("total").unwrap().nearest(1).is_none());
    publish(&mut frame, vec![point], &mut MemoryBudget::with_cap(Some(1 << 20))).unwrap();
    assert_eq!(frame.column("total").unwrap().as_f64().unwrap(), &[1.0, 3.0, 7.0]);
    assert_eq!(endpoints(&frame).state.map(|record| (record.binding.covered.end - 1, record.words)), Some((2, vec![7.0])));
    assert_eq!(frame.computed_anchors_ref("total").unwrap().nearest(1).unwrap().at, 1);
}

#[test]
fn frozen_state_seeds_every_storage_word() {
    let live_state = include_str!("../src/dataframe/state_buffer.rs").split("pub trait LiveState")
        .nth(1).unwrap().split("trait ErasedState").next().unwrap();
    assert!(!live_state.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("fn seed_storage") && line.contains('{')
    }), "a storage activity must choose how to seed its words");

    let values = [11.0, -0.0, f64::from_bits(0x7ff8_0000_0000_1024)];
    let mut frame = frozen(values.to_vec(), vec![0.0; 3]);
    frame.append(&input(vec![9.0])).unwrap();
    assert!(matches!(staged_tape(&mut frame, 3, true), Err(VolasError::Value(_))));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(endpoints(&frame).state_before_last.map(|record| record.words), Some(vec![0.0; 3]));

    for width in [2, 4] {
        assert_eq!(staged_tape(&mut frame, width, false).unwrap(), None);
        assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
        assert_eq!(endpoints(&frame).state_before_last.map(|record| record.words), Some(vec![0.0; 3]));
    }
    assert!(matches!(staged_tape(&mut frame, usize::MAX, false), Err(VolasError::Memory(_))));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(staged_tape(&mut frame, 3, false).unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));

    let held = frame.clone();
    frame.append(&input(vec![10.0])).unwrap();
    assert_eq!(staged_tape(&mut frame, 4, false).unwrap(), None);
    assert!(matches!(staged_tape(&mut frame, 3, true), Err(VolasError::Value(_))));
    assert_eq!(staged_tape(&mut frame, 3, false).unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(bits(&endpoints(&frame).state.unwrap().words), bits(&values));
    assert_eq!(bits(&endpoints(&held).state.unwrap().words), bits(&values));

    let mut frame = frozen(Vec::new(), Vec::new());
    frame.append(&input(vec![9.0])).unwrap();
    assert_eq!(staged_tape(&mut frame, 0, false).unwrap(), Some(Scalar::F64(8.0)));
    assert!(endpoints(&frame).state.unwrap().words.is_empty());
}
