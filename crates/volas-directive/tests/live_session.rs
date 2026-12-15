//! Live cache-session advancement, rollback on refusal/panic, and copy-on-write sharing
//! on `LiveFrame::advance_computed`.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use volas_compute::ring::RingLayout;
use volas_core::{Column, DataFrame, MemoryBudget, Result, Scalar, VolasError};
use volas_directive::live::{
    CachePublication, CacheSession, CacheStates, History, LiveFrame, Reach, StateBuffer,
};
use volas_directive::types::Ast;

#[path = "support/session.rs"]
mod session;

fn directive() -> Ast {
    (*volas_directive::parse("x").unwrap()).clone()
}

fn valid_rows(df: &LiveFrame, name: &str) -> usize {
    df.computed_columns()
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap()
        .1
        .valid_rows
}

fn set_computed_states(
    df: &mut LiveFrame,
    name: &str,
    state: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) {
    let end = valid_rows(df, name);
    let from = end.saturating_sub(1);
    let tail = df.frame().column(name).unwrap().slice(from, end).unwrap();
    let key = Arc::from(df.computed_binding_key(name).unwrap());
    let options = df.computed_options(name).unwrap();
    let since = df.computed_since(name).unwrap();
    let source_binding = df
        .checkpoint_binding(key, options, since, df.origin() + end)
        .ok();
    df.publish_computed_in(
        name,
        CachePublication::Rows {
            from,
            tail: &tail,
            continues: false,
            states: CacheStates::Words([state, before]),
            anchors: Vec::new(),
            pending: None,
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
}

fn resume_computed_value(
    df: &mut LiveFrame,
    name: &str,
    step: impl FnOnce(&LiveFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
) -> Result<Option<Scalar>> {
    df.advance_computed_in(name, &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, step).map(drop)
    })
}

/// `x` = 1, 2, 4 and the running total `c` = 1, 3, 7 cached over it. The last bar
/// is replaced with `x` = 5, so `c` is stale at row 2 and resumes from the total 3 at row 1.
fn replaced(column: Column) -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "c".into()],
            vec![Column::f64(vec![1.0, 2.0, 4.0]), column],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    role_fixtures::publish_fixture(&mut df, "c", directive(), reach).unwrap();
    let states = StateBuffer::word_pair_in_budget([Some(vec![7.0]), Some(vec![3.0])], 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let source_binding = df
        .checkpoint_binding("c".into(), Default::default(), 0, 3)
        .unwrap();
    let values = df.frame().column("c").unwrap().clone();
    df.publish_computed_in(
        "c",
        CachePublication::Install {
            values,
            directive: directive(),
            reach,
            states,
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: "c".into(),
            source_binding: Some(source_binding),
        },
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let bar = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![5.0])], None).unwrap();
    df.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    df
}

fn carried(df: &LiveFrame) -> String {
    format!(
        "{:?} {:?}",
        df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        df.frame().column("c").unwrap()
    )
}

type WordStep = fn(&LiveFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>;

fn add(df: &LiveFrame, prior: &[f64], _: usize, next: &mut [f64]) -> Result<Option<Scalar>> {
    next[0] = prior[0] + df.frame().column("x").unwrap().get_f64(2);
    Ok(Some(Scalar::F64(next[0])))
}

/// `close` = 0, 1, 2, 3 and a cached `ema` carrying the frozen words 3 and 2.
fn ema_words() -> LiveFrame {
    let values: Vec<f64> = (0..4).map(f64::from).collect();
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "ema".into()],
            vec![Column::f64(values.clone()), Column::f64(values)],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut df,
        "ema",
        (*volas_directive::parse("close").unwrap()).clone(),
        Reach {
            lookback: 4,
            resume: 0,
            continuation: 4,
            history: History::Recursive,
        })
    .unwrap();
    set_computed_states(&mut df, "ema", Some(vec![3.0]), Some(vec![2.0]));
    df
}

fn carried_words(df: &LiveFrame) -> String {
    let (_, meta) = df
        .computed_columns()
        .into_iter()
        .find(|(n, _)| n == "ema")
        .unwrap();
    let words = |state: &Option<StateBuffer>| {
        state.as_ref().map(|s| {
            s.snapshot(0, &mut MemoryBudget::host_default())
                .unwrap()
                .to_vec()
        })
    };
    format!(
        "{:?} {:?} {} {:?}",
        words(&meta.state),
        words(&meta.state_before_last),
        df.computed_state_binding("ema", false)
            .map_or(0, |binding| binding.covered.end - 1),
        df.frame().column("ema").unwrap().as_f64().unwrap()
    )
}

#[test]
fn a_replaced_row_resumes_in_place_from_the_session_record() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    assert_eq!(
        df.computed_resume_buffer("c").unwrap().words(),
        Some(&[3.0][..])
    );
    assert_eq!(
        resume_computed_value(&mut df, "c", add).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert_eq!(
        df.frame().column("c").unwrap().as_f64().unwrap(),
        &[1.0, 3.0, 8.0]
    );
    let state = df.computed_resume_buffer("c").unwrap();
    assert_eq!(state.words(), Some(&[8.0][..]));
    let continuation = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        continuation.computed[0]
            .state_before_last
            .as_ref()
            .map(|record| record.words.as_slice()),
        Some(&[3.0][..])
    );
    assert_eq!(
        session::endpoint_storage(&df, "c"),
        state.allocated_bytes(),
    );
}

#[test]
fn every_refusal_restores_the_column_and_both_endpoints() {
    let refusals: [WordStep; 2] = [
        |_, _, _, next| {
            next[0] = -1.0;
            Err(VolasError::Value("refused row".into()))
        },
        |_, _, _, next| {
            next[0] = -1.0;
            Ok(None)
        },
    ];
    for step in refusals {
        let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
        let before = carried(&df);
        assert!(resume_computed_value(&mut df, "c", step)
            .unwrap_or(None)
            .is_none());
        assert_eq!(carried(&df), before);
        assert_eq!(
            resume_computed_value(&mut df, "c", add).unwrap(),
            Some(Scalar::F64(8.0))
        );
    }
    // A column whose dtype cannot hold a one-row value declines before publishing.
    let mut df = replaced(Column::str(vec!["a".into(), "b".into(), "c".into()]));
    let before = carried(&df);
    assert_eq!(resume_computed_value(&mut df, "c", add).unwrap(), None);
    assert_eq!(carried(&df), before);
    // A ring session that cannot open is declined without a change.
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    let declined = df
        .advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
            let layout = RingLayout {
                reach: 1,
                slots: 1,
                kernel_words: 1,
            };
            assert_eq!(
                session.step_ring_words(
                    frame,
                    &[layout],
                    1,
                    |_, _| None,
                    |_, _| Ok(()),
                    |_, _| { unreachable!("unopened ring must not step") }
                )?,
                None
            );
            Ok(())
        })
        .unwrap();
    assert_eq!(declined, None);
    assert_eq!(carried(&df), before);
}

#[test]
fn the_one_row_entry_refuses_a_name_that_is_not_a_cached_column() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    for name in ["missing", "x"] {
        let result = resume_computed_value(&mut df, name, add);
        assert!(
            matches!(result, Err(VolasError::ColumnNotFound(ref missing)) if missing == name),
            "{name}: {result:?}"
        );
        assert_eq!(carried(&df), before);
    }
}

#[test]
fn a_session_advances_one_row_and_publishes_only_when_the_closure_succeeds() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let published = df.advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        assert_eq!(session.step_words(frame, add)?, Some(Scalar::F64(8.0)));
        assert_eq!(
            session.step_words(frame, |_, _, _, _| unreachable!(
                "an advanced session declines"
            ))?,
            None
        );
        Ok(())
    });
    assert_eq!(published.unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(
        df.frame().column("c").unwrap().as_f64().unwrap(),
        &[1.0, 3.0, 8.0]
    );

    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    let refused = df.advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |_, _| Err(VolasError::Value("before the step".into())));
    assert!(matches!(refused, Err(VolasError::Value(_))));
    assert_eq!(carried(&df), before);

    let after = df.advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        assert_eq!(session.step_words(frame, add)?, Some(Scalar::F64(8.0)));
        Err(VolasError::Value("after the step".into()))
    });
    assert!(matches!(after, Err(VolasError::Value(_))));
    assert_eq!(carried(&df), before, "an error publishes nothing");
    assert!(df.has_stale_computed());
    assert_eq!(
        resume_computed_value(&mut df, "c", add).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert_eq!(
        df.computed_resume_buffer("c").unwrap().words(),
        Some(&[8.0][..])
    );

    // State words: a closure failing after its step leaves the words and their record.
    let mut df = ema_words();
    let append = |df: &mut LiveFrame| {
        df.append_rows(
            &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap(),
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    };
    append(&mut df);
    let step = |_: &LiveFrame, prior: &[f64], _: usize, next: &mut [f64]| {
        next[0] = prior[0] + 1.0;
        Ok(Some(Scalar::F64(next[0])))
    };
    assert_eq!(
        resume_computed_value(&mut df, "ema", step).unwrap(),
        Some(Scalar::F64(4.0))
    );
    append(&mut df);
    let before = carried_words(&df);
    let after = df.advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        assert_eq!(session.step_words(frame, step)?, Some(Scalar::F64(5.0)));
        Err(VolasError::Value("after the step".into()))
    });
    assert!(matches!(after, Err(VolasError::Value(_))));
    assert_eq!(carried_words(&df), before, "an error publishes nothing");
    assert_eq!(
        resume_computed_value(&mut df, "ema", step).unwrap(),
        Some(Scalar::F64(5.0))
    );
    assert_eq!(
        carried_words(&df),
        "Some([5.0]) Some([4.0]) 5 [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]"
    );
}

#[test]
fn a_panicking_closure_hands_the_session_back_unchanged() {
    for after_step in [false, true] {
        let mut df = ema_words();
        let append = |df: &mut LiveFrame| {
            df.append_rows(
                &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap(),
             &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        };
        append(&mut df);
        let step = |_: &LiveFrame, prior: &[f64], _: usize, next: &mut [f64]| {
            next[0] = prior[0] + 1.0;
            Ok(Some(Scalar::F64(next[0])))
        };
        assert_eq!(
            resume_computed_value(&mut df, "ema", step).unwrap(),
            Some(Scalar::F64(4.0))
        );
        append(&mut df);
        let before = carried_words(&df);
        let ptr_before = df
            .computed_resume_buffer("ema")
            .unwrap()
            .words()
            .unwrap()
            .as_ptr();
        let advance = |frame: &LiveFrame, session: &mut CacheSession<'_>| -> Result<()> {
            if after_step {
                session.step_words(frame, step)?;
            }
            panic!("the closure panics")
        };
        let unwound = catch_unwind(AssertUnwindSafe(|| df.advance_computed_in("ema", &mut volas_core::MemoryBudget::host_default(), advance)));
        assert!(unwound.is_err());
        assert_eq!(carried_words(&df), before, "after_step={after_step}");
        assert_eq!(
            df.computed_resume_buffer("ema")
                .unwrap()
                .words()
                .unwrap()
                .as_ptr(),
            ptr_before,
            "after_step={after_step}: session returned unchanged"
        );
        assert_eq!(
            resume_computed_value(&mut df, "ema", step).unwrap(),
            Some(Scalar::F64(5.0))
        );
    }
}

#[test]
fn a_shared_session_is_copied_and_the_other_frame_keeps_its_own() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let sibling = df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = carried(&sibling);
    assert_eq!(
        resume_computed_value(&mut df, "c", add).unwrap(),
        Some(Scalar::F64(8.0))
    );
    assert_eq!(carried(&sibling), before);
    assert_eq!(
        sibling.computed_resume_buffer("c").unwrap().words(),
        Some(&[3.0][..])
    );
}

#[test]
fn a_word_session_is_copied_only_while_another_owner_holds_it() {
    let words = |state: &Option<StateBuffer>| {
        state.as_ref().map(|state| {
            state
                .snapshot(0, &mut MemoryBudget::host_default())
                .unwrap()
                .to_vec()
        })
    };
    let add_row = |df: &mut LiveFrame| {
        df.append_rows(
            &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap(),
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    };
    for sharing in 0..2 {
        for success in [false, true] {
            let mut df = ema_words();
            add_row(&mut df);
            let step = |_: &LiveFrame, prior: &[f64], _: usize, next: &mut [f64]| {
                next[0] = prior[0] + 1.0;
                Ok(Some(Scalar::F64(next[0])))
            };
            assert_eq!(
                resume_computed_value(&mut df, "ema", step).unwrap(),
                Some(Scalar::F64(4.0))
            );
            let (_, meta) = df
                .computed_columns()
                .into_iter()
                .find(|(n, _)| n == "ema")
                .unwrap();
            let session = meta.state.clone().unwrap();
            assert_eq!(
                session.words(),
                Some(&[4.0][..]),
                "a live word session reads as its words"
            );
            let before = meta.state_before_last.as_ref().unwrap();
            let committed = session.words().unwrap().as_ptr();
            let record = before.words().unwrap().as_ptr();
            let held = (sharing == 1).then(|| session.clone());
            drop(session);
            drop(meta);
            add_row(&mut df);
            let output = resume_computed_value(&mut df, "ema", |_, prior, _, next| {
                assert_eq!(prior, &[4.0]);
                assert!(
                    !std::ptr::eq(next.as_ptr(), record),
                    "the row before is never scratch"
                );
                assert!(
                    !std::ptr::eq(next.as_ptr(), committed),
                    "the original committed row is never scratch"
                );
                assert!(
                    !std::ptr::eq(next.as_ptr(), prior.as_ptr()),
                    "the source is never scratch"
                );
                assert_eq!(
                    std::ptr::eq(prior.as_ptr(), committed),
                    sharing == 0,
                    "an exclusive session has no copy"
                );
                next[0] = 5.0;
                Ok(success.then_some(Scalar::F64(5.0)))
            })
            .unwrap();
            assert_eq!(output, success.then_some(Scalar::F64(5.0)));
            let (_, metadata) = df
                .computed_columns()
                .into_iter()
                .find(|(n, _)| n == "ema")
                .unwrap();
            assert_eq!(
                words(&metadata.state),
                Some(if success { vec![5.0] } else { vec![4.0] })
            );
            assert_eq!(
                words(&metadata.state_before_last),
                Some(if success { vec![4.0] } else { vec![3.0] })
            );
            assert_eq!(
                df.computed_state_binding("ema", false).unwrap().covered.end - 1,
                if success { 5 } else { 4 }
            );
            if let Some(held) = held {
                assert_eq!(words(&Some(held.clone())), Some(vec![4.0]));
                assert_eq!(
                    std::ptr::eq(
                        metadata.state.as_ref().unwrap().words().unwrap().as_ptr(),
                        held.words().unwrap().as_ptr()
                    ),
                    !success
                );
            }
        }
    }
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;
