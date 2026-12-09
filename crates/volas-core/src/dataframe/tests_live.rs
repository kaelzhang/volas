//! A cached column's live session advances in place by one row and keeps the row
//! before as its own record; every refusal restores the column and both endpoints.

use super::*;
use super::publish::CacheSession;
use super::test_publish::Publish;
use crate::materialization::StateWorkspace;
use crate::Scalar;

/// A running total that remembers its value one row earlier.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Total {
    sum: f64,
    undo: Option<f64>,
}

impl LiveState for Total {
    type Item = ();

    fn snapshot_len(&self) -> usize { 1 }

    fn write_snapshot(&self, _: &[()], output: &mut [f64]) { output[0] = self.sum; }

    fn previous(&self) -> Option<Self> { self.undo.map(|sum| Self { sum, undo: None }) }

    fn storage_len(&self) -> usize { 0 }

    fn seed_storage(&self, _: &[f64], storage: &mut [()]) -> Option<()> {
        storage.is_empty().then_some(())
    }
}

fn session(total: Total) -> StateBuffer {
    let mut slot = None;
    let bytes = StateBuffer::stage_bytes::<Total>(&mut slot, 0).unwrap();
    let mut workspace = StateWorkspace::admit_host("test session", 0, bytes).unwrap();
    StateBuffer::stage_live(&mut slot, 0, &mut workspace, |_| total).unwrap();
    slot.unwrap()
}

/// `x` = 1, 2, 4 and the running total `c` = 1, 3, 7 cached over it. The last bar
/// is replaced, so `c` is stale at row 2 and resumes from the total 3 at row 1.
fn replaced(column: Column) -> DataFrame {
    let mut df = DataFrame::new(vec!["x".into(), "c".into()], vec![Column::f64(vec![1.0, 2.0, 4.0]), column], None).unwrap();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    df.set_computed("c", Arc::new(()), reach).unwrap();
    let state = session(Total { sum: 7.0, undo: Some(3.0) });
    let before = state.previous();
    let source_binding = df.checkpoint_binding("c".into(), Default::default(), 0, 3).unwrap();
    df.publish_computed("c", CachePublication::Install {
        values: df.column("c").unwrap().clone(), directive: Arc::new(()), reach,
        states: [Some(state), before], anchors: Vec::new(), options: Default::default(),
        binding_key: "c".into(), source_binding: Some(source_binding),
    }).unwrap();
    assert_eq!(df.computed_state_bytes("c"), df.computed_resume_buffer("c").unwrap().allocated_bytes());
    let bar = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![5.0])], None).unwrap();
    df.replace_last_row(&bar, 0).unwrap();
    df
}

fn carried(df: &DataFrame) -> String {
    format!("{:?} {:?}", df.continuation().unwrap(), df.column("c").unwrap())
}

type Step = fn(&DataFrame, &mut Total) -> Result<Option<Scalar>>;

fn add(df: &DataFrame, total: &mut Total) -> Result<Option<Scalar>> {
    total.undo = Some(total.sum);
    total.sum += df.column("x").unwrap().get_f64(2);
    Ok(Some(Scalar::F64(total.sum)))
}

#[test]
fn a_replaced_row_resumes_in_place_from_the_session_record() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let opened = df.computed_resume_buffer("c").unwrap().live::<Total>();
    assert_eq!(opened, Some(Total { sum: 3.0, undo: None }));
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(df.column("c").unwrap().as_f64().unwrap(), &[1.0, 3.0, 8.0]);
    let state = df.computed_resume_buffer("c").unwrap();
    assert_eq!(state.live::<Total>(), Some(Total { sum: 8.0, undo: Some(3.0) }));
    let continuation = df.continuation().unwrap();
    assert_eq!(continuation.computed[0].state_before_last.as_ref().map(|record| record.words.as_slice()), Some(&[3.0][..]));
    assert_eq!(df.computed_state_bytes("c"), state.allocated_bytes());
}

#[test]
fn every_refusal_restores_the_column_and_both_endpoints() {
    let refusals: [Step; 2] = [
        |_, total| { total.sum = -1.0; Err(VolasError::Value("refused row".into())) },
        |_, total| { total.sum = -1.0; Ok(None) },
    ];
    for step in refusals {
        let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
        let before = carried(&df);
        assert!(df.advance_computed_live("c", |state| state.live::<Total>(), step).unwrap_or(None).is_none());
        assert_eq!(carried(&df), before);
        assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(Scalar::F64(8.0)));
    }
    // A column whose dtype cannot hold a one-row value declines before the step.
    let mut df = replaced(Column::str(vec!["a".into(), "b".into(), "c".into()]));
    let before = carried(&df);
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), None);
    assert_eq!(carried(&df), before);
    // A session it cannot open is declined without a change.
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    assert_eq!(df.advance_computed_live("c", |_| None::<Total>, add).unwrap(), None);
    assert_eq!(carried(&df), before);
}

/// The one-row entry lends only a cached column: a name that is no column, or a data
/// column, is an error and leaves the frame as it was.
#[test]
fn the_one_row_entry_refuses_a_name_that_is_not_a_cached_column() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    for name in ["missing", "x"] {
        let result = df.advance_computed_live(name, |state| state.live::<Total>(), add);
        assert!(matches!(result, Err(VolasError::ColumnNotFound(ref missing)) if missing == name), "{name}: {result:?}");
        assert_eq!(carried(&df), before);
    }
}

/// A lent session advances by at most one row, and the entry publishes it only when
/// the closure succeeds: a second step declines, and a failure before or after the
/// step hands the session back unchanged, so the next advance resumes in place.
#[test]
fn a_session_advances_one_row_and_publishes_only_when_the_closure_succeeds() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let published = df.advance_computed("c", |frame, session| {
        assert_eq!(session.step_live(frame, |state| state.live::<Total>(), add)?, Some(Scalar::F64(8.0)));
        assert_eq!(session.step_live(frame, |state| state.live::<Total>(), add)?, None);
        assert_eq!(session.step_words(frame, |_, _, _, _| unreachable!("an advanced session declines"))?, None);
        Ok(())
    });
    assert_eq!(published.unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(df.column("c").unwrap().as_f64().unwrap(), &[1.0, 3.0, 8.0]);

    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    let refused = df.advance_computed("c", |_, _| Err(VolasError::Value("before the step".into())));
    assert!(matches!(refused, Err(VolasError::Value(_))));
    assert_eq!(carried(&df), before);

    let after = df.advance_computed("c", |frame, session| {
        assert_eq!(session.step_live(frame, |state| state.live::<Total>(), add)?, Some(Scalar::F64(8.0)));
        Err(VolasError::Value("after the step".into()))
    });
    assert!(matches!(after, Err(VolasError::Value(_))));
    assert_eq!(carried(&df), before, "an error publishes nothing");
    assert!(df.has_stale_computed());
    let identity = df.computed["c"].state.as_ref().unwrap().identity();
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(df.computed["c"].state.as_ref().unwrap().identity(), identity, "the handed-back session advances in place");
    assert_eq!(df.computed_resume_buffer("c").unwrap().live::<Total>(), Some(Total { sum: 8.0, undo: Some(3.0) }));

    // State words: a closure failing after its step leaves the words and their record.
    let mut df = ema_words();
    let append = |df: &mut DataFrame| {
        df.append(&DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap()).unwrap();
    };
    append(&mut df);
    let step = |_: &DataFrame, prior: &[f64], _: usize, next: &mut [f64]| { next[0] = prior[0] + 1.0; Ok(Some(Scalar::F64(next[0]))) };
    assert_eq!(df.resume_computed_value("ema", step).unwrap(), Some(Scalar::F64(4.0)));
    append(&mut df);
    let before = carried_words(&df);
    let after = df.advance_computed("ema", |frame, session| {
        assert_eq!(session.step_words(frame, step)?, Some(Scalar::F64(5.0)));
        Err(VolasError::Value("after the step".into()))
    });
    assert!(matches!(after, Err(VolasError::Value(_))));
    assert_eq!(carried_words(&df), before, "an error publishes nothing");
    assert_eq!(df.resume_computed_value("ema", step).unwrap(), Some(Scalar::F64(5.0)));
    assert_eq!(carried_words(&df), "Some([5.0]) Some([4.0]) 5 [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]");
}

/// A closure that panics, before or after its step, hands the lent session back
/// unchanged: the column keeps its continuation and the next advance resumes in place.
#[test]
fn a_panicking_closure_hands_the_session_back_unchanged() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    for after_step in [false, true] {
        let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
        let before = carried(&df);
        let identity = df.computed["c"].state.as_ref().unwrap().identity();
        // Each closure ends in its panic: no line of it runs after that.
        let advance = |frame: &DataFrame, session: &mut CacheSession<'_>| -> Result<()> {
            if after_step { session.step_live(frame, |state| state.live::<Total>(), add)?; } panic!("the closure panics") };
        let unwound = catch_unwind(AssertUnwindSafe(|| df.advance_computed("c", advance)));
        assert!(unwound.is_err());
        assert_eq!(carried(&df), before, "after_step={after_step}");
        assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(Scalar::F64(8.0)));
        assert_eq!(df.computed["c"].state.as_ref().unwrap().identity(), identity, "after_step={after_step}: the next advance resumes in place");

        let mut df = ema_words();
        let append = |df: &mut DataFrame| {
            df.append(&DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap()).unwrap();
        };
        append(&mut df);
        let step = |_: &DataFrame, prior: &[f64], _: usize, next: &mut [f64]| { next[0] = prior[0] + 1.0; Ok(Some(Scalar::F64(next[0]))) };
        assert_eq!(df.resume_computed_value("ema", step).unwrap(), Some(Scalar::F64(4.0)));
        append(&mut df);
        let before = carried_words(&df);
        let identity = df.computed["ema"].state.as_ref().unwrap().identity();
        let advance = |frame: &DataFrame, session: &mut CacheSession<'_>| -> Result<()> {
            if after_step { session.step_words(frame, step)?; } panic!("the closure panics") };
        let unwound = catch_unwind(AssertUnwindSafe(|| df.advance_computed("ema", advance)));
        assert!(unwound.is_err());
        assert_eq!(carried_words(&df), before, "after_step={after_step}");
        assert_eq!(df.resume_computed_value("ema", step).unwrap(), Some(Scalar::F64(5.0)));
        assert_eq!(df.computed["ema"].state.as_ref().unwrap().identity(), identity, "after_step={after_step}: the next advance resumes in place");
    }
}

/// The carried words of `ema`, their row and the column.
fn carried_words(df: &DataFrame) -> String {
    let meta = &df.computed["ema"];
    let words = |state: &Option<StateBuffer>| {
        state.as_ref().map(|state| state.snapshot(0, &mut crate::MemoryBudget::host_default()).unwrap().to_vec())
    };
    format!("{:?} {:?} {} {:?}", words(&meta.state), words(&meta.state_before_last), df.computed_state_binding("ema", false).map_or(0, |binding| binding.covered.end - 1), df.column("ema").unwrap().as_f64().unwrap())
}

#[test]
fn a_shared_session_is_copied_and_the_other_frame_keeps_its_own() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let sibling = df.clone();
    let before = carried(&sibling);
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(Scalar::F64(8.0)));
    assert_eq!(carried(&sibling), before);
    assert_eq!(sibling.computed_resume_buffer("c").unwrap().live::<Total>(), Some(Total { sum: 3.0, undo: None }));
}

/// `close` = 0, 1, 2, 3 and a cached `ema` carrying the frozen words 3 and 2.
fn ema_words() -> DataFrame {
    let values: Vec<f64> = (0..4).map(f64::from).collect();
    let mut df = DataFrame::new(vec!["close".into(), "ema".into()], vec![Column::f64(values.clone()), Column::f64(values)], None).unwrap();
    df.set_computed("ema", std::sync::Arc::new(()), Reach { lookback: 4, resume: 0, continuation: 4, history: History::Carried }).unwrap();
    df.set_computed_states("ema", Some(vec![3.0]), Some(vec![2.0])).unwrap();
    df
}

/// State words advance in a live word session: the first step copies the frozen words
/// once, and the row before stays the session's own record. A later step copies the
/// session again only when another owner holds it (a test observer counts as one); that
/// owner keeps its own words. A step writes the next row into spare words, never over
/// the row before: one that writes and then declines leaves both endpoints as they were.
#[test]
fn a_word_session_is_copied_only_while_another_owner_holds_it() {
    let words = |state: &Option<StateBuffer>| {
        state.as_ref().map(|state| state.snapshot(0, &mut crate::MemoryBudget::host_default()).unwrap().to_vec())
    };
    let add_row = |df: &mut DataFrame| {
        df.append(&DataFrame::new(vec!["close".into()], vec![Column::f64(vec![5.0])], None).unwrap()).unwrap();
    };
    for sharing in 0..3 {
        for success in [false, true] {
            let mut df = ema_words();
            add_row(&mut df);
            let step = |_: &DataFrame, prior: &[f64], _: usize, next: &mut [f64]| {
                next[0] = prior[0] + 1.0;
                Ok(Some(crate::Scalar::F64(next[0])))
            };
            assert_eq!(df.resume_computed_value("ema", step).unwrap(), Some(Scalar::F64(4.0)));
            let session = df.computed["ema"].state.clone().unwrap();
            assert_eq!(session.words(), Some(&[4.0][..]), "a live word session reads as its words");
            let before = df.computed["ema"].state_before_last.as_ref().unwrap();
            assert!(before.same_allocation(&session));
            let committed = session.words().unwrap().as_ptr();
            let record = before.words().unwrap().as_ptr();
            let held = (sharing == 1).then(|| session.clone());
            let observed = (sharing == 2).then(|| session.is_released());
            drop(session);
            add_row(&mut df);
            let output = df.resume_computed_value("ema", |_, prior, _, next| {
                assert_eq!(prior, &[4.0]);
                assert!(!std::ptr::eq(next.as_ptr(), record), "the row before is never scratch");
                assert!(!std::ptr::eq(next.as_ptr(), committed), "the original committed row is never scratch");
                assert!(!std::ptr::eq(next.as_ptr(), prior.as_ptr()), "the source is never scratch");
                assert_eq!(std::ptr::eq(prior.as_ptr(), committed), sharing == 0, "an exclusive session has no copy");
                next[0] = 5.0;
                Ok(success.then_some(crate::Scalar::F64(5.0)))
            }).unwrap();
            assert_eq!(output, success.then_some(crate::Scalar::F64(5.0)));
            let metadata = df.computed.get("ema").unwrap();
            assert_eq!(words(&metadata.state), Some(if success { vec![5.0] } else { vec![4.0] }));
            assert_eq!(words(&metadata.state_before_last), Some(if success { vec![4.0] } else { vec![3.0] }));
            assert_eq!(df.computed_state_binding("ema", false).unwrap().covered.end - 1, if success { 5 } else { 4 });
            assert!(metadata.state_before_last.as_ref().unwrap().same_allocation(metadata.state.as_ref().unwrap()));
            if let Some(held) = held {
                assert_eq!(words(&Some(held.clone())), Some(vec![4.0]));
                assert_eq!(metadata.state.as_ref().unwrap().same_allocation(&held), !success);
            }
            if let Some(released) = observed {
                assert_eq!(released(), success, "a replaced session is released, a kept one stays");
            }
        }
    }
}
