//! Test shorthands over the one cache publication interface ([`DataFrame::publish_computed`]).

use super::*;
use crate::{MemoryBudget, Scalar};

#[test]
fn exact_narrowing_preserves_the_prefix_and_rebinds_fresh_window_endpoints() {
    let key: Arc<str> = "m:f64".into();
    let narrow_key: Arc<str> = "m:f32".into();
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 1, resume: 1, continuation: 1, history: History::Accumulator };
    let mut frame = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![-0., f64::NAN, 2.5, 3.5])],
        None,
    ).unwrap();
    frame.set_computed_column("m", Column::f64(vec![1., 2., 3., 4.]), Arc::new(()), reach, key.clone(), options).unwrap();
    frame.set_computed_states("m", Some(vec![4.]), Some(vec![3.])).unwrap();
    let prefix = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let obsolete = frame.checkpoint_binding(narrow_key.clone(), options, 0, 4).unwrap();
    frame.keep_computed_anchors("m", vec![
        Checkpoint::with_state(prefix.clone(), vec![2.].try_into().unwrap()).unwrap(),
    ]).unwrap();
    assert!(frame.set_column_preserving_prefix("x", Column::f32(vec![0., f32::NAN, 7.5, 8.5]), 2).is_err());
    frame.set_column_preserving_prefix("x", Column::f32(vec![-0., f32::NAN, 7.5, 8.5]), 2).unwrap();
    assert!(frame.proves_checkpoint(&prefix));
    assert!(!frame.proves_checkpoint(&obsolete));
    assert_eq!(frame.computed["m"].valid_rows, 2);

    let current = frame.checkpoint_binding(narrow_key.clone(), options, 0, 4).unwrap();
    let wrong = frame.checkpoint_binding("unrelated".into(), options, 0, 4).unwrap();
    let validate_key = |df: &DataFrame, _: &Directive, key: &str| {
        if df.column("x")?.dtype() != crate::DType::F32 || key != "m:f32" {
            return Err(VolasError::Value("wrong window key".into()));
        }
        Ok(())
    };
    let tail = Column::f64(vec![7.5, 8.5]);
    let rebind = |source_binding| CachePublication::RebindWindow {
        from: 2, tail: &tail, states: StateBuffer::word_pair([Some(vec![8.5]), Some(vec![7.5])], 0).unwrap(),
        source_binding, validate_key: &validate_key,
    };
    for invalid in [&obsolete, &wrong] {
        assert!(frame.publish_computed("m", rebind(invalid)).is_err());
        assert_eq!(frame.computed_binding_key("m"), Some(key.as_ref()));
        assert_eq!(frame.column("m").unwrap().as_f64().unwrap(), &[1., 2., 3., 4.]);
        assert!(frame.computed_anchors_ref("m").unwrap().nearest(1).is_some());
    }
    frame.publish_computed("m", rebind(&current)).unwrap();
    assert_eq!(frame.computed_binding_key("m"), Some(narrow_key.as_ref()));
    assert_eq!(frame.computed_state_binding("m", false), Some(&current));
    assert_eq!(frame.computed_state_binding("m", true).unwrap().key, narrow_key);
    assert_eq!(frame.column("m").unwrap().as_f64().unwrap(), &[1., 2., 7.5, 8.5]);
    assert_eq!(frame.computed_first_present("m"), Some(0));
    assert!(frame.computed_anchors_ref("m").unwrap().nearest(1).is_none());
    assert!(!frame.has_stale_computed());
}

#[test]
fn raw_widening_preserves_hidden_generations_and_invalidates_at_the_visible_write() {
    let mut frame = raw_warmup_frame();
    let hidden = frame.computed_checkpoint("m").unwrap().binding().clone();
    let prefix = frame.checkpoint_binding(hidden.key.clone(), hidden.options, 0, 5).unwrap();
    let rewritten = frame.checkpoint_binding(hidden.key.clone(), hidden.options, 0, 6).unwrap();
    assert!(frame.set_column_preserving_prefix("x", Column::f64(vec![99., 8.5, 9.5, 10.5]), 1).is_err());
    assert_eq!(frame.column("x").unwrap().as_i64(), Some(&[4, 5, 6, 7][..]));
    frame.set_column_preserving_prefix("x", Column::f64(vec![4., 8.5, 9.5, 10.5]), 1).unwrap();
    assert_eq!(frame.computed["m"].valid_rows, 1);
    assert!(frame.proves_checkpoint(&hidden));
    assert!(frame.proves_checkpoint(&prefix));
    assert!(!frame.proves_checkpoint(&rewritten));
    assert_eq!(frame.computed_checkpoint("m").unwrap().binding(), &hidden);
}

#[test]
fn raw_rebind_validates_both_proofs_and_installs_the_complete_replay() {
    use super::snapshot::tests::continued;

    let mut frame = raw_warmup_frame();
    let previous = frame.computed_checkpoint("m").unwrap().binding().clone();
    let old_anchor = Checkpoint::with_state(previous.clone(), vec![3.].try_into().unwrap()).unwrap();
    frame.keep_computed_anchors("m", vec![old_anchor]).unwrap();
    let old_pending_binding = frame.checkpoint_binding(previous.key.clone(), previous.options, 0, 3).unwrap();
    frame.set_computed_pending("m", Some(Checkpoint::with_raw(
        old_pending_binding, vec![("x".into(), Column::i64(vec![0, 1, 2]))],
    ).unwrap())).unwrap();

    let stale_end = frame.checkpoint_binding("m:f64".into(), previous.options, 0, 8).unwrap();
    frame.set_column("x", Column::f64(vec![4.5, 5.5, 6.5, 7.5])).unwrap();
    let current = frame.checkpoint_binding("m:f64".into(), previous.options, 0, 8).unwrap();
    let replacement = frame.checkpoint_binding(current.key.clone(), current.options, 0, 4).unwrap();
    let other = continued().checkpoint_binding(current.key.clone(), current.options, 0, 4).unwrap();
    let states = [StateWords::try_from(vec![43.]).unwrap(), StateWords::try_from(vec![42.]).unwrap()];
    let key_at = |end| frame.checkpoint_binding(current.key.clone(), current.options, 0, end).unwrap();
    let anchor = Checkpoint::with_state(key_at(5), states[1].clone()).unwrap();
    let pending = Checkpoint::with_state(key_at(6), states[1].clone()).unwrap();
    let before = frame.continuation().unwrap();
    let old_values = frame.column("m").unwrap().clone();
    let validate_schema = |df: &DataFrame, _: &Directive, point: &Checkpoint| {
        assert_eq!(df.column("x")?.dtype(), crate::DType::F64);
        if point.binding().key.as_ref() != "m:f64" {
            return Err(VolasError::Value("wrong schema key".into()));
        }
        Ok(())
    };
    let candidate = |binding, raw| Checkpoint::with_raw(binding, vec![("x".into(), Column::f64(raw))]).unwrap();
    let normalized = vec![0., 1., 2., 3.];
    let wrong_key = |binding: &CheckpointBinding| CheckpointBinding { key: "wrong".into(), ..binding.clone() };
    let rejected_old = wrong_key(&previous);
    let rejected_end = wrong_key(&current);
    let rejected_raw = candidate(wrong_key(&replacement), normalized.clone());
    let publish = |df: &mut DataFrame, old: &CheckpointBinding, boundary, source: &CheckpointBinding, budget: &mut MemoryBudget| {
        df.publish_computed("m", CachePublication::RebindRaw(RawCheckpointRebind {
            previous_boundary: old, boundary, source_binding: source,
            values: Column::f64(vec![31., 37., 41., 43.]),
            states: states.each_ref().map(Some), pending: Some(&pending), anchors: vec![anchor.clone()],
            budget, validate_schema: &validate_schema,
        }))
    };
    for (old, boundary, source, limit) in [
        (&rejected_old, candidate(replacement.clone(), normalized.clone()), &current, None),
        (&previous, candidate(other, normalized.clone()), &current, None),
        (&previous, candidate(replacement.clone(), vec![0., 1., 2., 4.]), &current, None),
        (&previous, candidate(replacement.clone(), normalized.clone()), &stale_end, None),
        (&previous, candidate(replacement.clone(), normalized.clone()), &rejected_end, None),
        (&previous, rejected_raw, &rejected_end, None),
        (&previous, candidate(replacement.clone(), normalized.clone()), &current, Some(0)),
    ] {
        let mut budget = MemoryBudget::with_cap(limit);
        assert!(publish(&mut frame, old, boundary, source, &mut budget).is_err());
        assert_eq!(budget.committed(), 0);
        assert_eq!(frame.continuation().unwrap(), before);
        assert!(frame.column("m").unwrap().equals(&old_values));
        assert!(frame.has_computed_pending("m", 2));
        assert_eq!(frame.computed_anchors_ref("m").unwrap().nearest(4).unwrap().binding().key, previous.key);
    }

    publish(&mut frame, &previous, candidate(replacement.clone(), normalized), &current, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(frame.computed_checkpoint("m").unwrap().binding(), &replacement);
    assert_eq!(frame.column("m").unwrap().as_f64().unwrap(), &[31., 37., 41., 43.]);
    assert_eq!(frame.computed_state_binding("m", false), Some(&current));
    assert_eq!(frame.computed_state_binding("m", true).unwrap().key, current.key);
    assert_eq!(frame.computed_first_present("m"), Some(4));
    assert!(!frame.has_stale_computed());
    assert!(!frame.has_computed_pending("m", 2));
    assert!(frame.has_computed_pending("m", 5));
    assert!(frame.computed_anchors_ref("m").unwrap().nearest(3).is_none());
    assert_eq!(frame.computed_anchors_ref("m").unwrap().nearest(4).unwrap().binding(), anchor.binding());
    assert!(frame.proves_checkpoint(&previous));
    let obsolete = Checkpoint::with_raw(previous, vec![("x".into(), Column::i64(vec![0, 1, 2, 3]))]).unwrap();
    assert!(frame.set_computed_checkpoint("m", Ok(obsolete)).is_err());
}

fn raw_warmup_frame() -> DataFrame {
    use super::snapshot::tests::{admit, continued, directive, reach, rebuilt, with_checkpoint};
    let mut frame = rebuilt(&continued());
    frame.set_column("x", Column::i64(vec![4, 5, 6, 7])).unwrap();
    let mut history = with_checkpoint(3, vec![("x".into(), Column::i64(vec![0, 1, 2, 3]))]);
    history.lead_rows = 0;
    history.lead.clear();
    history.computed[0].first_present = None;
    frame.with_continuation(history, |_| Ok((directive(), reach(2))), admit).unwrap()
}

pub(super) trait Publish {
    /// Publish rows `[from, from + tail.len())` without touching the carried endpoints.
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()>;
    /// Publish one value at `row` without touching the carried endpoints.
    fn update_computed_value(&mut self, name: &str, row: usize, value: f64) -> Result<()>;
    /// Publish a continuation ending on the last row with its endpoint words.
    fn continue_computed(
        &mut self, name: &str, from: usize, tail: &Column, state: Option<Vec<f64>>, before: Option<Vec<f64>>,
    ) -> Result<()>;
    /// Publish both carried endpoint words together with the cursor row.
    fn set_computed_states(&mut self, name: &str, state: Option<Vec<f64>>, before: Option<Vec<f64>>) -> Result<()>;
    /// Advance the column's state words by its next row through the one-row entry.
    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>>;
    /// Advance the column's live session by its next row through the one-row entry.
    fn advance_computed_live<T: LiveState<Item = ()>>(
        &mut self, name: &str, open: impl FnOnce(&StateBuffer) -> Option<T>,
        step: impl FnOnce(&DataFrame, &mut T) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>>;
}

fn one_value(frame: &DataFrame, name: &str, value: f64) -> Result<Column> {
    match frame.column(name)?.dtype() {
        crate::DType::Bool => Column::bool_with(vec![value != 0.0], crate::Validity::from_valid_iter(1, [!value.is_nan()])?),
        _ => Ok(Column::f64(vec![value])),
    }
}

pub(super) fn row_binding(
    frame: &DataFrame, name: &str, from: usize, tail: &Column, continues: bool,
) -> Option<CheckpointBinding> {
    let meta = frame.computed.get(name)?;
    let end = from.checked_add(tail.len()).filter(|end| *end <= frame.height)?;
    if tail.is_empty() {
        return None;
    }
    let since = if !continues && from == 0 { frame.origin } else { meta.since };
    frame.checkpoint_binding(meta.binding_key.clone(), meta.options, since, frame.origin + end).ok()
}

impl Publish for DataFrame {
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()> {
        self.publish_computed(name, CachePublication::Rows {
            from, tail, continues: false, states: CacheStates::Unchanged, anchors: Vec::new(), pending: None,
            source_binding: row_binding(self, name, from, tail, false),
        })
    }

    fn update_computed_value(&mut self, name: &str, row: usize, value: f64) -> Result<()> {
        let tail = one_value(self, name, value)?;
        self.update_computed_tail(name, row, &tail)
    }

    fn continue_computed(
        &mut self, name: &str, from: usize, tail: &Column, state: Option<Vec<f64>>, before: Option<Vec<f64>>,
    ) -> Result<()> {
        self.publish_computed(name, CachePublication::Rows {
            from, tail, continues: true, states: CacheStates::Words([state, before]), anchors: Vec::new(), pending: None,
            source_binding: row_binding(self, name, from, tail, true),
        })
    }

    fn set_computed_states(&mut self, name: &str, state: Option<Vec<f64>>, before: Option<Vec<f64>>) -> Result<()> {
        let end = self.computed.get(name).map_or(0, |meta| meta.valid_rows);
        let from = end.saturating_sub(1);
        let tail = self.column(name)?.slice(from, end)?;
        self.publish_computed(name, CachePublication::Rows {
            from, tail: &tail, continues: false, states: CacheStates::Words([state, before]), anchors: Vec::new(), pending: None,
            source_binding: row_binding(self, name, from, &tail, false),
        })
    }

    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.advance_computed(name, |frame, session| session.step_words(frame, step).map(drop))
    }

    fn advance_computed_live<T: LiveState<Item = ()>>(
        &mut self, name: &str, open: impl FnOnce(&StateBuffer) -> Option<T>,
        step: impl FnOnce(&DataFrame, &mut T) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.advance_computed(name, |frame, session| session.step_live(frame, open, step).map(drop))
    }
}
