//! Python boundary for cached directive refresh.

use std::borrow::Cow;

use pyo3::prelude::*;
use volas_core::DataFrame;
use volas_directive::frame_runtime::{refresh_cached, CacheWindow};

use crate::{pyerr, value_err, PyDataFrame};

impl PyDataFrame {
    /// The frame a NEW directive binds and computes over (`df[d]`, `exec`): the data
    /// columns only, so a name never reads a cached column — whose rows may be a stale
    /// placeholder — and is never resolved differently from a later refresh. Borrowed
    /// when the frame caches nothing.
    pub(crate) fn binding_frame(&self) -> PyResult<Cow<'_, DataFrame>> {
        if !self.inner.has_computed() {
            return Ok(Cow::Borrowed(&self.inner));
        }
        self.frame_without(|n| self.inner.is_computed(n))
    }

    /// This frame without the columns `drop` names (borrowed when it names none).
    fn frame_without(&self, drop: impl Fn(&str) -> bool) -> PyResult<Cow<'_, DataFrame>> {
        if !self.inner.names().iter().any(|n| drop(n)) {
            return Ok(Cow::Borrowed(&self.inner));
        }
        let kept: Vec<String> = self
            .inner
            .names()
            .iter()
            .filter(|n| !drop(n))
            .cloned()
            .collect();
        Ok(Cow::Owned(self.inner.select(&kept).map_err(pyerr)?))
    }

    pub(crate) fn refresh_computed(&mut self, only: Option<&str>) -> PyResult<()> {
        let window = self.window.as_ref().map(|w| CacheWindow {
            retained_start: self.retained_start(),
            visible_start: self.logical_range().0,
            capacity: w.capacity,
        });
        let (published, result) = refresh_cached(&mut self.inner, only, window);
        if published {
            self.record_write();
        }
        result.map_err(value_err)
    }

    #[cfg(test)]
    fn replay_column(
        &mut self,
        name: &str,
        node: &volas_directive::types::Ast,
        range: (usize, usize, usize),
        pending: Option<usize>,
        budget: &mut volas_core::MemoryBudget,
    ) -> PyResult<()> {
        volas_directive::frame_runtime::replay_cached(&mut self.inner, name, node, range, pending, budget)
            .map_err(value_err)
    }
}

#[cfg(test)]
mod replay_publication_tests {
    use pyo3::exceptions::PyMemoryError;
    use volas_core::{CheckpointRef, Column, IndicatorOptions, MemoryBudget, Reach, dataframe::History};

    use super::*;
    use volas_directive::types::Ast;

    const NAME: &str = "ema:3";

    fn cached_frame() -> (PyDataFrame, Ast) {
        let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64((1..=8).map(f64::from).collect())], None).unwrap();
        let parsed = volas_directive::parse(NAME).unwrap();
        let node = PyDataFrame::bind(&frame, &parsed, NAME).unwrap();
        let options = IndicatorOptions::default();
        let (_, state, before, anchors) =
            volas_directive::exec::execute_with_states_and_anchors(&frame, &node, options).unwrap();
        let endpoint = |words: volas_core::dataframe::StateWords| {
            volas_core::dataframe::StateBuffer::try_from(words.to_vec()).unwrap()
        };
        let point = volas_directive::exec::capture(&frame, &node, 3, options).unwrap().unwrap();
        let pending = volas_directive::exec::capture(&frame, &node, 2, options).unwrap().unwrap();
        let binding_key = volas_directive::exec::checkpoint_key(&node, |name| {
            frame.column(name).ok().map(Column::dtype)
        }).unwrap();
        let source_binding = Some(frame.checkpoint_binding(
            binding_key.clone(), options, frame.origin(), frame.origin() + frame.height(),
        ).unwrap());
        frame.publish_computed(NAME, volas_core::dataframe::CachePublication::Install {
            values: Column::f64(vec![-10.0; 8]),
            directive: std::sync::Arc::new(node.clone()),
            reach: volas_directive::lookback::reach(&node),
            states: [state.map(endpoint), before.map(endpoint)],
            anchors,
            options,
            binding_key,
            source_binding,
        }).unwrap();
        frame.set_computed_checkpoint(NAME, Ok(point)).unwrap();
        frame.set_computed_pending(NAME, Some(pending)).unwrap();
        (PyDataFrame::plain(frame).unwrap(), node)
    }

    #[test]
    fn a_declined_replay_publication_is_a_python_memory_error() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let (mut frame, node) = cached_frame();
            let before = frame.inner.continuation().unwrap();
            let values = frame.inner.column(NAME).unwrap().clone();
            let mut budget = MemoryBudget::with_cap(Some(0));
            let error = frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget).unwrap_err();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert_eq!(budget.committed(), 0);
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert_eq!(*frame.inner.column(NAME).unwrap(), values);
            assert!(frame.inner.has_computed_pending(NAME, 1));
            assert!(!frame.inner.has_computed_pending(NAME, 4));
        });
    }

    #[test]
    fn replay_header_failure_rolls_back_the_terminal_pair_tail_and_pending_point() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let (mut frame, node) = cached_frame();
            let before = frame.inner.continuation().unwrap();
            let values = frame.inner.column(NAME).unwrap().clone();
            let mut budget = MemoryBudget::host_default();
            let (result, fired) = crate::entry_budget::refuse_next_layout(CheckpointRef::HEADER_BYTES, align_of::<usize>(), || {
                frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget)
            });
            assert!(fired);
            assert!(result.unwrap_err().is_instance_of::<PyMemoryError>(py));
            assert_eq!(budget.committed(), 0);
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert_eq!(*frame.inner.column(NAME).unwrap(), values);
            assert!(frame.inner.has_computed_pending(NAME, 1));
            assert!(!frame.inner.has_computed_pending(NAME, 4));

            frame.replay_column(NAME, &node, (3, 8, 0), Some(4), &mut budget).unwrap();
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[-10., -10., -10., 3., 4., 5., 6., 7.]);
            assert!(frame.inner.has_computed_pending(NAME, 4));
            assert!(!frame.inner.has_computed_pending(NAME, 2));
            assert_eq!(frame.inner.continuation().unwrap(), before);
        });
    }

    #[test]
    fn a_declined_replay_cannot_publish_anchors_from_its_lead() {
        use volas_core::dataframe::{ComputedContinuation, Continuation};

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let mut inner = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 8])], None).unwrap();
            let node = PyDataFrame::bind(&inner, &volas_directive::parse(NAME).unwrap(), NAME).unwrap();
            inner.set_column(NAME, Column::f64(vec![-10.0; 8])).unwrap();
            let source = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 608])], None).unwrap();
            let source_history = source.continuation().unwrap().source_history;
            let binding_key = volas_directive::exec::checkpoint_key(&node, |name| {
                source.column(name).ok().map(Column::dtype)
            }).unwrap();
            let continuation = Continuation {
                origin: 600, stale_by_write: true, lead_rows: 600,
                source_history,
                lead: vec![("close".into(), Column::f64(vec![1.0; 600]))],
                computed: vec![ComputedContinuation {
                    name: NAME.into(), options: IndicatorOptions::default(), binding_key, valid_rows: 0, since: 0, first_present: None,
                    state: None, state_before_last: None, checkpoint: None, lost: None,
                }],
            };
            let bind = |_: &str| -> volas_core::Result<(volas_core::Directive, Reach)> {
                Ok((std::sync::Arc::new(node.clone()), Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried }))
            };
            let inner = inner.with_continuation(continuation, bind, |_, _| true).unwrap();
            let mut frame = PyDataFrame::plain(inner).unwrap();
            let before = frame.inner.continuation().unwrap();
            let mut budget = MemoryBudget::with_cap(Some(0));
            let error = frame.replay_column(NAME, &node, (0, 8, 0), Some(603), &mut budget).unwrap_err();
            assert!(error.is_instance_of::<PyMemoryError>(py));
            assert!(error.to_string().contains("checkpoint replay publication"));
            assert_eq!(frame.inner.continuation().unwrap(), before);
            assert!(frame.inner.computed_anchors_ref(NAME).unwrap().nearest(599).is_none());
            assert!(!frame.inner.has_computed_pending(NAME, 603));
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[-10.0; 8]);

            frame.replay_column(NAME, &node, (0, 8, 0), Some(603), &mut MemoryBudget::host_default()).unwrap();
            assert_eq!(frame.inner.column(NAME).unwrap().as_f64().unwrap(), &[1.0; 8]);
            assert_eq!(frame.inner.computed_anchors_ref(NAME).unwrap().nearest(599).unwrap().at, 511);
            assert!(frame.inner.has_computed_pending(NAME, 603));
        });
    }
}
