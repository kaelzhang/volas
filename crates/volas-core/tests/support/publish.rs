//! Test shorthands over the one cache publication interface.
#![allow(dead_code)]
use volas_core::dataframe::{CachePublication, CacheStates};
use volas_core::{CheckpointBinding, Column, DataFrame, Result, Scalar};

pub trait Publish {
    /// Publish rows `[from, from + tail.len())` without touching the carried endpoints.
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()>;
    /// Publish one value at `row` without touching the carried endpoints.
    fn update_computed_value(&mut self, name: &str, row: usize, value: f64) -> Result<()>;
    /// Publish a continuation ending on the last row with its endpoint words.
    fn continue_computed(
        &mut self, name: &str, from: usize, tail: &Column, state: Option<Vec<f64>>, before: Option<Vec<f64>>,
    ) -> Result<()>;
    /// Publish both carried endpoint words at the column's cursor, writing the cursor row.
    fn set_computed_states(&mut self, name: &str, state: Option<Vec<f64>>, before: Option<Vec<f64>>) -> Result<()>;
    /// Advance the column's state words by its next row through the one-row entry.
    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>>;
}

fn row_binding(frame: &DataFrame, name: &str, from: usize, tail: &Column, continues: bool) -> Option<CheckpointBinding> {
    let options = frame.computed_options(name)?;
    let end = from.checked_add(tail.len()).filter(|end| *end <= frame.height())?;
    if tail.is_empty() {
        return None;
    }
    let since = if !continues && from == 0 { frame.origin() } else {
        frame.computed_since(name)?
    };
    frame.checkpoint_binding(name.into(), options, since, frame.origin() + end).ok()
}

impl Publish for DataFrame {
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()> {
        self.publish_computed(name, CachePublication::Rows {
            from, tail, continues: false, states: CacheStates::Unchanged, anchors: Vec::new(), pending: None,
            source_binding: row_binding(self, name, from, tail, false),
        })
    }

    fn update_computed_value(&mut self, name: &str, row: usize, value: f64) -> Result<()> {
        let tail = match self.column(name).map(Column::dtype) {
            Ok(volas_core::DType::Bool) => {
                Column::bool_with(vec![value != 0.0], volas_core::Validity::from_valid_iter(1, [!value.is_nan()])?)?
            }
            _ => Column::f64(vec![value]),
        };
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
        // A fresh column is valid through its last row; reading its cursor clones nothing.
        let end = self.shared_stale_computed_columns(Some(name)).next().map_or(self.height(), |stale| stale.valid_rows);
        let from = end.saturating_sub(1);
        let tail = self.column(name)?.slice(from, end)?;
        self.publish_computed(name, CachePublication::Rows {
            from, tail: &tail, continues: false, states: CacheStates::Words([state, before]), anchors: Vec::new(), pending: None,
            source_binding: row_binding(self, name, from, &tail, false),
        })
    }

    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>> {
        let value = self.advance_computed_in(name, &volas_core::MemoryBudget::host_default().workspace("cache step fixture"), |frame, session| {
            session.step_words(frame, |frame, words, origin, next| Ok(step(frame, words, origin, next).map(Scalar::F64))).map(drop)
        })?;
        Ok(value.map(|value| match value {
            Scalar::F64(value) => value,
            _ => panic!("expected a float test result"),
        }))
    }
}
