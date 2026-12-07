//! Test shorthands over the one cache publication interface.
#![allow(dead_code)]
use volas_core::dataframe::{CachePublication, CacheStates};
use volas_core::{Column, DataFrame, Result};

pub trait Publish {
    /// Publish rows `[from, from + tail.len())` without touching the carried endpoints.
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()>;
    /// Publish one value at `row` without touching the carried endpoints.
    fn update_computed_value(&mut self, name: &str, row: usize, value: f64) -> Result<()>;
    /// Publish a continuation ending on the last row with its endpoint words.
    fn continue_computed(
        &mut self, name: &str, from: usize, tail: &Column, state: Option<Vec<f64>>, before: Option<Vec<f64>>,
    ) -> Result<()>;
    /// Advance the column's state words by its next row and publish the value.
    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>>;
}

impl Publish for DataFrame {
    fn update_computed_tail(&mut self, name: &str, from: usize, tail: &Column) -> Result<()> {
        self.publish_computed(name, CachePublication::Rows {
            from, tail, continues: false, states: CacheStates::Unchanged, anchors: Vec::new(), pending: None,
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
        })
    }

    fn resume_computed_value(
        &mut self, name: &str, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>> {
        let Some(mut session) = self.open_computed_session(name) else { return Ok(None) };
        match session.step_words(self, step) {
            Ok(Some(value)) => self.publish_computed(name, CachePublication::Next { value, session }).map(|()| Some(value)),
            other => {
                self.abort_computed_session(name, session);
                other
            }
        }
    }
}
