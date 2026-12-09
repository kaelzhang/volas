use std::sync::Arc;

use volas_core::dataframe::{CachePublication, StateBuffer};
use volas_core::{Checkpoint, Column, DataFrame, IndicatorOptions, Result, VolasError};

use crate::exec_resume::history;
use crate::types::Ast;

use super::{position_error, PreparedCache};

impl PreparedCache {
    /// Compute the values and history without touching the destination frame. The
    /// whole frame is read, so a first output in rows a window already hides is kept
    /// as the column's warm-up position. A finite window whose inexact input has
    /// expired is computed over the retained rows instead.
    pub fn prepare(
        input: &DataFrame,
        node: &Arc<Ast>,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
    ) -> Result<PreparedCache> {
        let bound = crate::bind::bind_for_execution(input, node)?.into_owned();
        let reach = crate::lookback::reach(&bound);
        let binding_key = history::key_for(input, &bound)?;
        let source_binding = if input.height() == 0 {
            None
        } else {
            Some(input.checkpoint_binding(
                binding_key.clone(), options, input.origin(),
                input.origin().checked_add(input.height()).ok_or_else(position_error)?,
            )?)
        };
        let (values, state, before, anchors) = match crate::exec::execute_for_live_cache(input, &bound, options, 0) {
            Err(VolasError::Overflow(_)) if reach.history == volas_core::History::Window && retained > 0 => {
                retained_cache(input, &bound, retained, options)?
            }
            result => result?,
        };
        Ok(Self {
            name: name.to_owned(), directive: Arc::new(bound), reach, values,
            states: [state, before], anchors, options, origin: input.origin(), binding_key, source_binding,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the values when the caller's existing identity owns this name.
    pub fn into_values(self) -> (String, Column) {
        (self.name, self.values)
    }

    pub fn publish(self, frame: &mut DataFrame) -> Result<String> {
        let Self { name, directive, reach, values, states, anchors, options, origin, binding_key, source_binding } = self;
        if frame.origin() != origin || frame.height() != values.len()
            || history::key_for(frame, &directive)? != binding_key
        {
            return Err(VolasError::Value("directive inputs changed before cache publication".into()));
        }
        frame.publish_computed(&name, CachePublication::Install {
            values, directive, reach, states, anchors, options, binding_key, source_binding,
        })?;
        Ok(name)
    }
}

type CachePass = (Column, Option<StateBuffer>, Option<StateBuffer>, Vec<Checkpoint>);

/// The retained rows of a finite window, computed after its whole input was refused:
/// the rows a window hides keep no value.
#[cold]
#[inline(never)]
fn retained_cache(input: &DataFrame, node: &Ast, retained: usize, options: IndicatorOptions) -> Result<CachePass> {
    let (sliced, resident) = input.slice_data_for_execution(retained, input.height(), None, 0)?;
    let (values, state, before, _) = crate::exec::execute_for_live_cache(&sliced, node, options, resident)?;
    drop(sliced);
    let resident = StateBuffer::resident_bytes([state.as_ref(), before.as_ref()]);
    Ok((values.prepend_missing(retained, resident)?, None, None, Vec::new()))
}
