use volas_core::{Column, IndicatorOptions, MemoryBudget, Result, SliceMode, VolasError};

use crate::exec_resume::history;
use crate::live::{CachePublication, Checkpoint, History, LiveFrame, StateBuffer};
use crate::types::Ast;

use super::{position_error, PreparedCache};

impl PreparedCache {
    pub fn prepare(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
    ) -> Result<PreparedCache> {
        Self::prepare_in(
            input,
            node,
            name,
            retained,
            options,
            &mut MemoryBudget::host_default(),
        )
    }

    pub(crate) fn prepare_in(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedCache> {
        let df = input.frame();
        let bound = crate::bind::bind_for_live(input, node)?.into_owned();
        let reach = crate::lookback::reach(&bound);
        let binding_key = history::key_for(input, &bound)?;
        let source_binding = if df.height() == 0 {
            None
        } else {
            Some(
                input.checkpoint_binding(
                    binding_key.clone(),
                    options,
                    input.origin(),
                    input
                        .origin()
                        .checked_add(df.height())
                        .ok_or_else(position_error)?,
                )?,
            )
        };
        let (values, state, before, anchors) = match crate::exec_resume::execute_for_live_cache_in(
            crate::operands::Frame::from(input).with_options(options),
            &bound,
            0,
            budget,
        ) {
            Err(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))
                if matches!(reach.history, History::Window | History::Accumulating) && retained > 0 =>
            {
                retained_cache_in(input, &bound, retained, options, budget)?
            }
            result => result?,
        };
        Ok(Self {
            name: name.to_owned(),
            directive: bound,
            reach,
            values,
            states: [state, before],
            anchors,
            options,
            origin: input.origin(),
            binding_key,
            source_binding,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn into_values(self) -> (String, Column) {
        (self.name, self.values)
    }

    pub fn publish(self, frame: &mut LiveFrame) -> Result<String> {
        self.publish_in(frame, &mut MemoryBudget::host_default())
    }

    pub(crate) fn publish_in(self, frame: &mut LiveFrame, budget: &mut MemoryBudget) -> Result<String> {
        let Self {
            name,
            directive,
            reach,
            values,
            states,
            anchors,
            options,
            origin,
            binding_key,
            source_binding,
        } = self;
        if frame.origin() != origin
            || frame.frame().height() != values.len()
            || history::key_for(frame, &directive)? != binding_key
        {
            return Err(VolasError::Value(
                "directive inputs changed before cache publication".into(),
            ));
        }
        frame.publish_computed_in(
            &name,
            CachePublication::Install {
                values,
                directive,
                reach,
                states,
                anchors,
                options,
                binding_key,
                source_binding,
            },
            budget,
        )?;
        Ok(name)
    }
}

type CachePass = (
    Column,
    Option<StateBuffer>,
    Option<StateBuffer>,
    Vec<Checkpoint>,
);

/// The retained rows of a finite window, computed after its whole input was refused:
/// the rows a window hides keep no value.
#[cold]
#[inline(never)]
pub(super) fn retained_cache_in(
    input: &LiveFrame,
    node: &Ast,
    retained: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<CachePass> {
    let df = input.frame();
    let mut scope = budget.scope();
    let sliced =
        df.slice_rows_in_budget(retained, df.height(), SliceMode::ReadOnly, &mut scope)?;
    let origin = input
        .origin()
        .checked_add(retained)
        .ok_or_else(position_error)?;
    let (values, state, before, _) = crate::exec_resume::execute_for_live_cache_in(
        crate::operands::Frame::from(&sliced)
            .with_origin(origin)
            .with_proof(input)
            .with_options(options),
        node,
        0,
        &mut scope,
    )?;
    drop((sliced, state, before));
    let out = values.prepend_missing_in_budget(retained, 0, &mut scope)?;
    let out_bytes = out.storage_bytes();
    scope.commit_net(out.len(), out_bytes, "retained cache column")?;
    Ok((out, None, None, Vec::new()))
}
