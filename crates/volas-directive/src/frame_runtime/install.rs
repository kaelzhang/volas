use volas_core::{Column, MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec_resume::history;
use crate::live::{CachePublication, LiveFrame};
use crate::types::Ast;

use super::{
    can_restart_retained, compute_retained_window_in, error_allows_retained_restart,
    position_error, PreparedCache,
};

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
        let ws = budget.workspace("cache install");
        let (values, state, before, anchors) = match crate::exec_resume::execute_for_live_cache_in(
            crate::operands::Frame::live(input, &ws).with_options(options),
            &bound,
            0,
            budget,
        ) {
            Err(error)
                if error_allows_retained_restart(&error)
                    && can_restart_retained(reach, input.origin(), input.origin(), 0, retained) =>
            {
                let (values, [state, before]) = compute_retained_window_in(
                    input,
                    &bound,
                    0,
                    retained,
                    input.origin(),
                    0,
                    options,
                    budget,
                )?;
                (values, state, before, Vec::new())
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
