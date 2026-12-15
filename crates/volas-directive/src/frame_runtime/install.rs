use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec_resume::history;
use crate::live::{CachePublication, LiveFrame};
use crate::operands::Frame;
use crate::types::Ast;

use super::{
    compute_retained_window_in, error_allows_retained_restart, position_error,
    retained_window_is_exact, PreparedCache,
};

impl PreparedCache {
    #[doc(hidden)]
    pub fn prepare_in(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedCache> {
        Self::prepare(input, node, name, retained, options, false, budget)
    }

    pub(crate) fn prepare_declaration_in(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedCache> {
        Self::prepare(input, node, name, input.retained_start(), options, true, budget)
    }

    fn prepare(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
        starts_here: bool,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedCache> {
        let mut scope = budget.scope();
        input.admit_current_in(&mut scope)?;
        scope.mark_transient();
        let budget = &mut *scope;
        let df = input.frame();
        let bound = crate::live::bind_for_live(input, node)?.into_owned();
        let lead = if starts_here { None } else { input.exact_visible_lead(&bound, options, budget)? };
        let since = lead.as_ref().map_or(input.origin(), LiveFrame::origin);
        let reach = crate::lookback::reach(&bound);
        let binding_key = history::key_for(input, &bound)?;
        let source_binding = if df.height() == 0 {
            None
        } else {
            Some(
                input.checkpoint_binding(
                    binding_key.clone(),
                    options,
                    since,
                    input
                        .origin()
                        .checked_add(df.height())
                        .ok_or_else(position_error)?,
                )?,
            )
        };
        let ws = budget.workspace("cache install");
        let (values, state, before, anchors) = if let Some(led) = lead {
            let values = budget.transient(|scope| {
                let resident = led.materialized_lead_bytes(scope)?;
                let values = execute_at_in(&led, led.frame(), 0, &bound, options, resident, scope)?;
                let offset = input.origin() - led.origin();
                let workspace = scope.workspace("cache lead output").with_resident(resident);
                crate::exec::slice_operand(&values, offset, offset + df.height(), &workspace)
            })?;
            let mut output = budget.scope();
            output.charge_persistent(values.len(), values.allocated_bytes(), "cache lead output")?;
            output.commit();
            (values, None, None, Vec::new())
        } else { match crate::exec_resume::execute_for_live_cache_in(
            crate::operands::Frame::live(input, &ws).with_options(options),
            &bound,
            0,
            budget,
        ) {
            Err(error) if error_allows_retained_restart(&error) => {
                let visible_start = if input.window().is_some() {
                    input.logical_range().0.max(retained)
                } else {
                    retained.saturating_add(reach.lookback)
                };
                if !retained_window_is_exact(
                    input,
                    &bound,
                    reach,
                    (0, input.origin()),
                    (retained, visible_start),
                    0,
                    options,
                    budget,
                )? {
                    return Err(error);
                }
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
        }};
        scope.commit();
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

    #[doc(hidden)]
    pub fn publish_in(self, frame: &mut LiveFrame, budget: &mut MemoryBudget) -> Result<String> {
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

/// Execute a bound directive over `data` starting at `live.origin() + offset`.
#[doc(hidden)]
pub fn execute_at_in(
    live: &LiveFrame,
    data: &DataFrame,
    offset: usize,
    node: &Ast,
    options: IndicatorOptions,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<Column> {
    let bound = crate::bind::bind_for_execution(data, node)?;
    let ws = budget.workspace("directive execution");
    crate::exec::execute_frame_in(
        Frame::new(data, &ws)
            .with_origin(live.origin() + offset)
            .with_proof(live)
            .with_options(options),
        &bound,
        resident,
        budget,
    )
}

/// Evaluate and install a directive as a cached column on a [`LiveFrame`].
pub(crate) fn install_computed_live(
    frame: &mut LiveFrame,
    name: &str,
    ast: Ast,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let bound = crate::live::bind_for_live(frame, &ast)?.into_owned();
    frame.check_kept(&bound, name)?;
    frame.check_bound_admission(&bound, name)?;
    if !frame.is_computed(name) {
        if let Some(actual) = crate::live::namespace::data_column_name(frame, name, false) {
            return Err(VolasError::Value(format!(
                "cannot install '{name}': directive identity conflicts with data column '{actual}'"
            )));
        }
    }
    let prepared = budget.transient(|scope| {
        PreparedCache::prepare_in(frame, &bound, name, frame.retained_start(), options, scope)
    })?;
    prepared.publish_in(frame, budget)?;
    Ok(())
}
