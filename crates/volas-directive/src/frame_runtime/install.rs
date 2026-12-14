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

    #[doc(hidden)]
    pub fn prepare_in(
        input: &LiveFrame,
        node: &Ast,
        name: &str,
        retained: usize,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedCache> {
        let df = input.frame();
        let bound = crate::live::bind_for_live(input, node)?.into_owned();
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
pub(crate) fn execute_at_in(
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
    let mut scope = budget.scope();
    let prepared = PreparedCache::prepare_in(
        frame,
        &bound,
        name,
        frame.retained_start(),
        options,
        &mut scope,
    )?;
    drop(scope);
    let src_upper = frame.source_allocated_bytes().saturating_add(256);
    let anchor_meta: u128 = prepared
        .anchors
        .iter()
        .map(|cp| cp.allocated_bytes().saturating_add(128))
        .fold(0u128, u128::saturating_add)
        .saturating_add(if prepared.anchors.is_empty() { 0 } else { 256 });
    let upper = frame
        .retained_bytes()
        .saturating_add(prepared.values.allocated_bytes())
        .saturating_add(anchor_meta)
        .saturating_add(src_upper);
    frame.with_atomic_reservation(budget, upper, "live frame", |frame, budget| {
        prepared.publish_in(frame, budget)?;
        Ok(())
    })
}

pub(super) fn retention_observations_needed_impl(
    meta: &crate::live::ComputedMeta,
    _frame: &DataFrame,
) -> Option<usize> {
    if meta.reach.history.recursive() {
        return Some(meta.reach.lead().max(1));
    }
    if !crate::exec_resume::window_context::needs_observation_prefix(
        meta.directive.node(),
        meta.options,
    ) {
        return None;
    }
    let needed = meta.reach.lead();
    (needed > 0).then_some(needed)
}

pub(super) fn column_refresh_upper(frame: &LiveFrame, name: &str, node: &Ast, height: usize) -> u128 {
    let bitmap = (height.div_ceil(64) as u128).saturating_mul(8);
    let old_meta = frame.computed_retained_bytes(name);
    let col_upper = (height as u128)
        .saturating_mul(8)
        .saturating_mul(2)
        .saturating_add(bitmap)
        .saturating_add(old_meta.saturating_mul(2).max(8192));
    if !matches!(node.node(), crate::types::Node::Command(_)) {
        return col_upper;
    }
    let old_bytes = frame.frame().column(name).ok().map_or(0, Column::allocated_bytes);
    col_upper.saturating_sub(old_bytes).saturating_add(bitmap)
}
