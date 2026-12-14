use volas_core::{Column, DType, DataFrame, MemoryBudget, Result, VolasError};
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
        if !frame.reservation.is_tracked_by(scope) {
            let resident = frame.retained_bytes().saturating_sub(frame.budget_owned_state_bytes(scope));
            scope.charge_persistent(frame.height(), resident, "cache install source")?;
        }
        PreparedCache::prepare_in(frame, &bound, name, frame.retained_start(), options, scope)
    })?;
    prepared.publish_in(frame, budget)?;
    Ok(())
}

/// Prepare a replacement through the live publication owner. The candidate's
/// measured capacity includes any COW buffers and newly retained checkpoint
/// banks. The frame reservation only covers capacity without a same-ledger credit.
pub(super) fn publish_refresh_in(
    frame: &mut LiveFrame,
    name: &str,
    publication: CachePublication<'_>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    if matches!(&publication, CachePublication::Install { .. } | CachePublication::RebindInstall { .. }) {
        return frame.publish_computed_in(name, publication, budget);
    }
    let (candidate, ()) = frame.stage_mutation_in(budget, |candidate, budget| {
        let mut scope = budget.scope();
        let rows = match &publication {
            CachePublication::Rows { from, tail, .. } | CachePublication::RebindWindow { from, tail, .. } => Some((*from, *tail)),
            _ => None,
        };
        if let Some((from, tail)) = rows.filter(|(_, tail)| !tail.is_empty() && tail.dtype() != DType::Utf8) {
            let pos = candidate.frame.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
            let output = &candidate.frame.columns()[pos];
            if output.dtype() == tail.dtype() {
                let growth = output.scatter_growth_bytes(from, tail.has_missing())?;
                let workspace = scope.workspace("cache tail copy");
                scope.charge_persistent(tail.len(), growth, "cache tail copy")?;
                if growth > 0 && output.dtype() != DType::Datetime {
                    candidate.frame.prepare_column_scatter(
                        pos, from, tail.has_missing(), 0, &workspace, "cache tail copy",
                    )?;
                }
            }
        }
        candidate.publish_computed_in(name, publication, &mut scope)
    })?;
    frame.commit_staged_candidate(candidate, budget)
}
