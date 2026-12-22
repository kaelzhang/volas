//! Initial cache installation for a newly requested bound directive column.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::VolasError;

use crate::exec_resume::history;
use crate::exec_resume::plan::AnchorSchedule;
use crate::exec_resume::states;
use crate::live::publish::CacheInstall;
use crate::live::{CheckpointPhase, LiveFrame, ServiceError};
use crate::operands::Frame;
use crate::types::Ast;

use super::{
    bind_endpoints, error_allows_retained_restart, pad_missing_prefix, restart_retained_fallback,
};

/// Prepare a [`CacheInstall`] for a newly requested bound directive column.
pub(crate) fn prepare_install_change(
    live: &LiveFrame,
    directive: &Ast,
    options: IndicatorOptions,
    budget: &MemoryBudget,
) -> std::result::Result<CacheInstall, ServiceError> {
    let bound = crate::live::bind_for_live(live, directive)?.into_owned();
    let reach = crate::lookback::reach(&bound);
    let binding_key = live.source_view().key_for(&bound).map_err(ServiceError::execution)?;
    let origin = live.origin();
    let height = live.height();
    let end = origin
        .checked_add(height)
        .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;

    let lead_rows = if live.window().is_some() {
        live.lead_rows()
    } else {
        0
    };
    let combined = if lead_rows > 0 {
        Some(crate::live::lead_frame_in(live, budget)?)
    } else {
        None
    };
    let eval_origin = if combined.is_some() {
        live.retained_start()
    } else {
        origin
    };
    let frame = match &combined {
        Some(df) => Frame::new(df)
            .with_origin(eval_origin)
            .with_source(Some(live.source_view()))
            .with_options(options),
        None => Frame::live(live).with_options(options),
    };
    let eval_height = end - eval_origin;
    frame.check_computed_positions().map_err(ServiceError::execution)?;
    crate::exec::preflight_directive_output(
        frame.data(),
        bound.node(),
        eval_height,
        "directive output",
        budget,
    )?;
    let schedule = AnchorSchedule::new(&bound);
    let marks = if reach.history.recursive() && eval_height > 0 {
        schedule
            .marks(eval_origin, eval_origin, end.saturating_sub(1), budget)
            .map_err(ServiceError::execution)?
    } else {
        crate::exec_resume::plan::AnchorMarks::empty()
    };

    let captured = match states::capture_directive(
        frame,
        &bound,
        eval_origin..end,
        marks.as_slice(),
        None,
        budget,
    ) {
        Ok(captured) => captured,
        Err(ServiceError::Core(err))
            if error_allows_retained_restart(&err) && live.window().is_some() =>
        {
            let (restart_rel, sub) =
                restart_retained_fallback(live, &bound, reach, options, false, err, budget)?;
            let values = pad_missing_prefix(restart_rel, &sub, budget)?;
            return Ok(CacheInstall {
                values,
                directive: bound,
                reach,
                options,
                binding_key,
                since: origin,
                state: None,
                state_before_last: None,
                anchors: Vec::new(),
            });
        }
        Err(err) => return Err(err.map_missing_input()),
    };

    let values = if lead_rows > 0 {
        crate::exec::slice_operand(&captured.values, lead_rows, lead_rows + height, budget)?
    } else {
        captured.values
    };

    let target_frame = Frame::live(live).with_options(options);
    let (state, state_before_last) = bind_endpoints(
        target_frame,
        &bound,
        eval_origin,
        end,
        height,
        captured.state,
        captured.state_before_last,
        budget,
    )
    .map_err(ServiceError::execution)?;

    let mut anchors = Vec::with_capacity(captured.marks.len());
    for (_, mark_state) in captured.marks {
        anchors.push(
            history::checkpoint_for_state(
                target_frame,
                &bound,
                eval_origin,
                mark_state,
                CheckpointPhase::Closed,
                budget,
            )
            .map_err(ServiceError::execution)?,
        );
    }

    Ok(CacheInstall {
        values,
        directive: bound,
        reach,
        options,
        binding_key,
        since: eval_origin,
        state,
        state_before_last,
        anchors,
    })
}
