//! Compute-backed cache installation and refresh preparation for [`LiveFrame`].

use std::sync::Arc;

use volas_compute::resume::IndicatorStep;
use volas_compute::IndicatorOptions;
use volas_core::{Column, MemoryBudget, Result, Scalar, VolasError};

use crate::exec::ExecResult;
use crate::exec_resume::history;
use crate::exec_resume::plan::AnchorSchedule;
use crate::exec_resume::states;
use crate::live::coords::AbsRow;
use crate::live::publish::{CacheAdvance, CacheChange, CacheInstall, CacheRebind};
use crate::live::state_buffer::CarriedState;
use crate::live::{CheckpointBinding, CheckpointPhase, LiveFrame, ServiceError};
use crate::operands::Frame;
use crate::replay::ReplayHistory;
use crate::types::Ast;

/// Whether an error during compaction/warmup allows recording a cold restart error
/// rather than aborting the mutation.
pub(crate) fn error_allows_retained_restart(error: &VolasError) -> bool {
    !matches!(error, VolasError::Memory(_) | VolasError::Overflow(_))
}

/// Prepare a [`CacheInstall`] for a newly requested bound directive column.
pub(crate) fn prepare_install_change(
    live: &LiveFrame,
    directive: &Ast,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> std::result::Result<CacheInstall, ServiceError> {
    let bound = crate::live::bind_for_live(live, directive)?.into_owned();
    let reach = crate::lookback::reach(&bound);
    let binding_key = live.source_view().key_for(&bound).map_err(ServiceError::execution)?;
    let origin = live.origin();
    let height = live.height();
    let end = origin
        .checked_add(height)
        .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;

    let mut scope = budget.scope();
    let lead_rows = if live.window().is_some() {
        live.lead_rows()
    } else {
        0
    };
    let combined = if lead_rows > 0 {
        Some(crate::live::lead_frame_in(live, &mut scope)?)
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
    crate::exec::preflight_directive_output(frame.data(), bound.node(), eval_height, &mut scope)?;
    let schedule = AnchorSchedule::new(&bound);
    let marks = if reach.history.recursive() && eval_height > 0 {
        schedule
            .marks_in_budget(eval_origin, eval_origin, end.saturating_sub(1), &mut scope)
            .map_err(ServiceError::execution)?
    } else {
        Vec::new()
    };

    let captured = match states::capture_directive(frame, &bound, eval_origin..end, &marks, None, &mut scope) {
        Ok(captured) => captured,
        Err(ServiceError::Core(err))
            if error_allows_retained_restart(&err)
                && !reach.history.recursive()
                && live.window().is_some() =>
        {
            let restart_rel = live
                .visible_view()
                .phys_start()
                .as_usize()
                .saturating_sub(reach.lookback);
            if restart_rel == 0 || restart_rel >= height {
                return Err(ServiceError::execution(err));
            }
            let sliced = live.frame().slice_rows_in_budget(
                restart_rel,
                height,
                volas_core::SliceMode::ReadOnly,
                &mut scope,
            )?;
            let restart_origin = origin + restart_rel;
            let restart_frame = Frame::new(&sliced)
                .with_origin(restart_origin)
                .with_source(Some(live.source_view()))
                .with_options(options);
            let sub = states::capture_directive(
                restart_frame,
                &bound,
                restart_origin..end,
                &[],
                None,
                &mut scope,
            )
            .map_err(ServiceError::map_missing_input)?;
            let values = volas_core::Column::join_segments_in(
                &[
                    volas_core::column::ColumnSegment::Missing(restart_rel),
                    volas_core::column::ColumnSegment::Slice(&sub.values, 0..sub.values.len()),
                ],
                &mut scope,
            )?;
            scope.commit();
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
        crate::exec::slice_operand(&captured.values, lead_rows, lead_rows + height, &mut scope)?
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
            )
            .map_err(ServiceError::execution)?,
        );
    }
    scope.commit();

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

struct RefreshContext<'a> {
    live: &'a LiveFrame,
    name: &'a str,
    meta: &'a crate::live::ComputedMeta,
    origin: usize,
    height: usize,
    end: usize,
    current_key: Arc<str>,
    needs_rebind: bool,
}

fn eligible_endpoint<'a>(ctx: &'a RefreshContext<'a>) -> Option<(&'a Arc<CarriedState>, usize)> {
    if ctx.needs_rebind
        || ctx.meta.lost.is_some()
        || !states::can_carry(&ctx.meta.directive, ctx.meta.options)
        || ctx.meta.valid_rows == 0
    {
        return None;
    }
    let (Some(endpoint), Some(ep_binding)) = (&ctx.meta.state, &ctx.meta.state_binding) else {
        return None;
    };
    let resume_abs = ctx.origin + ctx.meta.valid_rows;
    (ep_binding.covered.end == resume_abs
        && endpoint.next_row() == resume_abs
        && ctx.live.source_view().proves_binding(ep_binding))
    .then_some((endpoint, resume_abs))
}

fn try_single_row_step(
    ctx: &RefreshContext<'_>,
    scope: &mut volas_core::materialization::BudgetScope<'_>,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some((endpoint, resume_abs)) = eligible_endpoint(ctx) else {
        return Ok(None);
    };
    if ctx.height - ctx.meta.valid_rows != 1 {
        return Ok(None);
    }
    let options = ctx.meta.options;
    let step_combined = if ctx.live.lead_rows() > 0 && ctx.meta.reach.lead() > 1 {
        Some(crate::live::lead_frame_in(ctx.live, scope)?)
    } else {
        None
    };
    let frame = match &step_combined {
        Some(df) => Frame::new(df)
            .with_origin(ctx.live.retained_start())
            .with_source(Some(ctx.live.source_view()))
            .with_options(options),
        None => Frame::live(ctx.live).with_options(options),
    };
    let workspace = scope.workspace("live step fork");
    let mut next_state = endpoint.fork(&workspace)?;
    match states::step_directive(frame, &ctx.meta.directive, &mut next_state, resume_abs, scope)
        .map_err(ServiceError::map_missing_input)?
    {
        IndicatorStep::Value(scalar) => {
            let tail = crate::exec_resume::scalar_to_unit_column(scalar, scope)?;
            let (state, state_before_last) = bind_endpoints(
                frame,
                &ctx.meta.directive,
                ctx.meta.since,
                ctx.end,
                ctx.height,
                Some(next_state),
                Some(endpoint.fork(&workspace)?),
            )
            .map_err(ServiceError::execution)?;
            let schedule = AnchorSchedule::new(&ctx.meta.directive);
            let mut anchors = Vec::new();
            if ctx.meta.reach.history.recursive() && schedule.contains(ctx.meta.since, resume_abs) {
                let anchor_state = endpoint.fork(&workspace)?;
                anchors.push(
                    history::checkpoint_for_state(
                        frame,
                        &ctx.meta.directive,
                        ctx.meta.since,
                        anchor_state,
                        CheckpointPhase::Closed,
                    )
                    .map_err(ServiceError::execution)?,
                );
            }
            Ok(Some(CacheChange::Advance(CacheAdvance {
                from: ctx.meta.valid_rows,
                tail,
                binding_key: Arc::clone(&ctx.current_key),
                since: ctx.meta.since,
                state,
                state_before_last,
                anchors,
                pending: None,
                replace_anchors: false,
            })))
        }
        IndicatorStep::ReplayRequired => Ok(None),
    }
}

fn try_multi_row_continue(
    ctx: &RefreshContext<'_>,
    scope: &mut volas_core::materialization::BudgetScope<'_>,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some((endpoint, resume_abs)) = eligible_endpoint(ctx) else {
        return Ok(None);
    };
    let stale_rows = ctx.height - ctx.meta.valid_rows;
    let options = ctx.meta.options;
    let step_combined = if ctx.live.lead_rows() > 0 && ctx.meta.reach.lead() > 1 {
        Some(crate::live::lead_frame_in(ctx.live, scope)?)
    } else {
        None
    };
    let frame = match &step_combined {
        Some(df) => Frame::new(df)
            .with_origin(ctx.live.retained_start())
            .with_source(Some(ctx.live.source_view()))
            .with_options(options),
        None => Frame::live(ctx.live).with_options(options),
    };
    frame.check_computed_positions().map_err(ServiceError::execution)?;
    crate::exec::preflight_directive_output(frame.data(), ctx.meta.directive.node(), stale_rows, scope)?;
    let schedule = AnchorSchedule::new(&ctx.meta.directive);
    let marks = if ctx.meta.reach.history.recursive() {
        schedule
            .marks_in_budget(ctx.meta.since, resume_abs, ctx.end.saturating_sub(1), scope)
            .map_err(ServiceError::execution)?
    } else {
        Vec::new()
    };
    let captured = states::capture_directive(
        frame,
        &ctx.meta.directive,
        resume_abs..ctx.end,
        &marks,
        Some(endpoint),
        scope,
    )
    .map_err(ServiceError::map_missing_input)?;
    let before = if stale_rows == 1 {
        let workspace = scope.workspace("penultimate endpoint");
        Some(endpoint.fork(&workspace)?)
    } else {
        captured.state_before_last
    };
    let (state, state_before_last) = bind_endpoints(
        frame,
        &ctx.meta.directive,
        ctx.meta.since,
        ctx.end,
        ctx.height,
        captured.state,
        before,
    )
    .map_err(ServiceError::execution)?;
    let mut anchors = Vec::with_capacity(captured.marks.len());
    for (_, mark_state) in captured.marks {
        anchors.push(
            history::checkpoint_for_state(
                frame,
                &ctx.meta.directive,
                ctx.meta.since,
                mark_state,
                CheckpointPhase::Closed,
            )
            .map_err(ServiceError::execution)?,
        );
    }
    Ok(Some(CacheChange::Advance(CacheAdvance {
        from: ctx.meta.valid_rows,
        tail: captured.values,
        binding_key: Arc::clone(&ctx.current_key),
        since: ctx.meta.since,
        state,
        state_before_last,
        anchors,
        pending: None,
        replace_anchors: false,
    })))
}

fn replay_from_raw_checkpoint(
    ctx: &RefreshContext<'_>,
    rows_df: &volas_core::DataFrame,
    rows_origin: usize,
    cp: &crate::live::Checkpoint,
    scope: &mut volas_core::materialization::BudgetScope<'_>,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let cp_end = cp.binding().covered.end;
    if cp_end < rows_origin || cp_end > ctx.end {
        return Ok(None);
    }
    let raw_len = cp
        .raw
        .first()
        .map_or_else(|| cp.binding().covered.len(), |(_, col)| col.len());
    let tail_rel = cp_end - rows_origin;
    let tail_len = ctx.end - cp_end;
    let total_len = raw_len + tail_len;
    let mut replay_bytes = 0u128;
    for (cname, raw_col) in cp.raw.iter() {
        let tail_col = rows_df.column(cname)?;
        let bytes = crate::live::join_segments_exact_bytes(&[
            volas_core::column::ColumnSegment::Slice(raw_col, 0..raw_len),
            volas_core::column::ColumnSegment::Slice(tail_col, tail_rel..tail_rel + tail_len),
        ])?;
        replay_bytes = replay_bytes.saturating_add(bytes);
    }
    let workspace = scope.workspace("raw checkpoint replay frame");
    let mut batch = workspace.admit_batch(total_len, replay_bytes)?;
    let mut col_names = workspace.vec::<String>(cp.raw.len())?;
    let mut col_data = workspace.vec::<Column>(cp.raw.len())?;
    for (cname, raw_col) in cp.raw.iter() {
        let tail_col = rows_df.column(cname)?;
        let joined = crate::live::join_segments_batch(
            &[
                volas_core::column::ColumnSegment::Slice(raw_col, 0..raw_len),
                volas_core::column::ColumnSegment::Slice(tail_col, tail_rel..tail_rel + tail_len),
            ],
            &mut batch,
            &workspace,
        )?;
        col_names.try_push(cname.clone(), &workspace)?;
        col_data.try_push(joined, &workspace)?;
    }
    drop(batch);
    let index = volas_core::Index::new_in_budget(
        None,
        volas_core::IndexKind::Range { start: 0, len: total_len },
        scope,
    )?;
    let replay_df = volas_core::DataFrame::from_admitted_parts(col_names, col_data, index, scope)?;
    let replay_frame = Frame::new(&replay_df)
        .with_origin(cp_end.saturating_sub(raw_len))
        .with_source(Some(ctx.live.source_view()))
        .with_options(ctx.meta.options);
    let evaluated = crate::exec::execute_frame_in(replay_frame, &ctx.meta.directive, scope)
        .map_err(ServiceError::map_missing_input)?;
    let (from, tail) = if cp_end <= ctx.origin {
        let skip = raw_len + (ctx.origin - cp_end);
        (0, crate::exec::slice_operand(&evaluated, skip, skip + ctx.height, scope)?)
    } else {
        (
            cp_end - ctx.origin,
            crate::exec::slice_operand(&evaluated, raw_len, raw_len + tail_len, scope)?,
        )
    };
    let change = if ctx.needs_rebind {
        let full_values = if from == 0 && tail.len() == ctx.height {
            tail
        } else {
            let existing = ctx.live.frame().column(ctx.name)?;
            volas_core::Column::join_segments_in(
                &[
                    volas_core::column::ColumnSegment::Slice(existing, 0..from),
                    volas_core::column::ColumnSegment::Slice(&tail, 0..tail.len()),
                ],
                scope,
            )?
        };
        CacheChange::Rebind(CacheRebind {
            previous_binding_key: Arc::clone(&ctx.meta.binding_key),
            new_binding_key: Arc::clone(&ctx.current_key),
            values: full_values,
            since: ctx.meta.since,
            state: None,
            state_before_last: None,
            anchors: Vec::new(),
            checkpoint: ctx.meta.checkpoint.clone(),
            pending: None,
        })
    } else {
        CacheChange::Advance(CacheAdvance {
            from,
            tail,
            binding_key: Arc::clone(&ctx.current_key),
            since: ctx.meta.since,
            state: None,
            state_before_last: None,
            anchors: Vec::new(),
            pending: None,
            replace_anchors: false,
        })
    };
    Ok(Some(change))
}

fn replay_from_state_or_restart(
    ctx: &RefreshContext<'_>,
    rows_frame: Frame<'_>,
    nearest: Option<&crate::live::Checkpoint>,
    scope: &mut volas_core::materialization::BudgetScope<'_>,
) -> std::result::Result<CacheChange, ServiceError> {
    let rows_origin = rows_frame.origin();
    let (capture_start, initial_state, new_since) = match nearest {
        Some(cp) if cp.state.is_some() => (
            cp.binding().covered.end,
            cp.state.as_deref(),
            ctx.meta.since,
        ),
        _ if ctx.meta.since >= rows_origin => (ctx.meta.since, None, ctx.meta.since),
        _ => (rows_origin, None, ctx.meta.since),
    };

    rows_frame.check_computed_positions().map_err(ServiceError::execution)?;
    let capture_rows = ctx.end.saturating_sub(capture_start);
    crate::exec::preflight_directive_output(
        rows_frame.data(),
        ctx.meta.directive.node(),
        capture_rows,
        scope,
    )?;
    let schedule = AnchorSchedule::new(&ctx.meta.directive);
    let marks = if ctx.meta.reach.history.recursive() && ctx.end > capture_start {
        schedule
            .marks_in_budget(new_since, capture_start, ctx.end.saturating_sub(1), scope)
            .map_err(ServiceError::execution)?
    } else {
        Vec::new()
    };

    let captured = match states::capture_directive(
        rows_frame,
        &ctx.meta.directive,
        capture_start..ctx.end,
        &marks,
        initial_state,
        scope,
    ) {
        Ok(captured) => captured,
        Err(ServiceError::Core(err))
            if error_allows_retained_restart(&err)
                && !ctx.meta.reach.history.recursive()
                && ctx.live.window().is_some() =>
        {
            let restart_rel = ctx
                .live
                .visible_view()
                .phys_start()
                .as_usize()
                .saturating_sub(ctx.meta.reach.lookback);
            if restart_rel == 0 || restart_rel >= ctx.height {
                return Err(ServiceError::execution(err));
            }
            let sliced = ctx.live.frame().slice_rows_in_budget(
                restart_rel,
                ctx.height,
                volas_core::SliceMode::ReadOnly,
                scope,
            )?;
            let restart_origin = ctx.origin + restart_rel;
            let restart_frame = Frame::new(&sliced)
                .with_origin(restart_origin)
                .with_source(Some(ctx.live.source_view()))
                .with_options(ctx.meta.options);
            let sub = states::capture_directive(
                restart_frame,
                &ctx.meta.directive,
                restart_origin..ctx.end,
                &[],
                None,
                scope,
            )
            .map_err(ServiceError::map_missing_input)?;
            let values = volas_core::Column::join_segments_in(
                &[
                    volas_core::column::ColumnSegment::Missing(restart_rel),
                    volas_core::column::ColumnSegment::Slice(&sub.values, 0..sub.values.len()),
                ],
                scope,
            )?;
            return Ok(CacheChange::Rebind(CacheRebind {
                previous_binding_key: Arc::clone(&ctx.meta.binding_key),
                new_binding_key: Arc::clone(&ctx.current_key),
                values,
                since: ctx.origin,
                state: None,
                state_before_last: None,
                anchors: Vec::new(),
                checkpoint: None,
                pending: None,
            }));
        }
        Err(err) => return Err(err.map_missing_input()),
    };

    let (from, tail) = if capture_start <= ctx.origin {
        let skip = ctx.origin - capture_start;
        let col = if skip == 0 && captured.values.len() == ctx.height {
            captured.values
        } else {
            crate::exec::slice_operand(&captured.values, skip, skip + ctx.height, scope)?
        };
        (0, col)
    } else {
        (capture_start - ctx.origin, captured.values)
    };

    let target_frame = Frame::live(ctx.live).with_options(ctx.meta.options);
    let (state, state_before_last) = bind_endpoints(
        target_frame,
        &ctx.meta.directive,
        new_since,
        ctx.end,
        ctx.height,
        captured.state,
        captured.state_before_last,
    )
    .map_err(ServiceError::execution)?;

    let mut anchors = Vec::with_capacity(captured.marks.len());
    for (_, mark_state) in captured.marks {
        anchors.push(
            history::checkpoint_for_state(
                target_frame,
                &ctx.meta.directive,
                new_since,
                mark_state,
                CheckpointPhase::Closed,
            )
            .map_err(ServiceError::execution)?,
        );
    }

    if ctx.needs_rebind || ctx.meta.lost.is_some() {
        let full_values = if from == 0 && tail.len() == ctx.height {
            tail
        } else {
            let existing = ctx.live.frame().column(ctx.name)?;
            volas_core::Column::join_segments_in(
                &[
                    volas_core::column::ColumnSegment::Slice(existing, 0..from),
                    volas_core::column::ColumnSegment::Slice(&tail, 0..tail.len()),
                ],
                scope,
            )?
        };
        Ok(CacheChange::Rebind(CacheRebind {
            previous_binding_key: Arc::clone(&ctx.meta.binding_key),
            new_binding_key: Arc::clone(&ctx.current_key),
            values: full_values,
            since: new_since,
            state,
            state_before_last,
            anchors,
            checkpoint: None,
            pending: None,
        }))
    } else {
        Ok(CacheChange::Advance(CacheAdvance {
            from,
            tail,
            binding_key: Arc::clone(&ctx.current_key),
            since: new_since,
            state,
            state_before_last,
            anchors,
            pending: None,
            replace_anchors: from == 0,
        }))
    }
}

impl<'a> RefreshContext<'a> {
    fn prepare(
        live: &'a LiveFrame,
        name: &'a str,
    ) -> std::result::Result<Option<Self>, ServiceError> {
        let meta = live.require_computed(name)?;
        if let Some(lost) = &meta.lost {
            if meta.reach.history.recursive() {
                return Err(lost.to_service_error());
            }
        }
        let height = live.height();
        if meta.valid_rows >= height {
            return Ok(None);
        }
        let origin = live.origin();
        let end = origin
            .checked_add(height)
            .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
        let current_key = live
            .source_view()
            .key_for(&meta.directive)
            .map_err(ServiceError::execution)?;
        Ok(Some(Self {
            live,
            name,
            meta,
            origin,
            height,
            end,
            needs_rebind: current_key != meta.binding_key,
            current_key,
        }))
    }
}

fn nearest_replay_checkpoint(
    ctx: &RefreshContext<'_>,
    rows_frame: Frame<'_>,
    scope: &mut volas_core::materialization::BudgetScope<'_>,
) -> std::result::Result<Option<crate::replay::ReplayPoint>, ServiceError> {
    if ctx.meta.lost.is_some() {
        return Ok(None);
    }
    ReplayHistory {
        node: &ctx.meta.directive,
        since: ctx.meta.since,
        anchors: ctx.meta.anchors.view(),
        kept: ctx.meta.checkpoint.as_ref(),
    }
    .nearest_in(
        rows_frame,
        ctx.origin.saturating_add(ctx.meta.valid_rows).saturating_sub(1),
        scope,
    )
    .map_err(ServiceError::map_missing_input)
}

/// Prepare a [`CacheChange`] (`Advance` or `Rebind`) to bring stale cached column `name`
/// up to `live.height()`. Returns `Ok(None)` if the column is already valid.
pub(crate) fn prepare_refresh_change(
    live: &LiveFrame,
    name: &str,
    budget: &mut MemoryBudget,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some(ctx) = RefreshContext::prepare(live, name)? else {
        return Ok(None);
    };
    let mut scope = budget.scope();
    if let Some(change) = try_single_row_step(&ctx, &mut scope)? {
        scope.commit();
        return Ok(Some(change));
    }
    if let Some(change) = try_multi_row_continue(&ctx, &mut scope)? {
        scope.commit();
        return Ok(Some(change));
    }
    let combined_df = if live.lead_rows() > 0 {
        Some(crate::live::lead_frame_in(live, &mut scope)?)
    } else {
        None
    };
    let (rows_df, rows_origin) = match &combined_df {
        Some(df) => (df, live.retained_start()),
        None => (live.frame(), ctx.origin),
    };
    let rows_frame = Frame::new(rows_df)
        .with_origin(rows_origin)
        .with_source(Some(live.source_view()))
        .with_options(ctx.meta.options);
    let nearest = nearest_replay_checkpoint(&ctx, rows_frame, &mut scope)?;
    if let Some(cp) = nearest.as_deref().filter(|cp| cp.state.is_none()) {
        if let Some(change) = replay_from_raw_checkpoint(&ctx, rows_df, rows_origin, cp, &mut scope)? {
            scope.commit();
            return Ok(Some(change));
        }
    }
    let change = replay_from_state_or_restart(&ctx, rows_frame, nearest.as_deref(), &mut scope)?;
    scope.commit();
    Ok(Some(change))
}

#[allow(clippy::type_complexity)]
fn bind_endpoints(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    end: usize,
    valid_rows: usize,
    state: Option<CarriedState>,
    state_before_last: Option<CarriedState>,
) -> Result<(
    Option<(Arc<CarriedState>, CheckpointBinding)>,
    Option<(Arc<CarriedState>, CheckpointBinding)>,
)> {
    if valid_rows == 0 {
        return Ok((None, None));
    }
    let after = match state {
        Some(s) => {
            let phase = CheckpointPhase::at_boundary(end, frame.origin() + frame.height(), valid_rows > 0);
            let b = history::source_binding(frame, node, since, since..end, phase)?;
            Some((Arc::new(s), b))
        }
        None => None,
    };
    let before = match state_before_last {
        Some(s) if valid_rows >= 2 && after.is_some() => {
            let b = history::source_binding(frame, node, since, since..(end - 1), CheckpointPhase::Closed)?;
            Some((Arc::new(s), b))
        }
        _ => None,
    };
    Ok((after, before))
}

/// Evaluate a single-row scalar step in place without allocating intermediate columns
/// for single commands or zero-lookback chains.
pub(crate) fn step_scalar_in_place(
    frame: Frame<'_>,
    node: &Ast,
    state: &mut CarriedState,
    row: AbsRow,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<Scalar>> {
    use crate::element::{binary, unary, Value};
    use crate::types::{BoundNode, Continuation, Node, Number};
    use volas_compute::resume::StepOutcome;
    use volas_core::DType;

    let row = row.as_usize();
    let Some(rel_row) = row.checked_sub(frame.origin()).filter(|&r| r < frame.height()) else {
        return Ok(None);
    };

    fn eval_node_scalar(
        frame: Frame<'_>,
        node: &BoundNode,
        rel_row: usize,
        slots: &[Scalar],
    ) -> ExecResult<Option<Value>> {
        match node {
            Node::Scalar(Number::Int(v)) => Ok(Some(Value::Int(*v))),
            Node::Scalar(Number::Float(v)) => Ok(Some(Value::Float(*v))),
            Node::Data(name) => {
                let col = frame.data().column(name)?;
                Ok(Some(Value::from_scalar(col.numeric_scalar_at(rel_row)?)))
            }
            Node::Name(name) if frame.data().has_column(name) => {
                let col = frame.data().column(name)?;
                Ok(Some(Value::from_scalar(col.numeric_scalar_at(rel_row)?)))
            }
            Node::Command(cmd) => match cmd.args.slot {
                Some(slot) => Ok(slots.get(slot).copied().map(Value::from_scalar)),
                None => Ok(None),
            },
            Node::Unary { op, operand } => {
                let Some(v) = eval_node_scalar(frame, operand, rel_row, slots)? else {
                    return Ok(None);
                };
                Ok(Some(unary(*op, v)?))
            }
            Node::Binary { left, op, right } => {
                if op.lookback() != 0 {
                    return Ok(None);
                }
                let Some(l) = eval_node_scalar(frame, left, rel_row, slots)? else {
                    return Ok(None);
                };
                let Some(r) = eval_node_scalar(frame, right, rel_row, slots)? else {
                    return Ok(None);
                };
                Ok(Some(binary(*op, l, r, None)?))
            }
            _ => Ok(None),
        }
    }

    fn zero_workspace() -> &'static volas_core::materialization::AdmittedWorkspace {
        use std::sync::OnceLock;
        static ZERO: OnceLock<volas_core::materialization::AdmittedWorkspace> = OnceLock::new();
        ZERO.get_or_init(|| MemoryBudget::with_cap(Some(0)).workspace("in-place scalar step"))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_cmd_scalar(
        frame: Frame<'_>,
        cmd: &crate::types::Command<crate::types::Bound>,
        state: &mut volas_compute::resume::IndicatorState,
        row: usize,
        rel_row: usize,
        slots: &[Scalar],
        budget: &MemoryBudget,
        real_ws: &mut Option<volas_core::materialization::AdmittedWorkspace>,
    ) -> ExecResult<Option<Scalar>> {
        let Some((codec, clock)) =
            crate::exec_resume::recurrence::typed_codec(&crate::exec_resume::bound(cmd), frame.options())?
        else {
            return Ok(None);
        };
        let n_inputs = cmd.args.spec.series.len();
        if n_inputs > crate::operands::SLOTS {
            return Ok(None);
        }
        let mut scalars = [Scalar::NA(DType::F64); crate::operands::SLOTS];
        for (slot, scalar_slot) in scalars.iter_mut().enumerate().take(n_inputs) {
            let default = cmd.args.spec.series.get(slot).copied().unwrap_or("");
            let val = match crate::operands::operand(&cmd.series, slot) {
                Some(op_node) => match eval_node_scalar(frame, op_node, rel_row, slots)? {
                    Some(v) => v.scalar(),
                    None => return Ok(None),
                },
                None if !default.is_empty() => {
                    let col = frame.data().column(default)?;
                    col.numeric_scalar_at(rel_row)?
                }
                None => return Ok(None),
            };
            *scalar_slot = val;
        }
        let outcome = match codec.advance_scalar_row(
            state,
            row,
            &scalars[..n_inputs],
            clock,
            zero_workspace(),
        ) {
            Err(VolasError::Memory(_)) if budget.remaining() > 0 => {
                let ws = real_ws.get_or_insert_with(|| budget.workspace("in-place scalar step"));
                codec.advance_scalar_row(state, row, &scalars[..n_inputs], clock, ws)?
            }
            other => other?,
        };
        match outcome {
            StepOutcome::Value(opt) => {
                let s = match codec.output_dtype() {
                    DType::Bool => opt.map_or(Scalar::NA(DType::Bool), |w| Scalar::Bool(w != 0.0)),
                    _ => opt.map_or(Scalar::NA(DType::F64), Scalar::F64),
                };
                Ok(Some(s))
            }
            _ => Ok(None),
        }
    }

    let mut real_ws = None;
    match (node.continuation(), state) {
        (Continuation::Own(cmd), CarriedState::Single(inner)) => {
            step_cmd_scalar(frame, cmd, inner, row, rel_row, &[], budget, &mut real_ws)
        }
        (Continuation::Chain(plan), CarriedState::Chain(chain)) => {
            if crate::lookback::lookback_node(&plan.top) != 0
                || plan.nodes.len() > crate::operands::SLOTS
                || chain.stages.len() != plan.nodes.len()
            {
                return Ok(None);
            }
            let mut stage_scalars = [Scalar::NA(DType::F64); crate::operands::SLOTS];
            for (idx, (stage_node, stage_state)) in plan
                .nodes
                .iter()
                .zip(chain.stages.as_mut_slice().iter_mut())
                .enumerate()
            {
                let Continuation::Own(cmd) = stage_node.continuation() else {
                    return Ok(None);
                };
                let Some(s) = step_cmd_scalar(
                    frame,
                    cmd,
                    &mut stage_state.state,
                    row,
                    rel_row,
                    &stage_scalars[..idx],
                    budget,
                    &mut real_ws,
                )?
                else {
                    return Ok(None);
                };
                stage_scalars[idx] = s;
            }
            let Some(top_val) =
                eval_node_scalar(frame, &plan.top, rel_row, &stage_scalars[..plan.nodes.len()])?
            else {
                return Ok(None);
            };
            // In-place stepping only runs when neither `plan.top` nor any stage input reads
            // prior stage values (`lookback == 0`), so drop any stale tail without allocating.
            for stage_state in chain.stages.as_mut_slice() {
                if !stage_state.tail.is_empty() {
                    stage_state.tail = empty_tail_column(stage_state.tail.dtype());
                }
            }
            chain.next_row = row + 1;
            Ok(Some(top_val.scalar()))
        }
        _ => Ok(None),
    }
}

fn empty_tail_column(dtype: volas_core::DType) -> Column {
    use std::sync::OnceLock;
    use volas_core::DType;
    static EMPTY_F64: OnceLock<Column> = OnceLock::new();
    static EMPTY_F32: OnceLock<Column> = OnceLock::new();
    static EMPTY_I64: OnceLock<Column> = OnceLock::new();
    static EMPTY_I32: OnceLock<Column> = OnceLock::new();
    static EMPTY_BOOL: OnceLock<Column> = OnceLock::new();
    match dtype {
        DType::F64 => EMPTY_F64.get_or_init(|| Column::f64(Vec::new())).clone(),
        DType::F32 => EMPTY_F32.get_or_init(|| Column::f32(Vec::new())).clone(),
        DType::I64 => EMPTY_I64.get_or_init(|| Column::i64(Vec::new())).clone(),
        DType::I32 => EMPTY_I32.get_or_init(|| Column::i32(Vec::new())).clone(),
        DType::Bool => EMPTY_BOOL.get_or_init(|| Column::bool(Vec::new())).clone(),
        _ => Column::f64(Vec::new()),
    }
}
