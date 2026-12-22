//! Compute-backed cache installation and refresh preparation for [`LiveFrame`].

use std::sync::Arc;

use volas_compute::resume::IndicatorStep;
use volas_compute::IndicatorOptions;
use volas_core::budget::{try_alloc_exact_string, try_alloc_exact_vec, MemoryBudget, MemoryHold};
use volas_core::index::SharedIndex;
use volas_core::{Column, Result, VolasError};

use crate::exec_resume::history;
use crate::exec_resume::states;
use crate::live::publish::{CacheAdvance, CacheChange, CacheRebind};
use crate::live::state_buffer::CarriedState;
use crate::live::{CheckpointBinding, CheckpointPhase, LiveFrame, Reach, ServiceError};
use crate::operands::Frame;
use crate::replay::ReplayHistory;
use crate::types::Ast;

mod install;
mod step;
pub(crate) use install::prepare_install_change;
pub(crate) use step::step_scalar_in_place;

/// Whether an error during compaction/warmup allows recording a cold restart error
/// rather than aborting the mutation.
pub(crate) fn error_allows_retained_restart(error: &VolasError) -> bool {
    !matches!(error, VolasError::Memory(_) | VolasError::Overflow(_))
}

/// Restart a non-recursive directive over the retained physical suffix starting at
/// `visible_start.saturating_sub(reach.lookback)` when earlier history caused a
/// recoverable execution error on a bounded window.
/// Returns `(restart_rel, suffix_values)` covering `restart_rel..live.height()`.
pub(crate) fn restart_retained_fallback(
    live: &LiveFrame,
    directive: &Ast,
    reach: Reach,
    options: IndicatorOptions,
    allow_zero_when_lead: bool,
    original_error: VolasError,
    budget: &MemoryBudget,
) -> std::result::Result<(usize, Column), ServiceError> {
    let height = live.height();
    let start = live.visible_view().phys_start().as_usize();
    let restart_rel = start.saturating_sub(reach.lookback);
    let cannot_restart = reach.history.recursive()
        || restart_rel >= height
        || (restart_rel == 0 && (!allow_zero_when_lead || live.lead_rows() == 0));
    if cannot_restart {
        return Err(ServiceError::execution(original_error));
    }
    let sliced = live.frame().slice_rows_funded(
        restart_rel,
        height,
        volas_core::SliceMode::ReadOnly,
        budget,
    )?;
    let restart_origin = live.origin() + restart_rel;
    let restart_frame = Frame::new(&sliced)
        .with_origin(restart_origin)
        .with_source(Some(live.source_view()))
        .with_options(options);
    let sub = crate::exec::execute_frame_in(restart_frame, directive, budget)
        .map_err(ServiceError::map_missing_input)?;
    Ok((restart_rel, sub))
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
    budget: &MemoryBudget,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some((endpoint, resume_abs)) = eligible_endpoint(ctx) else {
        return Ok(None);
    };
    if ctx.height - ctx.meta.valid_rows != 1 {
        return Ok(None);
    }
    let options = ctx.meta.options;
    let step_combined = if ctx.live.lead_rows() > 0 && ctx.meta.reach.lead() > 1 {
        Some(crate::live::lead_frame_in(ctx.live, budget)?)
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
    let mut next_state = {
        let mut res = budget.try_reserve(0, "live step fork")?;
        endpoint.fork(&mut res)?
    };
    match states::step_directive(frame, &ctx.meta.directive, &mut next_state, resume_abs, budget)
        .map_err(ServiceError::map_missing_input)?
    {
        IndicatorStep::Value(scalar) => {
            let tail = crate::exec_resume::scalar_to_unit_column(scalar, budget)?;
            let before_state = {
                let mut res = budget.try_reserve(0, "live step fork")?;
                endpoint.fork(&mut res)?
            };
            let (state, state_before_last) = bind_endpoints(
                frame,
                &ctx.meta.directive,
                ctx.meta.since,
                ctx.end,
                ctx.height,
                Some(next_state),
                Some(before_state),
                budget,
            )
            .map_err(ServiceError::execution)?;
            let schedule = ctx.meta.anchor_schedule;
            let mut anchors = Vec::new();
            if ctx.meta.reach.history.recursive() && schedule.contains(ctx.meta.since, resume_abs) {
                let anchor_state = {
                    let mut res = budget.try_reserve(0, "live step fork")?;
                    endpoint.fork(&mut res)?
                };
                anchors.push(
                    history::checkpoint_for_state(
                        frame,
                        &ctx.meta.directive,
                        ctx.meta.since,
                        anchor_state,
                        CheckpointPhase::Closed,
                        budget,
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
                replace_anchors: false,
            })))
        }
        IndicatorStep::ReplayRequired => Ok(None),
    }
}

fn try_multi_row_continue(
    ctx: &RefreshContext<'_>,
    budget: &MemoryBudget,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some((endpoint, resume_abs)) = eligible_endpoint(ctx) else {
        return Ok(None);
    };
    let stale_rows = ctx.height - ctx.meta.valid_rows;
    let options = ctx.meta.options;
    let step_combined = if ctx.live.lead_rows() > 0 && ctx.meta.reach.lead() > 1 {
        Some(crate::live::lead_frame_in(ctx.live, budget)?)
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
    crate::exec::preflight_directive_output(
        frame.data(),
        ctx.meta.directive.node(),
        stale_rows,
        "directive output",
        budget,
    )?;
    let schedule = ctx.meta.anchor_schedule;
    let marks = if ctx.meta.reach.history.recursive() {
        schedule
            .marks(ctx.meta.since, resume_abs, ctx.end.saturating_sub(1), budget)
            .map_err(ServiceError::execution)?
    } else {
        crate::exec_resume::plan::AnchorMarks::empty()
    };
    let captured = states::capture_directive(
        frame,
        &ctx.meta.directive,
        resume_abs..ctx.end,
        marks.as_slice(),
        Some(endpoint),
        budget,
    )
    .map_err(ServiceError::map_missing_input)?;
    let before = if stale_rows == 1 {
        let mut res = budget.try_reserve(0, "penultimate endpoint")?;
        Some(endpoint.fork(&mut res)?)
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
        budget,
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
                budget,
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
        replace_anchors: false,
    })))
}

fn replay_from_raw_checkpoint(
    ctx: &RefreshContext<'_>,
    rows_df: &volas_core::DataFrame,
    rows_origin: usize,
    cp: &crate::live::Checkpoint,
    budget: &MemoryBudget,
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
    let index = volas_core::Index::new_funded(
        None,
        volas_core::IndexKind::Range { start: 0, len: total_len },
        budget,
    )?;
    let shared_index = SharedIndex::try_new_funded(index)?;
    let replay_df = {
        let mut res = budget.try_reserve(0, "raw checkpoint replay frame")?;
        let mut col_names = try_alloc_exact_vec::<String>(
            cp.raw.len(),
            &mut res,
            "raw checkpoint replay frame",
        )?;
        let mut col_data = try_alloc_exact_vec::<Column>(
            cp.raw.len(),
            &mut res,
            "raw checkpoint replay frame",
        )?;
        for (cname, raw_col) in cp.raw.iter() {
            let tail_col = rows_df.column(cname)?;
            let joined = Column::join_segments_funded(
                &[
                    (raw_col, 0, raw_len),
                    (tail_col, tail_rel, tail_rel + tail_len),
                ],
                0,
                &mut res,
            )?;
            let mut name_buf =
                try_alloc_exact_string(cname.len(), &mut res, "raw checkpoint replay frame")?;
            name_buf.push_str(cname);
            col_names.push(name_buf);
            col_data.push(joined);
        }
        let cols_bytes = (col_data.capacity() as u128)
            .saturating_mul(std::mem::size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = if cols_bytes == 0 {
            MemoryHold::empty()
        } else {
            res.carve_retained(cols_bytes, "raw checkpoint replay frame")?
                .into_hold()?
        };
        volas_core::DataFrame::try_from_funded_parts(
            col_names,
            col_data,
            cols_hold,
            shared_index,
            Some(total_len),
            &mut res,
            budget,
        )?
    };
    let replay_frame = Frame::new(&replay_df)
        .with_origin(cp_end.saturating_sub(raw_len))
        .with_source(Some(ctx.live.source_view()))
        .with_options(ctx.meta.options);
    let evaluated = crate::exec::execute_frame_in(replay_frame, &ctx.meta.directive, budget)
        .map_err(ServiceError::map_missing_input)?;
    let (from, tail) = if cp_end <= ctx.origin {
        let skip = raw_len + (ctx.origin - cp_end);
        (0, crate::exec::slice_operand(&evaluated, skip, skip + ctx.height, budget)?)
    } else {
        (
            cp_end - ctx.origin,
            crate::exec::slice_operand(&evaluated, raw_len, raw_len + tail_len, budget)?,
        )
    };
    let change = if ctx.needs_rebind {
        let full_values = if from == 0 && tail.len() == ctx.height {
            tail
        } else {
            let existing = ctx.live.frame().column(ctx.name)?;
            let mut res = budget.try_reserve(0, "rebind column join")?;
            Column::join_segments_funded(
                &[(existing, 0, from), (&tail, 0, tail.len())],
                0,
                &mut res,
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
            replace_anchors: false,
        })
    };
    Ok(Some(change))
}

fn replay_from_state_or_restart(
    ctx: &RefreshContext<'_>,
    rows_frame: Frame<'_>,
    nearest: Option<&crate::live::Checkpoint>,
    budget: &MemoryBudget,
) -> std::result::Result<CacheChange, ServiceError> {
    let rows_origin = rows_frame.origin();
    let (capture_start, initial_state, new_since) = match nearest {
        Some(cp) if cp.state.is_some() => (
            cp.binding().covered.end,
            cp.state.as_deref(),
            ctx.meta.since,
        ),
        _ if ctx.meta.since >= rows_origin => (ctx.meta.since, None, ctx.meta.since),
        _ if ctx.meta.reach.history.recursive() => {
            return Err(ServiceError::Core(VolasError::Value(format!(
                "history before row {rows_origin} is missing"
            ))));
        }
        _ => (rows_origin, None, ctx.meta.since),
    };

    rows_frame.check_computed_positions().map_err(ServiceError::execution)?;
    let capture_rows = ctx.end.saturating_sub(capture_start);
    crate::exec::preflight_directive_output(
        rows_frame.data(),
        ctx.meta.directive.node(),
        capture_rows,
        "directive output",
        budget,
    )?;
    let schedule = ctx.meta.anchor_schedule;
    let marks = if ctx.meta.reach.history.recursive() && ctx.end > capture_start {
        schedule
            .marks(new_since, capture_start, ctx.end.saturating_sub(1), budget)
            .map_err(ServiceError::execution)?
    } else {
        crate::exec_resume::plan::AnchorMarks::empty()
    };

    let captured = match states::capture_directive(
        rows_frame,
        &ctx.meta.directive,
        capture_start..ctx.end,
        marks.as_slice(),
        initial_state,
        budget,
    ) {
        Ok(captured) => captured,
        Err(ServiceError::Core(err))
            if error_allows_retained_restart(&err) && ctx.live.window().is_some() =>
        {
            let (restart_rel, sub) = restart_retained_fallback(
                ctx.live,
                &ctx.meta.directive,
                ctx.meta.reach,
                ctx.meta.options,
                false,
                err,
                budget,
            )?;
            let values = sub.prepend_missing_funded(restart_rel, budget)?;
            return Ok(CacheChange::Rebind(CacheRebind {
                previous_binding_key: Arc::clone(&ctx.meta.binding_key),
                new_binding_key: Arc::clone(&ctx.current_key),
                values,
                since: ctx.origin,
                state: None,
                state_before_last: None,
                anchors: Vec::new(),
                checkpoint: None,
            }));
        }
        Err(err) => return Err(err.map_missing_input()),
    };

    let (from, tail) = if capture_start <= ctx.origin {
        let skip = ctx.origin - capture_start;
        let col = if skip == 0 && captured.values.len() == ctx.height {
            captured.values
        } else {
            crate::exec::slice_operand(&captured.values, skip, skip + ctx.height, budget)?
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
        budget,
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
                budget,
            )
            .map_err(ServiceError::execution)?,
        );
    }

    if ctx.needs_rebind || ctx.meta.lost.is_some() {
        let full_values = if from == 0 && tail.len() == ctx.height {
            tail
        } else {
            let existing = ctx.live.frame().column(ctx.name)?;
            let mut res = budget.try_reserve(0, "rebind column join")?;
            Column::join_segments_funded(
                &[(existing, 0, from), (&tail, 0, tail.len())],
                0,
                &mut res,
            )?
        };
        let checkpoint = if ctx.meta.lost.is_some() {
            None
        } else if let Some(cp) = &ctx.meta.checkpoint {
            let binding = cp.binding();
            if binding.options == ctx.meta.options
                && binding.history_start == new_since
                && ctx.live.source_view().proves_binding(binding)
            {
                if binding.key == ctx.current_key {
                    Some(cp.clone())
                } else if history::same_binding_lineage(&ctx.current_key, &binding.key) {
                    if cp.state.is_some() {
                        let mut rebound_binding = binding.clone();
                        rebound_binding.key = Arc::clone(&ctx.current_key);
                        let rebound = cp.with_binding(rebound_binding)?;
                        let mut res = budget.try_reserve(0, "rebound computed checkpoint")?;
                        let cp_ref =
                            rebound.try_new_ref(&mut res, "rebound computed checkpoint")?;
                        drop(res);
                        Some(cp_ref)
                    } else {
                        Some(cp.clone())
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        Ok(CacheChange::Rebind(CacheRebind {
            previous_binding_key: Arc::clone(&ctx.meta.binding_key),
            new_binding_key: Arc::clone(&ctx.current_key),
            values: full_values,
            since: new_since,
            state,
            state_before_last,
            anchors,
            checkpoint,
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
    budget: &MemoryBudget,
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
        budget,
    )
    .map_err(ServiceError::map_missing_input)
}

fn collect_input_names_borrowed<'a>(node: &'a crate::types::BoundNode, out: &mut Vec<&'a str>) {
    use crate::types::Node;
    match node {
        Node::Data(n) | Node::Name(n) => {
            if !out.contains(&n.as_str()) {
                out.push(n.as_str());
            }
        }
        Node::Command(cmd) => {
            for (i, &default) in cmd.args.spec.series.iter().enumerate() {
                match crate::exec::operand(&cmd.series, i) {
                    Some(s) => collect_input_names_borrowed(s, out),
                    None if !default.is_empty() && !out.contains(&default) => {
                        out.push(default);
                    }
                    None => {}
                }
            }
        }
        Node::Unary { operand, .. } => collect_input_names_borrowed(operand, out),
        Node::Binary { left, right, .. } => {
            collect_input_names_borrowed(left, out);
            collect_input_names_borrowed(right, out);
        }
        Node::Scalar(_) => {}
    }
}

fn has_computed_window_operand(node: &crate::types::BoundNode) -> bool {
    use crate::types::Node;
    let is_computed_arg = |arg: &crate::types::BoundNode| match arg {
        Node::Data(_) | Node::Scalar(_) => false,
        Node::Name(_) => crate::bind::as_command(arg).is_some(),
        _ => true,
    };
    match node {
        Node::Command(cmd) => {
            let own_lb = cmd.args.spec.lookback_of(&cmd.args);
            if own_lb > 0 && cmd.series.iter().any(is_computed_arg) {
                return true;
            }
            cmd.series.iter().any(has_computed_window_operand)
        }
        Node::Unary { operand, .. } => has_computed_window_operand(operand),
        Node::Binary { left, op, right } => {
            (op.lookback() > 0 && (is_computed_arg(left) || is_computed_arg(right)))
                || has_computed_window_operand(left)
                || has_computed_window_operand(right)
        }
        _ => false,
    }
}

fn node_omits_non_finite(node: &crate::types::BoundNode) -> bool {
    use crate::types::Node;
    match node {
        Node::Command(cmd) => {
            matches!(
                crate::exec_resume::recurrence::kernel(&crate::exec_resume::bound(cmd)),
                Ok(Some(volas_compute::resume::IndicatorKernel::TtmSqueeze { .. }))
            ) || cmd.series.iter().any(node_omits_non_finite)
        }
        Node::Unary { operand, .. } => node_omits_non_finite(operand),
        Node::Binary { left, right, .. } => {
            node_omits_non_finite(left) || node_omits_non_finite(right)
        }
        _ => false,
    }
}

/// Compute the relative starting row inside `df` (whose row 0 is `rows_origin`) needed to
/// evaluate a non-recursive, non-position-emitting finite-window directive from `resume_rel`
/// onward. Returns `None` if history before `rows_origin` may still be required (`rows_origin > since`)
/// or inputs cannot be inspected statically.
pub(crate) fn window_start_for_lookback(
    df: &volas_core::DataFrame,
    rows_origin: usize,
    since: usize,
    node: &Ast,
    lookback: usize,
    options: IndicatorOptions,
    resume_rel: usize,
) -> Option<usize> {
    if lookback == 0 {
        return Some(resume_rel);
    }
    let min_rel = since.saturating_sub(rows_origin);
    if options.window_clock == volas_compute::Clock::Positions {
        if resume_rel < min_rel.saturating_add(lookback) {
            return (rows_origin <= since).then_some(min_rel);
        }
        return Some(resume_rel - lookback);
    }
    if has_computed_window_operand(node.node()) {
        return None;
    }
    let omit_nan = options.nan_policy == volas_core::NanPolicy::Omit;
    let mut names = Vec::new();
    collect_input_names_borrowed(node.node(), &mut names);
    let mut cols = Vec::with_capacity(names.len());
    for name in &names {
        let Ok(col) = df.column(name) else {
            return None;
        };
        cols.push(col);
    }
    let omit_non_finite = omit_nan && node_omits_non_finite(node.node());
    let all_participate = cols.is_empty()
        || cols.iter().all(|col| {
            !col.has_missing()
                && (!omit_nan
                    || !col.dtype().is_float()
                    || (!omit_non_finite && col.known_has_nan() == Some(false)))
        });
    if all_participate {
        if resume_rel < min_rel.saturating_add(lookback) {
            return (rows_origin <= since).then_some(min_rel);
        }
        return Some(resume_rel - lookback);
    }
    let mut found = 0usize;
    for r in (min_rel..resume_rel).rev() {
        let participates = cols.iter().all(|col| {
            if !col.is_valid(r) {
                return false;
            }
            if omit_nan && col.dtype().is_float() {
                let v = col.get_f64(r);
                if omit_non_finite {
                    return v.is_finite();
                }
                return !v.is_nan();
            }
            true
        });
        if participates {
            found += 1;
            if found == lookback {
                return Some(r);
            }
        }
    }
    (rows_origin <= since).then_some(min_rel)
}

fn try_tail_window_refresh(
    ctx: &RefreshContext<'_>,
    rows_df: &volas_core::DataFrame,
    rows_origin: usize,
    resume_rel: usize,
    rel_end: usize,
    budget: &MemoryBudget,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    if ctx.needs_rebind
        || ctx.meta.lost.is_some()
        || ctx.meta.valid_rows == 0
        || states::can_carry(&ctx.meta.directive, ctx.meta.options)
        || !crate::lookback::evaluates_on_a_window(&ctx.meta.directive)
    {
        return Ok(None);
    }
    let Some(rel_win_start) = window_start_for_lookback(
        rows_df,
        rows_origin,
        ctx.meta.since,
        &ctx.meta.directive,
        ctx.meta.reach.lookback,
        ctx.meta.options,
        resume_rel,
    ) else {
        return Ok(None);
    };
    let sliced = rows_df.slice_rows_funded(
        rel_win_start,
        rel_end,
        volas_core::SliceMode::ReadOnly,
        budget,
    )?;
    let win_frame = Frame::new(&sliced)
        .with_origin(rows_origin + rel_win_start)
        .with_source(Some(ctx.live.source_view()))
        .with_options(ctx.meta.options);
    win_frame
        .check_computed_positions()
        .map_err(ServiceError::execution)?;
    let evaluated = match crate::exec::execute_frame_in(win_frame, &ctx.meta.directive, budget) {
        Ok(col) => col,
        Err(ServiceError::Core(err))
            if error_allows_retained_restart(&err) && ctx.live.window().is_some() =>
        {
            return Ok(None);
        }
        Err(err) => return Err(err.map_missing_input()),
    };
    let stale_rows = rel_end - resume_rel;
    let skip = resume_rel - rel_win_start;
    let tail = if skip == 0 && evaluated.len() == stale_rows {
        evaluated
    } else {
        crate::exec::slice_operand(&evaluated, skip, skip + stale_rows, budget)?
    };
    Ok(Some(CacheChange::Advance(CacheAdvance {
        from: ctx.meta.valid_rows,
        tail,
        binding_key: Arc::clone(&ctx.current_key),
        since: ctx.meta.since,
        state: None,
        state_before_last: None,
        anchors: Vec::new(),
        replace_anchors: false,
    })))
}

/// Prepare a [`CacheChange`] (`Advance` or `Rebind`) to bring stale cached column `name`
/// up to `live.height()`. Returns `Ok(None)` if the column is already valid.
pub(crate) fn prepare_refresh_change(
    live: &LiveFrame,
    name: &str,
    budget: &MemoryBudget,
) -> std::result::Result<Option<CacheChange>, ServiceError> {
    let Some(ctx) = RefreshContext::prepare(live, name)? else {
        return Ok(None);
    };
    if let Some(change) = try_single_row_step(&ctx, budget)? {
        return Ok(Some(change));
    }
    if let Some(change) = try_multi_row_continue(&ctx, budget)? {
        return Ok(Some(change));
    }
    if let Some(change) = try_tail_window_refresh(
        &ctx,
        live.frame(),
        ctx.origin,
        ctx.meta.valid_rows,
        ctx.height,
        budget,
    )? {
        return Ok(Some(change));
    }
    let combined_df = if live.lead_rows() > 0 {
        Some(crate::live::lead_frame_in(live, budget)?)
    } else {
        None
    };
    let (rows_df, rows_origin) = match &combined_df {
        Some(df) => (df, live.retained_start()),
        None => (live.frame(), ctx.origin),
    };
    if combined_df.is_some() {
        let resume_rel = (ctx.origin + ctx.meta.valid_rows) - rows_origin;
        let rel_end = (ctx.origin + ctx.height) - rows_origin;
        if let Some(change) =
            try_tail_window_refresh(&ctx, rows_df, rows_origin, resume_rel, rel_end, budget)?
        {
            return Ok(Some(change));
        }
    }
    let rows_frame = Frame::new(rows_df)
        .with_origin(rows_origin)
        .with_source(Some(live.source_view()))
        .with_options(ctx.meta.options);
    let nearest = nearest_replay_checkpoint(&ctx, rows_frame, budget)?;
    if let Some(cp) = nearest.as_deref().filter(|cp| cp.state.is_none()) {
        if let Some(change) = replay_from_raw_checkpoint(&ctx, rows_df, rows_origin, cp, budget)? {
            return Ok(Some(change));
        }
    }
    let change = replay_from_state_or_restart(&ctx, rows_frame, nearest.as_deref(), budget)?;
    Ok(Some(change))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn bind_endpoints(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    end: usize,
    valid_rows: usize,
    state: Option<CarriedState>,
    state_before_last: Option<CarriedState>,
    budget: &MemoryBudget,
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
            let b = history::source_binding(frame, node, since, since..end, phase, budget)?;
            Some((Arc::new(s), b))
        }
        None => None,
    };
    let before = match state_before_last {
        Some(s) if valid_rows >= 2 && after.is_some() => {
            let b = history::source_binding(frame, node, since, since..(end - 1), CheckpointPhase::Closed, budget)?;
            Some((Arc::new(s), b))
        }
        _ => None,
    };
    Ok((after, before))
}
