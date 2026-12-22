//! Checkpoint binding, capture, and replay backed by Compute's `IndicatorCodec`
//! and Core's `Column` slices.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use volas_core::budget::{try_alloc_exact_string, try_alloc_exact_vec, MemoryBudget};
use volas_core::{Column, Result, VolasError};

use crate::exec::ExecResult;
use crate::live::state_buffer::CarriedState;
use crate::live::{Checkpoint, CheckpointBinding, CheckpointPhase, GenerationList};
use crate::operands::Frame;
use crate::types::Ast;

pub(crate) mod binding;
pub(crate) use binding::{checkpoint_key, input_names, inputs_present, key_for_data, same_binding_lineage};

/// Build a `CheckpointBinding` covering `covered` against `frame`'s current source generations.
pub(crate) fn source_binding(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    covered: Range<usize>,
    phase: CheckpointPhase,
    budget: &MemoryBudget,
) -> Result<CheckpointBinding> {
    let key = match frame.source() {
        Some(source) => source.key_for(node)?,
        None => key_for_data(frame.data(), node)?,
    };
    let generations = match frame.source() {
        Some(source) => source.generations_for_in(covered.clone(), budget)?,
        None => GenerationList::empty(),
    };
    Ok(CheckpointBinding {
        key,
        options: frame.options(),
        history_start: since,
        covered,
        phase,
        generations,
    })
}

/// Package a `CarriedState` into a `Checkpoint` bound to `frame`'s source.
pub(crate) fn checkpoint_for_state(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    state: CarriedState,
    phase: CheckpointPhase,
    budget: &MemoryBudget,
) -> Result<Checkpoint> {
    let end = state.next_row();
    if end <= since {
        return Err(VolasError::Value("checkpoint state has empty covered range".into()));
    }
    let binding = source_binding(frame, node, since, since..end, phase, budget)?;
    Checkpoint::with_state(binding, Arc::new(state))
}

fn node_omits_non_finite(node: &crate::types::BoundNode) -> bool {
    use crate::types::Node;
    match node {
        Node::Command(cmd) => {
            matches!(
                super::recurrence::kernel(&super::bound(cmd)),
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

fn row_participates(cols: &[&Column], row: usize, omit_nan: bool, omit_non_finite: bool) -> bool {
    cols.iter().all(|col| {
        if !col.is_valid(row) {
            return false;
        }
        if (omit_nan || omit_non_finite) && col.dtype().is_float() {
            let v = col.get_f64(row);
            if omit_non_finite {
                return v.is_finite();
            }
            return !v.is_nan();
        }
        true
    })
}

/// Maximum number of raw input rows retained in a non-codec finite-window
/// checkpoint, derived from the directive's real reach (`lookback`, `resume`,
/// and `continuation`) plus the boundary bar itself.
pub(crate) fn raw_checkpoint_limit(node: &Ast) -> usize {
    let reach = crate::lookback::reach(node);
    if reach.lookback == 0 {
        return 0;
    }
    reach
        .lookback
        .max(reach.resume)
        .max(reach.continuation)
        .saturating_add(1)
}

pub(crate) fn is_dormant_recursive_mavp_cmd(
    cmd: &crate::types::Command<crate::types::Bound>,
) -> bool {
    matches!(
        super::recurrence::kernel(&super::bound(cmd)),
        Ok(Some(volas_compute::resume::IndicatorKernel::Mavp {
            min_period,
            max_period,
            matype,
        })) if min_period < max_period && !matype.is_finite()
    )
}

pub(crate) fn contains_dormant_recursive_mavp(node: &crate::types::BoundNode) -> bool {
    use crate::types::Node;
    match node {
        Node::Command(cmd) => {
            is_dormant_recursive_mavp_cmd(cmd)
                || cmd.series.iter().any(contains_dormant_recursive_mavp)
        }
        Node::Unary { operand, .. } => contains_dormant_recursive_mavp(operand),
        Node::Binary { left, right, .. } => {
            contains_dormant_recursive_mavp(left) || contains_dormant_recursive_mavp(right)
        }
        _ => false,
    }
}

/// Capture a raw input-window checkpoint for a non-codec finite-window directive
/// ending at absolute `end` (exclusive).
pub(crate) fn checkpoint_raw(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    end: usize,
    phase: CheckpointPhase,
    prior: Option<&Checkpoint>,
    budget: &MemoryBudget,
) -> Result<Option<Checkpoint>> {
    let limit = raw_checkpoint_limit(node);
    if limit == 0 || end <= since || end > frame.origin() + frame.height() {
        return Ok(None);
    }
    let dormant_mavp = contains_dormant_recursive_mavp(node.node());
    let dormant_mavp_err = || {
        let name = crate::stringify(node);
        VolasError::Shape(format!(
            "cannot compute '{name}' exactly: this frame no longer holds enough prior observations to reconstruct its window. Use a frame that still holds the required history. At this history cut, a dormant recursive MAVP period can still require the entire price prefix."
        ))
    };
    let keep = (end - since).min(limit);
    let mut names = Vec::new();
    input_names(node.node(), &mut names);
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Ok(None);
    }
    let cols: Vec<&Column> = names
        .iter()
        .map(|name| frame.data().column(name))
        .collect::<Result<_>>()?;

    let prior_raw = prior.filter(|cp| {
        !cp.raw.is_empty() && cp.binding().covered.end <= end
    });
    let expected_start = prior_raw.map_or(since, |cp| cp.binding().covered.end);
    let scan_start_abs = expected_start.max(frame.origin());
    let rel_start = scan_start_abs - frame.origin();
    let rel_end = end - frame.origin();

    let observations = frame.options().window_clock == volas_compute::Clock::Observations;
    let omit_nan = frame.options().nan_policy == volas_core::NanPolicy::Omit;
    let omit_non_finite = omit_nan && node_omits_non_finite(node.node());

    if observations {
        let mut res = budget.try_reserve(0, "raw checkpoint bytes")?;
        let mut picked = try_alloc_exact_vec::<usize>(keep, &mut res, "raw checkpoint bytes")?;
        let mut truncated = scan_start_abs > expected_start;
        for r in (rel_start..rel_end).rev() {
            if row_participates(&cols, r, omit_nan, omit_non_finite) {
                if picked.len() == keep {
                    truncated = true;
                    break;
                }
                picked.push(r);
            }
        }
        picked.reverse();
        let need_prior = keep.saturating_sub(picked.len());
        if !truncated {
            if let Some(pcp) = prior_raw {
                if pcp.raw.iter().any(|(_, c)| c.len() > need_prior) {
                    truncated = true;
                }
            }
        }
        if dormant_mavp && truncated {
            return Err(dormant_mavp_err());
        }
        let mut raw = try_alloc_exact_vec::<(String, Column)>(
            names.len(),
            &mut res,
            "raw checkpoint bytes",
        )?;
        for (name, col) in names.into_iter().zip(cols) {
            let prior_col = prior_raw.and_then(|cp| {
                cp.raw.iter().find(|(n, _)| n == &name).map(|(_, c)| c)
            });
            let mut segments = try_alloc_exact_vec::<(&Column, usize, usize)>(
                picked.len() + 1,
                &mut res,
                "raw checkpoint bytes",
            )?;
            if need_prior > 0 {
                if let Some(pcol) = prior_col {
                    let take = need_prior.min(pcol.len());
                    if take > 0 {
                        segments.push((pcol, pcol.len() - take, pcol.len()));
                    }
                }
            }
            for &r in &picked {
                segments.push((col, r, r + 1));
            }
            let slice = if segments.is_empty() {
                col.slice_funded(0, 0, 0, &mut res)
            } else {
                Column::join_segments_funded(&segments, 0, &mut res)
            };
            let seg_bytes = (segments.capacity() as u128)
                .saturating_mul(std::mem::size_of::<(&Column, usize, usize)>() as u128)
                .min(u64::MAX as u128) as u64;
            drop(segments);
            res.shrink(seg_bytes);
            let slice = slice?;
            let mut name_buf =
                try_alloc_exact_string(name.len(), &mut res, "raw checkpoint bytes")?;
            name_buf.push_str(&name);
            raw.push((name_buf, slice));
        }
        let picked_bytes = (picked.capacity() as u128)
            .saturating_mul(std::mem::size_of::<usize>() as u128)
            .min(u64::MAX as u128) as u64;
        drop(picked);
        res.shrink(picked_bytes);
        let binding = source_binding(frame, node, since, since..end, phase, budget)?;
        let raw_bytes = (raw.capacity() as u128)
            .saturating_mul(std::mem::size_of::<(String, Column)>() as u128)
            .saturating_add(raw.iter().map(|(s, _)| s.capacity() as u128).sum::<u128>())
            .min(u64::MAX as u128) as u64;
        let raw_res = res.carve_retained(raw_bytes, "raw checkpoint bytes")?;
        let checkpoint = Checkpoint::with_raw_funded(binding, raw, raw_res)?;
        Ok(Some(checkpoint))
    } else {
        if dormant_mavp && end - since > keep {
            return Err(dormant_mavp_err());
        }
        let start = end - keep;
        if start < frame.origin() {
            let need_prior = frame.origin() - start;
            let Some(pcp) = prior_raw else {
                return Ok(None);
            };
            for (name, _col) in names.iter().zip(cols.iter()) {
                let Some(pcol) = pcp.raw.iter().find(|(n, _)| n == name).map(|(_, c)| c) else {
                    return Ok(None);
                };
                if pcol.len() < need_prior {
                    return Ok(None);
                }
            }
            let mut res = budget.try_reserve(0, "raw checkpoint bytes")?;
            let mut raw = try_alloc_exact_vec::<(String, Column)>(
                names.len(),
                &mut res,
                "raw checkpoint bytes",
            )?;
            for (name, col) in names.into_iter().zip(cols) {
                let pcol = pcp
                    .raw
                    .iter()
                    .find(|(n, _)| n == &name)
                    .map(|(_, c)| c)
                    .expect("validated prior column");
                let slice = Column::join_segments_funded(
                    &[
                        (pcol, pcol.len() - need_prior, pcol.len()),
                        (col, 0, rel_end),
                    ],
                    0,
                    &mut res,
                )?;
                let mut name_buf =
                    try_alloc_exact_string(name.len(), &mut res, "raw checkpoint bytes")?;
                name_buf.push_str(&name);
                raw.push((name_buf, slice));
            }
            let binding = source_binding(frame, node, since, since..end, phase, budget)?;
            let raw_bytes = (raw.capacity() as u128)
                .saturating_mul(std::mem::size_of::<(String, Column)>() as u128)
                .saturating_add(raw.iter().map(|(s, _)| s.capacity() as u128).sum::<u128>())
                .min(u64::MAX as u128) as u64;
            let raw_res = res.carve_retained(raw_bytes, "raw checkpoint bytes")?;
            let checkpoint = Checkpoint::with_raw_funded(binding, raw, raw_res)?;
            return Ok(Some(checkpoint));
        }
        let phys_start = start - frame.origin();
        let mut res = budget.try_reserve(0, "raw checkpoint bytes")?;
        let mut raw = try_alloc_exact_vec::<(String, Column)>(
            names.len(),
            &mut res,
            "raw checkpoint bytes",
        )?;
        for (name, col) in names.into_iter().zip(cols) {
            let slice = col.slice_funded(phys_start, rel_end, 0, &mut res)?;
            let mut name_buf =
                try_alloc_exact_string(name.len(), &mut res, "raw checkpoint bytes")?;
            name_buf.push_str(&name);
            raw.push((name_buf, slice));
        }
        let binding = source_binding(frame, node, since, start..end, phase, budget)?;
        let raw_bytes = (raw.capacity() as u128)
            .saturating_mul(std::mem::size_of::<(String, Column)>() as u128)
            .saturating_add(raw.iter().map(|(s, _)| s.capacity() as u128).sum::<u128>())
            .min(u64::MAX as u128) as u64;
        let raw_res = res.carve_retained(raw_bytes, "raw checkpoint bytes")?;
        let checkpoint = Checkpoint::with_raw_funded(binding, raw, raw_res)?;
        Ok(Some(checkpoint))
    }
}

/// Verify that `point` is still valid against `frame` (or rebind its schema key
/// if only numeric input dtypes changed compatibly).
pub(crate) fn rebind_boundary<'a>(
    frame: Frame<'_>,
    node: &Ast,
    since: usize,
    point: &'a Checkpoint,
) -> Result<Option<Cow<'a, Checkpoint>>> {
    let binding = point.binding();
    if binding.options != frame.options() || binding.history_start != since {
        return Ok(None);
    }
    let current_key = match frame.source() {
        Some(source) => source.key_for(node)?,
        None => key_for_data(frame.data(), node)?,
    };
    if let Some(source) = frame.source() {
        if !source.proves_binding(binding) {
            return Ok(None);
        }
    }
    if binding.key == current_key {
        return Ok(Some(Cow::Borrowed(point)));
    }
    if same_binding_lineage(&binding.key, &current_key) {
        let mut rebound_binding = binding.clone();
        rebound_binding.key = current_key;
        let rebound = point.with_binding(rebound_binding)?;
        return Ok(Some(Cow::Owned(rebound)));
    }
    Ok(None)
}

/// Replay a stateful checkpoint forward to absolute `end` (exclusive).
pub(crate) fn replay_state_to(
    frame: Frame<'_>,
    node: &Ast,
    from: &Checkpoint,
    end: usize,
    since: usize,
    marks: &[usize],
    budget: &MemoryBudget,
) -> ExecResult<Option<(Column, Checkpoint, Vec<Checkpoint>)>> {
    let Some(initial) = from.state.as_deref() else {
        return Ok(None);
    };
    let start = from.binding().covered.end;
    if end < start || end > frame.origin() + frame.height() {
        return Ok(None);
    }
    let captured = super::states::capture_directive(
        frame,
        node,
        start..end,
        marks,
        Some(initial),
        budget,
    )?;
    let Some(end_state) = captured.state else {
        return Ok(None);
    };
    let phase = if end < frame.origin() + frame.height() {
        CheckpointPhase::Closed
    } else {
        CheckpointPhase::Forming
    };
    let end_cp = checkpoint_for_state(frame, node, since, end_state, phase, budget)?;
    let mut anchors = Vec::with_capacity(captured.marks.len());
    for (_, mark_state) in captured.marks {
        anchors.push(checkpoint_for_state(
            frame,
            node,
            since,
            mark_state,
            CheckpointPhase::Closed,
            budget,
        )?);
    }
    Ok(Some((captured.values, end_cp, anchors)))
}
