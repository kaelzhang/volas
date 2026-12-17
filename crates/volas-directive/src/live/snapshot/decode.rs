//! Section decoders and primitive little-endian readers for the `VOLASCT1` envelope.

use std::collections::HashSet;
use std::sync::Arc;

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{
    Column, DType, DataFrame, IndexKind, MemoryBudget, NanPolicy, Result, SeededHashMap, VolasError,
};

use super::super::generation::{GenerationSpan, SourceGeneration, SourceHistory};
use super::super::lead::{HistoryCompat, Lead};
use super::super::state_buffer::CarriedState;
use super::super::window::WindowState;
use super::super::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, ComputedMeta, ServiceError,
};
use super::{binding_err, column_digest, history_err, malformed};

pub(super) struct DecodedCoords {
    pub(super) origin: usize,
    pub(super) stale_by_write: bool,
    pub(super) lead_rows: usize,
    pub(super) window: Option<WindowState>,
}

pub(super) fn preflight_frame_binding(
    bytes: &[u8],
    expected_height: usize,
    columns: &[(&str, DType)],
    expected_index_kind: u8,
    expected_index_name: Option<&str>,
    expected_index_tz: Option<&str>,
) -> std::result::Result<(), ServiceError> {
    let mut cursor = bytes;
    let height = read_usize(&mut cursor).map_err(|_| malformed())?;
    let width = read_usize(&mut cursor).map_err(|_| malformed())?;
    if height != expected_height || width != columns.len() {
        return Err(binding_err(""));
    }
    for &(actual_name, actual_dtype) in columns {
        let name = read_str(&mut cursor).map_err(|_| malformed())?;
        let dtype_name = read_str(&mut cursor).map_err(|_| malformed())?;
        let _is_computed = read_bool(&mut cursor).map_err(|_| malformed())?;
        let _expected_digest = read_u64(&mut cursor).map_err(|_| malformed())?;
        let Some(dtype) = DType::from_name(dtype_name) else {
            return Err(malformed());
        };
        if name != actual_name || dtype != actual_dtype {
            return Err(binding_err(actual_name.to_owned()));
        }
    }
    let idx_tag = read_u8(&mut cursor).map_err(|_| malformed())?;
    let idx_name = read_opt_str(&mut cursor).map_err(|_| malformed())?;
    if idx_name != expected_index_name || idx_tag != expected_index_kind {
        return Err(binding_err(""));
    }
    if idx_tag == 3 {
        let tz_name = read_str(&mut cursor).map_err(|_| malformed())?;
        if Some(tz_name) != expected_index_tz {
            return Err(binding_err(""));
        }
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(())
}

pub(super) fn validate_frame_binding(
    data: &DataFrame,
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<HashSet<String>, ServiceError> {
    let mut cursor = bytes;
    let height = read_usize(&mut cursor).map_err(|_| malformed())?;
    let width = read_usize(&mut cursor).map_err(|_| malformed())?;
    if height != data.height() || width != data.width() {
        return Err(binding_err(""));
    }
    let mut expected_computed = HashSet::new();
    for (actual_name, actual_col) in data.names().iter().zip(data.columns()) {
        let name = read_str(&mut cursor).map_err(|_| malformed())?;
        let dtype_name = read_str(&mut cursor).map_err(|_| malformed())?;
        let is_computed = read_bool(&mut cursor).map_err(|_| malformed())?;
        let expected_digest = read_u64(&mut cursor).map_err(|_| malformed())?;
        let Some(dtype) = DType::from_name(dtype_name) else {
            return Err(malformed());
        };
        if name != actual_name.as_str() || dtype != actual_col.dtype() {
            return Err(binding_err(actual_name.clone()));
        }
        let actual_digest = column_digest(actual_col);
        if actual_digest != expected_digest {
            return Err(binding_err(actual_name.clone()));
        }
        if is_computed {
            expected_computed.insert(actual_name.clone());
        }
    }
    let _ = budget;
    let idx_tag = read_u8(&mut cursor).map_err(|_| malformed())?;
    let idx_name = read_opt_str(&mut cursor).map_err(|_| malformed())?;
    let actual_index = data.index();
    if idx_name != actual_index.name() {
        return Err(binding_err(""));
    }
    match (idx_tag, actual_index.kind()) {
        (0, IndexKind::Range { .. } | IndexKind::IntRange(_))
        | (1, IndexKind::Int64(_))
        | (2, IndexKind::Str(_)) => {}
        (3, IndexKind::Datetime(_, tz)) => {
            let tz_name = read_str(&mut cursor).map_err(|_| malformed())?;
            if tz_name != tz.name() {
                return Err(binding_err(""));
            }
        }
        _ => return Err(binding_err("")),
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(expected_computed)
}

pub(super) fn decode_coordinates(bytes: &[u8]) -> std::result::Result<DecodedCoords, ServiceError> {
    let mut cursor = bytes;
    let origin = read_usize(&mut cursor).map_err(|_| malformed())?;
    let stale_by_write = read_bool(&mut cursor).map_err(|_| malformed())?;
    let lead_rows = read_usize(&mut cursor).map_err(|_| malformed())?;
    let has_window = read_bool(&mut cursor).map_err(|_| malformed())?;
    let window = if has_window {
        let win = read_usize(&mut cursor).map_err(|_| malformed())?;
        let lookback = read_usize(&mut cursor).map_err(|_| malformed())?;
        let count = read_usize(&mut cursor).map_err(|_| malformed())?;
        let mut declared = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            declared.push(read_str(&mut cursor).map_err(|_| malformed())?.to_owned());
        }
        Some(WindowState::restored(win, lookback, declared).map_err(|_| malformed())?)
    } else {
        None
    };
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(DecodedCoords {
        origin,
        stale_by_write,
        lead_rows,
        window,
    })
}

pub(super) fn decode_source_history(
    bytes: &[u8],
) -> std::result::Result<SourceHistory, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    let mut spans = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let start = read_usize(&mut cursor).map_err(|_| malformed())?;
        let end = read_usize(&mut cursor).map_err(|_| malformed())?;
        let w0 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w1 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w2 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let generation = SourceGeneration::from_words([w0, w1, w2]).map_err(|_| malformed())?;
        spans.push(GenerationSpan {
            rows: start..end,
            generation,
        });
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(SourceHistory { spans })
}

pub(super) fn decode_lead_columns(
    data: &DataFrame,
    computed_names: &HashSet<String>,
    lead_rows: usize,
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<Option<Lead>, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    if lead_rows == 0 && count != 0 {
        return Err(malformed());
    }
    let mut cols: SeededHashMap<String, Column> = SeededHashMap::default();
    for _ in 0..count {
        let name = read_str(&mut cursor).map_err(|_| malformed())?;
        let col_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
        if computed_names.contains(name) || !data.has_column(name) || cols.contains_key(name) {
            return Err(history_err(name));
        }
        let col = Column::decode_record(col_bytes, budget).map_err(|err| match err {
            VolasError::Memory(_) => ServiceError::Core(err),
            _ => malformed(),
        })?;
        if col.len() != lead_rows {
            return Err(history_err(name));
        }
        let data_col = data.column(name)?;
        let mut compat = HistoryCompat::of(data_col);
        compat.admit(&col).map_err(|_| binding_err(name))?;
        cols.insert(name.to_owned(), col);
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    if lead_rows > 0 && cols.is_empty() {
        budget.check_transient(
            lead_rows,
            (lead_rows as u128).saturating_mul(8),
            "lead rows",
        )?;
        return Ok(Some(Lead::new(cols, lead_rows)));
    }
    if lead_rows == 0 {
        Ok(None)
    } else {
        Ok(Some(Lead::new(cols, lead_rows)))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_computed_entries(
    data: &DataFrame,
    expected_computed: &HashSet<String>,
    source_history: &SourceHistory,
    lead: Option<&Lead>,
    origin: usize,
    stale_by_write: bool,
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<SeededHashMap<Arc<str>, ComputedMeta>, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    if count != expected_computed.len() {
        return Err(malformed());
    }
    let height = data.height();
    let held_end = origin + height;
    let data_names: HashSet<&str> = data
        .names()
        .iter()
        .map(String::as_str)
        .filter(|n| !expected_computed.contains(*n))
        .collect();

    let mut out: SeededHashMap<Arc<str>, ComputedMeta> = SeededHashMap::default();
    let mut scope = budget.scope();
    let workspace = scope.workspace("restored computed anchors");

    for _ in 0..count {
        let entry_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
        let mut ec = entry_bytes;
        let name = read_str(&mut ec).map_err(|_| malformed())?;
        if !expected_computed.contains(name) || out.contains_key(name) {
            return Err(binding_err(name));
        }
        let binding_key: Arc<str> = read_str(&mut ec).map_err(|_| malformed())?.into();
        let options = decode_options(&mut ec)?;
        let valid_rows = read_usize(&mut ec).map_err(|_| malformed())?;
        let since = read_usize(&mut ec).map_err(|_| malformed())?;
        let first_present = if read_bool(&mut ec).map_err(|_| malformed())? {
            Some(read_usize(&mut ec).map_err(|_| malformed())?)
        } else {
            None
        };
        if valid_rows > height || since > origin {
            return Err(history_err(name));
        }
        if first_present.is_some_and(|at| at < since || at >= held_end) {
            return Err(history_err(name));
        }

        let parsed = crate::parse(name).map_err(|_| binding_err(name))?;
        let directive = crate::bind::bind_frame_resolved(&parsed, &|candidate| {
            data_names
                .get(candidate)
                .copied()
                .or_else(|| {
                    data_names
                        .iter()
                        .copied()
                        .find(|actual| super::super::namespace::data_identity(actual) == candidate)
                })
                .map(str::to_owned)
        })
        .map_err(|_| binding_err(name))?;
        if crate::stringify(&directive) != name {
            return Err(binding_err(name));
        }
        if let Some(expected_dtype) = expected_output_dtype(directive.node(), data) {
            let actual_dtype = data.column(name).map_err(|_| binding_err(name))?.dtype();
            let neg_stale_ok = stale_by_write
                && matches!(
                    directive.node(),
                    crate::types::Node::Unary {
                        op: crate::types::UnaryOp::Neg,
                        ..
                    }
                )
                && matches!(actual_dtype, DType::I64 | DType::F64)
                && matches!(expected_dtype, DType::I64 | DType::F64);
            if actual_dtype != expected_dtype && !neg_stale_ok {
                return Err(binding_err(name));
            }
        }
        let reach = crate::lookback::reach(&directive);

        let end = origin + valid_rows;
        let decode_frame = crate::operands::Frame::new(data).with_origin(origin).with_options(options);
        let state = decode_opt_endpoint(
            &mut ec,
            &directive,
            options,
            &binding_key,
            since,
            end,
            valid_rows > 0,
            source_history,
            origin,
            height,
            name,
            decode_frame,
            &mut scope,
        )?;
        let state_before_last = decode_opt_endpoint(
            &mut ec,
            &directive,
            options,
            &binding_key,
            since,
            end.saturating_sub(1),
            valid_rows > 1 && state.is_some(),
            source_history,
            origin,
            height,
            name,
            decode_frame,
            &mut scope,
        )?;
        let checkpoint = decode_opt_checkpoint(
            &mut ec,
            &directive,
            reach,
            options,
            &binding_key,
            since,
            stale_by_write,
            source_history,
            expected_computed,
            lead,
            origin,
            height,
            name,
            decode_frame,
            &mut scope,
        )?;
        let pending = decode_opt_checkpoint(
            &mut ec,
            &directive,
            reach,
            options,
            &binding_key,
            since,
            stale_by_write,
            source_history,
            expected_computed,
            lead,
            origin,
            height,
            name,
            decode_frame,
            &mut scope,
        )?;
        let anchor_count = read_usize(&mut ec).map_err(|_| malformed())?;
        let mut anchors_vec = Vec::with_capacity(anchor_count.min(256));
        let mut prev_at: Option<usize> = None;
        for _ in 0..anchor_count {
            let cp_bytes = read_slice(&mut ec).map_err(|_| malformed())?;
            let cp = decode_checkpoint(
                cp_bytes,
                &directive,
                reach,
                options,
                &binding_key,
                since,
                stale_by_write,
                source_history,
                expected_computed,
                lead,
                origin,
                height,
                name,
                decode_frame,
                &mut scope,
            )?;
            if prev_at.is_some_and(|p| cp.at <= p) {
                return Err(history_err(name));
            }
            prev_at = Some(cp.at);
            anchors_vec.push(cp);
        }
        let lost = decode_opt_error(&mut ec)?;
        if !ec.is_empty() {
            return Err(malformed());
        }
        if checkpoint.is_some() && lost.is_some() {
            return Err(history_err(name));
        }

        let mut meta = ComputedMeta::new(
            Arc::new(directive),
            reach,
            options,
            binding_key,
            since,
            valid_rows,
        );
        meta.set_first_present(first_present);
        meta.attach_endpoints(state, state_before_last);
        meta.checkpoint = checkpoint.map(Arc::new);
        meta.pending = pending.map(Arc::new);
        meta.anchors = Anchors::from_checkpoints(anchors_vec, &workspace)?;
        meta.lost = lost;
        out.insert(Arc::from(name), meta);
    }

    if !cursor.is_empty() {
        return Err(malformed());
    }
    scope.commit();
    Ok(out)
}

fn decode_options(cursor: &mut &[u8]) -> std::result::Result<IndicatorOptions, ServiceError> {
    let nan = read_u8(cursor).map_err(|_| malformed())?;
    let rec = read_u8(cursor).map_err(|_| malformed())?;
    let win = read_u8(cursor).map_err(|_| malformed())?;
    let nan_policy = NanPolicy::from_code(nan).ok_or_else(malformed)?;
    let recursive_clock = Clock::from_code(rec).ok_or_else(malformed)?;
    let window_clock = Clock::from_code(win).ok_or_else(malformed)?;
    Ok(IndicatorOptions {
        nan_policy,
        recursive_clock,
        window_clock,
    })
}

fn decode_binding(bytes: &[u8]) -> std::result::Result<CheckpointBinding, ServiceError> {
    let mut cursor = bytes;
    let key: Arc<str> = read_str(&mut cursor).map_err(|_| malformed())?.into();
    let options = decode_options(&mut cursor)?;
    let history_start = read_usize(&mut cursor).map_err(|_| malformed())?;
    let cov_start = read_usize(&mut cursor).map_err(|_| malformed())?;
    let cov_end = read_usize(&mut cursor).map_err(|_| malformed())?;
    let forming = read_bool(&mut cursor).map_err(|_| malformed())?;
    let gen_count = read_usize(&mut cursor).map_err(|_| malformed())?;
    let mut generations = Vec::with_capacity(gen_count.min(256));
    for _ in 0..gen_count {
        let s = read_usize(&mut cursor).map_err(|_| malformed())?;
        let e = read_usize(&mut cursor).map_err(|_| malformed())?;
        let w0 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w1 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w2 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let generation = SourceGeneration::from_words([w0, w1, w2]).map_err(|_| malformed())?;
        generations.push(GenerationSpan {
            rows: s..e,
            generation,
        });
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(CheckpointBinding {
        key,
        options,
        history_start,
        covered: cov_start..cov_end,
        phase: if forming {
            CheckpointPhase::Forming
        } else {
            CheckpointPhase::Closed
        },
        generations,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_opt_endpoint(
    cursor: &mut &[u8],
    directive: &crate::types::Ast,
    options: IndicatorOptions,
    binding_key: &str,
    since: usize,
    expected_end: usize,
    allowed: bool,
    source_history: &SourceHistory,
    origin: usize,
    height: usize,
    name: &str,
    frame: crate::operands::Frame<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<Option<(Arc<CarriedState>, CheckpointBinding)>, ServiceError> {
    if !read_bool(cursor).map_err(|_| malformed())? {
        return Ok(None);
    }
    if !allowed {
        return Err(history_err(name));
    }
    let b_bytes = read_slice(cursor).map_err(|_| malformed())?;
    let s_bytes = read_slice(cursor).map_err(|_| malformed())?;
    let binding = decode_binding(b_bytes)?;
    if !binding.same_history(binding_key, options, since)
        || binding.covered.end != expected_end
        || !binding.fits_frame(origin, height)
        || !source_history.proves(&binding)
    {
        return Err(history_err(name));
    }
    let state = CarriedState::decode(directive, options, s_bytes, Some(frame), budget)
        .map_err(|_| history_err(name))?;
    if state.next_row() != expected_end {
        return Err(history_err(name));
    }
    Ok(Some((Arc::new(state), binding)))
}

#[allow(clippy::too_many_arguments)]
fn decode_opt_checkpoint(
    cursor: &mut &[u8],
    directive: &crate::types::Ast,
    reach: crate::lookback::Reach,
    options: IndicatorOptions,
    binding_key: &str,
    since: usize,
    stale_by_write: bool,
    source_history: &SourceHistory,
    expected_computed: &HashSet<String>,
    lead: Option<&Lead>,
    origin: usize,
    height: usize,
    name: &str,
    frame: crate::operands::Frame<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<Option<Checkpoint>, ServiceError> {
    if !read_bool(cursor).map_err(|_| malformed())? {
        return Ok(None);
    }
    let cp_bytes = read_slice(cursor).map_err(|_| malformed())?;
    decode_checkpoint(
        cp_bytes,
        directive,
        reach,
        options,
        binding_key,
        since,
        stale_by_write,
        source_history,
        expected_computed,
        lead,
        origin,
        height,
        name,
        frame,
        budget,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn decode_checkpoint(
    bytes: &[u8],
    directive: &crate::types::Ast,
    reach: crate::lookback::Reach,
    options: IndicatorOptions,
    binding_key: &str,
    since: usize,
    stale_by_write: bool,
    source_history: &SourceHistory,
    expected_computed: &HashSet<String>,
    lead: Option<&Lead>,
    origin: usize,
    height: usize,
    name: &str,
    frame: crate::operands::Frame<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<Checkpoint, ServiceError> {
    let mut cursor = bytes;
    let b_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
    let binding = decode_binding(b_bytes)?;
    let same_key = binding.key.as_ref() == binding_key
        || (stale_by_write
            && crate::exec_resume::history::same_binding_lineage(binding_key, &binding.key));
    if !same_key
        || binding.options != options
        || binding.history_start != since
        || !binding.valid_extent()
        || !binding.fits_frame(origin, height)
        || !source_history.proves(&binding)
    {
        return Err(history_err(name));
    }
    let is_stateful = read_bool(&mut cursor).map_err(|_| malformed())?;
    let cp = if is_stateful {
        let s_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
        let state = CarriedState::decode(directive, options, s_bytes, Some(frame), budget)
            .map_err(|_| history_err(name))?;
        Checkpoint::with_state(binding, Arc::new(state)).map_err(|_| history_err(name))?
    } else {
        let carries_state = crate::exec_resume::states::can_carry(directive, options);
        if reach.lookback == 0 && !carries_state {
            return Err(history_err(name));
        }
        let mut expected_raw = Vec::new();
        crate::exec_resume::history::input_names(directive.node(), &mut expected_raw);
        expected_raw.sort();
        expected_raw.dedup();

        let raw_count = read_usize(&mut cursor).map_err(|_| malformed())?;
        if raw_count != expected_raw.len() {
            return Err(history_err(name));
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(raw_count);
        let mut raw = Vec::with_capacity(raw_count);
        let data = frame.data();
        for _ in 0..raw_count {
            let col_name = read_str(&mut cursor).map_err(|_| malformed())?;
            let col_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
            if expected_raw
                .binary_search_by(|n| n.as_str().cmp(col_name))
                .is_err()
                || !seen.insert(col_name)
                || expected_computed.contains(col_name)
                || !data.has_column(col_name)
            {
                return Err(history_err(name));
            }
            let col = Column::decode_record(col_bytes, budget).map_err(|err| match err {
                VolasError::Memory(_) => ServiceError::Core(err),
                _ => malformed(),
            })?;
            if carries_state {
                if col.len() != binding.covered.len() {
                    return Err(history_err(name));
                }
            } else if col.len()
                > binding
                    .covered
                    .len()
                    .min(crate::exec_resume::history::raw_checkpoint_limit(directive))
            {
                return Err(history_err(name));
            }
            let data_col = data.column(col_name)?;
            let mut compat = HistoryCompat::of(data_col);
            if let Some(lead_col) = lead.and_then(|l| l.column(col_name)) {
                compat.admit(lead_col).map_err(|_| history_err(name))?;
            }
            compat.admit(&col).map_err(|_| history_err(name))?;
            raw.push((col_name.to_owned(), col));
        }
        let raw_key = crate::exec_resume::history::checkpoint_key(directive, |col_name| {
            raw.iter()
                .find(|(n, _)| n == col_name)
                .map(|(_, c)| c.dtype())
        })
        .map_err(|_| history_err(name))?;
        if raw_key.as_ref() != binding.key.as_ref() {
            return Err(history_err(name));
        }
        Checkpoint::with_raw(binding, raw).map_err(|_| history_err(name))?
    };
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(cp)
}

fn expected_output_dtype(node: &crate::types::BoundNode, data: &DataFrame) -> Option<DType> {
    use crate::types::{Node, Number, Op, UnaryOp};
    match node {
        Node::Data(col) | Node::Name(col) => data.column(col).ok().map(Column::dtype),
        Node::Scalar(Number::Int(_)) => Some(DType::I64),
        Node::Scalar(Number::Float(_)) => Some(DType::F64),
        Node::Command(cmd) => Some(cmd.args.spec.output_dtype()),
        Node::Unary { op: UnaryOp::Not, .. } => Some(DType::Bool),
        Node::Unary { op: UnaryOp::Neg, operand } => {
            let inner = expected_output_dtype(operand, data)?;
            Some(if inner.is_float() { DType::F64 } else { DType::I64 })
        }
        Node::Binary { op, .. } => match op {
            Op::Add | Op::Sub | Op::Mul | Op::Div => Some(DType::F64),
            Op::Lt
            | Op::Le
            | Op::Eq
            | Op::Ne
            | Op::Ge
            | Op::Gt
            | Op::CrossUp
            | Op::CrossDown
            | Op::Cross
            | Op::And
            | Op::Or
            | Op::Xor => Some(DType::Bool),
        },
    }
}

fn decode_opt_error(cursor: &mut &[u8]) -> std::result::Result<Option<VolasError>, ServiceError> {
    if !read_bool(cursor).map_err(|_| malformed())? {
        return Ok(None);
    }
    let tag = read_u8(cursor).map_err(|_| malformed())?;
    let msg = read_str(cursor).map_err(|_| malformed())?.to_owned();
    let err = match tag {
        1 => VolasError::Value(msg),
        2 => VolasError::DType(msg),
        3 => VolasError::Shape(msg),
        4 => VolasError::Index(msg),
        5 => VolasError::Directive(msg),
        6 => VolasError::Overflow(msg),
        7 => VolasError::PrecisionLoss(msg),
        8 => VolasError::ColumnNotFound(msg),
        _ => return Err(malformed()),
    };
    Ok(Some(err))
}

pub(super) fn read_u8(cursor: &mut &[u8]) -> Result<u8> {
    let (&b, rest) = cursor
        .split_first()
        .ok_or_else(|| VolasError::Value("truncated record".into()))?;
    *cursor = rest;
    Ok(b)
}

fn read_bool(cursor: &mut &[u8]) -> Result<bool> {
    match read_u8(cursor)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(VolasError::Value("invalid boolean byte".into())),
    }
}

fn read_u64(cursor: &mut &[u8]) -> Result<u64> {
    if cursor.len() < 8 {
        return Err(VolasError::Value("truncated u64".into()));
    }
    let (head, rest) = cursor.split_at(8);
    *cursor = rest;
    Ok(u64::from_le_bytes(head.try_into().expect("8 bytes")))
}

fn read_usize(cursor: &mut &[u8]) -> Result<usize> {
    usize::try_from(read_u64(cursor)?).map_err(|_| VolasError::Value("usize overflow".into()))
}

pub(super) fn read_slice<'a>(cursor: &mut &'a [u8]) -> Result<&'a [u8]> {
    let len = read_usize(cursor)?;
    if cursor.len() < len {
        return Err(VolasError::Value("truncated slice".into()));
    }
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    Ok(head)
}

fn read_str<'a>(cursor: &mut &'a [u8]) -> Result<&'a str> {
    let bytes = read_slice(cursor)?;
    std::str::from_utf8(bytes).map_err(|_| VolasError::Value("invalid UTF-8".into()))
}

fn read_opt_str<'a>(cursor: &mut &'a [u8]) -> Result<Option<&'a str>> {
    if read_bool(cursor)? {
        read_str(cursor).map(Some)
    } else {
        Ok(None)
    }
}
