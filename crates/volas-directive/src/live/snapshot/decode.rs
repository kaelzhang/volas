//! Section decoders and primitive little-endian readers for the `VOLASCT1` envelope.

use std::sync::Arc;

use volas_compute::{Clock, IndicatorOptions};
use volas_core::materialization::{AdmittedHashMap, AdmittedHashSet};
use volas_core::{
    Column, DType, DataFrame, IndexKind, MemoryBudget, NanPolicy, Result, SeededHashBuilder,
    VolasError,
};

use super::super::generation::{GenerationSpan, SourceGeneration, SourceHistory};
use super::super::lead::{HistoryCompat, Lead};
use super::super::state_buffer::CarriedState;
use super::super::window::WindowState;
use super::super::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, ComputedMeta, ServiceError,
};
use super::{
    binding_err, column_digest, history_err, malformed, ContinuationIndexKind,
};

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
    expected_index_kind: ContinuationIndexKind,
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
    let idx_kind = read_u8(&mut cursor)
        .ok()
        .and_then(ContinuationIndexKind::from_tag)
        .ok_or_else(malformed)?;
    let idx_name = read_opt_str(&mut cursor).map_err(|_| malformed())?;
    if idx_name != expected_index_name || idx_kind != expected_index_kind {
        return Err(binding_err(""));
    }
    if idx_kind == ContinuationIndexKind::Datetime {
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
) -> std::result::Result<AdmittedHashSet<String>, ServiceError> {
    let mut cursor = bytes;
    let height = read_usize(&mut cursor).map_err(|_| malformed())?;
    let width = read_usize(&mut cursor).map_err(|_| malformed())?;
    if height != data.height() || width != data.width() {
        return Err(binding_err(""));
    }
    let mut scope = budget.scope();
    let mut sink = scope.sink("frame binding metadata");
    let mut expected_computed = sink.hash_set::<String, SeededHashBuilder>(0)?;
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
            expected_computed.try_insert(actual_name.clone(), &mut sink)?;
        }
    }
    let idx_kind = read_u8(&mut cursor)
        .ok()
        .and_then(ContinuationIndexKind::from_tag)
        .ok_or_else(malformed)?;
    let idx_name = read_opt_str(&mut cursor).map_err(|_| malformed())?;
    let actual_index = data.index();
    if idx_name != actual_index.name()
        || idx_kind != ContinuationIndexKind::from_index_kind(actual_index.kind())
    {
        return Err(binding_err(""));
    }
    if let IndexKind::Datetime(_, tz) = actual_index.kind() {
        let tz_name = read_str(&mut cursor).map_err(|_| malformed())?;
        if tz_name != tz.name() {
            return Err(binding_err(""));
        }
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    drop(sink);
    scope.commit();
    Ok(expected_computed)
}

pub(super) fn decode_coordinates(
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<DecodedCoords, ServiceError> {
    let mut cursor = bytes;
    let origin = read_usize(&mut cursor).map_err(|_| malformed())?;
    let stale_by_write = read_bool(&mut cursor).map_err(|_| malformed())?;
    let lead_rows = read_usize(&mut cursor).map_err(|_| malformed())?;
    let has_window = read_bool(&mut cursor).map_err(|_| malformed())?;
    let window = if has_window {
        let win = read_usize(&mut cursor).map_err(|_| malformed())?;
        let lookback = read_usize(&mut cursor).map_err(|_| malformed())?;
        let count = read_usize(&mut cursor).map_err(|_| malformed())?;
        let mut scope = budget.scope();
        let mut sink = scope.sink("decoded window declarations");
        let mut declared = sink.vec::<String>(count.min(1024))?;
        for _ in 0..count {
            declared.try_push(read_str(&mut cursor).map_err(|_| malformed())?.to_owned(), &mut sink)?;
        }
        let state = WindowState::restored_admitted(win, lookback, declared, &mut sink)
            .map_err(|err| match err {
                VolasError::Memory(_) => ServiceError::Core(err),
                _ => malformed(),
            })?;
        drop(sink);
        scope.commit();
        Some(state)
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
    budget: &mut MemoryBudget,
) -> std::result::Result<SourceHistory, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    let mut scope = budget.scope();
    let mut sink = scope.sink("decoded source history");
    let mut spans = sink.vec::<GenerationSpan>(count.min(1024))?;
    for _ in 0..count {
        let start = read_usize(&mut cursor).map_err(|_| malformed())?;
        let end = read_usize(&mut cursor).map_err(|_| malformed())?;
        let w0 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w1 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w2 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let generation = SourceGeneration::from_words([w0, w1, w2]).map_err(|_| malformed())?;
        spans.try_push(
            GenerationSpan {
                rows: start..end,
                generation,
            },
            &mut sink,
        )?;
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    drop(sink);
    scope.commit();
    Ok(SourceHistory { spans })
}

pub(super) fn decode_lead_columns(
    data: &DataFrame,
    computed_names: &AdmittedHashSet<String>,
    lead_rows: usize,
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<Option<Lead>, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    if lead_rows == 0 && count != 0 {
        return Err(malformed());
    }
    let (mut cols, mut seen_names) = {
        let mut scope = budget.scope();
        let pair = {
            let mut sink = scope.sink("decoded lead columns");
            let cols = sink.hash_map::<String, Column, SeededHashBuilder>(count.min(1024))?;
            let seen = sink.hash_set::<String, SeededHashBuilder>(count.min(1024))?;
            (cols, seen)
        };
        scope.commit();
        pair
    };
    for _ in 0..count {
        let name = read_str(&mut cursor).map_err(|_| malformed())?;
        let col_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
        let inserted = {
            let mut scope = budget.scope();
            let ok = {
                let mut sink = scope.sink("decoded lead columns");
                !computed_names.contains(name)
                    && data.has_column(name)
                    && seen_names.try_insert(name.to_owned(), &mut sink)?
            };
            scope.commit();
            ok
        };
        if !inserted {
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
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("decoded lead columns");
            cols.try_insert(name.to_owned(), col, &mut sink)?;
        }
        scope.commit();
    }
    drop(seen_names);
    if !cursor.is_empty() {
        return Err(malformed());
    }
    if lead_rows == 0 {
        return Ok(None);
    }
    let mut scope = budget.scope();
    let lead = {
        let mut sink = scope.sink("decoded lead columns");
        Lead::new_in(cols, lead_rows, &mut sink)?
    };
    scope.commit();
    Ok(Some(lead))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_computed_entries(
    data: &DataFrame,
    expected_computed: &AdmittedHashSet<String>,
    source_history: &SourceHistory,
    lead: Option<&Lead>,
    origin: usize,
    stale_by_write: bool,
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<AdmittedHashMap<Arc<str>, ComputedMeta>, ServiceError> {
    let mut cursor = bytes;
    let count = read_usize(&mut cursor).map_err(|_| malformed())?;
    if count != expected_computed.len() {
        return Err(malformed());
    }
    let height = data.height();
    let held_end = origin + height;
    let (data_names, mut out, mut seen) = {
        let mut scope = budget.scope();
        let triple = {
            let mut sink = scope.sink("decoded computed entries");
            let mut data_names = sink.hash_set::<&str, SeededHashBuilder>(data.width())?;
            for name in data.names() {
                if !expected_computed.contains(name.as_str()) {
                    data_names.try_insert(name.as_str(), &mut sink)?;
                }
            }
            let out =
                sink.hash_map::<Arc<str>, ComputedMeta, SeededHashBuilder>(count.min(1024))?;
            let seen = sink.hash_set::<String, SeededHashBuilder>(count.min(1024))?;
            (data_names, out, seen)
        };
        scope.commit();
        triple
    };

    for _ in 0..count {
        let entry_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
        let mut ec = entry_bytes;
        let name = read_str(&mut ec).map_err(|_| malformed())?;
        let inserted = {
            let mut scope = budget.scope();
            let ok = {
                let mut sink = scope.sink("decoded computed entries");
                expected_computed.contains(name)
                    && seen.try_insert(name.to_owned(), &mut sink)?
            };
            scope.commit();
            ok
        };
        if !inserted {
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
        if let Some(expected_dtype) = crate::element::node_output_dtype(directive.node(), data) {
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
        if since < origin && lead.is_some_and(|l| l.len() > 0 && l.is_empty_columns()) {
            let mut inputs = Vec::new();
            crate::exec_resume::history::input_names(directive.node(), &mut inputs);
            if inputs.iter().any(|col| data_names.contains(col.as_str())) {
                return Err(malformed());
            }
        }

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
            budget,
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
            budget,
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
            budget,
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
            budget,
        )?;
        let anchor_count = read_usize(&mut ec).map_err(|_| malformed())?;
        if anchor_count != 0 {
            return Err(malformed());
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
        {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("decoded computed entries");
                meta.checkpoint = checkpoint.map(|cp| sink.arc(cp)).transpose()?;
                meta.pending = pending.map(|cp| sink.arc(cp)).transpose()?;
                meta.anchors = Anchors::default();
                meta.lost = lost;
                out.try_insert(Arc::from(name), meta, &mut sink)?;
            }
            scope.commit();
        }
    }
    drop(seen);
    drop(data_names);

    if !cursor.is_empty() {
        return Err(malformed());
    }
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

fn decode_binding(
    bytes: &[u8],
    budget: &mut MemoryBudget,
) -> std::result::Result<CheckpointBinding, ServiceError> {
    let mut cursor = bytes;
    let key: Arc<str> = read_str(&mut cursor).map_err(|_| malformed())?.into();
    let options = decode_options(&mut cursor)?;
    let history_start = read_usize(&mut cursor).map_err(|_| malformed())?;
    let cov_start = read_usize(&mut cursor).map_err(|_| malformed())?;
    let cov_end = read_usize(&mut cursor).map_err(|_| malformed())?;
    let forming = read_bool(&mut cursor).map_err(|_| malformed())?;
    let gen_count = read_usize(&mut cursor).map_err(|_| malformed())?;
    let mut scope = budget.scope();
    let mut sink = scope.sink("decoded binding generations");
    let mut generations = sink.vec::<GenerationSpan>(gen_count.min(256))?;
    for _ in 0..gen_count {
        let s = read_usize(&mut cursor).map_err(|_| malformed())?;
        let e = read_usize(&mut cursor).map_err(|_| malformed())?;
        let w0 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w1 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let w2 = read_u64(&mut cursor).map_err(|_| malformed())?;
        let generation = SourceGeneration::from_words([w0, w1, w2]).map_err(|_| malformed())?;
        generations.try_push(
            GenerationSpan {
                rows: s..e,
                generation,
            },
            &mut sink,
        )?;
    }
    if !cursor.is_empty() {
        return Err(malformed());
    }
    let (generations, _owner) = generations.into_parts();
    drop(_owner);
    drop(sink);
    scope.commit();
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
    let binding = decode_binding(b_bytes, budget)?;
    if !binding.same_history(binding_key, options, since)
        || binding.covered.end != expected_end
        || !binding.fits_frame(origin, height)
        || !source_history.proves(&binding)
    {
        return Err(history_err(name));
    }
    let state = CarriedState::decode(directive, options, s_bytes, Some(frame), budget)
        .map_err(|err| match err {
            VolasError::Memory(_) => ServiceError::Core(err),
            _ => history_err(name),
        })?;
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
    expected_computed: &AdmittedHashSet<String>,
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
    expected_computed: &AdmittedHashSet<String>,
    lead: Option<&Lead>,
    origin: usize,
    height: usize,
    name: &str,
    frame: crate::operands::Frame<'_>,
    budget: &mut MemoryBudget,
) -> std::result::Result<Checkpoint, ServiceError> {
    let mut cursor = bytes;
    let b_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
    let binding = decode_binding(b_bytes, budget)?;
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
            .map_err(|err| match err {
                VolasError::Memory(_) => ServiceError::Core(err),
                _ => history_err(name),
            })?;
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
        let (mut seen, mut raw) = {
            let mut scope = budget.scope();
            let pair = {
                let mut sink = scope.sink("decoded raw checkpoint");
                let seen = sink.hash_set::<&str, SeededHashBuilder>(raw_count)?;
                let raw = sink.vec::<(String, Column)>(raw_count)?;
                (seen, raw)
            };
            scope.commit();
            pair
        };
        let data = frame.data();
        for _ in 0..raw_count {
            let col_name = read_str(&mut cursor).map_err(|_| malformed())?;
            let col_bytes = read_slice(&mut cursor).map_err(|_| malformed())?;
            let valid_name = expected_raw
                .binary_search_by(|n| n.as_str().cmp(col_name))
                .is_ok()
                && !expected_computed.contains(col_name)
                && data.has_column(col_name);
            let inserted = if valid_name {
                let mut scope = budget.scope();
                let ok = {
                    let mut sink = scope.sink("decoded raw checkpoint");
                    seen.try_insert(col_name, &mut sink)?
                };
                scope.commit();
                ok
            } else {
                false
            };
            if !inserted {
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
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("decoded raw checkpoint");
                raw.try_push((col_name.to_owned(), col), &mut sink)?;
            }
            scope.commit();
        }
        drop(seen);
        let raw_key = crate::exec_resume::history::checkpoint_key(directive, |col_name| {
            raw.as_slice()
                .iter()
                .find(|(n, _)| n == col_name)
                .map(|(_, c)| c.dtype())
        })
        .map_err(|_| history_err(name))?;
        if raw_key.as_ref() != binding.key.as_ref() {
            return Err(history_err(name));
        }
        let mut scope = budget.scope();
        let cp = {
            let mut sink = scope.sink("decoded raw checkpoint");
            Checkpoint::with_raw_in(binding, raw, &mut sink).map_err(|err| match err {
                VolasError::Memory(_) => ServiceError::Core(err),
                _ => history_err(name),
            })?
        };
        scope.commit();
        cp
    };
    if !cursor.is_empty() {
        return Err(malformed());
    }
    Ok(cp)
}

fn decode_opt_error(
    cursor: &mut &[u8],
) -> std::result::Result<Option<super::super::LostError>, ServiceError> {
    if !read_bool(cursor).map_err(|_| malformed())? {
        return Ok(None);
    }
    let tag = read_u8(cursor).map_err(|_| malformed())?;
    let msg = read_str(cursor).map_err(|_| malformed())?.to_owned();
    let err = match tag {
        1 => super::super::LostError::Core(VolasError::Value(msg)),
        2 => super::super::LostError::Core(VolasError::DType(msg)),
        3 => super::super::LostError::Core(VolasError::Shape(msg)),
        4 => super::super::LostError::Core(VolasError::Index(msg)),
        5 => super::super::LostError::Directive(msg),
        6 => super::super::LostError::Core(VolasError::Overflow(msg)),
        7 => super::super::LostError::Core(VolasError::PrecisionLoss(msg)),
        8 => super::super::LostError::Core(VolasError::ColumnNotFound(msg)),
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
