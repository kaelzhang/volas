//! Sole binary continuation envelope (`VOLASCT1`) for [`LiveFrame`].

use volas_compute::IndicatorOptions;
use volas_core::budget::{
    try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec, LeaseBag, MemoryBudget,
    MemoryHold, MemoryReservation,
};
use volas_core::{Column, DType, DataFrame, IndexKind, Result, VolasError};
use volas_time::FormingBar;

use super::generation::{SourceDirectory, SourceHistory};
use super::state_buffer::CarriedState;
use super::window::WindowState;
use super::{
    Checkpoint, CheckpointBinding, CheckpointPhase, ComputedMeta, ContinuationError, LiveFrame,
    ServiceError, StaleCause,
};

mod decode;
use decode::{
    decode_computed_entries, decode_coordinates, decode_lead_columns, decode_source_history,
    preflight_frame_binding, read_slice, read_u8, validate_frame_binding,
};

const MAGIC: &[u8; 8] = b"VOLASCT1";

const TAG_FRAME_BINDING: u8 = 1;
const TAG_COORDINATES: u8 = 2;
const TAG_SOURCE_GENERATIONS: u8 = 3;
const TAG_LEAD_COLUMNS: u8 = 4;
const TAG_COMPUTED_ENTRIES: u8 = 5;
const TAG_FORMING_BAR: u8 = 6;

/// Wire tag identifying a frame's index kind in `VOLASCT1` continuation headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ContinuationIndexKind {
    Range = 0,
    Int64 = 1,
    Str = 2,
    Datetime = 3,
}

impl ContinuationIndexKind {
    pub(super) const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Range),
            1 => Some(Self::Int64),
            2 => Some(Self::Str),
            3 => Some(Self::Datetime),
            _ => None,
        }
    }

    pub(super) fn from_index_kind(kind: &IndexKind) -> Self {
        match kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => Self::Range,
            IndexKind::Int64(_) => Self::Int64,
            IndexKind::Str(_) => Self::Str,
            IndexKind::Datetime(_, _) => Self::Datetime,
        }
    }
}

/// Budget-tracked binary continuation payload produced by [`LiveFrame::encode_continuation`].
pub struct ContinuationBytes {
    // Field order is load-bearing: `bytes` drops strictly before `_hold` (AR7 §5.2).
    bytes: Vec<u8>,
    _hold: MemoryHold,
}

impl ContinuationBytes {
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.as_slice()
    }
}

struct EnvelopeSections<'a> {
    frame_binding: &'a [u8],
    coords: &'a [u8],
    source: &'a [u8],
    lead: &'a [u8],
    computed: &'a [u8],
    forming: Option<&'a [u8]>,
}

fn parse_envelope(record: &[u8]) -> std::result::Result<EnvelopeSections<'_>, ServiceError> {
    if record.len() < MAGIC.len() || &record[..MAGIC.len()] != MAGIC {
        return Err(ServiceError::Continuation(ContinuationError::Format));
    }
    if record.len() < MAGIC.len() + 8 {
        return Err(malformed());
    }
    let (body, trailer) = record.split_at(record.len() - 8);
    let expected_digest = u64::from_le_bytes(trailer.try_into().expect("8 bytes"));
    if envelope_digest(body) != expected_digest {
        return Err(malformed());
    }
    let mut cursor = &body[MAGIC.len()..];
    let mut seen_tags = [false; 7];
    let mut frame_binding: Option<&[u8]> = None;
    let mut coords: Option<&[u8]> = None;
    let mut source: Option<&[u8]> = None;
    let mut lead: Option<&[u8]> = None;
    let mut computed: Option<&[u8]> = None;
    let mut forming: Option<&[u8]> = None;

    while !cursor.is_empty() {
        let tag = read_u8(&mut cursor).map_err(|_| malformed())?;
        let payload = read_slice(&mut cursor).map_err(|_| malformed())?;
        let idx = usize::from(tag);
        if idx == 0 || idx >= seen_tags.len() || seen_tags[idx] {
            return Err(malformed());
        }
        seen_tags[idx] = true;
        match tag {
            TAG_FRAME_BINDING => frame_binding = Some(payload),
            TAG_COORDINATES => coords = Some(payload),
            TAG_SOURCE_GENERATIONS => source = Some(payload),
            TAG_LEAD_COLUMNS => lead = Some(payload),
            TAG_COMPUTED_ENTRIES => computed = Some(payload),
            TAG_FORMING_BAR => forming = Some(payload),
            _ => return Err(malformed()),
        }
    }

    let (Some(frame_binding), Some(coords), Some(source), Some(lead), Some(computed)) =
        (frame_binding, coords, source, lead, computed)
    else {
        return Err(malformed());
    };
    Ok(EnvelopeSections {
        frame_binding,
        coords,
        source,
        lead,
        computed,
        forming,
    })
}

impl LiveFrame {
    /// Encode this live frame's continuation state into the sole `VOLASCT1` binary envelope.
    pub fn encode_continuation(
        &self,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<ContinuationBytes, ServiceError> {
        let mut res = budget.try_reserve(0, "live continuation envelope")?;
        let mut out = try_alloc_exact_vec::<u8>(64, &mut res, "live continuation envelope")?;

        let encode_result = (|| -> Result<()> {
            try_extend_exact_vec(&mut out, MAGIC, &mut res, "live continuation envelope")?;

            // 1. Physical frame binding
            write_section(&mut out, TAG_FRAME_BINDING, &mut res, |buf, ws| {
                encode_frame_binding(self, buf, ws)
            })?;

            // 2. Coordinates, staleness, lead count, and optional bounded window
            write_section(&mut out, TAG_COORDINATES, &mut res, |buf, ws| {
                encode_coordinates(self, buf, ws)
            })?;

            // 3. Source generations in coordinate order
            let retained = self.retained_start()..self.origin + self.height();
            let source_history = self.source.snapshot_in(retained, &mut res)?;
            let src_res = write_section(&mut out, TAG_SOURCE_GENERATIONS, &mut res, |buf, ws| {
                encode_source_history(&source_history, buf, ws)
            });
            drop(source_history);
            src_res?;

            // 4. Retained lead columns in physical schema order
            let (lead_entries, lead_hold) = match &self.lead {
                Some(lead) if lead.len() > 0 => {
                    lead.export_ordered_in(self.frame.names(), budget)?
                }
                _ => (Vec::new(), MemoryHold::empty()),
            };
            let lead_res = write_section(&mut out, TAG_LEAD_COLUMNS, &mut res, |buf, ws| {
                encode_lead_columns(&lead_entries, buf, ws)
            });
            drop(lead_entries);
            drop(lead_hold);
            lead_res?;

            // 5. Computed entries in physical schema order
            write_section(&mut out, TAG_COMPUTED_ENTRIES, &mut res, |buf, ws| {
                encode_computed_entries(self, buf, ws)
            })?;

            // 6. Optional Time subrecord
            if let Some(forming) = &self.forming {
                write_section(&mut out, TAG_FORMING_BAR, &mut res, |buf, ws| {
                    forming.encode_state_funded(buf, ws)
                })?;
            }

            // 7. Trailing 8-byte integrity digest over the entire envelope.
            let digest = envelope_digest(out.as_slice());
            write_u64(&mut out, digest, &mut res)?;
            Ok(())
        })();

        if let Err(err) = encode_result {
            drop_vec_shrink(out, &mut res);
            return Err(err.into());
        }
        let out_bytes = out.capacity() as u64;
        let hold = match res.carve_retained(out_bytes, "live continuation envelope") {
            Ok(carved) => carved.into_hold()?,
            Err(err) => {
                drop_vec_shrink(out, &mut res);
                return Err(err.into());
            }
        };
        drop(res);
        Ok(ContinuationBytes {
            bytes: out,
            _hold: hold,
        })
    }

    /// Validate the `VOLASCT1` envelope integrity and physical frame binding header
    /// without requiring materialized column buffers.
    pub fn preflight_continuation(
        record: &[u8],
        height: usize,
        columns: &[(&str, DType)],
        index_kind: ContinuationIndexKind,
        index_name: Option<&str>,
        index_tz: Option<&str>,
    ) -> std::result::Result<(), ServiceError> {
        let sections = parse_envelope(record)?;
        preflight_frame_binding(
            sections.frame_binding,
            height,
            columns,
            index_kind,
            index_name,
            index_tz,
        )
    }

    /// Restore a [`LiveFrame`] from physical `data` and a `VOLASCT1` continuation record.
    pub fn restore(
        data: DataFrame,
        record: &[u8],
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let EnvelopeSections {
            frame_binding: frame_binding_bytes,
            coords: coords_bytes,
            source: source_bytes,
            lead: lead_bytes,
            computed: computed_bytes,
            forming: forming_bytes,
        } = parse_envelope(record)?;

        let leases = {
            let mut owners = Vec::new();
            data.collect_owners(&mut owners)?;
            LeaseBag::admit_owners(owners, budget, "restored frame storage")?
        };

        let expected_computed = validate_frame_binding(&data, frame_binding_bytes, budget)?;
        super::namespace::validate_column_names(data.names().iter().map(|name| {
            let role = if expected_computed.contains(name.as_str()) {
                super::namespace::ColumnRole::Computed
            } else {
                super::namespace::ColumnRole::Data
            };
            (name.as_str(), role)
        }))?;
        let coords = decode_coordinates(coords_bytes, budget)?;
        let height = data.height();
        let retained_start = coords
            .origin
            .checked_sub(coords.lead_rows)
            .ok_or_else(malformed)?;
        let held_end = WindowState::admit_origin(
            coords.origin,
            height,
            !expected_computed.is_empty(),
        )
        .map_err(|_| malformed())?;

        let source_history = decode_source_history(source_bytes, budget)?;
        source_history
            .validate(retained_start..held_end)
            .map_err(|_| malformed())?;

        let lead = decode_lead_columns(
            &data,
            &expected_computed,
            coords.lead_rows,
            lead_bytes,
            budget,
        )?;

        let mut computed = decode_computed_entries(
            &data,
            &expected_computed,
            &source_history,
            lead.as_ref(),
            coords.origin,
            coords.stale_by_write,
            computed_bytes,
            budget,
        )?;
        if coords.window.is_some() {
            for name in data.names() {
                if let Some(meta) = computed.get_mut(name.as_str()) {
                    if meta.reach.history.recursive()
                        && meta.since < retained_start
                        && meta.checkpoint.is_none()
                        && meta.state.is_none()
                        && meta.state_before_last.is_none()
                        && meta.lost.is_none()
                    {
                        meta.lost = Some(super::LostError::Core(VolasError::Value(format!(
                            "cannot recompute '{name}' exactly: its history before row {retained_start} is missing"
                        ))));
                    }
                }
            }
        }

        let source = SourceDirectory::from_history(source_history);

        let mut live = Self {
            frame: data,
            forming: None,
            computed: super::ComputedMap::from_map(computed)?,
            first_computed: None,
            origin: coords.origin,
            stale_by: if coords.stale_by_write {
                StaleCause::Write
            } else {
                StaleCause::Append
            },
            lead,
            source,
            window: coords.window.map(Box::new),
            serving_leases: super::LedgerLeases::from_one(leases),
            column_leases: super::ColumnLeases::default(),
        };
        live.refresh_first_computed();
        super::namespace::validate_schema(&live)?;
        if let Some(window) = live.window.as_ref() {
            window.admit_restored(
                live.height(),
                live.computed
                    .iter()
                    .map(|(name, meta)| (name.as_ref(), meta.directive.as_ref())),
                |name| live.is_computed(name),
            )?;
        }

        if let Some(forming_bytes) = forming_bytes {
            let data_only = live.data_frame_funded(budget)?;
            let forming = FormingBar::restore_funded(&data_only, forming_bytes, budget)?;
            live.forming = Some(Box::new(forming));
        }

        Ok(live)
    }
}

pub(super) fn malformed() -> ServiceError {
    ServiceError::Continuation(ContinuationError::Malformed)
}

pub(super) fn binding_err(column: impl Into<String>) -> ServiceError {
    ServiceError::Continuation(ContinuationError::Binding {
        column: column.into(),
    })
}

pub(super) fn history_err(column: impl Into<String>) -> ServiceError {
    ServiceError::Continuation(ContinuationError::History {
        column: column.into(),
    })
}

#[inline]
fn drop_vec_shrink<T>(vec: Vec<T>, res: &mut MemoryReservation) {
    let bytes = (vec.capacity() as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64;
    drop(vec);
    res.shrink(bytes);
}

fn write_section(
    out: &mut Vec<u8>,
    tag: u8,
    res: &mut MemoryReservation,
    encode: impl FnOnce(&mut Vec<u8>, &mut MemoryReservation) -> Result<()>,
) -> Result<()> {
    let mut payload = Vec::new();
    let result = (|| -> Result<()> {
        encode(&mut payload, res)?;
        try_push_exact_vec(out, tag, res, "live continuation envelope")?;
        write_u64(out, payload.len() as u64, res)?;
        try_extend_exact_vec(out, &payload, res, "live continuation envelope")
    })();
    drop_vec_shrink(payload, res);
    result
}

fn envelope_digest(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn fnv1a_extend(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

pub(super) fn column_digest(col: &Column) -> u64 {
    use volas_core::{DType, Scalar};
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let dtype_tag: u8 = match col.dtype() {
        DType::F64 => 0,
        DType::F32 => 1,
        DType::I64 => 2,
        DType::I32 => 3,
        DType::Bool => 4,
        DType::Datetime => 5,
        DType::Utf8 => 6,
    };
    fnv1a_extend(&mut hash, &[dtype_tag]);
    fnv1a_extend(&mut hash, &(col.len() as u64).to_le_bytes());
    let len = col.len();
    for row in 0..len {
        fnv1a_extend(&mut hash, &[u8::from(col.is_valid(row))]);
    }
    match col.dtype() {
        DType::F64 => {
            for (row, &v) in col.as_f64().expect("f64 column").iter().enumerate() {
                let bits = if col.is_valid(row) { v.to_bits() } else { 0u64 };
                fnv1a_extend(&mut hash, &bits.to_le_bytes());
            }
        }
        DType::F32 => {
            for row in 0..len {
                let bits = if let Ok(Scalar::F32(v)) = col.numeric_scalar_at(row) {
                    v.to_bits()
                } else {
                    0u32
                };
                fnv1a_extend(&mut hash, &bits.to_le_bytes());
            }
        }
        DType::I64 => {
            for (row, &v) in col.as_i64().expect("i64 column").iter().enumerate() {
                let v = if col.is_valid(row) { v } else { 0i64 };
                fnv1a_extend(&mut hash, &v.to_le_bytes());
            }
        }
        DType::Datetime => {
            for (row, &v) in col
                .as_datetime()
                .expect("datetime column")
                .iter()
                .enumerate()
            {
                let v = if col.is_valid(row) { v } else { 0i64 };
                fnv1a_extend(&mut hash, &v.to_le_bytes());
            }
        }
        DType::I32 => {
            for row in 0..len {
                let v = if let Ok(Scalar::I32(v)) = col.numeric_scalar_at(row) {
                    v
                } else {
                    0i32
                };
                fnv1a_extend(&mut hash, &v.to_le_bytes());
            }
        }
        DType::Bool => {
            for (row, &v) in col.as_bool().expect("bool column").iter().enumerate() {
                fnv1a_extend(&mut hash, &[u8::from(col.is_valid(row) && v)]);
            }
        }
        DType::Utf8 => {
            for row in 0..len {
                let s = if col.is_valid(row) {
                    col.str_at(row).unwrap_or("")
                } else {
                    ""
                };
                fnv1a_extend(&mut hash, &(s.len() as u64).to_le_bytes());
                fnv1a_extend(&mut hash, s.as_bytes());
            }
        }
    }
    hash
}

fn encode_frame_binding(
    live: &LiveFrame,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    write_u64(out, live.height() as u64, ws)?;
    write_u64(out, live.width() as u64, ws)?;
    for (name, col) in live.frame.names().iter().zip(live.frame.columns()) {
        write_str(out, name, ws)?;
        write_str(out, col.dtype().name(), ws)?;
        try_push_exact_vec(out, u8::from(live.is_computed(name)), ws, "frame binding")?;
        write_u64(out, column_digest(col), ws)?;
    }
    let index = live.frame.index();
    let index_kind = ContinuationIndexKind::from_index_kind(index.kind());
    try_push_exact_vec(out, index_kind as u8, ws, "frame binding")?;
    write_opt_str(out, index.name(), ws)?;
    if let IndexKind::Datetime(_, tz) = index.kind() {
        write_str(out, &tz.name(), ws)?;
    }
    Ok(())
}

fn encode_coordinates(
    live: &LiveFrame,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    write_u64(out, live.origin as u64, ws)?;
    try_push_exact_vec(
        out,
        u8::from(live.stale_by == StaleCause::Write),
        ws,
        "continuation coordinates",
    )?;
    write_u64(out, live.lead_rows() as u64, ws)?;
    match &live.window {
        None => try_push_exact_vec(out, 0, ws, "continuation coordinates")?,
        Some(w) => {
            try_push_exact_vec(out, 1, ws, "continuation coordinates")?;
            write_u64(out, w.window() as u64, ws)?;
            write_u64(out, w.lookback() as u64, ws)?;
            write_u64(out, w.declared().len() as u64, ws)?;
            for name in w.declared() {
                write_str(out, name, ws)?;
            }
        }
    }
    Ok(())
}

fn encode_source_history(
    history: &SourceHistory,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    write_u64(out, history.spans.len() as u64, ws)?;
    for span in history.spans.as_slice() {
        write_u64(out, span.rows.start as u64, ws)?;
        write_u64(out, span.rows.end as u64, ws)?;
        for word in span.generation.words() {
            write_u64(out, word, ws)?;
        }
    }
    Ok(())
}

fn encode_lead_columns(
    entries: &[(String, Column)],
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    write_u64(out, entries.len() as u64, ws)?;
    for (name, col) in entries {
        write_str(out, name, ws)?;
        let mut col_bytes = Vec::new();
        let res = (|| -> Result<()> {
            col.encode_record_funded(&mut col_bytes, ws)?;
            write_u64(out, col_bytes.len() as u64, ws)?;
            try_extend_exact_vec(out, &col_bytes, ws, "lead column record")
        })();
        drop_vec_shrink(col_bytes, ws);
        res?;
    }
    Ok(())
}

fn encode_computed_entries(
    live: &LiveFrame,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    let entries: Vec<(&String, &ComputedMeta)> = live
        .frame
        .names()
        .iter()
        .filter_map(|name| live.computed.get(name.as_str()).map(|meta| (name, meta)))
        .collect();
    write_u64(out, entries.len() as u64, ws)?;
    let frame_end = live.origin + live.height();
    for (name, meta) in entries {
        let mut entry = Vec::new();
        let res = (|| -> Result<()> {
            write_str(&mut entry, name, ws)?;
            write_str(&mut entry, &meta.binding_key, ws)?;
            encode_options(meta.options, &mut entry, ws)?;
            write_u64(&mut entry, meta.valid_rows as u64, ws)?;
            write_u64(&mut entry, meta.since as u64, ws)?;
            match meta.first_present_row() {
                None => try_push_exact_vec(&mut entry, 0, ws, "computed entry")?,
                Some(row) => {
                    try_push_exact_vec(&mut entry, 1, ws, "computed entry")?;
                    write_u64(&mut entry, row as u64, ws)?;
                }
            }
            encode_opt_endpoint(
                meta.state.as_deref(),
                meta.state_binding.as_ref(),
                &meta.directive,
                meta.options,
                frame_end,
                &mut entry,
                ws,
            )?;
            encode_opt_endpoint(
                meta.state_before_last.as_deref(),
                meta.state_before_last_binding.as_ref(),
                &meta.directive,
                meta.options,
                frame_end,
                &mut entry,
                ws,
            )?;
            encode_opt_checkpoint(
                meta.checkpoint.as_deref(),
                &meta.directive,
                meta.options,
                frame_end,
                &mut entry,
                ws,
            )?;
            encode_opt_checkpoint(
                meta.pending.as_deref(),
                &meta.directive,
                meta.options,
                frame_end,
                &mut entry,
                ws,
            )?;
            // Periodic anchors are an ephemeral in-memory acceleration cache and are
            // not carried across continuation serialization.
            write_u64(&mut entry, 0u64, ws)?;
            encode_opt_error(meta.lost.as_ref(), &mut entry, ws)?;

            write_u64(out, entry.len() as u64, ws)?;
            try_extend_exact_vec(out, &entry, ws, "computed entry")
        })();
        drop_vec_shrink(entry, ws);
        res?;
    }
    Ok(())
}

fn encode_options(
    options: IndicatorOptions,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    try_extend_exact_vec(
        out,
        &[
            options.nan_policy.code(),
            options.recursive_clock.code(),
            options.window_clock.code(),
        ],
        ws,
        "continuation options",
    )
}

fn encode_binding(
    binding: &CheckpointBinding,
    frame_end: usize,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    write_str(out, &binding.key, ws)?;
    encode_options(binding.options, out, ws)?;
    write_u64(out, binding.history_start as u64, ws)?;
    write_u64(out, binding.covered.start as u64, ws)?;
    write_u64(out, binding.covered.end as u64, ws)?;
    let phase = if binding.covered.end < frame_end {
        CheckpointPhase::Closed
    } else {
        binding.phase
    };
    try_push_exact_vec(
        out,
        u8::from(phase == CheckpointPhase::Forming),
        ws,
        "checkpoint binding",
    )?;
    write_u64(out, binding.generations.len() as u64, ws)?;
    for span in binding.generations.as_slice() {
        write_u64(out, span.rows.start as u64, ws)?;
        write_u64(out, span.rows.end as u64, ws)?;
        for w in span.generation.words() {
            write_u64(out, w, ws)?;
        }
    }
    Ok(())
}

fn encode_opt_endpoint(
    state: Option<&CarriedState>,
    binding: Option<&CheckpointBinding>,
    directive: &crate::types::Ast,
    options: IndicatorOptions,
    frame_end: usize,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    match (state, binding) {
        (Some(state), Some(binding)) => {
            try_push_exact_vec(out, 1, ws, "endpoint state")?;
            let mut b_buf = Vec::new();
            let b_res = (|| -> Result<()> {
                encode_binding(binding, frame_end, &mut b_buf, ws)?;
                write_u64(out, b_buf.len() as u64, ws)?;
                try_extend_exact_vec(out, &b_buf, ws, "endpoint binding")
            })();
            drop_vec_shrink(b_buf, ws);
            b_res?;

            let mut s_buf = Vec::new();
            let s_res = (|| -> Result<()> {
                state.encode(directive, options, &mut s_buf, ws)?;
                write_u64(out, s_buf.len() as u64, ws)?;
                try_extend_exact_vec(out, &s_buf, ws, "endpoint state")
            })();
            drop_vec_shrink(s_buf, ws);
            s_res
        }
        (None, None) => try_push_exact_vec(out, 0, ws, "endpoint state"),
        _ => Err(VolasError::Value(
            "inconsistent endpoint state and binding".into(),
        )),
    }
}

fn encode_opt_checkpoint(
    cp: Option<&Checkpoint>,
    directive: &crate::types::Ast,
    options: IndicatorOptions,
    frame_end: usize,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    match cp {
        None => try_push_exact_vec(out, 0, ws, "checkpoint record"),
        Some(cp) => {
            try_push_exact_vec(out, 1, ws, "checkpoint record")?;
            let mut buf = Vec::new();
            let res = (|| -> Result<()> {
                encode_checkpoint(cp, directive, options, frame_end, &mut buf, ws)?;
                write_u64(out, buf.len() as u64, ws)?;
                try_extend_exact_vec(out, &buf, ws, "checkpoint record")
            })();
            drop_vec_shrink(buf, ws);
            res
        }
    }
}

fn encode_checkpoint(
    cp: &Checkpoint,
    directive: &crate::types::Ast,
    options: IndicatorOptions,
    frame_end: usize,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    let mut b_buf = Vec::new();
    let b_res = (|| -> Result<()> {
        encode_binding(cp.binding(), frame_end, &mut b_buf, ws)?;
        write_u64(out, b_buf.len() as u64, ws)?;
        try_extend_exact_vec(out, &b_buf, ws, "checkpoint binding")
    })();
    drop_vec_shrink(b_buf, ws);
    b_res?;

    match &cp.state {
        Some(state) => {
            try_push_exact_vec(out, 1, ws, "checkpoint state")?;
            let mut s_buf = Vec::new();
            let s_res = (|| -> Result<()> {
                state.encode(directive, options, &mut s_buf, ws)?;
                write_u64(out, s_buf.len() as u64, ws)?;
                try_extend_exact_vec(out, &s_buf, ws, "checkpoint state")
            })();
            drop_vec_shrink(s_buf, ws);
            s_res?;
        }
        None => {
            try_push_exact_vec(out, 0, ws, "raw checkpoint")?;
            write_u64(out, cp.raw.len() as u64, ws)?;
            for (name, col) in cp.raw.iter() {
                write_str(out, name, ws)?;
                let mut col_buf = Vec::new();
                let c_res = (|| -> Result<()> {
                    col.encode_record_funded(&mut col_buf, ws)?;
                    write_u64(out, col_buf.len() as u64, ws)?;
                    try_extend_exact_vec(out, &col_buf, ws, "raw checkpoint column")
                })();
                drop_vec_shrink(col_buf, ws);
                c_res?;
            }
        }
    }
    Ok(())
}

fn encode_opt_error(
    err: Option<&super::LostError>,
    out: &mut Vec<u8>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    match err {
        None => try_push_exact_vec(out, 0, ws, "lost error"),
        Some(err) => {
            try_push_exact_vec(out, 1, ws, "lost error")?;
            let (tag, msg): (u8, String) = match err {
                super::LostError::Core(VolasError::Value(m)) => (1, m.clone()),
                super::LostError::Core(VolasError::DType(m)) => (2, m.clone()),
                super::LostError::Core(VolasError::Shape(m)) => (3, m.clone()),
                super::LostError::Core(VolasError::Index(m)) => (4, m.clone()),
                super::LostError::Directive(m) => (5, m.clone()),
                super::LostError::Core(VolasError::Overflow(m)) => (6, m.clone()),
                super::LostError::Core(VolasError::PrecisionLoss(m)) => (7, m.clone()),
                super::LostError::Core(VolasError::ColumnNotFound(m)) => (8, m.clone()),
                super::LostError::Core(other) => (1, other.detail().into_owned()),
            };
            try_push_exact_vec(out, tag, ws, "lost error")?;
            write_str(out, &msg, ws)
        }
    }
}

fn write_u64(out: &mut Vec<u8>, value: u64, ws: &mut MemoryReservation) -> Result<()> {
    try_extend_exact_vec(out, &value.to_le_bytes(), ws, "live continuation envelope")
}

fn write_str(out: &mut Vec<u8>, value: &str, ws: &mut MemoryReservation) -> Result<()> {
    write_u64(out, value.len() as u64, ws)?;
    try_extend_exact_vec(out, value.as_bytes(), ws, "live continuation envelope")
}

fn write_opt_str(
    out: &mut Vec<u8>,
    value: Option<&str>,
    ws: &mut MemoryReservation,
) -> Result<()> {
    match value {
        None => try_push_exact_vec(out, 0, ws, "live continuation envelope"),
        Some(s) => {
            try_push_exact_vec(out, 1, ws, "live continuation envelope")?;
            write_str(out, s, ws)
        }
    }
}

#[cfg(test)]
mod tests;
