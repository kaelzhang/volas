#![allow(dead_code)]

use std::collections::HashSet;

use volas_core::materialization::AdmittedVec;
use volas_core::{Column, DataFrame, IndexKind, MemoryBudget};

const MAGIC: &[u8; 8] = b"VOLASCT1";

const TAG_FRAME_BINDING: u8 = 1;
const TAG_COORDINATES: u8 = 2;
const TAG_SOURCE_GENERATIONS: u8 = 3;
const TAG_LEAD_COLUMNS: u8 = 4;
const TAG_COMPUTED_ENTRIES: u8 = 5;
const TAG_FORMING_BAR: u8 = 6;

#[derive(Clone, Debug)]
pub struct ColumnBindingRecord {
    pub name: String,
    pub dtype_name: String,
    pub is_computed: bool,
    pub digest: u64,
}

#[derive(Clone, Debug)]
pub struct FrameBindingRecord {
    pub height: u64,
    pub width: u64,
    pub columns: Vec<ColumnBindingRecord>,
    pub index_tag: u8,
    pub index_name: Option<String>,
    pub index_tz: Option<String>,
}

#[derive(Clone, Debug)]
pub struct WindowRecord {
    pub window: u64,
    pub lookback: u64,
    pub declared: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct CoordinatesRecord {
    pub origin: u64,
    pub stale_by_write: bool,
    pub lead_rows: u64,
    pub window: Option<WindowRecord>,
}

#[derive(Clone, Debug)]
pub struct GenerationSpanRecord {
    pub start: u64,
    pub end: u64,
    pub words: [u64; 3],
}

#[derive(Clone, Debug)]
pub struct CheckpointBindingRecord {
    pub key: String,
    pub options: [u8; 3],
    pub history_start: u64,
    pub covered_start: u64,
    pub covered_end: u64,
    pub forming: bool,
    pub generations: Vec<GenerationSpanRecord>,
}

#[derive(Clone, Debug)]
pub struct EndpointRecord {
    pub binding: CheckpointBindingRecord,
    pub state_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub enum CheckpointPayloadRecord {
    State {
        state_bytes: Vec<u8>,
        trailing_bytes: Vec<u8>,
    },
    Raw(Vec<(String, Vec<u8>)>),
}

#[derive(Clone, Debug)]
pub struct CheckpointRecord {
    pub binding: CheckpointBindingRecord,
    pub payload: CheckpointPayloadRecord,
}

#[derive(Clone, Debug)]
pub struct ComputedEntryRecord {
    pub name: String,
    pub binding_key: String,
    pub options: [u8; 3],
    pub valid_rows: u64,
    pub since: u64,
    pub first_present: Option<u64>,
    pub state: Option<EndpointRecord>,
    pub state_before_last: Option<EndpointRecord>,
    pub checkpoint: Option<CheckpointRecord>,
    pub pending: Option<CheckpointRecord>,
    pub anchors: Vec<CheckpointRecord>,
    pub lost: Option<(u8, String)>,
}

#[derive(Clone, Debug)]
pub struct Volasct1Record {
    pub frame_binding: FrameBindingRecord,
    pub coords: CoordinatesRecord,
    pub source_history: Vec<GenerationSpanRecord>,
    pub lead: Vec<(String, Vec<u8>)>,
    pub computed: Vec<ComputedEntryRecord>,
    pub forming_bar: Option<Vec<u8>>,
}

impl Volasct1Record {
    pub fn decode(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= MAGIC.len() + 8, "truncated VOLASCT1");
        assert_eq!(&bytes[..MAGIC.len()], MAGIC, "bad VOLASCT1 magic");
        let (body, trailer) = bytes.split_at(bytes.len() - 8);
        let digest = u64::from_le_bytes(trailer.try_into().expect("8 bytes"));
        assert_eq!(fnv1a(body), digest, "invalid VOLASCT1 digest");

        let mut cursor = &body[MAGIC.len()..];
        let mut frame_binding = None;
        let mut coords = None;
        let mut source_history = None;
        let mut lead = None;
        let mut computed = None;
        let mut forming_bar = None;

        while !cursor.is_empty() {
            let tag = read_u8(&mut cursor);
            let payload = read_slice(&mut cursor);
            match tag {
                TAG_FRAME_BINDING => frame_binding = Some(decode_frame_binding(payload)),
                TAG_COORDINATES => coords = Some(decode_coordinates(payload)),
                TAG_SOURCE_GENERATIONS => source_history = Some(decode_source_history(payload)),
                TAG_LEAD_COLUMNS => lead = Some(decode_lead_columns(payload)),
                TAG_COMPUTED_ENTRIES => computed = Some(decode_computed_entries(payload)),
                TAG_FORMING_BAR => forming_bar = Some(payload.to_vec()),
                other => panic!("unexpected VOLASCT1 tag {other}"),
            }
        }

        Self {
            frame_binding: frame_binding.expect("frame_binding section"),
            coords: coords.expect("coords section"),
            source_history: source_history.expect("source_history section"),
            lead: lead.expect("lead section"),
            computed: computed.expect("computed section"),
            forming_bar,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        write_section(&mut out, TAG_FRAME_BINDING, &encode_frame_binding(&self.frame_binding));
        write_section(&mut out, TAG_COORDINATES, &encode_coordinates(&self.coords));
        write_section(
            &mut out,
            TAG_SOURCE_GENERATIONS,
            &encode_source_history(&self.source_history),
        );
        write_section(&mut out, TAG_LEAD_COLUMNS, &encode_lead_columns(&self.lead));
        write_section(
            &mut out,
            TAG_COMPUTED_ENTRIES,
            &encode_computed_entries(&self.computed),
        );
        if let Some(forming) = &self.forming_bar {
            write_section(&mut out, TAG_FORMING_BAR, forming);
        }
        let digest = fnv1a(&out);
        out.extend_from_slice(&digest.to_le_bytes());
        out
    }

    /// Rebuild `frame_binding` to match `data` with the specified computed column names.
    pub fn rebind_frame(
        &mut self,
        data: &DataFrame,
        computed_names: &[&str],
        budget: &mut MemoryBudget,
    ) {
        let computed: HashSet<&str> = computed_names.iter().copied().collect();
        let columns = data
            .names()
            .iter()
            .zip(data.columns())
            .map(|(name, col)| ColumnBindingRecord {
                name: name.clone(),
                dtype_name: col.dtype().name().to_owned(),
                is_computed: computed.contains(name.as_str()),
                digest: column_digest(col, budget),
            })
            .collect();
        let idx = data.index();
        let (index_tag, index_tz) = match idx.kind() {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => (0, None),
            IndexKind::Int64(_) => (1, None),
            IndexKind::Str(_) => (2, None),
            IndexKind::Datetime(_, tz) => (3, Some(tz.name().to_owned())),
        };
        self.frame_binding = FrameBindingRecord {
            height: data.height() as u64,
            width: data.width() as u64,
            columns,
            index_tag,
            index_name: idx.name().map(str::to_owned),
            index_tz,
        };
    }

    /// Replace `source_history` with a single generation span covering `start..end`
    /// reusing the first existing generation word tuple.
    pub fn cover_source_history(&mut self, start: u64, end: u64) {
        let words = self
            .source_history
            .first()
            .map_or([1, 0, 0], |span| span.words);
        self.source_history = vec![GenerationSpanRecord { start, end, words }];
    }
}

pub fn encode_column(col: &Column, budget: &mut MemoryBudget) -> Vec<u8> {
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink("test column record");
        let mut out: AdmittedVec<u8> = sink.vec(64).expect("admit vec");
        col.encode_record(&mut out, &mut sink).expect("encode column");
        out
    };
    scope.commit();
    out.as_slice().to_vec()
}

pub fn column_digest(col: &Column, budget: &mut MemoryBudget) -> u64 {
    fnv1a(&encode_column(col, budget))
}

/// Append `extra` zero bytes to the inner codec payload of a `CarriedState` (`Single` tag 0).
pub fn append_single_state_bytes(carried: &[u8], extra: &[u8]) -> Vec<u8> {
    let mut cursor = carried;
    let tag = read_u8(&mut cursor);
    assert_eq!(tag, 0, "expected Single CarriedState tag 0");
    let payload = read_slice(&mut cursor);
    assert!(cursor.is_empty());
    let mut new_payload = payload.to_vec();
    new_payload.extend_from_slice(extra);
    let mut out = Vec::with_capacity(1 + 8 + new_payload.len());
    out.push(0);
    write_slice(&mut out, &new_payload);
    out
}

/// Truncate the inner codec payload of a `CarriedState` (`Single` tag 0) by `drop_bytes`.
pub fn truncate_single_state_bytes(carried: &[u8], drop_bytes: usize) -> Vec<u8> {
    let mut cursor = carried;
    let tag = read_u8(&mut cursor);
    assert_eq!(tag, 0, "expected Single CarriedState tag 0");
    let payload = read_slice(&mut cursor);
    assert!(cursor.is_empty());
    let new_len = payload.len().saturating_sub(drop_bytes);
    let mut out = Vec::with_capacity(1 + 8 + new_len);
    out.push(0);
    write_slice(&mut out, &payload[..new_len]);
    out
}

/// Flip a byte inside the inner codec payload of a `CarriedState` (`Single` tag 0).
pub fn flip_single_state_byte(carried: &[u8], offset_from_end: usize, mask: u8) -> Vec<u8> {
    let mut cursor = carried;
    let tag = read_u8(&mut cursor);
    assert_eq!(tag, 0, "expected Single CarriedState tag 0");
    let mut payload = read_slice(&mut cursor).to_vec();
    assert!(cursor.is_empty());
    let idx = payload.len() - 1 - offset_from_end;
    payload[idx] ^= mask;
    let mut out = Vec::with_capacity(1 + 8 + payload.len());
    out.push(0);
    write_slice(&mut out, &payload);
    out
}

/// Append an override `(col_name, op_name)` into an encoded `FormingBar` subrecord,
/// keeping overrides sorted by column name.
pub fn insert_forming_bar_override(forming_bytes: &[u8], col_name: &str, op_name: &str) -> Vec<u8> {
    let mut cursor = forming_bytes;
    let format = read_u8(&mut cursor);
    let label = read_str(&mut cursor);
    let default_op = read_str(&mut cursor);
    let ohlcv_defaults = read_u8(&mut cursor);
    let skipna = read_u8(&mut cursor);
    let nan_policy = read_u8(&mut cursor);
    let min_count = read_u64(&mut cursor);
    let count = read_u64(&mut cursor) as usize;
    let mut overrides = Vec::with_capacity(count + 1);
    for _ in 0..count {
        overrides.push((read_str(&mut cursor), read_str(&mut cursor)));
    }
    overrides.push((col_name.to_owned(), op_name.to_owned()));
    overrides.sort_by(|a, b| a.0.cmp(&b.0));
    let tail = cursor;

    let mut out = Vec::new();
    out.push(format);
    write_str(&mut out, &label);
    write_str(&mut out, &default_op);
    out.push(ohlcv_defaults);
    out.push(skipna);
    out.push(nan_policy);
    write_u64(&mut out, min_count);
    write_u64(&mut out, overrides.len() as u64);
    for (n, op) in &overrides {
        write_str(&mut out, n);
        write_str(&mut out, op);
    }
    out.extend_from_slice(tail);
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn write_section(out: &mut Vec<u8>, tag: u8, payload: &[u8]) {
    out.push(tag);
    write_slice(out, payload);
}

fn decode_frame_binding(bytes: &[u8]) -> FrameBindingRecord {
    let mut c = bytes;
    let height = read_u64(&mut c);
    let width = read_u64(&mut c);
    let mut columns = Vec::with_capacity(width as usize);
    for _ in 0..width {
        let name = read_str(&mut c);
        let dtype_name = read_str(&mut c);
        let is_computed = read_bool(&mut c);
        let digest = read_u64(&mut c);
        columns.push(ColumnBindingRecord {
            name,
            dtype_name,
            is_computed,
            digest,
        });
    }
    let index_tag = read_u8(&mut c);
    let index_name = read_opt_str(&mut c);
    let index_tz = if index_tag == 3 {
        Some(read_str(&mut c))
    } else {
        None
    };
    assert!(c.is_empty(), "trailing frame_binding bytes");
    FrameBindingRecord {
        height,
        width,
        columns,
        index_tag,
        index_name,
        index_tz,
    }
}

fn encode_frame_binding(fb: &FrameBindingRecord) -> Vec<u8> {
    let mut out = Vec::new();
    write_u64(&mut out, fb.height);
    write_u64(&mut out, fb.width);
    for col in &fb.columns {
        write_str(&mut out, &col.name);
        write_str(&mut out, &col.dtype_name);
        out.push(u8::from(col.is_computed));
        write_u64(&mut out, col.digest);
    }
    out.push(fb.index_tag);
    write_opt_str(&mut out, fb.index_name.as_deref());
    if fb.index_tag == 3 {
        write_str(&mut out, fb.index_tz.as_deref().expect("tz for datetime"));
    }
    out
}

fn decode_coordinates(bytes: &[u8]) -> CoordinatesRecord {
    let mut c = bytes;
    let origin = read_u64(&mut c);
    let stale_by_write = read_bool(&mut c);
    let lead_rows = read_u64(&mut c);
    let window = if read_bool(&mut c) {
        let win = read_u64(&mut c);
        let lookback = read_u64(&mut c);
        let count = read_u64(&mut c) as usize;
        let mut declared = Vec::with_capacity(count);
        for _ in 0..count {
            declared.push(read_str(&mut c));
        }
        Some(WindowRecord {
            window: win,
            lookback,
            declared,
        })
    } else {
        None
    };
    assert!(c.is_empty(), "trailing coordinates bytes");
    CoordinatesRecord {
        origin,
        stale_by_write,
        lead_rows,
        window,
    }
}

fn encode_coordinates(coords: &CoordinatesRecord) -> Vec<u8> {
    let mut out = Vec::new();
    write_u64(&mut out, coords.origin);
    out.push(u8::from(coords.stale_by_write));
    write_u64(&mut out, coords.lead_rows);
    match &coords.window {
        None => out.push(0),
        Some(w) => {
            out.push(1);
            write_u64(&mut out, w.window);
            write_u64(&mut out, w.lookback);
            write_u64(&mut out, w.declared.len() as u64);
            for name in &w.declared {
                write_str(&mut out, name);
            }
        }
    }
    out
}

fn decode_source_history(bytes: &[u8]) -> Vec<GenerationSpanRecord> {
    let mut c = bytes;
    let count = read_u64(&mut c) as usize;
    let mut spans = Vec::with_capacity(count);
    for _ in 0..count {
        let start = read_u64(&mut c);
        let end = read_u64(&mut c);
        let w0 = read_u64(&mut c);
        let w1 = read_u64(&mut c);
        let w2 = read_u64(&mut c);
        spans.push(GenerationSpanRecord {
            start,
            end,
            words: [w0, w1, w2],
        });
    }
    assert!(c.is_empty(), "trailing source_history bytes");
    spans
}

fn encode_source_history(spans: &[GenerationSpanRecord]) -> Vec<u8> {
    let mut out = Vec::new();
    write_u64(&mut out, spans.len() as u64);
    for s in spans {
        write_u64(&mut out, s.start);
        write_u64(&mut out, s.end);
        for w in s.words {
            write_u64(&mut out, w);
        }
    }
    out
}

fn decode_lead_columns(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut c = bytes;
    let count = read_u64(&mut c) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let name = read_str(&mut c);
        let col_bytes = read_slice(&mut c).to_vec();
        out.push((name, col_bytes));
    }
    assert!(c.is_empty(), "trailing lead_columns bytes");
    out
}

fn encode_lead_columns(cols: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    write_u64(&mut out, cols.len() as u64);
    for (name, bytes) in cols {
        write_str(&mut out, name);
        write_slice(&mut out, bytes);
    }
    out
}

fn decode_computed_entries(bytes: &[u8]) -> Vec<ComputedEntryRecord> {
    let mut c = bytes;
    let count = read_u64(&mut c) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let entry_bytes = read_slice(&mut c);
        out.push(decode_computed_entry(entry_bytes));
    }
    assert!(c.is_empty(), "trailing computed_entries bytes");
    out
}

fn encode_computed_entries(entries: &[ComputedEntryRecord]) -> Vec<u8> {
    let mut out = Vec::new();
    write_u64(&mut out, entries.len() as u64);
    for entry in entries {
        let encoded = encode_computed_entry(entry);
        write_slice(&mut out, &encoded);
    }
    out
}

fn decode_computed_entry(bytes: &[u8]) -> ComputedEntryRecord {
    let mut c = bytes;
    let name = read_str(&mut c);
    let binding_key = read_str(&mut c);
    let options = [read_u8(&mut c), read_u8(&mut c), read_u8(&mut c)];
    let valid_rows = read_u64(&mut c);
    let since = read_u64(&mut c);
    let first_present = if read_bool(&mut c) {
        Some(read_u64(&mut c))
    } else {
        None
    };
    let state = decode_opt_endpoint(&mut c);
    let state_before_last = decode_opt_endpoint(&mut c);
    let checkpoint = decode_opt_checkpoint(&mut c);
    let pending = decode_opt_checkpoint(&mut c);
    let anchor_count = read_u64(&mut c) as usize;
    let mut anchors = Vec::with_capacity(anchor_count);
    for _ in 0..anchor_count {
        anchors.push(decode_checkpoint(read_slice(&mut c)));
    }
    let lost = if read_bool(&mut c) {
        let tag = read_u8(&mut c);
        let msg = read_str(&mut c);
        Some((tag, msg))
    } else {
        None
    };
    assert!(c.is_empty(), "trailing computed_entry bytes");
    ComputedEntryRecord {
        name,
        binding_key,
        options,
        valid_rows,
        since,
        first_present,
        state,
        state_before_last,
        checkpoint,
        pending,
        anchors,
        lost,
    }
}

fn encode_computed_entry(e: &ComputedEntryRecord) -> Vec<u8> {
    let mut out = Vec::new();
    write_str(&mut out, &e.name);
    write_str(&mut out, &e.binding_key);
    out.extend_from_slice(&e.options);
    write_u64(&mut out, e.valid_rows);
    write_u64(&mut out, e.since);
    match e.first_present {
        None => out.push(0),
        Some(v) => {
            out.push(1);
            write_u64(&mut out, v);
        }
    }
    encode_opt_endpoint(&mut out, e.state.as_ref());
    encode_opt_endpoint(&mut out, e.state_before_last.as_ref());
    encode_opt_checkpoint(&mut out, e.checkpoint.as_ref());
    encode_opt_checkpoint(&mut out, e.pending.as_ref());
    write_u64(&mut out, e.anchors.len() as u64);
    for anchor in &e.anchors {
        write_slice(&mut out, &encode_checkpoint(anchor));
    }
    match &e.lost {
        None => out.push(0),
        Some((tag, msg)) => {
            out.push(1);
            out.push(*tag);
            write_str(&mut out, msg);
        }
    }
    out
}

fn decode_binding(bytes: &[u8]) -> CheckpointBindingRecord {
    let mut c = bytes;
    let key = read_str(&mut c);
    let options = [read_u8(&mut c), read_u8(&mut c), read_u8(&mut c)];
    let history_start = read_u64(&mut c);
    let covered_start = read_u64(&mut c);
    let covered_end = read_u64(&mut c);
    let forming = read_bool(&mut c);
    let gen_count = read_u64(&mut c) as usize;
    let mut generations = Vec::with_capacity(gen_count);
    for _ in 0..gen_count {
        let start = read_u64(&mut c);
        let end = read_u64(&mut c);
        let w0 = read_u64(&mut c);
        let w1 = read_u64(&mut c);
        let w2 = read_u64(&mut c);
        generations.push(GenerationSpanRecord {
            start,
            end,
            words: [w0, w1, w2],
        });
    }
    assert!(c.is_empty(), "trailing binding bytes");
    CheckpointBindingRecord {
        key,
        options,
        history_start,
        covered_start,
        covered_end,
        forming,
        generations,
    }
}

fn encode_binding(b: &CheckpointBindingRecord) -> Vec<u8> {
    let mut out = Vec::new();
    write_str(&mut out, &b.key);
    out.extend_from_slice(&b.options);
    write_u64(&mut out, b.history_start);
    write_u64(&mut out, b.covered_start);
    write_u64(&mut out, b.covered_end);
    out.push(u8::from(b.forming));
    write_u64(&mut out, b.generations.len() as u64);
    for g in &b.generations {
        write_u64(&mut out, g.start);
        write_u64(&mut out, g.end);
        for w in g.words {
            write_u64(&mut out, w);
        }
    }
    out
}

fn decode_opt_endpoint(c: &mut &[u8]) -> Option<EndpointRecord> {
    if !read_bool(c) {
        return None;
    }
    let binding = decode_binding(read_slice(c));
    let state_bytes = read_slice(c).to_vec();
    Some(EndpointRecord {
        binding,
        state_bytes,
    })
}

fn encode_opt_endpoint(out: &mut Vec<u8>, ep: Option<&EndpointRecord>) {
    match ep {
        None => out.push(0),
        Some(ep) => {
            out.push(1);
            write_slice(out, &encode_binding(&ep.binding));
            write_slice(out, &ep.state_bytes);
        }
    }
}

fn decode_opt_checkpoint(c: &mut &[u8]) -> Option<CheckpointRecord> {
    if !read_bool(c) {
        return None;
    }
    Some(decode_checkpoint(read_slice(c)))
}

fn encode_opt_checkpoint(out: &mut Vec<u8>, cp: Option<&CheckpointRecord>) {
    match cp {
        None => out.push(0),
        Some(cp) => {
            out.push(1);
            write_slice(out, &encode_checkpoint(cp));
        }
    }
}

fn decode_checkpoint(bytes: &[u8]) -> CheckpointRecord {
    let mut c = bytes;
    let binding = decode_binding(read_slice(&mut c));
    let payload = if read_bool(&mut c) {
        let state_bytes = read_slice(&mut c).to_vec();
        let trailing_bytes = c.to_vec();
        CheckpointPayloadRecord::State {
            state_bytes,
            trailing_bytes,
        }
    } else {
        let count = read_u64(&mut c) as usize;
        let mut raw = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_str(&mut c);
            let col_bytes = read_slice(&mut c).to_vec();
            raw.push((name, col_bytes));
        }
        assert!(c.is_empty(), "trailing raw checkpoint bytes");
        CheckpointPayloadRecord::Raw(raw)
    };
    CheckpointRecord { binding, payload }
}

fn encode_checkpoint(cp: &CheckpointRecord) -> Vec<u8> {
    let mut out = Vec::new();
    write_slice(&mut out, &encode_binding(&cp.binding));
    match &cp.payload {
        CheckpointPayloadRecord::State {
            state_bytes,
            trailing_bytes,
        } => {
            out.push(1);
            write_slice(&mut out, state_bytes);
            out.extend_from_slice(trailing_bytes);
        }
        CheckpointPayloadRecord::Raw(raw) => {
            out.push(0);
            write_u64(&mut out, raw.len() as u64);
            for (name, col_bytes) in raw {
                write_str(&mut out, name);
                write_slice(&mut out, col_bytes);
            }
        }
    }
    out
}

fn read_u8(c: &mut &[u8]) -> u8 {
    let (&b, rest) = c.split_first().expect("truncated u8");
    *c = rest;
    b
}

fn read_bool(c: &mut &[u8]) -> bool {
    match read_u8(c) {
        0 => false,
        1 => true,
        other => panic!("invalid bool byte {other}"),
    }
}

fn read_u64(c: &mut &[u8]) -> u64 {
    let (head, rest) = c.split_at(8);
    *c = rest;
    u64::from_le_bytes(head.try_into().expect("8 bytes"))
}

fn read_slice<'a>(c: &mut &'a [u8]) -> &'a [u8] {
    let len = read_u64(c) as usize;
    let (head, rest) = c.split_at(len);
    *c = rest;
    head
}

fn read_str(c: &mut &[u8]) -> String {
    std::str::from_utf8(read_slice(c)).expect("utf8").to_owned()
}

fn read_opt_str(c: &mut &[u8]) -> Option<String> {
    if read_bool(c) {
        Some(read_str(c))
    } else {
        None
    }
}

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_slice(out: &mut Vec<u8>, bytes: &[u8]) {
    write_u64(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_slice(out, s.as_bytes());
}

fn write_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        None => out.push(0),
        Some(s) => {
            out.push(1);
            write_str(out, s);
        }
    }
}
