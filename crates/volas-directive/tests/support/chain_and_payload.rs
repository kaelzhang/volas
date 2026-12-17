#![allow(dead_code)]

//! Additional `VOLASCT1` / `VOLASIS1` / `CarriedState` / `Column` wire-level
//! test helpers for chain-state and NA/raw-checkpoint decoder-boundary tests.

const VOLASCT1_MAGIC: &[u8; 8] = b"VOLASCT1";
const VOLASIS1_MAGIC: &[u8; 8] = b"VOLASIS1";
const WORD_BYTES: usize = 8;
const BINDING_WORDS: usize = 24;
const VOLASIS1_HEADER_BYTES: usize = VOLASIS1_MAGIC.len() + (1 + BINDING_WORDS) * WORD_BYTES;

/// Decoded `VOLASIS1` indicator state record preserving the 24-word binding header
/// and exposing the `f64` word payload for targeted single-invariant mutation.
#[derive(Clone, Debug)]
pub struct Volasis1Record {
    binding_bytes: [u8; BINDING_WORDS * WORD_BYTES],
    pub words: Vec<f64>,
}

impl Volasis1Record {
    pub fn unpack(bytes: &[u8]) -> Self {
        assert!(
            bytes.len() >= VOLASIS1_HEADER_BYTES,
            "VOLASIS1 shorter than header"
        );
        assert_eq!(&bytes[..VOLASIS1_MAGIC.len()], VOLASIS1_MAGIC, "bad VOLASIS1 magic");
        let count_off = VOLASIS1_MAGIC.len();
        let count = u64::from_le_bytes(
            bytes[count_off..count_off + WORD_BYTES]
                .try_into()
                .expect("8 bytes"),
        ) as usize;
        let binding_start = count_off + WORD_BYTES;
        let mut binding_bytes = [0u8; BINDING_WORDS * WORD_BYTES];
        binding_bytes.copy_from_slice(&bytes[binding_start..VOLASIS1_HEADER_BYTES]);
        let payload = &bytes[VOLASIS1_HEADER_BYTES..];
        assert_eq!(
            payload.len(),
            count * WORD_BYTES,
            "VOLASIS1 payload length disagrees with word count"
        );
        let words = payload
            .chunks_exact(WORD_BYTES)
            .map(|c| f64::from_bits(u64::from_le_bytes(c.try_into().expect("8 bytes"))))
            .collect();
        Self {
            binding_bytes,
            words,
        }
    }

    pub fn pack(&self) -> Vec<u8> {
        let count = self.words.len() as u64;
        let mut out = Vec::with_capacity(VOLASIS1_HEADER_BYTES + self.words.len() * WORD_BYTES);
        out.extend_from_slice(VOLASIS1_MAGIC);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&self.binding_bytes);
        for &w in &self.words {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        out
    }
}

/// Unpack a `CarriedState::Single` (`tag == 0`) payload into its inner `VOLASIS1` bytes.
pub fn unpack_single_carried(carried: &[u8]) -> Vec<u8> {
    let mut c = carried;
    let tag = read_u8(&mut c);
    assert_eq!(tag, 0, "expected Single CarriedState tag 0");
    let payload = read_slice(&mut c).to_vec();
    assert!(c.is_empty(), "trailing bytes in Single CarriedState");
    payload
}

/// Pack inner `VOLASIS1` bytes into a `CarriedState::Single` (`tag == 0`) payload.
pub fn pack_single_carried(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 8 + payload.len());
    out.push(0);
    write_slice(&mut out, payload);
    out
}

/// Grow the `VOLASIS1` word array inside a `CarriedState::Single` by appending `extra_word`.
pub fn grow_single_kernel_word(carried: &[u8], extra_word: f64) -> Vec<u8> {
    let inner = unpack_single_carried(carried);
    let mut rec = Volasis1Record::unpack(&inner);
    rec.words.push(extra_word);
    pack_single_carried(&rec.pack())
}

/// Truncate the `VOLASIS1` word array inside a `CarriedState::Single` by `drop_words`.
pub fn truncate_single_kernel_words(carried: &[u8], drop_words: usize) -> Vec<u8> {
    let inner = unpack_single_carried(carried);
    let mut rec = Volasis1Record::unpack(&inner);
    let keep = rec.words.len().saturating_sub(drop_words);
    rec.words.truncate(keep);
    pack_single_carried(&rec.pack())
}

/// Replace a single `f64` word inside a `CarriedState::Single`'s `VOLASIS1` payload.
pub fn set_single_kernel_word(carried: &[u8], index: usize, value: f64) -> Vec<u8> {
    let inner = unpack_single_carried(carried);
    let mut rec = Volasis1Record::unpack(&inner);
    rec.words[index] = value;
    pack_single_carried(&rec.pack())
}

/// Decoded `CarriedState::Chain` (`tag == 1`) payload.
#[derive(Clone, Debug)]
pub struct CarriedChainRecord {
    pub tag: u8,
    pub next_row: u64,
    pub stage_count_override: Option<u64>,
    pub stages: Vec<(Vec<u8>, Vec<u8>)>,
    pub trailing_bytes: Vec<u8>,
}

impl CarriedChainRecord {
    pub fn decode(bytes: &[u8]) -> Self {
        let mut c = bytes;
        let tag = read_u8(&mut c);
        assert_eq!(tag, 1, "expected Chain CarriedState tag 1");
        let next_row = read_u64(&mut c);
        let count = read_u64(&mut c) as usize;
        let mut stages = Vec::with_capacity(count);
        for _ in 0..count {
            let state_bytes = read_slice(&mut c).to_vec();
            let tail_bytes = read_slice(&mut c).to_vec();
            stages.push((state_bytes, tail_bytes));
        }
        assert!(c.is_empty(), "trailing bytes in Chain CarriedState");
        Self {
            tag,
            next_row,
            stage_count_override: None,
            stages,
            trailing_bytes: Vec::new(),
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.tag);
        write_u64(&mut out, self.next_row);
        let declared_count = self.stage_count_override.unwrap_or(self.stages.len() as u64);
        write_u64(&mut out, declared_count);
        for (state_bytes, tail_bytes) in &self.stages {
            write_slice(&mut out, state_bytes);
            write_slice(&mut out, tail_bytes);
        }
        out.extend_from_slice(&self.trailing_bytes);
        out
    }
}

/// Rebuild a `VOLASCT1` envelope with one section tag omitted and a valid FNV-1a digest.
pub fn omit_volasct1_section(record_bytes: &[u8], omit_tag: u8) -> Vec<u8> {
    assert!(record_bytes.len() >= VOLASCT1_MAGIC.len() + 8);
    assert_eq!(&record_bytes[..VOLASCT1_MAGIC.len()], VOLASCT1_MAGIC);
    let body = &record_bytes[..record_bytes.len() - 8];
    let mut cursor = &body[VOLASCT1_MAGIC.len()..];

    let mut out = Vec::new();
    out.extend_from_slice(VOLASCT1_MAGIC);
    let mut omitted = false;
    while !cursor.is_empty() {
        let tag = read_u8(&mut cursor);
        let payload = read_slice(&mut cursor);
        if tag == omit_tag {
            omitted = true;
            continue;
        }
        out.push(tag);
        write_slice(&mut out, payload);
    }
    assert!(omitted, "expected section tag {omit_tag} to be present");
    let digest = fnv1a(&out);
    out.extend_from_slice(&digest.to_le_bytes());
    out
}

/// Rebuild a `VOLASCT1` envelope where the first computed entry's `state` endpoint
/// has an empty (missing) binding slice, preserving a valid envelope and FNV-1a digest.
pub fn clear_first_endpoint_binding_slice(record_bytes: &[u8]) -> Vec<u8> {
    const TAG_COMPUTED_ENTRIES: u8 = 5;
    let body = &record_bytes[..record_bytes.len() - 8];
    let mut cursor = &body[VOLASCT1_MAGIC.len()..];

    let mut out = Vec::new();
    out.extend_from_slice(VOLASCT1_MAGIC);
    while !cursor.is_empty() {
        let tag = read_u8(&mut cursor);
        let payload = read_slice(&mut cursor);
        if tag != TAG_COMPUTED_ENTRIES {
            out.push(tag);
            write_slice(&mut out, payload);
            continue;
        }
        let mut pc = payload;
        let count = read_u64(&mut pc);
        assert!(count >= 1, "expected at least one computed entry");
        let entry0 = read_slice(&mut pc);
        let rest_entries = pc;

        let mut ec = entry0;
        let mut new_entry = Vec::new();
        // Copy name, binding_key, options[3], valid_rows, since, first_present
        let name = read_slice(&mut ec);
        write_slice(&mut new_entry, name);
        let bkey = read_slice(&mut ec);
        write_slice(&mut new_entry, bkey);
        new_entry.extend_from_slice(&ec[..3]);
        ec = &ec[3..];
        let valid_rows = read_u64(&mut ec);
        write_u64(&mut new_entry, valid_rows);
        let since = read_u64(&mut ec);
        write_u64(&mut new_entry, since);
        let has_fp = read_u8(&mut ec);
        new_entry.push(has_fp);
        if has_fp != 0 {
            let fp = read_u64(&mut ec);
            write_u64(&mut new_entry, fp);
        }
        // State endpoint: [has_state = 1, binding_slice, state_slice]
        let has_state = read_u8(&mut ec);
        assert_eq!(has_state, 1, "expected state endpoint to be present");
        new_entry.push(1);
        let _old_binding = read_slice(&mut ec);
        write_slice(&mut new_entry, &[]); // empty/missing binding slice
        new_entry.extend_from_slice(ec); // state_slice + rest of entry verbatim

        let mut new_section = Vec::new();
        write_u64(&mut new_section, count);
        write_slice(&mut new_section, &new_entry);
        new_section.extend_from_slice(rest_entries);

        out.push(tag);
        write_slice(&mut out, &new_section);
    }
    let digest = fnv1a(&out);
    out.extend_from_slice(&digest.to_le_bytes());
    out
}

/// Produce a truncated `Column::encode_record` payload with 1 byte dropped from
/// the validity flag region (modeling a short validity mask).
pub fn truncate_column_record_mask(col_bytes: &[u8]) -> Vec<u8> {
    // Wire format: [dtype_tag: u8, rows: u64, flags: [u8; rows], values...]
    assert!(col_bytes.len() > 1 + 8);
    let rows = u64::from_le_bytes(col_bytes[1..9].try_into().expect("8 bytes")) as usize;
    assert!(rows >= 1);
    let mut out = Vec::with_capacity(col_bytes.len() - 1);
    out.extend_from_slice(&col_bytes[..1 + 8 + rows - 1]);
    out.extend_from_slice(&col_bytes[1 + 8 + rows..]);
    out
}

/// Produce a `Column::encode_record` payload with an invalid validity flag byte (`2`).
pub fn corrupt_column_record_validity_flag(col_bytes: &[u8], row: usize, flag: u8) -> Vec<u8> {
    let mut out = col_bytes.to_vec();
    out[1 + 8 + row] = flag;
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

fn read_u8(c: &mut &[u8]) -> u8 {
    let (&b, rest) = c.split_first().expect("truncated u8");
    *c = rest;
    b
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

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_slice(out: &mut Vec<u8>, bytes: &[u8]) {
    write_u64(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}
