#![allow(dead_code, unused_imports)]

//! Shared support for `IndicatorCodec::decode_state` decoder-boundary tests.
//!
//! Encodes real states through [`IndicatorCodec::encode_state_funded`], exposes the
//! `VOLASIS1` payload words for targeted single-invariant mutation, and re-packs
//! a structurally valid `VOLASIS1` envelope (valid magic, word count, and
//! 24-word binding) so every test exercises semantic validation inside
//! `IndicatorCodec::decode_state` / `decode_state_with_mavp_source`.

use std::ops::Range;

use volas_compute::resume::{IndicatorCodec, IndicatorState, MavpSource};
use volas_core::budget::{MemoryBudget, MemoryReservation};
pub use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::{Column, Validity, VolasError};

pub const MAGIC: &[u8; 8] = b"VOLASIS1";
pub const WORD_BYTES: usize = size_of::<u64>();
pub const BINDING_WORDS: usize = 24;
pub const CURSOR_WORDS: usize = 7;
pub const HEADER_WORDS: usize = BINDING_WORDS + CURSOR_WORDS;
pub const RECORD_HEADER_BYTES: usize = MAGIC.len() + (1 + BINDING_WORDS) * WORD_BYTES;

pub const COMPACT_SMOOTHING_SCHEMA: f64 = 764_544.0;
pub const COMPACT_SMOOTHING_HEADER: usize = 10;

pub const SMOOTH_STAGE: usize = 13;
pub const SMOOTH_VALUE: usize = 4;
pub const SMOOTH_SCALE: usize = 5;
pub const SMOOTH_SEED_RESIDUAL: usize = 10;

pub const MASS_CASCADE_CURSOR: usize = 3;
pub const MASS_CASCADE: usize = MASS_CASCADE_CURSOR + 2 * SMOOTH_STAGE;

pub const WINDOW_SUMMARY: usize = 14 + 3 * 8;
pub const EXACT_NUMERATOR: usize = 82;
pub const KAMA_ACTIVITY: usize = 8 + 2 + 2 * EXACT_NUMERATOR + 3;
pub const HILBERT_CORE: usize = 3 + 50 + 2;

pub const MAVP_COVERED_SCHEMA: f64 = 765_217.0;
pub const MAVP_COUNT_OFFSET: usize = HEADER_WORDS;
pub const MAVP_RETAINED_COUNT_OFFSET: usize = HEADER_WORDS + 6;
pub const MAVP_HEADER_WORDS: usize = HEADER_WORDS + 10;
pub const MAVP_OBSERVATION_WORDS: usize = 3;
pub const MAVP_LANE_INDEX_WORDS: usize = 2;

/// Decoded `VOLASIS1` envelope preserving the exact binding bytes and `f64` word payload.
#[derive(Clone)]
pub struct StateRecord {
    binding_bytes: [u8; BINDING_WORDS * WORD_BYTES],
    pub words: Vec<f64>,
}

impl StateRecord {
    pub fn unpack(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= RECORD_HEADER_BYTES, "record shorter than VOLASIS1 header");
        assert_eq!(&bytes[..MAGIC.len()], MAGIC, "unexpected record magic");
        let count_offset = MAGIC.len();
        let count = u64::from_le_bytes(bytes[count_offset..count_offset + WORD_BYTES].try_into().unwrap()) as usize;
        let binding_start = count_offset + WORD_BYTES;
        let binding_end = RECORD_HEADER_BYTES;
        let mut binding_bytes = [0u8; BINDING_WORDS * WORD_BYTES];
        binding_bytes.copy_from_slice(&bytes[binding_start..binding_end]);
        let payload = &bytes[binding_end..];
        assert_eq!(payload.len(), count * WORD_BYTES, "payload byte length disagrees with word count");
        let mut words = Vec::with_capacity(count);
        for chunk in payload.chunks_exact(WORD_BYTES) {
            words.push(f64::from_bits(u64::from_le_bytes(chunk.try_into().unwrap())));
        }
        Self { binding_bytes, words }
    }

    pub fn pack(&self) -> Vec<u8> {
        let count = self.words.len() as u64;
        let mut out = Vec::with_capacity(RECORD_HEADER_BYTES + self.words.len() * WORD_BYTES);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&self.binding_bytes);
        for &word in &self.words {
            out.extend_from_slice(&word.to_bits().to_le_bytes());
        }
        out
    }

    pub fn is_compact_smoothing(&self) -> bool {
        self.words.first().copied() == Some(COMPACT_SMOOTHING_SCHEMA)
            && self.words.len() == COMPACT_SMOOTHING_HEADER + SMOOTH_STAGE - 4
    }

    pub fn body_offset(&self) -> usize {
        if self.is_compact_smoothing() {
            COMPACT_SMOOTHING_HEADER
        } else {
            HEADER_WORDS
        }
    }

    pub fn body(&self) -> &[f64] {
        let start = self.body_offset();
        &self.words[start..]
    }

    pub fn body_mut(&mut self) -> &mut [f64] {
        let start = self.body_offset();
        &mut self.words[start..]
    }

    pub fn word_bits(&self) -> Vec<u64> {
        self.words.iter().map(|w| w.to_bits()).collect()
    }
}

pub fn encode_record(codec: &IndicatorCodec, state: &IndicatorState, res: &mut MemoryReservation) -> StateRecord {
    let mut bytes = Vec::new();
    codec.encode_state_funded(state, &mut bytes, res).expect("encode state");
    let record = StateRecord::unpack(bytes.as_slice());
    let cap = bytes.capacity() as u64;
    drop(bytes);
    res.shrink(cap);
    record
}

pub fn capture_record(
    codec: &IndicatorCodec,
    columns: &[&Column],
    origin: usize,
    rows: Range<usize>,
    res: &mut MemoryReservation,
) -> StateRecord {
    let state = codec.capture(columns, origin, rows, res).expect("capture state");
    encode_record(codec, &state, res)
}

pub fn capture_mavp_covered_record(
    codec: &IndicatorCodec,
    prices: &Column,
    periods: &Column,
    coverage: Range<usize>,
    keep_from: usize,
    rows: Range<usize>,
    res: &mut MemoryReservation,
) -> StateRecord {
    let source = MavpSource::new(prices, periods, coverage.clone(), keep_from).expect("mavp source");
    let mut captured = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput {
                columns: &[prices, periods],
                origin: volas_core::PhysicalRow(coverage.start),
            },
            rows: volas_core::PhysicalRow(rows.start)..volas_core::PhysicalRow(rows.end),
            marks: &[],
            initial: None,
        })
        .expect("prepare mavp capture")
        .capture(res)
        .expect("capture mavp");
    codec
        .retain_mavp_prefix(&mut captured.end, &source, res)
        .expect("retain mavp prefix");
    let record = encode_record(codec, &captured.end, res);
    let restored = codec
        .decode_state_with_mavp_source(&record.pack(), Some(&source), res)
        .expect("restore mavp");
    encode_record(codec, &restored, res)
}

/// Return `(obs_count, lane_start_offset)` for a `MAVP_COVERED` word buffer.
pub fn mavp_layout(words: &[f64]) -> (usize, usize) {
    assert_eq!(words[0], MAVP_COVERED_SCHEMA, "expected MAVP covered schema");
    let low = words[MAVP_RETAINED_COUNT_OFFSET] as u64;
    let high = words[MAVP_RETAINED_COUNT_OFFSET + 1] as u64;
    let obs_count = (low + (high << 32)) as usize;
    let lane_start = MAVP_HEADER_WORDS + obs_count * MAVP_OBSERVATION_WORDS;
    (obs_count, lane_start)
}

pub fn assert_invalid_state<T>(result: volas_core::Result<T>, context: &str) {
    match result {
        Err(VolasError::Value(msg)) => {
            assert!(
                msg.contains("invalid indicator state"),
                "{context}: expected 'invalid indicator state', got VolasError::Value({msg:?})"
            );
        }
        Err(other) => panic!("{context}: expected VolasError::Value, got {other:?}"),
        Ok(_) => panic!("{context}: expected Err(VolasError::Value), but decoder accepted tampered state"),
    }
}

pub fn with_budget<R>(cap_bytes: Option<u64>, f: impl FnOnce(&mut MemoryReservation) -> R) -> R {
    let budget = match cap_bytes {
        Some(cap) => ar7_capped_budget(cap),
        None => ar7_tracked_budget(),
    };
    let result = {
        let mut res = budget
            .try_reserve(0, "continuation decode test")
            .expect("zero reserve");
        f(&mut res)
    };
    assert_eq!(
        budget.report().reserved_bytes,
        0,
        "memory budget leaked debit after decode test"
    );
    result
}

pub fn ar7_budget() -> MemoryBudget {
    ar7_tracked_budget()
}

pub struct Ohlcv {
    pub open: Column,
    pub high: Column,
    pub low: Column,
    pub close: Column,
    pub volume: Column,
    pub periods: Column,
}

/// Deterministic OHLCV columns matching `test_resume_admission.py::_ohlcv(n)`.
pub fn ohlcv(n: usize) -> Ohlcv {
    let close: Vec<f64> = (0..n)
        .map(|i| 100.0 + (i % 7) as f64 + 0.5 * ((i as f64) * 0.31).sin())
        .collect();
    let open: Vec<f64> = close.iter().map(|c| c - 0.5).collect();
    let high: Vec<f64> = close.iter().map(|c| c + 2.0).collect();
    let low: Vec<f64> = close.iter().map(|c| c - 2.0).collect();
    let volume: Vec<f64> = (0..n).map(|i| 100.0 + ((i * 13) % 50) as f64).collect();
    let periods: Vec<f64> = vec![3.0; n];
    Ohlcv {
        open: Column::f64(open),
        high: Column::f64(high),
        low: Column::f64(low),
        close: Column::f64(close),
        volume: Column::f64(volume),
        periods: Column::f64(periods),
    }
}

/// Deterministic smooth random-walk-like price series (no external RNG crate needed).
pub fn price_walk(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut acc = 100.0_f64;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        acc += (u - 0.5) * 2.0;
        out.push(acc);
    }
    out
}

pub fn f64_with_mask(values: Vec<f64>, valid: &[bool]) -> Column {
    assert_eq!(values.len(), valid.len());
    let validity = Validity::from_valid_iter(values.len(), valid.iter().copied())
        .expect("valid mask");
    Column::from_f64_buffer(volas_core::Buffer::from(values), validity).expect("valid masked column")
}
