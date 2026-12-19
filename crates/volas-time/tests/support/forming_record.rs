#![allow(dead_code)]

use volas_core::materialization::AdmittedVec;
use volas_core::{DataFrame, MemoryBudget};
use volas_time::FormingBar;

/// Decoded, mutable view of a `FormingBar` binary record (`FORMAT = 1`).
#[derive(Clone, Debug)]
pub struct FormingRecord {
    pub format: u8,
    pub label: String,
    pub default_op: String,
    pub ohlcv_defaults: bool,
    pub skipna: bool,
    pub nan_policy: u8,
    pub min_count: u64,
    pub overrides: Vec<(String, String)>,
    pub state_tag: u8,
    pub raw_frame_bytes: Vec<u8>,
}

impl FormingRecord {
    pub fn from_forming(bar: &FormingBar, budget: &mut MemoryBudget) -> Self {
        let bytes = encode_forming(bar, budget);
        Self::decode(&bytes)
    }

    pub fn decode(bytes: &[u8]) -> Self {
        let mut cursor = bytes;
        let format = read_u8(&mut cursor);
        let label = read_str(&mut cursor);
        let default_op = read_str(&mut cursor);
        let ohlcv_defaults = read_u8(&mut cursor) != 0;
        let skipna = read_u8(&mut cursor) != 0;
        let nan_policy = read_u8(&mut cursor);
        let min_count = read_u64(&mut cursor);
        let count = read_u64(&mut cursor) as usize;
        let mut overrides = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_str(&mut cursor);
            let op = read_str(&mut cursor);
            overrides.push((name, op));
        }
        let state_tag = read_u8(&mut cursor);
        let raw_frame_bytes = cursor.to_vec();
        Self {
            format,
            label,
            default_op,
            ohlcv_defaults,
            skipna,
            nan_policy,
            min_count,
            overrides,
            state_tag,
            raw_frame_bytes,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.format);
        write_str(&mut out, &self.label);
        write_str(&mut out, &self.default_op);
        out.push(u8::from(self.ohlcv_defaults));
        out.push(u8::from(self.skipna));
        out.push(self.nan_policy);
        out.extend_from_slice(&self.min_count.to_le_bytes());
        out.extend_from_slice(&(self.overrides.len() as u64).to_le_bytes());
        for (name, op) in &self.overrides {
            write_str(&mut out, name);
            write_str(&mut out, op);
        }
        out.push(self.state_tag);
        out.extend_from_slice(&self.raw_frame_bytes);
        out
    }

    pub fn set_raw_frame(&mut self, frame: &DataFrame, budget: &mut MemoryBudget) {
        self.raw_frame_bytes = encode_frame(frame, budget);
    }
}

pub fn encode_forming(bar: &FormingBar, budget: &mut MemoryBudget) -> Vec<u8> {
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink("test forming record");
        let mut out: AdmittedVec<u8> = sink.vec(64).expect("admit test vec");
        bar.encode_state(&mut out, &mut sink).expect("encode forming bar");
        out
    };
    scope.commit();
    out.as_slice().to_vec()
}

pub fn encode_frame(frame: &DataFrame, budget: &mut MemoryBudget) -> Vec<u8> {
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink("test raw frame");
        let mut out: AdmittedVec<u8> = sink.vec(64).expect("admit test vec");
        frame.encode_record(&mut out, &mut sink).expect("encode raw frame");
        out
    };
    scope.commit();
    out.as_slice().to_vec()
}

fn read_u8(cursor: &mut &[u8]) -> u8 {
    let (&b, rest) = cursor.split_first().expect("truncated u8");
    *cursor = rest;
    b
}

fn read_u64(cursor: &mut &[u8]) -> u64 {
    let (head, rest) = cursor.split_at(8);
    *cursor = rest;
    u64::from_le_bytes(head.try_into().expect("8 bytes"))
}

fn read_str(cursor: &mut &[u8]) -> String {
    let len = read_u64(cursor) as usize;
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    std::str::from_utf8(head).expect("utf-8").to_owned()
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
