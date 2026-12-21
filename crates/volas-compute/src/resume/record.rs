//! Bound indicator state records. The layout is interpreted by the bound kernel.

use volas_core::budget::{try_grow_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::Result;

use crate::buf::{alloc_filled, drop_vec};

use super::{
    BINDING, IndicatorCodec, IndicatorState, ReservationArg, Words, capacity_error, invalid_state,
};

const MAGIC: &[u8; 8] = b"VOLASIS1";
const WORD_BYTES: usize = size_of::<u64>();
const RECORD_HEADER: usize = MAGIC.len() + (1 + BINDING) * WORD_BYTES;

impl IndicatorCodec {
    /// Encode `state` onto `out`, funding any growth on `res` (AR7).
    pub fn encode_state_funded(
        &self,
        state: &IndicatorState,
        out: &mut Vec<u8>,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        self.require_state(state)?;
        let words = state.record_words(res)?;
        let result = (|| -> Result<()> {
            let count = u64::try_from(words.len()).map_err(|_| capacity_error())?;
            let bytes = words
                .len()
                .checked_mul(WORD_BYTES)
                .and_then(|len| RECORD_HEADER.checked_add(len))
                .ok_or_else(capacity_error)?;
            let needed = out.len().checked_add(bytes).ok_or_else(capacity_error)?;
            // Reserve the whole append before touching the destination.
            if needed > out.capacity() {
                try_grow_exact_vec(out, needed, res, "indicator state record")?;
            }
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&count.to_le_bytes());
            for word in self.binding.iter().chain(words.as_slice()) {
                out.extend_from_slice(&word.to_bits().to_le_bytes());
            }
            Ok(())
        })();
        drop_vec(words, res);
        result
    }

    // M26 compat: deleted in Step 10 Contract
    pub fn encode_state(
        &self,
        state: &IndicatorState,
        out: &mut volas_core::materialization::AdmittedVec<u8>,
        sink: &mut volas_core::materialization::AllocSink<'_, '_>,
    ) -> Result<()> {
        let budget = MemoryBudget::try_tracked_with_quantum(1)?;
        let mut res = budget.try_reserve(0, "indicator state record")?;
        let mut buf = Vec::new();
        let encoded = self.encode_state_funded(state, &mut buf, &mut res);
        let result = encoded.and_then(|()| {
            out.try_reserve_exact(buf.len(), sink)?;
            out.try_extend_from_slice(&buf, sink)
        });
        drop_vec(buf, &mut res);
        result
    }

    pub fn decode_state(
        &self,
        bytes: &[u8],
        res: &mut impl ReservationArg,
    ) -> Result<IndicatorState> {
        self.decode_state_with_mavp_source(bytes, None, res)
    }

    pub fn decode_state_with_mavp_source(
        &self,
        bytes: &[u8],
        source: Option<&super::MavpSource>,
        res: &mut impl ReservationArg,
    ) -> Result<IndicatorState> {
        res.with_ar7_reservation("indicator state", |res| {
            let (header, payload) = bytes.split_at_checked(RECORD_HEADER).ok_or_else(invalid_state)?;
            if &header[..MAGIC.len()] != MAGIC {
                return Err(invalid_state());
            }
            let header = &header[MAGIC.len()..];
            let count = usize::try_from(read_word(header, 0)).map_err(|_| invalid_state())?;
            if count.checked_mul(WORD_BYTES) != Some(payload.len())
                || self.binding.iter().enumerate().any(|(i, value)| value.to_bits() != read_word(header, i + 1))
            {
                return Err(invalid_state());
            }
            let at = |i| f64::from_bits(read_word(payload, i));
            self.inspect_words(count, at)?;
            let reader = Words { at: &at, start: 0, len: count };
            if let Some(source) = source {
                if let Some(specs @ super::StageSpecs::Mavp { .. }) = self.kernel.stage_specs() {
                    if super::mavp::covered::Covered::is_record(reader) {
                        let (cursor, state) =
                            super::mavp::covered::Covered::decode(self, specs, reader, Some(source), res)?;
                        return Ok(self.assemble(cursor, super::Body::MavpCovered(state)));
                    }
                }
            }
            self.decode_words(reader, res)
        })
    }
}

impl IndicatorState {
    pub fn next_row(&self) -> usize {
        self.cursor.next_row
    }

    pub fn fork(&self, res: &mut impl ReservationArg) -> Result<Self> {
        res.with_ar7_reservation("indicator state", |res| self.fork_in(res))
    }

    pub(super) fn fork_in(&self, res: &mut MemoryReservation) -> Result<Self> {
        let codec = IndicatorCodec {
            kernel: self.kernel.clone(),
            options: self.options,
            binding: self.binding,
        };
        if matches!(self.body, super::Body::Pipeline(_)) {
            if let Some(spec) = super::pipeline::PipelineSpec::of(&self.kernel)
                .filter(|spec| spec.can_finish_from_scalar_tail())
            {
                let rows = self.cursor.range().len().max(1);
                let pipeline =
                    super::pipeline::Pipeline::start_scalar_capture(spec, rows, res)?;
                let mut cloned =
                    codec.assemble(self.cursor, super::Body::Pipeline(Box::new(pipeline)));
                if cloned.copy_from(self) {
                    return Ok(cloned);
                }
            }
        }
        let words = self.record_words(res)?;
        let restored = if matches!(self.body, super::Body::MavpCovered(_)) {
            let specs = self.kernel.stage_specs().expect("MAVP stages");
            let slice = words.as_slice();
            let at = |i| slice[i];
            let reader = Words { at: &at, start: 0, len: slice.len() };
            super::mavp::covered::Covered::decode_trusted(&codec, specs, reader, res)
                .map(|(cursor, state)| codec.assemble(cursor, super::Body::MavpCovered(state)))
        } else {
            codec.restore(words.as_slice(), res)
        };
        drop_vec(words, res);
        restored
    }

    fn record_words(&self, res: &mut MemoryReservation) -> Result<Vec<f64>> {
        let width = self.word_len();
        let mut words = alloc_filled(res, width, 0.0, "indicator record scratch")?;
        self.write(words.as_mut_slice());
        Ok(words)
    }
}

fn read_word(bytes: &[u8], offset: usize) -> u64 {
    let start = offset * WORD_BYTES;
    u64::from_le_bytes(bytes[start..start + WORD_BYTES].try_into().expect("complete word"))
}
