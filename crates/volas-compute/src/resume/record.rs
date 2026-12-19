//! Bound indicator state records. The layout is interpreted by the bound kernel.

use volas_core::Result;
use volas_core::materialization::{AdmittedVec, AllocSink};

use super::{BINDING, IndicatorCodec, IndicatorState, Words, capacity_error, invalid_state};

const MAGIC: &[u8; 8] = b"VOLASIS1";
const WORD_BYTES: usize = size_of::<u64>();
const RECORD_HEADER: usize = MAGIC.len() + (1 + BINDING) * WORD_BYTES;

impl IndicatorCodec {
    pub fn encode_state(
        &self, state: &IndicatorState, out: &mut AdmittedVec<u8>, workspace: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        self.require_state(state)?;
        let words = state.record_words(workspace)?;
        let count = u64::try_from(words.len()).map_err(|_| capacity_error())?;
        let bytes = words.len().checked_mul(WORD_BYTES)
            .and_then(|len| RECORD_HEADER.checked_add(len)).ok_or_else(capacity_error)?;

        // Reserve the whole append before touching the destination.
        out.try_reserve_exact(bytes, workspace)?;
        out.try_extend_from_slice(MAGIC, workspace)?;
        out.try_extend_from_slice(&count.to_le_bytes(), workspace)?;
        for word in self.binding.iter().chain(words.as_slice()) {
            out.try_extend_from_slice(&word.to_bits().to_le_bytes(), workspace)?;
        }
        Ok(())
    }

    pub fn decode_state(
        &self, bytes: &[u8], workspace: &mut AllocSink<'_, '_>,
    ) -> Result<IndicatorState> {
        self.decode_state_with_mavp_source(bytes, None, workspace)
    }

    pub fn decode_state_with_mavp_source(
        &self,
        bytes: &[u8],
        source: Option<&super::MavpSource>,
        workspace: &mut AllocSink<'_, '_>,
    ) -> Result<IndicatorState> {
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
                        super::mavp::covered::Covered::decode(self, specs, reader, Some(source), workspace)?;
                    return Ok(self.assemble(cursor, super::Body::MavpCovered(state)));
                }
            }
        }
        self.decode_words(reader, workspace)
    }
}

impl IndicatorState {
    pub fn next_row(&self) -> usize {
        self.cursor.next_row
    }

    pub fn fork(&self, workspace: &mut AllocSink<'_, '_>) -> Result<Self> {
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
                    super::pipeline::Pipeline::start_scalar_capture(spec, rows, workspace)?;
                let mut cloned =
                    codec.assemble(self.cursor, super::Body::Pipeline(Box::new(pipeline)));
                if cloned.copy_from(self) {
                    return Ok(cloned);
                }
            }
        }
        let words = self.record_words(workspace)?;
        if matches!(self.body, super::Body::MavpCovered(_)) {
            let specs = self.kernel.stage_specs().expect("MAVP stages");
            let slice = words.as_slice();
            let at = |i| slice[i];
            let reader = Words { at: &at, start: 0, len: slice.len() };
            let (cursor, state) =
                super::mavp::covered::Covered::decode_trusted(&codec, specs, reader, workspace)?;
            return Ok(codec.assemble(cursor, super::Body::MavpCovered(state)));
        }
        codec.restore(words.as_slice(), workspace)
    }

    fn record_words(&self, workspace: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<f64>> {
        let mut workspace = workspace.with_role("indicator record scratch");
        let width = self.word_len();
        let mut words = workspace.vec(width)?;
        for _ in 0..width {
            words.try_push(0.0, &mut workspace)?;
        }
        drop(workspace);
        self.write(words.as_mut_slice());
        Ok(words)
    }
}

fn read_word(bytes: &[u8], offset: usize) -> u64 {
    let start = offset * WORD_BYTES;
    u64::from_le_bytes(bytes[start..start + WORD_BYTES].try_into().expect("complete word"))
}
