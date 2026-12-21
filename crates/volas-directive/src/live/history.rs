//! Continuation checkpoints, source bindings, and periodic anchors.

use std::ops::Range;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryReservation, OwnerDescriptor, TrackedHandle};
use volas_core::{Column, Result, VolasError};

use super::generation::GenerationSpan;
use super::state_buffer::CarriedState;

mod anchors;

pub(crate) use anchors::{AnchorView, Anchors, ANCHOR_SPACING};
pub use crate::lookback::Reach;
pub use crate::spec::History;

/// Whether a checkpoint sits at the open/forming trailing row or a closed interior row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointPhase {
    Closed,
    Forming,
}

impl CheckpointPhase {
    pub(crate) fn at_boundary(covered_end: usize, frame_end: usize, has_rows: bool) -> Self {
        if has_rows && covered_end == frame_end {
            Self::Forming
        } else {
            Self::Closed
        }
    }
}

/// Source identity and coordinate coverage proving a checkpoint or endpoint state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointBinding {
    pub(crate) key: Arc<str>,
    pub(crate) options: IndicatorOptions,
    pub(crate) history_start: usize,
    pub(crate) covered: Range<usize>,
    pub(crate) phase: CheckpointPhase,
    pub(crate) generations: Vec<GenerationSpan>,
}

impl CheckpointBinding {
    pub(crate) fn valid_extent(&self) -> bool {
        !self.covered.is_empty() && self.covered.start >= self.history_start
    }

    pub(crate) fn fits_frame(&self, origin: usize, height: usize) -> bool {
        let end = origin + height;
        self.covered.end <= end
            && (self.covered.end < end || height == 0 || self.phase == CheckpointPhase::Forming)
    }

    pub(crate) fn same_history(&self, key: &str, options: IndicatorOptions, since: usize) -> bool {
        self.key.as_ref() == key && self.options == options && self.history_start == since
    }
}

/// Backing storage for raw checkpoint columns (either owned or budget-admitted).
#[derive(Clone, Debug)]
pub(crate) enum RawColumns {
    Owned(Box<[(String, Column)]>),
    Admitted(TrackedHandle<Vec<(String, Column)>>),
}

impl Default for RawColumns {
    #[inline]
    fn default() -> Self {
        Self::Owned(Box::default())
    }
}

impl std::ops::Deref for RawColumns {
    type Target = [(String, Column)];

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(b) => b,
            Self::Admitted(a) => a.as_slice(),
        }
    }
}

/// A verified continuation checkpoint at absolute row `at` (`covered.end - 1`).
#[derive(Clone, Debug)]
pub(crate) struct Checkpoint {
    pub(crate) at: usize,
    binding: Arc<CheckpointBinding>,
    pub(crate) state: Option<Arc<CarriedState>>,
    pub(crate) raw: RawColumns,
}

pub(crate) type CheckpointRef = TrackedHandle<Checkpoint>;

impl Checkpoint {
    pub(crate) fn with_state(binding: CheckpointBinding, state: Arc<CarriedState>) -> Result<Self> {
        if !binding.valid_extent() || state.next_row() != binding.covered.end {
            return Err(VolasError::Value("invalid stateful checkpoint extent".into()));
        }
        let at = binding.covered.end - 1;
        Ok(Self {
            at,
            binding: Arc::new(binding),
            state: Some(state),
            raw: RawColumns::default(),
        })
    }

    pub(crate) fn with_raw_funded(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        res: MemoryReservation,
    ) -> Result<Self> {
        if let Err(err) = Self::validate_raw(&binding, &raw) {
            // Drop backing storage strictly before refunding `res` (AR7 §5.2).
            drop(raw);
            drop(res);
            return Err(err);
        }
        let at = binding.covered.end - 1;
        let bytes = (raw.capacity() as u128)
            .saturating_mul(std::mem::size_of::<(String, Column)>() as u128)
            .saturating_add(raw.iter().map(|(s, _)| s.capacity() as u128).sum::<u128>())
            .min(u64::MAX as u128) as u64;
        let admitted = TrackedHandle::try_new(raw, res, bytes, "raw checkpoint columns")?;
        Ok(Self {
            at,
            binding: Arc::new(binding),
            state: None,
            raw: RawColumns::Admitted(admitted),
        })
    }

    pub(crate) fn try_new_ref(
        self,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<CheckpointRef> {
        let bytes = std::mem::size_of::<Self>() as u64;
        res.try_grow(u128::from(bytes), role)?;
        let child = res.carve_retained(bytes, role)?;
        TrackedHandle::try_new(self, child, bytes, role)
    }

    fn validate_raw(binding: &CheckpointBinding, raw: &[(String, Column)]) -> Result<()> {
        if !binding.valid_extent() {
            return Err(VolasError::Value("invalid raw checkpoint extent".into()));
        }
        let expected_len = binding.covered.len();
        let raw_len = raw.first().map_or(0, |(_, col)| col.len());
        if raw_len > expected_len {
            return Err(VolasError::Value("raw checkpoint column length mismatch".into()));
        }
        for (i, (name, col)) in raw.iter().enumerate() {
            if col.len() != raw_len {
                return Err(VolasError::Value("raw checkpoint column length mismatch".into()));
            }
            if raw[..i].iter().any(|(other, _)| other == name) {
                return Err(VolasError::Value(format!(
                    "duplicate raw checkpoint column {name:?}"
                )));
            }
            col.check_layout()?;
        }
        Ok(())
    }

    pub(crate) fn binding(&self) -> &CheckpointBinding {
        &self.binding
    }

    pub(crate) fn position(&self) -> usize {
        self.at
    }

    pub(crate) fn with_binding(&self, binding: CheckpointBinding) -> Result<Self> {
        if !binding.valid_extent() || binding.covered.end - 1 != self.at {
            return Err(VolasError::Value("rebound checkpoint extent mismatch".into()));
        }
        Ok(Self {
            at: self.at,
            binding: Arc::new(binding),
            state: self.state.clone(),
            raw: self.raw.clone(),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn with_phase(&self, phase: CheckpointPhase) -> Self {
        if self.binding.phase == phase {
            return self.clone();
        }
        let mut binding = (*self.binding).clone();
        binding.phase = phase;
        Self {
            at: self.at,
            binding: Arc::new(binding),
            state: self.state.clone(),
            raw: self.raw.clone(),
        }
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(state) = &self.state {
            state.collect_owners(out)?;
        }
        if let RawColumns::Admitted(admitted) = &self.raw {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "checkpoint owner descriptors"))?;
            out.push(admitted.descriptor());
        }
        for (_, col) in self.raw.iter() {
            col.collect_owners(out)?;
        }
        Ok(())
    }
}
