//! Continuation checkpoints, source bindings, and periodic anchors.

use std::ops::Range;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::materialization::BudgetScope;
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

/// A verified continuation checkpoint at absolute row `at` (`covered.end - 1`).
#[derive(Clone, Debug)]
pub(crate) struct Checkpoint {
    pub(crate) at: usize,
    binding: Arc<CheckpointBinding>,
    pub(crate) state: Option<Arc<CarriedState>>,
    pub(crate) raw: Box<[(String, Column)]>,
}

pub(crate) type CheckpointRef = Arc<Checkpoint>;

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
            raw: Box::default(),
        })
    }

    pub(crate) fn with_raw(binding: CheckpointBinding, raw: Vec<(String, Column)>) -> Result<Self> {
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
                return Err(VolasError::Value(format!("duplicate raw checkpoint column {name:?}")));
            }
            col.check_layout()?;
        }
        let at = binding.covered.end - 1;
        Ok(Self {
            at,
            binding: Arc::new(binding),
            state: None,
            raw: raw.into_boxed_slice(),
        })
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

    pub(crate) fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if let Some(state) = &self.state {
            state.admit_storage_in(scope)?;
        }
        for (_, col) in self.raw.iter() {
            col.admit_storage_in(scope)?;
        }
        Ok(())
    }
}
