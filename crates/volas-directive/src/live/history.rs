//! Continuation checkpoints, source bindings, and periodic anchors.

use std::ops::Range;
use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{
    exact_array_bytes, try_alloc_exact_vec, MemoryReservation, OwnerDescriptor, TrackedHandle,
};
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

/// Shared, budget-admitted list of source generation spans.
///
/// Zero- and single-span lists are stored inline with zero heap allocation or
/// quantized ledger overhead; multi-span lists are stored in a budget-admitted
/// [`TrackedHandle`] with O(1) cloning and cross-ledger owner tracking.
#[derive(Clone, Debug, Default)]
pub(crate) enum GenerationList {
    #[default]
    Empty,
    Inline(GenerationSpan),
    Heap(TrackedHandle<Vec<GenerationSpan>>),
}

impl PartialEq for GenerationList {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for GenerationList {}

impl GenerationList {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self::Empty
    }

    #[inline]
    pub(crate) const fn inline(span: GenerationSpan) -> Self {
        Self::Inline(span)
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[GenerationSpan] {
        match self {
            Self::Empty => &[],
            Self::Inline(span) => std::slice::from_ref(span),
            Self::Heap(handle) => handle.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Wrap a `Vec<GenerationSpan>` whose backing capacity is already reserved
    /// inside `res`, storing 0–1 spans inline (and dropping `spans` strictly
    /// before shrinking `res`) or carving its retained hold into a
    /// [`TrackedHandle`] for multi-span lists.
    pub(crate) fn try_from_reserved(
        mut spans: Vec<GenerationSpan>,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let cap_bytes = exact_array_bytes::<GenerationSpan>(spans.capacity());
        if spans.len() <= 1 {
            let single = spans.pop();
            drop(spans);
            res.shrink(cap_bytes);
            return Ok(match single {
                Some(span) => Self::Inline(span),
                None => Self::Empty,
            });
        }
        let child = match res.carve_retained(cap_bytes, role) {
            Ok(child) => child,
            Err(err) => {
                drop(spans);
                res.shrink(cap_bytes);
                return Err(err);
            }
        };
        let handle = TrackedHandle::try_new(spans, child, cap_bytes, role)?;
        Ok(Self::Heap(handle))
    }

    /// Allocate a funded `GenerationList` from a slice of spans under `res`.
    pub(crate) fn try_from_slice_in(
        spans: &[GenerationSpan],
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        match spans {
            [] => Ok(Self::Empty),
            [single] => Ok(Self::Inline(single.clone())),
            _ => {
                let mut out = try_alloc_exact_vec::<GenerationSpan>(spans.len(), res, role)?;
                out.extend(spans.iter().cloned());
                Self::try_from_reserved(out, res, role)
            }
        }
    }

    /// Overwrite spans in place without allocating when inline or uniquely owned
    /// with sufficient capacity.
    pub(crate) fn try_copy_from_in_place(&mut self, spans: &[GenerationSpan]) -> bool {
        match spans {
            [] => {
                match self {
                    Self::Empty => true,
                    Self::Inline(_) => {
                        *self = Self::Empty;
                        true
                    }
                    Self::Heap(handle) => {
                        if let Some(vec) = handle.get_mut() {
                            vec.clear();
                            true
                        } else {
                            *self = Self::Empty;
                            true
                        }
                    }
                }
            }
            [single] => {
                if let Self::Heap(handle) = self {
                    if let Some(vec) = handle.get_mut() {
                        if vec.capacity() >= 1 {
                            vec.clear();
                            vec.push(single.clone());
                            return true;
                        }
                    }
                }
                *self = Self::Inline(single.clone());
                true
            }
            _ => {
                let Self::Heap(handle) = self else {
                    return false;
                };
                let Some(vec) = handle.get_mut() else {
                    return false;
                };
                if vec.capacity() < spans.len() {
                    return false;
                }
                vec.clear();
                vec.extend(spans.iter().cloned());
                true
            }
        }
    }

    /// Trim spans starting before `min_row`, modifying inline or uniquely-owned
    /// storage in place and allocating a funded replacement under `res` only when
    /// a shared multi-span list must be split.
    pub(crate) fn trim_in(
        &mut self,
        min_row: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        match self {
            Self::Empty => return Ok(()),
            Self::Inline(span) => {
                if span.rows.end <= min_row {
                    *self = Self::Empty;
                } else if span.rows.start < min_row {
                    span.rows.start = min_row;
                }
                return Ok(());
            }
            Self::Heap(handle) => {
                let (start_idx, kept_len) = {
                    let slice = handle.as_slice();
                    if slice.first().is_none_or(|s| s.rows.start >= min_row) {
                        return Ok(());
                    }
                    let start_idx = slice.partition_point(|span| span.rows.end <= min_row);
                    (start_idx, slice.len() - start_idx)
                };
                if kept_len == 0 {
                    *self = Self::Empty;
                    return Ok(());
                }
                if kept_len == 1 {
                    let mut single = handle.as_slice()[start_idx].clone();
                    if single.rows.start < min_row {
                        single.rows.start = min_row;
                    }
                    *self = Self::Inline(single);
                    return Ok(());
                }
                if let Some(vec) = handle.get_mut() {
                    if start_idx > 0 {
                        vec.drain(..start_idx);
                    }
                    if let Some(first) = vec.first_mut() {
                        if first.rows.start < min_row {
                            first.rows.start = min_row;
                        }
                    }
                    return Ok(());
                }
                let mut out = try_alloc_exact_vec::<GenerationSpan>(kept_len, res, role)?;
                for span in &handle.as_slice()[start_idx..] {
                    out.push(span.clone());
                }
                if let Some(first) = out.first_mut() {
                    if first.rows.start < min_row {
                        first.rows.start = min_row;
                    }
                }
                *self = Self::try_from_reserved(out, res, role)?;
            }
        }
        Ok(())
    }

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Self::Heap(handle) = self {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "binding owner descriptors"))?;
            out.push(handle.descriptor());
        }
        Ok(())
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
    pub(crate) generations: GenerationList,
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

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.generations.collect_owners(out)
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

    pub(crate) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.binding.collect_owners(out)?;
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
