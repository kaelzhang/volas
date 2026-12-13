//! Kernel publication storage and admitted output buffer helpers.

use volas_core::materialization::AdmittedWorkspace;
use volas_core::Column;

/// Allocate a `Vec<f64>` of `len` elements filled with `fill` from `workspace`.
#[inline]
pub(crate) fn alloc_filled(
    workspace: &AdmittedWorkspace,
    len: usize,
    fill: f64,
    live_bytes: u128,
) -> volas_core::Result<Vec<f64>> {
    let mut values = workspace.alloc_vec(len, live_bytes)?;
    values.resize(len, fill);
    Ok(values)
}

/// Transient kernel publication storage. Offsets delimit opaque kernel words; only
/// the directive continuation owner frames them into persisted continuation states.
pub struct KernelPoints {
    rows: Vec<(usize, std::ops::Range<usize>)>,
    words: Vec<f64>,
    error: Option<volas_core::VolasError>,
    max_rows: usize,
    max_words: usize,
    uniform_width: Option<usize>,
    workspace: AdmittedWorkspace,
}

impl KernelPoints {
    pub(crate) const INITIAL_WORDS_PER_MARK: usize = 4;

    fn storage_bytes(rows: usize, words: usize) -> u128 {
        (rows as u128)
            .saturating_mul(std::mem::size_of::<(usize, std::ops::Range<usize>)>() as u128)
            .saturating_add((words as u128).saturating_mul(std::mem::size_of::<f64>() as u128))
    }

    fn grow_words(capacity: usize, limit: usize) -> usize {
        capacity.saturating_mul(2).max(1).min(limit)
    }

    /// Storage when a transform or composition reserves all words before writing.
    pub fn reserved_capture_bytes(count: usize, words_per_mark: usize) -> (u128, u128) {
        let words = count.saturating_mul(words_per_mark);
        let retained = Self::storage_bytes(count, words);
        let initial = count.saturating_mul(Self::INITIAL_WORDS_PER_MARK);
        let growth = if initial < words { Self::storage_bytes(0, initial) } else { 0 };
        (retained, retained.saturating_add(growth))
    }

    /// Reserve snapshot storage from the workspace of the producing pass.
    pub fn try_with_workspace(
        count: usize,
        words: usize,
        workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let mut points = Self {
            rows: Vec::new(),
            words: Vec::new(),
            error: None,
            max_rows: count,
            max_words: words,
            uniform_width: None,
            workspace,
        };
        points.check(words.max(count), Self::storage_bytes(count, words))?;
        points.rows = points.alloc(count, 0)?;
        let initial = words.min(count.saturating_mul(Self::INITIAL_WORDS_PER_MARK));
        points.words = points.alloc(initial, points.allocated_bytes())?;
        Ok(points)
    }

    pub fn uniform_capture_bytes(count: usize, width: usize) -> (u128, u128) {
        let bytes = Self::storage_bytes(count, count.saturating_mul(width));
        (bytes, bytes)
    }

    /// Reserve metadata and all words once for a fixed-width producing pass.
    pub fn try_with_uniform_workspace(
        count: usize,
        width: usize,
        workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let words = count.saturating_mul(width);
        let mut points = Self::try_with_reserved_workspace(count, words, workspace)?;
        points.uniform_width = Some(width);
        Ok(points)
    }

    pub(crate) fn try_with_reserved_workspace(
        count: usize,
        words: usize,
        workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let mut points = Self {
            rows: Vec::new(),
            words: Vec::new(),
            error: None,
            max_rows: count,
            max_words: words,
            uniform_width: None,
            workspace,
        };
        points.check(words.max(count), Self::storage_bytes(count, words))?;
        points.rows = points.alloc(count, 0)?;
        points.words = points.alloc(words, points.allocated_bytes())?;
        Ok(points)
    }

    fn alloc<T>(&self, count: usize, live: u128) -> volas_core::Result<Vec<T>> {
        self.workspace.alloc_vec(count, live)
    }

    fn check(&self, count: usize, bytes: u128) -> volas_core::Result<()> {
        self.workspace.check(count, bytes)
    }

    /// Number of captured snapshot rows.
    pub fn len(&self) -> usize { self.rows.len() }

    /// Whether no snapshot rows have been captured yet.
    pub fn is_empty(&self) -> bool { self.rows.is_empty() }

    /// Total `f64` words currently stored across captured snapshots.
    pub fn words_len(&self) -> usize { self.words.len() }

    /// Bytes currently held by the row table and word buffer capacities.
    pub fn allocated_bytes(&self) -> u128 {
        Self::storage_bytes(self.rows.capacity(), self.words.capacity())
    }

    /// Any deferred host-memory or allocation error recorded during capture.
    pub fn error(&self) -> Option<&volas_core::VolasError> { self.error.as_ref() }

    /// Propagate any deferred capture error, clearing it from the arena.
    pub fn take_error(&mut self) -> volas_core::Result<()> {
        if let Some(err) = self.error.take() { Err(err) } else { Ok(()) }
    }

    /// Admit and reserve exact storage for `rows` additional rows and `words` words.
    pub fn try_reserve_exact(&mut self, rows: usize, words: usize) -> volas_core::Result<()> {
        let total_rows = self.rows.len().saturating_add(rows);
        let total_words = self.words.len().saturating_add(words);
        let bytes = Self::storage_bytes(
            total_rows.max(self.rows.capacity()),
            total_words.max(self.words.capacity()),
        );
        let moving_rows = if total_rows > self.rows.capacity() { self.rows.capacity() } else { 0 };
        let moving_words = if total_words > self.words.capacity() { self.words.capacity() } else { 0 };
        let transient = Self::storage_bytes(moving_rows, 0).max(Self::storage_bytes(0, moving_words));
        self.check(total_words.max(total_rows), bytes.saturating_add(transient))?;
        if total_rows > self.max_rows || total_words > self.max_words {
            return Err(volas_core::VolasError::Memory("kernel snapshots exceed the directive plan".into()));
        }
        self.workspace.reserve(&mut self.rows, rows, self.words.capacity() as u128 * 8)?;
        self.workspace.reserve(&mut self.words, words, Self::storage_bytes(self.rows.capacity(), 0))?;
        Ok(())
    }

    /// Publish directly into the arena after admitting and reserving `width` words.
    pub fn try_capture(
        &mut self,
        end: usize,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>),
    ) -> volas_core::Result<()> {
        self.try_capture_if(end, width, |words| { write(words); true })
    }

    /// A composition publishes only when all required component states exist.
    pub fn try_capture_if(
        &mut self,
        end: usize,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        if self.uniform_width.is_some_and(|uniform| width != uniform) {
            return Err(volas_core::VolasError::Memory("kernel snapshot width does not match its plan".into()));
        }
        let required = self.words.len().saturating_add(width);
        if required > self.max_words {
            return Err(volas_core::VolasError::Memory("kernel snapshots exceed the directive plan".into()));
        }
        let capacity = self.words.capacity();
        let mut target = required;
        if required > capacity {
            target = Self::grow_words(capacity, self.max_words);
            while target < required {
                target = Self::grow_words(target, self.max_words);
            }
        }
        self.try_reserve_exact(1, target - self.words.len())?;
        let start = self.words.len();
        if !write(&mut self.words) {
            self.words.truncate(start);
            return Ok(());
        }
        let stop = self.words.len();
        if stop > self.max_words || self.uniform_width.is_some_and(|uniform| stop - start != uniform) {
            self.words.truncate(start);
            return Err(volas_core::VolasError::Memory("kernel snapshots exceed the directive plan".into()));
        }
        self.rows.push((end, start..stop));
        Ok(())
    }

    /// Borrow published states in row order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.rows.iter().map(|(end, range)| (*end, &self.words[range.clone()]))
    }

    /// Borrow one row's published kernel state.
    pub fn at(&self, end: usize) -> Option<&[f64]> {
        let at = self.rows.binary_search_by_key(&end, |(row, _)| *row).ok()?;
        Some(&self.words[self.rows[at].1.clone()])
    }

    /// Walk an ascending series of requested rows once, including repeated rows.
    pub fn cursor(&self) -> KernelCursor<'_> { KernelCursor { points: self, at: 0 } }

    /// A child pass's rows become the enclosing pass's rows.
    pub fn restore_offset(&mut self, start: usize) {
        for (end, _) in &mut self.rows { *end += start; }
    }

    /// Transform a composition's publication into a fallibly admitted arena.
    pub fn try_transform(
        &mut self,
        planned_words: usize,
        write: impl FnMut(usize, &[f64], &mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        let workspace = self.workspace.clone();
        self.try_transform_in(&workspace, planned_words, write)
    }

    /// Transform while using the workspace remaining after the caller's live buffers.
    pub fn try_transform_in(
        &mut self,
        workspace: &AdmittedWorkspace,
        planned_words: usize,
        mut write: impl FnMut(usize, &[f64], &mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        self.take_error()?;
        let count = self.rows.len();
        let total_bytes = self
            .allocated_bytes()
            .saturating_add(Self::storage_bytes(count, planned_words));
        workspace.check(planned_words.max(count), total_bytes)?;
        let scratch = workspace.with_resident(self.allocated_bytes());
        let mut next = Self::try_with_workspace(count, planned_words, scratch)?;
        next.try_reserve_exact(count, planned_words)?;
        for (end, state) in self.iter() {
            next.try_capture_if(end, 0, |words| write(end, state, words))?;
        }
        next.workspace = self.workspace.clone();
        *self = next;
        Ok(())
    }
}

/// A forward lookup over one publication arena. Requested row counts must ascend;
/// duplicate counts reuse the same borrowed state without advancing the cursor.
pub struct KernelCursor<'a> {
    points: &'a KernelPoints,
    at: usize,
}

impl<'a> KernelCursor<'a> {
    /// Borrow a requested state, skipping only earlier publications.
    pub fn seek(&mut self, end: usize) -> Option<&'a [f64]> {
        while self.points.rows.get(self.at).is_some_and(|(row, _)| *row < end) { self.at += 1; }
        let (row, range) = self.points.rows.get(self.at)?;
        (*row == end).then(|| &self.points.words[range.clone()])
    }
}

/// Values and the terminal states produced by one kernel pass.
pub struct KernelPass {
    /// Output values.
    pub values: Column,
    /// Kernel state after the last row.
    pub after: Vec<f64>,
    /// Kernel state before the last row.
    pub before: Vec<f64>,
    /// Snapshots from the same kernel pass.
    pub points: KernelPoints,
}

impl KernelPass {
    /// Value and publication buffers still owned by this pass.
    pub fn allocated_bytes(&self) -> u128 {
        self.values.allocated_bytes()
            + (self.after.capacity() as u128 + self.before.capacity() as u128) * 8
            + self.points.allocated_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_host_workspace() -> AdmittedWorkspace {
        volas_core::MemoryBudget::host_default().workspace("kernel pass test")
    }

    #[test]
    fn a_publication_that_exceeds_its_reserved_words_leaves_no_snapshot() {
        let mut points = KernelPoints::try_with_workspace(1, 1, test_host_workspace()).unwrap();
        assert!(matches!(points.try_capture(1, 1, |words| words.extend([1.0, 2.0])), Err(volas_core::VolasError::Memory(_))));
        assert!(points.is_empty());
        points.try_capture(2, 1, |words| words.push(-0.0)).unwrap();
        let [(end, words)] = points.iter().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(end, 2);
        assert_eq!(words[0].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn a_composition_waits_for_every_component_state() {
        use crate::indicators as prod;
        use crate::raw::codec_test_support::workspace;
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        use crate::raw::indicators::FiniteComposition;
        use crate::{IndicatorCodec, IndicatorKernel};
        let opt = prop_options();
        let codec = IndicatorCodec::new(
            IndicatorKernel::FiniteComposition(FiniteComposition::bbi([2, 3, 4, 20]).unwrap()),
            opt,
        ).unwrap();
        let ws = workspace();
        for n in [10, 21] {
            let data: Vec<_> = (0..n).map(|i| i as f64 / 7.0).collect();
            let dc = col(&data);
            let pass = codec.capture_pass(&[&dc], 13, 0..n, &[], &ws).unwrap();
            let expected = values(prod::bbi(&dc, 2, 3, 4, 20, 13, opt, &mut budget()).unwrap());
            for (a, b) in values(pass.values).iter().zip(expected) {
                assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
            }
            if n < 20 {
                assert!(values(prod::bbi(&dc, 2, 3, 4, 20, 13, opt, &mut budget()).unwrap()).iter().all(|v| v.is_nan()));
            } else {
                assert!(!pass.after.is_empty());
                assert!(!pass.before.is_empty());
            }
        }
    }
}

#[cfg(test)]
mod snapshot_tests;
#[cfg(test)]
mod anchor_admission_tests;
