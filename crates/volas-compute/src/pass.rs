//! Kernel publication storage and admitted output buffer helpers.

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, Result, VolasError, materialization::capacity_overflow};

use crate::StateWordWriter;

type PointRows = Vec<(usize, std::ops::Range<usize>)>;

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
    rows: PointRows,
    words: Vec<f64>,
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

    /// Reserve snapshot storage from the workspace of the producing pass.
    pub fn try_with_workspace(
        count: usize,
        words: usize,
        workspace: AdmittedWorkspace,
    ) -> volas_core::Result<Self> {
        let mut points = Self {
            rows: Vec::new(),
            words: Vec::new(),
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
        let words = count.checked_mul(width).ok_or_else(|| capacity_overflow("kernel snapshots"))?;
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

    /// Bytes currently held by the row table and word buffer capacities.
    pub fn allocated_bytes(&self) -> u128 {
        Self::storage_bytes(self.rows.capacity(), self.words.capacity())
    }

    fn stage_storage(
        &self, rows: usize, words: usize,
    ) -> Result<(Option<PointRows>, Option<Vec<f64>>)> {
        let grow_rows = rows > self.rows.capacity();
        let grow_words = words > self.words.capacity();
        let resident = self.allocated_bytes();
        let moved = Self::storage_bytes(if grow_rows { rows } else { 0 }, if grow_words { words } else { 0 });
        self.check(words.max(rows), resident + moved)?;
        if rows > self.max_rows || words > self.max_words {
            return Err(VolasError::Value("kernel snapshots exceed the directive plan".into()));
        }
        let next_rows = if grow_rows {
            let mut next = self.alloc(rows, resident)?;
            next.extend_from_slice(&self.rows);
            Some(next)
        } else {
            None
        };
        let resident = resident + Self::storage_bytes(next_rows.as_ref().map_or(0, Vec::capacity), 0);
        let next_words = if grow_words {
            let mut next = self.alloc(words, resident)?;
            next.extend_from_slice(&self.words);
            self.check(words, resident + Self::storage_bytes(0, next.capacity()))?;
            Some(next)
        } else {
            self.check(rows, resident)?;
            None
        };
        Ok((next_rows, next_words))
    }


    /// Publish a checkpoint through an exactly sized writable slice.
    pub fn try_capture(&mut self, end: usize, width: usize, write: impl FnOnce(&mut [f64])) -> Result<()> {
        self.try_capture_if(end, width, |writer| {
            write(writer.fixed_slice());
            Ok(true)
        })
    }

    /// Run a bounded encoder and publish only after it accepts its completed checkpoint.
    pub fn try_capture_if(
        &mut self, end: usize, width: usize,
        write: impl FnOnce(&mut StateWordWriter<'_>) -> Result<bool>,
    ) -> Result<()> {
        if self.uniform_width.is_some_and(|uniform| width != uniform) {
            return Err(VolasError::Value("kernel snapshot width does not match its plan".into()));
        }
        let start = self.words.len();
        let required = start.checked_add(width).ok_or_else(|| capacity_overflow("kernel snapshot words"))?;
        let capacity = self.words.capacity();
        let mut target = required;
        if required > capacity && required <= self.max_words {
            target = Self::grow_words(capacity, self.max_words);
            while target < required {
                target = Self::grow_words(target, self.max_words);
            }
        }
        let (next_rows, mut next_words) = self.stage_storage(self.rows.len() + 1, target)?;
        let words = next_words.as_mut().unwrap_or(&mut self.words);
        let Some(stop) = StateWordWriter::write(words, width, |writer| {
            let publish = write(writer)?;
            if publish && writer.len() != width {
                return Err(VolasError::Value("kernel snapshot width does not match its plan".into()));
            }
            Ok(publish)
        })? else {
            return Ok(());
        };
        if let Some(rows) = next_rows { self.rows = rows; }
        if let Some(words) = next_words { self.words = words; }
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
        let bytes = (size_of::<(usize, std::ops::Range<usize>)>() + size_of::<f64>()) as u128;
        assert!(matches!(
            points.try_capture_if(1, 1, |words| {
                words.extend([1.0, 2.0])?;
                Ok(true)
            }),
            Err(volas_core::VolasError::Memory(_))
        ));
        assert!(points.is_empty());
        assert_eq!(points.allocated_bytes(), bytes);
        points.try_capture(2, 1, |words| words[0] = -0.0).unwrap();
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
