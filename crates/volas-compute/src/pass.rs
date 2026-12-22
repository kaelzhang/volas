//! Kernel publication storage and admitted output buffer helpers.

use volas_core::budget::{capacity_overflow, try_alloc_exact_vec, MemoryHold, MemoryReservation};
use volas_core::{Column, Result, VolasError};

use crate::buf::{carve_vec_hold, drop_vec};
use crate::state_words::StateWordWriter;

type PointRows = Vec<(usize, std::ops::Range<usize>)>;

/// Transient kernel publication storage. Offsets delimit opaque kernel words; only
/// the directive continuation owner frames them into persisted continuation states.
pub struct KernelPoints {
    rows: PointRows,
    words: Vec<f64>,
    max_rows: usize,
    max_words: usize,
    uniform_width: Option<usize>,
    // Drop backing Vecs above before refunding their MemoryHolds (AR7 §5.2).
    _holds: [MemoryHold; 2],
}

impl KernelPoints {
    fn storage_bytes(rows: usize, words: usize) -> u128 {
        (rows as u128)
            .saturating_mul(std::mem::size_of::<(usize, std::ops::Range<usize>)>() as u128)
            .saturating_add((words as u128).saturating_mul(std::mem::size_of::<f64>() as u128))
    }

    pub fn uniform_capture_bytes(count: usize, width: usize) -> u128 {
        Self::storage_bytes(count, count.saturating_mul(width))
    }

    /// Reserve metadata and all words once for a fixed-width producing pass.
    pub fn try_with_uniform_in(
        count: usize,
        width: usize,
        res: &mut MemoryReservation,
    ) -> volas_core::Result<Self> {
        let words = count.checked_mul(width).ok_or_else(|| capacity_overflow("kernel snapshots"))?;
        let mut points = Self::try_with_in(count, words, res)?;
        points.uniform_width = Some(width);
        Ok(points)
    }

    /// Reserve the complete capture plan before any encoder runs.
    pub fn try_with_in(
        count: usize,
        words: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        crate::state_words::validate_checkpoint_layout::<(usize, std::ops::Range<usize>)>(count)?;
        crate::state_words::validate_checkpoint_layout::<f64>(words)?;
        let rows = try_alloc_exact_vec(count, res, "kernel snapshots")?;
        let words_buffer = match try_alloc_exact_vec(words, res, "kernel snapshots") {
            Ok(buf) => buf,
            Err(err) => {
                drop_vec(rows, res);
                return Err(err);
            }
        };
        let rows_hold = match carve_vec_hold(&rows, res, "kernel snapshots") {
            Ok(hold) => hold,
            Err(err) => {
                drop_vec(words_buffer, res);
                drop_vec(rows, res);
                return Err(err);
            }
        };
        let words_hold = match carve_vec_hold(&words_buffer, res, "kernel snapshots") {
            Ok(hold) => hold,
            Err(err) => {
                drop_vec(words_buffer, res);
                drop(rows);
                drop(rows_hold);
                return Err(err);
            }
        };
        Ok(Self {
            rows,
            words: words_buffer,
            max_rows: count,
            max_words: words,
            uniform_width: None,
            _holds: [rows_hold, words_hold],
        })
    }

    /// Number of captured snapshot rows.
    pub fn len(&self) -> usize { self.rows.len() }

    /// Whether no snapshot rows have been captured yet.
    pub fn is_empty(&self) -> bool { self.rows.is_empty() }

    /// Bytes currently held by the row table and word buffer capacities.
    pub fn allocated_bytes(&self) -> u128 {
        Self::storage_bytes(self.rows.capacity(), self.words.capacity())
    }

    /// Publish a checkpoint through an exactly sized writable slice.
    pub fn try_capture(&mut self, end: usize, width: usize, write: impl FnOnce(&mut [f64])) -> Result<()> {
        self.try_capture_if(end, width, |writer| {
            write(writer.fixed_slice());
            Ok(true)
        })
    }

    /// Run a bounded encoder and publish only after it accepts its completed checkpoint.
    pub(crate) fn try_capture_if(
        &mut self, end: usize, width: usize,
        write: impl FnOnce(&mut StateWordWriter<'_>) -> Result<bool>,
    ) -> Result<()> {
        crate::state_words::validate_checkpoint_layout::<f64>(width)?;
        let start = self.words.len();
        let required = start.checked_add(width).ok_or_else(|| capacity_overflow("kernel snapshot words"))?;
        if self.uniform_width.is_some_and(|uniform| width != uniform) {
            return Err(VolasError::Value("kernel snapshot width does not match its plan".into()));
        }
        if self.rows.len() == self.max_rows || required > self.max_words
            || self.rows.last().is_some_and(|(previous, _)| *previous >= end)
        {
            return Err(VolasError::Value("kernel snapshots exceed the directive plan".into()));
        }
        let Some(stop) = StateWordWriter::write(&mut self.words, width, |writer| {
            let publish = write(writer)?;
            if publish && writer.len() != width {
                return Err(VolasError::Value("kernel snapshot width does not match its plan".into()));
            }
            Ok(publish)
        })? else {
            return Ok(());
        };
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

    #[test]
    fn a_publication_that_exceeds_its_reserved_words_leaves_no_snapshot() {
        let budget = volas_core::budget::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "kernel pass test").unwrap();
        let mut points = KernelPoints::try_with_in(1, 1, &mut res).unwrap();
        drop(res);
        let bytes = (size_of::<(usize, std::ops::Range<usize>)>() + size_of::<f64>()) as u128;
        assert!(matches!(
            points.try_capture_if(1, 2, |_| Ok(true)),
            Err(volas_core::VolasError::Value(_))
        ));
        assert!(matches!(
            points.try_capture_if(1, 1, |_| Ok(true)),
            Err(volas_core::VolasError::Value(_))
        ));
        assert!(points.is_empty());
        assert_eq!(points.len(), 0);
        assert_eq!(points.allocated_bytes(), bytes);
        points.try_capture(2, 1, |words| words[0] = -0.0).unwrap();
        assert_eq!(points.len(), 1);
        let [(end, words)] = points.iter().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(end, 2);
        assert_eq!(words[0].to_bits(), (-0.0f64).to_bits());
    }
}

#[cfg(test)]
mod checkpoint_publication_tests {
    use super::*;

    #[test]
    fn publication_arena_keeps_opaque_words_and_discards_partial_compositions() {
        let budget = volas_core::budget::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "indicator codec test").unwrap();
        let mut points = KernelPoints::try_with_in(3, 8, &mut res).unwrap();
        drop(res);
        let expected_bytes =
            (3 * size_of::<(usize, std::ops::Range<usize>)>() + 8 * size_of::<f64>()) as u128;
        assert!(points.is_empty());
        assert_eq!(points.len(), 0);
        assert_eq!(points.allocated_bytes(), expected_bytes);
        points.try_capture(512, 2, |out| out.copy_from_slice(&[1.0, f64::NAN])).unwrap();
        points
            .try_capture_if(1024, 1, |writer| {
                writer.fixed_slice()[0] = 99.0;
                Ok(false)
            })
            .unwrap();
        points.try_capture(1536, 3, |out| out.copy_from_slice(&[2.0, 3.0, 4.0])).unwrap();
        assert_eq!(points.len(), 2);
        assert!(!points.is_empty());
        assert_eq!(points.iter().map(|(_, words)| words.len()).sum::<usize>(), 5);
        assert_eq!(points.iter().map(|(end, _)| end).collect::<Vec<_>>(), vec![512, 1536]);
        assert_eq!(points.at(0), None);
        assert_eq!(points.at(512).unwrap()[0], 1.0);
        assert!(points.at(512).unwrap()[1].is_nan());
        assert_eq!(points.at(1024), None);
        assert_eq!(points.at(1536), Some(&[2.0, 3.0, 4.0][..]));
        assert_eq!(points.at(2000), None);
        assert!(matches!(
            points.try_capture(1536, 1, |out| out[0] = 5.0),
            Err(volas_core::VolasError::Value(_))
        ));
        assert_eq!(points.len(), 2);
        assert_eq!(points.allocated_bytes(), expected_bytes);
    }

    #[test]
    fn kernel_snapshot_admission_refuses_over_host_reservations_and_propagates_errors() {
        let budget = volas_core::budget::MemoryBudget::tracked();
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        {
            let mut res = budget.try_reserve(0, "snapshot test").unwrap();
            assert!(matches!(
                KernelPoints::try_with_in(1, over_words, &mut res),
                Err(volas_core::VolasError::Memory(_))
            ));
        }
        assert_eq!(budget.report().reserved_bytes, 0);
        let mut res = budget.try_reserve(0, "snapshot test").unwrap();
        let mut points = KernelPoints::try_with_in(2, 4, &mut res).unwrap();
        drop(res);
        let before = points.allocated_bytes();
        assert!(matches!(
            points.try_capture(1, over_words, |_| panic!("overwide encoder ran")),
            Err(volas_core::VolasError::Value(_))
        ));
        assert_eq!(points.allocated_bytes(), before);
        points.try_capture(1, 1, |out| out[0] = 1.0).unwrap();
        points.try_capture(2, 1, |out| out[0] = 2.0).unwrap();
        assert!(matches!(
            points.try_capture(3, 1, |_| panic!("extra encoder ran")),
            Err(volas_core::VolasError::Value(_))
        ));
        assert_eq!(points.allocated_bytes(), before);
        assert_eq!(points.at(1), Some(&[1.0][..]));
        assert_eq!(points.at(2), Some(&[2.0][..]));
    }
}
