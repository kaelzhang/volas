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
}

impl KernelPoints {
    fn storage_bytes(rows: usize, words: usize) -> u128 {
        (rows as u128)
            .saturating_mul(std::mem::size_of::<(usize, std::ops::Range<usize>)>() as u128)
            .saturating_add((words as u128).saturating_mul(std::mem::size_of::<f64>() as u128))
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
        let mut points = Self::try_with_workspace(count, words, workspace)?;
        points.uniform_width = Some(width);
        Ok(points)
    }

    /// Reserve the complete capture plan before any encoder runs.
    pub fn try_with_workspace(
        count: usize,
        words: usize,
        workspace: AdmittedWorkspace,
    ) -> Result<Self> {
        crate::state_words::validate_checkpoint_layout::<(usize, std::ops::Range<usize>)>(count)?;
        crate::state_words::validate_checkpoint_layout::<f64>(words)?;
        workspace.check(words.max(count), Self::storage_bytes(count, words))?;
        let rows = workspace.alloc_vec(count, 0)?;
        let words_buffer = workspace.alloc_vec(words, Self::storage_bytes(rows.capacity(), 0))?;
        Ok(Self { rows, words: words_buffer, max_rows: count, max_words: words, uniform_width: None })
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
    pub fn try_capture_if(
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
            Err(volas_core::VolasError::Value(_))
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
mod checkpoint_publication_tests {
    use super::*;

    struct KernelCursor<'a> {
        points: &'a KernelPoints,
        at: usize,
    }

    impl<'a> KernelCursor<'a> {
        fn seek(&mut self, end: usize) -> Option<&'a [f64]> {
            while self.points.rows.get(self.at).is_some_and(|(row, _)| *row < end) {
                self.at += 1;
            }
            let (row, range) = self.points.rows.get(self.at)?;
            (*row == end).then(|| &self.points.words[range.clone()])
        }
    }

    impl KernelPoints {
        fn words_len(&self) -> usize {
            self.words.len()
        }

        fn cursor(&self) -> KernelCursor<'_> {
            KernelCursor { points: self, at: 0 }
        }

        fn restore_offset(&mut self, start: usize) {
            for (end, _) in &mut self.rows {
                *end += start;
            }
        }
    }

    #[test]
    fn captured_sma_matches_value_only_at_dynamic_window_edges() {
        use crate::raw::codec_test_support::workspace;
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        use crate::raw::indicators::MaStage;
        use crate::{IndicatorCodec, IndicatorKernel};
        let ws = workspace();
        for n in [0, 1, 40, 1100] {
            for mode in ["clean", "leading", "interior", "infinite"] {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == "leading" && i < 23 || mode == "interior" && i % 19 == 0 { f64::NAN }
                    else if mode == "infinite" && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                let dc = col(&data);
                for origin in [0, 17] {
                    for period in [1, 20, 1000, n + 1].map(std::hint::black_box) {
                        let marks: Vec<_> = (16..n).step_by(16).collect();
                        let codec = IndicatorCodec::new(
                            IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()),
                            prop_options(),
                        ).unwrap();
                        let pass = codec.capture_pass(&[&dc], origin, 0..n, &marks, &ws).unwrap();
                        let actual = values(pass.values);
                        let expected = values(codec.column(&[&dc], origin, &mut budget()).unwrap());
                        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, n{n}, period{period}, origin{origin}");
                    }
                }
            }
        }
    }

    #[test]
    fn captured_seeded_smoothing_preserves_sampled_rows_and_states() {
        use crate::raw::codec_test_support::workspace;
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        use crate::raw::indicators::{MaStage, SmoothingCodec};
        use crate::{Clock, IndicatorCodec, IndicatorKernel};
        let ws = workspace();
        for mode in ["clean", "leading", "interior", "infinite"] {
            let data: Vec<_> = (0..2200).map(|i| {
                if mode == "leading" && i < 46 || mode == "interior" && i % 19 == 0 { f64::NAN }
                else if mode == "infinite" && i == 50 { f64::INFINITY }
                else { 100.0 + (i as f64 * 0.7).sin() }
            }).collect();
            for view in [data.clone(), data.iter().step_by(2).copied().collect(), data.iter().rev().step_by(2).copied().collect()] {
                let dc = col(&view);
                for period in [1, 20, 1000, 3000].map(std::hint::black_box) {
                    for wilder in [false, true] {
                        let kernel = if wilder {
                            IndicatorKernel::Smoothing(SmoothingCodec::wilder(period))
                        } else {
                            IndicatorKernel::MovingAverage(MaStage::new(period, 1).unwrap())
                        };
                        let codec = IndicatorCodec::new(kernel, prop_options()).unwrap();
                        let marks: Vec<_> = (16..view.len()).step_by(16).collect();
                        let pass = codec.capture_pass(&[&dc], 0, 0..view.len(), &marks, &ws).unwrap();
                        let actual = values(pass.values);
                        let expected = values(codec.column(&[&dc], 0, &mut budget()).unwrap());
                        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, period{period}, wilder{wilder}, length{}", view.len());
                        for (end, words) in pass.points.iter() {
                            let mut resumed = codec.restore(words, &ws).unwrap();
                            let crate::resume::StepOutcome::Value(val) = codec.advance_row(&mut resumed, end, &[Some(view[end])], Clock::Observations, &ws).unwrap() else { panic!("unexpected rescale decline") };
                            assert_eq!(val.unwrap_or(f64::NAN).to_bits(), expected[end].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn captured_crsi_matches_value_only_for_rank_and_seed_edges() {
        use crate::raw::codec_test_support::{capture_words, resume_batch};
        use crate::raw::indicators::test_support::{budget, col, prop_options, values};
        use crate::IndicatorKernel;
        for n in [0, 1, 1200] {
            for mode in ["clean", "leading", "interior", "infinite"] {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == "leading" && i < 23 || mode == "interior" && i % 19 == 0 { f64::NAN }
                    else if mode == "infinite" && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                for (rsi, streak) in [(0, 0), (1, 1), (3, 2), (1000, 1000)] {
                    for rank in [0, 1, 100, 1000, n + 1].map(std::hint::black_box) {
                        if rsi == 0 || streak == 0 || rank == 0 {
                            assert!(crate::indicators::crsi(&col(&data), rsi, streak, rank, prop_options(), &mut budget()).is_err());
                            continue;
                        }
                        let expected = values(crate::indicators::crsi(&col(&data), rsi, streak, rank, prop_options(), &mut budget()).unwrap());
                        let kernel = IndicatorKernel::ConnorsRsi { rsi_len: rsi, streak_len: streak, rank_len: rank };
                        for &mark in &[16usize, 512, 1024] {
                            if mark >= n { continue; }
                            let st = capture_words(kernel.clone(), &[&data[..mark]], 0).unwrap();
                            let (tail, _) = resume_batch(kernel.clone(), &[&data], 0, mark, &st).unwrap();
                            assert_eq!(
                                tail.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                expected[mark..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                "{mode}, n{n}, rsi{rsi}, streak{streak}, rank{rank}, mark{mark}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn publication_arena_keeps_opaque_words_and_discards_partial_compositions() {
        let ws = crate::raw::codec_test_support::workspace();
        let mut points = KernelPoints::try_with_workspace(3, 8, ws).unwrap();
        assert!(points.is_empty());
        points.try_capture(512, 2, |out| out.copy_from_slice(&[1.0, f64::NAN])).unwrap();
        points.try_capture_if(1024, 1, |out| { out.push(99.0)?; Ok(false) }).unwrap();
        points.try_capture(1536, 3, |out| out.copy_from_slice(&[2.0, 3.0, 4.0])).unwrap();
        assert_eq!(points.len(), 2);
        assert!(!points.is_empty());
        assert_eq!(points.words_len(), 5);
        assert_eq!(points.iter().map(|(end, _)| end).collect::<Vec<_>>(), vec![512, 1536]);
        assert!(points.at(512).unwrap()[1].is_nan());
        assert_eq!(points.at(1024), None);
        assert_eq!(points.at(1536), Some(&[2.0, 3.0, 4.0][..]));
        let mut cursor = points.cursor();
        assert_eq!(cursor.seek(0), None);
        assert!(cursor.seek(512).unwrap()[1].is_nan());
        assert!(cursor.seek(512).unwrap()[1].is_nan());
        assert_eq!(cursor.seek(1024), None);
        assert_eq!(cursor.seek(1536), Some(&[2.0, 3.0, 4.0][..]));
        assert_eq!(cursor.seek(1537), None);
        assert_eq!(cursor.seek(2000), None);
        points.restore_offset(17);
        assert_eq!(points.at(1553), Some(&[2.0, 3.0, 4.0][..]));
    }

    #[test]
    fn kernel_snapshot_admission_refuses_over_host_reservations_and_propagates_errors() {
        let ws = || volas_core::MemoryBudget::host_default().workspace("snapshot test");
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        assert!(matches!(
            KernelPoints::try_with_workspace(1, over_words, ws()),
            Err(volas_core::VolasError::Memory(_))
        ));
        let mut points = KernelPoints::try_with_workspace(2, 4, ws()).unwrap();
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

    #[test]
    fn capture_pass_rejects_marks_outside_the_pass() {
        use crate::raw::codec_test_support::workspace;
        use crate::raw::indicators::test_support::{col, prop_options};
        use crate::raw::indicators::MaStage;
        use crate::{IndicatorCodec, IndicatorKernel};
        let dc = col(&[1., 2., 3., 4.]);
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverage(MaStage::new(3, 1).unwrap()),
            prop_options(),
        ).unwrap();
        assert!(codec.capture_pass(&[&dc], 0, 0..4, &[0, 2], &workspace()).is_err());
        assert!(codec.capture_pass(&[&dc], 0, 0..4, &[2, usize::MAX], &workspace()).is_err());
        let pass = codec.capture_pass(&[&dc], 0, 0..4, &[2], &workspace()).unwrap();
        assert_eq!(pass.values.as_f64().unwrap()[2..], [2., 3.]);
        assert_eq!(pass.points.iter().map(|(end, _)| end).collect::<Vec<_>>(), [2]);
    }
}
#[cfg(test)]
mod anchor_admission_tests;
