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
    points.try_reserve_exact(2, 4).unwrap();
    assert!(matches!(
        points.try_reserve_exact(1, over_words),
        Err(volas_core::VolasError::Memory(_))
    ));
    let mut rows_only_grow = KernelPoints::try_with_workspace(1, 4, ws()).unwrap();
    rows_only_grow.rows = Vec::new();
    rows_only_grow.try_capture(1, 1, |out| out[0] = 1.0).unwrap();
    assert!(matches!(
        points.try_capture(1, over_words, |_| {}),
        Err(volas_core::VolasError::Memory(_))
    ));
    points.try_capture(1, 1, |out| out[0] = 1.0).unwrap();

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

impl KernelPoints {
    fn try_reserve_exact(&mut self, rows: usize, words: usize) -> Result<()> {
        let rows = self.rows.len().checked_add(rows).ok_or_else(|| capacity_overflow("kernel snapshot rows"))?;
        let words = self.words.len().checked_add(words).ok_or_else(|| capacity_overflow("kernel snapshot words"))?;
        let (next_rows, next_words) = self.stage_storage(rows, words)?;
        if let Some(rows) = next_rows { self.rows = rows; }
        if let Some(words) = next_words { self.words = words; }
        Ok(())
    }
}
