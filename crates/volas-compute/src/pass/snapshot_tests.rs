use super::*;

#[test]
fn captured_sma_matches_value_only_at_dynamic_window_edges() {
    use crate::raw::kernels::{sma, sma_pass};
    for n in [0, 1, 40, 1100] {
        for mode in ["clean", "leading", "interior", "infinite"] {
            let data: Vec<_> = (0..n).map(|i| {
                if mode == "leading" && i < 23 || mode == "interior" && i % 19 == 0 { f64::NAN }
                else if mode == "infinite" && i == 25 { f64::INFINITY }
                else { 100.0 + (i as f64 * 0.7).sin() }
            }).collect();
            for origin in [0, 17] {
                for period in [0, 1, 20, 1000, n + 1].map(std::hint::black_box) {
                    let marks: Vec<_> = (16..n).step_by(16).collect();
                    let mut states = States::with_marks(marks);
                    let actual = sma_pass(&data, period, origin, &mut states);
                    let expected = sma(&data, period, origin);
                    assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, n{n}, period{period}, origin{origin}");
                }
            }
        }
    }
}

#[test]
fn captured_seeded_smoothing_preserves_sampled_rows_and_states() {
    use crate::raw::indicators::SmoothingCodec;
    for mode in ["clean", "leading", "interior", "infinite"] {
        let data: Vec<_> = (0..2200).map(|i| {
            if mode == "leading" && i < 46 || mode == "interior" && i % 19 == 0 { f64::NAN }
            else if mode == "infinite" && i == 50 { f64::INFINITY }
            else { 100.0 + (i as f64 * 0.7).sin() }
        }).collect();
        for view in [data.clone(), data.iter().step_by(2).copied().collect(), data.iter().rev().step_by(2).copied().collect()] {
            for period in [0, 1, 20, 1000, 3000].map(std::hint::black_box) {
                for wilder in [false, true] {
                    let codec = if wilder { SmoothingCodec::wilder(period) } else { SmoothingCodec::ema(period) };
                    let marks: Vec<_> = (16..view.len()).step_by(16).collect();
                    let mut states = States::with_marks(marks);
                    let actual = codec.pass(&view, &mut states);
                    let expected = codec.pass(&view, &mut ());
                    assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, period{period}, wilder{wilder}, length{}", view.len());
                    for (end, words) in states.points.iter() {
                        assert_eq!(codec.restore(words).unwrap().value().to_bits(), expected[end - 1].to_bits());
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
    let mut points = KernelPoints::try_with_workspace(3, 8, None).unwrap();
    assert!(points.is_empty());
    points.try_capture(512, 2, |out| out.extend_from_slice(&[1.0, f64::NAN])).unwrap();
    points.try_capture_if(1024, 1, |out| { out.push(99.0); false }).unwrap();
    points.try_capture(1536, 3, |out| out.extend_from_slice(&[2.0, 3.0, 4.0])).unwrap();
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
    points.try_transform(7, |_, state, out| { out.extend_from_slice(state); out.push(5.0); true }).unwrap();
    assert_eq!(points.at(1553), Some(&[2.0, 3.0, 4.0, 5.0][..]));
}

#[test]
fn kernel_snapshot_admission_refuses_over_host_reservations_and_propagates_errors() {
    let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
    assert!(matches!(
        KernelPoints::try_with_workspace(1, over_words, None),
        Err(volas_core::VolasError::Memory(msg)) if msg.contains("physical memory")
    ));
    let mut points = KernelPoints::default();
    points.try_reserve_exact(2, 4).unwrap();
    assert!(matches!(
        points.try_reserve_exact(1, over_words),
        Err(volas_core::VolasError::Memory(_))
    ));
    let mut rows_only_grow = KernelPoints::try_with_workspace(1, 4, None).unwrap();
    rows_only_grow.rows = Vec::new();
    rows_only_grow.try_capture(1, 1, |out| out.push(1.0)).unwrap();
    assert!(matches!(
        points.try_capture(1, over_words, |_| {}),
        Err(volas_core::VolasError::Memory(_))
    ));
    points.try_capture(1, 1, |out| out.push(1.0)).unwrap();
    assert!(matches!(
        points.try_transform(over_words, |_, _, _| true),
        Err(volas_core::VolasError::Memory(_))
    ));
    // A deferred error on States stops further recording, propagates across child/shifted/compose,
    // and surfaces through KernelPass::try_run_marked.
    let mut terminal_fail = States::with_marks(vec![1]);
    terminal_fail.record_sized(0, 1, over_words, |_| {});
    assert!(matches!(terminal_fail.take_error(), Err(volas_core::VolasError::Memory(_))));

    let mut mark_fail = States::with_marks(vec![1]);
    mark_fail.record_sized(0, 5, over_words, |_| {});
    assert!(mark_fail.child().take_error().is_err());
    assert!(mark_fail.shifted(0).take_error().is_err());

    let mut composed = States::with_marks(vec![1]);
    composed.compose(5, &[&mark_fail], 0, |_, _| {});
    assert!(composed.take_error().is_err());

    let mut ok_stage = States::with_marks(vec![1]);
    ok_stage.record(0, 5, |out| out.push(1.0));
    ok_stage.record(3, 5, |out| out.push(4.0));
    ok_stage.record(4, 5, |out| out.push(5.0));
    let mut over_tail = States::with_marks(vec![1]);
    over_tail.compose(5, &[&ok_stage], over_words, |_, _| {});
    assert!(matches!(over_tail.take_error(), Err(volas_core::VolasError::Memory(_))));
    let mut already_failed = States::default();
    already_failed.fail(volas_core::VolasError::Memory("first".into()));
    already_failed.adopt_errors(&[&mark_fail]);
    assert_eq!(already_failed.take_error().unwrap_err(), volas_core::VolasError::Memory("first".into()));

    assert!(matches!(
        States::try_with_marks(vec![1], over_words),
        Err(volas_core::VolasError::Memory(_))
    ));
    let mut states = States::try_with_marks(vec![1], 1).unwrap();
    assert!(!states.reserve_points(1, over_words));
    assert!(matches!(states.take_error(), Err(volas_core::VolasError::Memory(_))));
    let mut nop = ();
    assert!(nop.reserve_points(1, 1));
    nop.adopt_errors(&[&()]);
    nop.record_sized(0, 1, 1, |_| {});
}

#[test]
fn recursive_stage_ignores_marks_outside_the_pass() {
    use crate::raw::indicators::MaStage;
    let mut sink = States::with_marks(vec![0, 2, usize::MAX]);
    let stage = MaStage::new(3, 1).unwrap();
    assert_eq!(
        stage.pass(&[1., 2., 3., 4.], 0, &mut sink).unwrap()[2..],
        [2., 3.]
    );
    assert_eq!(
        sink.points.iter().map(|(end, _)| end).collect::<Vec<_>>(),
        [2]
    );
}
