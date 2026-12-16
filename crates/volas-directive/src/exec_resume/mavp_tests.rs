//! Covered MAVP checkpoint layout, selection, and refusal contracts.

use volas_compute::resume::{IndicatorCodec, IndicatorKernel, IndicatorState, MaKind, MavpSource};
use volas_core::{Column, DataFrame, MemoryBudget, Validity, VolasError};

const RECORD_WORDS: usize = 31 + 2 * 5;
const INPUT_WORDS: usize = 3;

fn codec(lo: usize, hi: usize, kind: usize) -> IndicatorCodec {
    checked_codec(lo, hi, kind).unwrap()
}

fn checked_codec(lo: usize, hi: usize, kind: usize) -> volas_core::Result<IndicatorCodec> {
    IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: lo, max_period: hi, matype: MaKind::from_matype(kind).unwrap() },
        volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() },
    )
}

fn record(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

fn source(prices: &Column, selectors: &Column, keep_from: usize) -> MavpSource {
    MavpSource::new(prices, selectors, 0..prices.len(), keep_from).unwrap()
}

fn assert_refused_step(periods: &[f64], cut: usize, expected: f64, first_lane: bool) {
    let prices = Column::f64((1..=periods.len()).map(|i| 10.0 * i as f64).collect());
    let selectors = Column::f64(periods.to_vec());
    let src = source(&prices, &selectors, cut);
    let codec = codec(2, 3, 0);
    let ample = MemoryBudget::host_default().workspace("MAVP fixture");
    let prefix = codec.capture_mavp_pass(&src, 0..cut, &[], &ample).unwrap();
    let mut state = codec.restore_mavp(&prefix.after, &src, &ample).unwrap();
    let prior = record(&codec, &state);
    let cursor = state.cursor();
    let mut output = Vec::with_capacity(2);
    output.push(-0.0_f64);
    // Fund the encoded state and output only. Starting or recovering a lane
    // also needs the retained inputs and a candidate window.
    let cap = (prior.len() + output.capacity()) * size_of::<f64>();
    let budget = MemoryBudget::with_cap(Some(cap as u64));
    let workspace = budget.workspace("MAVP candidate").with_resident(cap as u128);
    let result = codec.advance_mavp(&mut state, &src, &workspace);
    if let Ok(Some(value)) = &result {
        output.push(*value);
    }
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(state.cursor(), cursor);
    assert_eq!(record(&codec, &state), prior);
    assert_eq!(budget.committed(), 0);
    if first_lane {
        // Find the first cap that passes lane replay and retained-input
        // admission. The refusal must come from the separate lane directory.
        let mut short = cap as u64;
        let mut ample_bytes = short + 65_536;
        while short + 1 < ample_bytes {
            let next = (short + ample_bytes) / 2;
            let probe = MemoryBudget::with_cap(Some(next));
            let workspace = probe.workspace("MAVP candidate").with_resident(cap as u128);
            let mut candidate = codec.restore_mavp(&prefix.after, &src, &ample).unwrap();
            match codec.advance_mavp(&mut candidate, &src, &workspace) {
                Err(VolasError::Memory(message))
                    if message.contains("MAVP lane replay") || message.contains("MAVP retained observations") =>
                {
                    short = next;
                }
                _ => ample_bytes = next,
            }
        }
        let probe = MemoryBudget::with_cap(Some(ample_bytes));
        let workspace = probe.workspace("MAVP candidate").with_resident(cap as u128);
        assert!(matches!(
            codec.advance_mavp(&mut state, &src, &workspace),
            Err(VolasError::Memory(message)) if message.contains("MAVP lane directory"),
        ));
        assert_eq!(record(&codec, &state), prior);
        assert_eq!(state.cursor(), cursor);
        assert_eq!(output[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(probe.committed(), 0);
    }
    assert_eq!(codec.advance_mavp(&mut state, &src, &ample).unwrap(), Some(expected));
}

#[test]
fn finite_mavp_requires_candidate_workspace_for_an_active_lane() {
    assert_refused_step(&[2.0; 4], 3, 35.0, false);
}

#[test]
fn finite_mavp_requires_workspace_for_the_first_selected_lane() {
    assert_refused_step(&[2.0, 2.0, f64::NAN, 2.0], 3, 30.0, true);
}

#[test]
fn finite_mavp_requires_workspace_to_resume_a_dormant_lane() {
    assert_refused_step(&[2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 2.0], 6, 65.0, false);
}

#[test]
fn missing_mavp_operands_leave_warmup_without_a_lane() {
    let price = Column::f64_with(vec![101.0, 102.0, 103.0], Validity::from_valid_iter(3, [true, false, true]).unwrap()).unwrap();
    let selectors = Column::f64_with(vec![2.0; 3], Validity::from_valid_iter(3, [false, true, true]).unwrap()).unwrap();
    let src = source(&price, &selectors, 3);
    let codec = codec(2, 10, 1);
    let ample = MemoryBudget::host_default().workspace("MAVP warmup");
    let empty = codec.capture_mavp_pass(&src, 0..2, &[], &ample).unwrap();
    assert_eq!(empty.after.len(), RECORD_WORDS);
    assert_eq!(empty.values.null_count(), 2);
    let mut state = codec.restore_mavp(&empty.after, &src, &ample).unwrap();
    let small = MemoryBudget::with_cap(Some(2 * size_of::<u64>() as u64));
    assert_eq!(codec.advance_mavp(&mut state, &src, &small.workspace("one covered input")).unwrap(), None);
    assert_eq!(state.word_len(), RECORD_WORDS + INPUT_WORDS);
    let all = codec.capture_mavp_pass(&src, 0..3, &[], &ample).unwrap();
    assert_eq!(all.values.null_count(), 3);
    assert!(record(&codec, &state).into_iter().eq(all.after.iter().map(|word| word.to_bits())));
}

#[test]
fn finite_mavp_checkpoint_banks_grow_only_for_selected_periods() {
    let prices = Column::f64((1..=24).map(f64::from).collect());
    let mut periods = vec![2.0; 24];
    periods[16] = 7.0;
    periods[23] = 5.0;
    let selectors = Column::f64(periods);
    let src = source(&prices, &selectors, 0);
    let codec = codec(2, 10, 0);
    let workspace = MemoryBudget::host_default().workspace("finite MAVP");
    let early = codec.capture_mavp_pass(&src, 0..12, &[], &workspace).unwrap();
    let late = codec.capture_mavp_pass(&src, 0..17, &[], &workspace).unwrap();
    let full = codec.capture_mavp_pass(&src, 0..24, &[12, 17], &workspace).unwrap();
    assert_eq!(full.points.at(12), Some(early.after.as_slice()));
    assert_eq!(full.points.at(17), Some(late.after.as_slice()));
    // Each lane holds its selector, counts and sums, an exact numerator,
    // and one position and one value per period plus one bitmap word.
    let bits = usize::BITS as usize;
    let numerator = 2 * ((2120 + 2 * bits).div_ceil(64) + (4 * bits + 53).div_ceil(64));
    let lane_width = |period: usize| 2 + 14 + 3 * 8 + numerator + 2 * period + 1;
    assert_eq!(early.after.len(), RECORD_WORDS + lane_width(2));
    assert_eq!(late.after.len(), RECORD_WORDS + lane_width(2) + lane_width(7));
    assert_eq!(full.before.len(), late.after.len());
    assert_eq!(full.after.len(), late.after.len() + lane_width(5));
    let mut state = codec.restore_mavp(&early.after, &src, &workspace).unwrap();
    for row in 12..24 {
        let expected = match row { 16 => 14.0, 23 => 22.0, _ => row as f64 + 0.5 };
        assert_eq!(codec.advance_mavp(&mut state, &src, &workspace).unwrap(), Some(expected));
    }
    assert!(record(&codec, &state).into_iter().eq(full.after.iter().map(|word| word.to_bits())));

    let mut duplicate = early.after.to_vec();
    duplicate.extend_from_slice(&early.after[RECORD_WORDS..]);
    assert!(matches!(codec.restore_mavp(&duplicate, &src, &workspace), Err(VolasError::Value(_))));
}

#[test]
fn recursive_mavp_keeps_one_shared_observation_tail_across_kinds() {
    let prices = Column::f64(vec![0.0; 180]);
    let mut periods = vec![2.0; 180];
    periods[160] = 7.0;
    let selectors = Column::f64(periods);
    let workspace = MemoryBudget::host_default().workspace("dormant MAVP");
    for kind in [1, 3, 4, 6, 7, 8] {
        let codec = codec(1, 20, kind);
        let raw = source(&prices, &selectors, 0);
        let retained = source(&prices, &selectors, 150);
        let early_raw = codec.capture_mavp_pass(&raw, 0..150, &[], &workspace).unwrap();
        let early = codec.capture_mavp_pass(&retained, 0..150, &[], &workspace).unwrap();
        assert_eq!(early.after.len(), early_raw.after.len() + 150 * INPUT_WORDS, "type {kind}");
        let full = codec.capture_mavp_pass(&retained, 0..180, &[], &workspace).unwrap();
        let mut state = codec.restore_mavp(&early.after, &retained, &workspace).unwrap();
        for row in 150..180 {
            let actual = codec.advance_mavp(&mut state, &retained, &workspace).unwrap().unwrap();
            assert_eq!(actual, 0.0, "type {kind} at {row}");
            assert_eq!(actual.to_bits(), full.values.get_f64(row).to_bits());
        }
        assert!(record(&codec, &state).into_iter().eq(full.after.iter().map(|word| word.to_bits())));
    }
}

#[test]
fn mavp_checkpoint_width_counts_each_distinct_selected_lane() {
    let prices = Column::f64(vec![0.0; 206]);
    let mut periods = vec![32.0; prices.len()];
    periods[200..206].copy_from_slice(&[-10.0, 32.9, f64::INFINITY, f64::NAN, 33.0, 32.0]);
    let selectors = Column::f64(periods);
    let input = source(&prices, &selectors, 0);
    let workspace = MemoryBudget::host_default().workspace("MAVP selected lanes");
    for kind in 0..9 {
        let codec = codec(32, 33, kind);
        let full = codec.capture_mavp_pass(&input, 0..206, &[202, 203], &workspace).unwrap();
        let first = full.points.at(202).unwrap();
        let second = full.points.at(203).unwrap();
        assert_eq!(first.len(), RECORD_WORDS + selected_period_words(kind, 32), "kind {kind}");
        assert_eq!(second.len(), first.len() + selected_period_words(kind, 33), "kind {kind}");
        assert_eq!(full.after.len(), second.len(), "kind {kind}");
        assert_eq!(full.before.len(), second.len(), "kind {kind}");
        let mut state = codec.restore_mavp(first, &input, &workspace).unwrap();
        for (row, want) in (202..206).zip([Some(0.0), None, Some(0.0), Some(0.0)]) {
            assert_eq!(codec.advance_mavp(&mut state, &input, &workspace).unwrap(), want, "kind {kind} at {row}");
        }
        assert!(record(&codec, &state).into_iter().eq(full.after.iter().map(|word| word.to_bits())));
        let mut duplicate = second.to_vec();
        duplicate[first.len()..first.len() + 2].copy_from_slice(&first[RECORD_WORDS..RECORD_WORDS + 2]);
        assert!(matches!(codec.restore_mavp(&duplicate, &input, &workspace), Err(VolasError::Value(_))));
    }
}

fn selected_period_words(kind: usize, period: usize) -> usize {
    let count_and_sums = 14 + 8 * 3;
    let bits = usize::BITS as usize;
    let numerator = 2 * ((2120 + 2 * bits).div_ceil(64) + (53 + 4 * bits).div_ceil(64));
    let window = |extent: usize| count_and_sums + 2 * extent + extent.div_ceil(32);
    // A one-period moving average takes the identity SMA layout without a stored numerator.
    if period == 1 {
        return 2 + window(1);
    }
    2 + match kind {
        0 => window(period) + numerator,
        1 => 13,
        2 => window(period) + 2 * numerator,
        3 => 2 * 13,
        4 => 3 * 13,
        5 => window(period) + 4 * numerator,
        6 => window(period + 1) + 8 + 2 + 2 * numerator + 3,
        7 => 3 + 50 + 2 + 56 + 2 * 2 + 3 + 2,
        8 => 6 * 13,
        _ => unreachable!(),
    }
}

#[test]
fn mavp_checkpoint_layout_and_continuation_agree_across_period_bounds() {
    let prices = Column::f64((1..=240).map(f64::from).collect());
    let selectors = Column::f64((1..=240).map(|row| f64::from(row % 30 + 1)).collect());
    let input = source(&prices, &selectors, 0);
    let workspace = MemoryBudget::host_default().workspace("MAVP checkpoint widths");
    let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() };
    let frame = DataFrame::new(vec!["close".into(), "p".into()], vec![prices.clone(), selectors.clone()], None).unwrap();
    for kind in 0..9 {
        for (lo, hi) in [(1, 1), (1, 30), (2, 30), (7, 7), (3, 2)] {
            let expression = format!("mavp:{lo},{hi},{kind}@close,p");
            if lo > hi {
                assert!(matches!(checked_codec(lo, hi, kind), Err(VolasError::Value(message))
                    if message == "invalid MAVP period bounds or moving average type"));
                assert!(matches!(crate::parse(&expression), Err(VolasError::Directive(message))
                    if message == "mavp: min_period (3) must be <= max_period (2)"));
                continue;
            }
            let node = crate::parse(&expression).unwrap();
            let codec = codec(lo, hi, kind);
            let cut = 210;
            let full = codec.capture_mavp_pass(&input, 0..prices.len(), &[cut], &workspace).unwrap();
            assert!(crate::execute(&frame, &node, options).unwrap().equals(&full.values), "{expression}");
            let expected = RECORD_WORDS + (lo..=hi).map(|p| selected_period_words(kind, p)).sum::<usize>();
            assert_eq!(full.after.len(), expected, "{expression}");
            assert_eq!(full.before.len(), expected, "{expression}");
            let mut state = codec.restore_mavp(full.points.at(cut).unwrap(), &input, &workspace).unwrap();
            for row in cut..prices.len() {
                if row + 1 == prices.len() {
                    assert!(record(&codec, &state).into_iter().eq(full.before.iter().map(|word| word.to_bits())), "{expression}");
                }
                let value = codec.advance_mavp(&mut state, &input, &workspace).unwrap().map(f64::to_bits);
                let wanted = full.values.is_valid(row).then(|| full.values.get_f64(row).to_bits());
                assert_eq!(value, wanted, "{expression} at row {row}");
            }
            assert!(record(&codec, &state).into_iter().eq(full.after.iter().map(|word| word.to_bits())), "{expression}");
        }
    }
}

#[test]
fn mavp_checkpoint_refuses_impossible_retained_observations_and_lane_counts() {
    let prices = Column::f64((0..60).map(|i| 100.0 + (f64::from(i) * 0.37).sin()).collect());
    let selectors = Column::f64(vec![5.0; prices.len()]);
    let workspace = MemoryBudget::host_default().workspace("MAVP input record");
    for kind in [0, 1, 3, 4, 5, 6, 7, 8] {
        let codec = codec(2, 10, kind);
        let src = source(&prices, &selectors, 4);
        let initial = codec.capture_mavp_pass(&src, 0..4, &[], &workspace).unwrap();
        assert_eq!(initial.after.len(), RECORD_WORDS + 4 * INPUT_WORDS);
        for at in [RECORD_WORDS + 2, RECORD_WORDS + 3 * INPUT_WORDS + 2] {
            let mut bad = initial.after.to_vec();
            bad[at] = f64::NAN;
            assert!(matches!(codec.restore_mavp(&bad, &src, &workspace), Err(VolasError::Value(_))));
        }
        let src = source(&prices, &selectors, prices.len());
        let full = codec.capture_mavp_pass(&src, 0..prices.len(), &[], &workspace).unwrap();
        let mut truncated = full.after.to_vec();
        truncated.pop();
        assert!(matches!(codec.restore_mavp(&truncated, &src, &workspace), Err(VolasError::Value(_))));
        for word in [f64::NAN, -1.0, 1.5, 11.0] {
            let mut bad = full.after.to_vec();
            let observations = bad[37] as usize;
            bad[RECORD_WORDS + observations * INPUT_WORDS] = word;
            assert!(matches!(codec.restore_mavp(&bad, &src, &workspace), Err(VolasError::Value(_))));
        }
    }
}

#[test]
fn mavp_cache_with_two_missing_operands_uses_the_joint_clock() {
    let n = 2_404;
    let close: Vec<_> = (0..n).map(|i| if i % 29 == 0 { f64::NAN } else { 100.0 + (i % 19) as f64 / 8.0 }).collect();
    let periods: Vec<_> = (0..n).map(|i| if i % 31 == 0 { f64::NAN } else { [5.0, 10.0, 20.0, 50.0][i % 4] }).collect();
    let frame = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![Column::f64(close.clone()), Column::f64(periods.clone())],
        None,
    ).unwrap();
    let name = "mavp:1,128,1@close,p";
    let node = crate::parse(name).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let mut live = crate::LiveFrame::new(frame).unwrap();
    let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() };
    live.install_computed(name, (*node).clone(), options, &mut budget).unwrap();
    let got = live.frame().column(name).unwrap();
    let joint: Vec<_> = close.iter().zip(&periods).filter(|(price, period)| price.is_finite() && period.is_finite())
        .map(|(&price, _)| price).collect();
    let mut count = 0;
    assert_eq!(got.len(), n);
    for (row, (&price, &period)) in close.iter().zip(&periods).enumerate() {
        if price.is_nan() || period.is_nan() {
            assert!(!got.is_valid(row), "row {row}");
            continue;
        }
        count += 1;
        if count < 128 {
            assert!(!got.is_valid(row), "row {row}");
            continue;
        }
        let window = period as usize;
        let aligned = &joint[128 - window..count];
        let seed = aligned[..window].iter().sum::<f64>() / period;
        let expected = aligned[window..].iter().fold(seed, |avg, &price| avg + (price - avg) * (2.0 / (period + 1.0)));
        assert!(got.is_valid(row), "row {row}");
        assert!((got.get_f64(row) - expected).abs() < 1e-12, "row {row}");
    }
    let batch = crate::exec::execute(live.frame(), &node, options).unwrap();
    assert!(got.equals(&batch));
}

#[test]
fn warm_mavp_output_refusal_preserves_the_original_checkpoint() {
    let name = "mavp:2,8,1@close,p";
    let frame = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![Column::f64(vec![10.0, 20.0, 30.0]), Column::f64(vec![2.0; 3])],
        None,
    ).unwrap();
    let ast = crate::parse(name).unwrap();
    let point = crate::session_fixtures::capture(&frame, &ast, 1, Default::default()).unwrap().unwrap();
    let before = point.state.as_ref().unwrap().iter().map(|word| word.to_bits()).collect::<Vec<_>>();
    let mut output = vec![-0.0_f64];
    let mut budget = MemoryBudget::with_cap(Some(2 * size_of::<f64>() as u64));
    let result = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &ast, &point, 1..3, 0, budget)
    };
    if let Ok(Some((values, _))) = &result {
        output.extend_from_slice(values.as_f64().unwrap());
    }
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(output.iter().map(|word| word.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits()]);
    assert!(point.state.as_ref().unwrap().iter().map(|word| word.to_bits()).eq(before));
    let retry = |point, rows| {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
        crate::exec_resume::resume::execute_resume_in(frame, &ast, point, rows, 0, budget)
    }.unwrap().unwrap();
    let (values, next) = retry(&point, 1..3);
    assert_eq!(values.null_count(), 2);
    assert_eq!(next.binding().covered, 0..3);
    let (_, before_last) = retry(&point, 1..2);
    for (actual, end) in [(before_last, 2), (next, 3)] {
        let expected = crate::session_fixtures::capture(&frame, &ast, end, Default::default()).unwrap().unwrap();
        assert_eq!(actual.binding().covered, expected.binding().covered);
        assert!(actual.state.as_ref().unwrap().iter().map(|word| word.to_bits())
            .eq(expected.state.as_ref().unwrap().iter().map(|word| word.to_bits())));
    }
}

#[test]
fn recursive_mavp_declines_a_dormant_period_when_the_source_rows_are_missing() {
    let prices = Column::f64((1..=10).map(f64::from).collect());
    let selectors = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0]);
    let codec = codec(2, 3, 1);
    let workspace = MemoryBudget::host_default().workspace("recursive MAVP source");
    let raw = source(&prices, &selectors, 0);
    let prefix = codec.capture_mavp_pass(&raw, 0..8, &[], &workspace).unwrap();
    let mut state = codec.restore_mavp(&prefix.after, &raw, &workspace).unwrap();
    assert_eq!(codec.advance_mavp(&mut state, &raw, &workspace).unwrap(), Some(8.5));
    let before = record(&codec, &state);
    let p = Column::f64(vec![10.0]);
    let s = Column::f64(vec![3.0]);
    let truncated = MavpSource::new(&p, &s, 9..10, 9).unwrap();
    let mut values = vec![-0.0_f64, 42.0];
    let outcome = codec.advance_mavp(&mut state, &truncated, &workspace);
    if let Ok(Some(value)) = &outcome {
        values.push(*value);
    }
    assert!(matches!(outcome, Err(VolasError::Value(_))));
    assert_eq!(values.iter().map(|word| word.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
    assert_eq!(record(&codec, &state), before);
    assert_eq!(codec.advance_mavp(&mut state, &raw, &workspace).unwrap(), Some(9.0));
}

#[test]
fn a_truncated_finite_mavp_checkpoint_preserves_the_previous_output() {
    let prices = Column::f64((1..=7).map(|row| 10.0 * f64::from(row)).collect());
    let selectors = Column::f64(vec![2.0; prices.len()]);
    let frame = DataFrame::new(vec!["close".into(), "p".into()], vec![prices, selectors], None).unwrap();
    let node = crate::parse("mavp:2,4,0@close,p").unwrap();
    let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() };
    let point = crate::session_fixtures::capture(&frame, &node, 5, options).unwrap().unwrap();
    let mut words = point.state.as_deref().unwrap().to_vec();
    words.pop().unwrap();
    let mut staging = MemoryBudget::host_default();
    let state = volas_compute::StateWords::from_vec_in(words.clone(), &mut staging).unwrap();
    let invalid = crate::live::Checkpoint::with_state_in(point.binding().clone(), state, &mut staging).unwrap();

    let mut budget = MemoryBudget::host_default();
    let mut output = vec![-0.0_f64, 42.0];
    let result = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(options);
        crate::exec_resume::resume::execute_resume_in(frame, &node, &invalid, 5..7, 0, budget)
    }.unwrap();
    if let Some((tail, _)) = &result {
        output.extend_from_slice(tail.as_f64().unwrap());
    }
    assert!(result.is_none());
    assert_eq!(output.iter().map(|word| word.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
    assert!(invalid.state.as_deref().unwrap().iter().map(|word| word.to_bits()).eq(words.iter().map(|word| word.to_bits())));
    assert_eq!(budget.committed(), 0);

    let (tail, next) = {
        let budget = &mut budget;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&frame, &workspace).with_options(options);
        crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 5..7, 0, budget)
    }.unwrap().unwrap();
    assert_eq!(tail.as_f64().unwrap(), &[55.0, 65.0]);
    assert_eq!(next.binding().covered, 0..7);
}

#[test]
fn trima_warmup_has_no_lane_and_a_forged_lane_count_is_refused() {
    let prices = Column::f64((10..22).map(f64::from).collect());
    let selectors = Column::f64(vec![5.0; prices.len()]);
    let src = source(&prices, &selectors, 0);
    let codec = codec(2, 6, 5);
    let workspace = MemoryBudget::host_default().workspace("TRIMA MAVP");
    let prefix = codec.capture_mavp_pass(&src, 0..5, &[], &workspace).unwrap();
    assert_eq!(prefix.after.len(), RECORD_WORDS);
    assert_eq!(prefix.values.null_count(), 5);
    let mut state = codec.restore_mavp(&prefix.after, &src, &workspace).unwrap();
    assert_eq!(codec.advance_mavp(&mut state, &src, &workspace).unwrap(), Some(13.0));
    let full = codec.capture_mavp_pass(&src, 0..11, &[], &workspace).unwrap();
    let output = vec![99.0_f64];
    for count in [0.0, 6.0, -1.0, 1.5, f64::NAN, f64::INFINITY] {
        let mut words = full.after.to_vec();
        words[RECORD_WORDS + 2] = count;
        let result = codec.restore_mavp(&words, &src, &workspace);
        assert!(matches!(result, Err(VolasError::Value(_))), "lane count {count}");
        assert_eq!(output, [99.0], "lane count {count}");
    }
}

#[test]
fn recursive_mavp_rejects_a_shortened_dormant_prefix() {
    let prices = Column::f64((0..60).map(|i| 100.0 + (f64::from(i) * 0.37).sin()).collect());
    let selectors = Column::f64(vec![10.0; 60]);
    let workspace = MemoryBudget::host_default().workspace("MAVP prefix width");
    for kind in [1, 6, 8] {
        let codec = codec(2, 10, kind);
        let pass = codec.capture_mavp_pass(&source(&prices, &selectors, 60), 0..60, &[], &workspace).unwrap();
        assert_eq!(pass.after[37], 60.0);
        let mut short = pass.after.to_vec();
        short.drain(RECORD_WORDS..RECORD_WORDS + 2 * INPUT_WORDS);
        short[37] = 58.0;
        assert!(matches!(codec.restore(&short, &workspace), Err(VolasError::Value(_))));
        for count in [f64::NAN, -1.0, 2.5] {
            let mut bad = pass.after.to_vec();
            bad[31] = count;
            assert!(matches!(codec.restore(&bad, &workspace), Err(VolasError::Value(_))));
        }
    }
}

#[test]
fn covered_recursive_mavp_matches_its_aligned_lane_at_each_warmup_boundary() {
    let workspace = MemoryBudget::host_default().workspace("MAVP alignment");
    for (kind, warm, lane_warm) in [
        (1, 18, 1), (3, 36, 2), (4, 54, 3), (6, 19, 2), (7, 32, 32), (8, 108, 6),
    ] {
        let codec = codec(2, 19, kind);
        for scale in [1.0, f64::MAX / 8.0] {
            let values: Vec<f64> = (0..240)
                .map(|i| scale * ((f64::from(i) * 0.271).cos() + 0.125))
                .collect();
            let prices = Column::f64(values.clone());
            let selectors = Column::f64(vec![2.0; values.len()]);
            let src = source(&prices, &selectors, 0);
            let offset = warm - lane_warm;
            let lane = DataFrame::new(
                vec!["close".into()], vec![Column::f64(values[offset..].to_vec())], None,
            ).unwrap();
            let line = crate::parse(&format!("ma:2,{kind}")).unwrap();
            let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Omit, ..Default::default() };
            let expected = crate::exec::execute(&lane, &line, options).unwrap();
            let first = codec.capture_mavp_pass(&src, 0..1, &[], &workspace).unwrap();
            let mut state = codec.restore_mavp(&first.after, &src, &workspace).unwrap();
            assert!(!first.values.is_valid(0));
            let mut from = 1;
            for end in [warm, warm + 1, warm + 11, values.len()] {
                for row in from..end {
                    let actual = codec.advance_mavp(&mut state, &src, &workspace).unwrap();
                    if row < warm {
                        assert!(actual.is_none());
                    } else {
                        let expected = expected.get_f64(row - offset);
                        assert_eq!(actual.unwrap().to_bits(), expected.to_bits(), "type {kind}, scale {scale}, row {row}");
                    }
                }
                let full = codec.capture_mavp_pass(&src, 0..end, &[], &workspace).unwrap();
                assert_eq!(state.word_len(), full.after.len());
                let saved = record(&codec, &state);
                assert!(saved.iter().copied().eq(full.after.iter().map(|word| word.to_bits())));
                state = codec.restore_mavp(&full.after, &src, &workspace).unwrap();
                from = end;
            }
        }
    }
}
