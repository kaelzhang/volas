//! Retained operands authenticate the narrow words that feed a projection.

use volas_compute::metadata::{BollLine, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_compute::ring::RingSeed;
use volas_core::{MemoryBudget, Reduction, VolasError};

const SUMS: usize = 31 + 14;
const AUXILIARY: usize = SUMS + 8 * 3;

fn bits(value: StepOutcome) -> u64 {
    match value {
        StepOutcome::Value(Some(value)) => value.to_bits(),
        other => panic!("expected a present projection, got {other:?}"),
    }
}

#[test]
fn retained_operands_authenticate_all_narrow_ring_projections() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("checkpoint readout");
    let reduce = |reduction| IndicatorKernel::WindowReduction { period: 3, reduction };
    let ma = |kind| IndicatorKernel::MovingAverage(MaStage::new(3, kind).unwrap());

    // Window after advancing is [2,3,4]. The pair is either y=x or volume
    // [4,6,8]. Its sample variance is 1, population variance is 2/3.
    let cases = [
        ("var", reduce(Reduction::Var { ddof: 1 }), &[(1, 14.0)][..], 1.0, false),
        ("std", reduce(Reduction::Std { ddof: 1 }), &[(1, 14.0)], 1.0, false),
        ("sem", reduce(Reduction::Sem { ddof: 1 }), &[(5, 0.0)], (1.0_f64 / 3.0).sqrt(), false),
        ("cov", reduce(Reduction::Cov { ddof: 1 }), &[(4, 14.0), (7, 0.0)], 1.0, true),
        ("corr", reduce(Reduction::Corr), &[(3, 14.0), (6, 0.0)], 1.0, true),
        ("correl", IndicatorKernel::Correlation { period: 3 }, &[(2, 6.0)], 1.0, true),
        ("sum", reduce(Reduction::Sum), &[(0, 6.0)], 9.0, false),
        ("mean", reduce(Reduction::Mean), &[(0, 6.0)], 3.0, false),
        ("sma", ma(0), &[(0, 6.0)], 3.0, false),
        ("wma", ma(2), &[(0, 6.0), (7, 14.0)], 20.0 / 6.0, false),
        ("trima", ma(5), &[(1, 5.0), (2, 3.0), (3, 4.0)], 3.0, false),
        ("vwma", IndicatorKernel::VolumeWeightedAverage { period: 3 }, &[(2, 12.0), (4, 28.0), (6, 0.0)], 58.0 / 18.0, true),
        ("cog", IndicatorKernel::CenterOfGravity { period: 3 }, &[(7, 14.0)], -16.0 / 9.0, false),
        ("boll", IndicatorKernel::Bollinger { period: 3, times: 2.0, line: BollLine::Upper },
            &[(1, 14.0)], 3.0 + 2.0 * (2.0_f64 / 3.0).sqrt(), false),
        ("stddev", IndicatorKernel::StandardDeviation { period: 3, multiplier: 1.0 },
            &[(1, 14.0)], (2.0_f64 / 3.0).sqrt(), false),
    ];
    for (label, kernel, fields, expected, paired) in cases {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let mut live = codec.start(0, &workspace).unwrap();
        let operands = |row| {
            let x = (row + 1) as f64;
            [Some(x), Some(if label == "vwma" { 2.0 * x } else { x })]
        };
        let slots = 1 + usize::from(paired);
        for row in 0..3 {
            codec.advance_row(&mut live, row, &operands(row)[..slots], codec.clock(), &workspace).unwrap();
        }
        let mut words = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut words).unwrap();
        let mut restored = codec.restore(&words, &workspace).unwrap();
        for state in [&mut live, &mut restored] {
            let got = codec.advance_row(state, 3, &operands(3)[..slots], codec.clock(), &workspace).unwrap();
            assert_eq!(bits(got), expected.to_bits(), "{label}");
        }

        for &(index, exact) in fields {
            let offset = SUMS + 3 * index;
            assert_eq!(&words[offset..offset + 3], &[exact, 0.0, 1.0], "{label}[{index}]");
            let mut changed = words.clone();
            changed[offset] = exact + 19.0;
            let mut seeds = vec![RingSeed::default(); codec.ring_node_count().unwrap()];
            assert!(matches!(codec.inspect_words(changed.len(), |i| changed[i]), Err(VolasError::Value(_))), "{label}[{index}]");
            assert!(matches!(codec.restore(&changed, &workspace), Err(VolasError::Value(_))), "{label}[{index}]");
            assert!(matches!(codec.seed_ring(&changed, &mut seeds), Err(VolasError::Value(_))), "{label}[{index}]");
        }
    }
}

#[test]
fn triangular_checkpoint_preserves_rounded_inner_means_at_ties() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("triangular rounding");
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(3, 5).unwrap()), Default::default(),
    ).unwrap();
    let next = 1.0_f64.next_up();
    let mut live = codec.start(0, &workspace).unwrap();
    for (row, value) in [next, 1.0, next].into_iter().enumerate() {
        codec.advance_row(&mut live, row, &[Some(value)], codec.clock(), &workspace).unwrap();
    }
    let mut words = vec![0.0; live.word_len()];
    codec.write_words(&live, &mut words).unwrap();
    let mut restored = codec.restore(&words, &workspace).unwrap();
    for state in [&mut live, &mut restored] {
        // Window [1, next, next]: inner means are 1 and next. The tie in
        // the outer mean rounds to 1. The directly weighted mean rounds up.
        assert_eq!(bits(codec.advance_row(state, 3, &[Some(next)], codec.clock(), &workspace).unwrap()), 1.0_f64.to_bits());
    }
}

#[test]
fn acceleration_band_rejects_a_changed_slide_total() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("acceleration band readout");
    let codec = IndicatorCodec::new(
        IndicatorKernel::AccelerationBand { period: 3, upper: true }, Default::default(),
    ).unwrap();
    let mut live = codec.start(0, &workspace).unwrap();
    // Flat high-to-low ranges make each upper edge exactly the price.
    for (row, price) in [1.0, 2.0, 4.0].into_iter().enumerate() {
        codec.advance_row(&mut live, row, &[Some(price); 2], codec.clock(), &workspace).unwrap();
    }
    let mut words = vec![0.0; live.word_len()];
    codec.write_words(&live, &mut words).unwrap();
    assert_eq!(&words[AUXILIARY..AUXILIARY + 4], &[7.0, 0.0, 0.0, 3.0]);
    let mut restored = codec.restore(&words, &workspace).unwrap();
    let got = codec.advance_row(&mut restored, 3, &[Some(6.0); 2], codec.clock(), &workspace).unwrap();
    assert_eq!(bits(got), 4.0_f64.to_bits());
    words[AUXILIARY] = 19.0;
    assert!(matches!(codec.inspect_words(words.len(), |i| words[i]), Err(VolasError::Value(_))));
    assert!(matches!(codec.restore(&words, &workspace), Err(VolasError::Value(_))));
}

#[test]
fn rolling_checkpoints_authenticate_effective_terms_across_variants() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("rolling checkpoint terms");
    let cases = [
        (IndicatorKernel::ChaikinMoneyFlow { period: 3 }, "cmf", 4, 0.5),
        (IndicatorKernel::VolumeRatio { period: 3 }, "vr", 2, f64::INFINITY),
        (IndicatorKernel::Coppock { period: 3, long: 2, short: 1 }, "coppock", 1, 400.0),
        (IndicatorKernel::MoneyFlowIndex { period: 3 }, "mfi", 4, 100.0),
        (IndicatorKernel::Kst, "kst", 1, 100.0 * (1023.0 + 2.0 * 32767.0 + 3.0 * 1048575.0 + 4.0 * 1073741823.0)),
        (IndicatorKernel::IntradayMomentum { period: 3 }, "imi", 2, 100.0),
        (IndicatorKernel::EaseOfMovement { period: 3 }, "emv", 3, 2.0),
        (IndicatorKernel::UltimateOscillator { periods: [2, 3, 4] }, "ultosc", 3, 75.0),
        (IndicatorKernel::WilliamsVariableAccumulationDistribution { period: 3 }, "wvad", 5, 6.0),
    ];
    for (kernel, label, slots, expected) in cases {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let mut live = codec.start(0, &workspace).unwrap();
        let bar = |row| {
            let low = row as f64;
            let high = low + 4.0;
            let open = low + 1.0;
            let close = low + 3.0;
            let volume = 4.0;
            match label {
                "cmf" | "mfi" => [high, low, close, volume, 0.0],
                "vr" => [close, volume, 0.0, 0.0, 0.0],
                "coppock" | "kst" => [2.0_f64.powi(row as i32), 0.0, 0.0, 0.0, 0.0],
                "imi" => [open, close, 0.0, 0.0, 0.0],
                "emv" => [high, low, 200_000_000.0, 0.0, 0.0],
                "ultosc" => [high, low, close, 0.0, 0.0],
                "wvad" => [open, high, low, close, volume],
                _ => unreachable!(),
            }.map(Some)
        };
        for row in 0..46 {
            codec.advance_row(&mut live, row, &bar(row)[..slots], codec.clock(), &workspace).unwrap();
        }
        let mut words = vec![0.0; live.word_len()];
        codec.write_words(&live, &mut words).unwrap();
        let mut restored = codec.restore(&words, &workspace).unwrap();
        let output = codec.advance_row(&mut restored, 46, &bar(46)[..slots], codec.clock(), &workspace).unwrap();
        assert_eq!(bits(output), expected.to_bits(), "{label}");

        // Alter the first effective term sum, keeping position and count
        // intact. All chosen per-bar values and their retained sums are exact.
        assert!(words[AUXILIARY].is_finite() && words[AUXILIARY + 1].is_finite(), "{label}");
        words[AUXILIARY] += 1.0;
        assert!(matches!(codec.inspect_words(words.len(), |i| words[i]), Err(VolasError::Value(_))), "{label}");
        assert!(matches!(codec.restore(&words, &workspace), Err(VolasError::Value(_))), "{label}");
    }
}

#[test]
fn beta_checkpoint_authenticates_dense_shifted_returns() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("Beta checkpoint terms");
    let codec = IndicatorCodec::new(IndicatorKernel::Beta { period: 3 }, Default::default()).unwrap();
    let mut live = codec.start(0, &workspace).unwrap();
    for (row, price) in [1.0, 2.0, 1.0, 2.0, 1.0].into_iter().enumerate() {
        codec.advance_row(&mut live, row, &[Some(price); 2], codec.clock(), &workspace).unwrap();
    }
    let mut words = vec![0.0; live.word_len()];
    codec.write_words(&live, &mut words).unwrap();
    let mut restored = codec.restore(&words, &workspace).unwrap();
    // Both series have the same returns (1, -1/2, 1), so the slope is one.
    let value = codec.advance_row(&mut restored, 5, &[Some(2.0); 2], codec.clock(), &workspace).unwrap();
    assert_eq!(bits(value), 1.0_f64.to_bits());
    assert_eq!(words[AUXILIARY], 0.5);
    words[AUXILIARY] = 9.0;
    assert!(matches!(codec.inspect_words(words.len(), |i| words[i]), Err(VolasError::Value(_))));
}

#[test]
fn dispersion_readouts_keep_extreme_and_subnormal_bits_without_spill() {
    let ample = MemoryBudget::with_cap(Some(1 << 20)).workspace("dispersion seed");
    let resident = 4 * (size_of::<usize>() + size_of::<Option<f64>>());
    let tight = MemoryBudget::with_cap(Some(resident as u64)).workspace("resident dispersion readout");
    let tiny = f64::from_bits(1);
    for (spike, deviation, upper) in [
        (4.0 * tiny, f64::from_bits(2), f64::from_bits(3)),
        (2.0_f64.powi(1000), 3.0_f64.sqrt() * 2.0_f64.powi(998),
            (1.0 + 3.0_f64.sqrt()) * 2.0_f64.powi(998)),
    ] {
        for (kernel, expected) in [
            (IndicatorKernel::StandardDeviation { period: 4, multiplier: 1.0 }, deviation),
            (IndicatorKernel::Bollinger { period: 4, times: 1.0, line: BollLine::Upper }, upper),
        ] {
            let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
            let mut live = codec.start(0, &ample).unwrap();
            for (row, price) in [0.0, 0.0, spike, 0.0].into_iter().enumerate() {
                codec.advance_row(&mut live, row, &[Some(price)], codec.clock(), &ample).unwrap();
            }
            let mut words = vec![0.0; live.word_len()];
            codec.write_words(&live, &mut words).unwrap();
            let mut restored = codec.restore(&words, &ample).unwrap();
            // The retained window has one spike and three zeros, so its
            // population variance is 3*spike²/16 and its mean is spike/4.
            for state in [&mut live, &mut restored] {
                let got = codec.advance_row(state, 4, &[Some(0.0)], codec.clock(), &tight).unwrap();
                assert_eq!(bits(got), expected.to_bits());
            }
        }
    }
}

#[test]
fn beta_checkpoint_rejects_an_unwitnessed_peak_across_observation_gaps() {
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("Beta checkpoint terms");
    let codec = IndicatorCodec::new(IndicatorKernel::Beta { period: 3 }, Default::default()).unwrap();
    let mut state = codec.start(0, &workspace).unwrap();
    for (row, price) in [(0, 1.0), (3, 2.0), (7, 1.0), (8, 2.0), (12, 1.0)] {
        codec.advance_row(&mut state, row, &[Some(price); 2], codec.clock(), &workspace).unwrap();
    }
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let mut restored = codec.restore(&words, &workspace).unwrap();
    let value = codec.advance_row(&mut restored, 13, &[Some(2.0); 2], codec.clock(), &workspace).unwrap();
    assert_eq!(bits(value), 1.0_f64.to_bits());

    let peak = AUXILIARY + 10;
    words[peak] = f64::MAX;
    assert!(matches!(codec.inspect_words(words.len(), |i| words[i]), Err(VolasError::Value(_))));
}

#[test]
fn finite_composition_refuses_totals_from_different_samples_in_each_clock() {
    use volas_compute::metadata::FiniteComposition;
    use volas_compute::{Clock, IndicatorOptions};

    let workspace = MemoryBudget::host_default().workspace("finite composition evidence");
    let bbi = FiniteComposition::bbi([2, 3, 4, 5]).unwrap();
    let percentage = FiniteComposition::percentage(MaStage::new(2, 0).unwrap(), MaStage::new(3, 0).unwrap()).unwrap();
    for clock in [Clock::Positions, Clock::Observations] {
        for (composition, is_bbi) in [(bbi.clone(), true), (percentage.clone(), false)] {
            let width = composition.state_words();
            let codec = IndicatorCodec::new(
                IndicatorKernel::FiniteComposition(composition),
                IndicatorOptions { window_clock: clock, ..Default::default() },
            ).unwrap();
            let checkpoint = |offset: f64, wide: bool| {
                let mut live = codec.start(50, &workspace).unwrap();
                for row in 0..8 {
                    if row == 2 { continue; }
                    let x = if wide && row >= 4 { [f64::MAX, 1.0, 2.0_f64.powi(-250), f64::MAX][row - 4] }
                            else { 2.0 * row as f64 };
                    codec.advance_row(&mut live, 50 + row, &[Some(x + offset)], clock, &workspace).unwrap();
                }
                let mut words = vec![0.0; live.word_len()];
                codec.write_words(&live, &mut words).unwrap();
                words
            };
            let mut words = checkpoint(0.0, false);
            let other = checkpoint(16.0, false);
            assert_eq!(words[AUXILIARY], 1.0);
            let mut state = codec.restore(&words, &workspace).unwrap();
            let result = codec.advance_row(&mut state, 58, &[Some(16.0)], clock, &workspace).unwrap();
            // A two-row ramp mean is 15 and a three-row mean is 14. BBI
            // also includes the four- and five-row means, 13 and 12.
            let expected = if is_bbi { 13.5_f64 } else { 1.0 / 14.0 * 100.0 };
            assert_eq!(bits(result), expected.to_bits());

            for offset in [AUXILIARY, AUXILIARY + 3] {
                let old = words[offset];
                words[offset] = if offset == AUXILIARY { 2.0 } else { 1.0 };
                assert!(codec.restore(&words, &workspace).is_err());
                words[offset] = old;
            }
            let start = if is_bbi { AUXILIARY } else { AUXILIARY + width / 2 };
            words[start..AUXILIARY + width].copy_from_slice(&other[start..AUXILIARY + width]);
            assert!(codec.inspect_words(words.len(), |i| words[i]).is_err());
            assert!(codec.restore(&words, &workspace).is_err());
            let mut seeds = vec![RingSeed::default(); codec.ring_node_count().unwrap()];
            assert!(codec.seed_ring(&words, &mut seeds).is_err());

            let mut wide = checkpoint(0.0, true);
            if wide[AUXILIARY] == 2.0 {
                codec.restore(&wide, &workspace).unwrap();
                // Flip a low limb while keeping its count and sign canonical.
                let limb = &mut wide[AUXILIARY + 6];
                *limb = f64::from((*limb as u32) ^ 1);
                assert!(codec.inspect_words(wide.len(), |i| wide[i]).is_err());
                assert!(codec.restore(&wide, &workspace).is_err());
            } else if is_bbi {
                panic!("the BBI sample has an exact sum above the narrow range");
            }
        }
    }
}

#[test]
fn ultimate_oscillator_authenticates_its_next_prior_close() {
    use volas_compute::{Clock, IndicatorOptions};

    let workspace = MemoryBudget::host_default().workspace("ultimate oscillator close evidence");
    for clock in [Clock::Positions, Clock::Observations] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::UltimateOscillator { periods: [2, 3, 4] },
            IndicatorOptions { window_clock: clock, ..Default::default() },
        ).unwrap();
        let mut state = codec.start(20, &workspace).unwrap();
        let bar = |i| [Some(i as f64 + 4.0), Some(i as f64), Some(i as f64 + 3.0)];
        for row in 20..28 {
            codec.advance_row(&mut state, row, &bar(row), clock, &workspace).unwrap();
        }
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let mut restored = codec.restore(&words, &workspace).unwrap();
        assert_eq!(bits(codec.advance_row(&mut restored, 28, &bar(28), clock, &workspace).unwrap()), 75.0_f64.to_bits());
        let last = words.len() - 1;
        assert_eq!(words[last], 30.0);
        words[last] += 1.0;
        assert!(codec.inspect_words(words.len(), |i| words[i]).is_err());
        assert!(codec.restore(&words, &workspace).is_err());
        let mut seeds = [RingSeed::default(); 2];
        assert!(codec.seed_ring(&words, &mut seeds).is_err());
    }
}
