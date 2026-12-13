use crate::raw::indicators::SmoothingCodec;

fn carried_scale(words: &[f64]) -> volas_numeric::scale::ScalePower {
    // Finite activity adds a tag above the high half of the scale word.
    let high_half = words[2] - f64::from(u32::MAX) - 1.0;
    volas_numeric::scale::ScalePower::decode(&[words[1], high_half]).unwrap()
}

#[test]
fn deep_decay_preserves_activity_past_the_binary64_projection() {
    for (codec, period) in [(SmoothingCodec::ema(3), 3), (SmoothingCodec::wilder(2), 2)] {
        // Every complete step after an exact seed halves the live value.
        let seed = 2_f64.powi(-600);
        let mut prices = vec![0.0; 2101];
        prices[..period].fill(seed);
        let live = codec.capture(&prices).unwrap();
        assert_eq!(live.value().to_bits(), 0);
        let mut words = Vec::new();
        live.snapshot_into(&mut words);
        let (significand, exponent) = (
            words[0],
            carried_scale(&words),
        );
        assert_ne!(significand, 0.0);
        assert_eq!(
            exponent.to_wide(significand).parts(),
            (1.0, -600 - (prices.len() - period) as i64),
        );
        let mut bound = Vec::new();
        codec.snapshot_bound(live, &mut bound).unwrap();
        assert_eq!(bound[..SmoothingCodec::WORDS], words);
        let mut restored = codec.restore_bound(&bound).unwrap();
        codec.advance(&mut restored, 0.0).unwrap();
        let mut next = Vec::new();
        restored.snapshot_into(&mut next);
        assert_eq!(next.len(), SmoothingCodec::WORDS);
        assert_eq!(
            carried_scale(&next)
                .to_wide(next[0])
                .parts(),
            (1.0, -601 - (prices.len() - period) as i64),
        );
    }
}

#[test]
fn bound_checkpoint_requires_the_same_smoother_and_period() {
    let codec = SmoothingCodec::ema(2);
    let live = codec.capture(&[1.0, 3.0]).unwrap();
    let mut snapshot = vec![];
    codec.snapshot_bound(live, &mut snapshot).unwrap();
    assert_eq!(codec.layout().snapshot_words, snapshot.len());
    assert_eq!(codec.restore_bound(&snapshot).unwrap().value(), 2.0);
    for other in [
        SmoothingCodec::ema(3),
        SmoothingCodec::wilder(2),
        SmoothingCodec::keltner_middle(2),
    ] {
        assert!(other.restore_bound(&snapshot).is_none());
    }
    snapshot[1] = 0.5;
    assert!(codec.restore_bound(&snapshot).is_none());
}

#[test]
fn bound_checkpoint_refuses_wrong_output_width_without_writing() {
    let codec = SmoothingCodec::ema(2);
    let state = codec.capture(&[1.0, 3.0]).unwrap();
    for len in [SmoothingCodec::WORDS - 1, SmoothingCodec::BOUND_WORDS - 1] {
        let mut out = vec![42.0; len];
        assert!(matches!(codec.write_bound(state, &mut out), Err(volas_core::VolasError::Shape(_))));
        assert_eq!(out, vec![42.0; len]);
    }
}

#[test]
fn zero_period_ema_has_no_values_and_nan_identity_publishes_activity() {
    use crate::raw::codec_test_support::{capture_words_with, workspace};
    use crate::raw::indicators::ema_pass;
    use crate::raw::indicators::test_support::{col, prop_options};
    use crate::{IndicatorCodec, IndicatorKernel};

    let ws = workspace();
    let result = ema_pass(&[1.0, 3.0], 0, &ws).unwrap();
    assert_eq!(result.len(), 2);
    assert!(result.into_iter().all(f64::is_nan));
    let data = [f64::NAN; 2];
    let dc = col(&data);
    let kernel = IndicatorKernel::Smoothing(SmoothingCodec::ema(1));
    let codec = IndicatorCodec::new(kernel.clone(), prop_options()).unwrap();
    let pass = codec.capture_pass(&[&dc], 0, 0..data.len(), &[], &ws).unwrap();
    let expected = capture_words_with(kernel, prop_options(), &[&data], 0).unwrap();
    assert_eq!(pass.after, expected);
    assert!((0..data.len()).all(|row| pass.values.is_valid(row) && pass.values.get_f64(row).is_nan()));
}

#[test]
fn output_only_ema_propagates_a_nan_inside_the_seed() {
    use crate::raw::indicators::ema_pass;

    let ws = crate::raw::codec_test_support::workspace();
    let mut prices = [3.0, 6.0, 9.0, 12.0, 15.0];
    for row in 0..3 {
        let saved = prices[row];
        prices[row] = f64::NAN;
        assert!(ema_pass(&prices, 3, &ws).unwrap().into_iter().all(f64::is_nan));
        prices[row] = saved;
    }
}

#[test]
fn efi_keeps_the_same_subnormal_prefix_before_an_overflowing_force() {
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::IndicatorKernel;

    // Three seed forces are [3q, 0, 0], where q is the smallest subnormal.
    // The next zero force halves q. Its projection rounds to even zero.
    let small = f64::from_bits(3);
    let close = [0.0, small, small, small, small, f64::MAX];
    let volume = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0];
    let prefix = values(crate::indicators::efi(&col(&close[..5]), &col(&volume[..5]), 3, prop_options(), &mut budget()).unwrap());
    let full = values(crate::indicators::efi(&col(&close), &col(&volume), 3, prop_options(), &mut budget()).unwrap());
    assert_eq!(prefix[3].to_bits(), 1);
    assert_eq!(prefix[4].to_bits(), 0);
    assert_eq!(full[4].to_bits(), 0);

    let kernel = IndicatorKernel::ElderForce { period: 3 };
    let seed = capture_words(kernel.clone(), &[&close[..4], &volume[..4]], 0).unwrap();
    let (tail, end) = resume_batch(kernel.clone(), &[&close, &volume], 0, 4, &seed).unwrap();
    assert_eq!(resume_one(kernel.clone(), &[&close, &volume], 0, 4, &seed).unwrap().0.to_bits(), 0);
    assert_eq!(tail.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), full[4..].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_eq!(end, capture_words(kernel, &[&close, &volume], 0).unwrap());
}

#[test]
fn efi_restores_a_force_wider_than_one_lowered_block() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::IndicatorKernel;

    // Opposite finite endpoints make a force with exponent 2048. The next
    // observation has zero volume so period-one EFI immediately returns zero.
    let close = [0.0, f64::MAX, -f64::MAX, -f64::MAX];
    let volume = [1.0, 0.0, f64::MAX, 0.0];
    let kernel = IndicatorKernel::ElderForce { period: 1 };
    let prior = capture_words(kernel.clone(), &[&close[..3], &volume[..3]], 0).unwrap();
    let full = values(crate::indicators::efi(&col(&close), &col(&volume), 1, prop_options(), &mut budget()).unwrap());
    assert_eq!(full[2], f64::NEG_INFINITY);
    let (tail, end) = resume_batch(kernel.clone(), &[&close, &volume], 0, 3, &prior).unwrap();
    assert_eq!(tail[0].to_bits(), 0);
    assert_eq!(tail[0].to_bits(), full[3].to_bits());
    assert_eq!(end, capture_words(kernel, &[&close, &volume], 0).unwrap());
}

#[test]
fn block_step_rejects_an_unpaired_output_without_advancing() {
    // EMA(3) seeds at the mean 2 of 1, 2, 3. Its weight 2 / (3 + 1) = 1/2
    // moves it halfway to each price of 4: to 3, then 3.5.
    let codec = SmoothingCodec::ema(3);
    let seeded = codec.capture(&[1.0, 2.0, 3.0]).unwrap();
    let mut before = Vec::new();
    seeded.snapshot_into(&mut before);
    for len in [0, 1, 3] {
        let mut live = seeded;
        let mut out = vec![42.0; len];
        let result = codec.advance_block(&mut live, &[4.0, 4.0], &mut out);
        assert!(matches!(result, Err(volas_core::VolasError::Shape(_))), "an output of {len}");
        assert_eq!(out, vec![42.0; len]);
        let mut after = Vec::new();
        live.snapshot_into(&mut after);
        assert_eq!(after, before);
    }
    let mut live = seeded;
    let mut out = [42.0; 2];
    codec.advance_block(&mut live, &[4.0, 4.0], &mut out).unwrap();
    assert_eq!(out, [3.0, 3.5]);
}

#[test]
fn activity_of_another_rule_or_period_is_rejected_without_writing() {
    // EMA(3) seeds at the mean 2 of 1, 2, 3.
    let owner = SmoothingCodec::ema(3);
    let seeded = owner.capture(&[1.0, 2.0, 3.0]).unwrap();
    let mut before = Vec::new();
    seeded.snapshot_into(&mut before);
    // No codec with an invalid period captures or restores an activity, even
    // from a snapshot bound to that period: [activity, tag, period].
    let mut bound = Vec::new();
    owner.snapshot_bound(seeded, &mut bound).unwrap();
    *bound.last_mut().unwrap() = 0.0;
    for invalid in [SmoothingCodec::ema(0), SmoothingCodec::wilder(0)] {
        assert!(invalid.capture(&[1.0, 2.0, 3.0]).is_none());
    }
    assert!(SmoothingCodec::ema(0).restore_bound(&bound).is_none());
    let others = [
        SmoothingCodec::ema(2),
        SmoothingCodec::ema(0),
        SmoothingCodec::wilder(3),
        SmoothingCodec::wilder(0),
        SmoothingCodec::keltner_middle(3),
    ];
    for (i, codec) in others.into_iter().enumerate() {
        let mut live = seeded;
        let result = codec.advance(&mut live, 4.0);
        assert!(matches!(result, Err(volas_core::VolasError::Value(_))), "codec {i}: step");
        let mut after = Vec::new();
        live.snapshot_into(&mut after);
        assert_eq!(after, before, "codec {i}: step");
        for rows in [&[4.0, 4.0][..], &[][..]] {
            let mut live = seeded;
            let mut out = vec![42.0; rows.len()];
            let result = codec.advance_block(&mut live, rows, &mut out);
            assert!(matches!(result, Err(volas_core::VolasError::Value(_))), "codec {i}: block of {}", rows.len());
            assert_eq!(out, vec![42.0; rows.len()], "codec {i}");
            let mut after = Vec::new();
            live.snapshot_into(&mut after);
            assert_eq!(after, before, "codec {i}");
        }
        let mut words = [42.0; SmoothingCodec::BOUND_WORDS];
        let written = codec.write_bound(seeded, &mut words);
        assert!(matches!(written, Err(volas_core::VolasError::Value(_))), "codec {i}: write");
        assert_eq!(words, [42.0; SmoothingCodec::BOUND_WORDS], "codec {i}: write");
        let mut snapshot = vec![42.0];
        let appended = codec.snapshot_bound(seeded, &mut snapshot);
        assert!(matches!(appended, Err(volas_core::VolasError::Value(_))), "codec {i}: snapshot");
        assert_eq!(snapshot, [42.0], "codec {i}: snapshot");
    }
    // The owner advances its own activity: halfway from 2 to 4.
    let mut live = seeded;
    assert_eq!(owner.advance(&mut live, 4.0).unwrap(), 3.0);
}
