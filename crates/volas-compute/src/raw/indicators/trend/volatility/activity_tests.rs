use crate::raw::indicators::{VolatilityCodec, VolatilityState};
use volas_core::VolasError;

const SENTINEL: f64 = 123.0;

fn seeded_range() -> VolatilityState {
    // A single price move seeds period-one ATR at four.
    let prices = [4.0, 8.0];
    VolatilityCodec::atr(1).capture([&prices; 3]).unwrap()
}

// One codec of each activity kind, each with the activity it captured from
// the bars 1, 2, 4. Period-one recurrences seed after a single price move.
fn owners() -> [(&'static str, VolatilityCodec, VolatilityState); 3] {
    let prices = [1.0, 2.0, 4.0];
    let bars = [&prices[..]; 3];
    let range = VolatilityCodec::atr(1);
    let channel = VolatilityCodec::keltner(1, 1, 2.0, true);
    let trend = VolatilityCodec::supertrend(1, 1.0, false);
    [
        ("range", range, range.capture(bars).unwrap()),
        ("channel", channel, channel.capture(bars).unwrap()),
        ("trend", trend, trend.capture(bars).unwrap()),
    ]
}

// Every codec whose activity kind differs from the given one.
fn strangers(kind: &str) -> Vec<VolatilityCodec> {
    let all = [
        ("range", VolatilityCodec::atr(1)),
        ("range", VolatilityCodec::natr(1)),
        ("channel", VolatilityCodec::keltner(1, 1, 2.0, false)),
        ("channel", VolatilityCodec::width(1, 1, 1.0)),
        ("trend", VolatilityCodec::supertrend(1, 1.0, true)),
    ];
    all.into_iter().filter(|(owner, _)| *owner != kind).map(|(_, codec)| codec).collect()
}

fn bits(codec: VolatilityCodec, state: VolatilityState) -> Vec<u64> {
    codec_words(codec, state).into_iter().map(f64::to_bits).collect()
}

#[test]
fn a_width_codec_rejects_range_activity_during_a_scalar_step() {
    let mut live = seeded_range();
    let before = bits(VolatilityCodec::atr(1), live);
    let result = VolatilityCodec::width(1, 1, 1.0).advance(&mut live, [12.0; 3]);
    assert!(matches!(result, Err(VolasError::Value(_))));
    assert_eq!(bits(VolatilityCodec::atr(1), live), before);
}

#[test]
fn a_short_keltner_checkpoint_leaves_the_average_ready_to_advance() {
    // Seed 1, 2: ATR(1) = |2 - 1| = 1 and EMA(1) = 2. The first tail row
    // would write 3 + 2 * 1 = 5 and then advance the EMA to 4 before
    // reaching the missing second output slot.
    let codec = VolatilityCodec::keltner(1, 1, 2.0, true);
    let seed = [1.0, 2.0];
    let tail = [3.0, 4.0];
    let mut state = codec.capture([seed.as_slice(); 3]).unwrap();
    let before = bits(codec, state);
    let mut out = vec![SENTINEL; codec.bound_words() - 1];
    let result = codec.write_bound(state, &mut out);
    assert!(matches!(result, Err(VolasError::Shape(_))));
    assert_eq!(out, vec![SENTINEL; codec.bound_words() - 1]);
    assert_eq!(bits(codec, state), before);

    let full = tail.map(|price| codec.advance(&mut state, [price; 3]).unwrap());
    assert_eq!(full, [5.0, 6.0]);
}

#[test]
fn unpaired_bar_columns_and_checkpoint_widths_are_rejected() {
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::Column;

    let rows = [8.0, 16.0];
    let short = [8.0];
    let long = [8.0, 16.0, 32.0];
    for (kind, codec, seeded) in owners() {
        let before = bits(codec, seeded);
        let entry = IndicatorCodec::new(IndicatorKernel::Volatility(codec), Default::default()).unwrap();
        let mut budget = volas_core::test_support::ar7_capped_budget_with_quantum(1 << 20, 1);
        for slot in 0..3 {
            for odd in [&short[..], &long[..], &[][..]] {
                let mut bars = [&rows[..]; 3];
                bars[slot] = odd;
                let [high, low, close] = bars.map(|source| Column::f64(source.to_vec()));
                assert!(matches!(entry.column(&[&high, &low, &close], volas_core::PhysicalRow(0), &mut budget), Err(VolasError::Shape(_))), "{kind}: {:?}", bars.map(<[f64]>::len));
                assert_eq!(budget.report().reserved_bytes, 0);
            }
        }
        for len in [0, 1, 3, codec.bound_words() - 1, codec.bound_words() + 1] {
            let mut out = vec![SENTINEL; len];
            assert!(matches!(codec.write_bound(seeded, &mut out), Err(VolasError::Shape(_))), "{kind}: {len}");
            assert_eq!(out, vec![SENTINEL; len]);
            assert_eq!(bits(codec, seeded), before);
        }
    }
}

#[test]
fn an_empty_tail_leaves_its_own_activity_unchanged() {
    for (kind, codec, seeded) in owners() {
        let restored = codec.restore_typed(&codec_words(codec, seeded)).unwrap();
        assert_eq!(bits(codec, restored), bits(codec, seeded), "{kind}");
    }
}

#[test]
fn foreign_activity_is_rejected_by_every_entry_without_writing() {
    for (kind, owner, seeded) in owners() {
        let before = bits(owner, seeded);
        for codec in strangers(kind) {
            let mut state = seeded;
            let scalar = codec.advance(&mut state, [8.0; 3]);
            assert!(matches!(scalar, Err(VolasError::Value(_))), "{kind}: scalar step");
            assert_eq!(bits(owner, state), before, "{kind}: scalar step");

            assert_foreign_checkpoint(owner, codec, kind);
            let mut words = vec![SENTINEL; codec.bound_words()];
            let written = codec.write_bound(state, &mut words);
            assert!(matches!(written, Err(VolasError::Value(_))), "{kind}: write");
            assert_eq!(words, vec![SENTINEL; codec.bound_words()], "{kind}: write");
        }
    }
}

#[test]
fn natr_projects_identically_when_capturing_a_seed_checkpoint() {
    use crate::raw::indicators::test_support::{budget, col, prop_options, values as col_values};
    // The first two true ranges seed Wilder at 6. Two more ranges of 8
    // advance it to 7 and 7.5 before division by their respective closes.
    let close = [4.0, 8.0, 16.0, 8.0, 16.0];
    let bars = [&close[..]; 3];
    let codec = VolatilityCodec::natr(2);
    let cc = col(&close);
    let values = col_values(crate::indicators::natr(&cc, &cc, &cc, 2, prop_options(), &mut budget()).unwrap());
    assert!(values[..2].iter().all(|value| value.is_nan()));
    assert_eq!(values[2..], [37.5, 87.5, 46.875]);

    let mut seed = codec.capture([&close[..3]; 3]).unwrap();
    seed = codec.restore_typed(&codec_words(codec, seed)).unwrap();
    assert_eq!(codec.advance(&mut seed, [8.0; 3]).unwrap(), 87.5);
    let mut before_last = codec.capture([&close[..4]; 3]).unwrap();
    assert_eq!(codec.advance(&mut before_last, [16.0; 3]).unwrap(), 46.875);
    let mut last = codec.capture(bars).unwrap();
    assert_eq!(codec.advance(&mut last, [16.0; 3]).unwrap(), 23.4375);
}

#[test]
fn a_bound_snapshot_of_another_width_is_rejected_before_writing() {
    for (kind, codec, seeded) in owners() {
        let width = codec.bound_words();
        for len in [0, width - 1, width + 1] {
            let mut words = vec![SENTINEL; len];
            assert!(matches!(codec.write_bound(seeded, &mut words), Err(VolasError::Shape(_))), "{kind}: {len}");
            assert_eq!(words, vec![SENTINEL; len], "{kind}: {len}");
        }
        let mut words = vec![SENTINEL; width];
        codec.write_bound(seeded, &mut words).unwrap();
        assert_eq!(words, codec_words(codec, seeded), "{kind}");
    }
}

fn codec_words(codec: VolatilityCodec, state: VolatilityState) -> Vec<f64> {
    let mut words = vec![0.0; codec.bound_words()];
    codec.write_bound(state, &mut words).unwrap();
    words
}

// Codecs of the owner's kind whose rule, period or multiplier differs from the bound state.
fn other_parameters(kind: &str) -> Vec<VolatilityCodec> {
    match kind {
        "range" => vec![VolatilityCodec::natr(1), VolatilityCodec::atr(2)],
        "channel" => vec![
            VolatilityCodec::keltner(1, 1, 2.0, false),
            VolatilityCodec::keltner(2, 1, 2.0, true),
            VolatilityCodec::keltner(1, 2, 2.0, true),
            VolatilityCodec::keltner(1, 1, 3.0, true),
            VolatilityCodec::width(1, 1, 2.0),
        ],
        _ => vec![
            VolatilityCodec::supertrend(1, 1.0, true),
            VolatilityCodec::supertrend(2, 1.0, false),
            VolatilityCodec::supertrend(1, 2.0, false),
        ],
    }
}

fn other_parameters_invalid() -> [VolatilityCodec; 6] {
    [
        VolatilityCodec::atr(0),
        VolatilityCodec::natr(0),
        VolatilityCodec::keltner(0, 1, 2.0, true),
        VolatilityCodec::keltner(1, 0, 2.0, true),
        VolatilityCodec::width(1, 0, 2.0),
        VolatilityCodec::supertrend(0, 1.0, false),
    ]
}

#[test]
fn activity_of_other_parameters_is_rejected_by_every_entry_without_writing() {
    // No codec with an invalid period captures or restores an activity, even
    // from a snapshot bound to that period: [ATR, prior, tag, ATR period, ...].
    use crate::{IndicatorCodec, IndicatorKernel};

    let prices = [1.0, 2.0, 4.0];
    for codec in other_parameters_invalid() {
        assert!(codec.capture([&prices[..]; 3]).is_none());
        let error = IndicatorCodec::new(IndicatorKernel::Volatility(codec), Default::default())
            .err().expect("zero period must be rejected at binding");
        assert!(matches!(error, VolasError::Value(message) if message == "rolling window must be >= 1"));
        for (kind, owner, mut seeded) in owners() {
            let before = bits(owner, seeded);
            assert!(matches!(codec.advance(&mut seeded, [8.0; 3]), Err(VolasError::Value(_))), "{kind}");
            assert_eq!(bits(owner, seeded), before);
            let mut words = vec![SENTINEL; codec.bound_words()];
            assert!(matches!(codec.write_bound(seeded, &mut words), Err(VolasError::Value(_))), "{kind}");
            assert_eq!(words, vec![SENTINEL; codec.bound_words()]);
        }
    }
    let mut words = codec_words(VolatilityCodec::atr(1), seeded_range());
    let period = words.len() - 3;
    words[period] = 0.0;
    assert!(VolatilityCodec::atr(0).restore_typed(&words).is_none());
    for (kind, owner, seeded) in owners() {
        let before = bits(owner, seeded);
        for codec in other_parameters(kind) {
            let mut state = seeded;
            let scalar = codec.advance(&mut state, [8.0; 3]);
            assert!(matches!(scalar, Err(VolasError::Value(_))), "{kind}: scalar step");
            assert_eq!(bits(owner, state), before, "{kind}: scalar step");

            assert_foreign_checkpoint(owner, codec, kind);
            let mut words = vec![SENTINEL; codec.bound_words()];
            let written = codec.write_bound(state, &mut words);
            assert!(matches!(written, Err(VolasError::Value(_))), "{kind}: write");
            assert_eq!(words, vec![SENTINEL; codec.bound_words()], "{kind}: write");
        }
    }
}


fn assert_foreign_checkpoint(owner: VolatilityCodec, stranger: VolatilityCodec, label: &str) {
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::Column;
    let budget = volas_core::test_support::ar7_capped_budget_with_quantum(1 << 20, 1);
    let mut workspace = budget.try_reserve(0, "bound volatility").unwrap();
    let owner = IndicatorCodec::new(IndicatorKernel::Volatility(owner), Default::default()).unwrap();
    let prices = Column::f64(vec![1.0, 2.0, 4.0]);
    let mut state = owner.capture(&[&prices; 3], 0, 0..3, &mut workspace).unwrap();
    let mut before = vec![0.0; state.word_len()];
    owner.write_words(&state, &mut before).unwrap();
    let stranger = IndicatorCodec::new(IndicatorKernel::Volatility(stranger), Default::default())
        .unwrap_or_else(|error| panic!("{label}: valid activity was rejected: {error}"));
    assert!(matches!(stranger.restore(&before, &mut workspace), Err(VolasError::Value(_))), "{label}");
    assert!(matches!(
        stranger.advance_row(&mut state, 3, &[Some(8.0); 3], stranger.clock(), &mut workspace),
        Err(VolasError::Value(_)),
    ), "{label}");
    let mut output = vec![SENTINEL; before.len()];
    let capacity = output.capacity();
    assert!(matches!(stranger.write_words(&state, &mut output), Err(VolasError::Value(_))), "{label}");
    assert_eq!(output, vec![SENTINEL; before.len()]);
    assert_eq!(output.capacity(), capacity);
    assert_eq!(state.cursor().next_row, 3);
    owner.write_words(&state, &mut output).unwrap();
    assert!(output.iter().zip(&before).all(|(a, b)| a.to_bits() == b.to_bits()));
    drop(state);
    drop(workspace);
    volas_core::test_support::assert_ar7_reclaimed(&budget, 0);
}

#[test]
fn zero_period_is_refused_by_hidden_volatility_signal_and_truth_entries() {
    use crate::{IndicatorCodec, IndicatorKernel, IndicatorOptions, indicators};
    use crate::raw::indicators::MaStage;
    use volas_core::Column;

    let prices = Column::f64(vec![1.0, 2.0, 3.0]);
    let options = IndicatorOptions::default();
    let window_error = |error| matches!(error, VolasError::Value(message) if message == "rolling window must be >= 1");
    let mut budget = volas_core::test_support::ar7_tracked_budget();
    for result in [
        indicators::atr(&prices, &prices, &prices, 0, options, &mut budget),
        indicators::natr(&prices, &prices, &prices, 0, options, &mut budget),
        indicators::supertrend(&prices, &prices, &prices, 0, 2.0, true, options, &mut budget),
        indicators::keltner_band(&prices, &prices, &prices, 0, 2, 2.0, true, options, &mut budget),
        indicators::keltner_band(&prices, &prices, &prices, 2, 0, 2.0, true, options, &mut budget),
        indicators::kcw(&prices, &prices, &prices, 0, 2, 2.0, options, &mut budget),
        indicators::kcw(&prices, &prices, &prices, 2, 0, 2.0, options, &mut budget),
        indicators::repeat(&prices, 0, &mut budget),
        indicators::increase(&prices, 0, 1, options, &mut budget),
    ] {
        assert!(window_error(result.unwrap_err()));
    }
    let fast = MaStage::ema(2);
    let slow = MaStage::ema(3);
    for kernel in [
        IndicatorKernel::Volatility(VolatilityCodec::atr(0)),
        IndicatorKernel::Volatility(VolatilityCodec::natr(0)),
        IndicatorKernel::Volatility(VolatilityCodec::supertrend(0, 2.0, true)),
        IndicatorKernel::Volatility(VolatilityCodec::width(0, 2, 2.0)),
        IndicatorKernel::Volatility(VolatilityCodec::keltner(2, 0, 2.0, true)),
        IndicatorKernel::MovingAverageDifference { fast, slow, signal: Some(MaStage::ema(0)), histogram: true },
        IndicatorKernel::Increase { repeat: 0, direction: 1 },
    ] {
        let Err(error) = IndicatorCodec::new(kernel, options) else { panic!("zero-period codec"); };
        assert!(window_error(error));
    }
    let missing_signal = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference { fast, slow, signal: None, histogram: true }, options,
    );
    assert!(matches!(missing_signal, Err(VolasError::Value(message)) if message == "invalid indicator state"));
    let mut activity = seeded_range();
    let before = bits(VolatilityCodec::atr(1), activity);
    assert!(window_error(VolatilityCodec::atr(0).advance(&mut activity, [3.0; 3]).unwrap_err()));
    assert_eq!(bits(VolatilityCodec::atr(1), activity), before);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn atr_warmup_growth_accounts_for_the_old_and_new_price_buffers() {
    use crate::{IndicatorCodec, IndicatorKernel, IndicatorOptions, resume::StepOutcome};

    let codec = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(3)), IndicatorOptions::default()).unwrap();
    let old_and_new = 3 * size_of::<[f64; 3]>() as u64;
    let budget = volas_core::test_support::ar7_capped_budget_with_quantum(old_and_new - 1, 1);
    let mut tight = budget.try_reserve(0, "ATR warmup").unwrap();
    let mut state = codec.start(15, &mut tight).unwrap();
    let bar = [Some(3.0), Some(1.0), Some(2.0)];
    assert_eq!(codec.advance_row(&mut state, 15, &bar, codec.clock(), &mut tight).unwrap(), StepOutcome::Value(None));
    let committed_before = budget.report().reserved_bytes;
    assert_eq!(committed_before, size_of::<[f64; 3]>() as u64);
    let mut before = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut before).unwrap();
    assert!(matches!(codec.advance_row(&mut state, 16, &bar, codec.clock(), &mut tight), Err(VolasError::Memory(_))));
    assert!(budget.report().refusal_count >= 1);
    let mut after = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut after).unwrap();
    assert_eq!(before, after);
    assert_eq!(state.cursor().next_row, 16);
    assert_eq!(budget.report().reserved_bytes, committed_before);

    let exact_budget = volas_core::test_support::ar7_capped_budget_with_quantum(old_and_new, 1);
    let mut exact = exact_budget.try_reserve(0, "ATR warmup").unwrap();
    assert_eq!(codec.advance_row(&mut state, 16, &bar, codec.clock(), &mut exact).unwrap(), StepOutcome::Value(None));
    assert_eq!(state.cursor().next_row, 17);
    drop(state);
    drop(tight);
    drop(exact);
    volas_core::test_support::assert_ar7_reclaimed(&budget, 0);
    volas_core::test_support::assert_ar7_reclaimed(&exact_budget, 0);
}
