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
    let mut words = Vec::new();
    codec.snapshot_bound(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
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
fn a_width_codec_rejects_range_activity_during_a_block_step() {
    let mut live = seeded_range();
    let before = bits(VolatilityCodec::atr(1), live);
    let mut out = [SENTINEL];
    let result = VolatilityCodec::width(1, 1, 1.0).advance_block(&mut live, [&[12.0]; 3], &mut out);
    assert!(matches!(result, Err(VolasError::Value(_))));
    assert_eq!(out, [SENTINEL]);
    assert_eq!(bits(VolatilityCodec::atr(1), live), before);
}

#[test]
fn a_short_keltner_output_rejects_before_the_average_advances() {
    // Seed 1, 2: ATR(1) = |2 - 1| = 1 and EMA(1) = 2. The first tail row
    // would write 3 + 2 * 1 = 5 and then advance the EMA to 4 before
    // reaching the missing second output slot.
    let codec = VolatilityCodec::keltner(1, 1, 2.0, true);
    let seed = [1.0, 2.0];
    let tail = [3.0, 4.0];
    let mut state = codec.capture([seed.as_slice(); 3]).unwrap();
    let before = bits(codec, state);
    let mut out = [SENTINEL];
    let result = codec.advance_block(&mut state, [tail.as_slice(); 3], &mut out);
    assert!(matches!(result, Err(VolasError::Shape(_))));
    assert_eq!(out, [SENTINEL]);
    assert_eq!(bits(codec, state), before);

    let mut full = [SENTINEL; 2];
    codec.advance_block(&mut state, [tail.as_slice(); 3], &mut full).unwrap();
    assert_eq!(full, [5.0, 6.0]);
}

#[test]
fn block_steps_reject_unpaired_columns_and_outputs_without_writing() {
    let rows = [8.0, 16.0];
    let short = [8.0];
    let long = [8.0, 16.0, 32.0];
    for (kind, codec, seeded) in owners() {
        let before = bits(codec, seeded);
        let mut cases: Vec<([&[f64]; 3], usize)> = vec![
            ([&rows[..]; 3], 1),
            ([&rows[..]; 3], 3),
            ([&rows[..]; 3], 0),
        ];
        for slot in 0..3 {
            for odd in [&short[..], &long[..], &[][..]] {
                let mut bars = [&rows[..]; 3];
                bars[slot] = odd;
                cases.push((bars, rows.len()));
                cases.push((bars, odd.len()));
            }
        }
        for (bars, len) in cases {
            let mut state = seeded;
            let mut out = vec![SENTINEL; len];
            let result = codec.advance_block(&mut state, bars, &mut out);
            let shape = bars.map(<[f64]>::len);
            assert!(matches!(result, Err(VolasError::Shape(_))), "{kind}: {shape:?} into {len}");
            assert_eq!(out, vec![SENTINEL; len], "{kind}: {shape:?} into {len}");
            assert_eq!(bits(codec, state), before, "{kind}: {shape:?} into {len}");
        }
    }
}

#[test]
fn an_empty_tail_leaves_its_own_activity_unchanged() {
    for (kind, codec, seeded) in owners() {
        let mut state = seeded;
        codec.advance_block(&mut state, [&[]; 3], &mut []).unwrap();
        assert_eq!(bits(codec, state), bits(codec, seeded), "{kind}");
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

            for rows in [&[8.0, 16.0][..], &[][..]] {
                let mut out = vec![SENTINEL; rows.len()];
                let block = codec.advance_block(&mut state, [rows; 3], &mut out);
                assert!(matches!(block, Err(VolasError::Value(_))), "{kind}: block of {}", rows.len());
                assert_eq!(out, vec![SENTINEL; rows.len()], "{kind}: block of {}", rows.len());
                assert_eq!(bits(owner, state), before, "{kind}: block of {}", rows.len());
            }

            let mut words = vec![SENTINEL; codec.bound_words()];
            let written = codec.write_bound(state, &mut words);
            assert!(matches!(written, Err(VolasError::Value(_))), "{kind}: write");
            assert_eq!(words, vec![SENTINEL; codec.bound_words()], "{kind}: write");

            let mut snapshot = vec![SENTINEL];
            let capacity = snapshot.capacity();
            let appended = codec.snapshot_bound(state, &mut snapshot);
            assert!(matches!(appended, Err(VolasError::Value(_))), "{kind}: snapshot");
            assert_eq!(snapshot, [SENTINEL], "{kind}: snapshot");
            assert_eq!(snapshot.capacity(), capacity, "{kind}: snapshot capacity");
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
    let mut seed_words = Vec::new();
    codec.snapshot_bound(seed, &mut seed_words).unwrap();
    seed = codec.restore_bound(&seed_words).unwrap();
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
    let mut words = Vec::new();
    codec.snapshot_bound(state, &mut words).unwrap();
    words
}

// Codecs of the owner's kind whose rule, period or multiplier differ, and
// codecs whose period is invalid.
fn other_parameters(kind: &str) -> Vec<VolatilityCodec> {
    match kind {
        "range" => vec![VolatilityCodec::natr(1), VolatilityCodec::atr(2), VolatilityCodec::atr(0)],
        "channel" => vec![
            VolatilityCodec::keltner(1, 1, 2.0, false),
            VolatilityCodec::keltner(2, 1, 2.0, true),
            VolatilityCodec::keltner(1, 2, 2.0, true),
            VolatilityCodec::keltner(1, 1, 3.0, true),
            VolatilityCodec::keltner(0, 1, 2.0, true),
            VolatilityCodec::keltner(1, 0, 2.0, true),
            VolatilityCodec::width(1, 1, 2.0),
        ],
        _ => vec![
            VolatilityCodec::supertrend(1, 1.0, true),
            VolatilityCodec::supertrend(2, 1.0, false),
            VolatilityCodec::supertrend(1, 2.0, false),
            VolatilityCodec::supertrend(0, 1.0, false),
        ],
    }
}

fn other_parameters_invalid() -> [VolatilityCodec; 5] {
    [
        VolatilityCodec::atr(0),
        VolatilityCodec::natr(0),
        VolatilityCodec::keltner(0, 1, 2.0, true),
        VolatilityCodec::width(1, 0, 2.0),
        VolatilityCodec::supertrend(0, 1.0, false),
    ]
}

#[test]
fn activity_of_other_parameters_is_rejected_by_every_entry_without_writing() {
    // No codec with an invalid period captures or restores an activity, even
    // from a snapshot bound to that period: [ATR, prior, tag, ATR period, ...].
    let prices = [1.0, 2.0, 4.0];
    for codec in other_parameters_invalid() {
        assert!(codec.capture([&prices[..]; 3]).is_none());
    }
    let mut words = Vec::new();
    VolatilityCodec::atr(1).snapshot_bound(seeded_range(), &mut words).unwrap();
    let period = words.len() - 3;
    words[period] = 0.0;
    assert!(VolatilityCodec::atr(0).restore_bound(&words).is_none());
    for (kind, owner, seeded) in owners() {
        let before = bits(owner, seeded);
        for codec in other_parameters(kind) {
            let mut state = seeded;
            let scalar = codec.advance(&mut state, [8.0; 3]);
            assert!(matches!(scalar, Err(VolasError::Value(_))), "{kind}: scalar step");
            assert_eq!(bits(owner, state), before, "{kind}: scalar step");

            for rows in [&[8.0, 16.0][..], &[][..]] {
                let mut out = vec![SENTINEL; rows.len()];
                let block = codec.advance_block(&mut state, [rows; 3], &mut out);
                assert!(matches!(block, Err(VolasError::Value(_))), "{kind}: block of {}", rows.len());
                assert_eq!(out, vec![SENTINEL; rows.len()], "{kind}: block of {}", rows.len());
                assert_eq!(bits(owner, state), before, "{kind}: block of {}", rows.len());
            }

            let mut words = vec![SENTINEL; codec.bound_words()];
            let written = codec.write_bound(state, &mut words);
            assert!(matches!(written, Err(VolasError::Value(_))), "{kind}: write");
            assert_eq!(words, vec![SENTINEL; codec.bound_words()], "{kind}: write");

            let mut snapshot = vec![SENTINEL];
            let appended = codec.snapshot_bound(state, &mut snapshot);
            assert!(matches!(appended, Err(VolasError::Value(_))), "{kind}: snapshot");
            assert_eq!(snapshot, [SENTINEL], "{kind}: snapshot");
        }
    }
}
