//! Decoder-boundary tests for MAVP continuation states
//! (`IndicatorCodec::decode_state_with_mavp_source` / `decode_state`).
//!
//! Covers every MAVP semantic validation and bit-preservation scenario owned by
//! this Rust decoder-boundary suite (moved from the Python pickle tests). Every
//! test first verifies that the untampered `VOLASIS1` record is accepted with
//! its real `MavpSource`, then mutates a single invariant and asserts refusal.

mod support;

use support::{
    assert_invalid_state, encode_record, f64_with_mask, mavp_layout, price_walk, with_budget,
    KAMA_ACTIVITY, MAVP_COUNT_OFFSET, MAVP_HEADER_WORDS, MAVP_LANE_INDEX_WORDS,
    MAVP_OBSERVATION_WORDS, MAVP_RETAINED_COUNT_OFFSET, SMOOTH_STAGE, WINDOW_SUMMARY,
};
use volas_compute::metadata::MaKind;
use volas_compute::resume::{
    IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep, MavpSource,
};
use volas_compute::IndicatorOptions;
use volas_core::{Column, Scalar};

fn mavp_codec(min_period: usize, max_period: usize, matype: usize) -> IndicatorCodec {
    let kind = MaKind::from_matype(matype).expect("valid matype");
    IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period, max_period, matype: kind },
        IndicatorOptions::default(),
    )
    .expect("valid mavp codec")
}

fn capture_mavp_state(
    codec: &IndicatorCodec,
    prices: &Column,
    periods: &Column,
    source: &MavpSource,
    rows: std::ops::Range<usize>,
    ws: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> (Column, volas_compute::IndicatorState) {
    let mut cap = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: IndicatorInput {
                columns: &[prices, periods],
                origin: volas_core::PhysicalRow(source.coverage().start),
            },
            rows: volas_core::PhysicalRow(rows.start)..volas_core::PhysicalRow(rows.end),
            marks: &[],
            initial: None,
        })
        .unwrap()
        .capture(ws)
        .unwrap();
    codec.retain_mavp_prefix(&mut cap.end, source, ws).unwrap();
    (cap.values, cap.end)
}

#[test]
fn mavp_forged_unseeded_boundary_stage_and_zero_or_nan_kernel_is_refused() {
    let n = 160;
    let prices = Column::f64((1..=n).map(|i| i as f64).collect());
    let periods = Column::f64(vec![2.0; n]);
    let keep_from = 120;

    with_budget(Some(4 << 20), |ws| {
        for matype in [1_usize, 3, 4, 6, 7, 8] {
            let codec = mavp_codec(2, 5, matype);
            let source = MavpSource::new(&prices, &periods, 0..n, keep_from).unwrap();
            let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
            let record = encode_record(&codec, &state, ws);
            codec
                .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
                .expect("untampered compacted MAVP record must decode");

            let (obs_count, lane_start) = mavp_layout(&record.words);
            assert!(obs_count > 0, "matype={matype}: expected retained observations for compacted MAVP");
            assert_eq!(
                &record.words[lane_start..lane_start + MAVP_LANE_INDEX_WORDS],
                &[0.0, 0.0],
                "matype={matype}: expected first lane at index 0"
            );
            let stage_start = lane_start + MAVP_LANE_INDEX_WORDS;

            for bad_kernel in [0.0_f64, f64::NAN] {
                let mut forged = record.clone();
                match matype {
                    6 => {
                        let width = WINDOW_SUMMARY + KAMA_ACTIVITY + 2 * 3 + 1;
                        let first = &mut forged.words[stage_start..stage_start + width];
                        assert_eq!(first[0], 3.0);
                        first[0] = 0.0;
                        first[WINDOW_SUMMARY..].fill(bad_kernel);
                    }
                    7 => {
                        let first = &mut forged.words[stage_start..];
                        assert_eq!(first[0], 33.0);
                        first[0] = 0.0;
                        first[1..].fill(bad_kernel);
                    }
                    _ => {
                        let first = &mut forged.words[stage_start..stage_start + SMOOTH_STAGE];
                        assert_eq!(first[0], 1.0);
                        first[0] = 0.0;
                        first[4..].fill(bad_kernel);
                    }
                }
                let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
                assert_invalid_state(
                    res,
                    &format!("mavp boundary unseeded matype={matype} bad_kernel={bad_kernel}"),
                );
            }
        }
    });
}

#[test]
fn mavp_extreme_period_word_is_refused_without_allocation() {
    let n = 60;
    let prices = Column::f64(price_walk(n, 7));
    let periods = Column::f64(vec![3.0; n]);
    let codec = mavp_codec(2, 10, 6);

    // Tight 2 MiB cap guarantees any petabyte allocation would immediately fail with MemoryError.
    with_budget(Some(2 << 20), |ws| {
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let record = encode_record(&codec, &state, ws);
        codec
            .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
            .expect("untampered MAVP record must decode");

        // Word 6..8 holds the minimum period (low, high) inside the 24-word binding payload.
        assert_eq!(&record.words[6..8], &[2.0, 0.0]);

        for extreme in [1e15_f64, 1e300_f64] {
            let mut forged = record.clone();
            forged.words[6] = extreme;
            let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
            assert_invalid_state(res, &format!("mavp extreme period {extreme:e}"));
        }
    });
}

#[test]
fn mavp_out_of_range_fractional_or_nan_period_word_is_refused() {
    let n = 60;
    let prices = Column::f64(price_walk(n, 13));
    let periods = Column::f64(vec![3.0; n]);
    let codec = mavp_codec(2, 10, 6);

    with_budget(Some(4 << 20), |ws| {
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let record = encode_record(&codec, &state, ws);
        codec
            .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
            .expect("untampered MAVP record must decode");
        assert_eq!(&record.words[6..8], &[2.0, 0.0]);

        let invalid_periods = [
            f64::NAN,
            -0.0_f64,
            1.0_f64,
            11.0_f64,
            2.5_f64,
            3.0_f64 + 2.0_f64.powi(-40),
        ];
        for bad_period in invalid_periods {
            let mut forged = record.clone();
            forged.words[6] = bad_period;
            let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
            assert_invalid_state(res, &format!("mavp invalid period {bad_period:?}"));
        }
    });
}

#[test]
fn mavp_duplicate_or_out_of_order_lanes_are_refused() {
    let n = 60;
    let prices = Column::f64(price_walk(n, 19));
    let periods = Column::f64((0..n).map(|i| if i % 2 == 0 { 3.0 } else { 5.0 }).collect());
    let codec = mavp_codec(2, 10, 6);

    with_budget(Some(4 << 20), |ws| {
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let record = encode_record(&codec, &state, ws);
        codec
            .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
            .expect("untampered two-lane MAVP record must decode");

        let (obs_count, lane_start) = mavp_layout(&record.words);
        assert_eq!(obs_count, 0);
        let body = &record.words[lane_start..];

        let mut start = 0_usize;
        let mut stages: Vec<(usize, Vec<f64>)> = Vec::new();
        for period in [3_usize, 5] {
            let reach = period + 1;
            assert_eq!(
                &body[start..start + MAVP_LANE_INDEX_WORDS],
                &[(period - 2) as f64, 0.0]
            );
            assert_eq!(body[start + MAVP_LANE_INDEX_WORDS], reach as f64);
            let width = MAVP_LANE_INDEX_WORDS + WINDOW_SUMMARY + KAMA_ACTIVITY + 2 * reach + 1;
            stages.push((period, body[start..start + width].to_vec()));
            start += width;
        }
        assert_eq!(start, body.len());

        let prefix = &record.words[..lane_start];
        let stage3 = &stages[0].1;
        let stage5 = &stages[1].1;

        for (label, first, second) in [
            ("duplicate (3,3)", stage3, stage3),
            ("out-of-order (5,3)", stage5, stage3),
        ] {
            let mut forged = record.clone();
            forged.words = [prefix, first.as_slice(), second.as_slice()].concat();
            let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
            assert_invalid_state(res, &format!("mavp lanes {label}"));
        }
    });
}

#[test]
fn mavp_truncated_packed_stage_words_are_refused() {
    let n = 28;
    let prices_vec: Vec<f64> = (0..n).map(|r| (r * r + 3) as f64).collect();
    let valid: Vec<bool> = (0..n).map(|r| matches!(r, 0 | 5 | 11 | 16)).collect();
    let prices = f64_with_mask(prices_vec, &valid);
    let periods = Column::f64(vec![2.0; n]);

    with_budget(Some(4 << 20), |ws| {
        for matype in [0_usize, 1] {
            let codec = mavp_codec(2, 4, matype);
            let source = MavpSource::new(&prices, &periods, 0..n, 20).unwrap();
            let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
            let record = encode_record(&codec, &state, ws);

            // Untampered record round-trips bit-for-bit.
            let decoded = codec
                .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
                .expect("untampered mavp decodes");
            let roundtrip = encode_record(&codec, &decoded, ws);
            assert_eq!(roundtrip.word_bits(), record.word_bits());

            // Truncating the final word inside a valid VOLASIS1 envelope must be refused.
            let mut truncated = record.clone();
            truncated.words.pop();
            let res = codec.decode_state_with_mavp_source(&truncated.pack(), Some(&source), ws);
            assert_invalid_state(res, &format!("mavp truncated stage matype={matype}"));
        }
    });
}

#[test]
fn mavp_trima_delayed_slide_window_overclaim_is_refused() {
    let n = 60;
    let walk = price_walk(n + 1, 11);
    let prices = Column::f64(walk[..n].to_vec());
    let periods = Column::f64(vec![5.0; n]);
    let codec = mavp_codec(2, 6, 5);

    with_budget(Some(4 << 20), |ws| {
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let record = encode_record(&codec, &state, ws);

        let (obs_count, lane_start) = mavp_layout(&record.words);
        assert_eq!(obs_count, 0);
        assert_eq!(&record.words[lane_start..lane_start + MAVP_LANE_INDEX_WORDS], &[3.0, 0.0]);
        let stage_start = lane_start + MAVP_LANE_INDEX_WORDS;
        assert_eq!(record.words[stage_start], 5.0);

        let mut forged = record.clone();
        let stage = &mut forged.words[stage_start..];
        stage[2] = 5.0;
        stage[0] = 4.0;
        stage[14..18].copy_from_slice(&[f64::INFINITY, 0.0, 0.0, 4.0]);

        let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
        assert_invalid_state(res, "mavp TRIMA delayed-slide overclaim");

        // Untampered record decodes and steps to the exact fresh value.
        let mut restored = codec
            .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
            .expect("valid TRIMA decodes");
        let full_prices = Column::f64(walk.clone());
        let full_periods = Column::f64(vec![5.0; n + 1]);
        let step = codec
            .step(
                &mut restored,
                IndicatorInput { columns: &[&full_prices, &full_periods], origin: volas_core::PhysicalRow(0) },
                volas_core::PhysicalRow(n),
                ws,
            )
            .expect("step restored TRIMA");

        let full_source = MavpSource::new(&full_prices, &full_periods, 0..n + 1, 0).unwrap();
        let (fresh_values, _) = capture_mavp_state(&codec, &full_prices, &full_periods, &full_source, 0..n + 1, ws);
        let expected = fresh_values.numeric_scalar_at(n).unwrap();
        assert_eq!(step, IndicatorStep::Value(expected));
        assert!(matches!(expected, Scalar::F64(v) if v.is_finite()));
    });
}

#[test]
fn mavp_retained_observation_tail_shorter_than_widest_stage_is_refused() {
    let n = 60;
    let walk = price_walk(n, 23);
    let valid: Vec<bool> = (0..n).map(|i| i < 8).collect();
    let prices = f64_with_mask(walk.clone(), &valid);
    let periods = Column::f64(vec![10.0; n]);
    let codec = mavp_codec(2, 10, 1);

    with_budget(Some(4 << 20), |ws| {
        // Capture across all rows, then seal keep_from=20 so the 8 unseeded observations are retained.
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, mut state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let compacted_source = source.with_keep_from(20).unwrap();
        codec.retain_mavp_prefix(&mut state, &compacted_source, ws).unwrap();

        let record = encode_record(&codec, &state, ws);
        let (obs_count, lane_start) = mavp_layout(&record.words);
        assert_eq!(obs_count, 8, "expected 8 retained observations before EMA(10) seeds");
        assert_eq!(lane_start, record.words.len(), "expected no lanes before seeding");
        // Verify untampered sealed record decodes cleanly with its compacted source.
        codec
            .decode_state_with_mavp_source(&record.pack(), Some(&compacted_source), ws)
            .expect("valid 8-observation sealed record decodes");

        // Drop 2 observations and claim only 6 retained observations (< 8 covered).
        let mut short = record.clone();
        let drop_words = 2 * MAVP_OBSERVATION_WORDS;
        let mut words = Vec::with_capacity(record.words.len() - drop_words);
        words.extend_from_slice(&record.words[..MAVP_HEADER_WORDS]);
        words.extend_from_slice(&record.words[MAVP_HEADER_WORDS + drop_words..]);
        words[MAVP_RETAINED_COUNT_OFFSET] = 6.0;
        short.words = words;

        let res = codec.decode_state_with_mavp_source(&short.pack(), Some(&compacted_source), ws);
        assert_invalid_state(res, "mavp retained observation tail shorter than widest stage (6 < 8)");
    });
}

#[test]
fn mavp_invalid_complete_count_is_refused() {
    let n = 8;
    let prices = Column::f64(price_walk(n, 29));
    let periods = Column::f64(vec![10.0; n]);
    let codec = mavp_codec(2, 10, 1);

    with_budget(Some(4 << 20), |ws| {
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let record = encode_record(&codec, &state, ws);
        codec
            .decode_state_with_mavp_source(&record.pack(), Some(&source), ws)
            .expect("untampered warming MAVP record must decode");

        let (obs_count, lane_start) = mavp_layout(&record.words);
        assert_eq!(obs_count, 0);
        assert_eq!(lane_start, record.words.len());
        assert_eq!(&record.words[MAVP_COUNT_OFFSET..MAVP_COUNT_OFFSET + 2], &[8.0, 0.0]);

        for bad_count in [f64::NAN, -1.0_f64, 2.5_f64] {
            let mut forged = record.clone();
            forged.words[MAVP_COUNT_OFFSET] = bad_count;
            let res = codec.decode_state_with_mavp_source(&forged.pack(), Some(&source), ws);
            assert_invalid_state(res, &format!("mavp invalid complete count {bad_count:?}"));
        }
    });
}

#[test]
fn mavp_warmup_ieee_observations_preserve_bits_and_refuse_out_of_span_coordinate() {
    let n = 12;
    let walk = price_walk(n, 31);
    let valid: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect(); // 4 valid rows: 0, 3, 6, 9
    let prices = f64_with_mask(walk, &valid);
    let periods = Column::f64(vec![5.0; n]);
    let codec = mavp_codec(2, 10, 1);

    with_budget(Some(4 << 20), |ws| {
        // Seal the prefix before period-5 or period-10 seeds (keep_from = 12 -> 4 retained rows).
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, mut state) = capture_mavp_state(&codec, &prices, &periods, &source, 0..n, ws);
        let compacted_source = source.with_keep_from(n).unwrap();
        codec.retain_mavp_prefix(&mut state, &compacted_source, ws).unwrap();

        let record = encode_record(&codec, &state, ws);
        let (obs_count, lane_start) = mavp_layout(&record.words);
        assert_eq!(obs_count, 4, "expected 4 warm-up observations");
        assert_eq!(lane_start, record.words.len(), "expected no lanes before seeding");

        // Positive: IEEE non-finite values in warm-up observations survive round-trip bit-for-bit.
        for ieee_word in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut with_ieee = record.clone();
            with_ieee.words[MAVP_HEADER_WORDS + 2] = ieee_word;
            let decoded = codec
                .decode_state_with_mavp_source(&with_ieee.pack(), Some(&compacted_source), ws)
                .expect("IEEE warm-up observation must be admitted");
            let roundtrip = encode_record(&codec, &decoded, ws);
            assert_eq!(
                roundtrip.word_bits(),
                with_ieee.word_bits(),
                "IEEE warm-up observation bits must round-trip exactly for {ieee_word:?}"
            );
        }

        // Negative: observation coordinate at or past covered.end (12) must be refused.
        let mut out_of_span = record.clone();
        out_of_span.words[MAVP_HEADER_WORDS] = n as f64;
        out_of_span.words[MAVP_HEADER_WORDS + 1] = 0.0;
        let res_with_source = codec.decode_state_with_mavp_source(
            &out_of_span.pack(),
            Some(&compacted_source),
            ws,
        );
        assert_invalid_state(
            res_with_source,
            "mavp warm-up out-of-span coordinate (decode_state_with_mavp_source)",
        );
    });
}

#[test]
fn mavp_malformed_selected_stage_decoders_are_refused() {
    let n = 30;
    let prices = Column::f64((1..=n).map(|i| i as f64).collect());
    let periods = Column::f64(vec![3.0; n]);

    with_budget(Some(4 << 20), |ws| {
        // 1. mavp:2,5,0 — invalid window length (-1.0) in selected finite stage.
        let finite_codec = mavp_codec(2, 5, 0);
        let source = MavpSource::new(&prices, &periods, 0..n, 0).unwrap();
        let (_, state) = capture_mavp_state(&finite_codec, &prices, &periods, &source, 0..n, ws);
        let mut finite_rec = encode_record(&finite_codec, &state, ws);
        finite_codec
            .decode_state_with_mavp_source(&finite_rec.pack(), Some(&source), ws)
            .expect("untampered mavp:2,5,0 decodes");
        let (_, lane_start) = mavp_layout(&finite_rec.words);
        assert_eq!(&finite_rec.words[lane_start..lane_start + MAVP_LANE_INDEX_WORDS], &[1.0, 0.0]);
        finite_rec.words[lane_start + MAVP_LANE_INDEX_WORDS] = -1.0;
        assert_invalid_state(
            finite_codec.decode_state_with_mavp_source(&finite_rec.pack(), Some(&source), ws),
            "mavp:2,5,0 invalid window length",
        );

        // 2. mavp:2,5,1 — switch to warm-up activity (slot 0 = 0.0) with invalid count (slot 4 = 99.0).
        let rec_codec = mavp_codec(2, 5, 1);
        let (_, state) = capture_mavp_state(&rec_codec, &prices, &periods, &source, 0..n, ws);
        let mut rec = encode_record(&rec_codec, &state, ws);
        rec_codec
            .decode_state_with_mavp_source(&rec.pack(), Some(&source), ws)
            .expect("untampered mavp:2,5,1 decodes");
        let (_, lane_start) = mavp_layout(&rec.words);
        assert_eq!(&rec.words[lane_start..lane_start + MAVP_LANE_INDEX_WORDS], &[1.0, 0.0]);
        let stage_start = lane_start + MAVP_LANE_INDEX_WORDS;
        rec.words[stage_start] = 0.0;
        rec.words[stage_start + 4] = 99.0;
        assert_invalid_state(
            rec_codec.decode_state_with_mavp_source(&rec.pack(), Some(&source), ws),
            "mavp:2,5,1 invalid warm-up count",
        );
    });
}
