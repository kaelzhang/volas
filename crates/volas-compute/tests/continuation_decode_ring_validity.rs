//! Decoder-boundary tests for ring packed validity-word corruption and bit-exact
//! round-tripping (`IndicatorCodec::decode_state`, `inspect_words`, `restore`).
//!
//! Covers the ring validity-word scenarios from `test_na_model_export.py:678-693`
//! (original `test_pickle_ring_words_are_bit_exact_in_strided_and_swapped_arrays`):
//! - refusing a set validity bit for an NA slot (`words[-2] += 1 << 10`),
//! - refusing a set unused trailing bit past the last slot in a 40-slot ring
//!   (`words[-1] += 1 << 8`),
//! - refusing non-zero payload in an NA slot, cleared valid bits, and malformed
//!   `u32` validity words,
//! - verifying bit-exact round-trip (including custom NaN payload `0x7FF800000000ABCD`)
//!   and bit-exact continuation stepping,
//! - exercising strided, byte-swapped word layouts through `inspect_words` and
//!   `restore`.

mod support;

use support::{assert_invalid_state, capture_record, encode_record, f64_with_mask, with_budget};
use volas_compute::metadata::MaStage;
use volas_compute::resume::{IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, Scalar};

const PERIOD: usize = 40;
const PREFIX_LEN: usize = 56;
const SUFFIX_LEN: usize = 46;
const TOTAL_LEN: usize = PREFIX_LEN + SUFFIX_LEN;
const NAN_INDEX: usize = 45;
const NAN_BITS: u64 = 0x7FF8_0000_0000_ABCD;
const NA_INDEX: usize = 26;

fn ma40_codec() -> IndicatorCodec {
    // `window_basis="rows"` in Python corresponds to `Clock::Positions`.
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(PERIOD, 0).expect("valid ma:40 stage")),
        options,
    )
    .expect("valid ma:40 codec")
}

fn build_close_column(len: usize) -> Column {
    let mut values: Vec<f64> = (1..=len).map(|i| i as f64).collect();
    if NAN_INDEX < len {
        values[NAN_INDEX] = f64::from_bits(NAN_BITS);
    }
    let mut valid = vec![true; len];
    if NA_INDEX < len {
        valid[NA_INDEX] = false;
    }
    f64_with_mask(values, &valid)
}

fn assert_scalar_bits_eq(actual: Scalar, expected: Scalar, context: &str) {
    match (actual, expected) {
        (Scalar::F64(a), Scalar::F64(b)) => {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{context}: expected f64 bits 0x{:016X}, got 0x{:016X}",
                b.to_bits(),
                a.to_bits(),
            );
        }
        (a, b) => assert_eq!(a, b, "{context}"),
    }
}

fn column_scalar_at(col: &Column, row: usize) -> Scalar {
    if col.is_valid(row) {
        Scalar::F64(col.get_f64(row))
    } else {
        Scalar::NA(DType::F64)
    }
}

#[test]
fn ring_packed_validity_word_corruption_is_refused() {
    let codec = ma40_codec();
    let close = build_close_column(PREFIX_LEN);

    // Forming endpoint (0..56): NA row 26 sits at ring slot 10 (26 - 16).
    // Closed endpoint (0..55): NA row 26 sits at ring slot 11 (26 - 15).
    let endpoints: [(&str, usize, u32, [f64; 2]); 2] = [
        ("forming 0..56", PREFIX_LEN, 10, [f64::from(0xFFFF_FBFF_u32), f64::from(0xFF_u32)]),
        ("closed 0..55", PREFIX_LEN - 1, 11, [f64::from(0xFFFF_F7FF_u32), f64::from(0xFF_u32)]),
    ];

    with_budget(None, |ws| {
        for (label, end_row, na_slot, expected_validity) in endpoints {
            let base = capture_record(&codec, &[&close], 0, 0..end_row, ws);
            let len = base.words.len();
            assert_eq!(
                &base.words[len - 2..],
                &expected_validity,
                "{label}: unexpected packed validity words for 40-slot ring",
            );
            assert!(
                base.word_bits().contains(&NAN_BITS),
                "{label}: custom NaN payload 0x{NAN_BITS:016X} missing from captured ring words",
            );

            // Payload words sit immediately before the 2 packed validity words.
            let payload_start = len - 2 - PERIOD;
            let na_payload_idx = payload_start + na_slot as usize;
            assert_eq!(
                base.words[na_payload_idx].to_bits(),
                0,
                "{label}: NA slot payload must be canonical +0.0 bits",
            );

            let cases: [(&str, usize, f64); 14] = [
                (
                    "set NA slot validity bit",
                    len - 2,
                    base.words[len - 2] + f64::from(1_u32 << na_slot),
                ),
                (
                    "set first unused trailing bit (1 << 8)",
                    len - 1,
                    base.words[len - 1] + f64::from(1_u32 << 8),
                ),
                (
                    "set highest unused trailing bit (1 << 31)",
                    len - 1,
                    base.words[len - 1] + f64::from(1_u32 << 31),
                ),
                (
                    "clear valid slot 0 bit",
                    len - 2,
                    base.words[len - 2] - f64::from(1_u32 << 0),
                ),
                ("non-zero finite payload in NA slot", na_payload_idx, 1.0),
                ("negative-zero payload in NA slot", na_payload_idx, -0.0),
                ("NaN in first validity word", len - 2, f64::NAN),
                ("infinity in first validity word", len - 2, f64::INFINITY),
                ("negative value in first validity word", len - 2, -1.0),
                ("fractional value in first validity word", len - 2, 1.5),
                ("overflow u32 in first validity word", len - 2, (1_u64 << 32) as f64),
                ("NaN in trailing validity word", len - 1, f64::NAN),
                ("negative value in trailing validity word", len - 1, -1.0),
                ("overflow u32 in trailing validity word", len - 1, (1_u64 << 32) as f64),
            ];

            for (case_name, idx, mutated_word) in cases {
                let mut tampered = base.clone();
                tampered.words[idx] = mutated_word;
                let res = codec.decode_state(&tampered.pack(), ws);
                assert_invalid_state(res, &format!("{label} / {case_name}"));
            }
        }
    });
}

#[test]
fn ring_validity_words_and_nan_payload_round_trip_bit_exactly_and_continue() {
    let codec = ma40_codec();
    let full_close = build_close_column(TOTAL_LEN);
    let prefix_close = build_close_column(PREFIX_LEN);
    let mut reference_budget = MemoryBudget::tracked();
    let reference = codec
        .column(&[&full_close], volas_core::PhysicalRow(0), &mut reference_budget)
        .expect("reference full ma:40 column");

    with_budget(None, |ws| {
        for end_row in [PREFIX_LEN, PREFIX_LEN - 1] {
            let captured = capture_record(&codec, &[&prefix_close], 0, 0..end_row, ws);
            let encoded = captured.pack();

            let mut decoded = codec
                .decode_state(&encoded, ws)
                .expect("valid ring record must decode");
            let reencoded = encode_record(&codec, &decoded, ws);
            assert_eq!(
                reencoded.pack(),
                encoded,
                "end_row={end_row}: re-encoded VOLASIS1 bytes must be bit-identical",
            );
            assert_eq!(
                reencoded.word_bits(),
                captured.word_bits(),
                "end_row={end_row}: re-encoded word bits must match",
            );
            assert!(
                reencoded.word_bits().contains(&NAN_BITS),
                "end_row={end_row}: custom NaN payload lost across decode/encode round-trip",
            );

            let input = IndicatorInput { columns: &[&full_close], origin: volas_core::PhysicalRow(0) };
            for row in end_row..TOTAL_LEN {
                let step = codec
                    .step(&mut decoded, input, volas_core::PhysicalRow(row), ws)
                    .expect("step after ring decode");
                match step {
                    IndicatorStep::Value(actual) => {
                        let expected = column_scalar_at(&reference, row);
                        assert_scalar_bits_eq(
                            actual,
                            expected,
                            &format!("end_row={end_row}, row={row}"),
                        );
                    }
                    IndicatorStep::ReplayRequired => {
                        panic!("end_row={end_row}, row={row}: unexpected ReplayRequired");
                    }
                }
            }

            let last_val = reference.get_f64(TOTAL_LEN - 1);
            assert!(
                last_val.is_finite(),
                "final ma:40 value after NaN ages out of 40-row window must be finite, got {last_val}",
            );
        }
    });
}

#[test]
fn ring_words_in_strided_and_swapped_layouts_validate_and_round_trip_bit_exactly() {
    let codec = ma40_codec();
    let close = build_close_column(PREFIX_LEN);
    let sentinel = 0xDEAD_BEEF_CAFE_BABE_u64.to_be_bytes();

    let endpoints: [(&str, usize, u32); 2] = [
        ("forming 0..56", PREFIX_LEN, 10),
        ("closed 0..55", PREFIX_LEN - 1, 11),
    ];

    with_budget(None, |ws| {
        for (label, end_row, na_slot) in endpoints {
            let captured = capture_record(&codec, &[&close], 0, 0..end_row, ws);
            let n_words = captured.words.len();

            // Build a stride-2 byte-swapped (big-endian) backing buffer mirroring
            // `backing = np.empty(words.size * 2, dtype=words.dtype.newbyteorder("S")); strided = backing[::2]`.
            let mut backing = vec![sentinel; n_words * 2];
            for (i, &word) in captured.words.iter().enumerate() {
                backing[i * 2] = word.to_bits().to_be_bytes();
            }

            fn read_strided_swapped(buf: &[[u8; 8]]) -> impl Fn(usize) -> f64 + '_ {
                move |i: usize| f64::from_bits(u64::from_be_bytes(buf[i * 2]))
            }

            let cursor = codec
                .inspect_words(n_words, read_strided_swapped(&backing))
                .expect("uncorrupted strided/swapped ring words must validate");
            assert_eq!(cursor.history_start, 0, "{label}: unexpected history_start");
            assert_eq!(cursor.next_row, end_row, "{label}: unexpected next_row");

            // Corrupt the last two packed validity words in place in the strided/swapped buffer.
            for (desc, word_idx, delta_bit) in [
                ("NA slot bit", n_words - 2, 1_u32 << na_slot),
                ("unused trailing bit", n_words - 1, 1_u32 << 8),
            ] {
                let saved = backing[word_idx * 2];
                let original = f64::from_bits(u64::from_be_bytes(saved));
                let corrupted = original + f64::from(delta_bit);
                backing[word_idx * 2] = corrupted.to_bits().to_be_bytes();

                let inspect_res = codec.inspect_words(n_words, read_strided_swapped(&backing));
                assert_invalid_state(inspect_res, &format!("{label} / strided-swapped {desc}"));

                let materialized: Vec<f64> =
                    (0..n_words).map(read_strided_swapped(&backing)).collect();
                let restore_res = codec.restore(&materialized, ws);
                assert_invalid_state(restore_res, &format!("{label} / restore {desc}"));

                backing[word_idx * 2] = saved;
            }

            // Uncorrupted strided/swapped words must restore and re-encode bit-identically.
            let materialized: Vec<f64> =
                (0..n_words).map(read_strided_swapped(&backing)).collect();
            let restored = codec
                .restore(&materialized, ws)
                .expect("uncorrupted strided/swapped words must restore");
            let reencoded = encode_record(&codec, &restored, ws);
            assert_eq!(
                reencoded.pack(),
                captured.pack(),
                "{label}: strided/swapped restore must round-trip bit-identically",
            );
            assert!(
                reencoded.word_bits().contains(&NAN_BITS),
                "{label}: custom NaN payload lost through strided/swapped restore",
            );
        }
    });
}
