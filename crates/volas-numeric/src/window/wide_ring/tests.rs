use super::{COMPACT_TERMS, SlidingWideSum, Wide, WideWindowError, codec::checked_len};

fn snapshot(ring: &SlidingWideSum) -> Vec<f64> {
    let len = checked_len(ring.len(), ring.expansion_count(), ring.sparse.is_active()).unwrap();
    let mut words = vec![0.0; len];
    ring.encode_into(&mut words).unwrap();
    words
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn exact_frames_preserve_fifo_position_and_ieee_bits() {
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap()).unwrap();
    let empty = snapshot(&ring);
    assert!(SlidingWideSum::decode(3, &empty, usize::MAX).unwrap().is_empty());

    let nan = f64::from_bits(0xfff8_0000_0000_0007);
    let tiny = Wide::new(1.5, -1074);
    ring.try_push(Wide::of(f64::MAX)).unwrap();
    ring.try_push(Wide::of(nan)).unwrap();
    ring.try_push(tiny).unwrap();
    ring.try_push(Wide::of(-0.0)).unwrap();

    let frame = snapshot(&ring);
    assert_eq!(frame[2], 1.0);
    assert_eq!(frame[12].to_bits(), nan.to_bits());
    assert_eq!(frame[15..18], tiny.state_words());
    let mut opened = SlidingWideSum::decode(3, &frame, usize::MAX).unwrap();
    assert_eq!(bits(&frame), bits(&snapshot(&opened)));
    assert!(opened.mean().is_nan());
    for value in [Wide::of(-0.0), Wide::of(0.0), Wide::of(f64::INFINITY)] {
        ring.try_push(value).unwrap();
        opened.try_push(value).unwrap();
        assert_eq!(bits(&snapshot(&ring)), bits(&snapshot(&opened)));
        assert_eq!(ring.mean().value().to_bits(), opened.mean().value().to_bits());
    }
}

#[test]
fn malformed_compact_frames_are_refused_before_advance() {
    let mut ring = SlidingWideSum::try_new(1, SlidingWideSum::compact_storage(1).unwrap()).unwrap();
    ring.try_push(Wide::of(2.0)).unwrap();
    let frame = snapshot(&ring);
    for (index, forged) in [
        (0, 2.0), (1, 2.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0), (6, 1.0),
        (7, 65.0), (8, 0.5), (9, 0.5), (10, -1.0), (11, -0.0),
        (12, 1.5), (13, 0.5), (14, 2.0_f64.powi(32)),
    ] {
        let mut invalid = frame.clone();
        invalid[index] = forged;
        assert!(matches!(SlidingWideSum::decode(1, &invalid, usize::MAX), Err(WideWindowError::Invalid)), "{index}");
    }
    for len in [0, 8, frame.len() - 1] {
        assert!(SlidingWideSum::decode(1, &frame[..len], usize::MAX).is_err());
    }
    let mut trailing = frame.clone();
    trailing.push(0.0);
    assert!(SlidingWideSum::decode(1, &trailing, usize::MAX).is_err());
    assert!(SlidingWideSum::decode(usize::MAX, &frame, usize::MAX).is_err());
    let mut untouched = [7.0];
    assert!(ring.encode_into(&mut untouched).is_err());
    assert_eq!(untouched, [7.0]);
}

#[test]
fn reservation_failure_leaves_the_live_frame_identical() {
    let compact = SlidingWideSum::compact_storage(2).unwrap();
    assert!(matches!(SlidingWideSum::try_new(2, compact - 1), Err(WideWindowError::Memory)));
    let mut ring = SlidingWideSum::try_new(2, compact).unwrap();
    ring.try_push(Wide::of(3.0)).unwrap();
    let initial = snapshot(&ring);
    assert_eq!(ring.try_push(Wide::new(1.0, 100_000)), Err(WideWindowError::Memory));
    assert_eq!(bits(&snapshot(&ring)), bits(&initial));
    assert_eq!(ring.try_push(Wide::new(1.0, i64::MAX)), Err(WideWindowError::Invalid));
    assert_eq!(bits(&snapshot(&ring)), bits(&initial));
    ring.try_push(Wide::of(5.0)).unwrap();
    assert_eq!(ring.mean().value(), 4.0);
}

#[test]
fn sparse_borrow_cancellation_preserves_exact_magnitude() {
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap()).unwrap();
    let big = Wide::new(1.0, i64::MAX - 4096);
    let tiny = Wide::new(1.5, i64::MIN + 4097);
    ring.try_push(tiny).unwrap();
    ring.try_push(-big).unwrap();
    let first = snapshot(&ring);
    ring.try_push(big).unwrap();
    assert_eq!(ring.total(), tiny);
    assert_eq!(ring.mean(), Wide::new(1.0, i64::MIN + 4096));
    let restored = SlidingWideSum::decode(3, &first, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&restored)), bits(&first));
    assert_eq!(restored.total(), -big);
    assert!(first.len() <= SlidingWideSum::max_words(3, false).unwrap());
}

#[test]
fn sparse_rounding_resolves_an_even_midpoint_and_a_bit_below_it() {
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap()).unwrap();
    let initial = Wide::new(1.0, 2000);
    let half_ulp = Wide::new(1.0, 1947);
    ring.try_push(initial).unwrap();
    ring.try_push(half_ulp).unwrap();
    assert_eq!(ring.total(), initial);
    ring.try_push(Wide::new(1.0, -4000)).unwrap();
    assert_eq!(ring.total(), Wide::new(1.0_f64.next_up(), 2000));
    let frame = snapshot(&ring);
    let restored = SlidingWideSum::decode(3, &frame, usize::MAX).unwrap();
    assert_eq!(restored.total(), ring.total());
    for field in 0..6 {
        let mut forged = frame.clone();
        forged[18 + field] += 1.0;
        assert!(SlidingWideSum::decode(3, &forged, usize::MAX).is_err(), "{field}");
    }
}

#[test]
fn compact_mean_keeps_a_low_bit_beyond_its_two_readout_words() {
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap()).unwrap();
    ring.try_push(Wide::of(3.0)).unwrap();
    ring.try_push(Wide::of(3.0 * 2.0_f64.powi(-53))).unwrap();
    ring.try_push(Wide::of(2.0_f64.powi(-160))).unwrap();
    // The third term breaks the midpoint between 1 and its next float.
    assert_eq!(ring.mean(), Wide::of(1.0_f64.next_up()));
}

#[test]
fn reset_clears_state_and_reuses_storage() {
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::max_storage(2).unwrap()).unwrap();
    let large = Wide::new(1.0, 4000);
    ring.try_push(large).unwrap();
    ring.try_push(-large).unwrap();
    ring.try_push(Wide::of(-0.0)).unwrap();
    ring.reset();
    assert!(ring.is_empty());
    assert_eq!(ring.total().value().to_bits(), 0);
    ring.try_push(Wide::of(4.0)).unwrap();
    assert_eq!(ring.total().value(), 4.0);
}

#[test]
fn compact_and_sparse_means_agree_after_the_wide_term_leaves() {
    let mut compact = SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap()).unwrap();
    let mut sparse = SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap()).unwrap();
    sparse.try_push(Wide::new(1.0, 4000)).unwrap();
    for term in [3.0, 3.0 * 2.0_f64.powi(-53), 2.0_f64.powi(-160)] {
        compact.try_push(Wide::of(term)).unwrap();
        sparse.try_push(Wide::of(term)).unwrap();
    }
    assert_eq!(compact.mean(), sparse.mean());
    let saved = snapshot(&sparse);
    let mut restored = SlidingWideSum::decode(3, &saved, usize::MAX).unwrap();
    let (_, work) = crate::exact::work::measure_work(4096, || {
        restored.try_push(Wide::new(-1.0, 4000)).unwrap();
        restored.mean()
    });
    assert!(work > 1);
}

#[test]
fn restored_advance_touches_one_fifo_slot_per_update_at_every_window_width() {
    use crate::exact::work::measure_work;
    for window in [1, 16, 125, 500, 2000, 8000] {
        let mut ring = SlidingWideSum::try_new(window, SlidingWideSum::compact_storage(window).unwrap()).unwrap();
        for _ in 0..window {
            ring.try_push(Wide::of(1.0)).unwrap();
        }
        let mut ring = SlidingWideSum::decode(window, &snapshot(&ring), usize::MAX).unwrap();
        for rows in [20_000, 40_000] {
            let (_, visits) = measure_work(rows, || {
                for i in 0..rows {
                    ring.try_push(Wide::of(if i % 2 == 0 { 3.0 } else { -1.0 })).unwrap();
                }
            });
            assert_eq!(visits, rows, "{window}");
            println!("compact window={window} rows={rows} work={visits}");
        }
    }
}

#[test]
fn sparse_restoration_keeps_node_records_and_advance_work_bounded() {
    use super::sparse::{node_limit, record_limit};
    use crate::exact::work::measure_work;

    let high = Wide::new(1.0, 1_i64 << 61);
    let low = Wide::new(1.0, -(1_i64 << 61));
    for window in [2, 16, 125, 500, 2000, 8000] {
        let mut ring = SlidingWideSum::try_new(window, SlidingWideSum::max_storage(window).unwrap()).unwrap();
        for i in 0..window {
            ring.try_push(if i % 2 == 0 { high } else { -low }).unwrap();
        }
        let saved = snapshot(&ring);
        assert!(saved.len() <= SlidingWideSum::max_words(window, false).unwrap());
        assert!(saved[7] as usize <= record_limit(window).unwrap());
        drop(ring);
        let mut restored = SlidingWideSum::decode(window, &saved, usize::MAX).unwrap();
        let (_, work) = measure_work(128 * 4096, || {
            for i in 0..128 {
                restored.try_push(if i % 2 == 0 { -high } else { low }).unwrap();
                restored.mean();
            }
        });
        let (live, reserved) = restored.sparse.node_usage();
        assert!(live <= reserved && reserved <= node_limit(window).unwrap());
        println!("sparse window={window} rows=128 work={work} words={} nodes={live}/{reserved}", saved.len());
    }
}

#[test]
fn compact_frame_keeps_disjoint_binary_terms_at_both_exponent_limits() {
    let mut ring = SlidingWideSum::try_new(50, SlidingWideSum::compact_storage(50).unwrap()).unwrap();
    // Each term has one bit and is 53 places from the next. The last
    // term has its top bit at 1197, still in the compact input domain.
    for power in (-1400..=1200).step_by(53) {
        ring.try_push(Wide::new(1.0, power)).unwrap();
    }
    assert_eq!(ring.finite_expansion().unwrap().len(), 50);
    let words = snapshot(&ring);
    assert_eq!(words.len(), 309);
    assert_eq!(SlidingWideSum::max_words(50, true), Some(351));
    let restored = SlidingWideSum::decode(50, &words, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&restored)), bits(&words));
}

#[test]
fn compact_admission_rejects_an_out_of_domain_term_and_overlapping_partials() {
    let mut ring = SlidingWideSum::try_new(2, SlidingWideSum::compact_storage(2).unwrap()).unwrap();
    ring.try_push(Wide::of(1.0)).unwrap();
    ring.try_push(Wide::of(2.0_f64.powi(-53))).unwrap();
    let frame = snapshot(&ring);
    let mut wide_queue = frame.clone();
    wide_queue[10] = 4000.0;
    assert!(SlidingWideSum::decode(2, &wide_queue, usize::MAX).is_err());
    let mut overlap = frame;
    // The second partial claims a low bit already used by the first.
    overlap[18..21].copy_from_slice(&Wide::new(1.5, -52).state_words());
    assert!(SlidingWideSum::decode(2, &overlap, usize::MAX).is_err());
}

#[test]
fn a_full_compact_expansion_compacts_before_adding_one_more_term() {
    let terms: Vec<Wide> = (0..COMPACT_TERMS)
        .map(|i| Wide::new(1.0, -1399 + 40 * i as i64))
        .collect();
    let window = terms.len() + 1;
    let mut ring = SlidingWideSum::try_new(window, SlidingWideSum::compact_storage(window).unwrap()).unwrap();
    for &term in &terms {
        ring.try_push(term).unwrap();
    }
    // This exact disjoint expansion occupies all available records on the wire.
    ring.sum.clear();
    ring.sum.extend_from_slice(&terms);
    let frame = snapshot(&ring);
    let mut restored = SlidingWideSum::decode(window, &frame, usize::MAX).unwrap();
    restored.try_push(Wide::of(0.5)).unwrap();
    assert!(restored.finite_expansion().unwrap().len() <= COMPACT_TERMS);
    let len = crate::wide::compress_words(&mut ring.sum);
    ring.sum.truncate(len);
    ring.try_push(Wide::of(0.5)).unwrap();
    assert_eq!(restored.total(), ring.total());
}

#[test]
fn a_native_compact_expansion_round_trips_at_an_even_midpoint() {
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap()).unwrap();
    // The low bit moves 1 + half an ulp across the rounding boundary.
    ring.try_push(Wide::of(1.0)).unwrap();
    ring.try_push(Wide::of(2.0_f64.powi(-53))).unwrap();
    ring.try_push(Wide::of(f64::from_bits(1))).unwrap();
    let frame = snapshot(&ring);
    let opened = SlidingWideSum::decode(3, &frame, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&opened)), bits(&frame));
    assert_eq!(opened.total(), Wide::of(1.0_f64.next_up()));
}

#[test]
fn a_sparse_reservation_failure_during_promotion_leaves_compact_state_retryable() {
    use super::sparse::{SparseSum, UPDATE_NODES, node_limit};

    let compact = SlidingWideSum::compact_storage(2).unwrap();
    let per_node = SparseSum::max_bytes(2).unwrap() / node_limit(2).unwrap();
    let capacity = compact + UPDATE_NODES * per_node;
    let mut ring = SlidingWideSum::try_new(2, capacity).unwrap();
    assert_eq!(ring.storage_bytes(), capacity);
    ring.try_push(Wide::of(3.0)).unwrap();
    let before = bits(&snapshot(&ring));
    assert!(matches!(ring.try_push(Wide::new(1.0, 4000)), Err(WideWindowError::Memory)));
    assert_eq!(bits(&snapshot(&ring)), before);
    ring.try_push(Wide::of(5.0)).unwrap();
    assert_eq!(ring.total(), Wide::of(8.0));
}

#[test]
fn sparse_advance_matches_an_integer_oracle_across_binades_and_carries() {
    use crate::exact::work::measure_work;
    use crate::quotient::limbs;
    use crate::SpillBudget;
    use std::cmp::Ordering;

    // All inputs are signed integral multiples of 2^-2081. Compute the
    // exact sum as an integer via limbs, then divide and round a 53-bit quotient.
    fn oracle(input: &[(i32, usize)], count: usize) -> Wide {
        let budget = SpillBudget::new(u128::MAX);
        let mut pos = limbs::copy(&budget, &[]).unwrap();
        let mut neg = limbs::copy(&budget, &[]).unwrap();
        for &(n, shift) in input {
            let shifted = limbs::shl(&budget, &[u64::from(n.unsigned_abs())], shift).unwrap();
            if n >= 0 {
                pos = limbs::add(&budget, &pos, &shifted).unwrap();
            } else {
                neg = limbs::add(&budget, &neg, &shifted).unwrap();
            }
        }
        let (magnitude, negative) = match limbs::cmp(&pos, &neg) {
            Ordering::Equal => return Wide::of(0.0),
            Ordering::Greater => (limbs::sub(&budget, &pos, &neg).unwrap(), false),
            Ordering::Less => (limbs::sub(&budget, &neg, &pos).unwrap(), true),
        };
        let den_base = [count as u64];
        let top = i64::try_from(limbs::bits(&magnitude)).unwrap() - 1;
        let mut bit = top - i64::from(count.ilog2()) - 52;
        let divide = |bit: i64| {
            if bit < 0 {
                (limbs::shl(&budget, &magnitude, (-bit) as usize).unwrap(), limbs::copy(&budget, &den_base).unwrap())
            } else {
                (limbs::copy(&budget, &magnitude).unwrap(), limbs::shl(&budget, &den_base, bit as usize).unwrap())
            }
        };
        let (mut num, mut den) = divide(bit);
        let (mut q, mut rem) = limbs::div_rem(&budget, &num, &den).unwrap();
        if limbs::bits(&q) < 53 {
            bit -= 1;
            (num, den) = divide(bit);
            (q, rem) = limbs::div_rem(&budget, &num, &den).unwrap();
        }
        let q = q.first().copied().unwrap();
        let round_up = match limbs::cmp_shifted(&den, &rem, 1) {
            Ordering::Less => true,
            Ordering::Equal => q & 1 != 0,
            Ordering::Greater => false,
        };
        let rounded = (q + u64::from(round_up)) as f64;
        Wide::new(if negative { -rounded } else { rounded }, bit - 2081)
    }

    // A distant negative high bit borrows through all intervening empty
    // limbs. The nearby signed digits cross limb and binary64 binade edges.
    let terms = [(-1, 4160), (-1, 0), (1, 4160), (3, 63), (-1, 64), (1, 127), (-1, 127)];
    let wide = |(n, s): (i32, usize)| Wide::new(f64::from(n), s as i64 - 2081);
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap()).unwrap();
    let mut max_advance = 0;
    for (index, &term) in terms.iter().enumerate() {
        let (_, advance) = measure_work(16 * 4 * 59 + 1, || ring.try_push(wide(term)).unwrap());
        let retained = &terms[(index + 1).saturating_sub(3)..=index];
        assert_eq!(ring.total(), oracle(retained, 1));
        assert_eq!(ring.mean(), oracle(retained, retained.len()));
        max_advance = max_advance.max(advance);
    }
    println!("wide sparse advance visits={max_advance}");
}

#[test]
fn sparse_frames_require_canonical_integer_zero() {
    let mut ring = SlidingWideSum::try_new(1, usize::MAX).unwrap();
    ring.try_push(Wide::new(1.0, 4096)).unwrap();
    // Header (9) + 1 queued term (3) + 1 sparse record (6) = 18 words.
    let mut frame = vec![0.0; 18];
    ring.encode_into(&mut frame).unwrap();
    assert_eq!(frame[13].to_bits(), 0);
    frame[13] = -0.0;
    assert!(matches!(
        SlidingWideSum::decode(1, &frame, usize::MAX),
        Err(WideWindowError::Invalid)
    ));
}

#[test]
fn decode_rejects_malformed_truncated_and_non_canonical_headers() {
    for bad_words in [
        &[][..],
        &[0.0; 4][..],
        &[-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0][..],
    ] {
        assert!(SlidingWideSum::decode(4, bad_words, 4096).is_err());
    }
}
