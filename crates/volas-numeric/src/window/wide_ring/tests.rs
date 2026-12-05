use super::{COMPACT_TERMS, SlidingWideSum, Wide, WideWindowError};

fn snapshot(ring: &SlidingWideSum) -> Vec<f64> {
    let mut words = vec![0.0; ring.encoded_len()];
    ring.encode_into(&mut words).unwrap();
    words
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn exact_frames_preserve_fifo_position_and_ieee_bits() {
    let mut ring = SlidingWideSum::new(3);
    let empty = snapshot(&ring);
    assert!(SlidingWideSum::decode(3, &empty, usize::MAX).unwrap().is_empty());

    let nan = f64::from_bits(0xfff8_0000_0000_0007);
    let tiny = Wide::new(1.5, -1074);
    ring.push_f64(f64::MAX);
    ring.push_f64(nan);
    ring.push(tiny);
    ring.push_f64(-0.0);

    let frame = snapshot(&ring);
    assert_eq!(frame[2], 1.0);
    assert_eq!(frame[12].to_bits(), nan.to_bits());
    assert_eq!(frame[15..18], tiny.state_words());
    let mut opened = SlidingWideSum::decode(3, &frame, usize::MAX).unwrap();
    assert_eq!(bits(&frame), bits(&snapshot(&opened)));
    assert!(opened.mean().is_nan());
    for value in [Wide::of(-0.0), Wide::of(0.0), Wide::of(f64::INFINITY)] {
        ring.push(value);
        opened.push(value);
        assert_eq!(bits(&snapshot(&ring)), bits(&snapshot(&opened)));
        assert_eq!(ring.mean().value().to_bits(), opened.mean().value().to_bits());
    }
}

#[test]
fn malformed_compact_frames_are_refused_before_advance() {
    let mut ring = SlidingWideSum::new(1);
    ring.push_f64(2.0);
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
    ring.push_f64(3.0);
    let initial = snapshot(&ring);
    assert_eq!(ring.try_push(Wide::new(1.0, 100_000)), Err(WideWindowError::Memory));
    assert_eq!(bits(&snapshot(&ring)), bits(&initial));
    assert_eq!(ring.try_push(Wide::new(1.0, i64::MAX)), Err(WideWindowError::Invalid));
    assert_eq!(bits(&snapshot(&ring)), bits(&initial));
    ring.push_f64(5.0);
    assert_eq!(ring.mean().value(), 4.0);
}

#[test]
fn sparse_borrow_cancellation_and_undo_preserve_exact_magnitude() {
    let mut ring = SlidingWideSum::new(3);
    let big = Wide::new(1.0, i64::MAX - 4096);
    let tiny = Wide::new(1.5, i64::MIN + 4097);
    ring.push(tiny);
    ring.push(-big);
    let first = snapshot(&ring);
    let undo = ring.push_with_undo(big).unwrap();
    assert_eq!(ring.total(), tiny);
    assert_eq!(ring.mean(), Wide::new(1.0, i64::MIN + 4096));
    let restored = SlidingWideSum::decode(3, &first, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&restored)), bits(&first));
    assert_eq!(restored.total(), -big);
    assert!(first.len() <= SlidingWideSum::max_words(3, false).unwrap());
    ring.undo(undo);
    assert_eq!(bits(&snapshot(&ring)), bits(&first));
    let undo = ring.push_with_undo(Wide::of(7.0)).unwrap();
    let second = snapshot(&ring);
    let wrap = ring.push_with_undo(Wide::of(2.0)).unwrap();
    ring.undo(wrap);
    assert_eq!(bits(&snapshot(&ring)), bits(&second));
    ring.undo(undo);
    assert_eq!(bits(&snapshot(&ring)), bits(&first));
}

#[test]
fn sparse_rounding_resolves_an_even_midpoint_and_a_bit_below_it() {
    let mut ring = SlidingWideSum::new(3);
    let initial = Wide::new(1.0, 2000);
    let half_ulp = Wide::new(1.0, 1947);
    ring.push(initial);
    ring.push(half_ulp);
    assert_eq!(ring.total(), initial);
    ring.push(Wide::new(1.0, -4000));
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
    let mut ring = SlidingWideSum::new(3);
    ring.push_f64(3.0);
    ring.push_f64(3.0 * 2.0_f64.powi(-53));
    ring.push_f64(2.0_f64.powi(-160));
    // The third term breaks the midpoint between 1 and its next float.
    assert_eq!(ring.mean(), Wide::of(1.0_f64.next_up()));
}

#[test]
fn reset_rollback_retains_wrapped_slots_and_sparse_carries() {
    let mut ring = SlidingWideSum::new(2);
    let large = Wide::new(1.0, 4000);
    ring.push(large);
    ring.push(-large);
    ring.push_f64(-0.0);
    let before = snapshot(&ring);
    {
        let pending = ring.reset_with_undo();
        assert!(pending.state().is_empty());
        assert_eq!(pending.state().total().value().to_bits(), 0);
    }
    assert_eq!(bits(&snapshot(&ring)), bits(&before));
    ring.reset_with_undo().commit();
    assert!(ring.is_empty());
    ring.push_f64(4.0);
    assert_eq!(ring.total().value(), 4.0);
}

#[test]
fn compact_and_sparse_means_agree_after_the_wide_term_leaves() {
    let mut compact = SlidingWideSum::new(3);
    let mut sparse = SlidingWideSum::new(3);
    sparse.push(Wide::new(1.0, 4000));
    for term in [3.0, 3.0 * 2.0_f64.powi(-53), 2.0_f64.powi(-160)] {
        compact.push_f64(term);
        sparse.push_f64(term);
    }
    assert_eq!(compact.mean(), sparse.mean());
    let saved = snapshot(&sparse);
    let mut restored = SlidingWideSum::decode(3, &saved, usize::MAX).unwrap();
    let (_, work) = crate::exact::work::measure_work(4096, || {
        restored.push(Wide::new(-1.0, 4000));
        restored.mean()
    });
    assert!(work > 1);
}

#[test]
fn restored_advance_touches_one_fifo_slot_per_update_at_every_window_width() {
    use crate::exact::work::measure_work;
    for window in [1, 16, 125, 500, 2000, 8000] {
        let mut ring = SlidingWideSum::new(window);
        for _ in 0..window {
            ring.push_f64(1.0);
        }
        let mut ring = SlidingWideSum::decode(window, &snapshot(&ring), usize::MAX).unwrap();
        for rows in [20_000, 40_000] {
            let (_, visits) = measure_work(rows, || {
                for i in 0..rows {
                    ring.push_f64(if i % 2 == 0 { 3.0 } else { -1.0 });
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
        let mut ring = SlidingWideSum::new(window);
        for i in 0..window {
            ring.push(if i % 2 == 0 { high } else { -low });
        }
        let saved = snapshot(&ring);
        assert!(saved.len() <= SlidingWideSum::max_words(window, false).unwrap());
        assert!(saved[7] as usize <= record_limit(window).unwrap());
        let mut restored = SlidingWideSum::decode(window, &saved, usize::MAX).unwrap();
        let (_, work) = measure_work(128 * 4096, || {
            for i in 0..128 {
                restored.push(if i % 2 == 0 { -high } else { low });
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
    let mut ring = SlidingWideSum::new(50);
    // Each term has one bit and is 53 places from the next. The last
    // term has its top bit at 1197, still in the compact input domain.
    for power in (-1400..=1200).step_by(53) {
        ring.push(Wide::new(1.0, power));
    }
    assert_eq!(ring.finite_expansion().unwrap().word_count(), 50);
    let words = snapshot(&ring);
    assert_eq!(words.len(), 309);
    assert_eq!(SlidingWideSum::max_words(50, true), Some(351));
    let restored = SlidingWideSum::decode(50, &words, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&restored)), bits(&words));
}

#[test]
fn undo_restores_the_compact_expansion_after_promotion() {
    let mut ring = SlidingWideSum::new(2);
    ring.push_f64(3.0);
    ring.push_f64(-0.0);
    let before = snapshot(&ring);
    let undo = ring.push_with_undo(Wide::new(1.0, 4000)).unwrap();
    assert!(ring.finite_expansion().is_none());
    ring.undo(undo);
    assert_eq!(bits(&snapshot(&ring)), bits(&before));
}

#[test]
fn compact_admission_rejects_an_out_of_domain_term_and_overlapping_partials() {
    let mut ring = SlidingWideSum::new(2);
    ring.push_f64(1.0);
    ring.push_f64(2.0_f64.powi(-53));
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
    let mut ring = SlidingWideSum::new(window);
    for &term in &terms {
        ring.push(term);
    }
    // This exact disjoint expansion occupies all available records on the wire.
    ring.sum.restore_words(&terms);
    let frame = snapshot(&ring);
    let mut restored = SlidingWideSum::decode(window, &frame, usize::MAX).unwrap();
    restored.push_f64(0.5);
    assert!(restored.finite_expansion().unwrap().word_count() <= COMPACT_TERMS);
    ring.sum.compress();
    ring.push_f64(0.5);
    assert_eq!(restored.total(), ring.total());
}

#[test]
fn a_native_compact_expansion_round_trips_at_an_even_midpoint() {
    let mut ring = SlidingWideSum::new(3);
    // The low bit moves 1 + half an ulp across the rounding boundary.
    ring.push_f64(1.0);
    ring.push_f64(2.0_f64.powi(-53));
    ring.push_f64(f64::from_bits(1));
    let frame = snapshot(&ring);
    let opened = SlidingWideSum::decode(3, &frame, usize::MAX).unwrap();
    assert_eq!(bits(&snapshot(&opened)), bits(&frame));
    assert_eq!(opened.total(), Wide::of(1.0_f64.next_up()));
}

#[test]
fn exchanging_full_ring_replacements_restores_both_ieee_endpoints() {
    let mut ring = SlidingWideSum::new(3);
    let tiny = f64::from_bits(1);
    let nan = f64::from_bits(0xfff8_0000_0000_0007);
    for value in [2.0, tiny, -0.0, 0.0, -0.0] {
        ring.push_f64(value);
    }
    let prefix = bits(&snapshot(&ring));
    let mut original = ring.push_with_undo(Wide::of(nan)).unwrap();
    let published = bits(&snapshot(&ring));
    assert_eq!(published[2], 0.0_f64.to_bits());
    assert_eq!(published[15], nan.to_bits());
    assert!(ring.mean().value().is_nan());
    assert!(ring.has_nonfinite());

    for value in [f64::INFINITY, -0.0] {
        ring.swap_advance(&mut original);
        assert_eq!(bits(&snapshot(&ring)), prefix);
        assert!(!ring.has_nonfinite());
        let mut trial = ring.push_with_undo(Wide::of(value)).unwrap();
        let replacement = bits(&snapshot(&ring));
        assert_eq!(replacement[15], value.to_bits());
        ring.swap_advance(&mut trial);
        assert_eq!(bits(&snapshot(&ring)), prefix);
        ring.swap_advance(&mut original);
        assert_eq!(bits(&snapshot(&ring)), published);
    }
}

#[test]
fn undo_of_unfilled_slots_keeps_earlier_records_reusable() {
    let mut ring = SlidingWideSum::new(2);
    let mut first = ring.push_with_undo(Wide::of(-0.0)).unwrap();
    let mut second = ring.push_with_undo(Wide::of(f64::from_bits(1))).unwrap();
    let end = bits(&snapshot(&ring));
    ring.swap_advance(&mut second);
    assert_eq!(ring.total().value().to_bits(), (-0.0_f64).to_bits());
    ring.swap_advance(&mut first);
    assert!(ring.is_empty());
    ring.swap_advance(&mut first);
    ring.swap_advance(&mut second);
    assert_eq!(bits(&snapshot(&ring)), end);
}

#[test]
fn failed_second_replacement_preserves_the_original_promoted_nodes() {
    let mut ring = SlidingWideSum::new(2);
    ring.push_f64(3.0);
    ring.push_f64(-0.0);
    let prefix = bits(&snapshot(&ring));
    let mut old = ring.push_with_undo(Wide::new(1.0, 4000)).unwrap();
    let promoted = bits(&snapshot(&ring));

    ring.swap_advance(&mut old);
    assert_eq!(bits(&snapshot(&ring)), prefix);
    let mut trial = ring.push_with_undo(Wide::new(-1.5, -4000)).unwrap();
    assert_eq!(ring.total(), Wide::new(-1.5, -4000));
    ring.swap_advance(&mut trial);
    assert_eq!(bits(&snapshot(&ring)), prefix);
    assert!(matches!(ring.push_with_undo(Wide::new(1.0, i64::MAX)), Err(WideWindowError::Invalid)));
    assert_eq!(bits(&snapshot(&ring)), prefix);
    ring.swap_advance(&mut old);
    assert_eq!(bits(&snapshot(&ring)), promoted);

    ring.push_f64(8.0);
    ring.push_f64(9.0);
    assert_eq!(ring.total(), Wide::of(17.0));
}

#[test]
fn reset_exchanges_metadata_while_trial_writes_are_reversed() {
    let mut ring = SlidingWideSum::new(2);
    let high = Wide::new(1.0, 2000);
    ring.push(-high);
    ring.push_f64(1.0);
    let first = bits(&snapshot(&ring));
    let mut last = ring.push_with_undo(high).unwrap();
    let before = bits(&snapshot(&ring));
    let mut reset = ring.reset_record();
    let empty = bits(&snapshot(&ring));
    assert!(ring.is_empty());
    assert_eq!(ring.total().value().to_bits(), 0);

    let trial_a = ring.push_with_undo(Wide::new(1.5, -2222)).unwrap();
    let trial_b = ring.push_with_undo(Wide::new(-1.0, -2800)).unwrap();
    ring.undo(trial_b);
    ring.undo(trial_a);
    assert_eq!(bits(&snapshot(&ring)), empty);
    ring.swap_reset(&mut reset);
    assert_eq!(bits(&snapshot(&ring)), before);
    ring.swap_advance(&mut last);
    assert_eq!(bits(&snapshot(&ring)), first);
    ring.swap_advance(&mut last);
    ring.swap_reset(&mut reset);
    assert_eq!(bits(&snapshot(&ring)), empty);
}

#[test]
fn a_sparse_reservation_failure_during_promotion_leaves_compact_state_retryable() {
    use super::sparse::{SparseSum, UPDATE_NODES, node_limit};

    let compact = SlidingWideSum::compact_storage(2).unwrap();
    let per_node = SparseSum::max_bytes(2).unwrap() / node_limit(2).unwrap();
    let capacity = compact + UPDATE_NODES * per_node;
    let mut ring = SlidingWideSum::try_new(2, capacity).unwrap();
    assert_eq!(ring.storage_bytes(), capacity);
    ring.push_f64(3.0);
    let before = bits(&snapshot(&ring));
    assert!(matches!(ring.push_with_undo(Wide::new(1.0, 4000)), Err(WideWindowError::Memory)));
    assert_eq!(bits(&snapshot(&ring)), before);
    ring.push_f64(5.0);
    assert_eq!(ring.total(), Wide::of(8.0));
}

#[test]
fn sparse_exchange_matches_an_integer_oracle_across_binades_and_carries() {
    use crate::exact::work::measure_work;
    use num_bigint::{BigInt, BigUint, Sign};

    // All inputs are signed integral multiples of 2^-2081. Compute the
    // exact sum as an integer, then divide and round a 53-bit quotient.
    fn oracle(input: &[(i32, usize)], count: usize) -> Wide {
        let exact: BigInt = input.iter().map(|&(n, shift)| BigInt::from(n) << shift).sum();
        if exact == BigInt::ZERO {
            return Wide::of(0.0);
        }
        let den = BigUint::from(count);
        let magnitude = exact.magnitude();
        let top = i64::try_from(magnitude.bits()).unwrap() - 1;
        let mut bit = top - i64::from(count.ilog2()) - 52;
        let divide = |bit: i64| {
            if bit < 0 {
                (magnitude << ((-bit) as usize), den.clone())
            } else {
                (magnitude.clone(), &den << bit as usize)
            }
        };
        let (mut num, mut den) = divide(bit);
        let mut q = &num / &den;
        if q.bits() < 53 {
            bit -= 1;
            (num, den) = divide(bit);
            q = &num / &den;
        }
        let q = q.iter_u64_digits().next().unwrap();
        let twice = (num % &den) << 1_usize;
        let rounded = (q + u64::from(twice > den || (twice == den && q & 1 != 0))) as f64;
        Wide::new(if exact.sign() == Sign::Minus { -rounded } else { rounded }, bit - 2081)
    }

    // A distant negative high bit borrows through all intervening empty
    // limbs. The nearby signed digits cross limb and binary64 binade edges.
    let terms = [(-1, 4160), (-1, 0), (1, 4160), (3, 63), (-1, 64), (1, 127), (-1, 127)];
    let wide = |(n, s): (i32, usize)| Wide::new(f64::from(n), s as i64 - 2081);
    let mut ring = SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap()).unwrap();
    let mut last = [0, 0];
    for (index, &term) in terms.iter().enumerate() {
        let before = bits(&snapshot(&ring));
        let (mut undo, advance) = measure_work(16 * 4 * 59 + 1, || ring.push_with_undo(wide(term)).unwrap());
        let retained = &terms[(index + 1).saturating_sub(3)..=index];
        assert_eq!(ring.total(), oracle(retained, 1));
        assert_eq!(ring.mean(), oracle(retained, retained.len()));
        let after = bits(&snapshot(&ring));

        let (_, reverse) = measure_work(super::sparse::UPDATE_NODES + 1, || ring.swap_advance(&mut undo));
        assert_eq!(bits(&snapshot(&ring)), before);
        ring.swap_advance(&mut undo);
        assert_eq!(bits(&snapshot(&ring)), after);
        last[0] = last[0].max(advance);
        last[1] = last[1].max(reverse);
    }
    println!("wide sparse advance visits={} swap visits={}", last[0], last[1]);
}
