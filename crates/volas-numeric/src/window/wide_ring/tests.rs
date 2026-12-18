use crate::SpillBudget;

use super::{SlidingWideSum, Wide, WideWindowError};

#[test]
fn reservation_failure_leaves_the_live_state_identical() {
    let budget = SpillBudget::new(1 << 24);
    let compact = SlidingWideSum::compact_storage(2).unwrap();
    assert!(matches!(
        SlidingWideSum::try_new(2, compact - 1, &budget),
        Err(WideWindowError::Memory)
    ));
    assert_eq!(budget.report().live_bytes, 0);
    let mut ring = SlidingWideSum::try_new(2, compact, &budget).unwrap();
    ring.try_push(Wide::of(3.0)).unwrap();
    assert_eq!(ring.try_push(Wide::new(1.0, 100_000)), Err(WideWindowError::Memory));
    assert_eq!(ring.total(), Wide::of(3.0));
    assert_eq!(ring.try_push(Wide::new(1.0, i64::MAX)), Err(WideWindowError::Invalid));
    assert_eq!(ring.total(), Wide::of(3.0));
    ring.try_push(Wide::of(5.0)).unwrap();
    assert_eq!(ring.mean().value(), 4.0);
    drop(ring);
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn sparse_borrow_cancellation_preserves_exact_magnitude() {
    let budget = SpillBudget::new(1 << 24);
    let mut ring =
        SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap(), &budget).unwrap();
    let big = Wide::new(1.0, i64::MAX - 4096);
    let tiny = Wide::new(1.5, i64::MIN + 4097);
    ring.try_push(tiny).unwrap();
    ring.try_push(-big).unwrap();
    assert_eq!(ring.total(), -big);
    ring.try_push(big).unwrap();
    assert_eq!(ring.total(), tiny);
    assert_eq!(ring.mean(), Wide::new(1.0, i64::MIN + 4096));
    drop(ring);
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn sparse_rounding_resolves_an_even_midpoint_and_a_bit_below_it() {
    let budget = SpillBudget::new(1 << 24);
    let mut ring =
        SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap(), &budget).unwrap();
    let initial = Wide::new(1.0, 2000);
    let half_ulp = Wide::new(1.0, 1947);
    ring.try_push(initial).unwrap();
    ring.try_push(half_ulp).unwrap();
    assert_eq!(ring.total(), initial);
    ring.try_push(Wide::new(1.0, -4000)).unwrap();
    assert_eq!(ring.total(), Wide::new(1.0_f64.next_up(), 2000));
}

#[test]
fn compact_mean_keeps_a_low_bit_beyond_its_two_readout_words() {
    let budget = SpillBudget::new(1 << 20);
    let mut ring =
        SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap(), &budget).unwrap();
    ring.try_push(Wide::of(3.0)).unwrap();
    ring.try_push(Wide::of(3.0 * 2.0_f64.powi(-53))).unwrap();
    ring.try_push(Wide::of(2.0_f64.powi(-160))).unwrap();
    // The third term breaks the midpoint between 1 and its next float.
    assert_eq!(ring.mean(), Wide::of(1.0_f64.next_up()));
}

#[test]
fn reset_clears_state_and_reuses_storage() {
    let budget = SpillBudget::new(1 << 24);
    let mut ring =
        SlidingWideSum::try_new(2, SlidingWideSum::max_storage(2).unwrap(), &budget).unwrap();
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
    let budget = SpillBudget::new(1 << 24);
    let mut compact =
        SlidingWideSum::try_new(3, SlidingWideSum::compact_storage(3).unwrap(), &budget).unwrap();
    let mut sparse =
        SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap(), &budget).unwrap();
    sparse.try_push(Wide::new(1.0, 4000)).unwrap();
    for term in [3.0, 3.0 * 2.0_f64.powi(-53), 2.0_f64.powi(-160)] {
        compact.try_push(Wide::of(term)).unwrap();
        sparse.try_push(Wide::of(term)).unwrap();
    }
    assert_eq!(compact.mean(), sparse.mean());
}

#[test]
fn a_sparse_reservation_failure_during_promotion_leaves_compact_state_retryable() {
    use super::sparse::{node_limit, SparseSum, UPDATE_NODES};

    let budget = SpillBudget::new(1 << 24);
    let compact = SlidingWideSum::compact_storage(2).unwrap();
    let per_node = SparseSum::max_bytes(2).unwrap() / node_limit(2).unwrap();
    let capacity = compact + UPDATE_NODES * per_node;
    let mut ring = SlidingWideSum::try_new(2, capacity, &budget).unwrap();
    assert_eq!(ring.storage_bytes(), capacity);
    ring.try_push(Wide::of(3.0)).unwrap();
    assert!(matches!(
        ring.try_push(Wide::new(1.0, 4000)),
        Err(WideWindowError::Memory)
    ));
    assert_eq!(ring.total(), Wide::of(3.0));
    ring.try_push(Wide::of(5.0)).unwrap();
    assert_eq!(ring.total(), Wide::of(8.0));
}

#[test]
fn sparse_advance_matches_an_integer_oracle_across_binades_and_carries() {
    use crate::quotient::limbs;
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
                (
                    limbs::shl(&budget, &magnitude, (-bit) as usize).unwrap(),
                    limbs::copy(&budget, &den_base).unwrap(),
                )
            } else {
                (
                    limbs::copy(&budget, &magnitude).unwrap(),
                    limbs::shl(&budget, &den_base, bit as usize).unwrap(),
                )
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

    let terms = [(-1, 4160), (-1, 0), (1, 4160), (3, 63), (-1, 64), (1, 127), (-1, 127)];
    let wide = |(n, s): (i32, usize)| Wide::new(f64::from(n), s as i64 - 2081);
    let budget = SpillBudget::new(1 << 24);
    let mut ring =
        SlidingWideSum::try_new(3, SlidingWideSum::max_storage(3).unwrap(), &budget).unwrap();
    for (index, &term) in terms.iter().enumerate() {
        ring.try_push(wide(term)).unwrap();
        let retained = &terms[(index + 1).saturating_sub(3)..=index];
        assert_eq!(ring.total(), oracle(retained, 1));
        assert_eq!(ring.mean(), oracle(retained, retained.len()));
    }
}
