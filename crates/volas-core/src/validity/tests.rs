use super::*;

#[test]
fn take_gathers_mask_bits_in_the_requested_order() {
    assert_eq!(Validity::dense().take(&[0, 1]).unwrap(), Validity::dense());
    let mask = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let taken = mask.take(&[2, 1, 0, 1]).unwrap();
    assert_eq!(taken.null_count(), 2);
    assert!(taken.is_valid(0) && !taken.is_valid(1) && taken.is_valid(2) && !taken.is_valid(3));
}

#[test]
fn present_bit_count_holds_past_u32_max() {
    // 2^26 full words = 2^32 present bits (a 2^32-row all-valid bitmap), without
    // allocating the 512 MiB bitmap itself.
    let words = std::iter::repeat_n(&u64::MAX, 1 << 26);
    assert_eq!(present_bits(words), 1usize << 32);
}

#[test]
fn checked_validity_writes_preserve_counts_and_reject_invalid_positions() {
    let mut validity = Validity::from_valid_iter(2, [false, false]).unwrap();
    let before = validity.clone();
    assert_eq!(validity.set(63, 2, true), Err(VolasError::Index(
        "validity index 63 out of bounds for length 2".into()
    )));
    assert_eq!(validity, before);
    assert_eq!(validity.set(0, 3, true), Err(VolasError::Shape(
        "validity mask does not cover 3 values".into()
    )));
    assert_eq!(validity, before);
    let column = crate::Column::i64_with(vec![1, 2], validity).unwrap();
    assert_eq!(column.count(), (0..2).filter(|&i| column.is_valid(i)).count());
    assert_eq!(column.null_count(), 2);

    let mut dense = Validity::dense();
    for (position, length) in [(0, 0), (3, 3)] {
        assert!(matches!(dense.set(position, length, false), Err(VolasError::Index(_))));
        assert!(dense.bitmap().is_none());
    }
    let mut changed = before.clone();
    changed.set(0, 2, true).unwrap();
    assert_eq!((changed.null_count(), before.null_count()), (1, 2));
    assert!(changed.is_valid(0) && !before.is_valid(0));
}

#[test]
fn validity_set_cell_in_place() {
    let mut v = Validity::dense();
    v.set(1, 3, true).unwrap(); // dense + still present -> stays dense (no allocation)
    assert!(!v.has_nulls());
    v.set(1, 3, false).unwrap(); // first missing value -> materialize a bitmap
    assert!(v.has_nulls());
    assert!(!v.is_valid(1) && v.is_valid(0));
    v.set(1, 3, true).unwrap(); // Some(bitmap) branch -> back to present
    assert!(v.is_valid(1));
    // Clearing the LAST hole re-collapses to dense: the `Some ⇒ has a
    // missing value` invariant holds, so has_nulls/null_count stay canonical.
    assert!(!v.has_nulls() && v.bitmap().is_none() && v.null_count() == 0);
}

#[test]
fn validity_set_collapses_only_on_last_hole() {
    // Two holes: filling one stays Some (still a hole); filling the second
    // re-collapses to dense. A no-op set-present must not collapse spuriously.
    let mut v = Validity::from_valid_iter(4, [true, false, true, false]).unwrap();
    assert_eq!(v.null_count(), 2);
    v.set(3, 4, true).unwrap(); // fill one hole -> still Some (idx 1 missing)
    assert!(v.has_nulls() && v.null_count() == 1);
    v.set(0, 4, true).unwrap(); // no-op set-present (already valid) -> stays Some
    assert!(v.has_nulls() && v.null_count() == 1);
    v.set(1, 4, true).unwrap(); // fill the last hole -> collapse to dense
    assert!(!v.has_nulls() && v.bitmap().is_none());
}

#[test]
fn bitmap_get_set_and_null_count() {
    let mut bm = Bitmap::all_valid(70).unwrap(); // spans two words
    assert_eq!(bm.len(), 70);
    assert!(!bm.is_empty());
    assert_eq!(bm.null_count(), 0);
    assert!(bm.get(0) && bm.get(69));
    bm.set(3, false);
    bm.set(64, false);
    assert!(!bm.get(3) && !bm.get(64));
    assert_eq!(bm.null_count(), 2);
    bm.set(3, true);
    assert!(bm.get(3));
    assert_eq!(bm.null_count(), 1);
}

#[test]
fn bitmap_keeps_its_missing_count_as_bits_change() {
    let mut bm = Bitmap::from_valid_iter(130, (0..130).map(|i| i % 7 != 0)).unwrap();
    assert_eq!(bm.null_count(), 19);
    bm.set(0, false); // already missing: unchanged
    bm.set(1, true); // already present: unchanged
    assert_eq!(bm.null_count(), 19);
    bm.set(0, true);
    bm.set(129, false);
    bm.set(128, false);
    assert_eq!(bm.null_count(), 20);
    bm.grow_missing(70);
    assert_eq!((bm.len(), bm.null_count()), (200, 90));
    let words: Vec<u64> = (0..words_for(bm.len())).map(|w| bm.word(w)).collect();
    assert_eq!(bm.null_count(), bm.len() - present_bits(&words));
}

#[test]
fn bitmap_null_count_past_u32() {
    // 2^32 present bits (512 MiB): the popcount must not wrap a 32-bit
    // accumulator (release reported 2^32 nulls, debug panicked).
    let n = 1usize << 32;
    let mut bm = Bitmap::all_valid(n + 1).unwrap();
    assert_eq!(bm.null_count(), 0);
    bm.set(n, false);
    assert_eq!(bm.null_count(), 1);
}

#[test]
fn bitmap_empty_and_full_word_boundary() {
    assert!(Bitmap::all_valid(0).unwrap().is_empty());
    // exactly 64 bits: no partial-word masking, popcount == len
    assert_eq!(Bitmap::all_valid(64).unwrap().null_count(), 0);
}

#[test]
fn bitmap_from_valid_iter_and_eq() {
    let a = Bitmap::from_valid_iter(3, [true, false, true]).unwrap();
    let b = Bitmap::from_valid_iter(3, [true, false, true]).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.null_count(), 1);
    assert!(!a.get(1));
    assert_ne!(a, Bitmap::from_valid_iter(3, [true, true, true]).unwrap());
    assert_ne!(a, Bitmap::from_valid_iter(2, [true, false]).unwrap()); // length differs
}

#[test]
fn validity_dense_is_all_valid() {
    let v = Validity::dense();
    assert!(!v.has_nulls());
    assert_eq!(v.null_count(), 0);
    assert!(v.is_valid(0) && v.is_valid(999));
    assert!(v.bitmap().is_none());
}

#[test]
fn validity_collapses_all_present_to_dense() {
    // an all-present bitmap becomes dense (None)
    let v = Validity::from_valid_iter(3, [true, true, true]).unwrap();
    assert!(!v.has_nulls());
    assert!(v.bitmap().is_none());
    // a bitmap with a hole stays Some
    let v = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    assert!(v.has_nulls());
    assert_eq!(v.null_count(), 1);
    assert!(!v.is_valid(1) && v.is_valid(0));
    assert!(v.bitmap().is_some());
}

#[test]
fn validity_from_bitmap_and_default() {
    assert_eq!(Validity::default(), Validity::dense());
    let v = Validity::from_bitmap(Bitmap::all_valid(4).unwrap());
    assert!(!v.has_nulls()); // collapsed to dense
}

#[test]
fn validity_eq() {
    let dense = Validity::dense();
    let holed = Validity::from_valid_iter(2, [true, false]).unwrap();
    assert_eq!(dense, Validity::dense());
    assert_eq!(holed, Validity::from_valid_iter(2, [true, false]).unwrap());
    assert_ne!(dense, holed);
    assert_ne!(holed, dense);
    assert_ne!(holed, Validity::from_valid_iter(2, [false, true]).unwrap());
}

#[test]
fn validity_and_combines_holes() {
    let dense = Validity::dense();
    let a = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let b = Validity::from_valid_iter(3, [true, true, false]).unwrap();
    assert_eq!(dense.and(&dense).unwrap(), Validity::dense()); // both dense
    assert_eq!(dense.and(&a).unwrap(), a); // dense ∧ holed -> holed
    assert_eq!(a.and(&dense).unwrap(), a); // holed ∧ dense -> holed
    // hole from either side wins
    assert_eq!(a.and(&b).unwrap(), Validity::from_valid_iter(3, [true, false, false]).unwrap());
}

#[test]
fn validity_and_bitmap_constructors_refuse_lengths_past_host_memory() {
    let host = crate::host_memory();
    let host_bytes = u128::from(host);
    let over_words = usize::try_from(host / 8).unwrap() + 1;
    let over_bits = over_words.saturating_mul(64);
    for len in [over_bits, usize::MAX] {
        for result in [
            Bitmap::all_valid(len).map(|_| ()),
            Bitmap::from_valid_iter(len, std::iter::empty()).map(|_| ()),
            Validity::from_valid_iter(len, std::iter::empty()).map(|_| ()),
            Validity::all_missing(len).map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(VolasError::Memory(failure))
                    if !failure.explicit_cap
                        && failure.limit_bytes == host_bytes
                        && failure.requested_bytes > host_bytes
            ));
        }
        let mut dense = Validity::dense();
        assert!(matches!(
            dense.set(0, len, false),
            Err(VolasError::Memory(failure))
                if !failure.explicit_cap
                    && failure.limit_bytes == host_bytes
                    && failure.requested_bytes > host_bytes
        ));
        assert!(!dense.has_nulls());
    }
}

#[test]
fn validity_flags_are_truncated_and_missing_flags_pad() {
    let flags = Validity::from_valid_iter(3, [true]).unwrap();
    assert_eq!((0..3).map(|row| flags.is_valid(row)).collect::<Vec<_>>(), [true, false, false]);
    assert_eq!(flags.null_count(), 2);
    let flags = Validity::from_valid_iter(1, [true, false]).unwrap();
    assert!(flags.is_valid(0));
    assert_eq!(flags.null_count(), 0);
}

#[test]
fn live_slices_preserve_every_validity_bit_across_word_boundaries() {
    use crate::materialization::{AllocLayout, ValidityLayout};
    use crate::MemoryBudget;
    for len in [63, 64, 65, 79, 128, 129] {
        for start in [0, 7] {
            for spare in [0, 64, 131] {
                for mixed in [false, true] {
                    let expected = |row: usize| !mixed || row % 11 != 5;
                    let validity = Validity::from_valid_iter(start + len + 1,
                        (0..start + len + 1).map(expected)).unwrap();
                    let cap = if len + spare <= 64 {
                        Bitmap::SHARED_BYTES as u64
                    } else {
                        ValidityLayout::new(len + spare).exact_bytes().unwrap() as u64
                    };
                    let mut budget = MemoryBudget::with_cap(cap);
                    let handle = budget.ledger();
                    let mut scope = budget.scope();
                    let mut sink = scope.sink("validity words");
                    let sliced = validity.live_slice_in(start, start + len, spare, &mut sink).unwrap();
                    drop(sink);
                    let cloned = sliced.clone();
                    scope.commit();
                    assert_eq!(handle.committed(), u128::from(cap), "len={len}, spare={spare}, mixed={mixed}");
                    let mut nulls = 0;
                    for row in 0..len {
                        let present = expected(start + row);
                        nulls += usize::from(!present);
                        assert_eq!(sliced.is_valid(row), present, "len={len}, spare={spare}, row={row}");
                        assert_eq!(cloned.is_valid(row), present, "cloned len={len}, spare={spare}, row={row}");
                    }
                    assert_eq!(sliced.null_count(), nulls);
                    assert_eq!(cloned.null_count(), nulls);
                    drop((sliced, cloned));
                    assert_eq!(handle.committed(), 0);
                }
            }
        }
    }
}

#[test]
fn slice_in_carves_exact_header_and_payload() {
    use crate::materialization::{AllocLayout, ValidityLayout};
    use crate::{MemoryBudget, VolasError};

    // Mixed flags over 80 rows: [0..10) all valid, [10..20) all missing, [20..80) alternating.
    let validity = Validity::from_valid_iter(
        80,
        (0..80).map(|i| {
            if i < 10 {
                true
            } else if i < 20 {
                false
            } else {
                i % 3 != 0
            }
        }),
    )
    .unwrap();

    // Dense and all-missing sub-ranges carve 0 bytes from the sink.
    let mut zero_budget = MemoryBudget::with_cap(0);
    {
        let mut scope = zero_budget.scope();
        let mut zero_sink = scope.sink("validity");
        let dense_slice = validity.slice_in(0, 10, &mut zero_sink).unwrap();
        assert!(!dense_slice.has_nulls());
        let missing_slice = validity.slice_in(10, 20, &mut zero_sink).unwrap();
        assert_eq!(missing_slice.null_count(), 10);
        drop(zero_sink);
        scope.commit();
    }
    assert_eq!(zero_budget.ledger().committed(), 0);

    // Mixed slice of 70 rows requires exact `ValidityLayout::new(70)`.
    let exact = ValidityLayout::new(70).exact_bytes().unwrap();
    let mut short_budget = MemoryBudget::with_cap((exact - 1) as u64);
    {
        let mut scope = short_budget.scope();
        let mut short_sink = scope.sink("validity");
        assert!(matches!(
            validity.slice_in(10, 80, &mut short_sink),
            Err(VolasError::Memory(_))
        ));
        drop(short_sink);
    }
    assert_eq!(short_budget.ledger().committed(), 0);

    let mut exact_budget = MemoryBudget::with_cap(exact as u64);
    let sliced = {
        let mut scope = exact_budget.scope();
        let mut sink = scope.sink("validity");
        let out = validity.slice_in(10, 80, &mut sink).unwrap();
        drop(sink);
        scope.commit();
        out
    };
    assert_eq!(exact_budget.ledger().committed(), exact);
    for i in 0..70 {
        assert_eq!(sliced.is_valid(i), validity.is_valid(10 + i));
    }
    drop(sliced);
    assert_eq!(exact_budget.ledger().committed(), 0);
}
