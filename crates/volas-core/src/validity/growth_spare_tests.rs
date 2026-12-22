use super::*;

#[test]
fn inline_prefix_growth_reserves_the_quoted_word_capacity() {
    let mut validity = Validity::missing_prefix(2, 1);
    let snapshot = validity.clone();
    let budget = crate::MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "validity words").unwrap();
    validity.prepare_growth(2, 1, true, None, &mut res).unwrap();
    drop(res);
    assert_eq!(budget.report().reserved_bytes, size_of::<u64>() as u64);
    assert_eq!(validity.packed().unwrap().full.capacity(), 1);
    validity.extend_missing(2, 1);
    assert_eq!(validity, Validity::from_valid_iter(3, [false, true, false]).unwrap());
    assert_eq!(snapshot, Validity::from_valid_iter(2, [false, true]).unwrap());
}
#[test]
fn append_reserves_a_shared_bitmap_copy_for_another_full_word() {
    let len = 64;
    let added = 65;
    let snapshot = Validity::from_valid_iter(len, (0..len).map(|i| i != 0)).unwrap();
    let mut mask = snapshot.clone();
    // The append requires two full words, past the original allocation's tail room.
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "validity words").unwrap();
    mask.prepare_growth(len, added, true, None, &mut res).unwrap();
    drop(res);
    mask.extend_missing(len, added);

    assert_eq!(mask.bitmap().unwrap().len(), len + added);
    assert_eq!(mask.null_count(), 1 + added);
    assert!(mask.is_valid(len - 1));
    assert!(!mask.is_valid(len));
    assert_eq!(snapshot.bitmap().unwrap().len(), len);
    assert_eq!(snapshot.null_count(), 1);
}

#[test]
fn shared_and_first_masks_keep_the_next_words_spare() {
    let sparse = Validity::from_valid_iter(512, (0..512).map(|i| i != 0)).unwrap();
    let snapshot = sparse.clone();
    // A shared mask grows past its snapshot in place, by amortized steps: a long
    // run of appends moves its words only a logarithmic number of times.
    let mut shared = sparse.clone();
    let mut moves = std::collections::HashSet::new();
    let budget = crate::MemoryBudget::tracked();
    for len in 512..512 + 64 * 64 {
        let mut res = budget.try_reserve(0, "validity words").unwrap();
        shared.prepare_growth(len, 1, true, None, &mut res).unwrap();
        drop(res);
        shared.extend_missing(len, 1);
        moves.insert(shared.packed().unwrap().words_ptr());
    }
    assert!(moves.len() <= 8, "mask growth must retain the next words' spare: {} moves", moves.len());
    assert_eq!(shared.null_count(), 1 + 64 * 64);
    // A first mask is created with growth spare past the word it needs.
    let mut first = Validity::dense();
    let mut res = budget.try_reserve(0, "validity words").unwrap();
    first.prepare_growth(512, 1, true, None, &mut res).unwrap();
    drop(res);
    assert!(first.packed().unwrap().full.capacity() >= words_for(577) - 1, "mask growth must retain the next word's spare");
    for mut mask in [sparse, first] {
        let nulls = mask.null_count();
        let mut res = budget.try_reserve(0, "validity words").unwrap();
        mask.prepare_growth(512, 1, true, None, &mut res).unwrap();
        drop(res);
        mask.extend_missing(512, 1);
        assert_eq!(mask.null_count(), nulls + 1);
        assert!(!mask.is_valid(512));
    }
    assert_eq!(snapshot.bitmap().unwrap().len(), 512);
    assert_eq!(snapshot.null_count(), 1);
}
