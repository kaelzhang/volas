//! A mask is a view, like the value buffer it masks: a clone is a snapshot, and the
//! live mask appends past every snapshot in the same storage. Storage identity is
//! checked by address, never by a timer.
use super::*;

/// The presence pattern of the test masks: a hole every seventh row.
fn present(i: usize) -> bool {
    !i.is_multiple_of(7)
}

fn flags(validity: &Validity, len: usize) -> Vec<bool> {
    (0..len).map(|i| validity.is_valid(i)).collect()
}

/// Append one row of presence `valid` the way a column transaction does.
fn append(live: &mut Validity, len: usize, valid: bool) {
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "validity words").unwrap();
    live.prepare_growth(len, 1, !valid, None, &mut res).unwrap();
    drop(res);
    live.append_from(len, &Validity::from_valid_iter(1, [valid]).unwrap(), 0..1);
}

#[test]
fn contiguous_words_freeze_zero_padded_bits_for_a_keepalive() {
    for len in [128, 130] {
        let mut mask = Validity::from_valid_iter(len, (0..len).map(|row| row != 5)).unwrap();
        let words = mask.contiguous_words().unwrap();
        let mut expected = vec![u64::MAX ^ (1 << 5), u64::MAX];
        if len == 130 {
            expected.push(0b11);
        }
        assert_eq!(words.as_slice(), expected);
        let ptr = words.as_ptr();
        let count = words.len();
        let owner = words.try_keepalive().unwrap();
        append(&mut mask, len, true);
        mask.set(2, len + 1, false).unwrap();
        assert!(mask.contiguous_words().is_none());
        assert!(!mask.is_valid(2) && !mask.is_valid(5) && mask.is_valid(len));
        drop(mask);
        // SAFETY: The keepalive owns and freezes the original initialized words.
        assert_eq!(unsafe { std::slice::from_raw_parts(ptr, count) }, expected);
        drop(owner);
    }
    assert!(Validity::dense().contiguous_words().is_none());
    assert!(Validity::missing_prefix(130, 5).contiguous_words().is_none());
}

/// A mask of `rows + 1` rows whose last growth left spare for the next appends:
/// its appended rows outgrew the words it was built with.
fn roomy(rows: usize) -> Validity {
    let built = rows - 128;
    let mut live = Validity::from_valid_iter(built, (0..built).map(present)).unwrap();
    for len in built..=rows {
        append(&mut live, len, present(len));
    }
    live
}

#[test]
fn appends_stay_in_place_while_snapshots_of_every_bar_are_held() {
    let rows = 64 * 40 + 5;
    let mut live = roomy(rows);
    let at = live.packed().unwrap().words_ptr();
    let mut held = Vec::new();
    // Across several word boundaries, a snapshot of every bar stays alive.
    for len in rows + 1..rows + 200 {
        held.push((len, live.clone()));
        append(&mut live, len, present(len));
    }
    assert_eq!(live.packed().unwrap().words_ptr(), at, "a held snapshot forced a mask copy");
    let total = rows + 200;
    assert_eq!(live, Validity::from_valid_iter(total, (0..total).map(present)).unwrap());
    for (len, snapshot) in &held {
        assert_eq!(*snapshot, Validity::from_valid_iter(*len, (0..*len).map(present)).unwrap(), "a snapshot of {len} rows changed");
    }
}

#[test]
fn a_forming_row_rewrite_copies_one_word_at_most() {
    // The last row in the middle of a word and on the last bit of one.
    for rows in [64 * 40 + 5, 64 * 40] {
        let mut live = roomy(rows);
        let len = rows + 1;
        let at = live.packed().unwrap().words_ptr();
        let held = live.clone();
        let snapshot = flags(&held, len);
        for tick in 0..6 {
            live.set_in_bounds(len - 1, len, tick % 2 == 0);
            assert_eq!(live.is_valid(len - 1), tick % 2 == 0);
        }
        assert_eq!(live.packed().unwrap().words_ptr(), at, "rewriting the held forming row copied the mask");
        assert_eq!(flags(&held, len), snapshot);
    }
}

#[test]
fn a_cell_write_copies_only_when_a_snapshot_can_read_its_word() {
    let rows = 64 * 40 + 5;
    let mut live = roomy(rows);
    let held = live.clone();
    let snapshot = flags(&held, rows + 1);
    for len in rows + 1..rows + 140 {
        append(&mut live, len, present(len));
    }
    let len = rows + 140;
    let at = live.packed().unwrap().words_ptr();
    // A word appended after the snapshot is written in place.
    live.set_in_bounds(rows + 70, len, false);
    assert_eq!(live.packed().unwrap().words_ptr(), at);
    // A word the snapshot holds is copied before the write.
    live.set_in_bounds(3, len, false);
    assert_ne!(live.packed().unwrap().words_ptr(), at);
    assert!(!live.is_valid(3) && !live.is_valid(rows + 70));
    assert_eq!(flags(&held, rows + 1), snapshot);
    assert_eq!(live.null_count(), (0..len).filter(|&i| !present(i)).count() + 1 + usize::from(present(rows + 70)));
}

/// Readers on other threads hold mask snapshots while the live mask keeps
/// appending, rewriting its forming row, and handing out new snapshots.
#[test]
fn mask_snapshots_stay_fixed_under_a_concurrent_writer() {
    const ROWS: usize = 20_000;
    let expect = |validity: &Validity, len: usize| (0..len).all(|i| validity.is_valid(i) == present(i));
    let mut live = Validity::from_valid_iter(1, [present(0)]).unwrap();
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "validity words").unwrap();
    live.prepare_growth(1, ROWS, true, None, &mut res).unwrap();
    drop(res);
    live.finish_growth();
    let readers: Vec<_> = (0..4).map(|_| {
        let (send, receive) = std::sync::mpsc::channel::<(usize, Validity)>();
        let handle = std::thread::spawn(move || {
            let mut held = Vec::new();
            for view in receive {
                held.push(view);
                assert!(held.iter().all(|(len, v)| expect(v, *len)), "a mask snapshot changed");
            }
            held.len()
        });
        (send, handle)
    }).collect();
    let mut sent = 0;
    for len in 1..ROWS {
        append(&mut live, len, !present(len));
        live.set_in_bounds(len, len + 1, present(len)); // the forming row, corrected
        if len % 499 == 0 {
            sent += 1;
            for (send, _) in &readers { send.send((len + 1, live.clone())).unwrap(); }
        }
    }
    for (send, handle) in readers {
        drop(send);
        assert_eq!(handle.join().unwrap(), sent);
    }
    assert!(expect(&live, ROWS));
}

#[test]
#[should_panic(expected = "validity index 133 out of bounds for length 70")]
fn a_bit_past_the_last_word_is_out_of_bounds() {
    Bitmap::all_valid(70).unwrap().get(128 + 5);
}
