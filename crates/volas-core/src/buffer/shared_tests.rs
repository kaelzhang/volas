//! The shared-allocation rule: a view is a snapshot; appends land in place past
//! every other view; a write into rows another view can read copies first.
use super::*;

#[test]
fn generated_appends_claim_capacity_before_writing() {
    let mut labels = Buffer::from(vec![1_i64, 2]);
    let before = labels.clone();
    labels.try_reserve(8).unwrap();
    labels.extend_generated(8, |i| 3 + i as i64);
    labels.try_reserve(1).unwrap();
    labels.extend_generated(1, |_| 11);
    labels.extend_generated(0, |_| 0);
    assert!(labels.try_reserve(usize::MAX).is_err());
    assert_eq!(before.as_slice(), &[1, 2]);
    assert_eq!(labels.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
}

fn roomy(values: &[f64], capacity: usize) -> Buffer<f64> {
    let mut v = Vec::with_capacity(capacity);
    v.extend_from_slice(values);
    Buffer::from_vec(v)
}

#[test]
fn appends_stay_in_place_while_a_clone_or_an_export_is_held() {
    let mut live = roomy(&[1.0, 2.0], 64);
    let at = live.as_ptr();
    let series = live.clone();
    let export = live.try_keepalive().unwrap();
    for i in 0..10 {
        live.append(&[i as f64]);
        live.append_repeated(-1.0, 2);
    }
    assert_eq!(live.as_ptr(), at, "an append past every other view must not copy");
    assert_eq!(live.len(), 32);
    assert_eq!((series.as_slice(), series.as_ptr()), (&[1.0, 2.0][..], at));
    // A later view sees the rows of its own moment only.
    let later = live.clone();
    live.append(&[9.0]);
    assert_eq!((later.len(), live.len(), live.as_ptr()), (32, 33, at));
    assert_eq!(series.as_slice(), &[1.0, 2.0]);
    drop(export);
}

#[test]
fn a_write_copies_only_when_another_view_can_read_the_row() {
    let mut live = roomy(&[1.0, 2.0, 3.0], 16);
    let at = live.as_ptr();
    let series = live.clone();
    live.append(&[4.0, 5.0]);
    // Rows appended since the clone belong to this view alone.
    live.set(4, 50.0);
    live.put(4, 50.5);
    live.tail_mut(3)[0] = 40.0;
    live.scatter(&[4, 3], |k| [51.0, 41.0][k]);
    live.write_at(&[3], |_| 42.0);
    assert_eq!((live.as_slice(), live.as_ptr()), (&[1.0, 2.0, 3.0, 42.0, 51.0][..], at));
    // The forming row of the clone's moment is one the clone can read.
    live.set(2, 30.0);
    assert_ne!(live.as_ptr(), at);
    assert_eq!(live.as_slice(), &[1.0, 2.0, 30.0, 42.0, 51.0]);
    assert_eq!((series.as_slice(), series.as_ptr()), (&[1.0, 2.0, 3.0][..], at));
    // On its own copy every row is in place again.
    let own = live.as_ptr();
    live.set(0, 10.0);
    live.put(1, 20.0);
    assert_eq!((live.as_slice()[..2].to_vec(), live.as_ptr()), (vec![10.0, 20.0], own));
    // A single-cell write into a row the clone holds copies too, and forgets the fact.
    let mut cell = series.clone();
    assert!(!cell.has_nan());
    cell.put(0, f64::NAN);
    assert_ne!(cell.as_ptr(), at);
    assert_eq!(cell.known_has_nan(), None);
    assert!(cell.has_nan() && !series.has_nan());
}

#[test]
#[should_panic(expected = "row 3 is out of bounds for a buffer of 3 rows")]
fn a_cell_write_past_the_view_panics() {
    roomy(&[1.0, 2.0, 3.0], 8).put(3, 0.0);
}

#[test]
#[should_panic(expected = "row 4 is out of bounds for a buffer of 3 rows")]
fn a_tail_write_past_the_view_panics() {
    roomy(&[1.0, 2.0, 3.0], 8).tail_mut(4);
}

#[test]
fn a_reservation_prepares_the_rows_its_commit_rewrites() {
    let mut live = roomy(&[1.0, 2.0, 3.0], 16);
    let at = live.as_ptr();
    let series = live.clone();
    // Appending only: the view stays on the shared allocation.
    live.try_reserve(2).unwrap();
    live.try_reserve_from(3, 2).unwrap();
    assert_eq!(live.as_ptr(), at);
    // Rewriting the last row too: the copy happens here, where it may fail cleanly.
    live.try_reserve_from(2, 1).unwrap();
    let own = live.as_ptr();
    assert_ne!(own, at);
    assert!(live.capacity() >= 6);
    live.set(2, 30.0);
    live.append(&[4.0]);
    assert_eq!((live.as_slice(), live.as_ptr()), (&[1.0, 2.0, 30.0, 4.0][..], own));
    assert_eq!((series.as_slice(), series.as_ptr()), (&[1.0, 2.0, 3.0][..], at));
    // A sole owner prepares in place.
    drop(series);
    let mut sole = roomy(&[1.0, 2.0], 4);
    drop(sole.clone());
    let at = sole.as_ptr();
    sole.try_reserve_from(0, 1).unwrap();
    assert_eq!(sole.as_ptr(), at);
    let mut shared = roomy(&[1.0], 1);
    let other = shared.clone();
    assert!(shared.try_reserve_from(0, usize::MAX).is_err());
    assert_eq!((shared.as_slice(), shared.as_ptr()), (other.as_slice(), other.as_ptr()));
}

#[test]
fn published_rows_are_written_in_place_once_the_other_views_are_gone() {
    let mut live = roomy(&[1.0, 2.0], 8);
    let at = live.as_ptr();
    drop(live.clone());
    drop(live.try_keepalive().unwrap());
    live.set(0, 5.0);
    live.write_at(&[1], |_| 6.0);
    live.append(&[7.0]);
    assert_eq!((live.as_slice(), live.as_ptr()), (&[5.0, 6.0, 7.0][..], at));
    // An untouched position list writes nothing and copies nothing.
    let series = live.clone();
    live.scatter(&[], |_| 0.0);
    live.write_at(&[], |_| 0.0);
    assert_eq!(live.as_ptr(), series.as_ptr());
}

#[test]
fn of_two_views_at_the_end_one_appends_in_place_and_the_other_copies() {
    let mut a = roomy(&[1.0], 8);
    let at = a.as_ptr();
    let mut b = a.clone();
    b.append(&[2.0]);
    a.append(&[3.0]);
    assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0, 2.0][..], at));
    assert_eq!(a.as_slice(), &[1.0, 3.0]);
    assert_ne!(a.as_ptr(), at);
    // The winner stays the one view past the published rows.
    b.set(1, 20.0);
    assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0, 20.0][..], at));
}

/// Two views at one length, replayed step by step (no timing): a truncation gives
/// the end back, so a sibling at the new length wins it and the shortened view's
/// next append copies even though it reserved room before it shortened. A rewrite
/// that must not allocate after its first write therefore shortens last
/// (`StrBuffer::set_last`).
#[test]
fn a_truncation_gives_the_end_to_a_sibling_at_its_new_length() {
    let mut a = roomy(&[1.0, 2.0], 8);
    let at = a.as_ptr();
    let mut b = a.clone();
    a.append(&[3.0, 4.0]);
    a.try_reserve_from(2, 2).unwrap();
    assert!(a.is_reserved_from(2, 2));
    a.truncate(2);
    b.append(&[5.0, 6.0]);
    assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0, 2.0, 5.0, 6.0][..], at));
    assert!(!a.is_reserved_from(2, 2), "the reservation went with the end");
    a.append(&[7.0, 8.0]);
    assert_ne!(a.as_ptr(), at);
    assert_eq!(a.as_slice(), &[1.0, 2.0, 7.0, 8.0]);
    assert_eq!(b.as_slice(), &[1.0, 2.0, 5.0, 6.0]);
}

#[test]
fn growth_past_the_capacity_reallocates_alone_and_copies_when_shared() {
    let mut alone = roomy(&[1.0, 2.0], 2);
    alone.append(&[3.0]);
    assert_eq!(alone.as_slice(), &[1.0, 2.0, 3.0]);
    assert!(alone.capacity() >= 3);
    let mut shared = roomy(&[1.0, 2.0], 2);
    let at = shared.as_ptr();
    let series = shared.clone();
    shared.append(&[3.0]);
    assert_ne!(shared.as_ptr(), at);
    assert!(shared.capacity() >= 4, "a copy keeps the spare of a grown Vec");
    assert_eq!((series.as_slice(), series.as_ptr()), (&[1.0, 2.0][..], at));
    // The copy is this view's own: the next appends are in place.
    let own = shared.as_ptr();
    shared.append(&[4.0]);
    assert_eq!((shared.as_slice(), shared.as_ptr()), (&[1.0, 2.0, 3.0, 4.0][..], own));
}

#[test]
fn an_empty_append_never_copies() {
    let mut a = roomy(&[1.0], 4);
    let mut b = a.clone();
    a.append(&[2.0]);
    let at = b.as_ptr();
    b.extend_from_slice(&[]);
    b.extend_repeated(0.0, 0);
    assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0][..], at));
    let budget = crate::MemoryBudget::tracked();
    let slab = Buffer::try_slab_with_reservation(vec![1i64, 2], budget.try_reserve(0, "test slab").unwrap()).unwrap();
    let mut range = slab(0..2, false, None).unwrap();
    range.extend_from_slice(&[]);
    assert!(range.is_borrowed());
}

#[test]
fn truncation_narrows_the_view_and_frees_only_unpublished_rows() {
    let mut live = roomy(&[1.0, f64::NAN, 3.0, 4.0], 8);
    assert!(live.has_nan());
    let at = live.as_ptr();
    live.truncate(9);
    assert_eq!(live.len(), 4);
    live.truncate(3);
    assert_eq!(live.known_has_nan(), None, "the dropped row may have held the only NaN");
    live.append(&[5.0]);
    assert_eq!((live.as_slice().len(), live.as_ptr()), (4, at));
    assert_eq!(live.as_slice()[3], 5.0);
    // Rows another view holds are not this view's to overwrite after dropping them.
    let series = live.clone();
    live.truncate(2);
    live.extend_from_slice(&[9.0]);
    assert_ne!(live.as_ptr(), at);
    assert_eq!(series.as_slice()[2..], [3.0, 5.0]);
    assert_eq!(live.as_slice()[2], 9.0);
    // A clean buffer stays known clean; a foreign range just narrows.
    let mut clean = roomy(&[1.0, 2.0], 2);
    assert!(!clean.has_nonfinite());
    clean.truncate(1);
    assert_eq!((clean.known_has_nan(), clean.known_has_nonfinite()), (Some(false), Some(false)));
    let mut dirty = roomy(&[1.0, f64::INFINITY], 2);
    assert!(dirty.has_nonfinite());
    dirty.truncate(1);
    assert_eq!(dirty.known_has_nonfinite(), None);
    let budget = crate::MemoryBudget::tracked();
    let slab = Buffer::try_slab_with_reservation(vec![1i64, 2, 3], budget.try_reserve(0, "test slab").unwrap()).unwrap();
    let mut range = slab(0..3, false, None).unwrap();
    range.truncate(1);
    assert!(range.is_borrowed());
    assert_eq!((range.as_slice(), range.capacity()), (&[1][..], 1));
}

#[test]
fn into_admitted_vec_reuses_the_allocation_only_as_its_sole_owner() {
    let budget = crate::MemoryBudget::tracked();
    {
        let mut res = budget.try_reserve(0, "into_admitted_vec").unwrap();
        let sole = roomy(&[1.0, 2.0], 8);
        let at = sole.as_ptr();
        let (values, hold) = sole.try_into_vec_funded(&mut res, "into_admitted_vec").unwrap();
        assert_eq!((values.as_slice().as_ptr(), values.capacity(), values.as_slice()), (at, 8, &[1.0, 2.0][..]));
        drop((values, hold));
        let mut shared = roomy(&[1.0], 8);
        let series = shared.clone();
        shared.append(&[2.0]);
        let at = shared.as_ptr();
        let (values, hold) = shared.try_into_vec_funded(&mut res, "into_admitted_vec").unwrap();
        assert_ne!(values.as_slice().as_ptr(), at);
        assert_eq!(values.as_slice(), &[1.0, 2.0]);
        drop((values, hold));
        let (series_vec, series_hold) = series.try_into_vec_funded(&mut res, "into_admitted_vec").unwrap();
        assert_eq!(series_vec.as_slice(), &[1.0]);
        drop((series_vec, series_hold));
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
#[should_panic(expected = "cannot reserve column growth")]
fn an_impossible_append_panics_before_writing() {
    let mut bytes = Buffer::from_vec(vec![0u8; 4]);
    bytes.extend_repeated(0, usize::MAX);
}

#[test]
fn string_cells_append_in_place_while_a_view_is_held() {
    let mut live: crate::StrBuffer = ["ab", "c"].into_iter().collect();
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "string growth").unwrap();
    live.prepare_growth(64, 256, false, &mut res).unwrap();
    drop(res);
    let (offsets, data) = (live.buffers().0.as_ptr(), live.buffers().1.as_ptr());
    let series = live.clone();
    live.extend(["def", ""]);
    assert_eq!((live.buffers().0.as_ptr(), live.buffers().1.as_ptr()), (offsets, data));
    // The last cell was appended after the view was taken: rewritten in place.
    live.set_last("xyz!");
    assert_eq!((live.buffers().0.as_ptr(), live.buffers().1.as_ptr()), (offsets, data));
    assert_eq!(live.iter().collect::<Vec<_>>(), ["ab", "c", "def", "xyz!"]);
    // The view's own last cell is one it can read: rewriting it copies.
    let mut forming = series.clone();
    forming.set_last("long");
    assert_eq!(forming.iter().collect::<Vec<_>>(), ["ab", "long"]);
    assert_eq!(series.iter().collect::<Vec<_>>(), ["ab", "c"]);
}

/// Readers on other threads hold snapshots while the live view keeps appending,
/// rewriting its unpublished rows, and publishing new snapshots.
#[test]
fn snapshots_stay_fixed_under_a_concurrent_writer() {
    const ROWS: usize = 20_000;
    let intact = |view: &Buffer<f64>| view.iter().enumerate().all(|(i, &x)| x == i as f64);
    let mut live = roomy(&[], ROWS);
    let at = live.as_ptr();
    let readers: Vec<_> = (0..4).map(|_| {
        let (send, receive) = std::sync::mpsc::channel::<Buffer<f64>>();
        let handle = std::thread::spawn(move || {
            let mut held = Vec::new();
            for view in receive {
                held.push(view);
                assert!(held.iter().all(intact), "a snapshot changed");
            }
            held.len()
        });
        (send, handle)
    }).collect();
    for i in 0..ROWS {
        live.append(&[-1.0]);
        live.set(i, i as f64); // the forming row: appended after the last snapshot
        if i % 499 == 0 {
            for (send, _) in &readers { send.send(live.clone()).unwrap(); }
        }
    }
    assert_eq!(live.as_ptr(), at, "appends and forming-row writes never copied");
    for (send, handle) in readers {
        drop(send);
        assert_eq!(handle.join().unwrap(), ROWS.div_ceil(499));
    }
    assert!(intact(&live));
}

/// Views of equal length race for the end of one allocation from many threads:
/// exactly one wins it in place, and every view keeps its own rows.
#[test]
fn racing_appenders_never_share_a_written_row() {
    for round in 0..200 {
        let base = roomy(&[0.0; 8], 4096);
        let at = base.as_ptr() as usize;
        let start = std::sync::Arc::new(std::sync::Barrier::new(4));
        let handles: Vec<_> = (0..4).map(|id| {
            let (mut view, start) = (base.clone(), start.clone());
            std::thread::spawn(move || {
                start.wait();
                for step in 0..64 {
                    view.append(&[(id * 1000 + step) as f64]);
                    if step % 8 == 0 { view.set(8 + step, (id * 1000 + step) as f64); }
                }
                let own = view.as_slice()[8..].iter().enumerate().all(|(step, &x)| x == (id * 1000 + step) as f64);
                (own && view.len() == 72, view.as_ptr() as usize == at)
            })
        }).collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(results.iter().all(|r| r.0), "round {round}: a view lost its own rows");
        assert!(results.iter().filter(|r| r.1).count() <= 1, "round {round}: two views kept the same end");
        assert_eq!(base.as_slice(), &[0.0; 8]);
    }
}

#[test]
fn a_run_of_appends_holds_the_end_and_gives_the_rest_back() {
    let mut live = roomy(&[1.0, 2.0], 8);
    let at = live.as_ptr();
    let series = live.clone();
    assert!(!live.has_nan());
    live.extend([3.0, f64::NAN]);
    assert_eq!((live.len(), live.as_ptr(), live.known_has_nan()), (4, at, None));
    // The unused end is free again: the next append is in place, and a view of
    // this moment can win it just the same.
    live.append(&[5.0]);
    let mut later = live.clone();
    later.extend([6.0]);
    assert_eq!((live.as_ptr(), later.as_ptr(), later.len()), (at, at, 6));
    // Past the capacity a run moves onto its own copy once and keeps going.
    live.extend((0..20).map(f64::from));
    assert_ne!(live.as_ptr(), at);
    assert_eq!((live.len(), live.as_slice()[5], live.as_slice()[24]), (25, 0.0, 19.0));
    assert_eq!((series.as_slice(), series.as_ptr(), later.as_slice()[5]), (&[1.0, 2.0][..], at, 6.0));
    // A sole owner grows in place of copying; a full or foreign buffer starts by growing.
    let mut sole = roomy(&[1.0], 1);
    sole.extend([2.0, 3.0, 4.0]);
    assert_eq!(sole.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    let budget = crate::MemoryBudget::tracked();
    let slab = Buffer::try_slab_with_reservation(vec![1i64, 2], budget.try_reserve(0, "test slab").unwrap()).unwrap();
    let mut range = slab(0..2, false, None).unwrap();
    range.extend([]);
    assert!(range.is_borrowed());
    range.extend([3]);
    assert_eq!((range.as_slice(), range.is_borrowed()), (&[1, 2, 3][..], false));
    // A view that lost the end to another appender copies on its first value.
    let mut behind = series.clone();
    behind.extend([9.0]);
    assert_ne!(behind.as_ptr(), at);
    assert_eq!(behind.as_slice(), &[1.0, 2.0, 9.0]);
}
#[test]
fn a_unique_buffer_can_be_shared_from_two_threads() {
    let mut values = Vec::with_capacity(8);
    values.extend([1.0, 2.0, 3.0]);
    let ptr = values.as_ptr();
    let mut buffer = Buffer::from_unique_vec(values);
    buffer.extend_from_slice(&[4.0]);
    assert_eq!(buffer.as_ptr(), ptr);

    let start = std::sync::Barrier::new(2);
    let (snapshot, export) = std::thread::scope(|scope| {
        let a = scope.spawn(|| {
            start.wait();
            buffer.clone()
        });
        let b = scope.spawn(|| {
            start.wait();
            buffer.try_keepalive().unwrap()
        });
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_eq!(snapshot.as_ptr(), ptr);
    assert_eq!(&*snapshot, &[1.0, 2.0, 3.0, 4.0]);
    buffer.put(1, 9.0);
    assert_ne!(buffer.as_ptr(), ptr);
    drop(snapshot);
    // SAFETY: the export owns the allocation and retains the original four rows.
    assert_eq!(unsafe { std::slice::from_raw_parts(ptr, 4) }, &[1.0, 2.0, 3.0, 4.0]);
    drop(export);
}
