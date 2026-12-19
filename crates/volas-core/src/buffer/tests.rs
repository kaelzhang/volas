use super::*;

#[test]
fn copied_ranges_preserve_absence_facts_and_forget_presence() {
    let owner = Arc::new(vec![1.0, f64::INFINITY, 3.0]);
    let structural = Buffer::from_shared_known_range(Arc::clone(&owner), 0..3, true, None).unwrap();
    assert_eq!(structural.known_has_nan(), Some(false));
    assert_eq!(structural.known_has_nonfinite(), None);
    assert!(structural.has_nonfinite());
    let mut clean = Buffer::from_shared_known_range(Arc::clone(&owner), 2..3, true, Some(InputFact::Bounded)).unwrap();
    assert_eq!(clean.known_has_nonfinite(), Some(false));
    clean.set(0, f64::NEG_INFINITY);
    assert_eq!(clean.known_has_nonfinite(), Some(true));
    assert_eq!(owner[2], 3.0);
    let selected = structural.slice(2, 3).unwrap();
    assert_eq!(selected.known_has_nonfinite(), None);
    assert!(!selected.has_nonfinite());
    assert!(Buffer::from_shared_known_range(owner, 0..4, false, None).is_none());
}

#[test]
fn immutable_and_foreign_ranges_keep_distinct_computation_facts() {
    let mut foreign = borrowed(vec![1.0, f64::INFINITY]);
    assert!(foreign.has_nonfinite());
    assert_eq!(foreign.known_has_nonfinite(), None);
    assert_eq!(foreign.clone().known_has_nonfinite(), None);
    foreign.set(1, 2.0);
    assert!(!foreign.has_nonfinite());
    assert_eq!(foreign.known_has_nonfinite(), Some(false));
    let owner = Arc::new(vec![1.0, f64::NEG_INFINITY, 3.0]);
    let clean = Buffer::from_shared_range(owner.clone(), 2..3).unwrap();
    assert!(!clean.has_nonfinite());
    assert_eq!(clean.known_has_nonfinite(), Some(false));
    let dirty = Buffer::from_shared_range(owner, 0..3).unwrap();
    assert!(dirty.has_nonfinite());
    assert_eq!(dirty.known_has_nonfinite(), Some(true));
    assert_eq!(dirty.slice(2, 3).unwrap().known_has_nonfinite(), None);
    assert!(!dirty.has_nan());
}

#[test]
fn computation_facts_follow_every_write_and_leave_nan_validity_alone() {
    let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
    assert_eq!(b.known_has_nonfinite(), None);
    assert!(!b.has_nonfinite());
    assert_eq!(b.known_has_nonfinite(), Some(false));
    b.append(&[f64::INFINITY]);
    assert!(b.has_nonfinite());
    assert!(!b.has_nan());
    b.set(3, 4.0);
    assert_eq!(b.known_has_nonfinite(), None);
    assert!(!b.has_nonfinite());
    let clean = b.clone();
    b.scatter(&[1, 1], |i| if i == 0 { f64::NEG_INFINITY } else { 2.0 });
    assert_eq!(b.known_has_nonfinite(), Some(false));
    b.append_repeated(f64::NEG_INFINITY, 2);
    assert!(b.has_nonfinite());
    assert_eq!(clean.known_has_nonfinite(), Some(false));
    assert_eq!(clean.slice(0, 2).unwrap().known_has_nonfinite(), Some(false));
    b.truncate(4);
    assert_eq!(b.known_has_nonfinite(), None);
    assert!(!b.has_nonfinite());
    let mut f = Buffer::from_vec(vec![1.0f32]);
    assert!(!f.has_nonfinite());
    f.set(0, f32::INFINITY);
    assert!(f.has_nonfinite());
    assert!(!f.has_nan());
}

#[test]
fn shared_ranges_keep_only_their_values_independent_of_owner_writes() {
    let mut owner = Arc::new(vec![9.0, 1.0, 2.0, 8.0]);
    let mut range = Buffer::from_shared_range(Arc::clone(&owner), 1..3).unwrap();
    let old = Arc::downgrade(&owner);
    Arc::make_mut(&mut owner)[1] = 7.0;
    assert_eq!(range.as_slice(), &[1.0, 2.0]);
    assert!(!range.has_nan());
    assert_eq!(range.known_has_nan(), Some(false));
    range.set(0, 3.0);
    assert!(!range.is_borrowed());
    assert_eq!(range.as_slice(), &[3.0, 2.0]);
    assert_eq!(owner.as_slice(), &[9.0, 7.0, 2.0, 8.0]);
    assert!(old.upgrade().is_none());
}

#[test]
fn shared_ranges_validate_bounds_and_keep_exports_alive() {
    let owner = Arc::new(vec![1.0, f64::NAN]);
    assert!(Buffer::from_shared_range(Arc::clone(&owner), 2..2).unwrap().is_empty());
    assert!(Buffer::from_shared_range(Arc::clone(&owner), 2..3).is_none());
    let reversed = std::ops::Range { start: 1, end: 0 };
    assert!(Buffer::from_shared_range(Arc::clone(&owner), reversed).is_none());
    let range = Buffer::from_shared_range(Arc::clone(&owner), 1..2).unwrap();
    assert!(range.has_nan());
    assert_eq!(range.known_has_nan(), Some(true));
    let weak = Arc::downgrade(&owner);
    let export = range.keepalive();
    drop(owner);
    drop(range);
    assert!(weak.upgrade().unwrap()[1].is_nan());
    drop(export);
    assert!(weak.upgrade().is_none());
}

#[test]
fn shared_range_nan_facts_describe_only_the_selected_range() {
    let owner = Arc::new(vec![f64::NAN, 1.0, 2.0]);
    let missing = Buffer::from_shared_range(Arc::clone(&owner), 0..1).unwrap();
    let clean = Buffer::from_shared_range(Arc::clone(&owner), 1..3).unwrap();
    assert_eq!(missing.known_has_nan(), None);
    assert_eq!(clean.known_has_nan(), None);
    assert!(missing.has_nan());
    assert!(!clean.has_nan());
    assert_eq!(missing.clone().known_has_nan(), Some(true));
    assert_eq!(clean.clone().known_has_nan(), Some(false));
    let known = Buffer::from_shared_known_range(owner, 1..2, true, None).unwrap();
    assert_eq!(known.known_has_nan(), Some(false));
}

/// A `Borrowed` buffer that points into `v`'s data, with `v` (as an `Arc`) as
/// the guard keeping it alive — the shape an Arrow import produces.
pub(super) fn borrowed(v: Vec<f64>) -> Buffer<f64> {
    let arc = Arc::new(v);
    let ptr = NonNull::new(arc.as_slice().as_ptr() as *mut f64).unwrap();
    let len = arc.len();
    // SAFETY: `arc` owns the `len` f64 and is moved in as the guard.
    unsafe { Buffer::from_foreign(ptr, len, arc) }
}

#[test]
fn owned_basics() {
    let b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
    assert_eq!(b.len(), 3);
    assert!(!b.is_empty());
    assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
    assert_eq!(&*b, &[1.0, 2.0, 3.0]); // Deref
    assert!(Buffer::<f64>::from_vec(vec![]).is_empty());
    let mut budget = crate::MemoryBudget::tracked();
    let mut scope = budget.scope();
    let mut sink = scope.sink("owned_basics");
    assert_eq!(Buffer::from(vec![1.0]).into_admitted_vec(&mut sink).unwrap().as_slice(), &[1.0]);
    drop(sink);
    scope.commit();
    assert_eq!(format!("{:?}", b), "[1.0, 2.0, 3.0]"); // Debug
    assert_eq!(b, b.clone()); // Clone + PartialEq (Owned)
}

#[test]
fn borrowed_reads_zero_copy() {
    let b = borrowed(vec![1.0, 2.0, 3.0]);
    assert_eq!(b.len(), 3);
    assert!(!b.is_empty());
    assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
    let c = b.clone(); // Clone (Borrowed): shares the guard, no copy
    assert!(c.is_borrowed());
    assert_eq!(c.as_slice(), &[1.0, 2.0, 3.0]);
    assert_eq!(b, c); // PartialEq across two borrowed views
    assert_eq!(format!("{:?}", b), "[1.0, 2.0, 3.0]");
}

#[test]
fn borrowed_write_materialises_cow() {
    let mut b = borrowed(vec![1.0, 2.0]);
    assert!(b.is_borrowed());
    b.extend_from_slice(&[3.0]); // copy-on-write: becomes Owned
    assert!(!b.is_borrowed());
    assert_eq!(b.as_slice(), &[1.0, 2.0, 3.0]);
    // an owned buffer grows in place
    let at = b.as_ptr();
    b.extend_from_slice(&[4.0]);
    assert_eq!((b.as_slice(), b.as_ptr()), (&[1.0, 2.0, 3.0, 4.0][..], at));
    let mut w = borrowed(vec![1.0, 2.0]);
    w.tail_mut(1)[0] = 5.0; // a write copies foreign bytes too
    assert!(!w.is_borrowed());
    assert_eq!(w.as_slice(), &[1.0, 5.0]);
}

#[test]
fn borrowed_into_admitted_vec_copies() {
    let mut budget = crate::MemoryBudget::tracked();
    {
        let mut scope = budget.scope();
        let mut sink = scope.sink("borrowed_copy");
        assert_eq!(borrowed(vec![7.0, 8.0]).into_admitted_vec(&mut sink).unwrap().as_slice(), &[7.0, 8.0]);
        // owned-but-shared into_admitted_vec clones (try_unwrap fails)
        let a = Buffer::from_vec(vec![5.0]);
        let _alias = a.clone();
        assert_eq!(a.into_admitted_vec(&mut sink).unwrap().as_slice(), &[5.0]);
        drop(sink);
        scope.commit();
    }
    assert_eq!(budget.shared_handle().unwrap().report().committed_bytes, 0);
}

// --- the NaN fact: a stale `false` would hide a missing row, so every write
// --- path must leave it either right or unknown.

const NAN: f64 = f64::NAN;

#[test]
fn the_nan_fact_is_computed_once_and_remembered() {
    let b = Buffer::from_vec(vec![1.0; 20]);
    assert_eq!(b.known_has_nan(), None);
    assert!(!b.has_nan());
    assert_eq!(b.known_has_nan(), Some(false));
    let mut v = vec![1.0; 20];
    v[17] = NAN;
    let c = Buffer::from_vec(v);
    assert!(c.has_nan());
    assert_eq!(c.known_has_nan(), Some(true));
    assert!(c.has_nan()); // remembered
    assert!(borrowed(vec![1.0, NAN]).has_nan());
    assert!(!Buffer::from_vec(vec![f32::INFINITY]).has_nan()); // structural NaN validity keeps IEEE infinity
    assert!(Buffer::from_vec(vec![f32::NAN]).has_nan());
}

/// Borrowed bytes conservatively never memoize the NaN fact —
/// and once copied in by a write, the owned copy may remember again.
#[test]
fn a_borrowed_buffer_never_remembers() {
    let arc = Arc::new(vec![NAN, 2.0]);
    let ptr = NonNull::new(arc.as_ptr() as *mut f64).unwrap();
    // SAFETY: `arc` owns the 2 f64 and is the guard.
    let b = unsafe { Buffer::from_foreign(ptr, 2, arc.clone()) };
    assert!(b.has_nan());
    assert_eq!(b.known_has_nan(), None);
    assert!(b.has_nan());
    assert_eq!(b.clone().known_has_nan(), None);
    assert_eq!(b.slice(1, 2).unwrap().known_has_nan(), None);
    let mut owned = b.clone();
    owned.append(&[3.0]); // copied in: owned now, its fact taken from the copy
    assert!(!owned.is_borrowed());
    assert_eq!(owned.known_has_nan(), Some(true));
}

/// A tracked write copies foreign bytes in and learns their fact from the copy —
/// volas's own memory now — so an imported column appended live gets the clean
/// fast path.
#[test]
fn a_tracked_write_learns_the_fact_of_the_foreign_bytes_it_copies() {
    let mut a = borrowed(vec![1.0, 2.0]);
    a.append(&[3.0]);
    assert_eq!(a.known_has_nan(), Some(false));
    let mut r = borrowed(vec![1.0]);
    r.append_repeated(2.0, 2);
    assert_eq!(r.known_has_nan(), Some(false));
    let mut s = borrowed(vec![1.0, 2.0]);
    s.set(0, 5.0);
    assert_eq!(s.known_has_nan(), Some(false));
    let mut n = borrowed(vec![NAN, 2.0]);
    n.set(0, 5.0); // the copy held the NaN being overwritten: forget it
    assert_eq!(n.known_has_nan(), None);
    assert!(!n.has_nan());
    let mut m = borrowed(vec![NAN]);
    m.append(&[1.0]);
    assert_eq!(m.known_has_nan(), Some(true));
}

#[test]
fn an_untracked_write_forgets_the_fact() {
    let mut b = Buffer::from_vec(vec![1.0, 2.0]);
    assert!(!b.has_nan());
    b.tail_mut(0)[0] = NAN;
    assert_eq!(b.known_has_nan(), None);
    assert!(b.has_nan());
    // copy-on-write of a borrowed buffer, too
    let mut f = borrowed(vec![1.0]);
    assert!(!f.has_nan());
    f.extend_from_slice(&[NAN]);
    assert!(f.has_nan());
    let mut r = Buffer::from_vec(vec![1.0]);
    assert!(!r.has_nan());
    r.extend_repeated(NAN, 2);
    assert_eq!(r.known_has_nan(), None);
    assert!(r.has_nan());
    let mut w = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(!w.has_nan());
    w.write_at(&[2, 1, 2], |k| [7.0, NAN, 9.0][k]); // a later repeat wins
    assert_eq!(w.known_has_nan(), None);
    assert_eq!(w.as_slice()[2], 9.0);
    assert!(w.has_nan());
}

#[test]
fn a_clone_carries_the_fact_and_a_write_to_one_side_does_not_leak() {
    let a = Buffer::from_vec(vec![1.0, 2.0]);
    assert!(!a.has_nan());
    let mut b = a.clone();
    assert_eq!(b.known_has_nan(), Some(false));
    b.set(0, NAN); // copy-on-write: `a` keeps its bytes and its fact
    assert!(b.has_nan());
    assert!(!a.has_nan());
    assert_eq!(a.as_slice(), &[1.0, 2.0]);
}

#[test]
fn append_keeps_the_fact() {
    let mut b = Buffer::from_vec(vec![1.0]);
    b.append(&[2.0]);
    assert_eq!(b.known_has_nan(), None); // unknown stays unknown without a NaN
    assert!(!b.has_nan());
    b.append(&[3.0, 4.0]);
    assert_eq!(b.known_has_nan(), Some(false));
    b.append(&[NAN]);
    assert_eq!(b.known_has_nan(), Some(true));
    b.append(&[5.0]);
    assert_eq!(b.known_has_nan(), Some(true));
    let mut u = Buffer::from_vec(vec![1.0]);
    u.append(&[NAN]);
    assert_eq!(u.known_has_nan(), Some(true));
}

#[test]
fn append_repeated_keeps_the_fact() {
    let mut b = Buffer::from_vec(vec![1.0]);
    assert!(!b.has_nan());
    b.append_repeated(2.0, 3);
    assert_eq!(b.known_has_nan(), Some(false));
    b.append_repeated(NAN, 0);
    assert_eq!(b.known_has_nan(), Some(false));
    b.append_repeated(NAN, 2);
    assert_eq!(b.known_has_nan(), Some(true));
    let mut u = Buffer::from_vec(vec![1.0]);
    u.append_repeated(2.0, 1);
    assert_eq!(u.known_has_nan(), None);
    let mut s = Buffer::from_vec(vec![NAN]);
    assert!(s.has_nan());
    s.append_repeated(1.0, 1);
    assert_eq!(s.known_has_nan(), Some(true));
}

#[test]
fn set_keeps_the_fact_where_one_write_decides_it() {
    let mut b = Buffer::from_vec(vec![1.0, 2.0]);
    assert!(!b.has_nan());
    b.set(1, 3.0);
    assert_eq!(b.known_has_nan(), Some(false));
    b.set(0, NAN);
    assert_eq!(b.known_has_nan(), Some(true));
    b.set(0, 1.0); // the only NaN may be gone: forget, never claim either way
    assert_eq!(b.known_has_nan(), None);
    assert!(!b.has_nan());
    let mut u = Buffer::from_vec(vec![NAN, 1.0]);
    u.set(1, 2.0); // unknown stays unknown
    assert_eq!(u.known_has_nan(), None);
    assert!(u.has_nan());
}

#[test]
fn scatter_writes_many_cells_in_place_keeping_the_fact() {
    let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    assert!(!b.has_nan());
    let at = b.as_ptr();
    b.scatter(&[3, 0, 3], |k| [7.0, 8.0, 9.0][k]); // a later repeat wins
    assert_eq!((b.as_slice(), b.as_ptr()), (&[8.0, 2.0, 3.0, 9.0][..], at));
    assert_eq!(b.known_has_nan(), Some(false));
    b.scatter(&[1, 2], |k| if k == 0 { NAN } else { 0.0 });
    assert_eq!(b.known_has_nan(), Some(true));
    b.scatter(&[1], |_| 1.0); // the only NaN may be gone: forget
    assert_eq!(b.known_has_nan(), None);
    let mut f = borrowed(vec![1.0, NAN]); // foreign bytes are copied in first
    f.scatter(&[0], |_| 5.0);
    assert!(!f.is_borrowed());
    assert_eq!(f.known_has_nan(), Some(true));
    assert!(f.has_nan());
}

#[test]
fn scatter_judges_the_fact_by_the_values_a_repeated_position_keeps() {
    // a NaN written and then overwritten at the same position leaves no NaN
    let mut b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(!b.has_nan());
    b.scatter(&[1, 1], |k| [NAN, 5.0][k]);
    assert_eq!(b.as_slice(), &[1.0, 5.0, 3.0]);
    assert_eq!(b.known_has_nan(), Some(false));
    // the other order keeps the NaN
    b.scatter(&[2, 2], |k| [6.0, NAN][k]);
    assert_eq!(b.known_has_nan(), Some(true));
    // over a buffer holding a NaN, numbers written may have removed the last one
    b.scatter(&[2, 0, 2], |k| [NAN, 7.0, 8.0][k]);
    assert_eq!(b.known_has_nan(), None);
    assert!(!b.has_nan());
}

#[test]
fn a_slice_of_a_nan_free_buffer_is_nan_free() {
    let b = Buffer::from_vec(vec![1.0, 2.0, 3.0]);
    assert_eq!(b.slice(0, 2).unwrap().known_has_nan(), None);
    assert!(!b.has_nan());
    let s = b.slice(1, 3).unwrap();
    assert_eq!(s.as_slice(), &[2.0, 3.0]);
    assert_eq!(s.known_has_nan(), Some(false));
    let n = Buffer::from_vec(vec![NAN, 1.0]);
    assert!(n.has_nan());
    let t = n.slice(1, 2).unwrap(); // the NaN may be outside the slice
    assert_eq!(t.known_has_nan(), None);
    assert!(!t.has_nan());
}

#[test]
fn capture_remembers_only_a_complete_owned_pass_over_valid_cells() {
    let valid = crate::Validity::from_valid_iter(2, [true, false]).unwrap();
    let masked = crate::Column::f64_with(vec![1.0, f64::NAN], valid).unwrap();
    let clean = crate::Column::f32(vec![1.0, f32::INFINITY]);
    let dirty = crate::Column::f64(vec![1.0, f64::NAN]);
    let foreign =
        crate::Column::from_f64_buffer(borrowed(vec![1.0, f64::NAN]), crate::Validity::dense())
            .unwrap();
    for (column, expected) in [(&masked, false), (&clean, false), (&dirty, true)] {
        assert!(column.capture_nan_fact(0..1).is_none());
        column.capture_nan_fact(0..2).unwrap()(1);
        assert_eq!(column.known_has_nan(), None);
        let mut observe = column.capture_nan_fact(0..2).unwrap();
        observe(0);
        assert_eq!(column.known_has_nan(), None);
        observe(1);
        assert_eq!(column.known_has_nan(), Some(expected));
    }
    assert!(foreign.capture_nan_fact(0..2).is_none());
    assert_eq!(foreign.known_has_nan(), None);
    assert!(clean.valid_float_facts().has_infinity);
}
