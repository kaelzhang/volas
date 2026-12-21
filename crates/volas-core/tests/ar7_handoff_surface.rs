//! External integration tests verifying the AR7 Step 2 `volas-core` handoff
//! surface, independent `CountingAllocator` live-coverage probes (including
//! wide-frame `row_duplicated_funded` and rehash), M10 excluded producer
//! buffers, M13 escaped `Series`/keepalive cross-ledger release, M14 zero-copy
//! `Datetime -> I64` cast, and strict OOM teardown ordering across crate boundaries.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, FundedStrBuilder, FundedValidityBuilder,
    HeldString, KeepAlive, LeaseBag, MemoryBudget, MemoryHold, ReservationHashMap,
    ReservationHashSet, DEFAULT_QUANTUM_BYTES,
};
use volas_core::column::fold::{ColumnFold, FoldCellValue};
use volas_core::column::CastPlan;
use volas_core::datetime::{Strftime, Strptime};
use volas_core::index::SharedIndex;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed, measure, measure_peak, refuse_nth_allocation, CountingAllocator,
};
use volas_core::{
    Buffer, CastTarget, Column, CombineOp, DType, DataFrame, DatetimeParseErrors, DuplicateKeep,
    Index, IndexKind, MemoryRefusalOrigin, ReductionOptions, Scalar, SliceMode, StrBuffer, Tz,
    Validity, VolasError,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct ProbePayload {
    budget: MemoryBudget,
    observed_on_drop: Arc<AtomicU64>,
}

impl Drop for ProbePayload {
    fn drop(&mut self) {
        self.observed_on_drop
            .store(self.budget.report().reserved_bytes, Ordering::SeqCst);
    }
}

#[test]
fn zero_byte_reservation_allocates_zero_heap_bytes() {
    let budget = ar7_capped_budget_with_quantum(4096, 64);
    let (res, calls, bytes) = measure(|| budget.try_reserve(0, "zero-byte").unwrap());
    assert_eq!(calls, 0);
    assert_eq!(bytes, 0);
    assert_eq!(res.logical_bytes(), 0);
    assert_eq!(res.held_bytes(), 0);
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(DEFAULT_QUANTUM_BYTES, 65_536);
}

#[test]
fn row_duplicated_funded_wide_frame_and_rehash_covered_against_counting_allocator() {
    // Wide frame with many columns and few rows exercises `key_cols` + `seen`
    // (`ReservationHashSet<ColumnIdentity>`) coverage (AR7 §7, AR7-10).
    let ncols = 256usize;
    let nrows = 4usize;
    let src_budget = ar7_tracked_budget();
    let mut names = Vec::with_capacity(ncols);
    let mut cols = Vec::with_capacity(ncols);
    for c in 0..ncols {
        names.push(format!("col_{c}"));
        let mut r = src_budget.try_reserve(nrows as u128 * 8, "wide col").unwrap();
        let mut v = try_alloc_exact_vec::<i64>(nrows, &mut r, "wide col").unwrap();
        v.extend_from_slice(&[c as i64, (c + 1) as i64, c as i64, (c + 2) as i64]);
        let buf = Buffer::try_from_vec_with_reservation(v, r).unwrap();
        cols.push(Column::from_i64_buffer(buf, Validity::dense()).unwrap());
    }
    let frame = DataFrame::try_new_funded(names, cols, None, None, &src_budget).unwrap();

    // 1. Default quantum (64 KiB): peak_reserved_bytes strictly covers entire CountingAllocator peak.
    let default_q_budget = ar7_capped_budget_with_quantum(1 << 20, DEFAULT_QUANTUM_BYTES);
    let (dup_default, live_peak_default) = measure_peak(|| {
        frame
            .row_duplicated_funded(None, DuplicateKeep::First, &default_q_budget)
            .unwrap()
    });
    assert_eq!(dup_default.as_bool().unwrap(), &[false, false, true, false]);
    assert!(
        default_q_budget.report().peak_reserved_bytes >= live_peak_default as u64,
        "default-quantum peak_reserved_bytes ({}) must strictly cover live CountingAllocator peak ({live_peak_default})",
        default_q_budget.report().peak_reserved_bytes
    );
    drop(dup_default);
    assert_ar7_reclaimed(&default_q_budget, live_peak_default as u64);

    // 2. Fine quantum (64 B): measure live peak with CountingAllocator independently of report()
    // (allowing <= 256 B of M20-excluded allocator/mutex bookkeeping control block).
    let op_budget = ar7_capped_budget_with_quantum(1 << 20, 64);
    let (dup, live_peak) = measure_peak(|| {
        frame
            .row_duplicated_funded(None, DuplicateKeep::First, &op_budget)
            .unwrap()
    });
    let report = op_budget.report();
    assert_ar7_cap_bounded(&op_budget);
    assert_eq!(dup.as_bool().unwrap(), &[false, false, true, false]);
    assert!(
        report.peak_reserved_bytes + 256 >= live_peak as u64,
        "peak_reserved_bytes ({}) must cover chargeable live CountingAllocator peak ({live_peak}) on wide frame",
        report.peak_reserved_bytes
    );
    // Scratch (`key_cols`, `seen`, row table) must be dropped & refunded before return.
    assert!(
        report.reserved_bytes < report.peak_reserved_bytes,
        "expected wide-frame scratch to refund before return: reserved={}, peak={}",
        report.reserved_bytes,
        report.peak_reserved_bytes
    );
    drop(dup);
    assert_ar7_reclaimed(&op_budget, report.peak_reserved_bytes);

    // Tight cap smaller than `key_cols` alone must refuse cleanly and roll back to 0.
    let key_cols_min = (ncols * std::mem::size_of::<&Column>()) as u64;
    let tight = ar7_capped_budget_with_quantum(key_cols_min / 2, 64);
    let err = frame
        .row_duplicated_funded(None, DuplicateKeep::First, &tight)
        .unwrap_err();
    assert!(matches!(
        err,
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    // Many unique rows exercise multiple 2x row-table rehashes with simultaneous old+new coverage.
    let many_rows = 300usize;
    let mut r = src_budget.try_reserve(many_rows as u128 * 8, "rehash col").unwrap();
    let mut v = try_alloc_exact_vec::<i64>(many_rows, &mut r, "rehash col").unwrap();
    for i in 0..many_rows {
        v.push((i % 250) as i64);
    }
    let col = Column::from_i64_buffer(
        Buffer::try_from_vec_with_reservation(v, r).unwrap(),
        Validity::dense(),
    )
    .unwrap();
    let tall = DataFrame::try_new_funded(vec!["k".into()], vec![col], None, None, &src_budget)
        .unwrap();

    let rehash_budget = ar7_capped_budget_with_quantum(1 << 20, 64);
    let (res_col, rehash_live_peak) = measure_peak(|| {
        tall.row_duplicated_funded(None, DuplicateKeep::First, &rehash_budget)
            .unwrap()
    });
    let rehash_report = rehash_budget.report();
    assert!(
        rehash_report.peak_reserved_bytes >= rehash_live_peak as u64,
        "rehash peak_reserved_bytes ({}) must cover live peak ({rehash_live_peak})",
        rehash_report.peak_reserved_bytes
    );
    assert_eq!(res_col.as_bool().unwrap().iter().filter(|&&b| b).count(), 50);
    drop(res_col);
    assert_ar7_reclaimed(&rehash_budget, rehash_report.peak_reserved_bytes);
    drop(tall);
    drop(frame);
    assert_ar7_reclaimed(&src_budget, 1);
}

#[test]
fn m10_excluded_producer_and_m14_zero_copy_datetime_to_i64_cast() {
    // Backing slice larger than the explicit cap (1024 B > 256 B cap).
    let backing: Vec<i64> = (0..128).map(|i| 1_700_000_000_000_000_000 + i).collect();
    let ptr = NonNull::new(backing.as_ptr() as *mut i64).unwrap();
    let ka = KeepAlive::try_new((), MemoryHold::empty(), LeaseBag::empty(), "producer").unwrap();
    // SAFETY: `backing` outlives the buffer and is never mutated.
    let buf = unsafe { Buffer::try_from_foreign_excluded(ptr, backing.len(), ka).unwrap() };
    assert!(buf.is_excluded_producer());
    assert_eq!(buf.chargeable_bytes(), 0);

    let tight = ar7_capped_budget_with_quantum(256, 64);
    let mut dt_col = Column::from_datetime_buffer(buf, Validity::dense()).unwrap();
    dt_col.admit_on(&tight, "borrowed dt").unwrap();
    assert_eq!(tight.report().reserved_bytes, 0);

    // M14: Datetime -> I64 cast preserves exact backing pointer with 0 new debit.
    let cast_col = dt_col
        .astype_funded(CastTarget::DType(DType::I64), &tight)
        .unwrap();
    assert_eq!(tight.report().reserved_bytes, 0);
    assert_eq!(cast_col.as_i64().unwrap().as_ptr(), backing.as_ptr());
    assert_eq!(cast_col.as_i64().unwrap()[0], backing[0]);
    drop(cast_col);
    drop(dt_col);
    assert_eq!(tight.report().reserved_bytes, 0);
}

#[test]
fn m13_cross_ledger_series_and_keepalive_escape_keep_b_debited_until_last_drop() {
    let budget_a = ar7_capped_budget_with_quantum(1 << 20, 64);
    let budget_b = ar7_capped_budget_with_quantum(1 << 20, 64);

    let mut r = budget_a.try_reserve(1024, "a values").unwrap();
    let mut vals = try_alloc_exact_vec::<f64>(128, &mut r, "a values").unwrap();
    for i in 0..128 {
        vals.push(i as f64);
    }
    let buf = Buffer::try_from_vec_with_reservation(vals, r).unwrap();
    let col = Column::from_f64_buffer(buf, Validity::dense()).unwrap();
    let frame_a =
        DataFrame::try_new_funded(vec!["px".into()], vec![col], None, None, &budget_a).unwrap();
    let a_reserved = budget_a.report().reserved_bytes;
    assert!(a_reserved >= 1024);

    // Admit onto serving ledger B.
    let mut frame_b = frame_a.try_clone_funded(&budget_b).unwrap();
    frame_b.admit_on(&budget_b, "serving frame").unwrap();
    let b_reserved = budget_b.report().reserved_bytes;
    assert!(b_reserved >= 1024);

    // Extract a Series and an export KeepAlive from frame_b, then drop frame_b.
    let series_b = frame_b.series("px").unwrap();
    let keepalive_b = series_b.data().try_keepalive().unwrap();
    drop(frame_b);
    assert!(
        budget_b.report().reserved_bytes > 0,
        "escaped Series + KeepAlive must keep B debited after DataFrame drop"
    );

    // Drop Series; KeepAlive still holds B's serving lease for the value buffer.
    drop(series_b);
    assert!(
        budget_b.report().reserved_bytes >= 1024,
        "export KeepAlive must keep B's value lease alive after Series drop"
    );

    // Drop KeepAlive -> B refunds cleanly to 0 while A stays debited!
    drop(keepalive_b);
    assert_ar7_reclaimed(&budget_b, 1024);
    assert_eq!(budget_a.report().reserved_bytes, a_reserved);

    drop(frame_a);
    assert_ar7_reclaimed(&budget_a, a_reserved);
}

#[test]
fn handoff_surface_builders_codecs_folds_datetime_and_zero_col_frame() {
    let budget = ar7_capped_budget_with_quantum(1 << 20, 64);

    // 1. FundedStrBuilder + FundedValidityBuilder + HeldString -> Index::with_held_name
    let mut res = budget.try_reserve(256, "builders").unwrap();
    let mut sb = FundedStrBuilder::try_with_capacity(3, 6, &mut res).unwrap();
    sb.try_push("aa").unwrap();
    sb.try_push("").unwrap();
    sb.try_push("bb").unwrap();
    let sbuf: StrBuffer = sb.finish().unwrap();
    let mut vb = FundedValidityBuilder::new(3, &mut res);
    vb.extend([true, false, true]).unwrap();
    let val = vb.finish().unwrap();
    let str_col = Column::from_str_buffer(sbuf, val).unwrap();

    let name_s = try_alloc_exact_string(4, &mut res, "idx name").unwrap();
    let mut name_s = name_s;
    name_s.push_str("rows");
    let cap = name_s.capacity() as u64;
    let carved = res.carve_retained(cap, "idx name").unwrap();
    let held_name = HeldString::try_from_reservation(name_s, carved).unwrap();
    let idx = Index::new_funded(None, IndexKind::Range { start: 0, len: 3 }, &budget)
        .unwrap()
        .with_held_name(Some(held_name))
        .unwrap();
    assert_eq!(idx.name(), Some("rows"));
    let labels = idx.to_i64_labels_funded(&mut res).unwrap();
    assert_eq!(labels, vec![0, 1, 2]);
    drop(labels);

    // 2. Zero-column frame height preservation
    let zero_col = DataFrame::try_new_funded(vec![], vec![], None, Some(5), &budget).unwrap();
    assert_eq!(zero_col.width(), 0);
    assert_eq!(zero_col.height(), 5);
    drop(zero_col);

    // 3. Column & DataFrame record codecs + slice + gather + join_segments + CastPlan
    let mut rec = Vec::new();
    str_col.encode_record_funded(&mut rec, &mut res).unwrap();
    let decoded_col = Column::decode_record_funded(&rec, &budget).unwrap();
    assert_eq!(decoded_col, str_col);
    drop(rec);

    let frame = DataFrame::try_new_funded(
        vec!["s".into()],
        vec![str_col.clone()],
        Some(idx),
        None,
        &budget,
    )
    .unwrap();
    let mut frec = Vec::new();
    frame.encode_record_funded(&mut frec, &mut res).unwrap();
    let decoded_frame = DataFrame::decode_record_funded(&frec, &budget).unwrap();
    assert_eq!(decoded_frame.height(), 3);
    assert_eq!(decoded_frame.names(), &["s".to_string()]);
    drop(frec);
    drop(decoded_frame);

    let sliced = frame
        .slice_rows_funded(0, 2, SliceMode::LiveAppend, &budget)
        .unwrap();
    assert_eq!(sliced.height(), 2);
    drop(sliced);

    let gathered = str_col.gather_funded(&[2, 0], &mut res).unwrap();
    let joined = Column::join_segments_funded(&[(&gathered, 0, 2)], 1, &mut res).unwrap();
    assert_eq!(joined.len(), 2);
    drop(joined);
    drop(gathered);

    let cast_est = CastPlan::for_layout_bytes(DType::I64, 16, false, CastTarget::DType(DType::F64))
        .unwrap();
    assert_eq!(cast_est, 16 * 8);

    // 4. ColumnFold funded
    let mut fold: ColumnFold<String> =
        ColumnFold::new_funded(DType::I64, CombineOp::Sum, ReductionOptions::default(), &budget)
            .unwrap();
    fold.push_funded(
        FoldCellValue::<&str>::Number(Scalar::I64(10)),
        &budget,
        |s, _| Ok(s.to_string()),
    )
    .unwrap();
    fold.push_funded(
        FoldCellValue::<&str>::Number(Scalar::I64(30)),
        &budget,
        |s, _| Ok(s.to_string()),
    )
    .unwrap();
    let fold2 = fold.try_clone_funded(&budget).unwrap();
    let out_fold = fold2.finish_funded(&budget).unwrap();
    assert!(matches!(out_fold, FoldCellValue::Number(Scalar::I64(40))));
    drop(out_fold);
    drop(fold);

    // 5. StrftimeFunded & StrptimeFunded
    let fmt = Strftime::new_funded("%Y-%m-%d", &mut res).unwrap();
    let mut formatted = String::new();
    fmt.format_into_funded(0, &Tz::Utc, &mut formatted, &mut res)
        .unwrap();
    assert_eq!(formatted, "1970-01-01");
    let parser = Strptime::new_funded("%Y-%m-%d", &mut res).unwrap();
    let parsed = parser
        .parse_funded("1970-01-01", &Tz::Utc, DatetimeParseErrors::Raise, &mut res)
        .unwrap();
    assert_eq!(parsed, Some(0));
    drop(parser);
    drop(fmt);

    // 6. ReservationHashMap & ReservationHashSet
    let mut map = ReservationHashMap::<u64, u64>::try_with_capacity(8, &budget, "map").unwrap();
    map.try_insert(1, 42).unwrap();
    assert_eq!(map.get(&1), Some(&42));
    drop(map);
    let mut set = ReservationHashSet::<u64>::try_with_capacity(8, &budget, "set").unwrap();
    assert!(set.try_insert(7).unwrap());
    assert!(!set.try_insert(7).unwrap());
    drop(set);

    // 7. SharedIndex::try_new_funded
    let si = SharedIndex::try_new_funded(Index::positional(2).unwrap()).unwrap();
    assert_eq!(si.len(), 2);
    drop(si);

    drop(frame);
    drop(decoded_col);
    drop(str_col);
    drop(res);
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn injected_oom_destroys_payload_before_refunding_across_crate_boundary() {
    let budget = ar7_capped_budget_with_quantum(4096, 64);

    // KeepAlive::try_from_reservation OOM: payload drops while ledger still debited.
    let res = budget.try_reserve(128, "ka oom").unwrap();
    let observed = Arc::new(AtomicU64::new(0));
    let payload = ProbePayload {
        budget: budget.clone(),
        observed_on_drop: Arc::clone(&observed),
    };
    let (out, fired) = refuse_nth_allocation(1, || {
        KeepAlive::try_from_reservation(payload, res, LeaseBag::empty(), "ka oom")
    });
    assert!(fired);
    assert!(matches!(
        out,
        Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));
    assert_eq!(observed.load(Ordering::SeqCst), 128);
    assert_eq!(budget.report().reserved_bytes, 0);

    // Buffer::try_from_vec_with_reservation OOM: returns Allocator failure & 0 leaked debit.
    let mut res = budget.try_reserve(256, "buf oom").unwrap();
    let vec = try_alloc_exact_vec::<u64>(32, &mut res, "buf oom").unwrap();
    let (out, fired) = refuse_nth_allocation(1, || {
        Buffer::try_from_vec_with_reservation(vec, res)
    });
    assert!(fired);
    assert!(matches!(
        out,
        Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
}
