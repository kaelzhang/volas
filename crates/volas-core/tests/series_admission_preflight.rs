//! Boundary tests for Series/Column unary preflight admission, datetime-to-i64
//! width checks, and coerced float-to-datetime bitmap planning.

use std::ptr::NonNull;
use std::sync::Arc;

use volas_core::datetime::EpochUnit;
use volas_core::test_support::assert_ar7_cap_bounded;
use volas_core::{
    Buffer, CastTarget, Column, ColumnView, DType, DatetimeParseErrors, FloatNaNMode,
    MemoryBudget, RankMethod, Tz, UnaryOp, Validity, VolasError,
};

fn assert_requested_ge(err: VolasError, expected_min: u128, label: &str) {
    match err {
        VolasError::Memory(failure) => {
            assert!(
                failure.requested_bytes >= expected_min,
                "{label}: expected requested_bytes >= {expected_min}, got {} ({})",
                failure.requested_bytes,
                failure.message
            );
        }
        other => panic!("{label}: expected Memory error, got {other:?}"),
    }
}

#[test]
fn unary_preflight_prices_round_shift_diff_and_rank_peaks() {
    let rows = 4096usize;
    let col = Column::f64((0..rows).map(|i| i as f64 * 0.5).collect());
    let values_bytes = (rows * 8) as u128;
    let bitmap_bytes = (rows.div_ceil(64) * 8) as u128;

    let budget = MemoryBudget::with_cap_and_quantum(1024, 1);
    let err = col
        .unary_funded(UnaryOp::Round { decimals: 0 }, &budget)
        .unwrap_err();
    assert_requested_ge(err, values_bytes, "round");
    assert_eq!(budget.report().peak_reserved_bytes, 0);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);

    // weaken-guard: allow AR7-19 shift_funded and diff_funded reserve values then bitmap progressively and roll back to 0 on cap refusal
    let budget = MemoryBudget::with_cap_and_quantum(values_bytes as u64, 1);
    let err = col
        .unary_funded(UnaryOp::Shift { n: -1 }, &budget)
        .unwrap_err();
    assert_requested_ge(err, bitmap_bytes, "shift(-1)");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    let exact_shift = MemoryBudget::with_cap_and_quantum((values_bytes + bitmap_bytes) as u64, 1);
    let shifted = col.unary_funded(UnaryOp::Shift { n: -1 }, &exact_shift).unwrap();
    assert_eq!(exact_shift.report().reserved_bytes, (values_bytes + bitmap_bytes) as u64);
    drop(shifted);
    assert_eq!(exact_shift.report().reserved_bytes, 0);

    let budget = MemoryBudget::with_cap_and_quantum(values_bytes as u64, 1);
    let err = col
        .unary_funded(UnaryOp::Diff { n: -1 }, &budget)
        .unwrap_err();
    assert_requested_ge(err, bitmap_bytes, "diff(-1)");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    let exact_diff = MemoryBudget::with_cap_and_quantum((values_bytes + bitmap_bytes) as u64, 1);
    let diffed = col.unary_funded(UnaryOp::Diff { n: -1 }, &exact_diff).unwrap();
    assert_eq!(exact_diff.report().reserved_bytes, (values_bytes + bitmap_bytes) as u64);
    drop(diffed);
    assert_eq!(exact_diff.report().reserved_bytes, 0);

    let budget = MemoryBudget::with_cap_and_quantum(values_bytes as u64, 1);
    let err = col
        .unary_funded(
            UnaryOp::Rank {
                method: RankMethod::Average,
                ascending: true,
                pct: false,
            },
            &budget,
        )
        .unwrap_err();
    assert_requested_ge(err, values_bytes * 2, "rank");
    assert_eq!(budget.report().peak_reserved_bytes, 0);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
}

#[test]
fn datetime_cast_to_i64_checks_width_before_sharing_foreign_storage() {
    let backing = Arc::new(vec![1_000_000_000_i64; 1024]);
    let ptr = NonNull::new(backing.as_ptr() as *mut i64).expect("non-null vec");
    let keepalive = volas_core::budget::KeepAlive::try_new(
        backing.clone(),
        volas_core::MemoryHold::empty(),
        volas_core::budget::LeaseBag::empty(),
        "test foreign",
    )
    .unwrap();
    // SAFETY: `backing` stays immutable and alive inside `keepalive`.
    let buf = unsafe { Buffer::try_from_foreign_excluded(ptr, backing.len(), keepalive).unwrap() };
    let dt = Column::from_datetime_buffer(buf, Validity::dense()).expect("datetime col");

    // V-20 / M10 / M14: borrowed Datetime -> I64 shares the foreign buffer with zero
    // new allocation and zero budget debit, so a 0-byte cap admits it cleanly.
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    let cast = dt
        .astype_funded(CastTarget::DType(DType::I64), &zero)
        .expect("borrowed datetime->i64 shares foreign storage at zero byte cost");
    let ColumnView::I64(values, _) = cast.view() else {
        panic!("expected I64 column");
    };
    assert!(values.is_borrowed(), "datetime->i64 must share foreign storage");
    assert_eq!(values.as_ptr(), backing.as_ptr());
    assert_eq!(zero.report().reserved_bytes, 0);
    assert_eq!(zero.report().peak_reserved_bytes, 0);
}

#[test]
fn to_datetime_coerce_on_float_prices_validity_bitmap_in_preflight() {
    let rows = 4096usize;
    let col = Column::f64((0..rows).map(|i| if i % 7 == 3 { f64::NAN } else { i as f64 }).collect());
    let values_bytes = (rows * 8) as u128;
    let bitmap_bytes = (rows.div_ceil(64) * 8) as u128;

    for unit in [EpochUnit::Nanoseconds, EpochUnit::Seconds] {
        let budget = MemoryBudget::with_cap_and_quantum(values_bytes as u64, 1);
        let err = col
            .astype_funded(
                CastTarget::Ingest {
                    unit,
                    format: None,
                    tz: &Tz::Utc,
                    errors: DatetimeParseErrors::Coerce,
                    nan_to_na: FloatNaNMode::Preserve,
                },
                &budget,
            )
            .unwrap_err();
        assert_requested_ge(err, values_bytes + bitmap_bytes, "to_datetime coerce");
        assert_eq!(budget.report().peak_reserved_bytes, 0);
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
    }
}
