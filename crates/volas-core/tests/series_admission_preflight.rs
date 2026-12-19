//! Boundary tests for Series/Column unary preflight admission, datetime-to-i64
//! width checks, and coerced float-to-datetime bitmap planning.

use std::ptr::NonNull;
use std::sync::Arc;

use volas_core::datetime::EpochUnit;
use volas_core::{
    Buffer, BudgetLedgerHandle, CastTarget, Column, ColumnView, DType, DatetimeParseErrors,
    FloatNaNMode, RankMethod, Tz, UnaryOp, Validity, VolasError,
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

    let handle = BudgetLedgerHandle::with_cap(1024);
    let mut budget = handle.open_budget();
    let err = col
        .unary_in_budget(UnaryOp::Round { decimals: 0 }, &mut budget)
        .unwrap_err();
    assert_requested_ge(err, values_bytes, "round");
    assert_eq!(handle.report().peak_committed_bytes, 0);

    let handle = BudgetLedgerHandle::with_cap(values_bytes as u64);
    let mut budget = handle.open_budget();
    let err = col
        .unary_in_budget(UnaryOp::Shift { n: 1 }, &mut budget)
        .unwrap_err();
    assert_requested_ge(err, values_bytes + bitmap_bytes, "shift(1)");
    assert_eq!(handle.report().peak_committed_bytes, 0);

    let handle = BudgetLedgerHandle::with_cap(values_bytes as u64);
    let mut budget = handle.open_budget();
    let err = col
        .unary_in_budget(UnaryOp::Diff { n: 1 }, &mut budget)
        .unwrap_err();
    assert_requested_ge(err, values_bytes + bitmap_bytes, "diff(1)");
    assert_eq!(handle.report().peak_committed_bytes, 0);

    let handle = BudgetLedgerHandle::with_cap(values_bytes as u64);
    let mut budget = handle.open_budget();
    let err = col
        .unary_in_budget(
            UnaryOp::Rank {
                method: RankMethod::Average,
                ascending: true,
                pct: false,
            },
            &mut budget,
        )
        .unwrap_err();
    assert_requested_ge(err, values_bytes * 2, "rank");
    assert_eq!(handle.report().peak_committed_bytes, 0);
}

#[test]
fn datetime_cast_to_i64_checks_width_before_sharing_foreign_storage() {
    let backing = Arc::new(vec![1_000_000_000_i64; 1024]);
    let ptr = NonNull::new(backing.as_ptr() as *mut i64).expect("non-null vec");
    let guard: Arc<dyn std::any::Any + Send + Sync> = backing.clone();
    // SAFETY: `backing` stays immutable and alive inside `guard`.
    let buf = unsafe { Buffer::from_foreign(ptr, backing.len(), guard) };
    let dt = Column::from_datetime_buffer(buf, Validity::dense()).expect("datetime col");

    // V-20 / M10: borrowed Datetime -> I64 shares the foreign buffer with zero
    // new allocation and zero budget debit, so a 0-byte cap admits it cleanly.
    let zero_h = BudgetLedgerHandle::with_cap(0);
    let mut zero = zero_h.open_budget();
    let cast = dt
        .astype_in_budget(CastTarget::DType(DType::I64), &mut zero)
        .expect("borrowed datetime->i64 shares foreign storage at zero byte cost");
    let ColumnView::I64(values, _) = cast.view() else {
        panic!("expected I64 column");
    };
    assert!(values.is_borrowed(), "datetime->i64 must share foreign storage");
    assert_eq!(values.as_ptr(), backing.as_ptr());
    assert_eq!(zero_h.report().committed_bytes, 0);
    assert_eq!(zero_h.report().peak_committed_bytes, 0);
}

#[test]
fn to_datetime_coerce_on_float_prices_validity_bitmap_in_preflight() {
    let rows = 4096usize;
    let col = Column::f64((0..rows).map(|i| if i % 7 == 3 { f64::NAN } else { i as f64 }).collect());
    let values_bytes = (rows * 8) as u128;
    let bitmap_bytes = (rows.div_ceil(64) * 8) as u128;

    for unit in [EpochUnit::Nanoseconds, EpochUnit::Seconds] {
        let handle = BudgetLedgerHandle::with_cap(values_bytes as u64);
        let mut budget = handle.open_budget();
        let err = col
            .astype_in_budget(
                CastTarget::Ingest {
                    unit,
                    format: None,
                    tz: &Tz::Utc,
                    errors: DatetimeParseErrors::Coerce,
                    nan_to_na: FloatNaNMode::Preserve,
                },
                &mut budget,
            )
            .unwrap_err();
        assert_requested_ge(err, values_bytes + bitmap_bytes, "to_datetime coerce");
        assert_eq!(handle.report().peak_committed_bytes, 0);
    }
}
