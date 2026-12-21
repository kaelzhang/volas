//! Public boundary contract tests for DLPack export buffer preparation and
//! `MemoryBudget` accounting (native `dlpack_tensor` unit tests live inside
//! `src/dlpack_tensor.rs`, without `#[path]` private source inclusion).

mod support;

use support::{ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed};
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::{Buffer, Column, ColumnView, Validity};

fn build_dlpack_f64_buffer(len: usize, fill: f64, budget: &MemoryBudget) -> volas_core::Result<Buffer<f64>> {
    let mut res = budget.try_reserve(0, "DLPack copy cells")?;
    let mut vec = try_alloc_exact_vec::<f64>(len, &mut res, "DLPack copy cells")?;
    vec.resize(len, fill);
    let bytes = (vec.capacity() * std::mem::size_of::<f64>()) as u64;
    let carved = res.carve_retained(bytes, "DLPack copy cells")?;
    Buffer::try_from_vec_with_reservation(vec, carved)
}

#[test]
fn dlpack_copy_buffer_preparation_enforces_exact_cap_boundary() {
    const LEN: usize = 256;
    let track = MemoryBudget::tracked_with_quantum(1);
    let buf = build_dlpack_f64_buffer(LEN, 7.0, &track).unwrap();
    let peak = track.report().peak_reserved_bytes;
    assert_eq!(buf.len(), LEN);
    drop(buf);
    assert_eq!(track.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&track, peak);

    let exact = ar7_capped_budget_with_quantum(peak, 1);
    let exact_buf = build_dlpack_f64_buffer(LEN, 7.0, &exact).unwrap();
    assert_eq!(exact_buf.len(), LEN);
    drop(exact_buf);
    assert_eq!(exact.report().reserved_bytes, 0);
    assert_ar7_cap_bounded(&exact);
    assert_ar7_reclaimed(&exact, peak);

    let tight = ar7_capped_budget_with_quantum(peak - 1, 1);
    let err = build_dlpack_f64_buffer(LEN, 7.0, &tight).unwrap_err();
    assert!(tight.is_explicit_cap_refusal(&err));
    assert!(tight.report().refusal_count >= 1);
    assert_eq!(tight.report().reserved_bytes, 0);
}

#[test]
fn dlpack_column_view_buffer_stays_reclaimed_after_drop() {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let buf = build_dlpack_f64_buffer(64, 3.25, &budget).unwrap();
    let col = Column::from_f64_buffer(buf, Validity::dense()).unwrap();
    let ColumnView::F64(slice, _) = col.view() else {
        panic!("expected f64 column");
    };
    assert_eq!(slice.len(), 64);
    assert_eq!(slice[0], 3.25);
    drop(col);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_ar7_reclaimed(&budget, (64 * std::mem::size_of::<f64>()) as u64);
}
