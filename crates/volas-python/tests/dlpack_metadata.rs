//! Public boundary contract tests for DLPack export buffer preparation and
//! `MemoryBudget` accounting (native `dlpack_tensor` unit tests live inside
//! `src/dlpack_tensor.rs`, without `#[path]` private source inclusion).

mod support;

use support::{assert_exact_cap_boundary, assert_reclaimed, tracked_budget};
use volas_core::materialization::{AllocPlan, BufferLayout};
use volas_core::{Column, ColumnView};

#[test]
fn dlpack_copy_buffer_preparation_enforces_exact_cap_boundary() {
    const LEN: usize = 256;
    assert_exact_cap_boundary(|budget| {
        let mut plan = AllocPlan::empty();
        let tok = plan.output(BufferLayout::<f64>::new(LEN))?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "DLPack copy cells", LEN)?;
        let mut builder = funded.alloc(tok)?;
        builder.resize(LEN, 7.0);
        let buf = builder.finish()?;
        drop(funded);
        scope.commit();
        Ok(buf)
    });
}

#[test]
fn dlpack_column_view_buffer_stays_reclaimed_after_drop() {
    let (handle, mut budget) = tracked_budget();
    let col = {
        let mut plan = AllocPlan::empty();
        let tok = plan.output(BufferLayout::<f64>::new(64)).unwrap();
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "DLPack copy cells", 64).unwrap();
        let mut builder = funded.alloc(tok).unwrap();
        builder.resize(64, 3.25);
        let buf = builder.finish().unwrap();
        drop(funded);
        scope.commit();
        Column::f64_with(buf.as_slice().to_vec(), volas_core::Validity::dense()).unwrap()
    };
    let ColumnView::F64(slice, _) = col.view() else {
        panic!("expected f64 column");
    };
    assert_eq!(slice.len(), 64);
    assert_eq!(slice[0], 3.25);
    drop(col);
    assert_reclaimed(&handle, 64 * std::mem::size_of::<f64>() as u128);
}
