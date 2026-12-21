use super::*;

#[test]
fn visible_slice_refusal_preserves_data_capacity_and_budget() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let frame = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((0..8000).map(|i| i as f64).collect())],
            None,
        ).unwrap();
        let options = volas_directive::live::BoundedOptions::new(
            4079,
            volas_directive::live::BoundedLookback::Count(3921),
            volas_compute::IndicatorOptions::default(),
        ).unwrap();
        let live = LiveFrame::new(frame).unwrap()
            .into_bounded_in_budget(options, &mut MemoryBudget::tracked()).unwrap();
        let frame = PyDataFrame::from_live(live);
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let original = frame.inner.frame();
        let identity = original.columns()[0].storage_identity();
        let retained = original.columns().iter().map(Column::allocated_bytes).sum::<u128>()
            + original.index().allocated_bytes();
        let (result, fired) = crate::entry_budget::refuse_next_layout(
            32_632, std::mem::align_of::<f64>(), || frame.data_view(&mut budget),
        );
        assert!(fired);
        assert!(result.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert_eq!(budget.report().reserved_bytes, 0);
        assert_eq!(frame.revision(), 0);
        assert_eq!(
            original.columns().iter().map(Column::allocated_bytes).sum::<u128>()
                + original.index().allocated_bytes(),
            retained
        );
        assert_eq!(original.columns()[0].storage_identity(), identity);
        let visible = frame.data_view(&mut budget).unwrap();
        assert_eq!(visible.columns()[0].as_f64().unwrap()[0], 3921.0);
        let descriptor = size_of::<Column>() as u128;
        assert!(u128::from(budget.report().reserved_bytes) >= 32_632 + descriptor);
        drop(visible);
        drop(frame);
        assert_eq!(budget.report().reserved_bytes, 0);
    });
}

use pyo3::exceptions::PyMemoryError;

#[test]
fn assign_cell_mask_returns_memory_error_when_allocator_refuses() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1003usize;
        let mut df = PyDataFrame::plain(
            DataFrame::new(vec!["a".into()], vec![Column::i64(vec![0; n])], None).unwrap(),
        )
        .unwrap();
        let cond = PyDataFrame::plain(
            DataFrame::new(vec!["a".into()], vec![Column::bool(vec![true; n])], None).unwrap(),
        )
        .unwrap();
        let val = 7i64.into_pyobject(py).unwrap().into_any();

        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || df.assign_cell_mask(&cond, &val),
        );
        assert!(fired, "expected assign_cell_mask positions allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));
    });
}

#[test]
fn assign_row_mask_single_column_avoids_redundant_positions_clone() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 4096usize;
        let mut df_base = PyDataFrame::plain(
            DataFrame::new(vec!["a".into()], vec![Column::i64(vec![0; n])], None).unwrap(),
        )
        .unwrap();
        let base_rows: Vec<usize> = (0..n).collect();
        let (_, _, write_bytes) = crate::entry_budget::measure(|| {
            df_base.write_cells(vec![(0, base_rows, Column::i64(vec![5]))], &mut MemoryBudget::tracked()).unwrap();
        });

        let mut df = PyDataFrame::plain(
            DataFrame::new(vec!["a".into()], vec![Column::i64(vec![0; n])], None).unwrap(),
        )
        .unwrap();
        let mask = vec![true; n];
        let val = 5i64.into_pyobject(py).unwrap().into_any();
        let (res, _, mask_bytes) = crate::entry_budget::measure(|| df.assign_row_mask(&mask, &val, &mut MemoryBudget::tracked()));
        res.unwrap();
        // Only the single positions vector (n * usize) should be added over write_cells;
        // no second redundant clone of positions.
        let extra = mask_bytes.saturating_sub(write_bytes);
        assert!(
            extra < 2 * n * std::mem::size_of::<usize>(),
            "assign_row_mask allocated redundant copy: mask_bytes={mask_bytes}, write_bytes={write_bytes}, extra={extra}"
        );
    });
}
