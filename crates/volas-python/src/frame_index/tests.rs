use super::*;
use pyo3::exceptions::PyMemoryError;

#[test]
fn rows_and_columns_transfer_shared_storage_to_the_result() {
    use volas_core::index::Label;
    use volas_directive::LiveFrame;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let values = [2., 3., 5., 7., 11.];
        let labels = [10_i64, 11, 20, 40, 45];
        let mut source = MemoryBudget::tracked_with_quantum(1);
        let data = DataFrame::new(
            vec!["price".into(), "volume".into()],
            vec![Column::f64(values.to_vec()), Column::i32(vec![1; values.len()])],
            Some(Index::new(None, IndexKind::Int64(labels.to_vec().into())).unwrap()),
        ).unwrap();
        let parent = PyDataFrame::from_live(LiveFrame::new_in_budget(data, &mut source).unwrap());
        let select = |budget: &mut MemoryBudget| {
            let cols = fund_positions(&[0], "selected column positions", budget)?;
            select_2d(
                py, &parent, &parent.read().unwrap(), RowAxis::Rows(RowSel::range(0, values.len())),
                ColumnAxis::Projection(cols), budget,
            )
        };
        let before = source.report().reserved_bytes;
        let mut refused = volas_core::test_support::ar7_capped_budget_with_quantum(0, 1);
        assert!(select(&mut refused).unwrap_err().is_instance_of::<PyMemoryError>(py));
        assert_eq!(source.report().reserved_bytes, before);
        assert_eq!(refused.report().reserved_bytes, 0);
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let child = select(&mut budget).unwrap();
        drop(parent);
        {
            let child = child.bind(py).cast::<PyDataFrame>().unwrap().borrow();
            assert_eq!(child.inner.frame().column("price").unwrap().as_f64().unwrap(), &values);
            for (row, label) in labels.into_iter().enumerate() {
                assert_eq!(child.inner.frame().index().label_at(row), Label::I64(label));
            }
        }
        drop(child);
        assert_eq!(budget.report().reserved_bytes, 0);
    });
}

#[test]
fn assign_columns_returns_memory_error_when_allocator_refuses() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1003usize;
        let mut df = PyDataFrame::plain(
            DataFrame::new(
                vec!["a".into(), "b".into()],
                vec![Column::i64(vec![0; n]), Column::i64(vec![0; n])],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let mut budget = MemoryBudget::tracked();
        let raw_positions: Vec<usize> = (0..n).collect();
        let positions = fund_positions(&raw_positions, "cell-write positions", &mut budget).unwrap();
        let cols = fund_positions(&[0, 1], "selected column positions", &mut budget).unwrap();
        let val = 9i64.into_pyobject(py).unwrap().into_any();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || df.assign_columns(AssignmentColumns::Many(cols), positions, &val, &mut budget),
        );
        assert!(fired, "expected assign_columns positions clone to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));
    });
}

#[test]
fn period_rows_returns_stride_without_allocating_position_vector() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1003usize;
        let base = 1_735_689_600_000_000_000i64; // 2025-01-01T00:00:00Z
        let ts: Vec<i64> = (0..n as i64).map(|i| base + i * 1_000_000_000).collect();
        let index = Index::new(None, IndexKind::Datetime(ts.into(), volas_core::Tz::Utc)).unwrap();
        let labels = Labels::whole(&index);
        let key = "2025".into_pyobject(py).unwrap().into_any();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || period_rows(&key, &labels, &mut MemoryBudget::tracked()),
        );
        assert!(!fired, "monotonic datetime index period_rows must not allocate a positions Vec");
        assert!(matches!(res, Ok(Some(RowSel::Stride(_) | RowSel::Contiguous(_)))));
    });
}

#[test]
fn iloc_position_list_returns_memory_error_when_allocator_refuses() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 5003usize;
        // A list with a declared shape must report a fallible reservation
        // error before keeping any partially normalized selector.
        let list = pyo3::types::PyList::new(py, 0..n).unwrap();
        let index = Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || iloc_row_axis_labels_in(list.as_any(), &Labels::whole(&index), false, &mut MemoryBudget::tracked()),
        );
        assert!(fired, "expected iloc position list normalization to hit refusal");
        let Err(err) = res else { panic!("expected MemoryError") };
        assert!(err.is_instance_of::<PyMemoryError>(py));
    });
}

#[test]
fn iloc_selector_positions_stay_charged_through_derive_rows_and_refund_on_drop() {
    use std::mem::size_of;
    use volas_core::VolasError;

    const ROWS: usize = 256;
    const COUNT: usize = ROWS / 2;
    let pos_bytes = (COUNT * size_of::<usize>()) as u128;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64((0..ROWS).map(|i| i as f64).collect())],
            None,
        )
        .unwrap();
        let pf = PyDataFrame::plain(df).unwrap();
        let sel = pyo3::types::PyList::new(py, (0..ROWS).step_by(2)).unwrap();

        // Measure peak through the actual volas-python selector + derive_rows_in path.
        let mut tracked = MemoryBudget::tracked_with_quantum(1);
        let sample_positions = iloc_positions(sel.as_any(), &pf.meta().labels(), &mut tracked).unwrap();
        assert_eq!(sample_positions.len(), COUNT);
        assert_eq!(u128::from(tracked.report().reserved_bytes), pos_bytes);
        let sample_derived = pf
            .derive_rows_in(&pf.read().unwrap(), &RowSel::Positions(sample_positions), &mut tracked)
            .unwrap();
        let derive_peak = tracked.report().peak_reserved_bytes;
        assert!(u128::from(derive_peak) > pos_bytes);
        drop(sample_derived);
        assert_eq!(tracked.report().reserved_bytes, 0);

        // Under a tight cap equal to `derive_peak`, positions stay charged until dropped.
        let mut tight = volas_core::test_support::ar7_capped_budget_with_quantum(derive_peak, 1);
        let positions = iloc_positions(sel.as_any(), &pf.meta().labels(), &mut tight).unwrap();
        assert_eq!(u128::from(tight.report().reserved_bytes), pos_bytes);

        let headroom = (u128::from(derive_peak) - pos_bytes) as usize;
        {
            let mut res = tight.try_reserve(0, "concurrent scratch").unwrap();
            let err =
                try_alloc_exact_vec::<u8>(headroom + 1, &mut res, "concurrent scratch").unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "expected Memory refusal, got {err:?}");
        }
        assert_eq!(u128::from(tight.report().reserved_bytes), pos_bytes);

        let row_sel = RowSel::Positions(positions);
        let derived = pf.derive_rows_in(&pf.read().unwrap(), &row_sel, &mut tight).unwrap();
        assert_eq!(derived.inner.visible_view().height(), COUNT);
        let live_with_positions = u128::from(tight.report().reserved_bytes);
        assert!(live_with_positions >= pos_bytes);

        drop(row_sel);
        assert_eq!(u128::from(tight.report().reserved_bytes), live_with_positions - pos_bytes);
        drop(derived);
        assert_eq!(tight.report().reserved_bytes, 0);
    });
}

#[test]
fn row_at_single_row_frame_admits_via_from_admitted_parts_and_refunds() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let df = DataFrame::new(
            vec!["price".into(), "volume".into()],
            vec![Column::f64(vec![42.5]), Column::i64(vec![100])],
            None,
        )
        .unwrap();

        let mut tight = volas_core::test_support::ar7_capped_budget_with_quantum(0, 1);
        let err = super::accessors::row_at_in(&df, 0, &mut tight).err().unwrap();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(tight.report().reserved_bytes, 0);

        let mut tracked = MemoryBudget::tracked_with_quantum(1);
        let row = super::accessors::row_at_in(&df, 0, &mut tracked).unwrap();
        assert!(tracked.report().reserved_bytes > 0);
        drop(row);
        assert_eq!(tracked.report().reserved_bytes, 0);
    });
}
