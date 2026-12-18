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
        let mut source = MemoryBudget::host_default();
        let data = DataFrame::new(
            vec!["price".into(), "volume".into()],
            vec![Column::f64(values.to_vec()), Column::i32(vec![1; values.len()])],
            Some(Index::new(None, IndexKind::Int64(labels.to_vec().into())).unwrap()),
        ).unwrap();
        let parent = PyDataFrame::from_live(LiveFrame::new_in(data, &mut source).unwrap());
        let select = |budget: &mut MemoryBudget| {
            let cols = fund_positions(&[0], "selected column positions", budget)?;
            select_2d(
                py, &parent, &parent.read().unwrap(), RowAxis::Rows(RowSel::range(0, values.len())),
                ColumnAxis::Projection(cols), budget,
            )
        };
        let before = source.committed();
        let mut refused = MemoryBudget::with_cap(Some(0));
        assert!(select(&mut refused).unwrap_err().is_instance_of::<PyMemoryError>(py));
        assert_eq!(source.committed(), before);
        assert_eq!(refused.committed(), 0);
        let mut budget = MemoryBudget::host_default();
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
        assert_eq!(budget.committed(), 0);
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
        let mut budget = MemoryBudget::host_default();
        let raw_positions: Vec<usize> = (0..n).collect();
        let positions = fund_positions(&raw_positions, "cell-write positions", &budget).unwrap();
        let cols = fund_positions(&[0, 1], "selected column positions", &budget).unwrap();
        let val = 9i64.into_pyobject(py).unwrap().into_any();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || df.assign_columns(AssignmentColumns::Many(cols), positions, &val, &mut budget.scope()),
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
            || period_rows(&key, &labels, &MemoryBudget::host_default()),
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
            || iloc_row_axis_labels_in(list.as_any(), &Labels::whole(&index), false, &mut MemoryBudget::host_default()),
        );
        assert!(fired, "expected iloc position list normalization to hit refusal");
        let Err(err) = res else { panic!("expected MemoryError") };
        assert!(err.is_instance_of::<PyMemoryError>(py));
    });
}
