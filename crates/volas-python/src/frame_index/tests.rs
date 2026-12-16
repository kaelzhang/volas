use super::*;
use pyo3::exceptions::PyMemoryError;

#[test]
fn rows_and_columns_transfer_shared_storage_to_the_result() {
    use volas_core::index::Label;
    use volas_directive::LiveFrame;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let values = [2.0, 3.0, 5.0, 7.0, 11.0];
        let labels = [10_i64, 11, 20, 40, 45];
        let parent_bytes = (values.len() * (2 * size_of::<i64>() + size_of::<i32>())) as u64;
        let projection_bytes = (values.len() * 2 * size_of::<i64>()) as u128;
        let selector = size_of::<usize>() as u64;
        // The new schema holds one column descriptor and two copies of its
        // name. Its one-entry directory has four buckets and a control tail.
        let schema_bytes = (size_of::<Column>() + size_of::<String>() + 2 * "price".len()
            + 4 * (size_of::<(String, usize)>() + 1) + 16
            + volas_core::materialization::state::share_bytes::<Vec<String>>()
            + volas_core::materialization::state::share_bytes::<volas_core::SeededHashMap<String, usize>>()) as u64;
        for same_ledger in [true, false] {
            let source_charge = if same_ledger { parent_bytes } else { 0 };
            let exact = source_charge + selector + schema_bytes;
            for cap in [source_charge + parent_bytes + selector, exact - 1, exact] {
                let mut source_budget = MemoryBudget::host_default();
                let mut budget = MemoryBudget::with_cap(Some(cap));
                let data = DataFrame::new(
                    vec!["price".into(), "volume".into()],
                    vec![Column::f64(values.to_vec()), Column::i32(vec![1; values.len()])],
                    Some(Index::new(None, IndexKind::Int64(labels.to_vec().into())).unwrap()),
                ).unwrap();
                let funding = if same_ledger { &mut budget } else { &mut source_budget };
                let parent = PyDataFrame::from_parts(LiveFrame::from_projected_in(data, None, funding).unwrap(), None);
                let child = select_2d(
                    py, &parent, &parent.read().unwrap(), RowAxis::Rows(RowSel::range(0, values.len())),
                    ColumnAxis::Projection(vec![0]), &mut budget,
                );
                if cap < exact {
                    assert!(child.unwrap_err().is_instance_of::<PyMemoryError>(py));
                    assert_eq!(budget.committed(), u128::from(source_charge));
                    assert_eq!(source_budget.committed(), u128::from(parent_bytes - source_charge));
                    assert_eq!(parent.inner.frame().column("price").unwrap().as_f64().unwrap(), &values);
                    continue;
                }
                let child = child.unwrap();
                assert_eq!(budget.committed(), u128::from(source_charge) + projection_bytes);
                assert_eq!(source_budget.committed(), u128::from(parent_bytes - source_charge));
                drop(parent);
                assert_eq!(source_budget.committed(), 0);
                assert_eq!(budget.committed(), projection_bytes);
                {
                    let child = child.bind(py).cast::<PyDataFrame>().unwrap().borrow();
                    let frame = child.inner.frame();
                    assert_eq!(frame.names(), ["price"]);
                    assert_eq!(frame.columns()[0].as_f64().unwrap(), &values);
                    for (row, label) in labels.into_iter().enumerate() {
                        assert_eq!(frame.index().label_at(row), Label::I64(label));
                    }
                }
                drop(child);
                assert_eq!(budget.committed(), 0);
            }
        }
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
        let positions: Vec<usize> = (0..n).collect();
        let val = 9i64.into_pyobject(py).unwrap().into_any();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * std::mem::size_of::<usize>(),
            std::mem::align_of::<usize>(),
            || df.assign_columns(AssignmentColumns::Many(vec![0, 1]), positions, &val, &mut MemoryBudget::host_default().scope()),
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
            || period_rows(&key, &labels),
        );
        assert!(!fired, "monotonic datetime index period_rows must not allocate a positions Vec");
        assert!(matches!(res, Ok(Some(RowSel::Stride(_)))));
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
