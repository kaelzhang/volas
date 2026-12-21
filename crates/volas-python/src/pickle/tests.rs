use super::*;

#[test]
fn column_and_index_state_return_memory_error_on_allocator_refusal() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1024;
        let col = Column::from_i64_buffer(
            volas_core::Buffer::from_vec(vec![1; n]),
            volas_core::Validity::from_valid_iter(n, std::iter::repeat_n(false, n)).unwrap(),
        )
        .unwrap();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<bool>(), align_of::<bool>(), || column_state(py, &col),
        );
        assert!(fired && res.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        for kind in [
            IndexKind::Int64((0..n as i64).collect::<Vec<_>>().into()),
            IndexKind::Datetime((0..n as i64).collect::<Vec<_>>().into(), Tz::Naive),
        ] {
            let idx = Index::new(None, kind).unwrap();
            let (res, fired) = crate::entry_budget::refuse_next_layout(
                n * size_of::<i64>(), align_of::<i64>(), || index_state(py, &idx),
            );
            assert!(fired && res.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        }
    });
}

#[test]
fn pickle_state_returns_memory_error_on_allocator_refusal() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1024;
        let col = Column::from_i64_buffer(
            volas_core::Buffer::from_vec(vec![1; n]),
            volas_core::Validity::from_valid_iter(n, std::iter::repeat_n(false, n)).unwrap(),
        )
        .unwrap();
        let df = PyDataFrame::plain(DataFrame::new(vec!["a".into()], vec![col], None).unwrap()).unwrap();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<bool>(), align_of::<bool>(), || df.pickle_state_in(py, &mut MemoryBudget::tracked()),
        );
        assert!(fired && res.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
    });
}

#[test]
fn pickle_state_prices_shared_columns_per_allocated_array() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let nrows = 4096;
        let shared = Column::f64(vec![0.0; nrows]);
        let names = (0..8).map(|i| format!("col_{i}")).collect();
        let cols = vec![shared; 8];
        let df = PyDataFrame::plain(DataFrame::new(names, cols, None).unwrap()).unwrap();
        // 1 column is 32 KiB, 8 fresh NumPy arrays are 256 KiB; a 128 KiB cap must refuse.
        let mut tight = MemoryBudget::with_cap(128 * 1024);
        let err = df
            .pickle_state_in(py, &mut tight)
            .expect_err("shared columns must be priced per allocated array");
        assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py), "{err}");
    });
}
