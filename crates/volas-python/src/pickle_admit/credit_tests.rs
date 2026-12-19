use super::*;
use volas_core::BudgetLedgerHandle;

#[test]
fn a_refused_restore_keeps_the_existing_charge_and_the_transport_reusable() {
    use crate::frame::PyDataFrame;
    use pyo3::exceptions::PyMemoryError;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let data = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![7; 2048])], None).unwrap();
        let source = PyDataFrame::plain(data).unwrap();
        let state = source.pickle_state_in(py, &mut MemoryBudget::tracked()).unwrap();
        let handle = BudgetLedgerHandle::with_cap(512);
        let mut budget = handle.open_budget();
        let held = crate::frame_budget::reserve_in_budget(&mut budget, 1, 64, "test input").unwrap();
        let before = handle.committed();
        let error = PyDataFrame::from_pickle_state(&state, &mut budget).err().unwrap();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(handle.committed(), before);
        drop(held);
        let restored = crate::pickle::_unpickle(py, state.as_any()).unwrap();
        let restored = restored.bind(py).cast::<PyDataFrame>().unwrap().borrow();
        assert_eq!(restored.inner.frame().column("close").unwrap().as_i64().unwrap(), &[7; 2048]);
    });
}

#[test]
fn invalid_bool_stride_leaves_no_debit() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let base = np.call_method1("array", (vec![false],)).unwrap();
        let strides = np.getattr("lib").unwrap().getattr("stride_tricks").unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("shape", (3usize,)).unwrap();
        kwargs.set_item("strides", (1_isize << 62,)).unwrap();
        let mask = strides.call_method("as_strided", (base,), Some(&kwargs)).unwrap();
        let values = crate::numpy_array::from_vec(py, vec![0_i64, 1, 2]).unwrap();
        let state = ("int64", values, mask).into_pyobject(py).unwrap();
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let error = materialize_column(state.as_any(), 3, None, &mut budget).unwrap_err();
        assert!(error.to_string().contains("stride exceeds the addressable range"), "{error}");
        assert_eq!(handle.committed(), 0);
    });
}

#[test]
fn a_missing_datetime_label_is_reported_even_after_duplicate_labels() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let state = PyDict::new(py);
        state.set_item("kind", "datetime").unwrap();
        state.set_item("name", py.None()).unwrap();
        state.set_item("tz", py.None()).unwrap();
        state.set_item("labels", crate::numpy_array::from_vec(
            py, vec![0_i64, 0, volas_core::datetime::NAT],
        ).unwrap()).unwrap();
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let error = read_index(state.as_any(), &mut budget).unwrap_err();
        assert!(error.to_string().contains("NaT"), "{error}");
        assert_eq!(handle.committed(), 0);
    });
}
