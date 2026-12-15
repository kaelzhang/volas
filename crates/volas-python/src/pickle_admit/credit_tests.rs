use super::*;

#[test]
fn admit_open_rejects_extra_record_fields() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let state = PyDict::new(py);
        state
            .set_item("names", PyList::new(py, ["close"]).unwrap())
            .unwrap();
        let col = PyDict::new(py);
        col.set_item("dtype", "float64").unwrap();
        col.set_item(
            "values",
            crate::numpy_array::from_vec(py, vec![1.0_f64]).unwrap(),
        )
        .unwrap();
        col.set_item("na", py.None()).unwrap();
        state
            .set_item("columns", PyList::new(py, [col]).unwrap())
            .unwrap();
        let idx = PyDict::new(py);
        idx.set_item("name", py.None()).unwrap();
        idx.set_item("kind", "datetime").unwrap();
        idx.set_item("tz", py.None()).unwrap();
        idx.set_item(
            "labels",
            crate::numpy_array::from_vec(py, vec![0_i64]).unwrap(),
        )
        .unwrap();
        state.set_item("index", idx).unwrap();
        state.set_item("unexpected", 1_i64).unwrap();

        let spec = AggSpec::default();
        let names = vec!["close".to_string()];
        let dtypes = vec![DType::F64];
        let tf = volas_time::TimeFrame::from_label("1h").unwrap();
        let mut budget = PickleBudget::new();

        let err = FramePlan::admit_open(
            &state,
            &spec,
            &names,
            &dtypes,
            &Tz::Naive,
            tf,
            Some(0),
            &mut budget,
        )
        .err()
        .expect("open time frame record with extra fields must be rejected");
        assert!(
            err.to_string()
                .contains("invalid open time frame record fields"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn inspect_bools_rejects_unaddressable_stride() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let base = np.call_method1("array", (vec![false],)).unwrap();
        let stride_tricks = np.getattr("lib").unwrap().getattr("stride_tricks").unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("shape", (3usize,)).unwrap();
        kwargs.set_item("strides", (1_isize << 62,)).unwrap();
        let strided = stride_tricks
            .call_method("as_strided", (base,), Some(&kwargs))
            .unwrap();

        let err = inspect_bools(&strided)
            .expect_err("unaddressable bool stride must be rejected");
        assert!(
            err.to_string().contains("stride exceeds the addressable range"),
            "unexpected error: {err}"
        );

        let values = crate::numpy_array::from_vec(py, vec![0_i64, 1, 2]).unwrap();
        let col_state = PyTuple::new(
            py,
            [
                PyString::new(py, "int64").into_any(),
                values.into_any(),
                strided,
            ],
        )
        .unwrap();
        let mut budget = PickleBudget::new();
        let err = ColumnPlan::inspect(col_state.as_any(), &mut budget)
            .err()
            .expect("ColumnPlan::inspect must reject unaddressable NA bitmap stride");
        assert!(
            err.to_string().contains("stride exceeds the addressable range"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn failed_resident_admission_preserves_prior_credit_and_releases_temporary_charges() {
    let mut budget = PickleBudget::with_cap(64);
    budget.admit_live(|priced| priced.charge(4, 32, "frame values")).unwrap();
    assert_eq!(budget.committed(), 32);
    let error = budget.admit_live(|priced| {
        priced.charge(2, 16, "state words")?;
        priced.charge(3, 24, "state words")
    }).unwrap_err();
    Python::attach(|py| assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py)));
    assert_eq!(budget.committed(), 32);
    let (_, credit) = budget.admit_transfer(|priced| priced.charge(4, 32, "open bars")).unwrap();
    assert_eq!(budget.committed(), 64);
    drop(credit);
    assert_eq!(budget.committed(), 32);
    budget.finish_live(|credit, ledger| {
        assert_eq!(credit.bytes(), 32);
        drop(credit);
        assert_eq!(ledger.committed(), 0);
        Ok(())
    }).unwrap();
}
