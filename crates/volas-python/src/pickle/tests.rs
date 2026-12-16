use super::*;

#[test]
fn a_kept_error_reads_back_as_itself() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let roundtrip = |kind: &str, message: &str| -> PyResult<VolasError> {
            let tuple = (kind, message).into_pyobject(py)?.into_any();
            let mut budget = PickleBudget::new();
            crate::pickle_continuation::LostPlan::admit(&tuple, &mut budget)?
                .expect("non-None tuple yields LostPlan")
                .materialize()
        };
        for error in [
            VolasError::ColumnNotFound("c".into()),
            VolasError::DType("d".into()),
            VolasError::UnsupportedDType("u".into()),
            VolasError::Shape("s".into()),
            VolasError::Index("i".into()),
            VolasError::Key("k".into()),
            VolasError::Value("v".into()),
            VolasError::Directive("dir".into()),
            VolasError::Overflow("o".into()),
            VolasError::PrecisionLoss("pl".into()),
            VolasError::InvalidCastValue("icv".into()),
            VolasError::Memory("allocation".into()),
            VolasError::Parse("p".into()),
        ] {
            let (kind, message) = error_state(&error).unwrap();
            assert_eq!(roundtrip(kind, &message).unwrap(), error);
        }
        // an I/O failure is not cacheable and is refused rather than silently rewritten
        let io = VolasError::io(
            &std::io::Error::other("closed"),
            std::path::Path::new("a.csv"),
        );
        assert!(error_state(&io).is_err());
        assert!(roundtrip("bogus", "nope").is_err());
        let removed = roundtrip("safe_rescale_not_applicable", "").unwrap_err();
        assert!(removed
            .to_string()
            .contains("invalid volas pickle: error kind \"safe_rescale_not_applicable\""));
    });
}

#[test]
fn rebind_refuses_cached_column_resolving_to_bare_data_node() {
    crate::entry_budget::initialize();
    Python::attach(|_py| {
        let empty = DataFrame::new(
            vec!["close".into(), "MA:02".into()],
            vec![Column::f64(Vec::new()), Column::f64(Vec::new())],
            None,
        )
        .unwrap();
        let err = rebind(
            &empty,
            "ma:2",
            Some(volas_core::DType::F64),
            volas_compute::IndicatorOptions::default(),
        )
        .unwrap_err();
        assert!(err
            .to_string()
            .contains("the cached column \"ma:2\" is not the directive of that name"));
    });
}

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
            n * size_of::<bool>(), align_of::<bool>(), || df.pickle_state(py),
        );
        assert!(fired && res.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
    });
}
