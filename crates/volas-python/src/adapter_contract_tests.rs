use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::{Column, DataFrame, MemoryBudget};
use volas_directive::live::LiveFrame;

use crate::errors::{io_pyerr, pyerr};
use crate::frame::PyDataFrame;

fn init_python() {
    crate::entry_budget::initialize();
    Python::attach(|py| crate::ensure_test_volas_rs(py).unwrap());
}

fn frame(columns: &[(&str, Column)]) -> DataFrame {
    DataFrame::new(
        columns.iter().map(|(name, _)| (*name).to_owned()).collect(),
        columns.iter().map(|(_, column)| column.clone()).collect(),
        None,
    ).unwrap()
}

#[test]
fn lookup_and_directive_inputs_have_distinct_exception_categories() {
    init_python();
    Python::attach(|py| {
        let mut table = PyDataFrame::plain(frame(&[("close", Column::i64(vec![1, 2, 3]))])).unwrap();
        let direct = table.get_column(py, "absent").unwrap_err();
        assert!(direct.is_instance_of::<PyKeyError>(py));

        let error = table.exec(py, "ema:2@absent", None, None, "propagate", true, "observations")
            .unwrap_err();
        let directive_value = py.import("volas.errors").unwrap().getattr("DirectiveValueError").unwrap();
        assert!(error.value(py).is_instance(&directive_value).unwrap());
        assert!(error.to_string().contains("absent"));

        let wrong_dtype = PyList::new(py, ["text"]).unwrap();
        let error = table.isin(py, wrong_dtype.as_any()).err().unwrap();
        let dtype = py.import("volas.errors").unwrap().getattr("DTypeError").unwrap();
        assert!(error.is_instance_of::<PyTypeError>(py));
        assert!(error.value(py).is_instance(&dtype).unwrap());
    });
}

#[test]
fn io_error_keeps_the_os_subclass_and_path() {
    init_python();
    Python::attach(|py| {
        let error = volas_io::IoError::Io {
            path: Some(std::path::PathBuf::from("quotes.csv")),
            source: std::io::Error::from_raw_os_error(2),
        };
        let error = io_pyerr(error);
        assert!(error.is_instance_of::<PyFileNotFoundError>(py));
        let value = error.value(py);
        assert_eq!(value.getattr("errno").unwrap().extract::<i32>().unwrap(), 2);
        assert_eq!(value.getattr("filename").unwrap().extract::<String>().unwrap(), "quotes.csv");
    });
}

#[test]
fn callback_failure_cancels_cache_publication_and_preserves_a_previous_view() {
    init_python();
    Python::attach(|py| {
        let mut budget = MemoryBudget::host_default();
        let mut table = PyDataFrame::from_live(LiveFrame::new_in(
            frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))]), &mut budget,
        ).unwrap());
        let name = "ma:2";
        let refuse = |_: &volas_core::Series| Err::<(), _>(PyMemoryError::new_err("result refused"));
        let revision = table.revision();
        let bytes = budget.committed();
        let error = table.read_column_object_with(name, &mut budget, refuse).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert!(!table.__contains__(PyString::new(py, name).as_any()));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.committed(), bytes);

        let prior = table.read_column_object_in(name, &mut budget).unwrap();
        table.append_rows_in(&frame(&[("close", Column::f64(vec![32.]))]), &mut budget).unwrap();
        let revision = table.revision();
        let bytes = budget.committed();
        let mut presented = None;
        let error = table.read_column_object_with(name, &mut budget, |series| {
            presented = Some(series.clone());
            refuse(series)
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(presented.unwrap().data().get_f64(4), 24.);
        assert_eq!(budget.committed(), bytes);
        assert!(table.read().is_err());
        assert_eq!(prior.borrow(py).inner.data().get_f64(3), 12.);
        let fresh = table.read_column_object_in(name, &mut budget).unwrap();
        assert_eq!(fresh.borrow(py).inner.data().get_f64(4), 24.);
        assert_eq!(prior.borrow(py).inner.len(), 4);
    });
}

#[test]
fn failed_refresh_preserves_all_cached_values_and_the_revision() {
    init_python();
    Python::attach(|py| {
        let mut budget = MemoryBudget::host_default();
        let mut table = PyDataFrame::from_live(LiveFrame::new_in(frame(&[
            ("close", Column::i64(vec![1, 2, 3, 4])),
            ("open", Column::i64(vec![2, 3, 4, 5])),
        ]), &mut budget).unwrap());
        let good = "ema:2@open";
        let bad = "ema:2@close";
        let prior = table.read_column_object_in(good, &mut budget).unwrap();
        table.read_column_object_in(bad, &mut budget).unwrap();
        let last = prior.borrow(py).inner.data().get_f64(3);
        table.append_rows_in(&frame(&[
            ("close", Column::i64(vec![(1 << 53) + 1])),
            ("open", Column::i64(vec![6])),
        ]), &mut budget).unwrap();
        let revision = table.revision();
        let bytes = budget.committed();
        let before = table.inner.encode_continuation(&mut MemoryBudget::host_default()).unwrap();
        let error = table.refresh_computed_in(None, &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyValueError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.committed(), bytes);
        let after = table.inner.encode_continuation(&mut MemoryBudget::host_default()).unwrap();
        assert_eq!(before.as_bytes(), after.as_bytes());
        assert_eq!(prior.borrow(py).inner.data().get_f64(3), last);
        assert_eq!(prior.borrow(py).inner.len(), 4);
    });
}

#[test]
fn projection_refusal_leaves_source_available_for_retry() {
    init_python();
    Python::attach(|py| {
        let mut budget = MemoryBudget::host_default();
        let mut table = PyDataFrame::plain(frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))])).unwrap();
        let keys = ["ema:2".to_owned()];
        let revision = table.revision();
        let bytes = budget.committed();
        let error = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("projection refused"))
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.columns(), ["close"]);
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.committed(), bytes);
        let projected = table.project_with(&keys, &mut budget, Ok).unwrap();
        let got = projected.inner.frame().column("ema:2").unwrap().get_f64(3);
        assert!((got - 115.0 / 9.0).abs() < 1e-12);
    });
}

#[test]
fn unpickle_checks_the_outer_fields_and_exact_bytes() {
    init_python();
    Python::attach(|py| {
        let table = PyDataFrame::plain(frame(&[("close", Column::i64(vec![1, 2, 3]))])).unwrap();
        let state = table.pickle_state_in(py, &mut MemoryBudget::host_default()).unwrap();
        let globals = PyDict::new(py);
        globals.set_item("state", state).unwrap();
        py.run(c"
class DerivedBytes(bytes):
    pass
cases = [
    (dict(state, version=8), ValueError),
    (dict(state, legacy=[]), ValueError),
    (dict(state, continuation=bytearray(state['continuation'])), TypeError),
    (dict(state, continuation=DerivedBytes(state['continuation'])), TypeError),
]
", Some(&globals), None).unwrap();
        let cases = globals.get_item("cases").unwrap().unwrap();
        for case in cases.try_iter().unwrap() {
            let case = case.unwrap();
            let state = case.get_item(0).unwrap();
            let expected = case.get_item(1).unwrap();
            let error = crate::pickle::_unpickle(py, &state).unwrap_err();
            assert!(error.value(py).is_instance(&expected).unwrap(), "{error}");
        }
        let state = globals.get_item("state").unwrap().unwrap();
        let restored = crate::pickle::_unpickle(py, &state).unwrap();
        assert_eq!(restored.bind(py).len().unwrap(), 3);
    });
}

#[test]
fn rejected_projection_preserves_the_open_period_and_cached_views() {
    init_python();
    Python::attach(|py| {
        use volas_core::{Index, IndexKind, Tz};
        use volas_time::{AggSpec, FormingBar, TimeFrame};

        let bars = |times: Vec<i64>, close: Vec<f64>| {
            let index = Index::new(None, IndexKind::Datetime(times.into(), Tz::Utc)).unwrap();
            DataFrame::new(vec!["close".into()], vec![Column::f64(close)], Some(index)).unwrap()
        };
        let minute = 60_000_000_000;
        let display = bars(vec![0, 5 * minute, 10 * minute], vec![2., 4., 8.]);
        let mut budget = MemoryBudget::host_default();
        let forming = FormingBar::seeded(
            TimeFrame::from_label("5m").unwrap(), AggSpec::ohlcv(), &display, &mut budget,
        ).map_err(crate::errors::time_pyerr).unwrap();
        let mut table = PyDataFrame::from_live(
            LiveFrame::with_forming_bar(display, forming, &mut budget).unwrap(),
        );
        let prior = table.read_column_object_in("ma:2", &mut budget).unwrap();
        table.append_rows_in(&bars(vec![11 * minute], vec![16.]), &mut budget).unwrap();

        let checkpoint = table.inner.encode_continuation(&mut MemoryBudget::host_default()).unwrap();
        let revision = table.revision();
        let used = budget.committed();
        let keys = ["close".to_owned(), "ma:2".to_owned()];
        let err = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("refused open period result"))
        }).unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.committed(), used);
        let after = table.inner.encode_continuation(&mut MemoryBudget::host_default()).unwrap();
        assert_eq!(checkpoint.as_bytes(), after.as_bytes());
        assert_eq!(prior.borrow(py).inner.data().get_f64(2), 6.);
        let next = table.project_with(&keys, &mut budget, Ok).unwrap();
        assert!(next.inner.forming_bar().is_some());
        assert_eq!(next.inner.frame().column("ma:2").unwrap().get_f64(2), 10.);
    });
}

#[test]
fn an_index_callback_cannot_publish_a_projection_over_a_new_revision() {
    init_python();
    Python::attach(|py| {
        let table = PyDataFrame::plain(frame(&[("close", Column::f64(vec![0., 2., 4.]))])).unwrap();
        let source = Py::new(py, table).unwrap().into_bound(py);
        let globals = PyDict::new(py);
        globals.set_item("source", &source).unwrap();
        py.run(c"
class Index:
    def __len__(self):
        return 3
    def __getitem__(self, i):
        if i == 0:
            source.iloc[0, 0] = -0.0
        return [10, 20, 30][i]
index = Index()
", Some(&globals), None).unwrap();
        let index = globals.get_item("index").unwrap().unwrap();
        let columns = PyList::new(py, ["ma:2"]).unwrap();
        let result = source.get_type().call1((&source, columns, index)).unwrap();
        let result = result.cast::<PyDataFrame>().unwrap().borrow();
        assert_eq!(result.inner.frame().column("ma:2").unwrap().get_f64(1), 1.);
        let source = source.borrow();
        assert_eq!(source.columns(), ["close"]);
        assert_eq!(source.inner.frame().column("close").unwrap().get_f64(0).to_bits(), (-0.0f64).to_bits());
    });
}

#[test]
fn refused_hidden_margin_cast_can_retry_without_changing_a_view() {
    use volas_compute::IndicatorOptions;
    use volas_directive::live::{BoundedLookback, BoundedOptions};

    init_python();
    Python::attach(|py| {
        let data = frame(&[("close", Column::f64(vec![1.; 133]))]);
        let options = BoundedOptions::new(2, BoundedLookback::Count(131), IndicatorOptions::default()).unwrap();
        let live = LiveFrame::new(data).unwrap()
            .into_bounded(options, None, &mut MemoryBudget::host_default()).unwrap();
        let mut table = PyDataFrame::from_live(live);
        let prior = table.get_column(py, "close").unwrap();
        let replacement = Column::f32(vec![2., 3.]);
        let revision = table.revision();
        let mut budget = MemoryBudget::with_cap(Some(256));
        let error = table.assign_values("close", replacement.clone(), &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(budget.committed(), 0);
        assert_eq!(table.revision(), revision);
        assert_eq!(prior.borrow(py).inner.data().as_f64().unwrap(), &[1., 1.]);
        table.assign_values("close", replacement, &mut MemoryBudget::host_default()).unwrap();
        let current = table.get_column(py, "close").unwrap();
        assert_eq!(current.borrow(py).inner.data().dtype(), volas_core::DType::F32);
        assert_eq!(current.borrow(py).inner.data().to_f64_vec().unwrap(), vec![2., 3.]);
        assert_eq!(prior.borrow(py).inner.data().as_f64().unwrap(), &[1., 1.]);
    });
}

#[test]
fn duplicate_index_label_pyerr_has_no_redundant_value_error_prefix() {
    init_python();
    Python::attach(|py| {
        let err = pyerr(volas_core::VolasError::DuplicateIndexLabel {
            label: "2024-01-01".into(),
            position: 1,
        });
        assert!(err.is_instance_of::<PyValueError>(py));
        let msg = err.value(py).str().unwrap().to_string();
        assert!(
            !msg.starts_with("value error:"),
            "unexpected redundant prefix in DuplicateIndexLabel message: {msg:?}"
        );
        assert!(msg.contains("2024-01-01"), "unexpected message: {msg:?}");
    });
}

#[test]
fn cumulators_without_time_frame_fails_before_reading_data() {
    init_python();
    Python::attach(|py| {
        let cumulators = PyDict::new(py);
        cumulators.set_item("close", "last").unwrap();
        let bad_data = py.None().into_bound(py);
        let err = PyDataFrame::new(
            &bad_data,
            None,
            None,
            None,
            Some(&cumulators),
            None,
            None,
            None,
            None,
            "propagate",
            true,
            "observations",
            true,
            crate::convert::PyCount::Valid(1),
        )
        .err()
        .unwrap();
        assert!(err.is_instance_of::<PyValueError>(py));
        assert!(err.to_string().contains("cumulators requires time_frame"));
    });
}

#[test]
fn parse_duplicate_keep_accepts_none() {
    assert_eq!(
        crate::convert::parse_duplicate_keep("none").unwrap(),
        volas_core::DuplicateKeep::None
    );
}

#[test]
fn dlpack_copy_obeys_memory_budget() {
    init_python();
    Python::attach(|py| {
        let col = Column::f64(vec![1.5; 1024]);
        let tight = MemoryBudget::with_cap(Some(64));
        let err = crate::dlpack::column_to_dlpack_in(py, &col, Some((1, 0)), None, Some(true), false, &tight)
            .unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(tight.report().committed_bytes, 0);
    });
}
