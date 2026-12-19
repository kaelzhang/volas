use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::{BudgetLedgerHandle, Column, DataFrame, MemoryBudget};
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
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let mut table = PyDataFrame::from_live(LiveFrame::new_in_budget(
            frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))]), &mut budget,
        ).unwrap());
        let name = "ma:2";
        let refuse = |_: &volas_core::Series| Err::<(), _>(PyMemoryError::new_err("result refused"));
        let revision = table.revision();
        let bytes = handle.committed();
        let error = table.read_column_object_with(name, &mut budget, refuse).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert!(!table.__contains__(PyString::new(py, name).as_any()));
        assert_eq!(table.revision(), revision);
        assert_eq!(handle.committed(), bytes);

        let prior = table.read_column_object_in(name, &mut budget).unwrap();
        table.append_rows_in(&frame(&[("close", Column::f64(vec![32.]))]), &mut budget).unwrap();
        let revision = table.revision();
        let bytes = handle.committed();
        let mut presented = None;
        let error = table.read_column_object_with(name, &mut budget, |series| {
            presented = Some(series.clone());
            refuse(series)
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(presented.unwrap().data().get_f64(4), 24.);
        assert_eq!(handle.committed(), bytes);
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
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let mut table = PyDataFrame::from_live(LiveFrame::new_in_budget(frame(&[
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
        let bytes = handle.committed();
        let before = table.inner.encode_continuation(&mut MemoryBudget::tracked()).unwrap();
        let error = table.refresh_computed_in(None, &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyValueError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(handle.committed(), bytes);
        let after = table.inner.encode_continuation(&mut MemoryBudget::tracked()).unwrap();
        assert_eq!(before.as_bytes(), after.as_bytes());
        assert_eq!(prior.borrow(py).inner.data().get_f64(3), last);
        assert_eq!(prior.borrow(py).inner.len(), 4);
    });
}

#[test]
fn projection_refusal_leaves_source_available_for_retry() {
    init_python();
    Python::attach(|py| {
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let mut table = PyDataFrame::plain(frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))])).unwrap();
        let keys = ["ema:2".to_owned()];
        let revision = table.revision();
        let bytes = handle.committed();
        let error = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("projection refused"))
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.columns(), ["close"]);
        assert_eq!(table.revision(), revision);
        assert_eq!(handle.committed(), bytes);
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
        let state = table.pickle_state_in(py, &mut MemoryBudget::tracked()).unwrap();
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
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let forming = FormingBar::seeded(
            TimeFrame::from_label("5m").unwrap(), AggSpec::ohlcv(), &display, &mut budget,
        ).map_err(crate::errors::time_pyerr).unwrap();
        let mut table = PyDataFrame::from_live(
            LiveFrame::with_forming_bar(display, forming, &mut budget).unwrap(),
        );
        let prior = table.read_column_object_in("ma:2", &mut budget).unwrap();
        table.append_rows_in(&bars(vec![11 * minute], vec![16.]), &mut budget).unwrap();

        let checkpoint = table.inner.encode_continuation(&mut MemoryBudget::tracked()).unwrap();
        let revision = table.revision();
        let used = handle.committed();
        let keys = ["close".to_owned(), "ma:2".to_owned()];
        let err = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("refused open period result"))
        }).unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(handle.committed(), used);
        let after = table.inner.encode_continuation(&mut MemoryBudget::tracked()).unwrap();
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
            .into_bounded(options, None, &mut MemoryBudget::tracked()).unwrap();
        let mut table = PyDataFrame::from_live(live);
        let prior = table.get_column(py, "close").unwrap();
        let replacement = Column::f32(vec![2., 3.]);
        let revision = table.revision();
        let handle = BudgetLedgerHandle::with_cap(256);
        let mut budget = handle.open_budget();
        let error = table.assign_values("close", replacement.clone(), &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(handle.committed(), 0);
        assert_eq!(table.revision(), revision);
        assert_eq!(prior.borrow(py).inner.data().as_f64().unwrap(), &[1., 1.]);
        table.assign_values("close", replacement, &mut MemoryBudget::tracked()).unwrap();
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
        let tight_handle = BudgetLedgerHandle::with_cap(64);
        let tight = tight_handle.open_budget();
        let err = crate::dlpack::column_to_dlpack_in(py, &col, Some((1, 0)), None, Some(true), false, &tight)
            .unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(tight_handle.report().committed_bytes, 0);
    });
}

#[test]
fn apply_column_op_single_funds_under_tight_cap() {
    init_python();
    Python::attach(|py| {
        let rows = 4096usize;
        let df = frame(&[
            ("a", Column::f64((0..rows).map(|i| i as f64 + 0.25).collect())),
            ("b", Column::f64((0..rows).map(|i| (i * 2) as f64 + 0.75).collect())),
        ]);
        let f64_col_bytes = volas_core::materialization::buffer_bytes::<f64>(rows);
        let bool_col_bytes = volas_core::materialization::buffer_bytes::<bool>(rows);
        let dir_bytes = volas_core::materialization::vec_bytes::<Column>(df.width());
        let validity_bytes = volas_core::materialization::validity_bytes(rows);

        let cases: &[(&str, volas_core::UnaryOp, u128)] = &[
            ("rounded frame bytes", volas_core::UnaryOp::Round { decimals: 1 }, 2 * f64_col_bytes),
            ("differenced frame bytes", volas_core::UnaryOp::Diff { n: 1 }, 2 * (f64_col_bytes + validity_bytes)),
            ("shifted frame bytes", volas_core::UnaryOp::Shift { n: 1 }, 2 * (f64_col_bytes + validity_bytes)),
            ("missing-mask frame bytes", volas_core::UnaryOp::NaMask { present: false }, 2 * bool_col_bytes),
        ];

        for &(role, op, one_x_bytes) in cases {
            // A cap that fits 1x (plus tiny overhead) but strictly < 2x column bytes must succeed.
            let tight_cap = (one_x_bytes + dir_bytes + 512) as u64;
            assert!((tight_cap as u128) < one_x_bytes * 2);
            let ok_handle = BudgetLedgerHandle::with_cap(tight_cap);
            let mut ok_budget = ok_handle.open_budget();
            let out = crate::frame_transform::apply_column_op(
                &df,
                role,
                &mut ok_budget,
                |_, _| match op {
                    volas_core::UnaryOp::NaMask { .. } => bool_col_bytes,
                    volas_core::UnaryOp::Diff { .. } | volas_core::UnaryOp::Shift { .. } => {
                        f64_col_bytes + validity_bytes
                    }
                    _ => f64_col_bytes,
                },
                |_, c, sink| c.unary_in(op, sink).map_err(pyerr),
            )
            .unwrap_or_else(|e| panic!("{role} failed under 1x cap ({tight_cap}): {e}"));
            assert_eq!(out.inner.frame().height(), rows);
            drop(out);
            assert_eq!(ok_handle.committed(), 0);

            // A cap below 1x must refuse up front naming the frame-level role.
            let too_tight_handle = BudgetLedgerHandle::with_cap((one_x_bytes - 1) as u64);
            let mut too_tight = too_tight_handle.open_budget();
            let err = crate::frame_transform::apply_column_op(
                &df,
                role,
                &mut too_tight,
                |_, _| match op {
                    volas_core::UnaryOp::NaMask { .. } => bool_col_bytes,
                    _ => f64_col_bytes,
                },
                |_, c, sink| c.unary_in(op, sink).map_err(pyerr),
            )
            .err()
            .expect("expected refusal below 1x cap");
            assert!(err.is_instance_of::<PyMemoryError>(py));
            let msg = err.value(py).str().unwrap().to_str().unwrap().to_owned();
            assert!(msg.contains(role), "expected frame role {role:?}, got: {msg}");
            assert_eq!(too_tight_handle.committed(), 0);
        }
    });
}

#[test]
fn copy_in_releases_serving_leases_on_drop() {
    init_python();
    Python::attach(|_py| {
        let src = PyDataFrame::plain(frame(&[
            ("close", Column::f64(vec![1.0; 2048])),
        ]))
        .unwrap();
        let copy_handle = BudgetLedgerHandle::tracked();
        let mut copy_budget = copy_handle.open_budget();
        for _ in 0..8 {
            let cloned = src.copy_in(&mut copy_budget).unwrap();
            assert!(copy_handle.committed() > 0);
            drop(cloned);
            assert_eq!(
                copy_handle.committed(),
                0,
                "dropping a copied frame must release its ServingLeases immediately",
            );
        }
        drop(src);
    });
}

#[test]
fn python_ingress_and_html_hold_reservations_under_cap() {
    init_python();
    Python::attach(|py| {
        // 1. HTML rendering must account for committed + html > limit, not just html > limit.
        let df = frame(&[("text", Column::str(vec!["x".repeat(256); 8]))]);
        let full_html = crate::format::render_frame_html(&df, &MemoryBudget::tracked()).unwrap();
        let html_bytes = full_html.len() as u64;
        let cap = html_bytes + 512;
        let handle = BudgetLedgerHandle::with_cap(cap);
        let mut budget = handle.open_budget();
        // Pre-commit enough bytes so html_bytes < cap, yet committed + html_bytes > cap.
        let held = crate::frame_budget::reserve_in_budget(&mut budget, 1, 768, "existing").unwrap();
        assert!((html_bytes as u128) < handle.limit());
        assert!(handle.committed() + html_bytes as u128 > handle.limit());
        let err = crate::format::render_frame_html(&df, &budget).unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(handle.committed(), 768);
        drop(held);
        assert_eq!(handle.committed(), 0);

        // 2. Sequence ingress holds live reservations across reads/materialization and never exceeds cap.
        let globals = PyDict::new(py);
        py.run(c"
class Seq:
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return 'v' * 128
    def __iter__(self):
        for i in range(self.n):
            yield 'v' * 128
seq = Seq(64)
", Some(&globals), None).unwrap();
        let seq = globals.get_item("seq").unwrap().unwrap();
        let tight_handle = BudgetLedgerHandle::with_cap(2048);
        let mut tight = tight_handle.open_budget();
        let names = ["s".to_owned()];
        let res = crate::frame_budget::FrameBudget::plan_in(
            std::slice::from_ref(&seq),
            None,
            None,
            &names,
            None,
            &mut tight,
        );
        let err = res.err().expect("sequence exceeding tight cap must be refused");
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(tight_handle.committed(), 0);
        assert!(tight_handle.report().peak_committed_bytes <= 2048);
    });
}

#[test]
fn sequence_ingress_holds_peak_reservation_across_every_append() {
    use std::sync::{Arc, Mutex};

    init_python();
    Python::attach(|py| {
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let samples = Arc::new(Mutex::new(Vec::<u128>::new()));
        let probe_handle = handle.clone();
        let probe_samples = Arc::clone(&samples);
        let probe = pyo3::types::PyCFunction::new_closure(
            py,
            None,
            None,
            move |_args: &Bound<'_, pyo3::types::PyTuple>,
                  _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>|
                  -> PyResult<()> {
                probe_samples.lock().unwrap().push(probe_handle.committed());
                Ok(())
            },
        )
        .unwrap();

        let globals = PyDict::new(py);
        globals.set_item("probe", probe).unwrap();
        py.run(
            c"
class ProbedSeq:
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return 'v' * 128
    def __iter__(self):
        for _ in range(self.n):
            probe()
            yield 'v' * 128
seq = ProbedSeq(8)
",
            Some(&globals),
            None,
        )
        .unwrap();
        let seq = globals.get_item("seq").unwrap().unwrap();
        let names = ["s".to_owned()];
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            std::slice::from_ref(&seq),
            None,
            None,
            &names,
            None,
            &mut budget,
        )
        .unwrap();
        assert!(index.is_none());
        assert_eq!(plans.len(), 1);
        drop(plans);
        assert_eq!(handle.committed(), 0);

        let observed = samples.lock().unwrap();
        assert_eq!(observed.len(), 8);
        // Before item 0 yields, both `_admitted` and initial `peak_guard` are live;
        // after each yield `peak_guard` stays live and grows by at least the 128-byte payload.
        let base_slots = (8 * crate::sequence::LIST_SLOT) as u128;
        assert!(
            observed[0] >= base_slots * 2,
            "expected live reservations before first yield, got {}",
            observed[0]
        );
        for step in 1..observed.len() {
            assert!(
                observed[step] >= observed[step - 1] + 128,
                "peak reservation dropped or failed to grow at step {step}: prev={}, cur={}",
                observed[step - 1],
                observed[step]
            );
        }
    });
}

#[test]
fn materialize_plans_holds_pending_guard_and_owns_per_column_storage() {
    init_python();
    Python::attach(|py| {
        let rows = 256usize;
        let single_col_bytes = volas_core::materialization::buffer_bytes::<f64>(rows);
        let globals = PyDict::new(py);
        py.run(
            c"
import numpy as np
a = np.arange(256, dtype=np.float64)
b = np.arange(256, dtype=np.float64)
",
            Some(&globals),
            None,
        )
        .unwrap();
        let a = globals.get_item("a").unwrap().unwrap();
        let b = globals.get_item("b").unwrap().unwrap();
        let names = ["a".to_owned(), "b".to_owned()];

        // 1. Tight cap fitting one column (plus directory) but strictly < two columns must refuse.
        let one_col_cap = (single_col_bytes + 256) as u64;
        assert!((one_col_cap as u128) < single_col_bytes * 2);
        let cap_handle = BudgetLedgerHandle::with_cap(one_col_cap);
        let mut cap_budget = cap_handle.open_budget();
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            &[a.clone(), b.clone()],
            None,
            None,
            &names,
            None,
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        let err = crate::frame_budget::materialize_plans_in(
            plans,
            index,
            None,
            &names,
            &mut cap_budget,
        )
        .expect_err("two-column materialization must refuse under one-column cap");
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(cap_handle.committed(), 0);

        // 2. Tracked materialization attaches per-column storage directly (no delta credits).
        let handle = BudgetLedgerHandle::tracked();
        let mut budget = handle.open_budget();
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            &[a.clone(), b.clone()],
            None,
            None,
            &names,
            None,
            &mut budget,
        )
        .unwrap();
        let (mut cols, labels, credits) = crate::frame_budget::materialize_plans_in(
            plans,
            index,
            None,
            &names,
            &mut budget,
        )
        .unwrap();
        assert!(labels.is_none());
        assert!(credits.is_empty());
        let both = handle.committed();
        let payload_bytes = volas_core::materialization::vec_bytes::<f64>(rows);
        assert!(both >= payload_bytes * 2, "expected both columns charged, got {both}");
        let first = cols.remove(0);
        drop(first);
        let after_first = handle.committed();
        assert_eq!(
            after_first * 2,
            both,
            "dropping one column must release exactly its own storage (both={both}, after={after_first})"
        );
        drop(cols);
        assert_eq!(handle.committed(), 0);

        // 3. Borrowed Series + owned array: only the owned column is charged to `budget`.
        let borrowed_series = PyDataFrame::plain(frame(&[("a", Column::f64(vec![1.0; rows]))]))
            .unwrap()
            .get_column(py, "a")
            .unwrap()
            .into_bound(py)
            .into_any();
        let mixed_handle = BudgetLedgerHandle::tracked();
        let mut mixed_budget = mixed_handle.open_budget();
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            &[borrowed_series, b],
            None,
            None,
            &names,
            None,
            &mut mixed_budget,
        )
        .unwrap();
        let (mut cols, _, credits) = crate::frame_budget::materialize_plans_in(
            plans,
            index,
            None,
            &names,
            &mut mixed_budget,
        )
        .unwrap();
        assert!(credits.is_empty());
        let owned_only = mixed_handle.committed();
        assert_eq!(
            owned_only * 2,
            both,
            "borrowed Series must not be charged to the serving budget"
        );
        let owned_col = cols.remove(1);
        drop(owned_col);
        assert_eq!(
            mixed_handle.committed(),
            0,
            "dropping the owned column must release all budget charges while borrowed column lives"
        );
        drop(cols);
    });
}
