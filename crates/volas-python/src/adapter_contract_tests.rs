use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame};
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
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let mut table = PyDataFrame::from_live(LiveFrame::new_in_budget(
            frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))]), &mut budget,
        ).unwrap());
        let name = "ma:2";
        let refuse = |_: &volas_core::Series| Err::<(), _>(PyMemoryError::new_err("result refused"));
        let revision = table.revision();
        let bytes = budget.report().reserved_bytes;
        let error = table.read_column_object_with(name, &mut budget, refuse).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert!(!table.__contains__(PyString::new(py, name).as_any()));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.report().reserved_bytes, bytes);

        let prior = table.read_column_object_in(name, &mut budget).unwrap();
        table.append_rows_in(&frame(&[("close", Column::f64(vec![32.]))]), &mut budget).unwrap();
        let revision = table.revision();
        let bytes = budget.report().reserved_bytes;
        let mut presented = None;
        let error = table.read_column_object_with(name, &mut budget, |series| {
            presented = Some(series.clone());
            refuse(series)
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(presented.unwrap().data().get_f64(4), 24.);
        assert_eq!(budget.report().reserved_bytes, bytes);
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
        let mut budget = MemoryBudget::tracked_with_quantum(1);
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
        let bytes = budget.report().reserved_bytes;
        let before = table.inner.encode_continuation(&mut MemoryBudget::tracked()).unwrap();
        let error = table.refresh_computed_in(None, &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyValueError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.report().reserved_bytes, bytes);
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
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let mut table = PyDataFrame::plain(frame(&[("close", Column::f64(vec![2., 4., 8., 16.]))])).unwrap();
        let keys = ["ema:2".to_owned()];
        let revision = table.revision();
        let bytes = budget.report().reserved_bytes;
        let error = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("projection refused"))
        }).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.columns(), ["close"]);
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.report().reserved_bytes, bytes);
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
        let mut budget = MemoryBudget::tracked_with_quantum(1);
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
        let used = budget.report().reserved_bytes;
        let keys = ["close".to_owned(), "ma:2".to_owned()];
        let err = table.project_with(&keys, &mut budget, |_| {
            Err::<(), _>(PyMemoryError::new_err("refused open period result"))
        }).unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(table.revision(), revision);
        assert_eq!(budget.report().reserved_bytes, used);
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
            .into_bounded_in_budget(options, &mut MemoryBudget::tracked()).unwrap();
        let mut table = PyDataFrame::from_live(live);
        let prior = table.get_column(py, "close").unwrap();
        let replacement = Column::f32(vec![2., 3.]);
        let revision = table.revision();
        let mut budget = MemoryBudget::with_cap_and_quantum(256, 1);
        let error = table.assign_values("close", replacement.clone(), &mut budget).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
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
        let tight = MemoryBudget::with_cap_and_quantum(64, 1);
        let err = crate::dlpack::column_to_dlpack_in(py, &col, Some((1, 0)), None, Some(true), false, &tight)
            .unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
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
        let f64_col_bytes = (rows * std::mem::size_of::<f64>()) as u64;
        let bool_col_bytes = (rows * std::mem::size_of::<bool>()) as u64;

        // `Diff` and `Shift` on an all-valid column represent the leading missing
        // row with a zero-allocation prefix validity mask, so 1x column payload is
        // `2 * f64_col_bytes`.
        let cases: &[(&str, volas_core::UnaryOp, u64)] = &[
            ("rounded frame bytes", volas_core::UnaryOp::Round { decimals: 1 }, 2 * f64_col_bytes),
            ("differenced frame bytes", volas_core::UnaryOp::Diff { n: 1 }, 2 * f64_col_bytes),
            ("shifted frame bytes", volas_core::UnaryOp::Shift { n: 1 }, 2 * f64_col_bytes),
            ("missing-mask frame bytes", volas_core::UnaryOp::NaMask { present: false }, 2 * bool_col_bytes),
        ];

        for &(role, op, one_x_bytes) in cases {
            let probe_budget = MemoryBudget::tracked_with_quantum(1);
            let probe_out = crate::frame_transform::apply_column_op(
                &df,
                role,
                &probe_budget,
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            )
            .unwrap_or_else(|e| panic!("{role} failed on tracked budget: {e}"));
            let tight_cap = probe_budget.report().peak_reserved_bytes;
            assert_eq!(probe_out.inner.frame().height(), rows);
            drop(probe_out);
            assert_eq!(probe_budget.report().reserved_bytes, 0);

            // A cap that fits 1x column bytes plus schema/index overhead (strictly < 2x column bytes) must succeed.
            assert!(tight_cap < one_x_bytes * 2);
            let ok_budget = MemoryBudget::with_cap_and_quantum(tight_cap, 1);
            let out = crate::frame_transform::apply_column_op(
                &df,
                role,
                &ok_budget,
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            )
            .unwrap_or_else(|e| panic!("{role} failed under 1x cap ({tight_cap}): {e}"));
            assert_eq!(out.inner.frame().height(), rows);
            drop(out);
            assert_eq!(ok_budget.report().reserved_bytes, 0);

            // A cap below 1x must refuse cleanly and leave 0 reserved bytes.
            let too_tight = MemoryBudget::with_cap_and_quantum(one_x_bytes - 1, 1);
            let err = crate::frame_transform::apply_column_op(
                &df,
                role,
                &too_tight,
                |_, c, b| c.unary_funded(op, b).map_err(pyerr),
            )
            .err()
            .expect("expected refusal below 1x cap");
            assert!(err.is_instance_of::<PyMemoryError>(py));
            assert!(too_tight.report().refusal_count >= 1);
            assert_eq!(too_tight.report().reserved_bytes, 0);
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
        let mut copy_budget = MemoryBudget::tracked_with_quantum(1);
        for _ in 0..8 {
            let cloned = src.copy_in(&mut copy_budget).unwrap();
            assert!(copy_budget.report().reserved_bytes > 0);
            drop(cloned);
            assert_eq!(
                copy_budget.report().reserved_bytes,
                0,
                "dropping a copied frame must release its serving leases immediately",
            );
        }
        drop(src);
    });
}

#[test]
fn python_ingress_and_html_hold_reservations_under_cap() {
    init_python();
    Python::attach(|py| {
        // 1. HTML rendering must account for reserved + html > limit, not just html > limit.
        let df = frame(&[("text", Column::str(vec!["x".repeat(256); 8]))]);
        let full_html = crate::format::render_frame_html(&df, &MemoryBudget::tracked()).unwrap();
        let html_bytes = full_html.len() as u64;
        let cap = html_bytes + 512;
        let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
        // Pre-reserve enough bytes so html_bytes < cap, yet reserved + html_bytes > cap.
        let held = crate::frame_budget::reserve_in_budget(&budget, 1, 768, "existing").unwrap();
        assert!((html_bytes as u128) < budget.report().limit_bytes);
        assert!(budget.report().reserved_bytes as u128 + html_bytes as u128 > budget.report().limit_bytes);
        let err = crate::format::render_frame_html(&df, &budget).unwrap_err();
        assert!(err.is_instance_of::<PyMemoryError>(py));
        assert!(budget.report().refusal_count >= 1);
        assert_eq!(budget.report().reserved_bytes, 768);
        drop(held);
        assert_eq!(budget.report().reserved_bytes, 0);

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
        let mut tight = MemoryBudget::with_cap_and_quantum(2048, 1);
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
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().peak_reserved_bytes <= 2048);
    });
}

#[test]
fn sequence_ingress_holds_peak_reservation_across_every_append() {
    use std::sync::{Arc, Mutex};

    init_python();
    Python::attach(|py| {
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let samples = Arc::new(Mutex::new(Vec::<u64>::new()));
        let probe_budget = budget.clone();
        let probe_samples = Arc::clone(&samples);
        let probe = pyo3::types::PyCFunction::new_closure(
            py,
            None,
            None,
            move |_args: &Bound<'_, pyo3::types::PyTuple>,
                  _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>|
                  -> PyResult<()> {
                probe_samples.lock().unwrap().push(probe_budget.report().reserved_bytes);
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
        assert_eq!(budget.report().reserved_bytes, 0);

        let observed = samples.lock().unwrap();
        assert_eq!(observed.len(), 8);
        // Before item 0 yields, `peak_guard` holds 1x `LIST_SLOT` per row plus
        // `sequence_min_bytes(8, None)` (8 B, no V-14 double-charge of `LIST_SLOT`);
        // after each yield `peak_guard` stays live and grows by at least the 128-byte payload.
        let base_slots = (8 * crate::sequence::LIST_SLOT) as u64;
        let expected_initial = base_slots + 8;
        assert_eq!(
            observed[0], expected_initial,
            "expected live initial peak_guard reservation before first yield, got {}",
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
        let single_col_bytes = (rows * std::mem::size_of::<f64>()) as u64;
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
        let one_col_cap = single_col_bytes + 256;
        assert!(one_col_cap < single_col_bytes * 2);
        let mut cap_budget = MemoryBudget::with_cap_and_quantum(one_col_cap, 1);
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
        assert!(cap_budget.report().refusal_count >= 1);
        assert_eq!(cap_budget.report().reserved_bytes, 0);

        // 2. Tracked materialization attaches per-column storage directly (no delta credits).
        let mut budget = MemoryBudget::tracked_with_quantum(1);
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            &[a.clone(), b.clone()],
            None,
            None,
            &names,
            None,
            &mut budget,
        )
        .unwrap();
        let (cols, labels) = crate::frame_budget::materialize_plans_in(
            plans,
            index,
            None,
            &names,
            &mut budget,
        )
        .unwrap();
        assert!(labels.is_none());
        let (mut cols, cols_hold) = cols.into_parts();
        let dir_bytes = volas_core::budget::vec_cap_bytes(&cols);
        let both = budget.report().reserved_bytes;
        let payload_bytes = (rows * std::mem::size_of::<f64>()) as u64;
        assert!(
            both >= payload_bytes * 2 + dir_bytes,
            "expected both columns + dir charged, got {both}"
        );
        let first = cols.remove(0);
        drop(first);
        let after_first = budget.report().reserved_bytes;
        assert_eq!(
            (after_first - dir_bytes) * 2,
            both - dir_bytes,
            "dropping one column must release exactly its own storage (both={both}, after={after_first}, dir={dir_bytes})"
        );
        drop(cols);
        drop(cols_hold);
        assert_eq!(budget.report().reserved_bytes, 0);

        // 3. Borrowed Series + owned array: only the owned column is charged to `budget`.
        let borrowed_series = PyDataFrame::plain(frame(&[("a", Column::f64(vec![1.0; rows]))]))
            .unwrap()
            .get_column(py, "a")
            .unwrap()
            .into_bound(py)
            .into_any();
        let mut mixed_budget = MemoryBudget::tracked_with_quantum(1);
        let (plans, index) = crate::frame_budget::FrameBudget::plan_in(
            &[borrowed_series, b],
            None,
            None,
            &names,
            None,
            &mut mixed_budget,
        )
        .unwrap();
        let (cols, _) = crate::frame_budget::materialize_plans_in(
            plans,
            index,
            None,
            &names,
            &mut mixed_budget,
        )
        .unwrap();
        let (mut cols, cols_hold) = cols.into_parts();
        let mixed_dir_bytes = volas_core::budget::vec_cap_bytes(&cols);
        let owned_only = mixed_budget.report().reserved_bytes - mixed_dir_bytes;
        assert_eq!(
            owned_only * 2,
            both - dir_bytes,
            "borrowed Series must not be charged to the serving budget"
        );
        let owned_col = cols.remove(1);
        drop(owned_col);
        assert_eq!(
            mixed_budget.report().reserved_bytes,
            mixed_dir_bytes,
            "dropping the owned column must release all column payload charges while borrowed column and directory live"
        );
        drop(cols);
        drop(cols_hold);
        assert_eq!(mixed_budget.report().reserved_bytes, 0);
    });
}

#[test]
fn pickle_holds_frame_guard_across_encode_continuation() {
    // Regression test for V-17(AR5): `pickle_state_in` keeps the frame reservation
    // live while `encode_continuation` allocates on the same budget, and rolls back
    // cleanly under a tight cap.
    init_python();
    Python::attach(|py| {
        let rows = 2048usize;
        let mut table = PyDataFrame::plain(frame(&[(
            "close",
            Column::f64((0..rows).map(|i| i as f64 + 1.0).collect()),
        )]))
        .unwrap();
        let ast = (*volas_directive::parse("ma:5").unwrap()).clone();
        table
            .inner
            .install_computed(
                "ma:5",
                ast,
                volas_compute::IndicatorOptions::default(),
                &mut MemoryBudget::tracked(),
            )
            .unwrap();

        let mut tracked = MemoryBudget::tracked_with_quantum(1);
        let state = table.pickle_state_in(py, &mut tracked).unwrap();
        let peak = tracked.report().peak_reserved_bytes;
        assert!(peak > (rows * std::mem::size_of::<f64>()) as u64);
        drop(state);
        assert_eq!(tracked.report().reserved_bytes, 0);

        let tight_cap = peak - 1;
        let mut tight_budget = MemoryBudget::with_cap_and_quantum(tight_cap, 1);
        let err = table
            .pickle_state_in(py, &mut tight_budget)
            .expect_err("cap below peak (frame + continuation + heap) must refuse");
        assert!(err.is_instance_of::<PyMemoryError>(py), "{err}");
        assert!(tight_budget.report().refusal_count >= 1);
        assert_eq!(tight_budget.report().reserved_bytes, 0);
    });
}

#[test]
fn sequence_held_rows_does_not_double_charge_list_slots() {
    // Regression test for V-14: `held_rows_with_layout` must reserve `rows * LIST_SLOT`
    // once, not twice, so a cap just above 1x list slots + payload succeeds.
    init_python();
    Python::attach(|py| {
        let rows = 1024usize;
        let globals = PyDict::new(py);
        py.run(
            c"
class CustomSeq:
    def __len__(self):
        return 1024
    def __getitem__(self, idx):
        if idx < 0 or idx >= 1024:
            raise IndexError(idx)
        return float(idx)
seq = CustomSeq()
",
            Some(&globals),
            None,
        )
        .unwrap();
        let seq = globals.get_item("seq").unwrap().unwrap();
        let list_slots = (rows * crate::sequence::LIST_SLOT) as u128;

        let mut tracked = MemoryBudget::tracked_with_quantum(1);
        let (plans, _) = crate::frame_budget::FrameBudget::plan_in(
            std::slice::from_ref(&seq),
            None,
            None,
            &["x".to_owned()],
            None,
            &mut tracked,
        )
        .unwrap();
        let peak = tracked.report().peak_reserved_bytes;
        drop(plans);
        assert_eq!(tracked.report().reserved_bytes, 0);

        // Peak must reflect 1x list_slots + held boxed float cells + sequence_min_bytes(rows),
        // strictly excluding a second `rows * LIST_SLOT` charge (V-14).
        let sample_float = pyo3::types::PyFloat::new(py, 0.0).into_any();
        let held_cells = (rows as u128) * crate::pyheap::exact_cell_bytes(&sample_float).unwrap();
        let expected_peak = (list_slots + held_cells + (rows as u128)) as u64;
        assert_eq!(
            peak, expected_peak,
            "expected no double-charge of LIST_SLOT: peak={peak}, expected_1x={expected_peak}"
        );

        let mut tight_budget = MemoryBudget::with_cap_and_quantum(peak, 1);
        let (plans, _) = crate::frame_budget::FrameBudget::plan_in(
            &[seq],
            None,
            None,
            &["x".to_owned()],
            None,
            &mut tight_budget,
        )
        .unwrap();
        drop(plans);
        assert_eq!(tight_budget.report().reserved_bytes, 0);
    });
}

#[test]
fn repeat_column_cell_in_charges_utf8_payload_on_caller_budget() {
    // Regression test for V-12: broadcasting a 1-row UTF-8 cell must quote and charge
    // the repeated UTF-8 payload on the caller's budget via `repeat_first_funded`.
    init_python();
    Python::attach(|py| {
        let rows = 512usize;
        let payload = "abcdefghij".repeat(4); // 40 bytes per row -> 20,480 payload bytes
        let one = Column::from_str_buffer(
            {
                let mut b = volas_core::StrBufferBuilder::try_with_total(1, payload.len() as u128).unwrap();
                b.push(&payload);
                b.finish()
            },
            volas_core::Validity::dense(),
        )
        .unwrap();

        let tight_budget = MemoryBudget::with_cap_and_quantum(4096, 1);
        let err = crate::sequence::repeat_column_cell_in(&one, rows, &tight_budget)
            .expect_err("tight cap below repeated UTF-8 payload must refuse");
        assert!(err.is_instance_of::<PyMemoryError>(py), "{err}");
        assert!(tight_budget.report().refusal_count >= 1);
        assert_eq!(tight_budget.report().reserved_bytes, 0);

        let tracked = MemoryBudget::tracked_with_quantum(1);
        let repeated = crate::sequence::repeat_column_cell_in(&one, rows, &tracked).unwrap();
        assert_eq!(repeated.len(), rows);
        assert!(tracked.report().reserved_bytes >= (rows * payload.len()) as u64);
        drop(repeated);
        assert_eq!(tracked.report().reserved_bytes, 0);
    });
}

#[test]
fn render_frame_and_pickle_refuse_below_metadata_floor() {
    // Regression test for V-15 (M16(b)): `render_frame_in` refuses below `rows * cols`
    // and `pickle_state_in` refuses below `len * PyObject` before scanning UTF-8 cells.
    init_python();
    Python::attach(|py| {
        let rows = 128usize;
        let mut builder = volas_core::StrBufferBuilder::try_with_total(rows, (rows * 8) as u128).unwrap();
        for _ in 0..rows {
            builder.push("abcdefgh");
        }
        let col = Column::from_str_buffer(builder.finish(), volas_core::Validity::dense()).unwrap();
        let df = frame(&[("a", col.clone()), ("b", col)]);

        let opts = crate::format::DisplayOpts {
            header: true,
            index: true,
            na_rep: crate::format::NA_REPR,
            float_format: None,
            dimensions: crate::format::Dimensions::Never,
            truncate: None,
        };
        let render_budget = MemoryBudget::with_cap_and_quantum((rows * 2 - 1) as u64, 1);
        let err = crate::format::render_frame_in(&df, &[0, 1], &opts, &render_budget)
            .expect_err("cap below rows * cols must refuse");
        assert!(err.is_instance_of::<PyMemoryError>(py), "{err}");
        assert!(render_budget.report().refusal_count >= 1);
        assert_eq!(render_budget.report().reserved_bytes, 0);

        let py_df = PyDataFrame::plain(df).unwrap();
        let slot_floor = (rows * std::mem::size_of::<Py<PyAny>>()) as u64;
        let mut pickle_budget = MemoryBudget::with_cap_and_quantum(slot_floor - 1, 1);
        let err = py_df
            .pickle_state_in(py, &mut pickle_budget)
            .expect_err("cap below len * PyObject must refuse");
        assert!(err.is_instance_of::<PyMemoryError>(py), "{err}");
        assert!(pickle_budget.report().refusal_count >= 1);
        assert_eq!(pickle_budget.report().reserved_bytes, 0);
    });
}
