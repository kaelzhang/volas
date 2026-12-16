//! Observe entry-point work through buffer facts and the allocator.
#[path = "../../../volas-core/tests/support/allocation.rs"]
mod allocation;
pub(crate) use allocation::{measure, measure_layout, refuse_next_layout};

thread_local! {
    static NATIVE_MATRIX_START: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static NATIVE_MATRIX_ALLOCATIONS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn record_native_matrix_start() {
    NATIVE_MATRIX_START.set(allocation::measured_allocations());
}

pub(crate) fn record_native_matrix_end() {
    let totals = NATIVE_MATRIX_START.take().zip(allocation::measured_allocations());
    NATIVE_MATRIX_ALLOCATIONS.set(totals.map(|((calls, bytes), (end_calls, end_bytes))| {
        (end_calls - calls, end_bytes - bytes)
    }));
}

pub(crate) fn measure_native_matrix<T>(build: impl FnOnce() -> T) -> (T, (usize, usize)) {
    NATIVE_MATRIX_START.set(None);
    NATIVE_MATRIX_ALLOCATIONS.set(None);
    let (result, _, _) = measure(build);
    (result, NATIVE_MATRIX_ALLOCATIONS.take().expect("native matrix reached the NumPy wrapper"))
}

mod numpy_import;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use volas_core::{Column, ColumnView};

use crate::frame::PyDataFrame;
use crate::numpy_export::columns_to_numpy_with;

unsafe extern "C" {
    fn budget_initialize_python();
}

pub(crate) fn initialize() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| unsafe { budget_initialize_python() });
    Python::attach(|py| {
        let sys = py.import("sys").unwrap();
        for (attribute, variable) in [
            ("prefix", "VOLAS_BUDGET_PREFIX"),
            ("executable", "VOLAS_BUDGET_EXECUTABLE"),
            ("exec_prefix", "VOLAS_BUDGET_EXEC_PREFIX"),
            ("base_prefix", "VOLAS_BUDGET_BASE_PREFIX"),
            ("base_exec_prefix", "VOLAS_BUDGET_BASE_EXEC_PREFIX"),
        ] {
            assert_eq!(
                sys.getattr(attribute).unwrap().extract::<String>().unwrap(),
                std::env::var(variable).unwrap(),
                "selected Python {attribute}"
            );
        }
        let origin = py
            .import("numpy")
            .unwrap()
            .getattr("__file__")
            .unwrap()
            .extract::<String>()
            .unwrap();
        assert_eq!(
            std::path::Path::new(&origin).canonicalize().unwrap(),
            std::path::Path::new(&std::env::var("VOLAS_BUDGET_NUMPY").unwrap())
                .canonicalize()
                .unwrap(),
            "selected NumPy origin"
        );
        eprintln!(
            "embedded prefix={}, numpy={origin}",
            sys.getattr("prefix").unwrap()
        );
    });
}

#[test]
fn explicit_export_queries_missing_only_when_needed() {
    initialize();
    Python::attach(|py| {
        crate::volas_rs(&PyModule::new(py, "volas_rs").unwrap()).unwrap();
        for frame in [false, true] {
            for dtype in [
                "float64",
                "datetime64[ns]",
                "timedelta64[ns]",
                "U",
                "object",
            ] {
                for filled in [false, true] {
                    for nan in [false, true] {
                        // Presence is known from validity even when the NaN fact is unknown.
                        let col = Column::f64(vec![1., if nan { f64::NAN } else { 2. }, 3.]);
                        let ColumnView::F64(values, _) = col.view() else {
                            unreachable!()
                        };
                        assert_eq!(values.known_has_nan(), None);
                        let fill = if dtype == "U" {
                            "0".into_pyobject(py).unwrap().into_any()
                        } else {
                            0i64.into_pyobject(py).unwrap().into_any()
                        };
                        let output = columns_to_numpy_with(
                            py,
                            std::slice::from_ref(&col),
                            crate::numpy_export::ColumnNames::Single(None),
                            3,
                            pyo3::types::PyString::new(py, dtype).as_any(),
                            filled.then_some(&fill),
                            frame,
                        );
                        if matches!(dtype, "datetime64[ns]" | "timedelta64[ns]") {
                            assert!(output.unwrap_err().to_string().contains("floating values"));
                        } else {
                            assert_eq!(
                                output
                                    .unwrap()
                                    .getattr("size")
                                    .unwrap()
                                    .extract::<usize>()
                                    .unwrap(),
                                3
                            );
                        }
                        assert_eq!(
                            values.known_has_nan(),
                            None,
                            "frame={frame}, dtype={dtype}, filled={filled}, nan={nan}",
                        );
                    }
                }
            }
            for filled in [false, true] {
                for missing in [false, true] {
                    let col = {
                        let values = vec![1, if missing { i64::MIN } else { 2 }, 3];
                        let valid = volas_core::Validity::from_valid_iter(
                            values.len(),
                            values.iter().map(|&value| value != i64::MIN),
                        )
                        .unwrap();
                        Column::datetime_with(values, valid).unwrap()
                    };
                    for dtype in [
                        "float64",
                        "datetime64[ns]",
                        "timedelta64[ns]",
                        "U",
                        "object",
                    ] {
                        let fill = if dtype == "U" {
                            pyo3::types::PyString::new(py, "missing").into_any()
                        } else if dtype == "datetime64[ns]" {
                            py.import("numpy")
                                .unwrap()
                                .call_method1("datetime64", (0i64, "ns"))
                                .unwrap()
                        } else {
                            0i64.into_pyobject(py).unwrap().into_any()
                        };
                        let out = columns_to_numpy_with(
                            py,
                            std::slice::from_ref(&col),
                            crate::numpy_export::ColumnNames::Single(None),
                            3,
                            pyo3::types::PyString::new(py, dtype).as_any(),
                            filled.then_some(&fill),
                            frame,
                        );
                        if dtype == "timedelta64[ns]" {
                            assert!(out
                                .unwrap_err()
                                .to_string()
                                .contains("datetime values cannot be exported as timedelta"));
                        } else if dtype == "U" && missing && !filled {
                            assert!(out.unwrap_err().to_string().contains("missing"));
                        } else {
                            assert_eq!(
                                out.unwrap()
                                    .getattr("size")
                                    .unwrap()
                                    .extract::<usize>()
                                    .unwrap(),
                                3
                            );
                        }
                    }
                }
            }
            // IEEE NaN fails the integer value check while the stored NaN fact stays unknown.
            let col = Column::f64(vec![1., f64::NAN, 3.]);
            let result = columns_to_numpy_with(
                py,
                std::slice::from_ref(&col),
                crate::numpy_export::ColumnNames::Single(None),
                3,
                pyo3::types::PyString::new(py, "int64").as_any(),
                None,
                frame,
            );
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("not exactly representable as int64"));
            let ColumnView::F64(values, _) = col.view() else {
                unreachable!()
            };
            assert_eq!(values.known_has_nan(), None);
        }
    });
}

#[test]
fn no_override_constructor_takes_one_snapshot() {
    initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "volas_rs").unwrap();
        crate::volas_rs(&module).unwrap();
        let scope = PyDict::new(py);
        scope
            .set_item("DataFrame", module.getattr("DataFrame").unwrap())
            .unwrap();
        py.run(c"import numpy as np", Some(&scope), None).unwrap();
        for kind in ["plain", "window", "tf", "stale"] {
            scope.set_item("kind", kind).unwrap();
            let make_source = || {
                py.run(
                    c"
source = DataFrame({'close': [1., 2., 3.],
    'time': np.array([1, 'NaT', 3], dtype='datetime64[ns]')},
    index=np.array([0, 60, 120], dtype='datetime64[s]'),
    time_frame='1m' if kind == 'tf' else None,
    window=2 if kind == 'window' else None,
    max_lookback=['ema:2'] if kind == 'window' else None)
source['ema:2']
if kind == 'stale':
    source.append(DataFrame({'close': [4.],
        'time': np.array([4], dtype='datetime64[ns]')},
        index=np.array([180], dtype='datetime64[s]')))
",
                    Some(&scope),
                    None,
                ).unwrap();
                scope.get_item("source").unwrap().unwrap().cast_into::<PyDataFrame>().unwrap()
            };
            // Prepare equivalent owners independently. The first copy of an
            // appended buffer may promote its unique backing to shared storage.
            let source = make_source();
            let double = make_source();
            let constructor = make_source();
            let (reference, calls, bytes) = allocation::measure(|| {
                source
                    .as_any()
                    .extract::<PyRefMut<PyDataFrame>>()
                    .unwrap()
                    .copy()
                    .unwrap()
            });
            assert!(
                calls > 0 && bytes > 0,
                "the fixture must observe snapshot work"
            );
            let (_, twice_calls, twice_bytes) = allocation::measure(|| {
                let source = double.as_any().extract::<PyRefMut<PyDataFrame>>().unwrap();
                (source.copy().unwrap(), source.copy().unwrap())
            });
            assert!(
                twice_calls > calls && twice_bytes > bytes,
                "two snapshots must cost more"
            );
            let (copied, actual_calls, actual_bytes) = allocation::measure(|| {
                PyDataFrame::new(
                    constructor.as_any(),
                    None,
                    None,
                    None,
                    None,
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
                .unwrap()
            });
            assert_eq!((actual_calls, actual_bytes), (calls, bytes), "kind={kind}");
            eprintln!("{kind}: copy=({calls}, {bytes}), constructor=({actual_calls}, {actual_bytes}), two copies=({twice_calls}, {twice_bytes})");
            assert_eq!(
                copied.inner.frame().names(),
                reference.inner.frame().names()
            );
            assert_eq!(copied.inner.height(), reference.inner.height());
        }
    });
}

#[test]
fn fill_into_allocates_only_the_numpy_borrow() {
    initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "volas_rs").unwrap();
        crate::volas_rs(&module).unwrap();
        let scope = PyDict::new(py);
        scope
            .set_item("DataFrame", module.getattr("DataFrame").unwrap())
            .unwrap();
        py.run(
            c"
import numpy as np

def make_case(source, dest, windowed, rows, width):
    names = [f'x{i}' for i in range(width)]
    values = np.ones(rows, dtype=source)
    window = rows // 2 if windowed else None
    frame = DataFrame(dict.fromkeys(names, values), window=window, max_lookback=window)
    return frame.fill_into, np.empty((len(frame), width), dtype=dest), names, tuple(names)
",
            Some(&scope),
            None,
        )
        .unwrap();
        let make_case = scope.get_item("make_case").unwrap().unwrap();
        let mut failures = Vec::new();
        for source in [
            "float64",
            "float32",
            "int64",
            "int32",
            "bool",
            "datetime64[ns]",
        ] {
            for dest in ["float32", "float64"] {
                for windowed in [false, true] {
                    // Compare the two axes independently, for each column-selection mode.
                    let mut baseline = [None; 3];
                    for (rows, width) in [(256, 1), (1024, 1), (256, 8), (1024, 8)] {
                        let (fill, out, list, tuple) = make_case
                            .call1((source, dest, windowed, rows, width))
                            .unwrap()
                            .extract::<(
                                Bound<'_, PyAny>,
                                Bound<'_, PyAny>,
                                Bound<'_, PyAny>,
                                Bound<'_, PyAny>,
                            )>()
                            .unwrap();
                        let selections = [
                            ("default", None),
                            ("list", Some(&list)),
                            ("tuple", Some(&tuple)),
                        ];
                        for ((selection, columns), baseline) in
                            selections.into_iter().zip(&mut baseline)
                        {
                            let args = (&out, columns);
                            fill.call1(args).unwrap();
                            let (_, borrow_calls, borrow_bytes) = allocation::measure(|| {
                                if dest == "float32" {
                                    drop(
                                        crate::numpy_output::numpy_output::<f32>(&out, "out")
                                            .unwrap()
                                            .unwrap(),
                                    );
                                } else {
                                    drop(
                                        crate::numpy_output::numpy_output::<f64>(&out, "out")
                                            .unwrap()
                                            .unwrap(),
                                    );
                                }
                            });
                            let (result, calls, bytes) = allocation::measure(|| fill.call1(args));
                            result.unwrap();
                            let actual = (calls, bytes);
                            let borrow = (borrow_calls, borrow_bytes);
                            let smallest = *baseline.get_or_insert(actual);
                            let case = format!(
                                "{source} -> {dest}, windowed={windowed}, input={rows}x{width}, {selection}: {actual:?} (borrow={borrow:?}, smallest={smallest:?})"
                            );
                            eprintln!("{case}");
                            if actual != borrow || actual != smallest {
                                failures.push(case);
                            }
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    });
}

#[test]
fn unpickle_refusal_allocates_no_payload_buffers() {
    initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "volas_rs").unwrap();
        crate::volas_rs(&module).unwrap();
        let scope = PyDict::new(py);
        scope
            .set_item("DataFrame", module.getattr("DataFrame").unwrap())
            .unwrap();
        py.run(
            c"
import os, numpy as np

big = np.ones(500_000, dtype=np.float64)  # 4 MB shared array
df = DataFrame({'close': [10.0 + i for i in range(10)]})
df['ema:3']
base_st = dict(df.__reduce__()[1][0])

cases = {
    'state': {
        **base_st,
        'computed': [dict(base_st['computed'][0], state=(9, big), state_before_last=None)],
    },
    'checkpoint_raw': {
        **base_st,
        'computed': [dict(base_st['computed'][0], checkpoint={'at': 5, 'state': None, 'raw': [('close', ('float64', big, None))]})],
    },
    'columns_height': {
        **base_st,
        'names': ['c0', 'c1'],
        'columns': [('float64', big, None)] * 2,
        'computed': [],
    },
    'lead_origin_zero': {
        **base_st,
        'names': ['close'],
        'columns': [base_st['columns'][0]],
        'computed': [],
        'lead_rows': 500_000,
        'lead': [('close', ('float64', big, None))],
    },
}
# Over-budget legal wide frame exceeding physical memory via memo sharing.
host = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGESIZE')
n_over = host // (4_000_000 * 8) + 2
chunk = np.zeros(4_000_000, dtype=np.float64)
cases['over_budget_columns'] = {
    **base_st,
    'names': [f'c{i}' for i in range(n_over)],
    'columns': [('float64', chunk, None)] * n_over,
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': len(chunk)},
    'computed': [],
}
# Zero-column raw warm-up checkpoint whose replay working set exceeds physical memory.
df_const = DataFrame({'close': [1.0]})
df_const['ema:5@(1)']
const_st = dict(df_const.__reduce__()[1][0])
over_work = host // 16 + 1
cases['zero_col_checkpoint_raw'] = {
    **const_st,
    'origin': over_work,
    'computed': [dict(
        const_st['computed'][0],
        since=0,
        valid_rows=1,
        first_present=None,
        state=None,
        state_before_last=None,
        checkpoint={'at': over_work - 1, 'state': None, 'raw_rows': over_work, 'raw': []},
        lost=None,
    )],
}
",
            Some(&scope),
            None,
        )
        .unwrap();
        let cases = scope.get_item("cases").unwrap().unwrap();
        let cases = cases.cast::<PyDict>().unwrap();
        for entry in crate::sequence::dict_items(cases) {
            let (name, payload) = entry.unwrap();
            let name: String = name.extract().unwrap();
            let payload = payload.cast::<PyDict>().unwrap();
            let (result, _calls, bytes) =
                allocation::measure(|| crate::pickle::_unpickle(py, payload));
            assert!(result.is_err(), "{name}: expected refusal");
            // Never copy the 4 MB or 32 MB payload buffers before rejecting.
            let ceiling = if name == "over_budget_columns" {
                2 * 1024 * 1024
            } else {
                256 * 1024
            };
            assert!(
                bytes < ceiling,
                "{name}: refusal allocated {bytes} bytes (ceiling {ceiling})"
            );
            eprintln!("unpickle refusal {name}: {bytes} Rust heap bytes");
        }
    });
}

#[test]
fn var_text_admit_fill_accepts_na_object_and_rejects_other_non_str() {
    initialize();
    Python::attach(|py| {
        crate::volas_rs(&PyModule::new(py, "volas_rs").unwrap()).unwrap();
        let np = py.import("numpy").unwrap();
        let dtypes = np.getattr("dtypes").unwrap();
        let string_dtype = dtypes.getattr("StringDType").unwrap();

        let plain = string_dtype
            .call0()
            .unwrap()
            .cast_into::<numpy::PyArrayDescr>()
            .unwrap();
        let bad = 123i64.into_pyobject(py).unwrap().into_any();
        let err = crate::export_target::flexible::admit_fill(&bad, &plain, &volas_core::MemoryBudget::host_default()).unwrap_err();
        assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py), "{err}");

        let kwargs = PyDict::new(py);
        kwargs.set_item("na_object", py.None()).unwrap();
        let with_none = string_dtype
            .call((), Some(&kwargs))
            .unwrap()
            .cast_into::<numpy::PyArrayDescr>()
            .unwrap();
        let none_val = py.None().into_bound(py);
        assert!(crate::export_target::flexible::admit_fill(&none_val, &with_none, &volas_core::MemoryBudget::host_default()).is_ok());
        assert!(crate::export_target::flexible::admit_fill(&bad, &with_none, &volas_core::MemoryBudget::host_default()).is_err());

        let kwargs_nan = PyDict::new(py);
        kwargs_nan.set_item("na_object", f64::NAN).unwrap();
        let with_nan = string_dtype
            .call((), Some(&kwargs_nan))
            .unwrap()
            .cast_into::<numpy::PyArrayDescr>()
            .unwrap();
        let fresh_nan = f64::NAN.into_pyobject(py).unwrap().into_any();
        assert!(crate::export_target::flexible::admit_fill(&fresh_nan, &with_nan, &volas_core::MemoryBudget::host_default()).is_ok());
        assert!(crate::export_target::flexible::admit_fill(&bad, &with_nan, &volas_core::MemoryBudget::host_default()).is_err());
    });
}

#[test]
fn arrow_column_plan_reports_materialized_dtype_and_index_widening() {
    initialize();
    Python::attach(|py| {
        let pa = py.import("pyarrow").unwrap();
        let arr = pa
            .call_method1("array", (vec![1i32, 2i32], pa.call_method0("int32").unwrap()))
            .unwrap();
        let plan = crate::frame_input::Inspected::inspect(&arr, None, &volas_core::MemoryBudget::host_default()).unwrap();
        let budget = plan.budget();
        assert_eq!(budget.dtype(), Some(volas_core::DType::I32));
        assert_eq!(budget.index_widening_bytes(), 16);
    });
}
