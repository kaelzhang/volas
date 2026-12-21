//! NumPy import holds one admitted output for every layout NumPy describes, and a
//! refusal its dtype alone decides allocates nothing first.
//!
//! Every case reads `ROWS` values: the widths volas widens to int64 (u8 / u4 / u2 / u1 /
//! i2 / i1) and datetime64 in two units, each contiguous, zero-stride, reversed, every
//! other element, and — wider than a byte — in the other byte order, forwards,
//! reversed and zero-stride. The frame plan prices one int64 output; the measured Rust heap bytes stay
//! within 10% of it, and the result is the contiguous native array's, bit for bit.
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use volas_core::Column;

use super::{allocation, initialize};
use crate::frame_input::Inspected;

const ROWS: usize = 1_000_000;

/// The fixtures: every layout of every widened dtype, its contiguous native twin (the
/// same values, regular and in this machine's byte order), and the entries that read
/// a NumPy array as a column.
const FIXTURES: &std::ffi::CStr = c"
import numpy as np

N = 1_000_000
DTYPES = ['<u8', '<u4', '<u2', 'u1', '<i2', 'i1', '<M8[ns]', '<M8[s]']

def layouts(dtype):
    dt = np.dtype(dtype)
    # 0..99 fits every width; a datetime counts N units from the epoch
    values = (np.arange(N, dtype='int64') if dt.kind == 'M' else np.arange(N) % 100).astype(dt)
    every_other = np.empty(2 * N, dt)
    every_other[::2] = values
    cases = {
        'contiguous': values,
        'zero-stride': np.broadcast_to(values[7:8], (N,)),
        'reversed': values[::-1],
        'every-other': every_other[::2],
    }
    if dt.itemsize > 1:
        swapped = values.astype(dt.newbyteorder('S'))
        cases['swapped'] = swapped
        cases['swapped-reversed'] = swapped[::-1]
        cases['swapped-zero-stride'] = np.broadcast_to(swapped[7:8], (N,))
    return cases

def native(a):
    return np.ascontiguousarray(a).astype(a.dtype.newbyteorder('='))

def expected(a):
    return native(a).astype('M8[ns]' if a.dtype.kind == 'M' else 'int64').view('int64')

ONES = np.ones(N)
INTS = DataFrame({'x': np.arange(N)})
STAMPS = DataFrame({'x': np.arange(N).astype('M8[ns]')})

def target(a):
    return STAMPS if a.dtype.kind == 'M' else INTS

def frame_cast(a):
    return DataFrame({'x': a}, dtype='int64' if a.dtype.kind == 'M' else 'float64')

def set_column(a):
    target(a)['x'] = a

def iloc_column(a):
    target(a).iloc[:, 0] = a

def loc_column(a):
    target(a).loc[:, 'x'] = a

ENTRIES = {
    'column': lambda a: DataFrame({'x': a}),
    'index': lambda a: DataFrame({'y': ONES}, index=a),
    'dtype=': frame_cast,
    'to_datetime': lambda a: to_datetime(a),
    'df[col] = arr': set_column,
    'iloc[:, 0] = arr': iloc_column,
    'loc[:, col] = arr': loc_column,
    'isin': lambda a: INTS.isin(a),
}
";

fn fixtures(py: Python<'_>) -> Bound<'_, PyDict> {
    initialize();
    let module = PyModule::new(py, "volas_rs").unwrap();
    crate::volas_rs(&module).unwrap();
    let scope = PyDict::new(py);
    for name in ["DataFrame", "to_datetime"] {
        scope.set_item(name, module.getattr(name).unwrap()).unwrap();
    }
    py.run(FIXTURES, Some(&scope), None).unwrap();
    scope
}

fn cases<'py>(scope: &Bound<'py, PyDict>) -> Vec<(String, String, Bound<'py, PyAny>)> {
    let mut out = Vec::new();
    let layouts = scope.get_item("layouts").unwrap().unwrap();
    for dtype in scope.get_item("DTYPES").unwrap().unwrap().try_iter().unwrap() {
        let dtype = dtype.unwrap();
        let cases = layouts.call1((&dtype,)).unwrap();
        for entry in crate::sequence::dict_items(cases.cast::<PyDict>().unwrap()) {
            let (layout, array) = entry.unwrap();
            out.push((dtype.extract().unwrap(), layout.extract().unwrap(), array));
        }
    }
    out
}

#[test]
fn numpy_column_import_holds_only_the_planned_output() {
    Python::attach(|py| {
        let scope = fixtures(py);
        let expected = scope.get_item("expected").unwrap().unwrap();
        let mut failures = Vec::new();
        use volas_core::materialization::{AllocLayout, BufferLayout, ValidityLayout};
        for (dtype, layout, array) in cases(&scope) {
            let plan = Inspected::inspect(&array, None, &volas_core::MemoryBudget::tracked()).unwrap().budget().peak;
            let values_bytes = BufferLayout::<i64>::new(ROWS).exact_bytes().unwrap();
            let validity = if dtype.contains('M') { ValidityLayout::new(ROWS).exact_bytes().unwrap() } else { 0 };
            assert_eq!(plan, values_bytes + validity, "{dtype} {layout}: one native output and its priced validity");
            let (column, _, bytes) = allocation::measure(|| {
                crate::coerce::pyany_to_column_named_in(
                    &array,
                    None,
                    None,
                    &mut volas_core::MemoryBudget::tracked(),
                )
            });
            let column = column.unwrap();
            let raw = expected.call1((&array,)).unwrap();
            let values = crate::numpy_input::numpy_input::<i64>(&raw).unwrap().unwrap().into_vec().unwrap();
            let want = if dtype.contains('M') { Column::datetime(values).unwrap() } else { Column::i64(values) };
            assert!(column.equals_exact(&want), "{dtype} {layout}: the contiguous native array's values");
            let ratio = bytes as f64 / plan as f64;
            eprintln!("column {dtype:>8} {layout:<16} heap/plan = {ratio:.3}");
            if ratio > 1.10 {
                failures.push(format!("{dtype} {layout}: {bytes} heap bytes for a {plan}-byte plan ({ratio:.2}x)"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    });
}

#[test]
fn numpy_entries_read_any_layout_at_the_contiguous_cost() {
    Python::attach(|py| {
        let scope = fixtures(py);
        let native = scope.get_item("native").unwrap().unwrap();
        let entries = scope.get_item("ENTRIES").unwrap().unwrap();
        let entries = entries.cast::<PyDict>().unwrap();
        let slack = ROWS * 8 / 10;
        let mut failures = Vec::new();
        for (dtype, layout, array) in cases(&scope) {
            if layout == "contiguous" {
                continue;
            }
            let twin = native.call1((&array,)).unwrap();
            for entry in crate::sequence::dict_items(entries) {
                let (name, call) = entry.unwrap();
                let name: String = name.extract().unwrap();
                let (twin_result, _, twin_bytes) = allocation::measure(|| call.call1((&twin,)));
                let (result, _, bytes) = allocation::measure(|| call.call1((&array,)));
                // the same values give the same answer, a refusal included
                assert_eq!(
                    result.as_ref().map(|_| ()).map_err(|e| e.to_string()),
                    twin_result.as_ref().map(|_| ()).map_err(|e| e.to_string()),
                    "{name} {dtype} {layout}"
                );
                eprintln!("{name:<18} {dtype:>8} {layout:<16} heap {bytes} (contiguous native {twin_bytes})");
                if bytes > twin_bytes + slack {
                    failures.push(format!("{name} {dtype} {layout}: {bytes} heap bytes, contiguous native {twin_bytes}"));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    });
}

/// Refusals the dtype alone decides — a label dtype, a cast — against every input the
/// plan names, raised before a value is read: under 64 KiB of heap for 8 MB inputs.
const REFUSALS: &std::ffi::CStr = c"
FLOATS = np.zeros(N)
STAMP = np.arange(N).astype('M8[ns]')
FRAME = DataFrame({'a': np.arange(N), 't': STAMP})
REFUSALS = {
    'float64 index': (lambda: DataFrame({}, index=FLOATS),
        'cannot use a float64 column as an index (only datetime / integer / string)'),
    'float32 index': (lambda: DataFrame({}, index=np.zeros(N, 'f4')),
        'cannot use a float32 column as an index (only datetime / integer / string)'),
    'bool index': (lambda: DataFrame({}, index=np.zeros(N, bool)),
        'cannot use a bool column as an index (only datetime / integer / string)'),
    'float index after a column': (lambda: DataFrame({'x': FLOATS}, index=FLOATS),
        'cannot use a float64 column as an index (only datetime / integer / string)'),
    'float index of a frame': (lambda: DataFrame(FRAME, index=FLOATS),
        'cannot use a float64 column as an index (only datetime / integer / string)'),
    'datetime to float64': (lambda: DataFrame({'a': FLOATS, 't': STAMP}, dtype='float64'),
        \"cannot cast a datetime column to float (lossy past 2^53 ns); use astype('int64') for the exact epoch nanoseconds\"),
    'datetime to float32': (lambda: DataFrame({'t': STAMP}, dtype='float32'),
        \"cannot cast a datetime column to float (lossy past 2^53 ns); use astype('int64') for the exact epoch nanoseconds\"),
    'datetime to int32': (lambda: DataFrame({'t': STAMP}, dtype='int32'),
        \"cannot cast a datetime column to int32 (epoch nanoseconds do not fit); use astype('int64') for the exact epoch nanoseconds\"),
    'datetime to bool': (lambda: DataFrame({'t': STAMP}, dtype='bool'),
        'cannot cast a datetime64[ns] column to bool'),
    'str to bool': (lambda: DataFrame({'s': np.full(N, 'x')}, dtype='bool'),
        'cannot cast a str column to bool'),
    'int32 epoch': (lambda: DataFrame({'i': np.zeros(N, 'i4')}, dtype='datetime64[s]'),
        'cannot read a int32 column as an epoch timestamp (need int64)'),
    'frame dtype=': (lambda: DataFrame(FRAME, dtype='float64'),
        \"cannot cast a datetime column to float (lossy past 2^53 ns); use astype('int64') for the exact epoch nanoseconds\"),
    'frame astype': (lambda: FRAME.astype({'a': 'float64', 't': 'float64'}),
        \"cannot cast a datetime column to float (lossy past 2^53 ns); use astype('int64') for the exact epoch nanoseconds\"),
}
";

#[test]
fn refusals_by_dtype_read_no_values() {
    Python::attach(|py| {
        let scope = fixtures(py);
        py.run(REFUSALS, Some(&scope), None).unwrap();
        let refusals = scope.get_item("REFUSALS").unwrap().unwrap();
        let mut failures = Vec::new();
        for entry in crate::sequence::dict_items(refusals.cast::<PyDict>().unwrap()) {
            let (name, case) = entry.unwrap();
            let name: String = name.extract().unwrap();
            let (call, message) = case.extract::<(Bound<'_, PyAny>, String)>().unwrap();
            let (result, _, bytes) = allocation::measure(|| call.call0());
            let error = result.expect_err(&name);
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py), "{name}: {error}");
            assert_eq!(error.value(py).to_string(), message, "{name}");
            eprintln!("refusal {name:<28} heap {bytes}");
            if bytes >= 64 * 1024 {
                failures.push(format!("{name}: {bytes} heap bytes before the refusal"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    });
}
