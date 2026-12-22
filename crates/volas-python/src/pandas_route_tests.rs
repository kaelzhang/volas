use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::ffi::c_str;
use pyo3::prelude::*;
use volas_core::budget::MemoryBudget;
use volas_core::FloatNaNMode;

use super::{ColumnPlan, DType, PandasColumnPlan, PandasInspectCtx};

#[test]
fn native_nullable_materialization_uses_exact_byte_caps() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let pd = py.import("pandas").unwrap();
        let ctx = PandasInspectCtx::new(&pd).unwrap();
        let samples = PyModule::from_code(
            py,
            c_str!(r#"
import pandas as pd

def make(dtype, rows, missing):
    cells = [0] * (2 * rows)
    for row in range(rows):
        cells[2 * row] = None if missing and row == 65 else row % 2
    return pd.array(cells[::-1], dtype=dtype)[::-2]
"#),
            c_str!("nullable_samples.py"),
            c_str!("nullable_samples"),
        ).unwrap();

        for (name, dtype, width) in [
            ("Int32", DType::I32, 4),
            ("Int64", DType::I64, 8),
            ("Float32", DType::F32, 4),
            ("Float64", DType::F64, 8),
            ("boolean", DType::Bool, 1),
        ] {
            for (rows, missing) in [(67u64, true), (67, false), (0, false)] {
                let array = samples.call_method1("make", (name, rows, missing)).unwrap();
                let inspect = || PandasColumnPlan::inspect(&ctx, &array, false, None, &MemoryBudget::tracked()).unwrap();
                let rows_usize = rows as usize;
                let value_bytes = crate::frame_input::fixed_bytes(dtype, rows_usize, false);
                let validity_bytes = if missing {
                    crate::frame_input::mask_bytes(rows_usize)
                } else {
                    0
                };
                let cap = (value_bytes + validity_bytes) as u64;
                let payload_cap = rows * width + if missing { rows.div_ceil(64) * 8 } else { 0 };
                let col = inspect().materialize(&mut MemoryBudget::with_cap(cap), None).unwrap();
                if cap > 0 {
                    let error = inspect().materialize(&mut MemoryBudget::with_cap(cap - 1), None).unwrap_err();
                    assert!(error.is_instance_of::<PyMemoryError>(py), "{name}: {error}");
                }
                let budget = inspect().budget();
                assert_eq!(budget.peak, value_bytes, "{name}");
                assert_eq!(budget.retained, budget.peak, "{name}");
                assert_eq!(col.storage_bytes(), u128::from(payload_cap), "{name}");
                assert_eq!(col.dtype(), dtype);
                assert_eq!(col.len() as u64, rows);
                assert_eq!(col.validity().bitmap().is_some(), missing, "{name}");
                for row in 0..col.len() {
                    let present = !missing || row != 65;
                    assert_eq!(col.is_valid(row), present, "{name} row {row}");
                    if present {
                        assert_eq!(col.get_f64(row), f64::from((row % 2) as u8), "{name} row {row}");
                    }
                }
            }
        }
    });
}

#[test]
fn missing_native_mask_is_refused_before_public_conversion() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let pd = py.import("pandas").unwrap();
        let ctx = PandasInspectCtx::new(&pd).unwrap();
        let samples = PyModule::from_code(
            py,
            c_str!(r#"
import pandas as pd

arr = pd.array([1, None, 3], dtype="Int32")
calls = []

def public_values():
    calls.append("tolist")
    return [7, None, 9]

arr.tolist = public_values
"#),
            c_str!("nullable_backing.py"),
            c_str!("nullable_backing"),
        ).unwrap();
        let array = samples.getattr("arr").unwrap();
        let calls = samples.getattr("calls").unwrap();
        let inspect = || PandasColumnPlan::inspect(&ctx, &array, false, None, &MemoryBudget::tracked()).unwrap();
        let short = inspect();
        let enough = inspect();
        array.delattr("_mask").unwrap();

        let peak = (3 * crate::sequence::LIST_SLOT + 3 * (8 + 4) + 2 * 8) as u64;
        for (plan, cap) in [(short, peak - 1), (enough, peak)] {
            let error = plan.build(&mut MemoryBudget::with_cap(cap), None).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py), "{error}");
            assert_eq!(error.value(py).str().unwrap().to_str().unwrap(), "pandas masked array is missing its _mask buffer");
            assert_eq!(calls.len().unwrap(), 0);
        }
    });
}

#[test]
fn nullable_float_override_admits_a_bitmap_and_preserves_dense_nan_by_default() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let pd = py.import("pandas").unwrap();
        let ctx = PandasInspectCtx::new(&pd).unwrap();
        let module = PyModule::from_code(
            py, c_str!(r#"
import numpy as np
import pandas as pd

source = pd.arrays.FloatingArray(np.array([np.nan, np.inf], dtype=np.float32),
                                 np.array([False, False]))
"#), c_str!("nullable_nan.py"), c_str!("nullable_nan"),
        ).unwrap();
        let array = module.getattr("source").unwrap();
        let inspect = |mode| PandasColumnPlan::inspect(&ctx, &array, false, mode, &MemoryBudget::tracked()).unwrap();

        let dense_cap = crate::frame_input::fixed_bytes(DType::F32, 2, false) as u64;
        let masked_cap = crate::frame_input::fixed_bytes(DType::F32, 2, true) as u64;
        let dense = inspect(None).materialize(&mut MemoryBudget::with_cap(dense_cap), None).unwrap();
        assert_eq!(dense.null_count(), 0);
        assert_eq!(dense.nan_count(), 1);
        let error = inspect(Some(FloatNaNMode::AsNA)).materialize(&mut MemoryBudget::with_cap(masked_cap - 1), None).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        let masked = inspect(Some(FloatNaNMode::AsNA)).materialize(&mut MemoryBudget::with_cap(masked_cap), None).unwrap();
        assert_eq!(masked.null_count(), 1);
        assert_eq!(masked.nan_count(), 0);
        assert_eq!(masked.get_f64(1), f64::INFINITY);
    });
}

#[test]
fn check_export_owns_the_complete_dtype_matrix() {
    use crate::series::PySeries;
    use volas_core::{Column, Series};

    crate::entry_budget::initialize();
    Python::attach(|py| {
        crate::ensure_test_volas_rs(py).unwrap();
        let np = py.import("numpy").unwrap();
        let dtype_error = py.import("volas.errors").unwrap().getattr("DTypeError").unwrap();
        let series_of = |col: Column| PySeries {
            inner: Series::from_column(None, col).unwrap(),
        };
        let export = |s: &PySeries, target: &str| {
            let descr = np.call_method1("dtype", (target,)).unwrap();
            s.to_numpy(py, Some(descr), None)
        };

        let utf8 = series_of(Column::str(vec!["a".into()]));
        for target in ["float64", "int64", "bool", "datetime64[ns]", "timedelta64[ns]"] {
            let err = export(&utf8, target).unwrap_err();
            assert!(
                err.value(py).is_instance(&dtype_error).unwrap(),
                "Utf8 -> {target}: expected DTypeError, got {err}"
            );
        }

        let f64_s = series_of(Column::f64(vec![1.0]));
        let f32_s = series_of(Column::f32(vec![1.0]));
        let bool_s = series_of(Column::bool(vec![true]));
        for (label, s) in [("F64", &f64_s), ("F32", &f32_s), ("Bool", &bool_s)] {
            for target in ["datetime64[ns]", "timedelta64[ns]"] {
                let err = export(s, target).unwrap_err();
                assert!(
                    err.value(py).is_instance(&dtype_error).unwrap(),
                    "{label} -> {target}: expected DTypeError, got {err}"
                );
            }
        }

        let dt_s = series_of(Column::datetime(vec![0]).unwrap());
        for target in ["timedelta64[ns]", "bool"] {
            let err = export(&dt_s, target).unwrap_err();
            assert!(
                err.value(py).is_instance(&dtype_error).unwrap(),
                "Datetime -> {target}: expected DTypeError, got {err}"
            );
        }

        let i64_s = series_of(Column::i64(vec![0]));
        for (s, target) in [
            (&dt_s, "datetime64[ns]"),
            (&i64_s, "datetime64[ns]"),
            (&bool_s, "bool"),
            (&f64_s, "float64"),
            (&f32_s, "float64"),
            (&i64_s, "int64"),
        ] {
            let arr = export(s, target).unwrap();
            assert_eq!(
                arr.getattr("dtype").unwrap().str().unwrap().to_str().unwrap(),
                target
            );
        }
    });
}

#[test]
fn unchanged_arrow_source_propagates_its_allocation_failure() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let pd = py.import("pandas").unwrap();
        let ctx = PandasInspectCtx::new(&pd).unwrap();
        let fixture = PyModule::from_code(
            py,
            c_str!("import pandas as pd\nsource = pd.array(range(137), dtype='int64[pyarrow]')"),
            c_str!("arrow_source.py"),
            c_str!("arrow_source"),
        ).unwrap();
        let source = fixture.getattr("source").unwrap();
        let mut budget = MemoryBudget::tracked();
        let inspected = PandasColumnPlan::inspect(&ctx, &source, false, None, &budget).unwrap();
        let (result, fired) = crate::entry_budget::refuse_next_layout(
            137 * size_of::<i64>(), align_of::<i64>(), || inspected.build(&mut budget, None),
        );
        assert!(fired);
        assert!(result.unwrap_err().is_instance_of::<PyMemoryError>(py));
        assert_eq!(source.get_item(136).unwrap().extract::<i64>().unwrap(), 136);
    });
}
