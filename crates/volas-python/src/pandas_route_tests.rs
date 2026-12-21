use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::ffi::c_str;
use pyo3::prelude::*;
use volas_core::{FloatNaNMode, MemoryBudget};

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
                use volas_core::materialization::{AllocLayout, BufferLayout, ValidityLayout};
                let value_bytes = match dtype {
                    DType::I32 => BufferLayout::<i32>::new(rows_usize).exact_bytes().unwrap(),
                    DType::I64 => BufferLayout::<i64>::new(rows_usize).exact_bytes().unwrap(),
                    DType::F32 => BufferLayout::<f32>::new(rows_usize).exact_bytes().unwrap(),
                    DType::F64 => BufferLayout::<f64>::new(rows_usize).exact_bytes().unwrap(),
                    DType::Bool => BufferLayout::<bool>::new(rows_usize).exact_bytes().unwrap(),
                    _ => unreachable!(),
                };
                let validity_bytes = if missing {
                    ValidityLayout::new(rows_usize).exact_bytes().unwrap()
                } else {
                    0
                };
                let cap = (value_bytes + validity_bytes) as u64;
                let payload_cap = rows * width + if missing { rows.div_ceil(64) * 8 } else { 0 };
                let col = inspect().materialize(&mut volas_core::MemoryBudget::with_cap(cap), None).unwrap();
                if cap > 0 {
                    let error = inspect().materialize(&mut volas_core::MemoryBudget::with_cap(cap - 1), None).unwrap_err();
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
            let error = plan.build(&mut volas_core::MemoryBudget::with_cap(cap), None).unwrap_err();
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

        use volas_core::materialization::{AllocLayout, BufferLayout, ValidityLayout};
        let dense_cap = BufferLayout::<f32>::new(2).exact_bytes().unwrap() as u64;
        let masked_cap = (BufferLayout::<f32>::new(2).exact_bytes().unwrap()
            + ValidityLayout::new(2).exact_bytes().unwrap()) as u64;
        let dense = inspect(None).materialize(&mut volas_core::MemoryBudget::with_cap(dense_cap), None).unwrap();
        assert_eq!(dense.null_count(), 0);
        assert_eq!(dense.nan_count(), 1);
        let error = inspect(Some(FloatNaNMode::AsNA)).materialize(&mut volas_core::MemoryBudget::with_cap(masked_cap - 1), None).unwrap_err();
        assert!(error.is_instance_of::<PyMemoryError>(py));
        let masked = inspect(Some(FloatNaNMode::AsNA)).materialize(&mut volas_core::MemoryBudget::with_cap(masked_cap), None).unwrap();
        assert_eq!(masked.null_count(), 1);
        assert_eq!(masked.nan_count(), 0);
        assert_eq!(masked.get_f64(1), f64::INFINITY);
    });
}

#[test]
fn check_export_owns_the_complete_dtype_matrix() {
    use crate::export_target::{check_export, ExportFamily};
    use volas_core::VolasError;

    for family in [
        ExportFamily::Float,
        ExportFamily::Integer,
        ExportFamily::Bool,
        ExportFamily::Instant,
        ExportFamily::Duration,
    ] {
        assert!(matches!(
            check_export(DType::Utf8, family),
            Err(VolasError::DType(_))
        ));
    }
    for family in [ExportFamily::Instant, ExportFamily::Duration] {
        assert!(matches!(
            check_export(DType::F64, family),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            check_export(DType::F32, family),
            Err(VolasError::DType(_))
        ));
        assert!(matches!(
            check_export(DType::Bool, family),
            Err(VolasError::DType(_))
        ));
    }
    assert!(matches!(
        check_export(DType::Datetime, ExportFamily::Duration),
        Err(VolasError::DType(_))
    ));
    assert!(matches!(
        check_export(DType::Datetime, ExportFamily::Bool),
        Err(VolasError::DType(_))
    ));
    assert!(check_export(DType::Datetime, ExportFamily::Instant).is_ok());
    assert!(check_export(DType::I64, ExportFamily::Instant).is_ok());
    assert!(check_export(DType::Bool, ExportFamily::Bool).is_ok());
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
