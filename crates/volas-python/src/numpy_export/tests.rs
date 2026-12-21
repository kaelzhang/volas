use super::*;
use pyo3::exceptions::PyMemoryError;
use pyo3::types::PyString;
use volas_core::{Index, IndexKind, Tz};

#[test]
fn matrix_export_uses_one_row_major_destination() {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 30_000;
        let cols = vec![Column::f64(vec![1.0; n]), Column::f64(vec![-0.0; n])];
        let source = volas_core::DataFrame::new(vec!["high".into(), "low".into()], cols, None).unwrap();
        let frame = crate::frame::PyDataFrame::plain(source).unwrap();
        let export = || frame.to_numpy(py, None, None).unwrap();
        let _ = export();
        let (array, calls, bytes) = crate::entry_budget::measure_layout(
            n * 2 * size_of::<f64>(), align_of::<f64>(),
            export,
        );
        assert_eq!((calls, bytes), (1, 480_000));
        let array = array.cast::<numpy::PyArray2<f64>>().unwrap();
        assert_eq!(array.shape(), &[n, 2]);
        assert!(array.is_c_contiguous());
        let handle = array.readonly();
        let values = handle.as_slice().unwrap();
        assert_eq!(values[1].to_bits(), (-0.0f64).to_bits());
        assert_eq!(size_of_val(values), 480_000);
        assert!(values.chunks_exact(2).all(|row| row[0] == 1.0 && row[1].to_bits() == (-0.0f64).to_bits()));

        let (_, (_, allocated_bytes)) = crate::entry_budget::measure_native_matrix(export);
        assert!((480_000..484_096).contains(&allocated_bytes), "{allocated_bytes}");
    });
}

#[test]
fn mixed_row_major_export_preserves_float_words_and_ignores_missing_integer_payload() {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let dtype = PyString::new(py, "float64").into_any();
        let valid = Validity::from_valid_iter(2, [false, true]).unwrap();
        let integers = Column::from_i64_buffer(vec![i64::MAX, 1 << 53].into(), valid).unwrap();
        let columns = [integers, Column::f64(vec![-0.0, 1.5])];
        let matrix = columns_to_numpy_with(
            py, &columns, ColumnNames::Single(None), 2, &dtype, None, true,
        ).unwrap();
        let matrix = matrix.cast::<numpy::PyArray2<f64>>().unwrap();
        assert_eq!(matrix.shape(), &[2, 2]);
        let matrix = matrix.readonly();
        let values = matrix.as_slice().unwrap();
        assert!(values[0].is_nan());
        assert_eq!(values[1].to_bits(), (-0.0f64).to_bits());
        assert_eq!(values[2], (1_u64 << 53) as f64);
        assert_eq!(values[3], 1.5);

        let nan = f64::from_bits(0xfff8_0000_0000_0024);
        let columns = [
            Column::f64(vec![-0.0, nan, 1.0]),
            Column::f32(vec![-0.0, f32::NAN, f32::from_bits(1)]),
            Column::i64_from_options([Some(1 << 53), None, Some(-2)]),
            Column::bool_from_options([None, Some(false), Some(true)]),
        ];
        let matrix = columns_to_numpy_with(
            py, &columns, ColumnNames::Single(None), 3, &dtype, None, true,
        ).unwrap();
        let matrix = matrix.cast::<numpy::PyArray2<f64>>().unwrap();
        assert_eq!(matrix.shape(), &[3, 4]);
        let expected = [
            -0.0, -0.0, (1_u64 << 53) as f64, f64::NAN,
            nan, f64::NAN, f64::NAN, 0.0,
            1.0, 2.0f64.powi(-149), -2.0, 1.0,
        ];
        assert!(matrix.readonly().as_slice().unwrap().iter().map(|value| value.to_bits())
            .eq(expected.map(f64::to_bits)));
    });
}

#[test]
fn export_allocations_return_memory_error_when_allocator_refuses() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let n = 1024;
        let cols = [Column::f64(vec![1.0; n]), Column::f64(vec![2.0; n])];
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            2 * n * size_of::<f64>(),
            align_of::<f64>(),
            || matrix_to_numpy(py, &cols, n, None, &volas_core::MemoryBudget::tracked()),
        );
        assert!(fired, "expected matrix_cells allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

        let col = Column::f64(vec![1.0; n]);
        let mut build = masked_plan(py, std::slice::from_ref(&col), n, false)
            .unwrap()
            .admit_in("test masked", &volas_core::MemoryBudget::tracked())
            .unwrap();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<f64>(),
            align_of::<f64>(),
            || build_default(py, &mut build, &col, None),
        );
        assert!(fired, "expected encoded allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

        let dt_index = Index::new(
            None,
            IndexKind::Datetime((0..n as i64).collect::<Vec<_>>().into(), Tz::Naive),
        )
        .unwrap();
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<i64>(),
            align_of::<i64>(),
            || crate::convert::index_values_in(py, &dt_index, &volas_core::MemoryBudget::tracked()),
        );
        assert!(fired, "expected datetime index copy to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

        let i32_col = Column::i32(vec![1; n]);
        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<f64>(),
            align_of::<f64>(),
            || encoded_f64(&i32_col, f64::NAN),
        );
        assert!(fired, "expected encoded_f64 allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<i64>(),
            align_of::<i64>(),
            || encoded_i64(&i32_col, 0),
        );
        assert!(fired, "expected encoded_i64 allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));

        let (res, fired) = crate::entry_budget::refuse_next_layout(
            n * size_of::<bool>(),
            align_of::<bool>(),
            || i32_col.validity_mask(false).map_err(pyerr),
        );
        assert!(fired, "expected validity_mask(false) allocation to hit refusal");
        assert!(res.unwrap_err().is_instance_of::<PyMemoryError>(py));
    });
}
