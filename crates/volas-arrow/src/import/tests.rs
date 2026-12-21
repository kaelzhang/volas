use super::*;

#[test]
fn a_float_remask_preserves_the_borrow_and_nan_payload() {
    use arrow_array::Float32Array;

    let array = Float32Array::from(vec![1.0, f32::from_bits(0x7fc0_1234)]);
    let src: ArrayRef = std::sync::Arc::new(array);
    let dense = column_from_arrow_with(&src, ImportOptions::default()).unwrap();
    let volas_core::ColumnView::F32(values, validity) = dense.view() else {
        panic!("expected float32");
    };
    assert!(values.is_borrowed());
    assert_eq!(values[1].to_bits(), 0x7fc0_1234);
    assert!(!validity.has_nulls());

    let options = ImportOptions {
        nan_to_na: FloatNaNMode::AsNA,
        ..Default::default()
    };
    let masked = column_from_arrow_with(&src, options).unwrap();
    let volas_core::ColumnView::F32(values, validity) = masked.view() else {
        panic!("expected float32");
    };
    assert!(values.is_borrowed());
    assert!(validity.is_valid(0) && !validity.is_valid(1));
    let error = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(7), ..options })
        .unwrap_err();
    assert!(error.to_string().contains("max_bytes=7"), "{error}");
}

#[test]
fn unaligned_needs_validity_matches_readable_for_null_and_nan_as_na() {
    use std::sync::Arc;
    use arrow_array::types::Int8Type;
    use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

    let f64_array = Float64Array::from(vec![1.0_f64, f64::NAN]);
    let f64_unaligned = Imported::from_unaligned(f64_array.to_data());
    let f64_readable = Imported::from_readable(Arc::new(f64_array));
    assert!(chunks::needs_validity(&f64_unaligned, FloatNaNMode::AsNA).unwrap());
    assert!(!chunks::needs_validity(&f64_unaligned, FloatNaNMode::Preserve).unwrap());
    assert_eq!(
        chunks::needs_validity(&f64_unaligned, FloatNaNMode::AsNA).unwrap(),
        chunks::needs_validity(&f64_readable, FloatNaNMode::AsNA).unwrap(),
    );
    assert_eq!(
        chunks::needs_validity(&f64_unaligned, FloatNaNMode::Preserve).unwrap(),
        chunks::needs_validity(&f64_readable, FloatNaNMode::Preserve).unwrap(),
    );

    let f32_unaligned =
        Imported::from_unaligned(Float32Array::from(vec![1.0_f32, f32::NAN]).to_data());
    assert!(chunks::needs_validity(&f32_unaligned, FloatNaNMode::AsNA).unwrap());
    assert!(!chunks::needs_validity(&f32_unaligned, FloatNaNMode::Preserve).unwrap());

    let null_unaligned = Imported::from_unaligned(NullArray::new(2).to_data());
    assert!(chunks::needs_validity(&null_unaligned, FloatNaNMode::Preserve).unwrap());
    assert!(chunks::needs_validity(&null_unaligned, FloatNaNMode::AsNA).unwrap());

    let empty_null = Imported::from_unaligned(NullArray::new(0).to_data());
    assert!(!chunks::needs_validity(&empty_null, FloatNaNMode::Preserve).unwrap());

    let dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
    let dict =
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_values).unwrap();
    let dict_unaligned = Imported::from_unaligned(dict.to_data());
    assert!(chunks::needs_validity(&dict_unaligned, FloatNaNMode::AsNA).unwrap());
    assert!(!chunks::needs_validity(&dict_unaligned, FloatNaNMode::Preserve).unwrap());

    let null_values: ArrayRef = Arc::new(NullArray::new(1));
    let null_dict =
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8]), null_values).unwrap();
    let null_dict_unaligned = Imported::from_unaligned(null_dict.to_data());
    assert!(chunks::needs_validity(&null_dict_unaligned, FloatNaNMode::Preserve).unwrap());
}

#[test]
fn planning_writing_and_borrowing_agree_on_presence_for_dict_null_and_nan_as_na() {
    use std::sync::Arc;
    use arrow_array::types::Int8Type;
    use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

    let check = |src: &ArrayRef, mode: FloatNaNMode, expected: &[bool]| {
        let expected_mask = expected.iter().any(|&v| !v);
        let readable = Imported::from_readable(src.clone());
        let unaligned = Imported::from_unaligned(src.to_data());
        assert_eq!(chunks::needs_validity(&readable, mode).unwrap(), expected_mask);
        assert_eq!(chunks::needs_validity(&unaligned, mode).unwrap(), expected_mask);

        let row_present: Vec<bool> =
            (0..src.len()).map(|i| chunks::present(src, i, mode)).collect();
        assert_eq!(row_present, expected);

        for copy in [false, true] {
            let col = column_from_arrow_with(
                src,
                ImportOptions {
                    copy,
                    max_bytes: None,
                    nan_to_na: mode,
                },
            )
            .unwrap();
            assert_eq!(col.len(), expected.len());
            assert_eq!(col.validity().has_nulls(), expected_mask);
            let actual: Vec<bool> = (0..col.len()).map(|i| col.is_valid(i)).collect();
            assert_eq!(actual, expected);
        }
    };

    let f64_full: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN, 3.0]));
    check(&f64_full, FloatNaNMode::AsNA, &[true, false, true]);
    check(&f64_full, FloatNaNMode::Preserve, &[true, true, true]);
    let f64_tail = f64_full.slice(2, 1);
    check(&f64_tail, FloatNaNMode::AsNA, &[true]);
    let f64_finite: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, 2.0]));
    check(&f64_finite, FloatNaNMode::AsNA, &[true, true]);

    let f32_nan: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
    check(&f32_nan, FloatNaNMode::AsNA, &[true, false]);
    check(&f32_nan, FloatNaNMode::Preserve, &[true, true]);
    let f32_finite: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, 2.0]));
    check(&f32_finite, FloatNaNMode::AsNA, &[true, true]);

    let null_two: ArrayRef = Arc::new(NullArray::new(2));
    check(&null_two, FloatNaNMode::Preserve, &[false, false]);
    check(&null_two, FloatNaNMode::AsNA, &[false, false]);
    let null_empty: ArrayRef = Arc::new(NullArray::new(0));
    check(&null_empty, FloatNaNMode::Preserve, &[]);
    check(&null_empty, FloatNaNMode::AsNA, &[]);

    let f64_dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
    let f64_dict_ref_nan: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![0i8, 1]),
            f64_dict_values.clone(),
        )
        .unwrap(),
    );
    check(&f64_dict_ref_nan, FloatNaNMode::AsNA, &[true, false]);
    check(&f64_dict_ref_nan, FloatNaNMode::Preserve, &[true, true]);
    let f64_dict_unref_nan: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), f64_dict_values)
            .unwrap(),
    );
    check(&f64_dict_unref_nan, FloatNaNMode::AsNA, &[true, true]);

    let f32_dict_values: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
    let f32_dict: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), f32_dict_values)
            .unwrap(),
    );
    check(&f32_dict, FloatNaNMode::AsNA, &[true, false]);
    check(&f32_dict, FloatNaNMode::Preserve, &[true, true]);

    let null_dict_values: ArrayRef = Arc::new(NullArray::new(1));
    let null_dict: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), null_dict_values)
            .unwrap(),
    );
    check(&null_dict, FloatNaNMode::Preserve, &[false, false]);
    check(&null_dict, FloatNaNMode::AsNA, &[false, false]);

    let valid_leaf: ArrayRef = Arc::new(Float64Array::from(vec![10.0_f64, 20.0]));
    let dict_null_key: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![Some(0i8), None]), valid_leaf)
            .unwrap(),
    );
    check(&dict_null_key, FloatNaNMode::AsNA, &[true, false]);

    let nullable_leaf: ArrayRef = Arc::new(Float64Array::from(vec![Some(10.0_f64), None]));
    let dict_null_leaf: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), nullable_leaf)
            .unwrap(),
    );
    check(&dict_null_leaf, FloatNaNMode::Preserve, &[true, false]);

    let nested_dict: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_null_key)
            .unwrap(),
    );
    check(&nested_dict, FloatNaNMode::Preserve, &[true, false]);
}

#[test]
fn standalone_refusal_mapping_matches_ar7_contract() {
    // 1. Quantized ExplicitCap refusal: limit=100, q=64, used=64, logical=1 -> ValueError.
    let budget = MemoryBudget::with_cap_and_quantum(100, 64);
    let _held = budget.try_reserve(64, "prior").unwrap();
    let err = budget.try_reserve(1, "Arrow import").unwrap_err();
    let mapped = map_standalone_cap(true, err.clone());
    assert_eq!(
        mapped,
        VolasError::Value(
            "the Arrow import requested 1 bytes (requiring 64 additional reserved bytes, only 36 available under max_bytes=100)".into()
        )
    );
    // Non-standalone preserves VolasError::Memory.
    assert!(matches!(map_standalone_cap(false, err), VolasError::Memory(_)));

    // 2. ExplicitCap over-limit (requested > limit) -> ValueError.
    let over = VolasError::quantized_memory_failure(
        "cap",
        MemoryRefusalOrigin::ExplicitCap,
        128,
        128,
        36,
        100,
    );
    assert_eq!(
        map_standalone_cap(true, over),
        VolasError::Value("the Arrow import would materialize 128 bytes, over max_bytes=100".into())
    );

    // 3. HostCap over-limit & quantized -> ValueError.
    let host_over = VolasError::quantized_memory_failure(
        "host",
        MemoryRefusalOrigin::HostCap,
        u128::from(u64::MAX) + 16,
        u128::from(u64::MAX) + 16,
        0,
        4096,
    );
    assert_eq!(
        map_standalone_cap(true, host_over),
        VolasError::Value(format!(
            "the Arrow import would materialize {} bytes, over the host's physical memory of 4096 bytes",
            u128::from(u64::MAX) + 16
        ))
    );
    let host_quantized = VolasError::quantized_memory_failure(
        "host",
        MemoryRefusalOrigin::HostCap,
        1,
        64,
        36,
        4096,
    );
    assert_eq!(
        map_standalone_cap(true, host_quantized),
        VolasError::Value(
            "the Arrow import requested 1 bytes (requiring 64 additional reserved bytes, only 36 available under the host's physical memory of 4096 bytes)".into()
        )
    );

    // 4. Allocator OOM remains VolasError::Memory even in standalone mode.
    let oom = VolasError::allocator_failure(1, "Arrow borrowed keepalive");
    assert!(matches!(
        map_standalone_cap(true, oom),
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::Allocator
    ));
}
