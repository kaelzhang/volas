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
    use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
    use arrow_array::types::Int8Type;
    use arrow_array::{
        Decimal128Array, DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray,
    };

    let import_c_data = |data: &arrow_data::ArrayData, mode: FloatNaNMode| -> Column {
        let (mut array, schema) = to_ffi(data).unwrap();
        // SAFETY: arrow-rs just exported the live C-Data pair.
        let input = unsafe {
            ArrowInput::from_c_capsules(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
            )
        }
        .unwrap();
        input
            .into_column(ImportOptions {
                copy: false,
                max_bytes: None,
                nan_to_na: mode,
            })
            .unwrap()
    };

    let check_pair = |src: &ArrayRef, mode: FloatNaNMode, expected: &[bool]| {
        let expected_mask = expected.iter().any(|&v| !v);
        let aligned = column_from_arrow_with(
            src,
            ImportOptions {
                copy: false,
                max_bytes: None,
                nan_to_na: mode,
            },
        )
        .unwrap();
        let via_c = import_c_data(&src.to_data(), mode);
        assert_eq!(aligned.validity().has_nulls(), expected_mask);
        assert_eq!(via_c.validity().has_nulls(), expected_mask);
        let aligned_valid: Vec<bool> = (0..aligned.len()).map(|i| aligned.is_valid(i)).collect();
        let via_c_valid: Vec<bool> = (0..via_c.len()).map(|i| via_c.is_valid(i)).collect();
        assert_eq!(aligned_valid, expected);
        assert_eq!(via_c_valid, expected);
    };

    let f64_array: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
    check_pair(&f64_array, FloatNaNMode::AsNA, &[true, false]);
    check_pair(&f64_array, FloatNaNMode::Preserve, &[true, true]);

    let f32_array: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
    check_pair(&f32_array, FloatNaNMode::AsNA, &[true, false]);
    check_pair(&f32_array, FloatNaNMode::Preserve, &[true, true]);

    let null_two: ArrayRef = Arc::new(NullArray::new(2));
    check_pair(&null_two, FloatNaNMode::Preserve, &[false, false]);
    check_pair(&null_two, FloatNaNMode::AsNA, &[false, false]);

    let empty_null: ArrayRef = Arc::new(NullArray::new(0));
    check_pair(&empty_null, FloatNaNMode::Preserve, &[]);

    let dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
    let dict: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_values).unwrap(),
    );
    check_pair(&dict, FloatNaNMode::AsNA, &[true, false]);
    check_pair(&dict, FloatNaNMode::Preserve, &[true, true]);

    let null_values: ArrayRef = Arc::new(NullArray::new(1));
    let null_dict: ArrayRef = Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8]), null_values).unwrap(),
    );
    check_pair(&null_dict, FloatNaNMode::Preserve, &[false]);

    // Real C-ABI 8-byte-aligned (non-16-byte-aligned) Decimal128 buffer and dictionary over it.
    let decimals = Decimal128Array::from(vec![Some(100i128), None])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let dec_data = decimals.to_data();
    let raw_bytes = dec_data.buffers()[0].as_slice();
    let mut words = vec![0u64; raw_bytes.len() / 8 + 1];
    let skip = usize::from((words.as_ptr() as usize).is_multiple_of(16));
    for (word, chunk) in words[skip..].iter_mut().zip(raw_bytes.chunks(8)) {
        *word = u64::from_ne_bytes(chunk.try_into().unwrap());
    }
    let moved = arrow_buffer::Buffer::from_vec(words).slice_with_length(skip * 8, raw_bytes.len());
    assert_eq!(moved.as_ptr() as usize % 16, 8);
    // SAFETY: identical decimal values placed on Arrow's 8-byte alignment (not Rust's 16).
    let unaligned_dec = unsafe { dec_data.into_builder().buffers(vec![moved]).build_unchecked() };
    let aligned_dec =
        column_from_arrow_with(&(Arc::new(decimals) as ArrayRef), ImportOptions::default())
            .unwrap();
    let unaligned_col = import_c_data(&unaligned_dec, FloatNaNMode::Preserve);
    assert_eq!(unaligned_col.null_count(), 1);
    assert_eq!(
        unaligned_col.validity().has_nulls(),
        aligned_dec.validity().has_nulls()
    );
    assert_eq!(
        (0..unaligned_col.len())
            .map(|i| unaligned_col.is_valid(i))
            .collect::<Vec<_>>(),
        vec![true, false]
    );
}

#[test]
fn planning_writing_and_borrowing_agree_on_presence_for_dict_null_and_nan_as_na() {
    use std::sync::Arc;
    use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
    use arrow_array::types::Int8Type;
    use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

    let check = |src: &ArrayRef, mode: FloatNaNMode, expected: &[bool]| {
        let expected_mask = expected.iter().any(|&v| !v);
        let expected_nulls = expected.iter().filter(|&&v| !v).count();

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
            assert_eq!(col.null_count(), expected_nulls);
            let actual: Vec<bool> = (0..col.len()).map(|i| col.is_valid(i)).collect();
            assert_eq!(actual, expected);
        }

        let (mut array, schema) = to_ffi(&src.to_data()).unwrap();
        let nested_dict = matches!(
            src.data_type(),
            arrow_schema::DataType::Dictionary(_, v)
                if matches!(v.as_ref(), arrow_schema::DataType::Dictionary(..))
        );
        // SAFETY: fresh C-Data pair exported by arrow-rs.
        let ffi_in = unsafe {
            ArrowInput::from_c_capsules(
                (&mut array as *mut FFI_ArrowArray).cast(),
                (&schema as *const FFI_ArrowSchema).cast(),
            )
        };
        if nested_dict {
            let err = ffi_in.err().expect("C-Data rejects nested dictionaries");
            assert!(matches!(err, VolasError::Value(ref m) if m.contains("dictionary-encoded")), "{err:?}");
        } else {
            let via_ffi = ffi_in
                .unwrap()
                .into_column(ImportOptions {
                    copy: false,
                    max_bytes: None,
                    nan_to_na: mode,
                })
                .unwrap();
            assert_eq!(via_ffi.len(), expected.len());
            assert_eq!(via_ffi.null_count(), expected_nulls);
            let ffi_valid: Vec<bool> = (0..via_ffi.len()).map(|i| via_ffi.is_valid(i)).collect();
            assert_eq!(ffi_valid, expected);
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
    use std::sync::Arc;
    use arrow_array::Int64Array;

    let opts = BudgetImportOptions {
        copy: true,
        nan_to_na: FloatNaNMode::Preserve,
    };
    let req = size_of::<ArrowInput>() as u64;
    let q = req.next_power_of_two().max(64);
    let limit = q + q / 2;
    let available = limit - q;

    // 1. Quantized ExplicitCap refusal via public chunk-directory admission:
    // standalone maps to ValueError with exact AR7 wording; caller-budget keeps Memory.
    let budget = MemoryBudget::with_cap_and_quantum(limit, q);
    let _held = budget.try_reserve(u128::from(q), "prior").unwrap();
    let standalone_quantized =
        ArrowColumnImport::with_capacity_standalone_funded(opts, 1, &budget)
            .err()
            .expect("quantized explicit cap refusal");
    assert_eq!(
        standalone_quantized,
        VolasError::Value(format!(
            "the Arrow import requested {req} bytes (requiring {q} additional reserved bytes, only {available} available under max_bytes={limit})"
        ))
    );
    let caller_quantized = ArrowColumnImport::with_capacity_funded(opts, 1, &budget)
        .err()
        .expect("caller-budget quantized refusal");
    assert!(matches!(
        caller_quantized,
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap
    ));
    assert_eq!(budget.report().reserved_bytes, q);

    // 2. ExplicitCap over-limit (requested > limit) via column_from_arrow_with and
    // ArrowColumnImport::with_capacity_standalone_funded -> ValueError.
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![1i64; 16]));
    let over_col = column_from_arrow_with(
        &ints,
        ImportOptions {
            copy: true,
            max_bytes: Some(100),
            nan_to_na: FloatNaNMode::Preserve,
        },
    )
    .unwrap_err();
    assert_eq!(
        over_col,
        VolasError::Value("the Arrow import would materialize 128 bytes, over max_bytes=100".into())
    );
    let small_cap = req - 1;
    let small_budget = MemoryBudget::with_cap_and_quantum(small_cap, 1);
    let over_dir = ArrowColumnImport::with_capacity_standalone_funded(opts, 1, &small_budget)
        .err()
        .expect("over-limit directory refusal");
    assert_eq!(
        over_dir,
        VolasError::Value(format!(
            "the Arrow import would materialize {req} bytes, over max_bytes={small_cap}"
        ))
    );

    // 3. HostCap over-limit via public chunk-directory admission:
    // standalone -> ValueError citing host physical memory; caller-budget -> Memory(HostCap).
    let host_budget = MemoryBudget::tracked();
    let host_limit = host_budget.limit();
    let over_chunks = (host_limit / req + 1) as usize;
    let over_bytes = u128::from(over_chunks as u64) * u128::from(req);
    let host_over =
        ArrowColumnImport::with_capacity_standalone_funded(opts, over_chunks, &host_budget)
            .err()
            .expect("host-cap refusal");
    assert_eq!(
        host_over,
        VolasError::Value(format!(
            "the Arrow import would materialize {over_bytes} bytes, over the host's physical memory of {host_limit} bytes"
        ))
    );
    let host_caller = ArrowColumnImport::with_capacity_funded(opts, over_chunks, &host_budget)
        .err()
        .expect("caller-budget host-cap refusal");
    assert!(matches!(
        host_caller,
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::HostCap
    ));
}
