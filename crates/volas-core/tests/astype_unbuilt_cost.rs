//! A cast priced before its column is built — from the column's rows and its dtype when
//! known — never needs less than the same cast of the column once built.
use volas_core::{
    astype_str_cell_max, astype_str_payload_bytes, plan_astype_unbuilt, plan_column_op, CastTarget, Column, ColumnOp,
    ColumnOpPlan, DType,
};

/// Deterministic 64-bit patterns over every exponent and mantissa.
fn patterns(count: usize) -> impl Iterator<Item = u64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    std::iter::repeat_with(move || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        state
    })
    .take(count)
}

/// The UTF-8 bytes a one-cell column of `col`'s cell formats to.
fn text(col: Column) -> u128 {
    astype_str_payload_bytes(&col)
}

#[test]
fn a_cell_formats_to_at_most_the_widest_text_of_its_dtype() {
    // the widest each dtype writes
    assert_eq!(text(Column::f64(vec![-5e-324])), astype_str_cell_max(DType::F64));
    assert_eq!(text(Column::f64(vec![-2.225_073_858_507_201_4e-308])), astype_str_cell_max(DType::F64));
    assert_eq!(text(Column::f32(vec![-1e-45])), astype_str_cell_max(DType::F32));
    assert_eq!(text(Column::i64(vec![i64::MIN])), astype_str_cell_max(DType::I64));
    assert_eq!(text(Column::i32(vec![i32::MIN])), astype_str_cell_max(DType::I32));
    assert_eq!(text(Column::bool(vec![false])), astype_str_cell_max(DType::Bool));
    assert_eq!(text(Column::datetime(vec![i64::MAX]).unwrap()), astype_str_cell_max(DType::Datetime));
    assert_eq!(astype_str_cell_max(DType::Utf8), 0);
    for extreme in [f64::MAX, f64::MIN, f64::MIN_POSITIVE, -f64::MIN_POSITIVE, f64::EPSILON] {
        assert!(text(Column::f64(vec![extreme])) <= astype_str_cell_max(DType::F64), "{extreme}");
    }
    for extreme in [f32::MAX, f32::MIN, f32::MIN_POSITIVE, -f32::MIN_POSITIVE] {
        assert!(text(Column::f32(vec![extreme])) <= astype_str_cell_max(DType::F32), "{extreme}");
    }
    // any value: every exponent, subnormals included
    for bits in patterns(100_000) {
        let wide = f64::from_bits(bits);
        assert!(text(Column::f64(vec![wide])) <= astype_str_cell_max(DType::F64), "{wide:e}");
        let narrow = f32::from_bits(bits as u32);
        assert!(text(Column::f32(vec![narrow])) <= astype_str_cell_max(DType::F32), "{narrow:e}");
        let instant = bits as i64;
        assert!(text(Column::datetime(vec![instant]).unwrap()) <= astype_str_cell_max(DType::Datetime), "{instant}");
    }
}

/// Columns of every dtype holding their widest cells, with and without a missing one.
fn built() -> Vec<Column> {
    vec![
        Column::f64(vec![-5e-324, f64::NAN, 1.5]),
        Column::f64(vec![-5e-324, 2.0, 1.5]),
        Column::f32(vec![-1e-45, f32::NAN]),
        Column::i64_from_options([Some(i64::MIN), None]),
        Column::i64(vec![i64::MIN, 7]),
        Column::i32(vec![i32::MIN, 3]),
        Column::bool_from_options([Some(false), None]),
        Column::bool(vec![false, true]),
        { let values = vec![i64::MAX, volas_core::datetime::NAT]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() },
        Column::str_from_options([Some("text".to_owned()), None]),
        Column::str(vec!["12".to_owned(), "x".to_owned()]),
    ]
}

#[test]
fn a_cast_priced_before_its_column_is_built_needs_no_less_than_once_it_is() {
    for col in built() {
        for target in DType::ALL {
            let cast = plan_column_op(&col, ColumnOp::Astype(target));
            for dtype in [Some(col.dtype()), None] {
                let unbuilt = plan_astype_unbuilt(dtype, col.len(), target, None);
                let at = format!("{} -> {target} priced as {dtype:?}", col.dtype());
                assert!(unbuilt.persistent_bytes() >= cast.persistent_bytes(), "{at}");
                assert!(unbuilt.transient_bytes() >= cast.transient_bytes(), "{at}");
            }
        }
    }
}

#[test]
fn a_frame_cast_priced_before_its_columns_are_built_needs_no_less_than_once_they_are() {
    let cols = built();
    for target in DType::ALL {
        let targets: Vec<(usize, CastTarget)> = (0..cols.len()).map(|pos| (pos, CastTarget::DType(target))).collect();
        let cast = ColumnOpPlan::for_astype(&cols, &targets, 100, "cast frame bytes");
        for known in [true, false] {
            let unbuilt: Vec<_> = cols.iter().map(|col| (known.then(|| col.dtype()), col.len(), None)).collect();
            let priced = ColumnOpPlan::for_astype_unbuilt(&unbuilt, target, 100, "frame input bytes");
            assert!(priced.peak_bytes() >= cast.peak_bytes(), "{target} known={known}");
        }
    }
    // a cast that keeps every column's dtype needs nothing past what stays live
    assert_eq!(ColumnOpPlan::for_astype_unbuilt(&[(Some(DType::F64), 9, None)], DType::F64, 5, "r").peak_bytes(), 5);
    assert_eq!(ColumnOpPlan::for_astype_unbuilt(&[], DType::Utf8, 0, "r").peak_bytes(), 0);
}
