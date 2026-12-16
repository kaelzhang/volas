//! A cast priced before its column is built — from the column's rows and its dtype when
//! known — never needs less than the same cast of the column once built.
use volas_core::{plan_astype_unbuilt, CastTarget, Column, ColumnOpAction, DType};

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
            let cast = CastTarget::DType(target)
                .action(&col)
                .unwrap_or(ColumnOpAction::ZeroCopy);
            for dtype in [Some(col.dtype()), None] {
                let unbuilt = plan_astype_unbuilt(dtype, col.len(), target, None);
                let at = format!("{} -> {target} priced as {dtype:?}", col.dtype());
                assert!(unbuilt.persistent_bytes() >= cast.persistent_bytes(), "{at}");
                assert!(unbuilt.transient_bytes() >= cast.transient_bytes(), "{at}");
            }
        }
    }
}
