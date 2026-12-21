//! Comparison and membership share the same dtype contract.

use volas_core::{CmpOp, Column, DType, MemoryBudget};

#[test]
fn check_comparable_dtypes_full_matrix_matches_compare_and_isin() {
    fn sample(dtype: DType) -> Column {
        match dtype {
            DType::F64 => Column::f64(vec![1.0]),
            DType::F32 => Column::f32(vec![1.0]),
            DType::I64 => Column::i64(vec![1]),
            DType::I32 => Column::i32(vec![1]),
            DType::Bool => Column::bool(vec![true]),
            DType::Utf8 => Column::str(vec!["a".into()]),
            DType::Datetime => Column::datetime(vec![0]).unwrap(),
        }
    }

    let is_numeric_or_bool = |dt: DType| {
        matches!(dt, DType::F64 | DType::F32 | DType::I64 | DType::I32 | DType::Bool)
    };
    let mut budget = MemoryBudget::tracked();
    for left in DType::ALL {
        let lcol = sample(left);
        for right in DType::ALL {
            let rcol = sample(right);
            let expected_ok =
                left == right || (is_numeric_or_bool(left) && is_numeric_or_bool(right));
            let owner = volas_core::column::pair::check_comparable_dtypes(left, right);
            let cmp_res = lcol.compare_in_budget((&rcol).into(), CmpOp::Eq, &mut budget);
            let isin_res = lcol.isin_many(&[volas_core::MembershipInput::Column(&rcol)], &mut budget);
            assert_eq!(owner.is_ok(), expected_ok, "({left}, {right})");
            assert_eq!(cmp_res.is_ok(), expected_ok, "compare ({left}, {right})");
            if (left, right) == (DType::Datetime, DType::Utf8) {
                assert!(matches!(isin_res, Err(volas_core::VolasError::Value(_))));
                continue;
            }
            assert_eq!(isin_res.is_ok(), expected_ok, "isin ({left}, {right})");
            if let Err(expected_err) = owner {
                assert_eq!(cmp_res.unwrap_err(), expected_err, "compare ({left}, {right})");
                assert_eq!(isin_res.unwrap_err(), expected_err, "isin ({left}, {right})");
            }
        }
    }
}
