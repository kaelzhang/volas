//! AR7 quantized-reservation element-wise floating-point math transforms on [`Column`].

use crate::budget::{try_alloc_exact_vec, MemoryBudget};
use crate::error::Result;
use crate::ops::UnaryFloatOp;

use super::funded::finish_vec_buffer;
use super::{Column, ColumnValues};

impl Column {
    /// Apply an element-wise floating-point math transform ([`UnaryFloatOp`]) to a
    /// numeric column under an AR7 `budget`, returning an `F64` column with identical
    /// validity.
    ///
    /// Rejects non-numeric columns (`Utf8`, `Datetime`) with [`crate::VolasError::DType`]
    /// and present `I64` values outside the exact `f64` domain (`|x| > 2^53`) with
    /// [`crate::VolasError::PrecisionLoss`].
    #[doc(hidden)]
    pub fn map_float_funded(&self, op: UnaryFloatOp, budget: &MemoryBudget) -> Result<Column> {
        self.map_float_fn_funded(|x| op.apply(x), budget)
    }

    /// Apply a custom element-wise `f64 -> f64` transform to a numeric column under an
    /// AR7 `budget`, returning an `F64` column with identical validity.
    #[doc(hidden)]
    pub fn map_float_fn_funded(
        &self,
        map: impl Fn(f64) -> f64,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        const ROLE: &str = "math transform bytes";
        self.require_numeric()?;
        self.check_f64_domain("a math transform")?;
        let n = self.len();
        let valid = &self.validity;
        let dense = !valid.has_nulls();
        let mut res = budget.try_reserve(0, ROLE)?;
        let mut out = try_alloc_exact_vec::<f64>(n, &mut res, ROLE)?;
        match &self.data {
            ColumnValues::F64(v) => {
                for (i, &x) in v.iter().enumerate() {
                    out.push(if dense || valid.is_valid_in_bounds(i) {
                        map(x)
                    } else {
                        0.0
                    });
                }
            }
            ColumnValues::F32(v) => {
                for (i, &x) in v.iter().enumerate() {
                    out.push(if dense || valid.is_valid_in_bounds(i) {
                        map(f64::from(x))
                    } else {
                        0.0
                    });
                }
            }
            ColumnValues::I64(v) => {
                for (i, &x) in v.iter().enumerate() {
                    out.push(if dense || valid.is_valid_in_bounds(i) {
                        map(x as f64)
                    } else {
                        0.0
                    });
                }
            }
            ColumnValues::I32(v) => {
                for (i, &x) in v.iter().enumerate() {
                    out.push(if dense || valid.is_valid_in_bounds(i) {
                        map(f64::from(x))
                    } else {
                        0.0
                    });
                }
            }
            ColumnValues::Bool(v) => {
                for (i, &x) in v.iter().enumerate() {
                    out.push(if dense || valid.is_valid_in_bounds(i) {
                        map(if x { 1.0 } else { 0.0 })
                    } else {
                        0.0
                    });
                }
            }
            ColumnValues::Str(_) | ColumnValues::Datetime(_) => {
                unreachable!("require_numeric rejected non-numeric column")
            }
        }
        let buf = finish_vec_buffer(out, &mut res, ROLE)?;
        drop(res);
        let mut validity = self.validity.clone();
        validity.admit_on(budget, ROLE)?;
        Column::from_f64_buffer(buf, validity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::nullable_f64;
    use crate::{DType, Validity, VolasError};

    #[test]
    fn map_float_funded_covers_all_unary_ops_and_preserves_na_and_nan() {
        let budget = MemoryBudget::tracked();
        let col = nullable_f64([Some(0.5), None, Some(f64::NAN), Some(1.0)]);
        let ops = [
            UnaryFloatOp::Acos,
            UnaryFloatOp::Asin,
            UnaryFloatOp::Atan,
            UnaryFloatOp::Ceil,
            UnaryFloatOp::Cos,
            UnaryFloatOp::Cosh,
            UnaryFloatOp::Exp,
            UnaryFloatOp::Floor,
            UnaryFloatOp::Ln,
            UnaryFloatOp::Log2,
            UnaryFloatOp::Log10,
            UnaryFloatOp::Sin,
            UnaryFloatOp::Sinh,
            UnaryFloatOp::Sqrt,
            UnaryFloatOp::Tan,
            UnaryFloatOp::Tanh,
            UnaryFloatOp::Trunc,
        ];
        for op in ops {
            let out = col.map_float_funded(op, &budget).unwrap();
            assert_eq!(out.dtype(), DType::F64);
            assert!(out.is_valid(0));
            assert!(!out.is_valid(1));
            assert!(out.is_valid(2));
            assert!(out.is_valid(3));
            let slice = out.as_f64().unwrap();
            assert_eq!(slice[0].to_bits(), op.apply(0.5).to_bits());
            assert!(slice[2].is_nan());
            assert_eq!(slice[3].to_bits(), op.apply(1.0).to_bits());
        }
        // Out-of-domain inputs yield valid NaN (matching IEEE 754 / TA-Lib).
        let neg = Column::f64(vec![-1.0, 4.0]);
        let sq = neg.map_float_funded(UnaryFloatOp::Sqrt, &budget).unwrap();
        assert!(sq.is_valid(0));
        assert!(sq.as_f64().unwrap()[0].is_nan());
        assert_eq!(sq.as_f64().unwrap()[1], 2.0);
    }

    #[test]
    fn map_float_funded_handles_numeric_dtypes_domain_gate_and_budget() {
        let budget = MemoryBudget::tracked();
        // I32 / F32 / Bool / empty inputs.
        let i32_col = Column::i32(vec![1, 4, 9]);
        assert_eq!(
            i32_col.map_float_funded(UnaryFloatOp::Sqrt, &budget).unwrap().as_f64().unwrap(),
            &[1.0, 2.0, 3.0]
        );
        let bool_col = Column::bool(vec![false, true]);
        assert_eq!(
            bool_col.map_float_funded(UnaryFloatOp::Exp, &budget).unwrap().as_f64().unwrap(),
            &[1.0, std::f64::consts::E]
        );
        let empty = Column::f64(Vec::new());
        assert_eq!(empty.map_float_funded(UnaryFloatOp::Sin, &budget).unwrap().len(), 0);

        // Non-numeric rejected.
        let text = Column::str(vec!["1.0".into()]);
        assert!(matches!(
            text.map_float_funded(UnaryFloatOp::Sqrt, &budget),
            Err(VolasError::DType(_))
        ));

        // Present I64 beyond 2^53 raises PrecisionLoss; missing cell beyond 2^53 is ignored.
        let big = (1i64 << 53) + 1;
        let bad_i64 = Column::i64(vec![4, big]);
        assert!(matches!(
            bad_i64.map_float_funded(UnaryFloatOp::Sqrt, &budget),
            Err(VolasError::PrecisionLoss(_))
        ));
        let masked_big = Column::i64_with(
            vec![4, big],
            Validity::from_valid_iter(2, [true, false]).unwrap(),
        )
        .unwrap();
        let ok = masked_big.map_float_funded(UnaryFloatOp::Sqrt, &budget).unwrap();
        assert!(ok.is_valid(0));
        assert!(!ok.is_valid(1));
        assert_eq!(ok.as_f64().unwrap()[0], 2.0);

        // Tight AR7 budget refuses cleanly with zero leaked bytes.
        let tight = MemoryBudget::with_cap_and_quantum(16, 1);
        let src = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
        assert!(matches!(
            src.map_float_funded(UnaryFloatOp::Exp, &tight),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(tight.report().reserved_bytes, 0);
    }
}
