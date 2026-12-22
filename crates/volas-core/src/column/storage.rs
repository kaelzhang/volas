//! Physical buffer identities and allocation changes.

use super::{Column, ColumnValues};
use crate::{missing::InputFact, Result};

impl Column {
    /// Overwrite `row` in place with `scalar` if the column's value and validity
    /// buffers are uniquely owned and require no allocation. Returns `true` on success.
    #[doc(hidden)]
    pub fn try_set_scalar_in_place(&mut self, row: usize, scalar: crate::Scalar) -> bool {
        self.try_set_scalar_in_place_reversible(row, scalar).is_some()
    }

    /// Overwrite `row` in place with `scalar`, returning `Some(collapsed_validity)`
    /// on success so transactional callers can restore a `Packed -> Dense` collapse
    /// without allocating.
    #[doc(hidden)]
    pub fn try_set_scalar_in_place_reversible(
        &mut self,
        row: usize,
        scalar: crate::Scalar,
    ) -> Option<Option<crate::Validity>> {
        let len = self.len();
        if row >= len {
            return None;
        }
        let valid = &mut self.validity;
        match (&mut self.data, scalar) {
            (ColumnValues::F64(buf), crate::Scalar::F64(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return None;
                }
                buf.put(row, v);
                Some(valid.set_in_bounds_reversible(row, len, true))
            }
            (ColumnValues::F64(buf), crate::Scalar::NA(crate::DType::F64)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return None;
                }
                buf.put(row, 0.0);
                Some(valid.set_in_bounds_reversible(row, len, false))
            }
            (ColumnValues::Bool(buf), crate::Scalar::Bool(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return None;
                }
                buf.put(row, v);
                Some(valid.set_in_bounds_reversible(row, len, true))
            }
            (ColumnValues::Bool(buf), crate::Scalar::NA(crate::DType::Bool)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return None;
                }
                buf.put(row, false);
                Some(valid.set_in_bounds_reversible(row, len, false))
            }
            (ColumnValues::I64(buf), crate::Scalar::I64(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return None;
                }
                buf.put(row, v);
                Some(valid.set_in_bounds_reversible(row, len, true))
            }
            (ColumnValues::I64(buf), crate::Scalar::NA(crate::DType::I64)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return None;
                }
                buf.put(row, 0);
                Some(valid.set_in_bounds_reversible(row, len, false))
            }
            _ => None,
        }
    }

    /// Restore a previously collapsed `Validity` with `row` marked missing during
    /// in-place step rollback. Safe even when `self.data` is shared (`strong_count > 1`).
    #[doc(hidden)]
    pub fn restore_validity_as_na_in_place(&mut self, row: usize, mut validity: crate::Validity) {
        let len = self.len();
        if row < len {
            validity.set_in_bounds(row, len, false);
        }
        self.validity = validity;
    }

    pub(crate) fn to_index_kind_funded(
        &self,
        tz: crate::Tz,
        budget: &crate::budget::MemoryBudget,
        res: &mut crate::budget::MemoryReservation,
    ) -> Result<crate::IndexKind> {
        Ok(match &self.data {
            ColumnValues::Datetime(v) => {
                let mut buf = v.clone();
                buf.admit_on(budget, "datetime index labels")?;
                crate::IndexKind::Datetime(buf, tz)
            }
            ColumnValues::I64(v) => {
                let mut buf = v.clone();
                buf.admit_on(budget, "integer index labels")?;
                crate::IndexKind::Int64(buf)
            }
            ColumnValues::I32(v) => {
                let mut labels = crate::budget::try_alloc_exact_vec::<i64>(
                    v.len(),
                    res,
                    "integer index labels",
                )?;
                for &x in v.iter() {
                    labels.push(i64::from(x));
                }
                let bytes = (labels.capacity() as u128).saturating_mul(8);
                let carved =
                    res.carve_retained(bytes.min(u64::MAX as u128) as u64, "integer index labels")?;
                crate::IndexKind::Int64(crate::Buffer::try_from_vec_with_reservation(
                    labels, carved,
                )?)
            }
            ColumnValues::Str(v) => {
                let mut sb = v.clone();
                sb.admit_on(budget, "string index labels")?;
                crate::IndexKind::Str(sb)
            }
            _ => unreachable!("refused by DType::check_label"), // LCOV_EXCL_LINE
        })
    }

    /// Whether an input column has a valid NaN or infinity.
    #[doc(hidden)]
    pub fn has_nonfinite(&self) -> bool { self.input_fact() == crate::missing::InputFact::NonFinite }

    /// Whether any input is non-finite, when already known without scanning.
    #[doc(hidden)]
    pub fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact().map(|fact| fact == crate::missing::InputFact::NonFinite)
    }

    /// Borrow the underlying epoch-ns slice, if this is a `Datetime` column.
    pub fn as_datetime(&self) -> Option<&[i64]> {
        if let ColumnValues::Datetime(v) = &self.data { Some(v.as_slice()) } else { None }
    }

    /// Whether any valid float cell contains an IEEE NaN.
    #[doc(hidden)]
    pub fn has_nan(&self) -> bool {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnValues::F32(v) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnValues::F64(v) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            ColumnValues::F32(v) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            _ => false,
        }
    }

    /// The NaN fact when already known for the valid cells.
    #[doc(hidden)]
    pub fn known_has_nan(&self) -> Option<bool> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
                .or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnValues::F32(v) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
                .or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnValues::F64(v) => v.known_has_nan().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
            }),
            ColumnValues::F32(v) => v.known_has_nan().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
            }),
            _ => Some(false),
        }
    }

    pub(crate) fn valid_float_at(&self, row: usize) -> Option<f64> {
        if !self.is_valid_in_bounds(row) { return None; }
        match &self.data {
            ColumnValues::F64(v) => Some(v[row]),
            ColumnValues::F32(v) => Some(f64::from(v[row])),
            _ => None,
        }
    }

    /// An input column's numeric fact, learning it on the first query.
    #[doc(hidden)]
    pub fn input_fact(&self) -> InputFact {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnValues::F32(v) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnValues::F64(v) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            ColumnValues::F32(v) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            _ => InputFact::Bounded,
        }
    }

    /// Also establish a lower bound on nonzero values, remembering it on demand.
    #[doc(hidden)]
    pub fn input_fact_with_floor(&self) -> InputFact {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => { v.valid_float_facts(valid).input_fact_with_floor() }
            ColumnValues::F32(v) if valid.has_nulls() => { v.valid_float_facts(valid).input_fact_with_floor() }
            ColumnValues::F64(v) => v.known_valid_float_facts(valid).map_or_else( || v.input_fact_with_floor(),
                |facts| facts.input_fact_with_floor(),
            ),
            _ => match self.input_fact() { InputFact::Bounded => InputFact::WithinBand, fact => fact, },
        }
    }

    /// The numeric input fact already known for a column, without a scan.
    #[doc(hidden)]
    pub fn known_input_fact(&self) -> Option<InputFact> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.input_fact()),
            ColumnValues::F32(v) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.input_fact()),
            ColumnValues::F64(v) => v.known_input_fact().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.input_fact())
            }),
            ColumnValues::F32(v) => v.known_input_fact().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.input_fact())
            }),
            _ => Some(InputFact::Bounded),
        }
    }

}
