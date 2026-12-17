//! Physical buffer identities and allocation changes.

use super::{capacity::written_from, Buffer, Column, ColumnValues, StrBuffer};
use crate::{buffer::BufferAllocation, missing::InputFact, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ResidentAllocation {
    Values(BufferAllocation),
    ValidityTail(usize),
}

pub(crate) fn resident_buffer<T: crate::Element>(buffer: &Buffer<T>) -> (ResidentAllocation, u128) {
    (ResidentAllocation::Values(buffer.allocation_identity()), buffer.allocated_bytes())
}

pub(crate) fn visit_string_allocations(
    buffer: &StrBuffer,
    mut visit: impl FnMut(ResidentAllocation, u128),
) {
    let (offsets, data) = buffer.buffers();
    for (id, bytes) in [resident_buffer(offsets), resident_buffer(data)] {
        visit(id, bytes);
    }
}

pub(crate) fn string_growth_layout(
    buffer: &StrBuffer,
    added: usize,
    bytes: usize,
    replaces: bool,
    cloned: bool,
) -> Result<[AllocationGrowth; 2]> {
    let (offsets, data) = buffer.buffers();
    let last = written_from(buffer.len(), replaces);
    let start = offsets.get(last).map_or(data.len(), |&offset| offset as usize);
    let payload = if buffer.releases_empty_payload(added, bytes, replaces) {
        let (id, current) = resident_buffer(data);
        AllocationGrowth::new(id, current, Some(0))
    } else {
        buffer_growth_layout(data, start, bytes, cloned)?
    };
    Ok([
        buffer_growth_layout(offsets, last + 1, added, cloned)?,
        payload,
    ])
}

pub(crate) fn buffer_growth_layout<T: crate::Element + Clone>(
    buffer: &Buffer<T>,
    from: usize,
    added: usize,
    cloned: bool,
) -> Result<AllocationGrowth> {
    let (id, current) = resident_buffer(buffer);
    let replacement = buffer.growth_replacement_bytes(from, added, cloned)?;
    Ok(AllocationGrowth::new(id, current, replacement))
}

#[derive(Clone, Copy)]
pub(crate) struct AllocationGrowth {
    pub id: ResidentAllocation,
    pub current: u128,
    pub replacement: Option<u128>,
    pub publication_bytes: u128,
}

impl AllocationGrowth {
    pub(crate) fn new(id: ResidentAllocation, current: u128, replacement: Option<u128>) -> Self {
        Self { id, current, replacement, publication_bytes: replacement.unwrap_or(0) }
    }
}

impl Column {
    /// Overwrite `row` in place with `scalar` if the column's value and validity
    /// buffers are uniquely owned and require no allocation. Returns `true` on success.
    #[doc(hidden)]
    pub fn try_set_scalar_in_place(&mut self, row: usize, scalar: crate::Scalar) -> bool {
        let len = self.len();
        if row >= len {
            return false;
        }
        let valid = &mut self.validity;
        match (&mut self.data, scalar) {
            (ColumnValues::F64(buf), crate::Scalar::F64(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return false;
                }
                buf.put(row, v);
                valid.set_in_bounds(row, len, true);
                true
            }
            (ColumnValues::F64(buf), crate::Scalar::NA(crate::DType::F64)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return false;
                }
                buf.put(row, 0.0);
                valid.set_in_bounds(row, len, false);
                true
            }
            (ColumnValues::Bool(buf), crate::Scalar::Bool(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return false;
                }
                buf.put(row, v);
                valid.set_in_bounds(row, len, true);
                true
            }
            (ColumnValues::Bool(buf), crate::Scalar::NA(crate::DType::Bool)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return false;
                }
                buf.put(row, false);
                valid.set_in_bounds(row, len, false);
                true
            }
            (ColumnValues::I64(buf), crate::Scalar::I64(v)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, true) {
                    return false;
                }
                buf.put(row, v);
                valid.set_in_bounds(row, len, true);
                true
            }
            (ColumnValues::I64(buf), crate::Scalar::NA(crate::DType::I64)) => {
                if !buf.can_put_in_place(row) || !valid.can_set_in_place(row, false) {
                    return false;
                }
                buf.put(row, 0);
                valid.set_in_bounds(row, len, false);
                true
            }
            _ => false,
        }
    }

    pub fn admit_storage_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<()> {
        dispatch_fixed_buffer!(&self.data, values => values.admit_storage_in(scope), Str(values) => values.admit_storage_in(scope))?;
        self.validity.admit_storage_in(scope)
    }

    /// Convert a validated non-null label column into an [`crate::IndexKind`] without copying.
    pub(crate) fn to_index_kind(&self, tz: crate::Tz) -> Result<crate::IndexKind> {
        Ok(match &self.data {
            ColumnValues::Datetime(v) => crate::IndexKind::Datetime(v.clone(), tz),
            ColumnValues::I64(v) => crate::IndexKind::Int64(v.clone()),
            ColumnValues::I32(v) => {
                let mut labels = crate::reserve_rows::<i64>(v.len(), "integer index labels")?;
                labels.extend(v.iter().copied().map(i64::from));
                crate::IndexKind::Int64(labels.into())
            }
            ColumnValues::Str(v) => crate::IndexKind::Str(v.clone()),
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
