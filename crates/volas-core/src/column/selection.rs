//! Typed column selection without broadcasting replacements or copying conditions.

use crate::{Column, DType, Result};
use crate::materialization::MemoryBudget;

use super::{ColumnValues, Validity};
use crate::materialization::{AdmittedPlan, BufferKind, MaterializationPlan, PlanSlot, ValiditySpec};
use crate::numeric::{binary_supertype, exact_into, fits, ExactTarget, ExactValue};
use crate::VolasError;

#[derive(Clone, Copy)]
pub enum Keep<'a> {
    Condition { values: &'a Column, keep_on_true: bool },
    ValidOrBeyondLimit { limit: Option<usize> },
}

impl<'a> Keep<'a> {
    /// Visit rows in order. Only missing cells consume the fill limit.
    fn predicate(self, source: &'a Column) -> impl FnMut(usize) -> Option<bool> + 'a {
        let mut remaining = match self {
            Self::ValidOrBeyondLimit { limit } => limit.unwrap_or(usize::MAX),
            Self::Condition { .. } => 0,
        };
        move |i| match self {
            Self::Condition { values, keep_on_true } => values.truth_at(i).map(|truth| truth == keep_on_true),
            Self::ValidOrBeyondLimit { .. } => {
                if remaining == 0 || source.is_valid(i) {
                    Some(true)
                } else {
                    remaining -= 1;
                    Some(false)
                }
            }
        }
    }
}

pub enum Replacement<'a> {
    Missing,
    Cell(&'a Column),
    Text(&'a str),
    Aligned(&'a Column),
}

pub struct Selection<'a> {
    source: &'a Column,
    keep: Keep<'a>,
    replace_nan: bool,
    replacement: Replacement<'a>,
    target: DType,
    retained: u128,
}

impl<'a> Selection<'a> {
    pub fn new(
        source: &'a Column,
        keep: Keep<'a>,
        replacement: Replacement<'a>,
    ) -> Result<Selection<'a>> {
        if let Keep::Condition { values, .. } = keep {
            if values.len() != source.len() {
                return Err(VolasError::Shape(format!(
                    "condition has {} entries but the operands have {}", values.len(), source.len()
                )));
            }
        }
        if let Keep::Condition { values, .. } = keep {
            if values.dtype() != DType::Bool {
                return Err(VolasError::DType("selection requires a Boolean condition".into()));
            }
        }
        Self::plan(source, keep, replacement, false)
    }

    fn plan(source: &'a Column, keep: Keep<'a>, replacement: Replacement<'a>, replace_nan: bool) -> Result<Self> {
        let predicate = || {
            let mut keep_at = keep.predicate(source);
            move |row| {
                if replace_nan {
                    Some(!source.valid_float_at(row).is_some_and(f64::is_nan))
                } else {
                    keep_at(row)
                }
            }
        };
        check_shape(source, &replacement)?;
        check_domain(source.dtype(), &replacement)?;
        let target = target_dtype(source, &replacement, predicate())?;
        let retained = price(source, &replacement, target, predicate())?;
        Ok(Self { source, keep, replacement, target, retained, replace_nan })
    }

    pub fn peak_bytes(&self) -> u128 {
        self.retained
    }

    pub fn execute(self, budget: &mut MemoryBudget) -> Result<Column> {
        if self.retained == 0 {
            return Ok(self.source.clone());
        }
        let rows = self.source.len();
        let role = "selected column bytes";
        budget.check_transient(rows, self.retained, role)?;
        let source = self.source;
        let replacement = &self.replacement;
        let replace_nan = self.replace_nan;
        let cells = || {
            let mut keep_at = self.keep.predicate(source);
            (0..rows).map(move |i| picked(source, replacement, i, if replace_nan {
                Some(!source.valid_float_at(i).is_some_and(f64::is_nan))
            } else {
                keep_at(i)
            }))
        };
        let kind = layout(self.target, rows, cells());
        let (plan, slot) = MaterializationPlan::single(role, rows, kind);
        debug_assert_eq!(plan.peak_bytes(), self.retained);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let output = build(self.target, rows, kind, cells, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }
}

fn check_shape(source: &Column, replacement: &Replacement<'_>) -> Result<()> {
    match replacement {
        Replacement::Cell(other) if other.len() != 1 =>
            Err(VolasError::Shape("selection replacement must have one cell".into())),
        Replacement::Aligned(other) => source.require_same_len(other).map(drop),
        _ => Ok(()),
    }
}

fn check_domain(source: DType, replacement: &Replacement<'_>) -> Result<()> {
    let other = match replacement {
        Replacement::Missing => return Ok(()),
        Replacement::Text(_) => DType::Utf8,
        Replacement::Cell(other) | Replacement::Aligned(other) => other.dtype(),
    };
    let compatible = match (source, other) {
        (DType::Utf8, DType::Utf8) | (DType::Datetime, DType::Datetime) => true,
        (DType::Utf8, _) | (_, DType::Utf8) | (DType::Datetime, _) | (_, DType::Datetime) => false,
        _ => true,
    };
    if !compatible {
        return Err(VolasError::DType(format!(
            "cannot replace a {source} column with {other} values"
        )));
    }
    Ok(())
}

fn target_dtype(source: &Column, replacement: &Replacement<'_>, mut keep: impl FnMut(usize) -> Option<bool>) -> Result<DType> {
    let dtype = source.dtype();
    let selected = (0..source.len()).find_map(|row| {
        if keep(row) != Some(false) {
            return None;
        }
        let cell = picked(source, replacement, row, Some(false));
        (!matches!(cell, Cell::Missing)).then_some(cell)
    });
    let Some(cell) = selected else { return Ok(dtype) };
    let cell = match cell { Cell::Float32(value) => Cell::Float(f64::from(value)), cell => cell };
    if dtype == DType::Bool || dtype.is_float() && !matches!(replacement, Replacement::Aligned(_)) {
        return Ok(dtype);
    }
    let other = match replacement {
        Replacement::Cell(other) | Replacement::Aligned(other) => other.dtype(),
        _ => return Ok(dtype),
    };
    Ok(match (replacement, dtype, cell) {
        (Replacement::Cell(_), DType::I32, Cell::Int(value)) if i32::try_from(value).is_ok() => DType::I32,
        (Replacement::Cell(_), DType::I32, Cell::Float(value)) if fits(DType::I32, value) => DType::I32,
        (Replacement::Cell(_), DType::I32 | DType::I64, Cell::Float(value)) if fits(DType::I64, value) => DType::I64,
        _ if dtype == other => dtype,
        _ => binary_supertype(dtype, other),
    })
}

fn price(
    source: &Column,
    replacement: &Replacement<'_>,
    target: DType,
    mut keep_at: impl FnMut(usize) -> Option<bool>,
) -> Result<u128> {
    let mut changed = false;
    let mut missing = false;
    let mut payload = 0u128;
    for i in 0..source.len() {
        let keep = keep_at(i);
        if keep != Some(true) {
            changed |= source.is_valid_in_bounds(i) || keep == Some(false) && !matches!(replacement, Replacement::Missing);
        }
        let value = picked(source, replacement, i, keep).cast(target)?;
        missing |= matches!(value, Cell::Missing);
        if let Cell::Text(s) = value {
            payload += s.len() as u128;
        }
    }
    Ok(if changed || target != source.dtype() {
        storage(target, source.len(), missing, payload).bytes()
    } else {
        0
    })
}

#[derive(Clone, Copy)]
enum Cell<'a> {
    Missing,
    Int(i64),
    Float(f64),
    Float32(f32),
    Bool(bool),
    Text(&'a str),
    Instant(i64),
}

impl<'a> Cell<'a> {
    fn read(column: &'a Column, i: usize) -> Self {
        if !column.is_valid(i) {
            return Self::Missing;
        }
        match &column.data {
            ColumnValues::Str(v) => Self::Text(v.get(i)),
            ColumnValues::Datetime(v) => Self::Instant(v[i]),
            ColumnValues::F64(v) => Self::Float(v[i]),
            ColumnValues::F32(v) => Self::Float32(v[i]),
            ColumnValues::Bool(v) => Self::Bool(v[i]),
            ColumnValues::I64(_) | ColumnValues::I32(_) => Self::Int(column.get_i64(i)),
        }
    }

    fn cast(self, target: DType) -> Result<Self> {
        Ok(match (self, target) {
            (Self::Missing, _) | (Self::Text(_), DType::Utf8)
            | (Self::Instant(_), DType::Datetime) | (Self::Bool(_), DType::Bool)
            | (Self::Int(_), DType::I64) | (Self::Float(_), DType::F64) => self,
            (Self::Float32(_), DType::F32) => self,
            (Self::Float32(value), _) => Self::Float(f64::from(value)).cast(target)?,
            (Self::Int(0 | 1), DType::Bool) => Self::Bool(matches!(self, Self::Int(1))),
            (Self::Int(value), DType::Bool) => {
                return Err(VolasError::InvalidCastValue(format!(
                    "cannot convert {value} to bool"
                )));
            }
            (Self::Float(value), DType::Bool) if value == 0.0 || value == 1.0 => Self::Bool(value == 1.0),
            (Self::Float(value), DType::Bool) => {
                return Err(VolasError::InvalidCastValue(format!(
                    "cannot convert {value} to bool"
                )));
            }
            (Self::Bool(value), target) if target.is_numeric() => Self::Int(i64::from(value)).cast(target)?,
            (Self::Int(value), DType::I32) => {
                exact_into(ExactValue::Int(i128::from(value)), ExactTarget::I32)?;
                self
            }
            (Self::Int(value), DType::F64) => {
                Self::Float(exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F64)?.as_f64())
            }
            (Self::Int(value), DType::F32) => {
                Self::Float32(exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F32)?.as_f32())
            }
            (Self::Float(value), DType::F32) => {
                Self::Float32(exact_into(ExactValue::Float(value), ExactTarget::F32)?.as_f32())
            }
            (Self::Float(value), DType::I32 | DType::I64) => {
                let exact = ExactTarget::from_dtype(target).expect("integer selection target");
                Self::Int(exact_into(ExactValue::Float(value), exact)?.as_i64())
            }
            _ => return Err(VolasError::DType(format!("cannot store selected values in a {target} column"))),
        })
    }
}

fn picked<'a>(source: &'a Column, replacement: &'a Replacement<'_>, i: usize, keep: Option<bool>) -> Cell<'a> {
    match keep {
        Some(true) => return Cell::read(source, i),
        None => return Cell::Missing,
        Some(false) => {}
    }
    match replacement {
        Replacement::Missing => Cell::Missing,
        Replacement::Cell(other) => Cell::read(other, 0),
        Replacement::Text(text) => Cell::Text(text),
        Replacement::Aligned(other) => Cell::read(other, i),
    }
}

pub(crate) fn storage(target: DType, rows: usize, missing: bool, payload_bytes: u128) -> BufferKind {
    let validity = if missing {
        ValiditySpec::Bitmap { rows }
    } else {
        ValiditySpec::None
    };
    if target == DType::Utf8 {
        BufferKind::StrColumn { rows, spare_rows: 0, payload_bytes, spare_bytes: 0, validity }
    } else {
        BufferKind::FixedColumn { dtype: target, rows, spare: 0, validity }
    }
}

fn layout<'a>(target: DType, rows: usize, cells: impl Iterator<Item = Cell<'a>>) -> BufferKind {
    let mut missing = false;
    let mut payload = 0u128;
    for cell in cells {
        missing |= matches!(cell, Cell::Missing);
        if let Cell::Text(text) = cell {
            payload += text.len() as u128;
        }
    }
    storage(target, rows, missing, payload)
}

fn build<'a, I: Iterator<Item = Cell<'a>>>(
    target: DType,
    rows: usize,
    kind: BufferKind,
    cells: impl Fn() -> I,
    admitted: &mut AdmittedPlan,
    slot: PlanSlot,
) -> Result<Column> {
    let validity = match kind {
        BufferKind::StrColumn { validity, .. } | BufferKind::FixedColumn { validity, .. } => validity,
        _ => unreachable!("selection storage"),
    };
    let valid = if matches!(validity, ValiditySpec::Bitmap { .. }) {
        admitted.alloc_validity_from_iter(slot, rows, cells().map(|cell| !matches!(cell, Cell::Missing)))?
    } else {
        Validity::dense()
    };
    macro_rules! values {
        ($variant:ident, $ty:ty, $missing:expr, $map:expr) => {{
            let mut output = admitted.alloc_vec::<$ty>(slot, rows)?;
            for cell in cells() {
                output.push(match cell.cast(target)? {
                    Cell::$variant(value) => ($map)(value),
                    Cell::Missing => $missing,
                    _ => unreachable!("selected cell converted to the output dtype"),
                });
            }
            output
        }};
    }
    Ok(match target {
        DType::F64 => Column::f64_with(values!(Float, f64, 0.0, std::convert::identity), valid)?,
        DType::F32 => Column::f32_with(values!(Float32, f32, 0.0, std::convert::identity), valid)?,
        DType::Datetime => Column::datetime_with(values!(Instant, i64, 0, std::convert::identity), valid)?,
        DType::Bool => Column::bool_masked(values!(Bool, bool, false, std::convert::identity), valid),
        DType::I32 => Column::i32_masked(values!(Int, i32, 0, |value: i64| value as i32), valid),
        DType::I64 => Column::i64_masked(values!(Int, i64, 0, std::convert::identity), valid),
        DType::Utf8 => {
            let BufferKind::StrColumn { payload_bytes, .. } = kind else { unreachable!() };
            let payload = usize::try_from(payload_bytes)
                .map_err(|_| crate::materialization::reservation_error(rows, "selected string bytes"))?;
            let mut output = admitted.alloc_str_builder(slot, rows, 0, payload, 0)?;
            for cell in cells() {
                output.push(match cell.cast(target)? {
                    Cell::Text(value) => value,
                    Cell::Missing => "",
                    _ => unreachable!("selected string cell"),
                });
            }
            Column { data: ColumnValues::Str(output.finish()), validity: valid }
        }
    })
}

impl Column {
    #[doc(hidden)]
    pub fn fill_nan_in_budget(&self, replacement: Replacement<'_>, budget: &mut MemoryBudget) -> Result<Column> {
        match self.known_has_nan() {
            Some(false) => {
                check_shape(self, &replacement)?;
                check_domain(self.dtype(), &replacement)?;
                return Ok(self.clone());
            }
            Some(true) => {
                check_shape(self, &replacement)?;
                check_domain(self.dtype(), &replacement)?;
                // Any replacement of a valid NaN requires a new column, and
                // neither promotion nor UTF-8 offsets can make its rows narrower.
                let lower = storage(self.dtype(), self.len(), false, 0);
                budget.check_transient(self.len(), lower.bytes(), "selected column bytes")?;
            }
            None => {}
        }
        Selection::plan(self, Keep::ValidOrBeyondLimit { limit: None }, replacement, true)?.execute(budget)
    }

    /// Price a dtype-preserving gather whose missing positions have no source row.
    #[doc(hidden)]
    pub fn optional_gather_kind(&self, mut positions: impl ExactSizeIterator<Item = Option<usize>>) -> BufferKind {
        let rows = positions.len();
        let dtype = self.dtype();
        if dtype == DType::Utf8 {
            layout(dtype, rows, positions.map(|i| i.map_or(Cell::Missing, |i| Cell::read(self, i))))
        } else {
            let missing = positions.any(|i| i.is_none_or(|i| !self.is_valid_in_bounds(i)));
            storage(dtype, rows, missing, 0)
        }
    }

    /// Build the optional gather directly in the admitted result slot.
    #[doc(hidden)]
    pub fn optional_gather_admitted(
        &self,
        positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
        kind: BufferKind,
        admitted: &mut AdmittedPlan,
        slot: PlanSlot,
    ) -> Result<Column> {
        crate::bounds::check_optional_positions(positions.clone(), self.len(), "column gather position")?;
        build(
            self.dtype(),
            positions.len(),
            kind,
            || positions.clone().map(|i| i.map_or(Cell::Missing, |i| Cell::read(self, i))),
            admitted,
            slot,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_cell_cast_infinities_to_ints_raise_overflow() {
        assert!(matches!(
            Cell::Float(f64::INFINITY).cast(DType::I64),
            Err(VolasError::Overflow(ref msg)) if msg == "inf is out of the int64 range"
        ));
        assert!(matches!(
            Cell::Float(f64::NEG_INFINITY).cast(DType::I64),
            Err(VolasError::Overflow(ref msg)) if msg == "-inf is out of the int64 range"
        ));
        assert!(matches!(
            Cell::Float(f64::INFINITY).cast(DType::I32),
            Err(VolasError::Overflow(ref msg)) if msg == "inf is out of the int32 range"
        ));
        assert!(matches!(
            Cell::Float32(f32::NEG_INFINITY).cast(DType::I32),
            Err(VolasError::Overflow(ref msg)) if msg == "-inf is out of the int32 range"
        ));
        assert!(matches!(
            Cell::Float(f64::NAN).cast(DType::I64),
            Err(VolasError::InvalidCastValue(ref msg)) if msg == "NaN is not exactly representable as int64"
        ));
        assert!(matches!(
            Cell::Float(2.5).cast(DType::I32),
            Err(VolasError::PrecisionLoss(ref msg)) if msg == "2.5 is not exactly representable as int32"
        ));
    }
}
