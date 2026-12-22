//! Typed column selection without broadcasting replacements or copying conditions.

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, FundedStrBuilder, MemoryBudget, MemoryReservation,
};
use crate::numeric::{binary_supertype, exact_into, fits, ExactTarget, ExactValue};
use crate::{Column, DType, Result, VolasError};

use super::{ColumnValues, Validity};

impl Column {
    /// Whether at least one present boolean cell in `self` selects the replacement
    /// (i.e. equals `!keep_on_true`). Returns `false` for non-`Bool` columns.
    #[doc(hidden)]
    pub fn needs_replacement(&self, keep_on_true: bool) -> bool {
        let ColumnValues::Bool(values) = &self.data else {
            return false;
        };
        let valid = &self.validity;
        if !valid.has_nulls() {
            values.iter().any(|&v| v != keep_on_true)
        } else {
            values
                .iter()
                .enumerate()
                .any(|(row, &v)| valid.is_valid_in_bounds(row) && v != keep_on_true)
        }
    }
}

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
            Self::Condition { values, keep_on_true } => {
                values.truth_at(i).map(|truth| truth == keep_on_true)
            }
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
    all_missing: bool,
    missing: bool,
    payload_bytes: u128,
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
                    "condition has {} entries but the operands have {}",
                    values.len(),
                    source.len()
                )));
            }
            if values.dtype() != DType::Bool {
                return Err(VolasError::DType("selection requires a Boolean condition".into()));
            }
        }
        Self::plan(source, keep, replacement, false)
    }

    pub fn new_replace_nan(
        source: &'a Column,
        replacement: Replacement<'a>,
    ) -> Result<Selection<'a>> {
        if source.known_has_nan() == Some(false) {
            check_shape(source, &replacement)?;
            check_domain(source.dtype(), &replacement)?;
            return Ok(Self {
                source,
                keep: Keep::ValidOrBeyondLimit { limit: None },
                replace_nan: true,
                replacement,
                target: source.dtype(),
                retained: 0,
                all_missing: false,
                missing: false,
                payload_bytes: 0,
            });
        }
        Self::plan(source, Keep::ValidOrBeyondLimit { limit: None }, replacement, true)
    }

    fn plan(
        source: &'a Column,
        keep: Keep<'a>,
        replacement: Replacement<'a>,
        replace_nan: bool,
    ) -> Result<Self> {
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
        let summary = price(source, &replacement, target, predicate())?;
        Ok(Self {
            source,
            keep,
            replacement,
            target,
            retained: summary.retained,
            replace_nan,
            all_missing: summary.all_missing,
            missing: summary.missing,
            payload_bytes: summary.payload_bytes,
        })
    }

    pub fn peak_bytes(&self) -> u128 {
        self.retained
    }

    pub fn execute(self, budget: &MemoryBudget) -> Result<Column> {
        let mut res = budget.try_reserve(0, "selected column bytes")?;
        self.execute_on_res(&mut res)
    }

    #[doc(hidden)]
    pub fn execute_on_res(self, res: &mut MemoryReservation) -> Result<Column> {
        if self.retained == 0 {
            let mut out = self.source.clone();
            if let Some(budget) = res.budget() {
                out.admit_on(&budget, "selected column bytes")?;
            }
            return Ok(out);
        }
        let rows = self.source.len();
        let source = self.source;
        let replacement = &self.replacement;
        let replace_nan = self.replace_nan;
        let cells = || {
            let mut keep_at = self.keep.predicate(source);
            (0..rows).map(move |i| {
                picked(
                    source,
                    replacement,
                    i,
                    if replace_nan {
                        Some(!source.valid_float_at(i).is_some_and(f64::is_nan))
                    } else {
                        keep_at(i)
                    },
                )
            })
        };
        build_funded_on_res(
            self.target,
            rows,
            self.all_missing,
            self.missing,
            self.payload_bytes,
            cells,
            res,
        )
    }
}

fn check_shape(source: &Column, replacement: &Replacement<'_>) -> Result<()> {
    match replacement {
        Replacement::Cell(other) if other.len() != 1 => {
            Err(VolasError::Shape("selection replacement must have one cell".into()))
        }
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
    if !source.accepts_write_from(other) {
        return Err(VolasError::DType(format!(
            "cannot replace a {source} column with {other} values"
        )));
    }
    Ok(())
}

fn target_dtype(
    source: &Column,
    replacement: &Replacement<'_>,
    mut keep: impl FnMut(usize) -> Option<bool>,
) -> Result<DType> {
    let dtype = source.dtype();
    let selected = (0..source.len()).find_map(|row| {
        if keep(row) != Some(false) {
            return None;
        }
        let cell = picked(source, replacement, row, Some(false));
        (!matches!(cell, Cell::Missing)).then_some(cell)
    });
    let Some(cell) = selected else { return Ok(dtype) };
    let cell = match cell {
        Cell::Float32(value) => Cell::Float(f64::from(value)),
        cell => cell,
    };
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

struct PriceSummary {
    retained: u128,
    all_missing: bool,
    missing: bool,
    payload_bytes: u128,
}

fn price(
    source: &Column,
    replacement: &Replacement<'_>,
    target: DType,
    mut keep_at: impl FnMut(usize) -> Option<bool>,
) -> Result<PriceSummary> {
    let mut changed = false;
    let mut missing = false;
    let mut present = false;
    let mut payload_bytes = 0u128;
    for i in 0..source.len() {
        let keep = keep_at(i);
        if keep != Some(true) {
            changed |= source.is_valid_in_bounds(i)
                || keep == Some(false) && !matches!(replacement, Replacement::Missing);
        }
        let value = picked(source, replacement, i, keep).cast(target)?;
        if matches!(value, Cell::Missing) {
            missing = true;
        } else {
            present = true;
        }
        if let Cell::Text(s) = value {
            payload_bytes += s.len() as u128;
        }
    }
    let all_missing = missing && !present;
    let retained = if changed || target != source.dtype() {
        storage_bytes(target, source.len(), missing && present, payload_bytes)
    } else {
        0
    };
    Ok(PriceSummary {
        retained,
        all_missing,
        missing,
        payload_bytes,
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
            (Self::Missing, _)
            | (Self::Text(_), DType::Utf8)
            | (Self::Instant(_), DType::Datetime)
            | (Self::Bool(_), DType::Bool)
            | (Self::Int(_), DType::I64)
            | (Self::Float(_), DType::F64) => self,
            (Self::Float32(_), DType::F32) => self,
            (Self::Float32(value), _) => Self::Float(f64::from(value)).cast(target)?,
            (Self::Bool(value), target) if target.is_numeric() => {
                Self::Int(i64::from(value)).cast(target)?
            }
            (Self::Int(value), DType::I32) => {
                exact_into(ExactValue::Int(i128::from(value)), ExactTarget::I32)?;
                self
            }
            (Self::Int(value), DType::F64) => Self::Float(
                exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F64)?.as_f64(),
            ),
            (Self::Int(value), DType::F32) => Self::Float32(
                exact_into(ExactValue::Int(i128::from(value)), ExactTarget::F32)?.as_f32(),
            ),
            (Self::Float(value), DType::F32) => {
                Self::Float32(exact_into(ExactValue::Float(value), ExactTarget::F32)?.as_f32())
            }
            (Self::Float(value), DType::I32 | DType::I64) => {
                let exact = ExactTarget::from_dtype(target).expect("integer selection target");
                Self::Int(exact_into(ExactValue::Float(value), exact)?.as_i64())
            }
            _ => {
                return Err(VolasError::DType(format!(
                    "cannot store selected values in a {target} column"
                )))
            }
        })
    }
}

fn picked<'a>(
    source: &'a Column,
    replacement: &'a Replacement<'_>,
    i: usize,
    keep: Option<bool>,
) -> Cell<'a> {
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

pub(crate) fn storage_bytes(target: DType, rows: usize, missing: bool, payload_bytes: u128) -> u128 {
    let validity = if missing {
        crate::validity::words_for(rows) as u128 * 8
    } else {
        0
    };
    let payload = if target == DType::Utf8 {
        let offsets = (rows as u128 + 1).saturating_mul(8);
        offsets.saturating_add(payload_bytes)
    } else {
        (rows as u128).saturating_mul(super::capacity::fixed_elem_bytes(target) as u128)
    };
    payload.saturating_add(validity)
}

fn build_funded_on_res<'a, I: ExactSizeIterator<Item = Cell<'a>>>(
    target: DType,
    rows: usize,
    all_missing: bool,
    missing: bool,
    payload_bytes: u128,
    cells: impl Fn() -> I,
    res: &mut MemoryReservation,
) -> Result<Column> {
    let valid = if all_missing {
        Validity::missing_prefix(rows, rows)
    } else if missing {
        Validity::try_from_flags_funded(cells().map(|c| !matches!(c, Cell::Missing)), res)?
    } else {
        Validity::dense()
    };
    macro_rules! values {
        ($variant:ident, $ty:ty, $missing:expr, $map:expr) => {{
            let mut output = try_alloc_exact_vec::<$ty>(rows, res, "selected column bytes")?;
            for cell in cells() {
                let val = match cell.cast(target) {
                    Ok(Cell::$variant(value)) => ($map)(value),
                    Ok(Cell::Missing) => $missing,
                    Ok(_) => unreachable!("selected cell converted to the output dtype"),
                    Err(err) => {
                        super::funded::drop_and_shrink_vec(output, res);
                        return Err(err);
                    }
                };
                output.push(val);
            }
            super::funded::finish_vec_buffer(output, res, "selected column bytes")?
        }};
    }
    let out = match target {
        DType::F64 => Column { data: ColumnValues::F64(values!(Float, f64, 0.0, std::convert::identity)), validity: valid },
        DType::F32 => Column { data: ColumnValues::F32(values!(Float32, f32, 0.0, std::convert::identity)), validity: valid },
        DType::Datetime => Column::from_datetime_buffer(values!(Instant, i64, 0, std::convert::identity), valid)?,
        DType::Bool => Column { data: ColumnValues::Bool(values!(Bool, bool, false, std::convert::identity)), validity: valid },
        DType::I32 => Column { data: ColumnValues::I32(values!(Int, i32, 0, |value: i64| value as i32)), validity: valid },
        DType::I64 => Column { data: ColumnValues::I64(values!(Int, i64, 0, std::convert::identity)), validity: valid },
        DType::Utf8 => {
            let payload = usize::try_from(payload_bytes)
                .map_err(|_| capacity_overflow("selected string bytes"))?;
            let mut builder = FundedStrBuilder::try_with_capacity(rows, payload, res)?;
            for cell in cells() {
                let text = match cell.cast(target)? {
                    Cell::Text(value) => value,
                    Cell::Missing => "",
                    _ => unreachable!("selected string cell"),
                };
                builder.try_push(text)?;
            }
            Column { data: ColumnValues::Str(builder.finish()?), validity: valid }
        }
    };
    Ok(out)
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
