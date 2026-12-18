//! `Column` element-wise transforms — cumulatives, abs/round/clip,
//! shift/diff, fillna/ffill, and the conditional `select`.

use super::*;
use crate::materialization::{
    buffer_bytes, utf8_buffer_bytes, validity_bytes, vec_bytes, AdmittedBatch, AdmittedVec,
    AdmittedWorkspace, BudgetScope,
};
use volas_numeric::decimal;

/// Negate a scalar without allocating a column. Floats and integers keep their
/// dtype, and Boolean operands use int64 0 or 1. Missing values keep the result
/// dtype. The minimum signed integer raises an overflow at its native width.
pub fn neg_numeric(value: Scalar) -> Result<Scalar> {
    match value {
        Scalar::F64(x) => Ok(Scalar::F64(-x)),
        Scalar::F32(x) => Ok(Scalar::F32(-x)),
        Scalar::I64(x) => checked_negation(x.checked_neg()).map(Scalar::I64),
        Scalar::I32(x) => checked_negation(x.checked_neg()).map(Scalar::I32),
        Scalar::Bool(x) => Ok(Scalar::I64(-i64::from(x))),
        Scalar::NA(DType::Bool) => Ok(Scalar::NA(DType::I64)),
        Scalar::NA(dtype) if dtype.is_numeric() => Ok(value),
        Scalar::NA(dtype) => Err(VolasError::DType(format!("cannot negate a {dtype} scalar"))),
    }
}

#[inline]
fn checked_negation<T: Numeric>(value: Option<T>) -> Result<T> {
    value.ok_or_else(|| overflow(T::DTYPE, "neg"))
}

/// A checked map over the present values carved from `batch`. Missing slots keep zero placeholders.
fn try_map_present_in_batch<T: Numeric>(
    v: &[T],
    val: &Validity,
    f: impl Fn(T) -> Result<T>,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<T>> {
    let dense = !val.has_nulls();
    stats::try_collect_in_batch(
        v.len(),
        (0..v.len()).map(|i| {
            if dense || val.is_valid_in_bounds(i) {
                f(v[i])
            } else {
                Ok(T::ZERO)
            }
        }),
        batch,
    )
}

fn map_present_in_batch<T: Numeric>(
    v: &[T],
    val: &Validity,
    f: impl Fn(T) -> Option<T>,
    op: &str,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<T>> {
    try_map_present_in_batch(v, val, |x| f(x).ok_or_else(|| overflow(T::DTYPE, op)), batch)
}

fn clip_vec_in_batch<T: Numeric>(
    v: &[T],
    valid: &Validity,
    lo: Option<T>,
    hi: Option<T>,
    batch: &mut AdmittedBatch,
) -> Result<AdmittedVec<T>> {
    if valid.has_nulls() {
        stats::collect_rows_in_batch(
            (0..v.len()).map(|i| {
                if valid.is_valid_in_bounds(i) { clip_value(v[i], lo, hi) } else { T::ZERO }
            }),
            batch,
        )
    } else {
        stats::collect_rows_in_batch(v.iter().map(|&x| clip_value(x, lo, hi)), batch)
    }
}

impl ClipBound {
    pub(super) fn is_nan(self) -> bool {
        matches!(self, Self::Float(x) if x.is_nan())
    }

    fn compare(self, other: Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::Integer(a), Self::Integer(b)) => Some(a.cmp(&b)),
            (Self::Integer(a), Self::Float(b) | Self::WideInteger(b)) => cmp_i64_f64(a, b),
            (Self::Float(a) | Self::WideInteger(a), Self::Integer(b)) => cmp_i64_f64(b, a).map(std::cmp::Ordering::reverse),
            (Self::Float(a) | Self::WideInteger(a), Self::Float(b) | Self::WideInteger(b)) => a.partial_cmp(&b),
        }
    }

    fn integer(self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(i),
            Self::Float(x) if fits(DType::I64, x) => Some(x as i64),
            _ => None,
        }
    }

    fn float(self) -> Result<f64> {
        match self {
            Self::Integer(i) => {
                exact_into(ExactValue::Int(i128::from(i)), ExactTarget::F64).map(ExactConverted::as_f64)
            }
            Self::Float(x) | Self::WideInteger(x) => Ok(x),
        }
    }

    fn fits_dtype(self, dtype: DType) -> bool {
        if self.is_nan() {
            return true;
        }
        match dtype {
            DType::Bool => matches!(self.integer(), Some(0 | 1)),
            DType::I32 => self.integer().is_some_and(|i| i32::try_from(i).is_ok()),
            DType::I64 => self.integer().is_some(),
            DType::F32 => match self {
                Self::Integer(i) => exact_into(ExactValue::Int(i128::from(i)), ExactTarget::F32).is_ok(),
                Self::Float(x) => exact_into(ExactValue::Float(x), ExactTarget::F32).is_ok(),
                Self::WideInteger(x) => x as f32 as f64 == x,
            },
            _ => true,
        }
    }

    /// The admitted output dtype for clipping, or `None` for text and datetime.
    pub fn output_dtype(dtype: DType, lower: Option<Self>, upper: Option<Self>) -> Option<DType> {
        match dtype {
            DType::Utf8 | DType::Datetime => None,
            _ if lower.into_iter().chain(upper).all(|b| b.fits_dtype(dtype)) => Some(dtype),
            _ => Some(DType::F64),
        }
    }

    /// Validate the interval even when there will be no columns to clip.
    pub fn validate_interval(lower: Option<Self>, upper: Option<Self>) -> Result<()> {
        if let (Some(lo), Some(hi)) = (lower, upper) {
            if lo.compare(hi) == Some(std::cmp::Ordering::Greater) {
                return Err(VolasError::Value(format!("clip lower ({lo}) must be <= upper ({hi})")));
            }
        }
        Ok(())
    }
}

impl Column {
    pub(super) fn cumsum_kernel(&self) -> Result<Column> {
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = if let ColumnValues::Bool(values) = &self.data {
            let mut acc = 0i64;
            let vec = stats::collect_rows(
                values.iter().map(|&b| {
                    acc += i64::from(b);
                    acc
                }),
                &mut scope,
            )?;
            Column::i64(vec.into_parts().0)
        } else {
            numeric_dispatch!(self, values => Numeric::into_column(stats::cumsum(values, &mut scope)?.into_parts().0))?
        };
        scope.commit();
        Ok(out)
    }

    pub(super) fn cummax_kernel(&self) -> Result<Column> {
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = match &self.data {
            ColumnValues::Bool(values) => Column::bool(bool_running(values, true, &mut scope)?.into_parts().0),
            _ => numeric_dispatch!(self, values => Numeric::into_column(stats::cummax(values, &mut scope)?.into_parts().0))?,
        };
        scope.commit();
        Ok(out)
    }

    pub(super) fn cummin_kernel(&self) -> Result<Column> {
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = match &self.data {
            ColumnValues::Bool(values) => Column::bool(bool_running(values, false, &mut scope)?.into_parts().0),
            _ => numeric_dispatch!(self, values => Numeric::into_column(stats::cummin(values, &mut scope)?.into_parts().0))?,
        };
        scope.commit();
        Ok(out)
    }

    pub(super) fn cumprod_kernel(&self) -> Result<Column> {
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let out = if let ColumnValues::Bool(values) = &self.data {
            let mut acc = 1i64;
            let vec = stats::collect_rows(
                values.iter().map(|&b| {
                    acc &= i64::from(b);
                    acc
                }),
                &mut scope,
            )?;
            Column::i64(vec.into_parts().0)
        } else {
            numeric_dispatch!(self, values => Numeric::into_column(stats::cumprod(values, &mut scope)?.into_parts().0))?
        };
        scope.commit();
        Ok(out)
    }

    pub(super) fn abs_kernel(&self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let val = &self.validity;
        let len = self.len();
        let ws = scope.workspace("column values");
        match &self.data {
            ColumnValues::Bool(_) => Ok(self.clone()),
            ColumnValues::I64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i64>(len))?;
                let out = map_present_in_batch(v, val, i64::checked_abs, "abs", &mut batch)?;
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(out)?), validity: val.clone() })
            }
            ColumnValues::I32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i32>(len))?;
                let out = map_present_in_batch(v, val, i32::checked_abs, "abs", &mut batch)?;
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(out)?), validity: val.clone() })
            }
            ColumnValues::F64(v) if val.has_nulls() => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f64>(len))?;
                let out = map_present_in_batch(v, val, |x| Some(x.abs()), "abs", &mut batch)?;
                Column::from_f64_buffer(batch.take_buffer(out)?, val.clone())
            }
            ColumnValues::F32(v) if val.has_nulls() => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f32>(len))?;
                let out = map_present_in_batch(v, val, |x| Some(x.abs()), "abs", &mut batch)?;
                Column::from_f32_buffer(batch.take_buffer(out)?, val.clone())
            }
            ColumnValues::F64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f64>(len))?;
                let out = stats::abs_in_batch(v, &mut batch)?;
                Column::from_f64_buffer(batch.take_buffer(out)?, Validity::dense())
            }
            ColumnValues::F32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f32>(len))?;
                let out = stats::abs_in_batch(v, &mut batch)?;
                Column::from_f32_buffer(batch.take_buffer(out)?, Validity::dense())
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn neg_kernel(&self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let valid = &self.validity;
        let len = self.len();
        let ws = scope.workspace("column values");
        match &self.data {
            ColumnValues::F64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f64>(len))?;
                let values = if valid.has_nulls() {
                    stats::collect_rows_in_batch(
                        (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }),
                        &mut batch,
                    )?
                } else {
                    stats::collect_rows_in_batch(v.iter().map(|&x| -x), &mut batch)?
                };
                Column::from_f64_buffer(batch.take_buffer(values)?, valid.clone())
            }
            ColumnValues::F32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f32>(len))?;
                let values = if valid.has_nulls() {
                    stats::collect_rows_in_batch(
                        (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }),
                        &mut batch,
                    )?
                } else {
                    stats::collect_rows_in_batch(v.iter().map(|&x| -x), &mut batch)?
                };
                Column::from_f32_buffer(batch.take_buffer(values)?, valid.clone())
            }
            ColumnValues::I64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i64>(len))?;
                let values = try_map_present_in_batch(v, valid, |x| checked_negation(x.checked_neg()), &mut batch)?;
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::I32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i32>(len))?;
                let values = try_map_present_in_batch(v, valid, |x| checked_negation(x.checked_neg()), &mut batch)?;
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(values)?), validity: valid.clone() })
            }
            _ => Err(VolasError::DType(format!(
                "cannot negate a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn round_kernel(&self, decimals: i32, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let valid = &self.validity;
        let len = self.len();
        let ws = scope.workspace("column values");
        match &self.data {
            ColumnValues::F64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f64>(len))?;
                let values = map_present_in_batch(v, valid, |x| decimal::round(x, decimals), "round", &mut batch)?;
                Column::from_f64_buffer(batch.take_buffer(values)?, valid.clone())
            }
            ColumnValues::F32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<f32>(len))?;
                let values = map_present_in_batch(v, valid, |x| decimal::round(x, decimals), "round", &mut batch)?;
                Column::from_f32_buffer(batch.take_buffer(values)?, valid.clone())
            }
            // a power-of-ten multiple past the dtype's range overflows
            ColumnValues::I64(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i64>(len))?;
                let values = map_present_in_batch(v, valid, |x| decimal::round_i64(x, decimals), "round", &mut batch)?;
                Ok(Column { data: ColumnValues::I64(batch.take_buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::I32(v) => {
                let mut batch = ws.admit_batch(len, buffer_bytes::<i32>(len))?;
                let values = map_present_in_batch(
                    v,
                    valid,
                    |x| decimal::round_i64(x as i64, decimals).and_then(|r| i32::try_from(r).ok()),
                    "round",
                    &mut batch,
                )?;
                Ok(Column { data: ColumnValues::I32(batch.take_buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::Bool(_) => Ok(self.clone()), // round(bool) == bool (pandas no-op)
            _ => Err(VolasError::DType(format!(
                "cannot round a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn clip_kernel(
        &self,
        lower: Option<ClipBound>,
        upper: Option<ClipBound>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Column> {
        let dtype = self.dtype();
        let lower_clean = lower.filter(|b| !b.is_nan());
        let upper_clean = upper.filter(|b| !b.is_nan());
        let output = ClipBound::output_dtype(dtype, lower_clean, upper_clean).ok_or_else(|| {
            VolasError::DType(format!("cannot clip a {dtype} column"))
        })?;
        ClipBound::validate_interval(lower, upper)?;
        let (lower, upper) = (lower_clean, upper_clean);
        let as_int = |b: ClipBound| b.integer().expect("bounds fit the output dtype");
        let float_bounds = || -> Result<_> {
            Ok((lower.map(ClipBound::float).transpose()?, upper.map(ClipBound::float).transpose()?))
        };
        let validity = &self.validity;
        let len = self.len();
        let out_bytes = match output {
            DType::Bool => buffer_bytes::<bool>(len),
            DType::I64 => buffer_bytes::<i64>(len),
            DType::I32 => buffer_bytes::<i32>(len),
            DType::F32 => buffer_bytes::<f32>(len),
            _ => buffer_bytes::<f64>(len),
        };
        let ws = scope.workspace("column values");
        let mut batch = ws.admit_batch(len, out_bytes)?;
        let output = match (&self.data, output) {
            (ColumnValues::Bool(v), DType::Bool) => {
                let force_true = lower.map(as_int) == Some(1);
                let force_false = upper.map(as_int) == Some(0);
                let clipped = stats::collect_rows_in_batch(
                    (0..v.len()).map(|i| validity.is_valid_in_bounds(i) && !force_false && (force_true || v[i])),
                    &mut batch,
                )?;
                Column { data: ColumnValues::Bool(batch.take_buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::I64(v), DType::I64) => {
                let clipped = clip_vec_in_batch(v, validity, lower.map(as_int), upper.map(as_int), &mut batch)?;
                Column { data: ColumnValues::I64(batch.take_buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::I32(v), DType::I32) => {
                let narrow = |b| as_int(b) as i32;
                let clipped = clip_vec_in_batch(v, validity, lower.map(narrow), upper.map(narrow), &mut batch)?;
                Column { data: ColumnValues::I32(batch.take_buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::F32(v), DType::F32) => {
                let (lo, hi) = float_bounds()?;
                let clipped = clip_vec_in_batch(v, validity, lo.map(|b| b as f32), hi.map(|b| b as f32), &mut batch)?;
                Column::from_f32_buffer(batch.take_buffer(clipped)?, validity.clone())?
            }
            (ColumnValues::F64(v), _) => {
                let (lo, hi) = float_bounds()?;
                let clipped = clip_vec_in_batch(v, validity, lo, hi, &mut batch)?;
                Column::from_f64_buffer(batch.take_buffer(clipped)?, validity.clone())?
            }
            _ => {
                let (lo, hi) = float_bounds()?;
                self.check_f64_domain("clip")?;
                let values = stats::collect_rows_in_batch(
                    (0..self.len()).map(|row| {
                        if self.is_valid_in_bounds(row) {
                            let value = self.get_f64(row);
                            clip_value(value, lo, hi)
                        } else {
                            0.0
                        }
                    }),
                    &mut batch,
                )?;
                Column::from_f64_buffer(batch.take_buffer(values)?, validity.clone())?
            }
        };
        Ok(output)
    }

    pub(super) fn shift_kernel(&self, n: isize, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let len = self.len();
        let ws = scope.workspace("shifted values");
        let has_missing = if len == 0 {
            false
        } else if !self.has_missing() {
            n != 0
        } else {
            true
        };
        let val_bytes = if has_missing { validity_bytes(len) } else { 0 };
        let data_len = match &self.data {
            ColumnValues::Str(v) => {
                let mut payload = 0u128;
                for i in 0..len {
                    if let Some(s) = super::shift_source(i, n, len).filter(|&s| self.is_valid_in_bounds(s)) {
                        payload = payload.saturating_add(v.get(s).len() as u128);
                    }
                }
                usize::try_from(payload)
                    .map_err(|_| crate::materialization::capacity_overflow("shifted values"))?
            }
            _ => 0,
        };
        let out_bytes = match &self.data {
            ColumnValues::F64(_) => buffer_bytes::<f64>(len),
            ColumnValues::F32(_) => buffer_bytes::<f32>(len),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => buffer_bytes::<i64>(len),
            ColumnValues::I32(_) => buffer_bytes::<i32>(len),
            ColumnValues::Bool(_) => buffer_bytes::<bool>(len),
            ColumnValues::Str(_) => utf8_buffer_bytes(len, data_len),
        };
        let mut batch = ws.admit_batch(len, out_bytes.saturating_add(val_bytes))?;
        self.shift_kernel_in_batch(n, has_missing, data_len, &ws, &mut batch)
    }

    fn shift_kernel_in_batch(
        &self,
        n: isize,
        has_missing: bool,
        data_len: usize,
        ws: &AdmittedWorkspace,
        batch: &mut AdmittedBatch,
    ) -> Result<Column> {
        let len = self.len();
        let validity = if !has_missing {
            Validity::dense()
        } else {
            Validity::from_packed_flags_in_batch(
                (0..len).map(|i| super::shift_source(i, n, len).is_some_and(|s| self.is_valid(s))),
                batch,
            )?
        };
        macro_rules! shift_fixed {
            ($v:expr, $fill:expr) => {{
                let mut out_buf = batch.take_vec(len, "shifted values")?;
                for _ in 0..len {
                    out_buf.push_reserved($fill);
                }
                let out = out_buf.as_mut_slice();
                if n >= 0 {
                    let k = (n as usize).min(len);
                    out[k..].copy_from_slice(&$v[..len - k]);
                } else {
                    let k = n.unsigned_abs().min(len);
                    out[..len - k].copy_from_slice(&$v[k..]);
                }
                batch.take_buffer(out_buf)?
            }};
        }
        Ok(match &self.data {
            ColumnValues::F64(v) => Column::from_f64_buffer(shift_fixed!(v, 0.0), validity)?,
            ColumnValues::F32(v) => Column::from_f32_buffer(shift_fixed!(v, 0.0), validity)?,
            ColumnValues::I64(v) => Column { data: ColumnValues::I64(shift_fixed!(v, 0)), validity },
            ColumnValues::I32(v) => Column { data: ColumnValues::I32(shift_fixed!(v, 0)), validity },
            ColumnValues::Bool(v) => Column { data: ColumnValues::Bool(shift_fixed!(v, false)), validity },
            ColumnValues::Datetime(v) => Column::from_datetime_buffer(shift_fixed!(v, 0), validity)?,
            ColumnValues::Str(v) => {
                let off_count = len.checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let off_ws = ws.with_role("string offsets");
                let mut offsets = batch.take_vec::<i64>(off_count, "string offsets")?;
                offsets.try_push(0, &off_ws)?;
                let mut data = batch.take_vec::<u8>(data_len, "shifted values")?;
                for i in 0..len {
                    let cell = super::shift_source(i, n, len)
                        .filter(|&s| self.is_valid_in_bounds(s))
                        .map_or("", |s| v.get(s));
                    data.try_extend_from_slice(cell.as_bytes(), ws)?;
                    let end = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.try_push(end, &off_ws)?;
                }
                let shifted = StrBuffer::try_from_buffers(
                    batch.take_buffer(offsets)?,
                    batch.take_buffer(data)?,
                    &validity,
                )?;
                Column { data: ColumnValues::Str(shifted), validity }
            }
        })
    }

    pub(super) fn diff_kernel(&self, n: isize, scope: &mut BudgetScope<'_>) -> Result<Column> {
        self.require_numeric()?;
        let rows = self.len();
        let has_missing = if rows == 0 {
            false
        } else if !self.has_missing() {
            n != 0
        } else {
            true
        };
        let val_bytes = if has_missing { validity_bytes(rows) } else { 0 };
        let present = |row| {
            super::shift_source(row, n, rows)
                .filter(|&previous| self.is_valid_in_bounds(row) && self.is_valid_in_bounds(previous))
        };
        let ws = scope.workspace("column values");
        match &self.data {
            ColumnValues::Bool(values) => {
                let mut batch = ws.admit_batch(rows, buffer_bytes::<bool>(rows).saturating_add(val_bytes))?;
                let mut data = batch.take_vec::<bool>(rows, "column values")?;
                for row in 0..rows {
                    data.try_push(present(row).is_some_and(|previous| values[row] ^ values[previous]), &ws)?;
                }
                let valid = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_packed_flags_in_batch((0..rows).map(|row| present(row).is_some()), &mut batch)?
                };
                Ok(Column { data: ColumnValues::Bool(batch.take_buffer(data)?), validity: valid })
            }
            ColumnValues::F64(values) => {
                let mut batch = ws.admit_batch(rows, buffer_bytes::<f64>(rows).saturating_add(val_bytes))?;
                let mut result = batch.take_vec::<f64>(rows, "column values")?;
                for row in 0..rows {
                    result.try_push(present(row).map_or(0.0, |prev| values[row] - values[prev]), &ws)?;
                }
                let validity = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_packed_flags_in_batch((0..rows).map(|row| present(row).is_some()), &mut batch)?
                };
                Column::from_f64_buffer(batch.take_buffer(result)?, validity)
            }
            ColumnValues::F32(values) => {
                let mut batch = ws.admit_batch(rows, buffer_bytes::<f32>(rows).saturating_add(val_bytes))?;
                let mut result = batch.take_vec::<f32>(rows, "column values")?;
                for row in 0..rows {
                    result.try_push(present(row).map_or(0.0, |prev| values[row] - values[prev]), &ws)?;
                }
                let validity = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_packed_flags_in_batch((0..rows).map(|row| present(row).is_some()), &mut batch)?
                };
                Column::from_f32_buffer(batch.take_buffer(result)?, validity)
            }
            _ => {
                let buf = match self.dtype() {
                    DType::I32 => buffer_bytes::<i32>(rows),
                    _ => buffer_bytes::<i64>(rows),
                };
                let shifted_val = if has_missing { validity_bytes(rows) } else { 0 };
                let diffed_val = if self.has_missing() { validity_bytes(rows) } else { 0 };
                let peak = buf
                    .saturating_mul(2)
                    .saturating_add(shifted_val)
                    .saturating_add(diffed_val);
                let mut batch = ws.admit_batch(rows, peak)?;
                let shifted = self.shift_kernel_in_batch(n, has_missing, 0, &ws, &mut batch)?;
                self.arith_kernel_in_batch(Operand::Column(&shifted), ArithOp::Bin(BinOp::Sub), false, &mut batch)
            }
        }
    }

    pub(super) fn fill_dir_kernel(&self, forward: bool, scope: &mut BudgetScope<'_>) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        let len = self.len();
        let str_buf = match &self.data {
            ColumnValues::Str(v) => Some(v),
            _ => None,
        };
        let mut has_missing = false;
        let mut payload = 0u128;
        let mut last: Option<usize> = None;
        for k in 0..len {
            let i = if forward { k } else { len - 1 - k };
            if self.is_valid_in_bounds(i) {
                last = Some(i);
            }
            if let Some(src) = last {
                if let Some(v) = str_buf {
                    payload = payload.saturating_add(v.get(src).len() as u128);
                }
            } else {
                has_missing = true;
            }
        }
        let data_len = usize::try_from(payload)
            .map_err(|_| crate::materialization::capacity_overflow("column values"))?;
        let out_bytes = match &self.data {
            ColumnValues::F64(_) => buffer_bytes::<f64>(len),
            ColumnValues::F32(_) => buffer_bytes::<f32>(len),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => buffer_bytes::<i64>(len),
            ColumnValues::I32(_) => buffer_bytes::<i32>(len),
            ColumnValues::Bool(_) => buffer_bytes::<bool>(len),
            ColumnValues::Str(_) => utf8_buffer_bytes(len, data_len),
        };
        let val_bytes = if has_missing { validity_bytes(len) } else { 0 };
        let peak = vec_bytes::<Option<usize>>(len)
            .saturating_add(out_bytes)
            .saturating_add(val_bytes);
        let ws = scope.workspace("column values");
        let mut batch = ws.admit_batch(len, peak)?;
        let src_ws = ws.with_role("fill direction sources");
        let mut src_buf = batch.take_vec::<Option<usize>>(len, "fill direction sources")?;
        for _ in 0..len {
            src_buf.try_push(None, &src_ws)?;
        }
        let src = src_buf.as_mut_slice();
        let mut last: Option<usize> = None;
        for k in 0..len {
            let i = if forward { k } else { len - 1 - k };
            if self.is_valid(i) {
                last = Some(i);
            }
            src[i] = last;
        }
        let validity = if !has_missing {
            Validity::dense()
        } else {
            Validity::from_packed_flags_in_batch(src.iter().map(|s| s.is_some()), &mut batch)?
        };
        Ok(match &self.data {
            ColumnValues::F64(v) => {
                let mut out = batch.take_vec::<f64>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.map_or(0.0, |j| v[j]), &ws)?;
                }
                Column::from_f64_buffer(batch.take_buffer(out)?, validity)?
            }
            ColumnValues::F32(v) => {
                let mut out = batch.take_vec::<f32>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.map_or(0.0, |j| v[j]), &ws)?;
                }
                Column::from_f32_buffer(batch.take_buffer(out)?, validity)?
            }
            ColumnValues::I64(v) => {
                let mut out = batch.take_vec::<i64>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.map_or(0, |j| v[j]), &ws)?;
                }
                Column { data: ColumnValues::I64(batch.take_buffer(out)?), validity }
            }
            ColumnValues::I32(v) => {
                let mut out = batch.take_vec::<i32>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.map_or(0, |j| v[j]), &ws)?;
                }
                Column { data: ColumnValues::I32(batch.take_buffer(out)?), validity }
            }
            ColumnValues::Bool(v) => {
                let mut out = batch.take_vec::<bool>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.is_some_and(|j| v[j]), &ws)?;
                }
                Column { data: ColumnValues::Bool(batch.take_buffer(out)?), validity }
            }
            ColumnValues::Datetime(v) => {
                let mut out = batch.take_vec::<i64>(len, "column values")?;
                for s in src.iter() {
                    out.try_push(s.map_or(0, |j| v[j]), &ws)?;
                }
                Column::from_datetime_buffer(batch.take_buffer(out)?, validity)?
            }
            ColumnValues::Str(v) => {
                let off_count = len.checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let off_ws = ws.with_role("string offsets");
                let mut offsets = batch.take_vec::<i64>(off_count, "string offsets")?;
                offsets.try_push(0, &off_ws)?;
                let mut data = batch.take_vec::<u8>(data_len, "column values")?;
                for s in src.iter() {
                    let cell = s.map_or("", |j| v.get(j));
                    data.try_extend_from_slice(cell.as_bytes(), &ws)?;
                    let end = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.try_push(end, &off_ws)?;
                }
                let strbuf = StrBuffer::try_from_buffers(
                    batch.take_buffer(offsets)?,
                    batch.take_buffer(data)?,
                    &validity,
                )?;
                Column { data: ColumnValues::Str(strbuf), validity }
            }
        })
    }

    #[doc(hidden)]
    pub fn drop_nans_in_budget(&self, budget: &mut crate::MemoryBudget) -> Result<Column> {
        let role = "drop NaN values";
        if !self.dtype().is_float() || !self.has_nan() {
            return Ok(self.clone());
        }
        let is_kept = |row| !self.valid_float_at(row).is_some_and(f64::is_nan);
        let rows = (0..self.len()).filter(|&row| is_kept(row)).count();
        let mut scope = budget.scope();
        let workspace = scope.workspace(role);
        let mut kept = workspace.vec::<usize>(rows)?;
        for row in 0..self.len() {
            if is_kept(row) {
                kept.try_push(row, &workspace)?;
            }
        }
        let result = self.gather_in(kept.as_slice().iter().copied(), 0, 0, &mut scope)?;
        scope.commit();
        Ok(result)
    }

    /// Interpolate between present neighbors in one funded float buffer.
    #[doc(hidden)]
    pub fn interpolate(&self, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let mut scope = budget.scope();
        let vec_peak = vec_bytes::<f64>(self.len());
        let mut batch = scope
            .workspace("interpolated column bytes")
            .admit_batch(self.len(), vec_peak)?;
        self.check_f64_domain("interpolate")?;
        let extra = buffer_bytes::<f64>(self.len())
            .saturating_sub(vec_peak)
            .saturating_add(if self.has_missing() { validity_bytes(self.len()) } else { 0 });
        batch.reserve_more(self.len(), extra, "interpolated column bytes")?;
        let col = self.interpolate_in_batch(&mut scope, &mut batch)?;
        scope.commit();
        Ok(col)
    }

    /// Interpolate between present neighbors, carving the value buffer and
    /// optional validity bitmap from `batch` while using `scope` for wide spill.
    pub(crate) fn interpolate_in_batch(
        &self,
        scope: &mut BudgetScope<'_>,
        batch: &mut AdmittedBatch,
    ) -> Result<Column> {
        self.require_numeric()?;
        let mut out = batch.take_vec::<f64>(self.len(), "interpolated column bytes")?;
        self.check_f64_domain("interpolate")?;
        for i in 0..self.len() {
            let val = if self.is_valid_in_bounds(i) { self.get_f64(i) } else { 0.0 };
            out.push_reserved(val);
        }
        let spill = scope.workspace("linear interpolation recovery").admit_wide_spill()?;
        let mut previous = None;
        let slice = out.as_mut_slice();
        for i in 0..slice.len() {
            if self.is_valid_in_bounds(i) {
                if let Some(left) = previous {
                    if i > left + 1 {
                        let (a, b) = (slice[left], slice[i]);
                        volas_numeric::quotient::interpolate_linear_gap(
                            a, b, &mut slice[left + 1..i], &spill,
                        )
                        .map_err(|_| scope.spill_over_budget(self.len(), "linear interpolation recovery"))?;
                    }
                }
                previous = Some(i);
            }
        }
        let first = (0..slice.len()).find(|&i| self.is_valid_in_bounds(i));
        let validity = if self.has_missing() {
            Validity::from_packed_flags_in_batch(
                (0..self.len()).map(|i| {
                    first.zip(previous).is_some_and(|(first, last)| (first..=last).contains(&i))
                }),
                batch,
            )?
        } else {
            Validity::dense()
        };
        Ok(Column { data: ColumnValues::F64(batch.take_buffer(out)?), validity })
    }

    /// Evaluate a float-domain transform directly in its admitted result buffer.
    #[doc(hidden)]
    pub fn math_transform(&self, map: impl Fn(f64) -> f64, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let mut scope = budget.scope();
        let workspace = scope.workspace("math transform bytes");
        let mut out = workspace.vec::<f64>(self.len())?;
        self.check_f64_domain("a math transform")?;
        for i in 0..self.len() {
            let v = if self.is_valid_in_bounds(i) { map(self.get_f64(i)) } else { 0.0 };
            out.try_push(v, &workspace)?;
        }
        let validity = self.validity().clone();
        validity.admit_storage_in(&mut scope)?;
        let col = Column { data: ColumnValues::F64(Buffer::from_admitted(out, &workspace)?), validity };
        scope.commit();
        Ok(col)
    }

    /// Share the value buffer and intersect the existing validity with a row predicate.
    pub(super) fn missing_unless(&self, keep: impl Fn(usize) -> bool) -> Result<Column> {
        let n = self.len();
        let valid = |i| keep(i) && self.is_valid_in_bounds(i);
        if (0..n).all(|i| !self.is_valid_in_bounds(i) || keep(i)) {
            return Ok(self.clone());
        }
        let validity = Validity::from_valid_iter(n, (0..n).map(valid))?;
        Ok(self.clone().with_validity(validity))
    }


}
