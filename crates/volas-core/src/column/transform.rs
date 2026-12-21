//! `Column` element-wise transforms — cumulatives, abs/round/clip,
//! shift/diff, fillna/ffill, and the conditional `select`.

use super::*;
use crate::materialization::{
    AdmittedVec, AllocLayout, AllocPlan, AllocSink, BudgetScope, BufferLayout, Utf8BufferLayout,
    ValidityLayout, VecLayout,
};

mod interpolate;

struct PlannedColumn<F> {
    peak: u128,
    run: F,
}

impl<F: FnOnce(&mut AllocSink<'_, '_>) -> Result<Column>> AllocLayout for PlannedColumn<F> {
    type Output = Column;
    fn exact_bytes(&self) -> Result<u128> {
        Ok(self.peak)
    }
    fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        (self.run)(sink)
    }
}

fn run_planned(
    scope: &mut BudgetScope<'_>,
    role: &'static str,
    rows: usize,
    peak: u128,
    run: impl FnOnce(&mut AllocSink<'_, '_>) -> Result<Column>,
) -> Result<Column> {
    let mut plan = AllocPlan::empty();
    let tok = plan.output(PlannedColumn { peak, run })?;
    let funded = plan.fund(scope, role, rows)?;
    funded.alloc(tok)
}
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
pub(super) fn checked_negation<T: Numeric>(value: Option<T>) -> Result<T> {
    value.ok_or_else(|| overflow(T::DTYPE, "neg"))
}

/// A checked map over the present values carved from `sink`. Missing slots keep zero placeholders.
fn try_map_present_in<T: Numeric>(
    v: &[T],
    val: &Validity,
    f: impl Fn(T) -> Result<T>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    let dense = !val.has_nulls();
    stats::try_collect(
        v.len(),
        (0..v.len()).map(|i| {
            if dense || val.is_valid_in_bounds(i) {
                f(v[i])
            } else {
                Ok(T::ZERO)
            }
        }),
        sink,
    )
}

fn map_present_in<T: Numeric>(
    v: &[T],
    val: &Validity,
    f: impl Fn(T) -> Option<T>,
    op: &str,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    try_map_present_in(v, val, |x| f(x).ok_or_else(|| overflow(T::DTYPE, op)), sink)
}

fn clip_vec_in<T: Numeric>(
    v: &[T],
    valid: &Validity,
    lo: Option<T>,
    hi: Option<T>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    if valid.has_nulls() {
        stats::collect_rows(
            (0..v.len()).map(|i| {
                if valid.is_valid_in_bounds(i) { clip_value(v[i], lo, hi) } else { T::ZERO }
            }),
            sink,
        )
    } else {
        stats::collect_rows(v.iter().map(|&x| clip_value(x, lo, hi)), sink)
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

    pub(super) fn integer(self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(i),
            Self::Float(x) if fits(DType::I64, x) => Some(x as i64),
            _ => None,
        }
    }

    pub(super) fn float(self) -> Result<f64> {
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
    pub(super) fn cumsum_kernel(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        match &self.data {
            ColumnValues::Bool(values) => {
                let mut acc = 0i64;
                let vec = stats::collect_rows(
                    values.iter().map(|&b| {
                        acc += i64::from(b);
                        acc
                    }),
                    sink,
                )?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::F64(values) => {
                let vec = stats::cumsum(values, sink)?;
                Column::from_f64_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::F32(values) => {
                let vec = stats::cumsum(values, sink)?;
                Column::from_f32_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::I64(values) => {
                let vec = stats::cumsum(values, sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::I32(values) => {
                let vec = stats::cumsum(values, sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(vec)?), validity: Validity::dense() })
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn cummax_kernel(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        match &self.data {
            ColumnValues::Bool(values) => {
                let vec = bool_running(values, true, sink)?;
                Ok(Column { data: ColumnValues::Bool(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::F64(values) => {
                let vec = stats::cummax(values, sink)?;
                Column::from_f64_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::F32(values) => {
                let vec = stats::cummax(values, sink)?;
                Column::from_f32_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::I64(values) => {
                let vec = stats::cummax(values, sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::I32(values) => {
                let vec = stats::cummax(values, sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(vec)?), validity: Validity::dense() })
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn cummin_kernel(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        match &self.data {
            ColumnValues::Bool(values) => {
                let vec = bool_running(values, false, sink)?;
                Ok(Column { data: ColumnValues::Bool(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::F64(values) => {
                let vec = stats::cummin(values, sink)?;
                Column::from_f64_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::F32(values) => {
                let vec = stats::cummin(values, sink)?;
                Column::from_f32_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::I64(values) => {
                let vec = stats::cummin(values, sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::I32(values) => {
                let vec = stats::cummin(values, sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(vec)?), validity: Validity::dense() })
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn cumprod_kernel(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        match &self.data {
            ColumnValues::Bool(values) => {
                let mut acc = 1i64;
                let vec = stats::collect_rows(
                    values.iter().map(|&b| {
                        acc &= i64::from(b);
                        acc
                    }),
                    sink,
                )?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::F64(values) => {
                let vec = stats::cumprod(values, sink)?;
                Column::from_f64_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::F32(values) => {
                let vec = stats::cumprod(values, sink)?;
                Column::from_f32_buffer(sink.buffer(vec)?, Validity::dense())
            }
            ColumnValues::I64(values) => {
                let vec = stats::cumprod(values, sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(vec)?), validity: Validity::dense() })
            }
            ColumnValues::I32(values) => {
                let vec = stats::cumprod(values, sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(vec)?), validity: Validity::dense() })
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn abs_kernel_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        let val = &self.validity;
        match &self.data {
            ColumnValues::Bool(_) => Ok(self.clone()),
            ColumnValues::I64(v) => {
                let out = map_present_in(v, val, i64::checked_abs, "abs", sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(out)?), validity: val.clone() })
            }
            ColumnValues::I32(v) => {
                let out = map_present_in(v, val, i32::checked_abs, "abs", sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(out)?), validity: val.clone() })
            }
            ColumnValues::F64(v) if val.has_nulls() => {
                let out = map_present_in(v, val, |x| Some(x.abs()), "abs", sink)?;
                Column::from_f64_buffer(sink.buffer(out)?, val.clone())
            }
            ColumnValues::F32(v) if val.has_nulls() => {
                let out = map_present_in(v, val, |x| Some(x.abs()), "abs", sink)?;
                Column::from_f32_buffer(sink.buffer(out)?, val.clone())
            }
            ColumnValues::F64(v) => {
                let out = stats::abs_in(v, sink)?;
                Column::from_f64_buffer(sink.buffer(out)?, Validity::dense())
            }
            ColumnValues::F32(v) => {
                let out = stats::abs_in(v, sink)?;
                Column::from_f32_buffer(sink.buffer(out)?, Validity::dense())
            }
            _ => Err(VolasError::DType(format!(
                "a numeric operation is not supported on a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn abs_kernel(&self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let bytes = self.unary_peak_bytes(UnaryOp::Abs)?;
        if bytes == 0 {
            return Ok(self.clone());
        }
        run_planned(scope, "column values", self.len(), bytes, |sink| self.abs_kernel_in(sink))
    }

    pub(super) fn neg_kernel_in(&self, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) => {
                let values = if valid.has_nulls() {
                    stats::collect_rows(
                        (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }),
                        sink,
                    )?
                } else {
                    stats::collect_rows(v.iter().map(|&x| -x), sink)?
                };
                Column::from_f64_buffer(sink.buffer(values)?, valid.clone())
            }
            ColumnValues::F32(v) => {
                let values = if valid.has_nulls() {
                    stats::collect_rows(
                        (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }),
                        sink,
                    )?
                } else {
                    stats::collect_rows(v.iter().map(|&x| -x), sink)?
                };
                Column::from_f32_buffer(sink.buffer(values)?, valid.clone())
            }
            ColumnValues::I64(v) => {
                let values = try_map_present_in(v, valid, |x| checked_negation(x.checked_neg()), sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::I32(v) => {
                let values = try_map_present_in(v, valid, |x| checked_negation(x.checked_neg()), sink)?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(values)?), validity: valid.clone() })
            }
            _ => Err(VolasError::DType(format!(
                "cannot negate a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn neg_kernel(&self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let bytes = self.unary_peak_bytes(UnaryOp::Neg)?;
        run_planned(scope, "column values", self.len(), bytes, |sink| self.neg_kernel_in(sink))
    }

    pub(super) fn round_kernel_in(&self, decimals: i32, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) => {
                let values = map_present_in(v, valid, |x| decimal::round(x, decimals), "round", sink)?;
                Column::from_f64_buffer(sink.buffer(values)?, valid.clone())
            }
            ColumnValues::F32(v) => {
                let values = map_present_in(v, valid, |x| decimal::round(x, decimals), "round", sink)?;
                Column::from_f32_buffer(sink.buffer(values)?, valid.clone())
            }
            // a power-of-ten multiple past the dtype's range overflows
            ColumnValues::I64(v) => {
                let values = map_present_in(v, valid, |x| decimal::round_i64(x, decimals), "round", sink)?;
                Ok(Column { data: ColumnValues::I64(sink.buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::I32(v) => {
                let values = map_present_in(
                    v,
                    valid,
                    |x| decimal::round_i64(x as i64, decimals).and_then(|r| i32::try_from(r).ok()),
                    "round",
                    sink,
                )?;
                Ok(Column { data: ColumnValues::I32(sink.buffer(values)?), validity: valid.clone() })
            }
            ColumnValues::Bool(_) => Ok(self.clone()), // round(bool) == bool (pandas no-op)
            _ => Err(VolasError::DType(format!(
                "cannot round a {} column",
                self.dtype()
            ))),
        }
    }

    pub(super) fn round_kernel(&self, decimals: i32, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let bytes = self.unary_peak_bytes(UnaryOp::Round { decimals })?;
        if bytes == 0 {
            return Ok(self.clone());
        }
        run_planned(scope, "column values", self.len(), bytes, |sink| self.round_kernel_in(decimals, sink))
    }

    pub(super) fn clip_kernel_in(
        &self,
        lower: Option<ClipBound>,
        upper: Option<ClipBound>,
        sink: &mut AllocSink<'_, '_>,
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
        let output = match (&self.data, output) {
            (ColumnValues::Bool(v), DType::Bool) => {
                let force_true = lower.map(as_int) == Some(1);
                let force_false = upper.map(as_int) == Some(0);
                let clipped = stats::collect_rows(
                    (0..v.len()).map(|i| validity.is_valid_in_bounds(i) && !force_false && (force_true || v[i])),
                    sink,
                )?;
                Column { data: ColumnValues::Bool(sink.buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::I64(v), DType::I64) => {
                let clipped = clip_vec_in(v, validity, lower.map(as_int), upper.map(as_int), sink)?;
                Column { data: ColumnValues::I64(sink.buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::I32(v), DType::I32) => {
                let narrow = |b| as_int(b) as i32;
                let clipped = clip_vec_in(v, validity, lower.map(narrow), upper.map(narrow), sink)?;
                Column { data: ColumnValues::I32(sink.buffer(clipped)?), validity: validity.clone() }
            }
            (ColumnValues::F32(v), DType::F32) => {
                let (lo, hi) = float_bounds()?;
                let clipped = clip_vec_in(v, validity, lo.map(|b| b as f32), hi.map(|b| b as f32), sink)?;
                Column::from_f32_buffer(sink.buffer(clipped)?, validity.clone())?
            }
            (ColumnValues::F64(v), _) => {
                let (lo, hi) = float_bounds()?;
                let clipped = clip_vec_in(v, validity, lo, hi, sink)?;
                Column::from_f64_buffer(sink.buffer(clipped)?, validity.clone())?
            }
            _ => {
                let (lo, hi) = float_bounds()?;
                self.check_f64_domain("clip")?;
                let values = stats::collect_rows(
                    (0..self.len()).map(|row| {
                        if self.is_valid_in_bounds(row) {
                            let value = self.get_f64(row);
                            clip_value(value, lo, hi)
                        } else {
                            0.0
                        }
                    }),
                    sink,
                )?;
                Column::from_f64_buffer(sink.buffer(values)?, validity.clone())?
            }
        };
        Ok(output)
    }

    pub(super) fn clip_kernel(
        &self,
        lower: Option<ClipBound>,
        upper: Option<ClipBound>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Column> {
        let out_bytes = self.unary_peak_bytes(UnaryOp::Clip { lower, upper })?;
        run_planned(scope, "column values", self.len(), out_bytes, |sink| {
            self.clip_kernel_in(lower, upper, sink)
        })
    }

    pub(super) fn shift_layout(&self, n: isize) -> Result<(bool, usize)> {
        let len = self.len();
        let has_missing = len != 0 && (self.has_missing() || n != 0);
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
        Ok((has_missing, data_len))
    }

    pub(super) fn shift_kernel_sink(&self, n: isize, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        let (has_missing, data_len) = self.shift_layout(n)?;
        self.shift_kernel_in(n, has_missing, data_len, sink)
    }

    pub(super) fn shift_peak_bytes_for(&self, has_missing: bool, data_len: usize) -> u128 {
        let len = self.len();
        let val_bytes = if has_missing {
            ValidityLayout::new(len).exact_bytes().unwrap_or(u128::MAX)
        } else {
            0
        };
        let out_bytes = match &self.data {
            ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => BufferLayout::<i64>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::I32(_) => BufferLayout::<i32>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::Bool(_) => BufferLayout::<bool>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::Str(_) => Utf8BufferLayout::new(len, data_len).exact_bytes().unwrap_or(u128::MAX),
        };
        out_bytes.saturating_add(val_bytes)
    }

    pub(super) fn shift_kernel(&self, n: isize, scope: &mut BudgetScope<'_>) -> Result<Column> {
        // M16(b) / V-15: check Utf8 offsets+header floor before scanning string lengths.
        if matches!(self.data, ColumnValues::Str(_)) {
            let mut floor_plan = AllocPlan::empty();
            floor_plan.output(Utf8BufferLayout::new(self.len(), 0))?;
            let floor = floor_plan.fund(scope, "shifted values", self.len())?;
            drop(floor);
        }
        let (has_missing, data_len) = self.shift_layout(n)?;
        let peak = self.shift_peak_bytes_for(has_missing, data_len);
        run_planned(scope, "shifted values", self.len(), peak, |sink| {
            self.shift_kernel_in(n, has_missing, data_len, sink)
        })
    }

    fn shift_kernel_in(
        &self,
        n: isize,
        has_missing: bool,
        data_len: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let len = self.len();
        let validity = if !has_missing {
            Validity::dense()
        } else {
            Validity::from_packed_flags_in(
                (0..len).map(|i| super::shift_source(i, n, len).is_some_and(|s| self.is_valid(s))),
                sink,
            )?
        };
        macro_rules! shift_fixed {
            ($v:expr, $fill:expr) => {{
                let mut out_buf = sink.vec(len)?;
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
                sink.buffer(out_buf)?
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
                let mut offsets = {
                    let mut off_sink = sink.with_role("string offsets");
                    off_sink.vec::<i64>(off_count)?
                };
                offsets.push_reserved(0);
                let mut data = sink.vec::<u8>(data_len)?;
                for i in 0..len {
                    let cell = super::shift_source(i, n, len)
                        .filter(|&s| self.is_valid_in_bounds(s))
                        .map_or("", |s| v.get(s));
                    data.try_extend_from_slice(cell.as_bytes(), sink)?;
                    let end = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.push_reserved(end);
                }
                let shifted = StrBuffer::try_from_buffers(
                    sink.buffer(offsets)?,
                    sink.buffer(data)?,
                    &validity,
                )?;
                Column { data: ColumnValues::Str(shifted), validity }
            }
        })
    }

    pub(super) fn diff_kernel_in(&self, n: isize, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        self.require_numeric()?;
        let rows = self.len();
        let has_missing = if rows == 0 {
            false
        } else if !self.has_missing() {
            n != 0
        } else {
            true
        };
        let present = |row| {
            super::shift_source(row, n, rows)
                .filter(|&previous| self.is_valid_in_bounds(row) && self.is_valid_in_bounds(previous))
        };
        match &self.data {
            ColumnValues::Bool(values) => {
                let mut data = sink.vec::<bool>(rows)?;
                for row in 0..rows {
                    data.push_reserved(present(row).is_some_and(|previous| values[row] ^ values[previous]));
                }
                let valid = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_flags_in((0..rows).map(|row| present(row).is_some()), false, sink)?
                };
                Ok(Column { data: ColumnValues::Bool(sink.buffer(data)?), validity: valid })
            }
            ColumnValues::F64(values) => {
                let mut result = sink.vec::<f64>(rows)?;
                for row in 0..rows {
                    result.push_reserved(present(row).map_or(0.0, |prev| values[row] - values[prev]));
                }
                let validity = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_flags_in((0..rows).map(|row| present(row).is_some()), false, sink)?
                };
                Column::from_f64_buffer(sink.buffer(result)?, validity)
            }
            ColumnValues::F32(values) => {
                let mut result = sink.vec::<f32>(rows)?;
                for row in 0..rows {
                    result.push_reserved(present(row).map_or(0.0, |prev| values[row] - values[prev]));
                }
                let validity = if !has_missing {
                    Validity::dense()
                } else {
                    Validity::from_flags_in((0..rows).map(|row| present(row).is_some()), false, sink)?
                };
                Column::from_f32_buffer(sink.buffer(result)?, validity)
            }
            _ => {
                let shifted = self.shift_kernel_in(n, has_missing, 0, sink)?;
                self.arith_kernel_in(Operand::Column(&shifted), ArithOp::Bin(BinOp::Sub), false, sink)
            }
        }
    }

    pub(super) fn diff_kernel(&self, n: isize, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let peak = self.unary_peak_bytes(UnaryOp::Diff { n })?;
        run_planned(scope, "column values", self.len(), peak, |sink| self.diff_kernel_in(n, sink))
    }

    pub(super) fn fill_dir_layout(&self, forward: bool) -> Result<(bool, usize)> {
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
        Ok((has_missing, data_len))
    }

    pub(super) fn fill_dir_kernel_in(&self, forward: bool, sink: &mut AllocSink<'_, '_>) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        let (has_missing, data_len) = self.fill_dir_layout(forward)?;
        self.fill_dir_inner(forward, has_missing, data_len, sink)
    }

    pub(super) fn fill_dir_peak_bytes_for(&self, has_missing: bool, data_len: usize) -> u128 {
        let len = self.len();
        let out_bytes = match &self.data {
            ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::I64(_) | ColumnValues::Datetime(_) => BufferLayout::<i64>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::I32(_) => BufferLayout::<i32>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::Bool(_) => BufferLayout::<bool>::new(len).exact_bytes().unwrap_or(u128::MAX),
            ColumnValues::Str(_) => Utf8BufferLayout::new(len, data_len).exact_bytes().unwrap_or(u128::MAX),
        };
        let val_bytes = if has_missing {
            ValidityLayout::new(len).exact_bytes().unwrap_or(u128::MAX)
        } else {
            0
        };
        VecLayout::<Option<usize>>::new(len)
            .exact_bytes()
            .unwrap_or(u128::MAX)
            .saturating_add(out_bytes)
            .saturating_add(val_bytes)
    }

    pub(super) fn fill_dir_kernel(&self, forward: bool, scope: &mut BudgetScope<'_>) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        // M16(a)/(b) / V-15: check fixed metadata floor (scratch + value buffer)
        // before scanning values in `fill_dir_layout`.
        {
            let mut floor_plan = AllocPlan::empty();
            floor_plan.scratch(VecLayout::<Option<usize>>::new(self.len()))?;
            match &self.data {
                ColumnValues::F64(_) => { floor_plan.output(BufferLayout::<f64>::new(self.len()))?; }
                ColumnValues::F32(_) => { floor_plan.output(BufferLayout::<f32>::new(self.len()))?; }
                ColumnValues::I64(_) | ColumnValues::Datetime(_) => { floor_plan.output(BufferLayout::<i64>::new(self.len()))?; }
                ColumnValues::I32(_) => { floor_plan.output(BufferLayout::<i32>::new(self.len()))?; }
                ColumnValues::Bool(_) => { floor_plan.output(BufferLayout::<bool>::new(self.len()))?; }
                ColumnValues::Str(_) => { floor_plan.output(Utf8BufferLayout::new(self.len(), 0))?; }
            }
            let floor = floor_plan.fund(scope, "column values", self.len())?;
            drop(floor);
        }
        let (has_missing, data_len) = self.fill_dir_layout(forward)?;
        let peak = self.fill_dir_peak_bytes_for(has_missing, data_len);
        run_planned(scope, "column values", self.len(), peak, |sink| {
            self.fill_dir_inner(forward, has_missing, data_len, sink)
        })
    }

    fn fill_dir_inner(
        &self,
        forward: bool,
        has_missing: bool,
        data_len: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let len = self.len();
        let mut src_buf = {
            let mut src_sink = sink.with_role("fill direction sources");
            src_sink.vec::<Option<usize>>(len)?
        };
        for _ in 0..len {
            src_buf.push_reserved(None);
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
            Validity::from_flags_in(src.iter().map(|s| s.is_some()), false, sink)?
        };
        fn fill_copy_in<T: Copy + crate::Element>(
            v: &[T],
            src: &[Option<usize>],
            default: T,
            sink: &mut AllocSink<'_, '_>,
        ) -> Result<Buffer<T>> {
            let mut out = sink.vec::<T>(src.len())?;
            for s in src {
                out.push_reserved(s.map_or(default, |j| v[j]));
            }
            sink.buffer(out)
        }
        let col = match &self.data {
            ColumnValues::F64(v) => Column::from_f64_buffer(fill_copy_in(v.as_slice(), src, 0.0, sink)?, validity)?,
            ColumnValues::F32(v) => Column::from_f32_buffer(fill_copy_in(v.as_slice(), src, 0.0, sink)?, validity)?,
            ColumnValues::I64(v) => Column { data: ColumnValues::I64(fill_copy_in(v.as_slice(), src, 0, sink)?), validity },
            ColumnValues::I32(v) => Column { data: ColumnValues::I32(fill_copy_in(v.as_slice(), src, 0, sink)?), validity },
            ColumnValues::Bool(v) => Column { data: ColumnValues::Bool(fill_copy_in(v.as_slice(), src, false, sink)?), validity },
            ColumnValues::Datetime(v) => Column::from_datetime_buffer(fill_copy_in(v.as_slice(), src, 0, sink)?, validity)?,
            ColumnValues::Str(v) => {
                let off_count = len.checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let mut offsets = {
                    let mut off_sink = sink.with_role("string offsets");
                    off_sink.vec::<i64>(off_count)?
                };
                offsets.push_reserved(0);
                let mut data = sink.vec::<u8>(data_len)?;
                for s in src.iter() {
                    let cell = s.map_or("", |j| v.get(j));
                    data.try_extend_from_slice(cell.as_bytes(), sink)?;
                    let end = i64::try_from(data.len())
                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                    offsets.push_reserved(end);
                }
                let strbuf = StrBuffer::try_from_buffers(
                    sink.buffer(offsets)?,
                    sink.buffer(data)?,
                    &validity,
                )?;
                Column { data: ColumnValues::Str(strbuf), validity }
            }
        };
        Ok(col)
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
        let result = {
            let mut sink = scope.sink(role);
            let mut kept = sink.vec::<usize>(rows)?;
            for row in 0..self.len() {
                if is_kept(row) {
                    kept.push_reserved(row);
                }
            }
            self.gather_with_spare_in(kept.as_slice().iter().copied(), 0, 0, &mut sink)?
        };
        scope.commit();
        Ok(result)
    }
}
