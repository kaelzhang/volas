//! `Column` element-wise transforms — cumulatives, abs/round/clip,
//! shift/diff, fillna/ffill, and the conditional `select`.

use super::*;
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

/// A checked map over the present values. Missing slots keep zero placeholders.
fn try_map_present<T: Numeric>(v: &[T], val: &Validity, f: impl Fn(T) -> Result<T>) -> Result<Vec<T>> {
    let dense = !val.has_nulls();
    stats::try_collect(v.len(), (0..v.len()).map(|i| {
        if dense || val.is_valid_in_bounds(i) {
            f(v[i])
        } else {
            Ok(T::ZERO)
        }
    }))
}

fn map_present<T: Numeric>(v: &[T], val: &Validity, f: impl Fn(T) -> Option<T>, op: &str) -> Result<Vec<T>> {
    try_map_present(v, val, |x| f(x).ok_or_else(|| overflow(T::DTYPE, op)))
}

/// Numeric clip bound with its integer origin preserved until the output dtype is known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClipBound {
    Integer(i64),
    Float(f64),
    /// The exact float64 encoding of an integer outside int64.
    WideInteger(f64),
}

impl std::fmt::Display for ClipBound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Integer(i) => i.fmt(f),
            Self::Float(x) | Self::WideInteger(x) => x.fmt(f),
        }
    }
}

impl ClipBound {
    fn is_nan(self) -> bool {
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
            Self::Integer(i) => i64_to_f64_exact(i).ok_or_else(|| {
                VolasError::DType(format!("{i} is not exactly representable as float64"))
            }),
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
                Self::Integer(i) => i64_to_f32_exact(i).is_some(),
                Self::Float(x) => f64_to_f32_in_range(x).is_some(),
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
        if let ColumnData::Bool(values, _) = &self.data {
            return Ok(Column::i64(stats::cumsum(&widen_i64(values))?));
        }
        numeric_dispatch!(self, values => Numeric::into_column(stats::cumsum(values)?))
    }

    pub(super) fn cummax_kernel(&self) -> Result<Column> {
        match &self.data {
            ColumnData::Bool(values, _) => Ok(Column::bool(bool_running(values, true))),
            _ => numeric_dispatch!(self, values => Numeric::into_column(stats::cummax(values))),
        }
    }

    pub(super) fn cummin_kernel(&self) -> Result<Column> {
        match &self.data {
            ColumnData::Bool(values, _) => Ok(Column::bool(bool_running(values, false))),
            _ => numeric_dispatch!(self, values => Numeric::into_column(stats::cummin(values))),
        }
    }

    pub(super) fn cumprod_kernel(&self) -> Result<Column> {
        if let ColumnData::Bool(values, _) = &self.data {
            return Ok(Column::i64(stats::cumprod(&widen_i64(values))?));
        }
        numeric_dispatch!(self, values => Numeric::into_column(stats::cumprod(values)?))
    }

    pub(super) fn abs_kernel(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::Bool(_, _) } => Ok(self.clone()),
            Column { data: ColumnData::I64(v, val) } => Ok(Column::i64_masked(
                map_present(v, val, i64::checked_abs, "abs")?,
                val.clone(),
            )),
            Column { data: ColumnData::I32(v, val) } => Ok(Column::i32_masked(
                map_present(v, val, i32::checked_abs, "abs")?,
                val.clone(),
            )),
            Column { data: ColumnData::F64(v, valid) } if valid.has_nulls() =>
                Column::f64_with(map_present(v, valid, |x| Some(x.abs()), "abs")?, valid.clone()),
            Column { data: ColumnData::F32(v, valid) } if valid.has_nulls() =>
                Column::f32_with(map_present(v, valid, |x| Some(x.abs()), "abs")?, valid.clone()),
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::abs(v)?)),
        }
    }

    pub(super) fn neg_kernel(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::F64(v, valid) } => {
                let values = if valid.has_nulls() {
                    (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }).collect()
                } else {
                    v.iter().map(|&x| -x).collect()
                };
                Column::f64_with(values, valid.clone())
            },
            Column { data: ColumnData::F32(v, valid) } => {
                let values = if valid.has_nulls() {
                    (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { -v[i] } else { 0.0 }).collect()
                } else {
                    v.iter().map(|&x| -x).collect()
                };
                Column::f32_with(values, valid.clone())
            },
            Column { data: ColumnData::I64(v, val) } => Ok(Column::i64_masked(
                try_map_present(v, val, |x| checked_negation(x.checked_neg()))?,
                val.clone(),
            )),
            Column { data: ColumnData::I32(v, val) } => Ok(Column::i32_masked(
                try_map_present(v, val, |x| checked_negation(x.checked_neg()))?,
                val.clone(),
            )),
            other => Err(VolasError::DType(format!(
                "cannot negate a {} column",
                other.dtype()
            ))),
        }
    }

    pub(super) fn round_kernel(&self, decimals: i32) -> Result<Column> {
        match self {
            Column { data: ColumnData::F64(v, valid) } => {
                let values = if valid.has_nulls() {
                    map_present(v, valid, |x| decimal::round(x, decimals), "round")?
                } else {
                    round_floats(v, decimals)?
                };
                Column::f64_with(values, valid.clone())
            },
            Column { data: ColumnData::F32(v, valid) } => {
                let values = if valid.has_nulls() {
                    map_present(v, valid, |x| decimal::round(x, decimals), "round")?
                } else {
                    round_floats(v, decimals)?
                };
                Column::f32_with(values, valid.clone())
            },
            // a power-of-ten multiple past the dtype's range overflows
            Column { data: ColumnData::I64(v, val) } => Ok(Column::i64_masked(
                map_present(v, val, |x| decimal::round_i64(x, decimals), "round")?,
                val.clone(),
            )),
            Column { data: ColumnData::I32(v, val) } => Ok(Column::i32_masked(
                map_present(
                    v,
                    val,
                    |x| decimal::round_i64(x as i64, decimals).and_then(|r| i32::try_from(r).ok()),
                    "round",
                )?,
                val.clone(),
            )),
            Column { data: ColumnData::Bool(_, _) } => Ok(self.clone()), // round(bool) == bool (pandas no-op)
            other => Err(VolasError::DType(format!(
                "cannot round a {} column",
                other.dtype()
            ))),
        }
    }

    pub(super) fn clip_kernel(&self, lower: Option<ClipBound>, upper: Option<ClipBound>) -> Result<Column> {
        ClipBound::validate_interval(lower, upper)?;
        let lower = lower.filter(|b| !b.is_nan());
        let upper = upper.filter(|b| !b.is_nan());
        let dtype = self.dtype();
        let output = ClipBound::output_dtype(dtype, lower, upper).ok_or_else(|| {
            VolasError::DType(format!("cannot clip a {dtype} column"))
        })?;
        let as_int = |b: ClipBound| b.integer().expect("bounds fit the output dtype");
        let float_bounds = || -> Result<_> {
            Ok((lower.map(ClipBound::float).transpose()?, upper.map(ClipBound::float).transpose()?))
        };
        let output = match (&self.data, output) {
            (ColumnData::Bool(v, validity), DType::Bool) => {
                let force_true = lower.map(as_int) == Some(1);
                let force_false = upper.map(as_int) == Some(0);
                let clipped = (0..v.len()).map(|i| {
                    validity.is_valid_in_bounds(i) && !force_false && (force_true || v[i])
                }).collect();
                Column::bool_masked(clipped, validity.clone())
            }
            (ColumnData::I64(v, validity), DType::I64) => {
                Column::i64_masked(clip_vec(v, validity, lower.map(as_int), upper.map(as_int)), validity.clone())
            }
            (ColumnData::I32(v, validity), DType::I32) => {
                let narrow = |b| as_int(b) as i32;
                Column::i32_masked(clip_vec(v, validity, lower.map(narrow), upper.map(narrow)), validity.clone())
            }
            (ColumnData::F32(v, valid), DType::F32) => {
                let (lo, hi) = float_bounds()?;
                Column::f32(clip_vec(v, valid, lo.map(|b| b as f32), hi.map(|b| b as f32)))
            }
            (ColumnData::F64(v, valid), _) => {
                let (lo, hi) = float_bounds()?;
                Column::f64(clip_vec(v, valid, lo, hi))
            }
            _ => {
                let (lo, hi) = float_bounds()?;
                self.check_f64_domain("clip")?;
                let values = (0..self.len()).map(|row| {
                    if self.is_valid_in_bounds(row) {
                        let value = self.get_f64(row);
                        clip_value(value, lo, hi)
                    } else {
                        0.0
                    }
                }).collect();
                Column::f64(values)
            }
        };
        Ok(output.with_validity(self.validity().clone()))
    }

    pub(super) fn shift_kernel(&self, n: isize) -> Result<Column> {
        let len = self.len();
        // Shift the validity with the values and clear the vacated positions.
        let nulls = || {
            Validity::from_valid_iter(
                len,
                (0..len).map(|i| super::shift_source(i, n, len).is_some_and(|s| self.is_valid(s))),
            )
        };
        Ok(match self {
            Column { data: ColumnData::F64(v, _) } => Column::f64_with(shift_fill(v, n, 0.0), nulls()?)?,
            Column { data: ColumnData::F32(v, _) } => Column::f32_with(shift_fill(v, n, 0.0), nulls()?)?,
            Column { data: ColumnData::I64(v, _) } => Column::i64_masked(shift_fill(v, n, 0), nulls()?),
            Column { data: ColumnData::I32(v, _) } => Column::i32_masked(shift_fill(v, n, 0), nulls()?),
            Column { data: ColumnData::Bool(v, _) } => Column::bool_masked(shift_fill(v, n, false), nulls()?),
            Column { data: ColumnData::Datetime(v, _) } => Column::datetime_with(shift_fill(v, n, 0), nulls()?)?,
            Column { data: ColumnData::Str(v, _) } => {
                // a gap cell holds an empty placeholder, masked by the gap validity
                let cells = (0..len).map(|i| super::shift_source(i, n, len).filter(|&s| self.is_valid_in_bounds(s)).map_or("", |s| v.get(s)));
                let shifted = StrBuffer::try_from_slices(cells)?;
                Column { data: ColumnData::Str(shifted, nulls()?) }
            }
        })
    }

    pub(super) fn diff_kernel(&self, n: isize) -> Result<Column> {
        self.require_numeric()?;
        let rows = self.len();
        if let ColumnData::Bool(values, _) = &self.data {
            let present = |row| super::shift_source(row, n, rows).filter(|&previous| {
                self.is_valid_in_bounds(row) && self.is_valid_in_bounds(previous)
            });
            let data = (0..rows).map(|row| present(row).is_some_and(|previous| values[row] ^ values[previous])).collect();
            let valid = Validity::from_valid_iter(rows, (0..rows).map(|row| present(row).is_some()))?;
            return Column::bool_with(data, valid);
        }
        macro_rules! difference {
            ($values:expr, $new:ident) => {{
                let present = |row| super::shift_source(row, n, rows).filter(|&previous| {
                    self.is_valid_in_bounds(row) && self.is_valid_in_bounds(previous)
                });
                let result = (0..rows).map(|row| present(row).map_or(0.0, |prev| $values[row] - $values[prev])).collect();
                let validity = Validity::from_valid_iter(rows, (0..rows).map(|row| present(row).is_some()))?;
                return Column::$new(result, validity);
            }};
        }
        match &self.data {
            ColumnData::F64(values, _) => difference!(values, f64_with),
            ColumnData::F32(values, _) => difference!(values, f32_with),
            _ => {}
        }
        self.arith_kernel(Operand::Column(&self.shift_kernel(n)?), ArithOp::Bin(BinOp::Sub), false)
    }

    pub(super) fn fillna_kernel(&self, value: f64) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        let len = self.len();
        Ok(match self {
            Column { data: ColumnData::F64(v, _) } => Column::f64(
                (0..len).map(|i| if self.is_valid_in_bounds(i) { v[i] } else { value })
                    .collect(),
            ),
            Column { data: ColumnData::F32(v, _) } => {
                let fill = Column::f64(vec![value]).convert_lossless(DType::F32)?;
                let ColumnData::F32(fill, _) = &fill.data else { unreachable!("a float32 conversion") };
                let fill = fill[0];
                Column::f32((0..len).map(|i| if self.is_valid_in_bounds(i) { v[i] } else { fill }).collect())
            }
            Column { data: ColumnData::I64(v, val) } => match i64::try_from_f64(value) {
                Some(iv) => Column::i64(
                    (0..len)
                        .map(|i| if val.is_valid(i) { v[i] } else { iv })
                        .collect(),
                ),
                // a fractional fill promotes to float64 losslessly: an int past
                // 2^53 raises rather than rounding
                None => Column::f64(stats::try_collect(len, (0..len).map(|i| {
                    if !val.is_valid_in_bounds(i) { return Ok(value); }
                    i64_to_f64_exact(v[i]).ok_or_else(|| outside_f64_domain(v[i], "fillna"))
                }))?),
            },
            Column { data: ColumnData::I32(v, val) } => match i32::try_from_f64(value) {
                Some(iv) => Column::i32(
                    (0..len)
                        .map(|i| if val.is_valid(i) { v[i] } else { iv })
                        .collect(),
                ),
                None => Column::f64(
                    (0..len)
                        .map(|i| if val.is_valid(i) { v[i] as f64 } else { value })
                        .collect(),
                ),
            },
            // a 0/1 fill keeps bool; a non-0/1 fill promotes the (numeric-family)
            // bool column to float.
            Column { data: ColumnData::Bool(v, val) } if value == 0.0 || value == 1.0 => Column::bool(
                (0..len)
                    .map(|i| if val.is_valid(i) { v[i] } else { value != 0.0 })
                    .collect(),
            ),
            Column { data: ColumnData::Bool(v, valid) } => Column::f64(
                (0..len).map(|i| if valid.is_valid_in_bounds(i) { f64::from(u8::from(v[i])) } else { value }).collect(),
            ),
            // A numeric fill cannot apply to a non-numeric column: volas has no
            // `object` dtype to hold a mixed string/number or datetime/number
            // column, and the old f64 funnel silently turned valid strings into the
            // fill and lost the datetime dtype. Reject it.
            Column { data: ColumnData::Str(..) } | Column { data: ColumnData::Datetime(..) } => {
                return Err(VolasError::DType(format!(
                    "cannot fill a {} column with the numeric value {value} (volas has \
                     no object dtype); drop or select the missing rows instead",
                    self.dtype(),
                )))
            }
        })
    }

    pub(super) fn fill_dir_kernel(&self, forward: bool) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        let len = self.len();
        // For each position, the source index of the value to carry in, or `None`.
        let mut src = vec![None; len];
        let mut last: Option<usize> = None;
        for k in 0..len {
            let i = if forward { k } else { len - 1 - k };
            if self.is_valid(i) {
                last = Some(i);
            }
            src[i] = last;
        }
        let validity = Validity::from_valid_iter(len, src.iter().map(|s| s.is_some()))?;
        Ok(match self {
            Column { data: ColumnData::F64(v, _) } => {
                Column::f64_with(src.iter().map(|s| s.map_or(0.0, |j| v[j])).collect(), validity)?
            }
            Column { data: ColumnData::F32(v, _) } => {
                Column::f32_with(src.iter().map(|s| s.map_or(0.0, |j| v[j])).collect(), validity)?
            }
            Column { data: ColumnData::I64(v, _) } => Column::i64_masked(
                src.iter().map(|s| s.map_or(0, |j| v[j])).collect(),
                validity,
            ),
            Column { data: ColumnData::I32(v, _) } => Column::i32_masked(
                src.iter().map(|s| s.map_or(0, |j| v[j])).collect(),
                validity,
            ),
            Column { data: ColumnData::Bool(v, _) } => Column::bool_masked(
                src.iter().map(|s| s.is_some_and(|j| v[j])).collect(),
                validity,
            ),
            Column { data: ColumnData::Datetime(v, _) } => {
                Column::datetime_with(src.iter().map(|s| s.map_or(0, |j| v[j])).collect(), validity)?
            }
            // str carries missing too: gather the carried value (empty placeholder
            // for an unfilled cell, which `validity` then marks NA) after admitting
            // the total materialized byte count.
            Column { data: ColumnData::Str(v, _) } => Column {
                data: ColumnData::Str(
                    StrBuffer::try_from_slices(src.iter().map(|s| s.map_or("", |j| v.get(j))))?,
                    validity,
                ),
            },
        })
    }

    pub fn drop_nans_in_budget(&self, budget: &mut crate::MemoryBudget) -> Result<Column> {
        let role = "drop NaN values";
        let layout = |rows| (
            super::plan::fixed_maybe_masked(self.dtype(), rows, self.has_missing()),
            crate::BufferKind::RawWords { count: rows, elem_bytes: size_of::<usize>() },
        );
        // A known NaN rules out zero-copy. All NA rows must survive the gather.
        if self.known_has_nan() == Some(true) {
            let rows = self.null_count();
            let (kind, positions) = layout(rows);
            budget.check_transient(rows, kind.bytes() + positions.bytes(), role)?;
        }
        if !self.dtype().is_float() || !self.has_nan() {
            return Ok(self.clone());
        }
        let is_kept = |row| !self.valid_float_at(row).is_some_and(f64::is_nan);
        let rows = (0..self.len()).filter(|&row| is_kept(row)).count();
        let (kind, positions) = layout(rows);
        let mut plan = crate::MaterializationPlan::new(role, rows);
        let out = plan.push(kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
        let indices = plan.push(positions, crate::SharingMode::Owned, crate::Lifetime::Transient { stage: 0 });
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut kept = admitted.alloc_vec(indices, rows)?;
        kept.extend((0..self.len()).filter(|&row| is_kept(row)));
        let result = self.gather_admitted(kept.iter().copied(), 0, 0, &mut admitted, out)?;
        admitted.finish();
        scope.commit();
        Ok(result)
    }

    /// Interpolate between present neighbors in one admitted float buffer.
    pub fn interpolate(&self, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let plan = super::ColumnOpPlan::for_columns(
            std::slice::from_ref(self), super::ColumnOp::Interpolate, "interpolated column bytes",
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let slot = admitted.slot(0);
        let output = self.interpolate_admitted(admitted.plan_mut(), slot)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    /// Interpolate into storage admitted by a cumulative column plan.
    #[doc(hidden)]
    pub fn interpolate_admitted(&self, admitted: &mut crate::AdmittedPlan, slot: crate::PlanSlot) -> Result<Column> {
        self.require_numeric()?;
        self.check_f64_domain("interpolate")?;
        let mut out = admitted.alloc_vec(slot, self.len())?;
        out.extend((0..self.len()).map(|i| if self.is_valid_in_bounds(i) { self.get_f64(i) } else { 0.0 }));
        let mut previous = None;
        for i in 0..out.len() {
            if self.is_valid_in_bounds(i) {
                if let Some(left) = previous {
                    if i > left + 1 {
                        let (a, b) = (out[left], out[i]);
                        volas_numeric::quotient::interpolate_linear_gap(a, b, &mut out[left + 1..i]);
                    }
                }
                previous = Some(i);
            }
        }
        let first = (0..out.len()).find(|&i| self.is_valid_in_bounds(i));
        let validity = if self.has_missing() {
            admitted.alloc_validity_from_iter(slot, out.len(), (0..out.len()).map(|i| {
                first.zip(previous).is_some_and(|(first, last)| (first..=last).contains(&i))
            }))?
        } else {
            Validity::dense()
        };
        Column::f64_with(out, validity)
    }

    /// Evaluate a float-domain transform directly in its admitted result buffer.
    pub fn math_transform(&self, map: impl Fn(f64) -> f64, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let plan = super::ColumnOpPlan::for_fixed_output(DType::F64, self.len(), false, "math transform bytes");
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        self.check_f64_domain("a math transform")?;
        let slot = admitted.slot(0);
        let mut out = admitted.plan_mut().alloc_vec(slot, self.len())?;
        out.extend((0..self.len()).map(|i| {
            if self.is_valid_in_bounds(i) { map(self.get_f64(i)) } else { 0.0 }
        }));
        admitted.finish();
        scope.commit();
        Column::f64_with(out, self.validity().clone())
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

/// Each float rounded to `decimals` places ([`decimal::round`]); a result past the
/// dtype's range is an overflow.
fn round_floats<F: decimal::RoundFloat + Numeric>(v: &[F], decimals: i32) -> Result<Vec<F>> {
    decimal::round_slice(v, decimals).ok_or_else(|| overflow(F::DTYPE, "round"))
}
