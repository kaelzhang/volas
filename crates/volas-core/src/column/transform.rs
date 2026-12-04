//! `Column` element-wise transforms — cumulatives, abs/round/clip,
//! shift/diff, fillna/ffill, and the conditional `select`.

use super::*;
use volas_numeric::decimal;

impl Column {
    /// Cumulative sum (pandas `cumsum`, skipna), dtype-preserving (`bool` -> int64
    /// counting trues). Missing values are skipped and stay missing (NA in → NA out).
    /// An integer overflow is an error.
    pub fn cumsum(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::Bool(v, val) } => cum(&widen_i64(v), val, stats::cumsum, i64::checked_add, "cumsum"),
            Column { data: ColumnData::I64(v, val) } => cum(v, val, stats::cumsum, i64::checked_add, "cumsum"),
            Column { data: ColumnData::I32(v, val) } => cum(v, val, stats::cumsum, i32::checked_add, "cumsum"),
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::cumsum(v)?)),
        }
    }

    /// Cumulative maximum (pandas `cummax`), dtype-preserving (`bool` running OR).
    /// Missing values are skipped and stay missing.
    pub fn cummax(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::Bool(v, val) } => {
                let out = if val.has_nulls() {
                    cum_valid(v, val, false, |a, b| Some(a || b)).expect("OR never fails")
                } else {
                    bool_running(v, true)
                };
                Ok(Column::bool_masked(out, val.clone()))
            }
            Column { data: ColumnData::I64(v, val) } => cum(v, val, |v| Ok(stats::cummax(v)), |a, x| Some(if x > a { x } else { a }), "cummax"),
            Column { data: ColumnData::I32(v, val) } => cum(v, val, |v| Ok(stats::cummax(v)), |a, x| Some(if x > a { x } else { a }), "cummax"),
            // running extreme is order-based, so str (lexical) / datetime (instant)
            // are valid, like min/max — not a numeric-only op.
            Column { data: ColumnData::Str(..) } | Column { data: ColumnData::Datetime(..) } => self.cum_extreme(true),
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::cummax(v))),
        }
    }

    /// Cumulative minimum (pandas `cummin`), dtype-preserving (`bool` running AND).
    /// Missing values are skipped and stay missing.
    pub fn cummin(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::Bool(v, val) } => {
                let out = if val.has_nulls() {
                    cum_valid(v, val, true, |a, b| Some(a && b)).expect("AND never fails")
                } else {
                    bool_running(v, false)
                };
                Ok(Column::bool_masked(out, val.clone()))
            }
            Column { data: ColumnData::I64(v, val) } => cum(v, val, |v| Ok(stats::cummin(v)), |a, x| Some(if x < a { x } else { a }), "cummin"),
            Column { data: ColumnData::I32(v, val) } => cum(v, val, |v| Ok(stats::cummin(v)), |a, x| Some(if x < a { x } else { a }), "cummin"),
            Column { data: ColumnData::Str(..) } | Column { data: ColumnData::Datetime(..) } => self.cum_extreme(false),
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::cummin(v))),
        }
    }

    /// Cumulative product (pandas `cumprod`), dtype-preserving (`bool` -> int64).
    /// Missing values are skipped and stay missing. An integer overflow is an error.
    pub fn cumprod(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::Bool(v, val) } => cum(&widen_i64(v), val, stats::cumprod, i64::checked_mul, "cumprod"),
            Column { data: ColumnData::I64(v, val) } => cum(v, val, stats::cumprod, i64::checked_mul, "cumprod"),
            Column { data: ColumnData::I32(v, val) } => cum(v, val, stats::cumprod, i32::checked_mul, "cumprod"),
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::cumprod(v)?)),
        }
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving. `abs` of a
    /// missing value stays missing; `abs(i64::MIN)` has no int64 result, so it is an
    /// overflow error (pandas returns `i64::MIN`); a `bool` column is
    /// unchanged (`abs(bool) == bool`).
    pub fn abs(&self) -> Result<Column> {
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
            _ => numeric_dispatch!(self, v => Numeric::into_column(stats::abs(v)?)),
        }
    }

    /// Element-wise negation (unary `-`), dtype-preserving: a float flips its sign
    /// (`0.0` gives `-0.0`; a missing value stays missing), and `-i64::MIN` has no
    /// int64 result, so it is an overflow error. A bool, str or
    /// datetime column has no negation (pandas raises for all three).
    pub fn neg(&self) -> Result<Column> {
        match self {
            Column { data: ColumnData::F64(v) } => Ok(Column::f64(v.iter().map(|&x| -x).collect())),
            Column { data: ColumnData::F32(v) } => Ok(Column::f32(v.iter().map(|&x| -x).collect())),
            Column { data: ColumnData::I64(v, val) } => Ok(Column::i64_masked(
                map_present(v, val, i64::checked_neg, "neg")?,
                val.clone(),
            )),
            Column { data: ColumnData::I32(v, val) } => Ok(Column::i32_masked(
                map_present(v, val, i32::checked_neg, "neg")?,
                val.clone(),
            )),
            other => Err(VolasError::DType(format!(
                "cannot negate a {} column",
                other.dtype()
            ))),
        }
    }

    /// Round to `decimals` places (pandas `round`), dtype-preserving: for floats the
    /// correctly rounded decimal ([`decimal::round`]: half-to-even on the exact value,
    /// Python's `round`), and for ints an identity at `decimals >= 0` or a banker's round
    /// to the nearest power-of-ten multiple at negative `decimals`. A result past the
    /// dtype's range is an overflow.
    pub fn round(&self, decimals: i32) -> Result<Column> {
        match self {
            Column { data: ColumnData::F64(v) } => Ok(Column::f64(round_floats(v, decimals)?)),
            Column { data: ColumnData::F32(v) } => Ok(Column::f32(round_floats(v, decimals)?)),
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

    /// Clamp to `[lower, upper]` (either bound optional), pandas `clip`. Stays in
    /// the column dtype when every present bound fits it losslessly. Other bounds
    /// promote the column to float64. A bool has numeric values 0 and 1.
    ///
    /// A `NaN` bound is no bound (pandas). A float32 column keeps its dtype only while
    /// every bound lies in the float32 range: a finite bound past it would clamp
    /// finite values to `±inf`, so the result is float64.
    pub fn clip(&self, lower: Option<f64>, upper: Option<f64>) -> Result<Column> {
        let (lower, upper) = (lower.filter(|x| !x.is_nan()), upper.filter(|x| !x.is_nan()));
        match self {
            Column { data: ColumnData::Bool(v, val) } => {
                let fits_bool = |bound: Option<f64>| bound.is_none_or(|x| x == 0.0 || x == 1.0);
                if fits_bool(lower) && fits_bool(upper) {
                    let force_true = lower == Some(1.0);
                    let force_false = upper == Some(0.0);
                    let clipped = v.iter().map(|&b| !force_false && (force_true || b)).collect();
                    return Ok(Column::bool_masked(clipped, val.clone()));
                }
            }
            Column { data: ColumnData::F64(_) } | Column { data: ColumnData::F32(_) } | Column { data: ColumnData::I64(_, _) } | Column { data: ColumnData::I32(_, _) } => {}
            other => {
                return Err(VolasError::DType(format!(
                    "cannot clip a {} column",
                    other.dtype()
                )))
            }
        }
        let bound_fits = |b: Option<f64>| {
            b.is_none_or(|x| match self.dtype() {
                DType::F32 => crate::numeric::f64_to_f32_in_range(x).is_some(),
                dtype => fits(dtype, x),
            })
        };
        // Stay in dtype when every present bound fits it (float64 always; float32 a
        // bound in its range; an integer dtype an integral bound it holds); otherwise
        // the result is float64.
        let stay = bound_fits(lower) && bound_fits(upper);
        if stay {
            let validity = self.validity().cloned().unwrap_or_default();
            numeric_dispatch!(self, v => Numeric::into_column(clip_vec(v, lower, upper)))
                .map(|c| c.with_validity(validity))
        } else {
            // Promotion maps missing values to NaN before clipping.
            Ok(Column::f64(clip_vec(&self.to_f64_domain("clip")?, lower, upper)))
        }
    }

    /// Shift values by `n` periods (pandas `shift`), dtype-preserving for every
    /// dtype (`str` included). Vacated cells become missing (`NaN` for float,
    /// `volas.NA` for int/bool/str, `NaT` for datetime); a shifted-in value keeps
    /// its own missingness.
    pub fn shift(&self, n: isize) -> Result<Column> {
        let len = self.len();
        // Validity of the result: a cell is present when its source cell exists and
        // was itself present. Only the nullable (int/bool) variants build it; the
        // value buffers shift with a single `memcpy` via `shift_fill`.
        let nulls = || {
            Validity::from_valid_iter(
                len,
                (0..len).map(|i| super::shift_source(i, n, len).is_some_and(|s| self.is_valid(s))),
            )
        };
        Ok(match self {
            Column { data: ColumnData::F64(v) } => Column::f64(shift_fill(v, n, f64::NAN)),
            Column { data: ColumnData::F32(v) } => Column::f32(shift_fill(v, n, f32::NAN)),
            Column { data: ColumnData::I64(v, _) } => Column::i64_masked(shift_fill(v, n, 0), nulls()?),
            Column { data: ColumnData::I32(v, _) } => Column::i32_masked(shift_fill(v, n, 0), nulls()?),
            Column { data: ColumnData::Bool(v, _) } => Column::bool_masked(shift_fill(v, n, false), nulls()?),
            Column { data: ColumnData::Datetime(v) } => Column::datetime(shift_fill(v, n, i64::MIN)),
            Column { data: ColumnData::Str(v, _) } => {
                // a gap cell holds an empty placeholder, masked by the gap validity
                let cells = (0..len).map(|i| super::shift_source(i, n, len).map_or("", |s| v.get(s)));
                let shifted = StrBuffer::try_from_slices(cells)?;
                Column { data: ColumnData::Str(shifted, nulls()?) }
            }
        })
    }

    /// Discrete difference `x[i] - x[i-n]` (pandas `diff`), dtype-preserving: the
    /// first `n` cells (the shift gap) are missing. `diff` **is** subtraction, so it
    /// inherits [`binary`](Self::binary)'s rules: int stays int (NA gap), bool-bool
    /// subtraction is unsupported, and `str` / `datetime` raise — a datetime
    /// difference requires a timedelta dtype.
    pub fn diff(&self, n: isize) -> Result<Column> {
        match self {
            Column { data: ColumnData::F64(v) } => Ok(Column::f64(diff_kernel(v, n, f64::NAN))),
            Column { data: ColumnData::F32(v) } => Ok(Column::f32(diff_kernel(v, n, f32::NAN))),
            // int -> int diff; bool -> "bool subtraction unsupported"; str/datetime
            // -> require_numeric error (all enforced by `binary`).
            _ => self.binary(&self.shift(n)?, BinOp::Sub),
        }
    }

    /// Replace missing cells with the constant `value` (pandas `fillna`),
    /// dtype-preserving when `value` fits the dtype, else promoting an int column
    /// to float (a non-integral fill). A float32 column takes the fill through the
    /// lossless conversion ([`convert_lossless`](Self::convert_lossless)): rounded to
    /// float32, a finite value past its range an `Overflow` error.
    pub fn fillna(&self, value: f64) -> Result<Column> {
        if !self.has_missing() {
            return Ok(self.clone());
        }
        let len = self.len();
        Ok(match self {
            Column { data: ColumnData::F64(v) } => Column::f64(
                v.iter()
                    .map(|&x| if x.is_nan() { value } else { x })
                    .collect(),
            ),
            Column { data: ColumnData::F32(v) } => {
                let fill = Column::f64(vec![value]).convert_lossless(DType::F32)?;
                let ColumnData::F32(fill) = &fill.data else { unreachable!("a float32 conversion") };
                let fill = fill[0];
                Column::f32(v.iter().map(|&x| if x.is_nan() { fill } else { x }).collect())
            }
            Column { data: ColumnData::I64(v, val) } => match i64::try_from_f64(value) {
                Some(iv) => Column::i64(
                    (0..len)
                        .map(|i| if val.is_valid(i) { v[i] } else { iv })
                        .collect(),
                ),
                // a fractional fill promotes to float64 losslessly: an int past
                // 2^53 raises rather than rounding
                None => return self.convert_lossless(DType::F64)?.fillna(value),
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
            Column { data: ColumnData::Bool(..) } => Column::f64(
                self.project_f64_vec()
                    .iter()
                    .map(|&x| if x.is_nan() { value } else { x })
                    .collect(),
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

    /// Forward-fill (`forward = true`, pandas `ffill`) or backward-fill (`bfill`)
    /// missing cells from the nearest present value in that direction,
    /// dtype-preserving; leading / trailing cells with no source stay missing.
    pub fn fill_dir(&self, forward: bool) -> Result<Column> {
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
            Column { data: ColumnData::F64(v) } => {
                Column::f64(src.iter().map(|s| s.map_or(f64::NAN, |j| v[j])).collect())
            }
            Column { data: ColumnData::F32(v) } => {
                Column::f32(src.iter().map(|s| s.map_or(f32::NAN, |j| v[j])).collect())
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
            Column { data: ColumnData::Datetime(v) } => {
                Column::datetime(src.iter().map(|s| s.map_or(i64::MIN, |j| v[j])).collect())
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

    /// `where` / `mask` core: pick `self` where `cond` is true, else `other`,
    /// producing `target` dtype (the caller resolves keep-vs-promote so the fill's
    /// value/type is accounted for). Picks i64 natively when `target` is `I64`
    /// (no f64 round-trip, so large ints stay exact). `self`, `cond` and `other`
    /// must have one length, else a [`VolasError::Shape`] error before any read.
    pub fn select(&self, cond: &[bool], other: &Column, target: DType) -> Result<Column> {
        let n = self.require_same_len(other)?;
        if cond.len() != n {
            return Err(VolasError::Shape(format!(
                "condition has {} entries but the operands have {n}",
                cond.len()
            )));
        }
        // Homogeneous floats already carry missing values in-band. Pick their
        // bytes directly: no masked copies or conversions of either input.
        match (self, other, target) {
            (Column { data: ColumnData::F64(a) }, Column { data: ColumnData::F64(b) }, DType::F64) => {
                return Ok(Column::f64(stats::select(cond, a, b)));
            }
            (Column { data: ColumnData::F32(a) }, Column { data: ColumnData::F32(b) }, DType::F32) => {
                return Ok(Column::f32(stats::select(cond, a, b)));
            }
            _ => {}
        }
        match target {
            DType::I64 => Ok(Column::i64_masked(
                stats::select(cond, &self.as_i64_vec()?, &other.as_i64_vec()?),
                self.select_nulls(cond, other)?,
            )),
            DType::I32 => Ok(Column::i32_masked(
                stats::select(cond, &self.as_i32_vec()?, &other.as_i32_vec()?),
                self.select_nulls(cond, other)?,
            )),
            // float targets: each PICKED cell converts losslessly —
            // an int past the float's exact range raises, never rounds; a cell
            // the condition does not pick is never converted.
            DType::F32 => {
                let (a, b) = self.picked_as(cond, other, target)?;
                let (a, b) = (a.to_f32_vec(), b.to_f32_vec());
                Ok(Column::f32(stats::select(cond, &a, &b)))
            }
            // bool ∘ bool stays bool (pandas keeps a bool result when the fill is
            // also bool); `bool` isn't `Numeric`, so the pick is inlined.
            DType::Bool => {
                let (a, b) = (self.as_bool_vec()?, other.as_bool_vec()?);
                Ok(Column::bool_masked(
                    (0..cond.len())
                        .map(|i| if cond[i] { a[i] } else { b[i] })
                        .collect(),
                    self.select_nulls(cond, other)?,
                ))
            }
            // str / datetime stay in their dtype (a default `other` of NA keeps the
            // kept values and marks the rest missing) instead of an f64 funnel that
            // turned every kept string into NaN.
            DType::Utf8 => {
                let (a, b) = (self.as_str_buf()?, other.as_str_buf()?);
                let valid = self.select_nulls(cond, other)?;
                let picked = StrBuffer::try_from_slices((0..cond.len()).map(|i| {
                    if !valid.is_valid(i) {
                        ""
                    } else if cond[i] {
                        a.get(i)
                    } else {
                        b.get(i)
                    }
                }))?;
                Ok(Column { data: ColumnData::Str(picked, valid) })
            }
            DType::Datetime => {
                let (a, b) = (self.as_datetime_vec()?, other.as_datetime_vec()?);
                Ok(Column::datetime(
                    (0..cond.len())
                        .map(|i| if cond[i] { a[i] } else { b[i] })
                        .collect(),
                ))
            }
            _ => {
                let (a, b) = self.picked_as(cond, other, DType::F64)?;
                Ok(Column::f64(stats::select(cond, &a.project_f64_vec(), &b.project_f64_vec())))
            }
        }
    }

    /// Pick `self` where `cond` is true, else the scalar string `fill`, charging
    /// only the slots where `cond` is false and admitting total bytes before
    /// allocation (so `fillna(big, limit=1)` materializes one copy, not `len`).
    pub fn select_str_scalar(&self, cond: &[bool], fill: &str) -> Result<Column> {
        let n = self.len();
        if cond.len() != n {
            return Err(VolasError::Shape(format!(
                "condition has {} entries but the operands have {n}",
                cond.len()
            )));
        }
        let Column { data: ColumnData::Str(a, av) } = self else {
            return Err(VolasError::DType(format!(
                "cannot select a {} column as str",
                self.dtype()
            )));
        };
        let valid = Validity::from_valid_iter(n, (0..n).map(|i| !cond[i] || av.is_valid(i)))?;
        let picked = StrBuffer::try_from_slices((0..n).map(|i| {
            if !cond[i] {
                fill
            } else if av.is_valid(i) {
                a.get(i)
            } else {
                ""
            }
        }))?;
        Ok(Column { data: ColumnData::Str(picked, valid) })
    }

    /// `self`'s cells where `cond` holds and `other`'s where it does not, each
    /// side converted losslessly to the float `target` with its unpicked cells
    /// masked missing first (so only a value that lands in the result can raise).
    fn picked_as(&self, cond: &[bool], other: &Column, target: DType) -> Result<(Column, Column)> {
        Ok((
            self.missing_unless(|i| cond[i])?.convert_lossless(target)?,
            other.missing_unless(|i| !cond[i])?.convert_lossless(target)?,
        ))
    }

    /// The column with every cell where `keep(i)` is false made missing, in the
    /// dtype's own representation (`NaN` / `NaT` in-band, else a validity hole).
    pub(super) fn missing_unless(&self, keep: impl Fn(usize) -> bool) -> Result<Column> {
        let n = self.len();
        let and = |val: &Validity| Validity::from_valid_iter(n, (0..n).map(|i| keep(i) && val.is_valid(i)));
        Ok(match self {
            Column { data: ColumnData::F64(v) } => Column::f64((0..n).map(|i| if keep(i) { v[i] } else { f64::NAN }).collect()),
            Column { data: ColumnData::F32(v) } => Column::f32((0..n).map(|i| if keep(i) { v[i] } else { f32::NAN }).collect()),
            Column { data: ColumnData::I64(v, val) } => Column { data: ColumnData::I64(v.clone(), and(val)?) },
            Column { data: ColumnData::I32(v, val) } => Column { data: ColumnData::I32(v.clone(), and(val)?) },
            Column { data: ColumnData::Bool(v, val) } => Column { data: ColumnData::Bool(v.clone(), and(val)?) },
            Column { data: ColumnData::Str(v, val) } => Column { data: ColumnData::Str(v.clone(), and(val)?) },
            Column { data: ColumnData::Datetime(v) } => {
                Column::datetime((0..n).map(|i| if keep(i) { v[i] } else { i64::MIN }).collect())
            }
        })
    }

    /// Picked validity for `select`: position `i` is present when the *chosen*
    /// side (`self` where `cond`, else `other`) is present there.
    fn select_nulls(&self, cond: &[bool], other: &Column) -> Result<Validity> {
        Validity::from_valid_iter(
            cond.len(),
            (0..cond.len()).map(|i| {
                if cond[i] {
                    self.is_valid(i)
                } else {
                    other.is_valid(i)
                }
            }),
        )
    }
}

/// Each float rounded to `decimals` places ([`decimal::round`]); a result past the
/// dtype's range is an overflow.
fn round_floats<F: decimal::RoundFloat + Numeric>(v: &[F], decimals: i32) -> Result<Vec<F>> {
    decimal::round_slice(v, decimals).ok_or_else(|| overflow(F::DTYPE, "round"))
}
