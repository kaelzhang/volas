//! AR7 quantized-reservation unary, shift, diff, mask, clip, float-predicate,
//! and boolean-position kernels on [`Column`].

use std::cmp::Ordering;

use volas_numeric::decimal;

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, FundedStrBuilder, MemoryBudget,
    MemoryReservation,
};
use crate::buffer::{Buffer, Element};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::{overflow, Numeric};
use crate::ops::{ClipBound, RankMethod, UnaryOp};
use crate::validity::Validity;
use crate::Reduction;

use super::funded::{drop_and_shrink_vec, finish_str_vecs, finish_vec_buffer};
use super::kernels::{clip_value, shift_source};
use super::ops::BitwiseOperand;
use super::transform::checked_negation;
use super::{Column, ColumnValues};

fn map_present_funded<T: Numeric + Element>(
    v: &[T],
    val: &Validity,
    res: &mut MemoryReservation,
    f: impl Fn(T) -> Result<T>,
) -> Result<Buffer<T>> {
    let dense = !val.has_nulls();
    let mut out = try_alloc_exact_vec::<T>(v.len(), res, "column values")?;
    for (i, &x) in v.iter().enumerate() {
        if dense || val.is_valid_in_bounds(i) {
            match f(x) {
                Ok(y) => out.push(y),
                Err(err) => {
                    drop_and_shrink_vec(out, res);
                    return Err(err);
                }
            }
        } else {
            out.push(T::ZERO);
        }
    }
    finish_vec_buffer(out, res, "column values")
}

impl Column {
    #[doc(hidden)]
    pub fn unary_funded(&self, op: UnaryOp, budget: &MemoryBudget) -> Result<Column> {
        let valid = &self.validity;
        match op {
            UnaryOp::Abs => {
                if matches!(self.data, ColumnValues::Bool(_)) {
                    let mut out = self.clone();
                    out.admit_on(budget, "column values")?;
                    return Ok(out);
                }
                let mut res = budget.try_reserve(0, "column values")?;
                let mut col = match &self.data {
                    ColumnValues::I64(v) => Column {
                        data: ColumnValues::I64(map_present_funded(v, valid, &mut res, |x| {
                            x.checked_abs().ok_or_else(|| overflow(DType::I64, "abs"))
                        })?),
                        validity: valid.clone(),
                    },
                    ColumnValues::I32(v) => Column {
                        data: ColumnValues::I32(map_present_funded(v, valid, &mut res, |x| {
                            x.checked_abs().ok_or_else(|| overflow(DType::I32, "abs"))
                        })?),
                        validity: valid.clone(),
                    },
                    ColumnValues::F64(v) => Column::from_f64_buffer(
                        map_present_funded(v, valid, &mut res, |x| Ok(x.abs()))?,
                        valid.clone(),
                    )?,
                    ColumnValues::F32(v) => Column::from_f32_buffer(
                        map_present_funded(v, valid, &mut res, |x| Ok(x.abs()))?,
                        valid.clone(),
                    )?,
                    _ => {
                        return Err(VolasError::DType(format!(
                            "a numeric operation is not supported on a {} column",
                            self.dtype()
                        )));
                    }
                };
                drop(res);
                col.validity.admit_on(budget, "column values")?;
                Ok(col)
            }
            UnaryOp::Neg => {
                let mut res = budget.try_reserve(0, "column values")?;
                let mut col = match &self.data {
                    ColumnValues::F64(v) => Column::from_f64_buffer(
                        map_present_funded(v, valid, &mut res, |x| Ok(-x))?,
                        valid.clone(),
                    )?,
                    ColumnValues::F32(v) => Column::from_f32_buffer(
                        map_present_funded(v, valid, &mut res, |x| Ok(-x))?,
                        valid.clone(),
                    )?,
                    ColumnValues::I64(v) => Column {
                        data: ColumnValues::I64(map_present_funded(v, valid, &mut res, |x| {
                            checked_negation(x.checked_neg())
                        })?),
                        validity: valid.clone(),
                    },
                    ColumnValues::I32(v) => Column {
                        data: ColumnValues::I32(map_present_funded(v, valid, &mut res, |x| {
                            checked_negation(x.checked_neg())
                        })?),
                        validity: valid.clone(),
                    },
                    _ => {
                        return Err(VolasError::DType(format!(
                            "cannot negate a {} column",
                            self.dtype()
                        )));
                    }
                };
                drop(res);
                col.validity.admit_on(budget, "column values")?;
                Ok(col)
            }
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                let mut res = budget.try_reserve(0, "column values")?;
                let mut col = match operand {
                    BitwiseOperand::Bool(v) => {
                        let mut out = try_alloc_exact_vec::<bool>(v.values.len(), &mut res, "column values")?;
                        for (i, &b) in v.values.iter().enumerate() {
                            out.push(v.valid.is_valid_in_bounds(i) && !b);
                        }
                        Column {
                            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                            validity: v.valid.clone(),
                        }
                    }
                    BitwiseOperand::I32(v) => {
                        let mut out = try_alloc_exact_vec::<i32>(v.values.len(), &mut res, "column values")?;
                        for (i, &x) in v.values.iter().enumerate() {
                            out.push(if v.valid.is_valid_in_bounds(i) { !x } else { 0 });
                        }
                        Column {
                            data: ColumnValues::I32(finish_vec_buffer(out, &mut res, "column values")?),
                            validity: v.valid.clone(),
                        }
                    }
                    BitwiseOperand::I64(v) => {
                        let mut out = try_alloc_exact_vec::<i64>(v.values.len(), &mut res, "column values")?;
                        for (i, &x) in v.values.iter().enumerate() {
                            out.push(if v.valid.is_valid_in_bounds(i) { !x } else { 0 });
                        }
                        Column {
                            data: ColumnValues::I64(finish_vec_buffer(out, &mut res, "column values")?),
                            validity: v.valid.clone(),
                        }
                    }
                };
                drop(res);
                col.validity.admit_on(budget, "column values")?;
                Ok(col)
            }
            UnaryOp::Round { decimals } => {
                if matches!(self.data, ColumnValues::Bool(_)) {
                    let mut out = self.clone();
                    out.admit_on(budget, "column values")?;
                    return Ok(out);
                }
                let mut res = budget.try_reserve(0, "column values")?;
                let mut col = match &self.data {
                    ColumnValues::F64(v) => Column::from_f64_buffer(
                        map_present_funded(v, valid, &mut res, |x| {
                            decimal::round(x, decimals).ok_or_else(|| overflow(DType::F64, "round"))
                        })?,
                        valid.clone(),
                    )?,
                    ColumnValues::F32(v) => Column::from_f32_buffer(
                        map_present_funded(v, valid, &mut res, |x| {
                            decimal::round(x, decimals).ok_or_else(|| overflow(DType::F32, "round"))
                        })?,
                        valid.clone(),
                    )?,
                    ColumnValues::I64(v) => Column {
                        data: ColumnValues::I64(map_present_funded(v, valid, &mut res, |x| {
                            decimal::round_i64(x, decimals).ok_or_else(|| overflow(DType::I64, "round"))
                        })?),
                        validity: valid.clone(),
                    },
                    ColumnValues::I32(v) => Column {
                        data: ColumnValues::I32(map_present_funded(v, valid, &mut res, |x| {
                            decimal::round_i64(i64::from(x), decimals)
                                .and_then(|r| i32::try_from(r).ok())
                                .ok_or_else(|| overflow(DType::I32, "round"))
                        })?),
                        validity: valid.clone(),
                    },
                    _ => {
                        return Err(VolasError::DType(format!(
                            "cannot round a {} column",
                            self.dtype()
                        )));
                    }
                };
                drop(res);
                col.validity.admit_on(budget, "column values")?;
                Ok(col)
            }
            UnaryOp::CumSum => self.cumulatively_reduce_funded(Reduction::Sum, Default::default(), budget),
            UnaryOp::CumProd => self.cumulatively_reduce_funded(Reduction::Prod, Default::default(), budget),
            UnaryOp::CumMax => self.cumulatively_reduce_funded(Reduction::Max, Default::default(), budget),
            UnaryOp::CumMin => self.cumulatively_reduce_funded(Reduction::Min, Default::default(), budget),
            UnaryOp::Clip { lower, upper } => self.clip_funded(lower, upper, budget),
            UnaryOp::Diff { n } => self.diff_funded(n as i64, budget),
            UnaryOp::Shift { n } => self.shift_funded(n as i64, budget),
            UnaryOp::FillDir { forward } => self.fill_dir_funded(forward, budget),
            UnaryOp::Rank { method, ascending, pct } => self.rank_funded(method, ascending, pct, budget),
            UnaryOp::NaMask { present } => {
                let mut res = budget.try_reserve(0, "column values")?;
                let mut out = try_alloc_exact_vec::<bool>(self.len(), &mut res, "column values")?;
                for i in 0..self.len() {
                    out.push(self.is_valid_in_bounds(i) == present);
                }
                Ok(Column {
                    data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: Validity::dense(),
                })
            }
        }
    }

    fn fill_dir_funded(&self, forward: bool, budget: &MemoryBudget) -> Result<Column> {
        if !self.has_missing() {
            let mut out = self.clone();
            out.admit_on(budget, "column values")?;
            return Ok(out);
        }
        let len = self.len();
        let mut res = budget.try_reserve(0, "column values")?;
        let mut src = try_alloc_exact_vec::<Option<usize>>(len, &mut res, "fill direction sources")?;
        src.resize(len, None);
        let mut last: Option<usize> = None;
        for k in 0..len {
            let i = if forward { k } else { len - 1 - k };
            if self.is_valid_in_bounds(i) {
                last = Some(i);
            }
            src[i] = last;
        }
        let col = self.optional_gather_funded(&src, &mut res);
        drop_and_shrink_vec(src, &mut res);
        col
    }

    fn rank_funded(
        &self,
        method: RankMethod,
        ascending: bool,
        pct: bool,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let n = self.len();
        let idx_bytes = (n as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
        let out_bytes = (n as u128).saturating_mul(std::mem::size_of::<f64>() as u128);
        let mut res = budget.try_reserve(idx_bytes.saturating_add(out_bytes), "rank values")?;
        res.clear_logical_for_prepaid();
        let mut idx = try_alloc_exact_vec::<usize>(n, &mut res, "rank index")?;
        for i in 0..n {
            if self.is_valid_in_bounds(i) && !self.valid_float_at(i).is_some_and(f64::is_nan) {
                idx.push(i);
            }
        }
        let cnt = idx.len();
        idx.sort_unstable_by(|&a, &b| {
            let order = self.cmp_at(a, b);
            let order = if ascending { order } else { order.reverse() };
            order.then_with(|| a.cmp(&b))
        });
        let mut out = match try_alloc_exact_vec::<f64>(n, &mut res, "rank values") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(idx, &mut res);
                return Err(err);
            }
        };
        out.resize(n, f64::NAN);
        let mut dense_rank = 0.0;
        let mut i = 0;
        while i < cnt {
            let mut j = i + 1;
            while j < cnt && self.cmp_at(idx[j], idx[i]) == Ordering::Equal {
                j += 1;
            }
            dense_rank += 1.0;
            for (k, &pos) in idx[i..j].iter().enumerate() {
                out[pos] = match method {
                    RankMethod::Average => (i + j + 1) as f64 / 2.0,
                    RankMethod::Min => (i + 1) as f64,
                    RankMethod::Max => j as f64,
                    RankMethod::First => (i + k + 1) as f64,
                    RankMethod::Dense => dense_rank,
                };
            }
            i = j;
        }
        if pct && cnt > 0 {
            let denom = if method == RankMethod::Dense { dense_rank } else { cnt as f64 };
            for x in &mut out {
                if !x.is_nan() {
                    *x /= denom;
                }
            }
        }
        if self.dtype().is_float() {
            for (row, rank) in out.iter_mut().enumerate() {
                if let Some(value) = self.valid_float_at(row).filter(|v| v.is_nan()) {
                    *rank = value;
                }
            }
        }
        drop_and_shrink_vec(idx, &mut res);
        res.trim_to_logical();
        let mut col = Column::from_f64_buffer(
            finish_vec_buffer(out, &mut res, "rank values")?,
            self.validity.clone(),
        )?;
        col.validity.admit_on(budget, "rank values")?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn shift_funded(&self, periods: i64, budget: &MemoryBudget) -> Result<Column> {
        let n = isize::try_from(periods).unwrap_or(if periods > 0 { isize::MAX } else { isize::MIN });
        let len = self.len();
        let has_missing = len != 0 && (self.has_missing() || n != 0);
        let mut res = budget.try_reserve(0, "shifted values")?;
        macro_rules! shift_fixed {
            ($v:expr, $ty:ty, $fill:expr) => {{
                let mut out = try_alloc_exact_vec::<$ty>(len, &mut res, "shifted values")?;
                out.resize(len, $fill);
                if n >= 0 {
                    let k = (n as usize).min(len);
                    out[k..].copy_from_slice(&$v[..len - k]);
                } else {
                    let k = n.unsigned_abs().min(len);
                    out[..len - k].copy_from_slice(&$v[k..]);
                }
                finish_vec_buffer(out, &mut res, "shifted values")?
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => ColumnValues::F64(shift_fixed!(v, f64, 0.0)),
            ColumnValues::F32(v) => ColumnValues::F32(shift_fixed!(v, f32, 0.0)),
            ColumnValues::I64(v) => ColumnValues::I64(shift_fixed!(v, i64, 0)),
            ColumnValues::I32(v) => ColumnValues::I32(shift_fixed!(v, i32, 0)),
            ColumnValues::Bool(v) => ColumnValues::Bool(shift_fixed!(v, bool, false)),
            ColumnValues::Datetime(v) => ColumnValues::Datetime(shift_fixed!(v, i64, 0)),
            ColumnValues::Str(v) => {
                // M16(b): reserve offsets floor before scanning string lengths.
                let off_count = len
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                let mut offsets = try_alloc_exact_vec::<i64>(off_count, &mut res, "string offsets")?;
                offsets.push(0);
                let mut payload = 0usize;
                for i in 0..len {
                    if let Some(s) = shift_source(i, n, len).filter(|&s| self.is_valid_in_bounds(s)) {
                        match payload.checked_add(v.get(s).len()) {
                            Some(sum) => payload = sum,
                            None => {
                                drop_and_shrink_vec(offsets, &mut res);
                                return Err(capacity_overflow("shifted values"));
                            }
                        }
                    }
                }
                let mut data = match try_alloc_exact_vec::<u8>(payload, &mut res, "string bytes") {
                    Ok(b) => b,
                    Err(err) => {
                        drop_and_shrink_vec(offsets, &mut res);
                        return Err(err);
                    }
                };
                for i in 0..len {
                    let cell = shift_source(i, n, len)
                        .filter(|&s| self.is_valid_in_bounds(s))
                        .map_or("", |s| v.get(s));
                    data.extend_from_slice(cell.as_bytes());
                    match i64::try_from(data.len()) {
                        Ok(end) => offsets.push(end),
                        Err(_) => {
                            drop_and_shrink_vec(data, &mut res);
                            drop_and_shrink_vec(offsets, &mut res);
                            return Err(capacity_overflow("string offsets"));
                        }
                    }
                }
                ColumnValues::Str(finish_str_vecs(offsets, data, &mut res, "string offsets", "string bytes")?)
            }
        };
        let validity = if !has_missing {
            Validity::dense()
        } else {
            Validity::try_from_flags_funded(
                (0..len).map(|i| shift_source(i, n, len).is_some_and(|s| self.is_valid_in_bounds(s))),
                &mut res,
            )?
        };
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn diff_funded(&self, periods: i64, budget: &MemoryBudget) -> Result<Column> {
        self.require_numeric()?;
        let n = isize::try_from(periods).unwrap_or(if periods > 0 { isize::MAX } else { isize::MIN });
        let rows = self.len();
        let has_missing = if rows == 0 {
            false
        } else if !self.has_missing() {
            n != 0
        } else {
            true
        };
        let present = |row| {
            shift_source(row, n, rows)
                .filter(|&prev| self.is_valid_in_bounds(row) && self.is_valid_in_bounds(prev))
        };
        let mut res = budget.try_reserve(0, "column values")?;
        let data = match &self.data {
            ColumnValues::Bool(values) => {
                let mut out = try_alloc_exact_vec::<bool>(rows, &mut res, "column values")?;
                for row in 0..rows {
                    out.push(present(row).is_some_and(|prev| values[row] ^ values[prev]));
                }
                ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?)
            }
            ColumnValues::F64(values) => {
                let mut out = try_alloc_exact_vec::<f64>(rows, &mut res, "column values")?;
                for row in 0..rows {
                    out.push(present(row).map_or(0.0, |prev| values[row] - values[prev]));
                }
                ColumnValues::F64(finish_vec_buffer(out, &mut res, "column values")?)
            }
            ColumnValues::F32(values) => {
                let mut out = try_alloc_exact_vec::<f32>(rows, &mut res, "column values")?;
                for row in 0..rows {
                    out.push(present(row).map_or(0.0, |prev| values[row] - values[prev]));
                }
                ColumnValues::F32(finish_vec_buffer(out, &mut res, "column values")?)
            }
            ColumnValues::I64(values) => {
                let mut out = try_alloc_exact_vec::<i64>(rows, &mut res, "column values")?;
                for row in 0..rows {
                    let v = match present(row) {
                        None => 0,
                        Some(prev) => match values[row].checked_sub(values[prev]) {
                            Some(d) => d,
                            None => {
                                drop_and_shrink_vec(out, &mut res);
                                return Err(overflow(DType::I64, "`-`"));
                            }
                        },
                    };
                    out.push(v);
                }
                ColumnValues::I64(finish_vec_buffer(out, &mut res, "column values")?)
            }
            ColumnValues::I32(values) => {
                let mut out = try_alloc_exact_vec::<i32>(rows, &mut res, "column values")?;
                for row in 0..rows {
                    let v = match present(row) {
                        None => 0,
                        Some(prev) => match values[row].checked_sub(values[prev]) {
                            Some(d) => d,
                            None => {
                                drop_and_shrink_vec(out, &mut res);
                                return Err(overflow(DType::I32, "`-`"));
                            }
                        },
                    };
                    out.push(v);
                }
                ColumnValues::I32(finish_vec_buffer(out, &mut res, "column values")?)
            }
            _ => unreachable!("checked numeric"),
        };
        let validity = if !has_missing {
            Validity::dense()
        } else {
            Validity::try_from_flags_funded((0..rows).map(|row| present(row).is_some()), &mut res)?
        };
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn mask_na_funded(&self, mask: &Column, budget: &MemoryBudget) -> Result<Column> {
        if mask.len() != self.len() {
            return Err(VolasError::Shape(format!(
                "condition has {} entries but the operands have {}",
                mask.len(),
                self.len()
            )));
        }
        if mask.dtype() != DType::Bool {
            return Err(VolasError::DType("selection requires a Boolean condition".into()));
        }
        let n = self.len();
        let keep = |i: usize| self.is_valid_in_bounds(i) && mask.truth_at(i) == Some(false);
        if (0..n).all(|i| !self.is_valid_in_bounds(i) || mask.truth_at(i) == Some(false)) {
            let mut out = self.clone();
            out.admit_on(budget, "selected column bytes")?;
            return Ok(out);
        }
        let mut res = budget.try_reserve(0, "selected column bytes")?;
        macro_rules! mask_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(n, &mut res, "selected column bytes")?;
                for i in 0..n {
                    out.push(if keep(i) { $v[i] } else { Default::default() });
                }
                ColumnValues::$variant(finish_vec_buffer(out, &mut res, "selected column bytes")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => mask_fixed!(v, f64, F64),
            ColumnValues::F32(v) => mask_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => mask_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => mask_fixed!(v, i64, I64),
            ColumnValues::I32(v) => mask_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => mask_fixed!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let mut payload = 0usize;
                for i in 0..n {
                    if keep(i) {
                        payload = payload
                            .checked_add(v.get(i).len())
                            .ok_or_else(|| capacity_overflow("selected string bytes"))?;
                    }
                }
                let mut builder = FundedStrBuilder::try_with_capacity(n, payload, &mut res)?;
                for i in 0..n {
                    builder.try_push(if keep(i) { v.get(i) } else { "" })?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        let validity = Validity::try_from_flags_funded((0..n).map(keep), &mut res)?;
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn clip_funded(
        &self,
        lower: Option<ClipBound>,
        upper: Option<ClipBound>,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let dtype = self.dtype();
        let lower_clean = lower.filter(|b| !b.is_nan());
        let upper_clean = upper.filter(|b| !b.is_nan());
        let output = ClipBound::output_dtype(dtype, lower_clean, upper_clean)
            .ok_or_else(|| VolasError::DType(format!("cannot clip a {dtype} column")))?;
        ClipBound::validate_interval(lower, upper)?;
        let (lower, upper) = (lower_clean, upper_clean);
        let as_int = |b: ClipBound| b.integer().expect("bounds fit the output dtype");
        let float_bounds = || -> Result<_> {
            Ok((lower.map(ClipBound::float).transpose()?, upper.map(ClipBound::float).transpose()?))
        };
        let validity = &self.validity;
        let mut res = budget.try_reserve(0, "column values")?;
        let mut col = match (&self.data, output) {
            (ColumnValues::Bool(v), DType::Bool) => {
                let force_true = lower.map(as_int) == Some(1);
                let force_false = upper.map(as_int) == Some(0);
                let mut out = try_alloc_exact_vec::<bool>(v.len(), &mut res, "column values")?;
                for i in 0..v.len() {
                    out.push(validity.is_valid_in_bounds(i) && !force_false && (force_true || v[i]));
                }
                Column {
                    data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
                    validity: validity.clone(),
                }
            }
            (ColumnValues::I64(v), DType::I64) => {
                let (lo, hi) = (lower.map(as_int), upper.map(as_int));
                Column {
                    data: ColumnValues::I64(map_present_funded(v, validity, &mut res, |x| {
                        Ok(clip_value(x, lo, hi))
                    })?),
                    validity: validity.clone(),
                }
            }
            (ColumnValues::I32(v), DType::I32) => {
                let (lo, hi) = (lower.map(|b| as_int(b) as i32), upper.map(|b| as_int(b) as i32));
                Column {
                    data: ColumnValues::I32(map_present_funded(v, validity, &mut res, |x| {
                        Ok(clip_value(x, lo, hi))
                    })?),
                    validity: validity.clone(),
                }
            }
            (ColumnValues::F32(v), DType::F32) => {
                let (lo, hi) = float_bounds()?;
                let (lo, hi) = (lo.map(|b| b as f32), hi.map(|b| b as f32));
                Column::from_f32_buffer(
                    map_present_funded(v, validity, &mut res, |x| Ok(clip_value(x, lo, hi)))?,
                    validity.clone(),
                )?
            }
            (ColumnValues::F64(v), _) => {
                let (lo, hi) = float_bounds()?;
                Column::from_f64_buffer(
                    map_present_funded(v, validity, &mut res, |x| Ok(clip_value(x, lo, hi)))?,
                    validity.clone(),
                )?
            }
            _ => {
                let (lo, hi) = float_bounds()?;
                self.check_f64_domain("clip")?;
                let mut out = try_alloc_exact_vec::<f64>(self.len(), &mut res, "column values")?;
                for row in 0..self.len() {
                    out.push(if self.is_valid_in_bounds(row) {
                        clip_value(self.get_f64(row), lo, hi)
                    } else {
                        0.0
                    });
                }
                Column::from_f64_buffer(
                    finish_vec_buffer(out, &mut res, "column values")?,
                    validity.clone(),
                )?
            }
        };
        drop(res);
        col.validity.admit_on(budget, "column values")?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn isnan_funded(&self, budget: &MemoryBudget) -> Result<Column> {
        let mut res = budget.try_reserve(0, "column values")?;
        let mut out = try_alloc_exact_vec::<bool>(self.len(), &mut res, "column values")?;
        for row in 0..self.len() {
            out.push(self.valid_float_at(row).is_some_and(f64::is_nan));
        }
        Ok(Column {
            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
            validity: Validity::dense(),
        })
    }

    #[doc(hidden)]
    pub fn isfinite_funded(&self, budget: &MemoryBudget) -> Result<Column> {
        let mut res = budget.try_reserve(0, "column values")?;
        let mut out = try_alloc_exact_vec::<bool>(self.len(), &mut res, "column values")?;
        for row in 0..self.len() {
            out.push(self.is_valid_in_bounds(row) && self.valid_float_at(row).is_none_or(f64::is_finite));
        }
        Ok(Column {
            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "column values")?),
            validity: Validity::dense(),
        })
    }

    #[doc(hidden)]
    pub fn true_positions_funded(&self, res: &mut MemoryReservation) -> Result<Vec<usize>> {
        if self.dtype() != DType::Bool {
            return Err(VolasError::DType("filter requires a Boolean column".into()));
        }
        let count = (0..self.len()).filter(|&row| self.truth_at(row) == Some(true)).count();
        let mut out = try_alloc_exact_vec::<usize>(count, res, "true positions")?;
        for row in 0..self.len() {
            if self.truth_at(row) == Some(true) {
                out.push(row);
            }
        }
        Ok(out)
    }
}
