//! AR7 quantized-reservation reduction, cumulative reduction, selection
//! aggregation, and grouped [`FoldPlan`] execution kernels.

use volas_numeric::{exact::SliceSum, moments, product::ScaledProduct};

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec,
    FundedStrBuilder, FundedValidityBuilder, MemoryBudget, MemoryReservation,
};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::strbuf::StrBuffer;
use crate::validity::Validity;
use crate::{CmpOp, Reduction, ReductionOptions, Scalar};

use super::fold::{add_valid_count, numeric_result, numeric_value, ColumnFold, CombineOp, FoldValue};
use super::funded::{drop_and_shrink_vec, finish_str_vecs, finish_vec_buffer};
use super::groups::FoldPlan;
use super::kernels::compare_numeric;
use super::reduce::{
    accumulate_integer_term, as_f64, check_operation, classify, classify_row, eval_moment_funded,
    eval_order_stat_in_place, finish_integer_reduction, result_dtype, sum_workspace,
    FoldAccumulator, Participation, Row,
};
use super::{Column, ColumnValues};

impl Column {
    #[doc(hidden)]
    pub fn reduce_funded(
        &self,
        reduction: Reduction,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Scalar> {
        self.require_numeric()?;
        if matches!(reduction, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        check_operation(reduction)?;
        let dtype = result_dtype(self.dtype(), reduction);
        let policy = options.nan_policy;
        if let ColumnValues::F64(buf) = &self.data {
            if !self.has_missing() {
                let slice = buf.as_slice();
                let fact = buf.input_fact();
                let (has_nan, has_inf) = if fact != crate::missing::InputFact::NonFinite {
                    (false, false)
                } else {
                    let nan = buf.has_nan();
                    (nan, !nan)
                };
                if !(has_nan && policy == crate::missing::NanPolicy::Omit) {
                    let participation = Participation {
                        count: slice.len(),
                        na: false,
                        nan: has_nan,
                        infinity: has_inf,
                    };
                    if let Some(result) = participation.special(DType::F64, reduction, options)? {
                        return Ok(result);
                    }
                    if participation.undefined_moment(reduction) {
                        return Ok(Scalar::F64(f64::NAN));
                    }
                    return match reduction {
                        Reduction::Sum => {
                            let _acc = budget.try_reserve(
                                sum_workspace(DType::F64, reduction),
                                "exact reduction accumulator",
                            )?;
                            let mut sum = SliceSum::default();
                            for &x in slice {
                                sum.add(x);
                            }
                            Ok(Scalar::F64(sum.total()))
                        }
                        Reduction::Prod => {
                            let mut product = ScaledProduct::default();
                            for &x in slice {
                                product.multiply(x);
                            }
                            Ok(Scalar::F64(product.total()))
                        }
                        Reduction::Min => {
                            let mut best = slice[0];
                            for &x in &slice[1..] {
                                if x < best {
                                    best = x;
                                }
                            }
                            Ok(Scalar::F64(best))
                        }
                        Reduction::Max => {
                            let mut best = slice[0];
                            for &x in &slice[1..] {
                                if x > best {
                                    best = x;
                                }
                            }
                            Ok(Scalar::F64(best))
                        }
                        Reduction::Median | Reduction::Quantile { .. } => {
                            let mut res = budget.try_reserve(0, "reduction values")?;
                            let mut values = try_alloc_exact_vec::<f64>(
                                slice.len(),
                                &mut res,
                                "reduction values",
                            )?;
                            values.extend_from_slice(slice);
                            let stat = eval_order_stat_in_place(reduction, &mut values);
                            drop_and_shrink_vec(values, &mut res);
                            Ok(Scalar::F64(stat))
                        }
                        _ => {
                            let stat = eval_moment_funded(reduction, slice, budget)?
                                .expect("moment reduction");
                            Ok(Scalar::F64(stat))
                        }
                    };
                }
            }
        }
        let mut participation = Participation::default();
        for row in 0..self.len() {
            participation.add(classify_row(self, None, row, policy));
        }
        if let Some(result) = participation.special(dtype, reduction, options)? {
            if matches!(result, Scalar::NA(_))
                && dtype == DType::F64
                && !matches!(reduction, Reduction::Min | Reduction::Max)
            {
                for row in 0..self.len() {
                    let value = self.numeric_scalar_at(row)?;
                    if matches!(value, Scalar::I64(_)) {
                        as_f64(value)?;
                    }
                }
            }
            return Ok(result);
        }
        if participation.undefined_moment(reduction) {
            return Ok(if dtype == DType::F32 {
                Scalar::F32(f32::NAN)
            } else {
                Scalar::F64(f64::NAN)
            });
        }
        match reduction {
            Reduction::Sum if dtype.is_float() => {
                let _acc = budget.try_reserve(
                    sum_workspace(self.dtype(), reduction),
                    "exact reduction accumulator",
                )?;
                let mut sum = SliceSum::default();
                for row in 0..self.len() {
                    let v = self.numeric_scalar_at(row)?;
                    if matches!(classify(v, policy), Row::Value | Row::Infinite) {
                        sum.add(as_f64(v)?);
                    }
                }
                Ok(if dtype == DType::F32 {
                    Scalar::F32(sum.total_f32())
                } else {
                    Scalar::F64(sum.total())
                })
            }
            Reduction::Prod if dtype.is_float() => {
                let mut product = ScaledProduct::default();
                for row in 0..self.len() {
                    let v = self.numeric_scalar_at(row)?;
                    if matches!(classify(v, policy), Row::Value | Row::Infinite) {
                        product.multiply(as_f64(v)?);
                    }
                }
                Ok(if dtype == DType::F32 {
                    Scalar::F32(product.total_f32())
                } else {
                    Scalar::F64(product.total())
                })
            }
            Reduction::Sum | Reduction::Prod => {
                let mut acc: Option<i128> = Some(if reduction == Reduction::Sum { 0 } else { 1 });
                let mut zero = false;
                for row in 0..self.len() {
                    let v = self.numeric_scalar_at(row)?;
                    if matches!(classify(v, policy), Row::Value | Row::Infinite) {
                        accumulate_integer_term(reduction, v, &mut acc, &mut zero);
                    }
                }
                finish_integer_reduction(reduction, dtype, acc, zero)
            }
            Reduction::Min | Reduction::Max => {
                let op = if reduction == Reduction::Max { CmpOp::Gt } else { CmpOp::Lt };
                let mut best: Option<Scalar> = None;
                for row in 0..self.len() {
                    let v = self.numeric_scalar_at(row)?;
                    if matches!(classify(v, policy), Row::Value | Row::Infinite)
                        && best.is_none_or(|cur| compare_numeric(v, cur, op) == Ok(Some(true)))
                    {
                        best = Some(v);
                    }
                }
                Ok(best.unwrap_or(Scalar::NA(dtype)))
            }
            _ => {
                let count = participation.count;
                let mut res = budget.try_reserve(0, "reduction values")?;
                let mut values = try_alloc_exact_vec::<f64>(count, &mut res, "reduction values")?;
                for row in 0..self.len() {
                    let v = self.numeric_scalar_at(row)?;
                    if matches!(classify(v, policy), Row::Value | Row::Infinite) {
                        match as_f64(v) {
                            Ok(x) => values.push(x),
                            Err(err) => {
                                drop_and_shrink_vec(values, &mut res);
                                return Err(err);
                            }
                        }
                    }
                }
                let stat_res: Result<f64> = match eval_moment_funded(reduction, &values, budget) {
                    Ok(Some(stat)) => Ok(stat),
                    Ok(None) => Ok(eval_order_stat_in_place(reduction, &mut values)),
                    Err(err) => Err(err),
                };
                drop_and_shrink_vec(values, &mut res);
                let stat = stat_res?;
                Ok(if dtype == DType::F32 {
                    Scalar::F32(stat as f32)
                } else {
                    Scalar::F64(stat)
                })
            }
        }
    }

    #[doc(hidden)]
    pub fn paired_reduce_funded(
        &self,
        other: &Column,
        operation: Reduction,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Scalar> {
        self.require_numeric()?;
        other.require_numeric()?;
        if !matches!(operation, Reduction::Corr | Reduction::Cov { .. }) {
            return Err(VolasError::Shape("incorrect number of reduction operands".into()));
        }
        if self.len() != other.len() {
            return Err(VolasError::Shape(format!(
                "operands have unequal lengths: {} vs {}",
                self.len(),
                other.len()
            )));
        }
        let classify = |row: usize| {
            crate::missing::joint_cell_fact([
                self.cell_fact_in_bounds(row),
                other.cell_fact_in_bounds(row),
            ])
        };
        let is_val = |f: crate::missing::JointCellFact| {
            matches!(
                f,
                crate::missing::JointCellFact::Finite
                    | crate::missing::JointCellFact::PositiveInfinity
                    | crate::missing::JointCellFact::NegativeInfinity
                    | crate::missing::JointCellFact::MixedInfinity
            )
        };
        let (mut count, mut has_na, mut has_nan, mut has_inf) = (0usize, false, false, false);
        for row in 0..self.len() {
            match classify(row) {
                crate::missing::JointCellFact::Na => has_na = true,
                crate::missing::JointCellFact::Nan
                    if options.nan_policy == crate::missing::NanPolicy::Omit => {}
                crate::missing::JointCellFact::Nan => {
                    has_nan = true;
                    count += 1;
                }
                crate::missing::JointCellFact::Finite => count += 1,
                _ => {
                    has_inf = true;
                    count += 1;
                }
            }
        }
        if let Some(special) = super::reduce::reduction_special(
            DType::F64,
            count,
            has_na,
            has_nan,
            options,
            operation.minimum_observations(),
        )? {
            if matches!(special, Scalar::NA(_))
                && (self.dtype() == DType::I64 || other.dtype() == DType::I64)
            {
                for row in 0..self.len() {
                    if is_val(classify(row)) {
                        as_f64(self.numeric_scalar_at(row)?)?;
                        as_f64(other.numeric_scalar_at(row)?)?;
                    }
                }
            }
            return Ok(special);
        }
        let mut scratch = budget.try_reserve(0, "paired reduction values")?;
        let mut l_vals =
            try_alloc_exact_vec::<f64>(count, &mut scratch, "paired reduction values")?;
        let mut r_vals =
            try_alloc_exact_vec::<f64>(count, &mut scratch, "paired reduction values")?;
        for row in 0..self.len() {
            if is_val(classify(row)) {
                l_vals.push(as_f64(self.numeric_scalar_at(row)?)?);
                r_vals.push(as_f64(other.numeric_scalar_at(row)?)?);
            }
        }
        let spill = budget.try_spill_budget("paired reduction spill")?;
        let spill_err = |_| budget.spill_refusal_error("paired reduction spill");
        let value = if has_inf {
            f64::NAN
        } else {
            match operation {
                Reduction::Corr => moments::try_corr(&l_vals, &r_vals, &spill).map_err(spill_err)?,
                Reduction::Cov { ddof } => {
                    moments::try_cov(&l_vals, &r_vals, ddof, &spill).map_err(spill_err)?
                }
                _ => unreachable!("paired_reduce only supports Corr and Cov"),
            }
        };
        drop(spill);
        drop(l_vals);
        drop(r_vals);
        drop(scratch);
        Ok(Scalar::F64(value))
    }

    /// Compute Pearson correlation between two equal-length numeric columns on `budget`.
    #[doc(hidden)]
    pub fn corr_funded(
        &self,
        other: &Column,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Scalar> {
        self.paired_reduce_funded(other, Reduction::Corr, options, budget)
    }

    /// Compute covariance between two equal-length numeric columns with `ddof` on `budget`.
    #[doc(hidden)]
    pub fn cov_funded(
        &self,
        other: &Column,
        ddof: usize,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Scalar> {
        self.paired_reduce_funded(other, Reduction::Cov { ddof }, options, budget)
    }

    #[doc(hidden)]
    pub fn reduce_extreme_funded(
        &self,
        max: bool,
        options: ReductionOptions,
        _budget: &MemoryBudget,
    ) -> Result<Option<usize>> {
        self.arg_extreme_with_options(max, options)
    }

    #[doc(hidden)]
    pub fn cumulatively_reduce_funded(
        &self,
        reduction: Reduction,
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        const ROLE: &str = "cumulative reduction values";
        let rows = self.len();
        if matches!(self.dtype(), DType::Utf8 | DType::Datetime)
            && matches!(reduction, Reduction::Min | Reduction::Max)
        {
            let mut res = budget.try_reserve(0, ROLE)?;
            let positions = self.cumulative_extreme_positions(reduction == Reduction::Max, options);
            match &self.data {
                ColumnValues::Datetime(v) => {
                    let mut out = try_alloc_exact_vec::<i64>(rows, &mut res, ROLE)?;
                    let mut vb = FundedValidityBuilder::new(rows, &mut res);
                    for pos in positions {
                        out.push(pos.map_or(0, |i| v[i]));
                        if let Err(err) = vb.push(pos.is_some()) {
                            drop(vb);
                            drop_and_shrink_vec(out, &mut res);
                            return Err(err);
                        }
                    }
                    let validity = match vb.finish() {
                        Ok(v) => v,
                        Err(err) => {
                            drop_and_shrink_vec(out, &mut res);
                            return Err(err);
                        }
                    };
                    return Column::from_datetime_buffer(
                        finish_vec_buffer(out, &mut res, ROLE)?,
                        validity,
                    );
                }
                ColumnValues::Str(v) => {
                    // M16(b): reserve offsets floor before scanning values.
                    let off_count = rows
                        .checked_add(1)
                        .ok_or_else(|| capacity_overflow("string offsets"))?;
                    let mut offsets =
                        try_alloc_exact_vec::<i64>(off_count, &mut res, "string offsets")?;
                    offsets.push(0);
                    let mut payload = 0usize;
                    for i in positions.clone().flatten() {
                        match payload.checked_add(v.get(i).len()) {
                            Some(sum) => payload = sum,
                            None => {
                                drop_and_shrink_vec(offsets, &mut res);
                                return Err(capacity_overflow(ROLE));
                            }
                        }
                    }
                    let mut data = match try_alloc_exact_vec::<u8>(payload, &mut res, "string bytes")
                    {
                        Ok(b) => b,
                        Err(err) => {
                            drop_and_shrink_vec(offsets, &mut res);
                            return Err(err);
                        }
                    };
                    let mut vb = FundedValidityBuilder::new(rows, &mut res);
                    for pos in positions {
                        if let Some(i) = pos {
                            data.extend_from_slice(v.get(i).as_bytes());
                        }
                        match i64::try_from(data.len()) {
                            Ok(end) => offsets.push(end),
                            Err(_) => {
                                drop(vb);
                                drop_and_shrink_vec(data, &mut res);
                                drop_and_shrink_vec(offsets, &mut res);
                                return Err(capacity_overflow("string offsets"));
                            }
                        }
                        if let Err(err) = vb.push(pos.is_some()) {
                            drop(vb);
                            drop_and_shrink_vec(data, &mut res);
                            drop_and_shrink_vec(offsets, &mut res);
                            return Err(err);
                        }
                    }
                    let validity = match vb.finish() {
                        Ok(val) => val,
                        Err(err) => {
                            drop_and_shrink_vec(data, &mut res);
                            drop_and_shrink_vec(offsets, &mut res);
                            return Err(err);
                        }
                    };
                    let strbuf =
                        finish_str_vecs(offsets, data, &mut res, "string offsets", "string bytes")?;
                    return Column::from_str_buffer(strbuf, validity);
                }
                _ => unreachable!(),
            }
        }
        self.require_numeric()?;
        if !matches!(
            reduction,
            Reduction::Sum | Reduction::Prod | Reduction::Min | Reduction::Max
        ) {
            return Err(VolasError::Value("operation has no cumulative reduction".into()));
        }
        let dtype = match (self.dtype(), reduction) {
            (DType::Bool, Reduction::Sum | Reduction::Prod) => DType::I64,
            (dtype, _) => dtype,
        };
        let mut res = budget.try_reserve(0, ROLE)?;
        if rows == 0 {
            return Column::na_of_funded(dtype, 0, &mut res);
        }
        let mut sum = SliceSum::default();
        let mut fold = FoldAccumulator::temporary(self.dtype(), reduction, options, &mut sum)?;
        fold.dtype = dtype;
        macro_rules! build_cum {
            ($ty:ty, $variant:ident, $col_variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(rows, &mut res, ROLE)?;
                let mut vb = FundedValidityBuilder::new(rows, &mut res);
                for row in 0..rows {
                    let value = self.numeric_scalar_at(row)?;
                    let class = classify(value, options.nan_policy);
                    if let Err(err) = fold.push_funded(value, budget) {
                        drop(vb);
                        drop_and_shrink_vec(out, &mut res);
                        return Err(err);
                    }
                    let result = if matches!(class, Row::NA | Row::Omitted) {
                        Scalar::NA(dtype)
                    } else {
                        match fold.finish_funded(budget) {
                            Ok(r) => r,
                            Err(err) => {
                                drop(vb);
                                drop_and_shrink_vec(out, &mut res);
                                return Err(err);
                            }
                        }
                    };
                    let (cell, valid) = match result {
                        Scalar::$variant(v) => (v, true),
                        Scalar::NA(_) => (<$ty>::default(), false),
                        _ => unreachable!("cumulative result dtype"),
                    };
                    out.push(cell);
                    if let Err(err) = vb.push(valid) {
                        drop(vb);
                        drop_and_shrink_vec(out, &mut res);
                        return Err(err);
                    }
                }
                let validity = match vb.finish() {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(out, &mut res);
                        return Err(err);
                    }
                };
                Column {
                    data: ColumnValues::$col_variant(finish_vec_buffer(out, &mut res, ROLE)?),
                    validity,
                }
            }};
        }
        Ok(match dtype {
            DType::F32 => build_cum!(f32, F32, F32),
            DType::F64 => build_cum!(f64, F64, F64),
            DType::I32 => build_cum!(i32, I32, I32),
            DType::I64 => build_cum!(i64, I64, I64),
            DType::Bool => build_cum!(bool, Bool, Bool),
            _ => unreachable!("numeric input checked above"),
        })
    }

    #[doc(hidden)]
    pub fn reduce_selection_funded(
        &self,
        op: CombineOp,
        kept: &[usize],
        options: ReductionOptions,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let dtype = self.dtype();
        if !op.supports(dtype) {
            return Err(op.unsupported(dtype));
        }
        crate::bounds::check_positions(kept.iter().copied(), self.len(), "aggregation row")?;
        let mut sum = SliceSum::default();
        let value = reduce_rows_funded(self, op, kept, options, &mut sum, budget)?;
        let out_dtype = op.result_dtype(dtype);
        let mut res = budget.try_reserve(0, "fold output")?;
        materialize_fold_value_funded(value, out_dtype, &mut res)
    }
}

impl FoldPlan<'_, '_> {
    /// Execute this grouped fold funded on [`MemoryBudget`].
    #[doc(hidden)]
    pub fn execute_funded(&self, budget: &MemoryBudget) -> Result<Column> {
        let mut res = budget.try_reserve(0, "fold output")?;
        self.execute_funded_in(&mut res, budget)
    }

    /// Execute this grouped fold carving output holds from an operator [`MemoryReservation`],
    /// avoiding per-column quantum amplification when folding multi-column frames.
    #[doc(hidden)]
    pub fn execute_funded_in(
        &self,
        res: &mut MemoryReservation,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let dtype = self.source.dtype();
        let out_dtype = self.op.result_dtype(dtype);
        let len = self.groups.len();
        let numeric_op = self.op.numeric_reduction().filter(|_| dtype.is_numeric());
        let acc_bytes = if len > 0 {
            if let Some(operation) = numeric_op {
                let bytes = sum_workspace(dtype, operation);
                if bytes > 0 {
                    res.try_grow(bytes, "exact reduction accumulator")?;
                }
                bytes
            } else {
                0
            }
        } else {
            0
        };
        let acc_shrink = acc_bytes.min(u64::MAX as u128) as u64;
        let result = self.execute_funded_body(out_dtype, len, res, budget);
        if acc_shrink > 0 {
            res.shrink(acc_shrink);
        }
        result
    }

    fn execute_funded_body(
        &self,
        out_dtype: DType,
        len: usize,
        res: &mut MemoryReservation,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let mut sum = SliceSum::default();
        let mut groups = self.groups.selections();
        macro_rules! write_fixed {
            ($ty:ty, $pattern:pat => $val:expr, $variant:ident) => {{
                let mut values =
                    try_alloc_exact_vec::<$ty>(self.capacity.rows, res, "column values")?;
                let mut vb = FundedValidityBuilder::new(len, res);
                for _ in 0..len {
                    let rows = groups.next().expect("exact group count");
                    let cell = match reduce_rows_funded(
                        self.source,
                        self.op,
                        rows,
                        self.options,
                        &mut sum,
                        budget,
                    ) {
                        Ok(c) => c,
                        Err(err) => {
                            drop(vb);
                            drop_and_shrink_vec(values, res);
                            return Err(err);
                        }
                    };
                    let (v, valid) = match cell {
                        $pattern => ($val, true),
                        FoldValue::Missing => (<$ty>::default(), false),
                        _ => unreachable!("fold result has planned dtype"),
                    };
                    values.push(v);
                    if let Err(err) = vb.push(valid) {
                        drop(vb);
                        drop_and_shrink_vec(values, res);
                        return Err(err);
                    }
                }
                let validity = match vb.finish() {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(values, res);
                        return Err(err);
                    }
                };
                Column {
                    data: ColumnValues::$variant(finish_vec_buffer(
                        values,
                        res,
                        "column values",
                    )?),
                    validity,
                }
            }};
        }
        Ok(match out_dtype {
            DType::F64 => write_fixed!(f64, FoldValue::Number(Scalar::F64(v)) => v, F64),
            DType::F32 => write_fixed!(f32, FoldValue::Number(Scalar::F32(v)) => v, F32),
            DType::I64 => write_fixed!(i64, FoldValue::Number(Scalar::I64(v)) => v, I64),
            DType::I32 => write_fixed!(i32, FoldValue::Number(Scalar::I32(v)) => v, I32),
            DType::Bool => write_fixed!(bool, FoldValue::Number(Scalar::Bool(v)) => v, Bool),
            DType::Datetime => write_fixed!(i64, FoldValue::Datetime(v) => v, Datetime),
            DType::Utf8 => {
                let total_rows = self
                    .capacity
                    .rows
                    .checked_add(self.capacity.spare_rows)
                    .and_then(|n| n.checked_add(1))
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                let total_bytes = self
                    .capacity
                    .payload_bytes
                    .checked_add(self.capacity.spare_bytes)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| capacity_overflow("string bytes"))?;
                let mut offsets =
                    try_alloc_exact_vec::<i64>(total_rows, res, "string offsets")?;
                offsets.push(0);
                let mut data = match try_alloc_exact_vec::<u8>(total_bytes, res, "string bytes")
                {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                };
                // Use a sibling reservation on the same budget so `vb` does not alias `&mut res`
                // while `data` / `offsets` grow dynamically.
                let mut val_res = match budget.try_reserve(0, "validity words") {
                    Ok(r) => r,
                    Err(err) => {
                        drop_and_shrink_vec(data, res);
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                };
                let mut vb = FundedValidityBuilder::new(len, &mut val_res);
                for _ in 0..len {
                    let rows = groups.next().expect("exact group count");
                    let value = match reduce_rows_funded(
                        self.source,
                        self.op,
                        rows,
                        self.options,
                        &mut sum,
                        budget,
                    ) {
                        Ok(v) => v,
                        Err(err) => {
                            drop(vb);
                            drop_and_shrink_vec(data, res);
                            drop_and_shrink_vec(offsets, res);
                            return Err(err);
                        }
                    };
                    let text = match value {
                        FoldValue::Text(t) => t,
                        FoldValue::Missing => "",
                        _ => unreachable!("string fold result has planned dtype"),
                    };
                    if let Err(err) =
                        try_extend_exact_vec(&mut data, text.as_bytes(), res, "string bytes")
                    {
                        drop(vb);
                        drop_and_shrink_vec(data, res);
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                    let off = match i64::try_from(data.len()) {
                        Ok(o) => o,
                        Err(_) => {
                            drop(vb);
                            drop_and_shrink_vec(data, res);
                            drop_and_shrink_vec(offsets, res);
                            return Err(capacity_overflow("string offsets"));
                        }
                    };
                    if let Err(err) = try_push_exact_vec(&mut offsets, off, res, "string offsets")
                    {
                        drop(vb);
                        drop_and_shrink_vec(data, res);
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                    if let Err(err) = vb.push(value.is_valid()) {
                        drop(vb);
                        drop_and_shrink_vec(data, res);
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                }
                let validity = match vb.finish() {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(data, res);
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                };
                let strbuf =
                    finish_str_vecs(offsets, data, res, "string offsets", "string bytes")?;
                Column { data: ColumnValues::Str(strbuf), validity }
            }
        })
    }
}

fn reduce_rows_funded<'a>(
    source: &'a Column,
    op: CombineOp,
    rows: &[usize],
    options: ReductionOptions,
    sum: &mut SliceSum,
    budget: &MemoryBudget,
) -> Result<FoldValue<'a>> {
    if op == CombineOp::Count {
        let count = rows.iter().filter(|&&r| source.is_valid_in_bounds(r)).count();
        return add_valid_count(0, count).map(|c| FoldValue::Number(Scalar::I64(c)));
    }
    let dtype = source.dtype();
    if let Some(operation) = op.numeric_reduction().filter(|_| dtype.is_numeric()) {
        *sum = SliceSum::default();
        let mut fold = FoldAccumulator::temporary(dtype, operation, options, sum)?;
        for &row in rows {
            fold.push_funded(numeric_value(dtype, source.fold_value_at(row)), budget)?;
        }
        return numeric_result(dtype, fold.finish_funded(budget)?);
    }
    let mut fold = ColumnFold::<&'a str>::new_funded(dtype, op, options, budget)?;
    for &row in rows {
        fold.push_funded(source.fold_value_at(row), budget, |text, _| Ok(text))?;
    }
    fold.finish_funded(budget)
}

fn materialize_fold_value_funded(
    value: FoldValue<'_>,
    dtype: DType,
    res: &mut MemoryReservation,
) -> Result<Column> {
    let validity = if value.is_valid() {
        Validity::dense()
    } else {
        Validity::missing_prefix(1, 1)
    };
    macro_rules! one {
        ($ty:ty, $val:expr, $variant:ident) => {{
            let mut out = try_alloc_exact_vec::<$ty>(1, res, "fold output")?;
            out.push($val);
            Column {
                data: ColumnValues::$variant(finish_vec_buffer(out, res, "fold output")?),
                validity,
            }
        }};
    }
    Ok(match (dtype, value) {
        (DType::F64, FoldValue::Number(Scalar::F64(v))) => one!(f64, v, F64),
        (DType::F64, FoldValue::Missing) => one!(f64, 0.0, F64),
        (DType::F32, FoldValue::Number(Scalar::F32(v))) => one!(f32, v, F32),
        (DType::F32, FoldValue::Missing) => one!(f32, 0.0, F32),
        (DType::I64, FoldValue::Number(Scalar::I64(v))) => one!(i64, v, I64),
        (DType::I64, FoldValue::Missing) => one!(i64, 0, I64),
        (DType::I32, FoldValue::Number(Scalar::I32(v))) => one!(i32, v, I32),
        (DType::I32, FoldValue::Missing) => one!(i32, 0, I32),
        (DType::Bool, FoldValue::Number(Scalar::Bool(v))) => one!(bool, v, Bool),
        (DType::Bool, FoldValue::Missing) => one!(bool, false, Bool),
        (DType::Datetime, FoldValue::Datetime(v)) => one!(i64, v, Datetime),
        (DType::Datetime, FoldValue::Missing) => one!(i64, 0, Datetime),
        (DType::Utf8, FoldValue::Text(t)) => {
            let mut b = FundedStrBuilder::try_with_capacity(1, t.len(), res)?;
            b.try_push(t)?;
            Column { data: ColumnValues::Str(b.finish()?), validity }
        }
        (DType::Utf8, FoldValue::Missing) => Column {
            data: ColumnValues::Str(StrBuffer::try_empty_cells_funded(1, res)?),
            validity,
        },
        _ => unreachable!("fold value matches output dtype"),
    })
}
