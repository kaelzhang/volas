//! The admitted entry points of the row-sized `Column` operations.

use super::*;
use super::ops::{arithmetic_dtype, ArithmeticMode, BitwisePair};
use crate::materialization::MemoryBudget;
use crate::ops::RankMethod;

/// The right operand of an element-wise binary operation.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    /// An equal-length column, paired row by row.
    Column(&'a Column),
    /// One cell (a one-row column) applied to every row without repeating it;
    /// `reflected` puts the cell on the left (`2 - s`).
    Cell { cell: &'a Column, reflected: bool },
}

impl<'a> From<&'a Column> for Operand<'a> {
    fn from(column: &'a Column) -> Self {
        Operand::Column(column)
    }
}

impl Operand<'_> {
    /// Check the operand against a left column of `rows` rows.
    fn require_rows(self, rows: usize) -> Result<()> {
        match self {
            Operand::Column(column) => {
                if column.len() == rows {
                    Ok(())
                } else {
                    Err(VolasError::Shape(format!("operands have unequal lengths: {rows} vs {}", column.len())))
                }
            }
            Operand::Cell { cell, .. } if cell.len() == 1 => Ok(()),
            Operand::Cell { cell, .. } => {
                Err(VolasError::Shape(format!("a cell operand has one row, not {}", cell.len())))
            }
        }
    }
}

impl Column {
    /// Run a checked single-column operation, accounting for storage the output may
    /// share with the right operand as well as with this column.
    fn admitted_beside(
        &self,
        operand: Option<&Column>,
        preflight: Option<(usize, u128, &'static str)>,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        if let Some((count, bytes, role)) = preflight {
            if bytes > 0 {
                drop(scope.workspace(role).reserve(count, bytes)?);
            }
        }
        let out = kernel(self)?;
        if !scope.is_ephemeral() {
            out.admit_new_storage_in(self, operand, &mut scope)?;
        }
        scope.commit();
        Ok(out)
    }

    pub(super) fn admitted(
        &self,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        self.admitted_beside(None, None, budget, kernel)
    }

    fn admitted_with_preflight(
        &self,
        preflight: Option<(usize, u128, &'static str)>,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        self.admitted_beside(None, preflight, budget, kernel)
    }

    fn unary_preflight(&self, op: UnaryOp) -> Result<Option<(usize, u128, &'static str)>> {
        let rows = self.len();
        let dtype = self.dtype();
        match op {
            UnaryOp::Abs => {
                if dtype == DType::Bool {
                    return Ok(None);
                }
                self.require_numeric()?;
                let peak = selection::admitted_peak_bytes(dtype, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Neg => {
                if !matches!(dtype, DType::F64 | DType::F32 | DType::I64 | DType::I32) {
                    return Err(VolasError::DType(format!("cannot negate a {dtype} column")));
                }
                let peak = selection::admitted_peak_bytes(dtype, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Not => {
                let peak = selection::admitted_peak_bytes(dtype, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Round { decimals } => {
                self.require_numeric()?;
                if dtype == DType::Bool
                    || (decimals >= 0 && matches!(dtype, DType::I32 | DType::I64))
                {
                    return Ok(None);
                }
                let peak = selection::admitted_peak_bytes(dtype, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Clip { lower, upper } => {
                let lower_clean = lower.filter(|b| !b.is_nan());
                let upper_clean = upper.filter(|b| !b.is_nan());
                let out_dtype = ClipBound::output_dtype(dtype, lower_clean, upper_clean)
                    .ok_or_else(|| VolasError::DType(format!("cannot clip a {dtype} column")))?;
                ClipBound::validate_interval(lower, upper)?;
                let peak = selection::admitted_peak_bytes(out_dtype, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Diff { n } => {
                self.require_numeric()?;
                let (missing, all_missing) = if rows == 0 {
                    (false, false)
                } else if !self.has_missing() {
                    (n != 0, n.unsigned_abs() >= rows)
                } else if n.unsigned_abs() >= rows || self.null_count() == rows {
                    (true, true)
                } else {
                    (true, false)
                };
                let out_peak = selection::admitted_peak_bytes(dtype, rows, missing, all_missing, 0);
                // Integer diff builds a shifted column first, then subtracts.
                let extra = if matches!(dtype, DType::I32 | DType::I64) {
                    selection::admitted_peak_bytes(
                        dtype,
                        rows,
                        n != 0 || self.has_missing(),
                        n.unsigned_abs() >= rows || self.null_count() == rows,
                        0,
                    )
                } else {
                    0
                };
                let peak = out_peak.saturating_add(extra);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Shift { n } => {
                if rows == 0 {
                    return Ok(None);
                }
                let (missing, all_missing, payload) = match &self.data {
                    ColumnValues::Str(v) => {
                        let mut missing = false;
                        let mut present = false;
                        let mut payload = 0u128;
                        for row in 0..rows {
                            if let Some(src) = super::shift_source(row, n, rows).filter(|&s| self.is_valid_in_bounds(s)) {
                                present = true;
                                payload += v.get(src).len() as u128;
                            } else {
                                missing = true;
                            }
                        }
                        (missing, missing && !present, payload)
                    }
                    _ if !self.has_missing() => (n != 0, n.unsigned_abs() >= rows, 0),
                    _ if n.unsigned_abs() >= rows || self.null_count() == rows => (true, true, 0),
                    _ => (true, false, 0),
                };
                let peak = selection::admitted_peak_bytes(dtype, rows, missing, all_missing, payload);
                Ok((peak > 0).then_some((rows, peak, "shifted values")))
            }
            UnaryOp::FillDir { forward } => {
                if !self.has_missing() || rows == 0 {
                    return Ok(None);
                }
                let mut missing = false;
                let mut present = false;
                let mut last: Option<usize> = None;
                let mut payload = 0u128;
                let str_buf = match &self.data {
                    ColumnValues::Str(v) => Some(v),
                    _ => None,
                };
                for k in 0..rows {
                    let i = if forward { k } else { rows - 1 - k };
                    if self.is_valid_in_bounds(i) {
                        last = Some(i);
                    }
                    if let Some(src) = last {
                        present = true;
                        if let Some(v) = str_buf {
                            payload += v.get(src).len() as u128;
                        }
                    } else {
                        missing = true;
                    }
                }
                let out_peak = selection::admitted_peak_bytes(dtype, rows, missing, missing && !present, payload);
                let src_scratch = (rows as u128).saturating_mul(std::mem::size_of::<Option<usize>>() as u128);
                let peak = out_peak.saturating_add(src_scratch);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::Rank { .. } => {
                let out_peak = selection::admitted_peak_bytes(DType::F64, rows, false, false, 0);
                let idx_scratch = (rows as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
                let peak = out_peak.saturating_add(idx_scratch);
                Ok((peak > 0).then_some((rows, peak, "rank values")))
            }
            UnaryOp::NaMask { .. } => {
                let peak = selection::admitted_peak_bytes(DType::Bool, rows, false, false, 0);
                Ok((peak > 0).then_some((rows, peak, "column values")))
            }
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => Ok(None),
        }
    }

    fn arith_preflight(&self, rhs: Operand<'_>, op: ArithOp, dtype: DType) -> Option<(usize, u128, &'static str)> {
        let rows = self.len();
        if rows == 0 {
            return None;
        }
        if matches!(rhs, Operand::Cell { cell, .. } if !cell.is_valid_in_bounds(0)) {
            let peak = selection::admitted_peak_bytes(dtype, rows, true, true, 0);
            return (peak > 0).then_some((rows, peak, "column values"));
        }
        let pair = Pair::of(self, rhs);
        let new_validity = match pair.cell {
            None => pair.left.has_missing() && pair.right.has_missing(),
            Some(_) => false,
        };
        let out_peak = selection::admitted_peak_bytes(dtype, rows, new_validity, false, 0);
        let side_scratch = |col: &Column, is_cell: bool| -> u128 {
            if is_cell {
                return 0;
            }
            match (op, dtype) {
                (ArithOp::Bin(_), DType::I64) if col.dtype() != DType::I64 => (rows as u128) * 8,
                (ArithOp::Bin(_), DType::I32) if col.dtype() != DType::I32 => (rows as u128) * 4,
                (ArithOp::FloorDiv, DType::I64 | DType::I32) if col.dtype() != DType::I64 => (rows as u128) * 8,
                (ArithOp::Div, DType::F64) if pair.left.dtype() == DType::F32 && pair.right.dtype() == DType::F32 => 0,
                (_, DType::F64) if col.dtype() != DType::F64 => (rows as u128) * 8,
                _ => 0,
            }
        };
        let left_scratch = side_scratch(pair.left, pair.cell == Some(super::pair::CellSide::Left));
        let right_scratch = side_scratch(pair.right, pair.cell == Some(super::pair::CellSide::Right));
        let peak = out_peak.saturating_add(left_scratch).saturating_add(right_scratch);
        (peak > 0).then_some((rows, peak, "column values"))
    }

    fn compare_preflight(&self, rhs: Operand<'_>) -> Option<(usize, u128, &'static str)> {
        let rows = self.len();
        if rows == 0 {
            return None;
        }
        let pair = Pair::of(self, rhs);
        let new_validity = match pair.cell {
            None => pair.left.has_missing() && pair.right.has_missing(),
            Some(super::pair::CellSide::Left) => !pair.left.is_valid_in_bounds(0),
            Some(super::pair::CellSide::Right) => !pair.right.is_valid_in_bounds(0),
        };
        let all_missing = match pair.cell {
            Some(super::pair::CellSide::Left) => !pair.left.is_valid_in_bounds(0),
            Some(super::pair::CellSide::Right) => !pair.right.is_valid_in_bounds(0),
            None => false,
        };
        let peak = selection::admitted_peak_bytes(DType::Bool, rows, new_validity, all_missing, 0);
        (peak > 0).then_some((rows, peak, "column values"))
    }

    fn logical_preflight(&self, rhs: Operand<'_>, pair: &BitwisePair<'_>) -> Option<(usize, u128, &'static str)> {
        let rows = self.len();
        if rows == 0 {
            return None;
        }
        let out_dtype = pair.result_dtype();
        let other_missing = match rhs {
            Operand::Column(c) => c.has_missing(),
            Operand::Cell { cell, .. } => !cell.is_valid_in_bounds(0),
        };
        let has_missing = self.has_missing() || other_missing;
        let peak = selection::admitted_peak_bytes(out_dtype, rows, has_missing, false, 0);
        (peak > 0).then_some((rows, peak, "column values"))
    }

    /// The values as float64 for a float64 computation (`op` names it in the
    /// error): a dense (all-valid) float64 column is read in place, any other
    /// column (including a nullable float64 column) is converted once so missing
    /// cells read as `NaN` rather than raw storage placeholders (see
    /// [`to_f64_domain`](Self::to_f64_domain)).
    #[doc(hidden)]
    pub fn f64_domain(&self, op: &str) -> Result<std::borrow::Cow<'_, [f64]>> {
        match &self.data {
            ColumnValues::F64(v) if !self.validity.has_nulls() => Ok(std::borrow::Cow::Borrowed(v.as_slice())),
            _ => self.to_f64_domain(op).map(std::borrow::Cow::Owned),
        }
    }

    /// Apply the self-contained operation `op` under `budget`.
    #[doc(hidden)]
    pub fn unary_in_budget(&self, op: UnaryOp, budget: &mut MemoryBudget) -> Result<Column> {
        match op {
            UnaryOp::Abs => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, Self::abs_kernel)
            }
            UnaryOp::Neg => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, Self::neg_kernel)
            }
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |_| Self::not_kernel(operand))
            }
            UnaryOp::Round { decimals } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.round_kernel(decimals))
            }
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
                self.cumulative_unary_in_budget(op, budget)
            }
            UnaryOp::Clip { lower, upper } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.clip_kernel(lower, upper))
            }
            UnaryOp::Diff { n } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.diff_kernel(n))
            }
            UnaryOp::Shift { n } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.shift_kernel(n))
            }
            UnaryOp::FillDir { forward } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.fill_dir_kernel(forward))
            }
            UnaryOp::Rank { method, ascending, pct } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| col.rank_kernel(method, ascending, pct))
            }
            UnaryOp::NaMask { present } => {
                let pre = self.unary_preflight(op)?;
                self.admitted_with_preflight(pre, budget, |col| {
                    Ok(Column::bool(stats::collect_rows((0..col.len()).map(|i| col.is_valid_in_bounds(i) == present))?))
                })
            }
        }
    }

    /// [`unary_in_budget`](Self::unary_in_budget) against the host's physical memory.
    #[doc(hidden)]
    pub fn unary(&self, op: UnaryOp) -> Result<Column> {
        self.unary_in_budget(op, &mut MemoryBudget::ephemeral_host())
    }

    /// Element-wise arithmetic with `rhs` under `budget`.
    #[doc(hidden)]
    pub fn arith_in_budget(&self, rhs: Operand<'_>, op: ArithOp, budget: &mut MemoryBudget) -> Result<Column> {
        rhs.require_rows(self.len())?;
        let pair = Pair::of(self, rhs);
        pair.left.require_numeric()?;
        pair.right.require_numeric()?;
        let mode = ArithmeticMode::Column { zero_divisor: false };
        let Some(dtype) = arithmetic_dtype(pair.left.dtype(), pair.right.dtype(), op, mode) else {
            return Err(VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into()));
        };
        let zero_divisor = op == ArithOp::FloorDiv
            && matches!(dtype, DType::I32 | DType::I64)
            && pair.zero_divisor();
        let out_dtype = if zero_divisor { DType::F64 } else { dtype };
        let pre = self.arith_preflight(rhs, op, out_dtype);
        let operand = match rhs {
            Operand::Column(column) => Some(column),
            Operand::Cell { .. } => None,
        };
        self.admitted_beside(operand, pre, budget, |col| col.arith_kernel(rhs, op, zero_divisor))
    }

    /// Compare matching cells, admitting the Boolean output and its validity.
    #[doc(hidden)]
    pub fn compare_in_budget(&self, rhs: Operand<'_>, op: CmpOp, budget: &mut MemoryBudget) -> Result<Column> {
        rhs.require_rows(self.len())?;
        let pair = Pair::of(self, rhs);
        pair.check_comparable()?;
        let pre = self.compare_preflight(rhs);
        self.admitted_beside(Some(pair.right), pre, budget, |column| column.compare_kernel(rhs, op))
    }

    /// Bitwise operations with `rhs` after admitting the typed result against `budget`.
    #[doc(hidden)]
    pub fn logical_in_budget(&self, rhs: Operand<'_>, op: BoolOp, budget: &mut MemoryBudget) -> Result<Column> {
        rhs.require_rows(self.len())?;
        let right = match rhs {
            Operand::Column(column) => Some(column),
            // A missing scalar with the default float dtype is untyped here.
            Operand::Cell { cell, .. } if cell.dtype().is_float() && !cell.is_valid(0) => None,
            Operand::Cell { cell, .. } => Some(cell),
        };
        let pair = BitwisePair::checked(self, right)?;
        let pre = self.logical_preflight(rhs, &pair);
        let scalar = matches!(rhs, Operand::Cell { .. });
        self.admitted_with_preflight(pre, budget, |col| pair.apply(op, col.len(), scalar))
    }

    /// Binary `+ - *` against `rhs`, dtype-preserving via [`binary_supertype`]
    /// (`int ∘ int → i64`, else f64). `bool ∘ bool` is logical, matching pandas:
    /// `+` is OR, `*` is AND, `-` is an error (numpy disallows bool subtraction);
    /// `bool ∘ number` promotes (bool acts as 0/1). Integer ops are checked: an
    /// overflow is a [`VolasError::Overflow`] (pandas wraps). Unequal
    /// lengths are a [`VolasError::Shape`] error. Admitted against the host.
    #[doc(hidden)]
    pub fn binary<'a>(&self, rhs: impl Into<Operand<'a>>, op: BinOp) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Bin(op), &mut MemoryBudget::ephemeral_host())
    }

    /// True division `self / rhs` (pandas `/`): always float. `bool / bool` is
    /// an error, matching pandas (division is not defined on bool).
    #[doc(hidden)]
    pub fn div<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Div, &mut MemoryBudget::ephemeral_host())
    }

    /// Floor division `self // rhs` (pandas `//`), dtype-preserving like pandas:
    /// `int // int` stays integer (the supertype, exact even past 2^53) **unless** a
    /// present dividend has a present zero divisor. That pair promotes the whole
    /// result to float64 (`inf` / `-inf` / `nan`). Anything involving a float is
    /// float64. NA in either operand propagates. `bool // bool` is an error, like
    /// true division.
    #[doc(hidden)]
    pub fn floordiv<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::FloorDiv, &mut MemoryBudget::ephemeral_host())
    }

    /// Compare matching cells in their exact value domains. NA yields Boolean NA.
    #[doc(hidden)]
    pub fn compare<'a>(&self, rhs: impl Into<Operand<'a>>, op: CmpOp) -> Result<Column> {
        self.compare_in_budget(rhs.into(), op, &mut MemoryBudget::ephemeral_host())
    }

    /// Bitwise `&` / `|` / `^`. Integer pairs propagate missing values and
    /// preserve the wider dtype. Boolean pairs use Kleene logic. False determines
    /// AND and true determines OR even against a missing value.
    /// Mixing boolean and integer operands or using another dtype raises
    /// [`VolasError::DType`]. An untyped missing scalar keeps the column dtype.
    /// Unequal lengths raise [`VolasError::Shape`].
    #[doc(hidden)]
    pub fn logical<'a>(&self, rhs: impl Into<Operand<'a>>, op: BoolOp) -> Result<Column> {
        self.logical_in_budget(rhs.into(), op, &mut MemoryBudget::ephemeral_host())
    }

    /// Bitwise complement (`~`), preserving boolean or integer dtype and validity.
    #[doc(hidden)]
    pub fn not(&self) -> Result<Column> {
        self.unary(UnaryOp::Not)
    }

    /// Cumulative sum (pandas `cumsum`, skipna), dtype-preserving (`bool` -> int64
    /// counting trues). Missing values are skipped and stay missing (NA in → NA out).
    /// An integer overflow is an error.
    #[doc(hidden)]
    pub fn cumsum(&self) -> Result<Column> {
        self.unary(UnaryOp::CumSum)
    }

    /// Cumulative maximum (pandas `cummax`), dtype-preserving (`bool` running OR).
    /// Missing values are skipped and stay missing.
    #[doc(hidden)]
    pub fn cummax(&self) -> Result<Column> {
        self.unary(UnaryOp::CumMax)
    }

    /// Cumulative minimum (pandas `cummin`), dtype-preserving (`bool` running AND).
    /// Missing values are skipped and stay missing.
    #[doc(hidden)]
    pub fn cummin(&self) -> Result<Column> {
        self.unary(UnaryOp::CumMin)
    }

    /// Cumulative product (pandas `cumprod`), dtype-preserving (`bool` -> int64).
    /// Missing values are skipped and stay missing. An integer overflow is an error.
    #[doc(hidden)]
    pub fn cumprod(&self) -> Result<Column> {
        self.unary(UnaryOp::CumProd)
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving. `abs` of a
    /// missing value stays missing; `abs(i64::MIN)` has no int64 result, so it is an
    /// overflow error (pandas returns `i64::MIN`); a `bool` column is
    /// unchanged (`abs(bool) == bool`).
    #[doc(hidden)]
    pub fn abs(&self) -> Result<Column> {
        self.unary(UnaryOp::Abs)
    }

    /// Element-wise negation (unary `-`), dtype-preserving: a float flips its sign
    /// (`0.0` gives `-0.0`; a missing value stays missing), and `-i64::MIN` has no
    /// int64 result, so it is an overflow error. A bool, str or
    /// datetime column has no negation (pandas raises for all three).
    #[doc(hidden)]
    pub fn neg(&self) -> Result<Column> {
        self.unary(UnaryOp::Neg)
    }

    /// Round to `decimals` places (pandas `round`), dtype-preserving: for floats the
    /// correctly rounded decimal (half-to-even on the exact value, Python's
    /// `round`), and for ints an identity at `decimals >= 0` or a banker's round
    /// to the nearest power-of-ten multiple at negative `decimals`. A result past the
    /// dtype's range is an overflow.
    #[doc(hidden)]
    pub fn round(&self, decimals: i32) -> Result<Column> {
        self.unary(UnaryOp::Round { decimals })
    }

    /// Clamp to `[lower, upper]` (either bound optional), pandas `clip`. Stays in
    /// the column dtype when every present bound fits it losslessly. Other bounds
    /// promote the column to float64. A bool has numeric values 0 and 1.
    ///
    /// A `NaN` bound is no bound (pandas). A float32 column keeps its dtype only while
    /// every bound lies in the float32 range: a finite bound past it would clamp
    /// finite values to `±inf`, so the result is float64.
    #[doc(hidden)]
    pub fn clip(&self, lower: Option<ClipBound>, upper: Option<ClipBound>) -> Result<Column> {
        self.unary(UnaryOp::Clip { lower, upper })
    }

    /// Shift values by `n` periods (pandas `shift`), dtype-preserving for every
    /// dtype. Vacated cells become NA. Shifted cells keep their original validity.
    #[doc(hidden)]
    pub fn shift(&self, n: isize) -> Result<Column> {
        self.unary(UnaryOp::Shift { n })
    }

    /// Compute `x[i] - x[i-n]`, or XOR for Boolean cells. A vacant or missing
    /// operand produces NA.
    #[doc(hidden)]
    pub fn diff(&self, n: isize) -> Result<Column> {
        self.unary(UnaryOp::Diff { n })
    }

    /// Forward-fill (`forward = true`, pandas `ffill`) or backward-fill (`bfill`)
    /// missing cells from the nearest present value in that direction,
    /// dtype-preserving; leading / trailing cells with no source stay missing.
    #[doc(hidden)]
    pub fn fill_dir(&self, forward: bool) -> Result<Column> {
        self.unary(UnaryOp::FillDir { forward })
    }

    /// Order-based rank (pandas `rank`, 1-based, missing -> `NaN`), dtype-aware:
    /// numeric by value, `str` lexically, `datetime` by raw `i64`, `bool` by
    /// `false < true`. The result is always `f64` (ties can average to `x.5`), so
    /// rank is order-based, not a numeric-arithmetic op.
    #[doc(hidden)]
    pub fn rank(&self, method: RankMethod, ascending: bool, pct: bool) -> Result<Column> {
        self.unary(UnaryOp::Rank { method, ascending, pct })
    }

    /// The Boolean mask of valid (`present = true`) or missing cells for any dtype.
    #[doc(hidden)]
    pub fn na_mask(&self, present: bool) -> Result<Column> {
        self.unary(UnaryOp::NaMask { present })
    }
}
