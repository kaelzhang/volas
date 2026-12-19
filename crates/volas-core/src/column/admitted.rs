//! The admitted entry points of the row-sized `Column` operations.

use super::*;
use super::ops::{arithmetic_dtype, ArithmeticMode, BitwiseOperand, BitwisePair};
use crate::materialization::{BudgetScope, MemoryBudget};
use crate::ops::RankMethod;
use crate::Reduction;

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
    /// Run a checked single-column operation with live budget admission on `scope`,
    /// accounting for storage the output may share with the right operand as well
    /// as with this column.
    fn admitted_beside(
        &self,
        operand: Option<&Column>,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column, &mut BudgetScope<'_>) -> Result<Column>,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let out = kernel(self, &mut scope)?;
        out.admit_new_storage_in(self, operand, &mut scope)?;
        scope.commit();
        Ok(out)
    }

    fn admitted_in(
        &self,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column, &mut BudgetScope<'_>) -> Result<Column>,
    ) -> Result<Column> {
        self.admitted_beside(None, budget, kernel)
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

    /// Exact peak bytes that [`Self::unary_in`] will reserve from a caller's `AllocSink`.
    #[doc(hidden)]
    pub fn unary_peak_bytes(&self, op: UnaryOp) -> Result<u128> {
        use crate::materialization::{buffer_bytes, validity_bytes, vec_bytes};
        let len = self.len();
        match op {
            UnaryOp::Abs => match &self.data {
                ColumnValues::Bool(_) => Ok(0),
                ColumnValues::I64(_) => Ok(buffer_bytes::<i64>(len)),
                ColumnValues::I32(_) => Ok(buffer_bytes::<i32>(len)),
                ColumnValues::F64(_) => Ok(buffer_bytes::<f64>(len)),
                ColumnValues::F32(_) => Ok(buffer_bytes::<f32>(len)),
                _ => Err(VolasError::DType(format!(
                    "a numeric operation is not supported on a {} column",
                    self.dtype()
                ))),
            },
            UnaryOp::Neg => match &self.data {
                ColumnValues::F64(_) => Ok(buffer_bytes::<f64>(len)),
                ColumnValues::F32(_) => Ok(buffer_bytes::<f32>(len)),
                ColumnValues::I64(_) => Ok(buffer_bytes::<i64>(len)),
                ColumnValues::I32(_) => Ok(buffer_bytes::<i32>(len)),
                _ => Err(VolasError::DType(format!(
                    "cannot negate a {} column",
                    self.dtype()
                ))),
            },
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                Ok(match operand {
                    BitwiseOperand::Bool(_) => buffer_bytes::<bool>(len),
                    BitwiseOperand::I32(_) => buffer_bytes::<i32>(len),
                    BitwiseOperand::I64(_) => buffer_bytes::<i64>(len),
                })
            }
            UnaryOp::Round { .. } => match &self.data {
                ColumnValues::F64(_) => Ok(buffer_bytes::<f64>(len)),
                ColumnValues::F32(_) => Ok(buffer_bytes::<f32>(len)),
                ColumnValues::I64(_) => Ok(buffer_bytes::<i64>(len)),
                ColumnValues::I32(_) => Ok(buffer_bytes::<i32>(len)),
                ColumnValues::Bool(_) => Ok(0),
                _ => Err(VolasError::DType(format!(
                    "cannot round a {} column",
                    self.dtype()
                ))),
            },
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
                let reduction = match op {
                    UnaryOp::CumSum => Reduction::Sum,
                    UnaryOp::CumProd => Reduction::Prod,
                    UnaryOp::CumMin => Reduction::Min,
                    UnaryOp::CumMax => Reduction::Max,
                    _ => unreachable!(),
                };
                self.cumulatively_reduce_peak_bytes(reduction, Default::default())
            }
            UnaryOp::Clip { lower, upper } => {
                let dtype = self.dtype();
                let lower_clean = lower.filter(|b| !b.is_nan());
                let upper_clean = upper.filter(|b| !b.is_nan());
                let output = ClipBound::output_dtype(dtype, lower_clean, upper_clean).ok_or_else(|| {
                    VolasError::DType(format!("cannot clip a {dtype} column"))
                })?;
                ClipBound::validate_interval(lower, upper)?;
                Ok(match output {
                    DType::Bool => buffer_bytes::<bool>(len),
                    DType::I64 => buffer_bytes::<i64>(len),
                    DType::I32 => buffer_bytes::<i32>(len),
                    DType::F32 => buffer_bytes::<f32>(len),
                    _ => buffer_bytes::<f64>(len),
                })
            }
            UnaryOp::Diff { n } => {
                self.require_numeric()?;
                let has_missing = if len == 0 {
                    false
                } else if !self.has_missing() {
                    n != 0
                } else {
                    true
                };
                let val_bytes = if has_missing { validity_bytes(len) } else { 0 };
                Ok(match &self.data {
                    ColumnValues::Bool(_) => buffer_bytes::<bool>(len).saturating_add(val_bytes),
                    ColumnValues::F64(_) => buffer_bytes::<f64>(len).saturating_add(val_bytes),
                    ColumnValues::F32(_) => buffer_bytes::<f32>(len).saturating_add(val_bytes),
                    _ => {
                        let buf = match self.dtype() {
                            DType::I32 => buffer_bytes::<i32>(len),
                            _ => buffer_bytes::<i64>(len),
                        };
                        let shifted_val = if has_missing { validity_bytes(len) } else { 0 };
                        let diffed_val = if self.has_missing() { validity_bytes(len) } else { 0 };
                        buf.saturating_mul(2)
                            .saturating_add(shifted_val)
                            .saturating_add(diffed_val)
                    }
                })
            }
            UnaryOp::Shift { n } => {
                let (has_missing, data_len) = self.shift_layout(n)?;
                Ok(self.shift_peak_bytes_for(has_missing, data_len))
            }
            UnaryOp::FillDir { forward } => {
                if !self.has_missing() {
                    return Ok(0);
                }
                let (has_missing, data_len) = self.fill_dir_layout(forward)?;
                Ok(self.fill_dir_peak_bytes_for(has_missing, data_len))
            }
            UnaryOp::Rank { .. } => Ok(vec_bytes::<usize>(len).saturating_add(buffer_bytes::<f64>(len))),
            UnaryOp::NaMask { .. } => Ok(buffer_bytes::<bool>(len)),
        }
    }

    /// Apply the self-contained operation `op`, carving allocations directly from `sink`.
    #[doc(hidden)]
    pub fn unary_in(&self, op: UnaryOp, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        match op {
            UnaryOp::Abs => self.abs_kernel_in(sink),
            UnaryOp::Neg => self.neg_kernel_in(sink),
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                Self::not_kernel_in(operand, sink)
            }
            UnaryOp::Round { decimals } => self.round_kernel_in(decimals, sink),
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
                self.cumulative_unary_in(op, sink)
            }
            UnaryOp::Clip { lower, upper } => self.clip_kernel_in(lower, upper, sink),
            UnaryOp::Diff { n } => self.diff_kernel_in(n, sink),
            UnaryOp::Shift { n } => self.shift_kernel_sink(n, sink),
            UnaryOp::FillDir { forward } => self.fill_dir_kernel_in(forward, sink),
            UnaryOp::Rank { method, ascending, pct } => {
                self.rank_kernel_in(method, ascending, pct, sink)
            }
            UnaryOp::NaMask { present } => {
                let values = stats::collect_rows(
                    (0..self.len()).map(|i| self.is_valid_in_bounds(i) == present),
                    sink,
                )?;
                Ok(Column {
                    data: ColumnValues::Bool(sink.buffer(values)?),
                    validity: Validity::dense(),
                })
            }
        }
    }

    /// Shift values by `periods` rows, carving allocations directly from `sink`.
    #[doc(hidden)]
    pub fn shift_in(&self, periods: i64, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        let n = isize::try_from(periods).unwrap_or(if periods > 0 { isize::MAX } else { isize::MIN });
        self.shift_kernel_sink(n, sink)
    }

    /// Discrete difference `x[i] - x[i - periods]`, carving allocations directly from `sink`.
    #[doc(hidden)]
    pub fn diff_in(&self, periods: i64, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        let n = isize::try_from(periods).unwrap_or(if periods > 0 { isize::MAX } else { isize::MIN });
        self.diff_kernel_in(n, sink)
    }

    /// Replace rows where `mask` is truthy with `NA`, carving allocations directly from `sink`.
    #[doc(hidden)]
    pub fn mask_na_in(&self, mask: &Column, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        super::selection::Selection::new(
            self,
            super::selection::Keep::Condition {
                values: mask,
                keep_on_true: false,
            },
            super::selection::Replacement::Missing,
        )?
        .execute_in(sink)
    }

    /// Clamp values to `[lower, upper]`, carving allocations directly from `sink`.
    #[doc(hidden)]
    pub fn clip_in(
        &self,
        lower: Option<Scalar>,
        upper: Option<Scalar>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let to_bound = |s: Scalar| -> Option<ClipBound> {
            match s {
                Scalar::NA(_) => None,
                Scalar::F64(x) => Some(ClipBound::Float(x)),
                Scalar::F32(x) => Some(ClipBound::Float(f64::from(x))),
                Scalar::I64(x) => Some(ClipBound::Integer(x)),
                Scalar::I32(x) => Some(ClipBound::Integer(i64::from(x))),
                Scalar::Bool(b) => Some(ClipBound::Integer(i64::from(b))),
            }
        };
        self.clip_kernel_in(lower.and_then(to_bound), upper.and_then(to_bound), sink)
    }

    /// Apply the self-contained operation `op` under `budget`.
    #[doc(hidden)]
    pub fn unary_in_budget(&self, op: UnaryOp, budget: &mut MemoryBudget) -> Result<Column> {
        match op {
            UnaryOp::Abs => self.admitted_in(budget, Self::abs_kernel),
            UnaryOp::Neg => self.admitted_in(budget, Self::neg_kernel),
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                self.admitted_in(budget, |_, scope| Self::not_kernel(operand, scope))
            }
            UnaryOp::Round { decimals } => {
                self.admitted_in(budget, |col, scope| col.round_kernel(decimals, scope))
            }
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
                self.cumulative_unary_in_budget(op, budget)
            }
            UnaryOp::Clip { lower, upper } => {
                self.admitted_in(budget, |col, scope| col.clip_kernel(lower, upper, scope))
            }
            UnaryOp::Diff { n } => {
                self.admitted_in(budget, |col, scope| col.diff_kernel(n, scope))
            }
            UnaryOp::Shift { n } => {
                self.admitted_in(budget, |col, scope| col.shift_kernel(n, scope))
            }
            UnaryOp::FillDir { forward } => {
                self.admitted_in(budget, |col, scope| col.fill_dir_kernel(forward, scope))
            }
            UnaryOp::Rank { method, ascending, pct } => {
                self.admitted_in(budget, |col, scope| col.rank_kernel(method, ascending, pct, scope))
            }
            UnaryOp::NaMask { present } => self.admitted_in(budget, |col, scope| {
                let mut sink = scope.pre_reserve(
                    "column values",
                    col.len(),
                    crate::materialization::buffer_bytes::<bool>(col.len()),
                )?;
                let values = stats::collect_rows(
                    (0..col.len()).map(|i| col.is_valid_in_bounds(i) == present),
                    &mut sink,
                )?;
                let buf = sink.buffer(values)?;
                Ok(Column {
                    data: ColumnValues::Bool(buf),
                    validity: Validity::dense(),
                })
            }),
        }
    }

    /// [`unary_in_budget`](Self::unary_in_budget) against the host's physical memory.
    #[doc(hidden)]
    pub fn unary(&self, op: UnaryOp) -> Result<Column> {
        self.unary_in_budget(op, &mut MemoryBudget::unbounded())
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
        let operand = match rhs {
            Operand::Column(column) => Some(column),
            Operand::Cell { .. } => None,
        };
        self.admitted_beside(operand, budget, |col, scope| {
            col.arith_kernel(rhs, op, zero_divisor, scope)
        })
    }

    /// Compare matching cells, admitting the Boolean output and its validity.
    #[doc(hidden)]
    pub fn compare_in_budget(&self, rhs: Operand<'_>, op: CmpOp, budget: &mut MemoryBudget) -> Result<Column> {
        rhs.require_rows(self.len())?;
        let pair = Pair::of(self, rhs);
        pair.check_comparable()?;
        self.admitted_beside(Some(pair.right), budget, |column, scope| {
            column.compare_kernel(rhs, op, scope)
        })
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
        let scalar = matches!(rhs, Operand::Cell { .. });
        self.admitted_in(budget, |col, scope| pair.apply(op, col.len(), scalar, scope))
    }

    /// Binary `+ - *` against `rhs`, dtype-preserving via [`binary_supertype`]
    /// (`int ∘ int → i64`, else f64). `bool ∘ bool` is logical, matching pandas:
    /// `+` is OR, `*` is AND, `-` is an error (numpy disallows bool subtraction);
    /// `bool ∘ number` promotes (bool acts as 0/1). Integer ops are checked: an
    /// overflow is a [`VolasError::Overflow`] (pandas wraps). Unequal
    /// lengths are a [`VolasError::Shape`] error. Admitted against the host.
    #[doc(hidden)]
    pub fn binary<'a>(&self, rhs: impl Into<Operand<'a>>, op: BinOp) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Bin(op), &mut MemoryBudget::unbounded())
    }

    /// True division `self / rhs` (pandas `/`): always float. `bool / bool` is
    /// an error, matching pandas (division is not defined on bool).
    #[doc(hidden)]
    pub fn div<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Div, &mut MemoryBudget::unbounded())
    }

    /// Floor division `self // rhs` (pandas `//`), dtype-preserving like pandas:
    /// `int // int` stays integer (the supertype, exact even past 2^53) **unless** a
    /// present dividend has a present zero divisor. That pair promotes the whole
    /// result to float64 (`inf` / `-inf` / `nan`). Anything involving a float is
    /// float64. NA in either operand propagates. `bool // bool` is an error, like
    /// true division.
    #[doc(hidden)]
    pub fn floordiv<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::FloorDiv, &mut MemoryBudget::unbounded())
    }

    /// Compare matching cells in their exact value domains. NA yields Boolean NA.
    #[doc(hidden)]
    pub fn compare<'a>(&self, rhs: impl Into<Operand<'a>>, op: CmpOp) -> Result<Column> {
        self.compare_in_budget(rhs.into(), op, &mut MemoryBudget::unbounded())
    }

    /// Bitwise `&` / `|` / `^`. Integer pairs propagate missing values and
    /// preserve the wider dtype. Boolean pairs use Kleene logic. False determines
    /// AND and true determines OR even against a missing value.
    /// Mixing boolean and integer operands or using another dtype raises
    /// [`VolasError::DType`]. An untyped missing scalar keeps the column dtype.
    /// Unequal lengths raise [`VolasError::Shape`].
    #[doc(hidden)]
    pub fn logical<'a>(&self, rhs: impl Into<Operand<'a>>, op: BoolOp) -> Result<Column> {
        self.logical_in_budget(rhs.into(), op, &mut MemoryBudget::unbounded())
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
