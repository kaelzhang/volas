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
        use crate::materialization::{AllocLayout as _, BufferLayout, ValidityLayout, VecLayout};
        let len = self.len();
        let val_exact = || ValidityLayout::new(len).exact_bytes().unwrap_or(u128::MAX);
        match op {
            UnaryOp::Abs => match &self.data {
                ColumnValues::Bool(_) => Ok(0),
                ColumnValues::I64(_) => BufferLayout::<i64>::new(len).exact_bytes(),
                ColumnValues::I32(_) => BufferLayout::<i32>::new(len).exact_bytes(),
                ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes(),
                ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes(),
                _ => Err(VolasError::DType(format!(
                    "a numeric operation is not supported on a {} column",
                    self.dtype()
                ))),
            },
            UnaryOp::Neg => match &self.data {
                ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes(),
                ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes(),
                ColumnValues::I64(_) => BufferLayout::<i64>::new(len).exact_bytes(),
                ColumnValues::I32(_) => BufferLayout::<i32>::new(len).exact_bytes(),
                _ => Err(VolasError::DType(format!(
                    "cannot negate a {} column",
                    self.dtype()
                ))),
            },
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                match operand {
                    BitwiseOperand::Bool(_) => BufferLayout::<bool>::new(len).exact_bytes(),
                    BitwiseOperand::I32(_) => BufferLayout::<i32>::new(len).exact_bytes(),
                    BitwiseOperand::I64(_) => BufferLayout::<i64>::new(len).exact_bytes(),
                }
            }
            UnaryOp::Round { .. } => match &self.data {
                ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes(),
                ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes(),
                ColumnValues::I64(_) => BufferLayout::<i64>::new(len).exact_bytes(),
                ColumnValues::I32(_) => BufferLayout::<i32>::new(len).exact_bytes(),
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
                match output {
                    DType::Bool => BufferLayout::<bool>::new(len).exact_bytes(),
                    DType::I64 => BufferLayout::<i64>::new(len).exact_bytes(),
                    DType::I32 => BufferLayout::<i32>::new(len).exact_bytes(),
                    DType::F32 => BufferLayout::<f32>::new(len).exact_bytes(),
                    _ => BufferLayout::<f64>::new(len).exact_bytes(),
                }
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
                let val_bytes = if has_missing { val_exact() } else { 0 };
                Ok(match &self.data {
                    ColumnValues::Bool(_) => BufferLayout::<bool>::new(len).exact_bytes()?.saturating_add(val_bytes),
                    ColumnValues::F64(_) => BufferLayout::<f64>::new(len).exact_bytes()?.saturating_add(val_bytes),
                    ColumnValues::F32(_) => BufferLayout::<f32>::new(len).exact_bytes()?.saturating_add(val_bytes),
                    _ => {
                        let buf = match self.dtype() {
                            DType::I32 => BufferLayout::<i32>::new(len).exact_bytes()?,
                            _ => BufferLayout::<i64>::new(len).exact_bytes()?,
                        };
                        let shifted_val = if has_missing { val_exact() } else { 0 };
                        let diffed_val = if self.has_missing() { val_exact() } else { 0 };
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
            UnaryOp::Rank { .. } => Ok(VecLayout::<usize>::new(len)
                .exact_bytes()?
                .saturating_add(BufferLayout::<f64>::new(len).exact_bytes()?)),
            UnaryOp::NaMask { .. } => BufferLayout::<bool>::new(len).exact_bytes(),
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
                use crate::materialization::{AllocPlan, BufferLayout};
                let mut plan = AllocPlan::empty();
                let tok = plan.output(BufferLayout::<bool>::new(col.len()))?;
                let funded = plan.fund(scope, "column values", col.len())?;
                let mut builder = funded.alloc(tok)?;
                for i in 0..col.len() {
                    builder.push(col.is_valid_in_bounds(i) == present);
                }
                Ok(Column {
                    data: ColumnValues::Bool(builder.finish()?),
                    validity: Validity::dense(),
                })
            }),
        }
    }

    /// [`unary_in_budget`](Self::unary_in_budget) against the host's physical memory.
    #[doc(hidden)]
    pub fn unary(&self, op: UnaryOp) -> Result<Column> {
        self.unary_in_budget(op, &mut MemoryBudget::tracked())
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
        // M16(a) / V-15: refuse when the fixed integer output floor cannot fit
        // BEFORE scanning the divisor column for zero divisors.
        if op == ArithOp::FloorDiv && matches!(dtype, DType::I32 | DType::I64) {
            use crate::materialization::{AllocPlan, BufferLayout};
            let mut floor_plan = AllocPlan::empty();
            if dtype == DType::I32 {
                floor_plan.output(BufferLayout::<i32>::new(self.len()))?;
            } else {
                floor_plan.output(BufferLayout::<i64>::new(self.len()))?;
            }
            let mut floor_scope = budget.scope();
            let floor = floor_plan.fund(&mut floor_scope, "column values", self.len())?;
            drop(floor);
        }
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
        self.arith_in_budget(rhs.into(), ArithOp::Bin(op), &mut MemoryBudget::tracked())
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
