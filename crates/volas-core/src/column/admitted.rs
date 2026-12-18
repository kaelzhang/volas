//! The admitted entry points of the row-sized `Column` operations.

use super::*;
use super::ops::{arithmetic_dtype, ArithmeticMode, BitwisePair};
use crate::materialization::{BudgetScope, MemoryBudget};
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
        self.admitted_beside(None, budget, |col, _| kernel(col))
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
                let ws = scope.workspace("column values");
                let mut batch = ws.admit_batch(
                    col.len(),
                    crate::materialization::buffer_bytes::<bool>(col.len()),
                )?;
                let values = stats::collect_rows_in_batch(
                    (0..col.len()).map(|i| col.is_valid_in_bounds(i) == present),
                    &mut batch,
                )?;
                Ok(Column {
                    data: ColumnValues::Bool(batch.take_buffer(values)?),
                    validity: Validity::dense(),
                })
            }),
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
