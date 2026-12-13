//! The admitted entry points of the row-sized `Column` operations: each prices its
//! output with [`ColumnOpPlan`], reserves it against a [`MemoryBudget`] before the
//! first allocation, runs its kernel and audits what the kernel produced.

use super::*;
use super::ops::BitwisePair;
use crate::materialization::MemoryBudget;
use crate::stats::RankMethod;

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
    /// The operand's own storage facts (no pairing with the left column).
    pub(super) fn shape(self) -> OperandShape {
        let (column, cell) = match self {
            Operand::Column(column) => (column, false),
            Operand::Cell { cell, .. } => (cell, true),
        };
        let dtype = column.dtype();
        OperandShape { dtype, masked: column.has_missing(), cell, zero_divisor: false }
    }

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
    /// Run a checked single-column plan, accounting for storage the output may
    /// share with the right operand as well as with this column.
    fn admitted_plan_beside(
        &self,
        plan: ColumnOpPlan,
        operand: Option<&Column>,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = kernel(self)?;
        admitted.record_output_beside(0, self, operand, &out);
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    /// Run a checked plan for this column and audit its output against the slot.
    pub(super) fn admitted_plan(
        &self,
        plan: ColumnOpPlan,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        self.admitted_plan_beside(plan, None, budget, kernel)
    }

    pub(super) fn admitted(
        &self,
        op: ColumnOp,
        budget: &mut MemoryBudget,
        kernel: impl FnOnce(&Column) -> Result<Column>,
    ) -> Result<Column> {
        if let Some(action) = plan::scan_lower_bound(self, op) {
            let bytes = action.persistent_bytes().saturating_add(action.transient_bytes());
            budget.check_transient(self.len(), bytes, op.role())?;
        }
        let plan = ColumnOpPlan::for_columns(std::slice::from_ref(self), op, op.role());
        self.admitted_plan(plan, budget, kernel)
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

    /// Apply the self-contained operation `op` after admitting its planned
    /// output and scratch against `budget`; a refused plan allocates nothing.
    #[doc(hidden)]
    pub fn unary_in_budget(&self, op: UnaryOp, budget: &mut MemoryBudget) -> Result<Column> {
        let operation = ColumnOp::Unary(op);
        match op {
            UnaryOp::Abs => self.admitted(operation, budget, Self::abs_kernel),
            UnaryOp::Neg => self.admitted(operation, budget, Self::neg_kernel),
            UnaryOp::Not => {
                let operand = self.checked_bitwise_operand()?;
                self.admitted(operation, budget, |_| Self::not_kernel(operand))
            }
            UnaryOp::Round { decimals } => self.admitted(operation, budget, |col| col.round_kernel(decimals)),
            UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
                self.cumulative_unary_in_budget(op, budget)
            }
            UnaryOp::Clip { lower, upper } => self.admitted(operation, budget, |col| col.clip_kernel(lower, upper)),
            UnaryOp::Diff { n } => self.admitted(operation, budget, |col| col.diff_kernel(n)),
            UnaryOp::Shift { n } => self.admitted(operation, budget, |col| col.shift_kernel(n)),
            UnaryOp::FillDir { forward } => self.admitted(operation, budget, |col| col.fill_dir_kernel(forward)),
            UnaryOp::FillNa { value } => self.admitted(operation, budget, |col| col.fillna_kernel(value)),
            UnaryOp::Rank { method, ascending, pct } => self.admitted(operation, budget, |col| {
                col.rank_kernel(method, ascending, pct)
            }),
            UnaryOp::NaMask { present } => self.admitted(operation, budget, |col| {
                Ok(Column::bool(stats::collect_rows((0..col.len()).map(|i| col.is_valid_in_bounds(i) == present))?))
            }),
        }
    }

    /// [`unary_in_budget`](Self::unary_in_budget) against the host's physical memory.
    #[doc(hidden)]
    pub fn unary(&self, op: UnaryOp) -> Result<Column> {
        self.unary_in_budget(op, &mut MemoryBudget::host_default())
    }

    /// Element-wise arithmetic with `rhs` after admitting the output and every
    /// row-sized operand conversion against `budget`.
    #[doc(hidden)]
    pub fn arith_in_budget(&self, rhs: Operand<'_>, op: ArithOp, budget: &mut MemoryBudget) -> Result<Column> {
        rhs.require_rows(self.len())?;
        let pair = Pair::of(self, rhs);
        pair.left.require_numeric()?;
        pair.right.require_numeric()?;
        let mode = plan::ArithmeticMode::Column { zero_divisor: false };
        let Some(dtype) = plan::arithmetic_dtype(pair.left.dtype(), pair.right.dtype(), op, mode) else {
            return Err(VolasError::DType("arithmetic operator is unsupported for two Boolean operands".into()));
        };
        let mut shape = rhs.shape();
        if op == ArithOp::FloorDiv && matches!(dtype, DType::I32 | DType::I64) {
            // A present zero divisor can change both the output width and the
            // conversions. Refuse only if neither layout fits before looking for it.
            let action = |rhs| plan_column_op(self, ColumnOp::Arith { op, rhs });
            let integer = action(shape);
            let float = action(OperandShape { zero_divisor: true, ..shape });
            let peak = |action: ColumnOpAction| action.persistent_bytes().saturating_add(action.transient_bytes());
            budget.check_transient(self.len(), peak(integer).min(peak(float)), "arithmetic values")?;
            shape.zero_divisor = pair.zero_divisor();
        }
        let operand = match rhs {
            Operand::Column(column) => Some(column),
            Operand::Cell { .. } => None,
        };
        let operation = ColumnOp::Arith { op, rhs: shape };
        let plan = ColumnOpPlan::for_columns(std::slice::from_ref(self), operation, operation.role());
        self.admitted_plan_beside(plan, operand, budget, |col| col.arith_kernel(rhs, op, shape.zero_divisor))
    }

    /// The planned operation of arithmetic `op` with `rhs` (the operation
    /// [`arith_in_budget`](Self::arith_in_budget) admits).
    #[doc(hidden)]
    pub fn arith_op(&self, rhs: Operand<'_>, op: ArithOp) -> ColumnOp {
        ColumnOp::Arith { op, rhs: self.arith_shape(rhs, op) }
    }

    /// `rhs`'s storage facts paired with this column: integer floor division also
    /// finds whether a present zero divisor promotes the result to float64.
    fn arith_shape(&self, rhs: Operand<'_>, op: ArithOp) -> OperandShape {
        let mut shape = rhs.shape();
        shape.zero_divisor =
            op == ArithOp::FloorDiv && rhs.require_rows(self.len()).is_ok() && Pair::of(self, rhs).zero_divisor();
        shape
    }

    /// Plan a Boolean comparison from the validity of both operands.
    #[doc(hidden)]
    pub fn plan_comparison(&self, rhs: Operand<'_>) -> Result<ColumnOpPlan> {
        rhs.require_rows(self.len())?;
        let pair = Pair::of(self, rhs);
        pair.check_comparable()?;
        Ok(ColumnOpPlan::for_fixed_output(
            DType::Bool, self.len(), pair.allocates_validity(), "comparison result",
        ))
    }

    /// Compare matching cells, admitting the Boolean output and its validity.
    #[doc(hidden)]
    pub fn compare_in_budget(&self, rhs: Operand<'_>, op: CmpOp, budget: &mut MemoryBudget) -> Result<Column> {
        let plan = self.plan_comparison(rhs)?;
        self.admitted_plan_beside(plan, Some(Pair::of(self, rhs).right), budget, |column| column.compare_kernel(rhs, op))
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
        self.admitted(ColumnOp::Logical { rhs: right.map(Column::dtype) }, budget, |col| pair.apply(op, col.len(), scalar))
    }

    /// Binary `+ - *` against `rhs`, dtype-preserving via [`binary_supertype`]
    /// (`int ∘ int → i64`, else f64). `bool ∘ bool` is logical, matching pandas:
    /// `+` is OR, `*` is AND, `-` is an error (numpy disallows bool subtraction);
    /// `bool ∘ number` promotes (bool acts as 0/1). Integer ops are checked: an
    /// overflow is a [`VolasError::Overflow`] (pandas wraps). Unequal
    /// lengths are a [`VolasError::Shape`] error. Admitted against the host.
    #[doc(hidden)]
    pub fn binary<'a>(&self, rhs: impl Into<Operand<'a>>, op: BinOp) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Bin(op), &mut MemoryBudget::host_default())
    }

    /// True division `self / rhs` (pandas `/`): always float. `bool / bool` is
    /// an error, matching pandas (division is not defined on bool).
    #[doc(hidden)]
    pub fn div<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::Div, &mut MemoryBudget::host_default())
    }

    /// Floor division `self // rhs` (pandas `//`), dtype-preserving like pandas:
    /// `int // int` stays integer (the supertype, exact even past 2^53) **unless** a
    /// present dividend has a present zero divisor. That pair promotes the whole
    /// result to float64 (`inf` / `-inf` / `nan`). Anything involving a float is
    /// float64. NA in either operand propagates. `bool // bool` is an error, like
    /// true division.
    #[doc(hidden)]
    pub fn floordiv<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<Column> {
        self.arith_in_budget(rhs.into(), ArithOp::FloorDiv, &mut MemoryBudget::host_default())
    }

    /// Compare matching cells in their exact value domains. NA yields Boolean NA.
    #[doc(hidden)]
    pub fn compare<'a>(&self, rhs: impl Into<Operand<'a>>, op: CmpOp) -> Result<Column> {
        self.compare_in_budget(rhs.into(), op, &mut MemoryBudget::host_default())
    }

    /// Bitwise `&` / `|` / `^`. Integer pairs propagate missing values and
    /// preserve the wider dtype. Boolean pairs use Kleene logic. False determines
    /// AND and true determines OR even against a missing value.
    /// Mixing boolean and integer operands or using another dtype raises
    /// [`VolasError::DType`]. An untyped missing scalar keeps the column dtype.
    /// Unequal lengths raise [`VolasError::Shape`].
    #[doc(hidden)]
    pub fn logical<'a>(&self, rhs: impl Into<Operand<'a>>, op: BoolOp) -> Result<Column> {
        self.logical_in_budget(rhs.into(), op, &mut MemoryBudget::host_default())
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

    /// Replace missing cells with the constant `value` (pandas `fillna`),
    /// dtype-preserving when `value` fits the dtype, else promoting an int column
    /// to float (a non-integral fill). A float32 column takes the fill through the
    /// lossless conversion ([`convert_lossless`](Self::convert_lossless)): rounded to
    /// float32, a finite value past its range an `Overflow` error.
    #[doc(hidden)]
    pub fn fillna(&self, value: f64) -> Result<Column> {
        self.unary(UnaryOp::FillNa { value })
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
