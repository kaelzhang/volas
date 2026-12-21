//! Convenience entry points for row-sized `Column` operations backed by AR7 `*_funded` kernels.

use super::*;
use crate::budget::MemoryBudget;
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

impl Column {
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

    /// [`unary_funded`](Self::unary_funded) against the host's physical memory.
    #[doc(hidden)]
    pub fn unary(&self, op: UnaryOp) -> Result<Column> {
        self.unary_funded(op, &MemoryBudget::tracked())
    }

    /// Binary `+ - *` against `rhs`, dtype-preserving via [`binary_supertype`].
    #[doc(hidden)]
    pub fn binary<'a>(&self, rhs: impl Into<Operand<'a>>, op: BinOp) -> Result<Column> {
        self.arith_funded(rhs.into(), ArithOp::Bin(op), &MemoryBudget::tracked())
    }

    /// Bitwise complement (`~`), preserving boolean or integer dtype and validity.
    #[doc(hidden)]
    pub fn not(&self) -> Result<Column> {
        self.unary(UnaryOp::Not)
    }

    /// Cumulative sum (pandas `cumsum`, skipna), dtype-preserving (`bool` -> int64).
    #[doc(hidden)]
    pub fn cumsum(&self) -> Result<Column> {
        self.unary(UnaryOp::CumSum)
    }

    /// Cumulative maximum (pandas `cummax`), dtype-preserving (`bool` running OR).
    #[doc(hidden)]
    pub fn cummax(&self) -> Result<Column> {
        self.unary(UnaryOp::CumMax)
    }

    /// Cumulative minimum (pandas `cummin`), dtype-preserving (`bool` running AND).
    #[doc(hidden)]
    pub fn cummin(&self) -> Result<Column> {
        self.unary(UnaryOp::CumMin)
    }

    /// Cumulative product (pandas `cumprod`), dtype-preserving (`bool` -> int64).
    #[doc(hidden)]
    pub fn cumprod(&self) -> Result<Column> {
        self.unary(UnaryOp::CumProd)
    }

    /// Element-wise absolute value (pandas `abs`), dtype-preserving.
    #[doc(hidden)]
    pub fn abs(&self) -> Result<Column> {
        self.unary(UnaryOp::Abs)
    }

    /// Element-wise negation (unary `-`), dtype-preserving.
    #[doc(hidden)]
    pub fn neg(&self) -> Result<Column> {
        self.unary(UnaryOp::Neg)
    }

    /// Round to `decimals` places (pandas `round`), dtype-preserving.
    #[doc(hidden)]
    pub fn round(&self, decimals: i32) -> Result<Column> {
        self.unary(UnaryOp::Round { decimals })
    }

    /// Clamp to `[lower, upper]` (either bound optional), pandas `clip`.
    #[doc(hidden)]
    pub fn clip(&self, lower: Option<ClipBound>, upper: Option<ClipBound>) -> Result<Column> {
        self.unary(UnaryOp::Clip { lower, upper })
    }

    /// Shift values by `n` periods (pandas `shift`), dtype-preserving.
    #[doc(hidden)]
    pub fn shift(&self, n: isize) -> Result<Column> {
        self.unary(UnaryOp::Shift { n })
    }

    /// Compute `x[i] - x[i-n]`, or XOR for Boolean cells.
    #[doc(hidden)]
    pub fn diff(&self, n: isize) -> Result<Column> {
        self.unary(UnaryOp::Diff { n })
    }

    /// Forward-fill (`forward = true`) or backward-fill (`bfill`) missing cells.
    #[doc(hidden)]
    pub fn fill_dir(&self, forward: bool) -> Result<Column> {
        self.unary(UnaryOp::FillDir { forward })
    }

    /// Order-based rank (pandas `rank`, 1-based, missing -> `NaN`).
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
