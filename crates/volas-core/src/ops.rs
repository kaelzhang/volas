//! Leaf operation and option enums shared across core modules without upward dependencies.

use std::cmp::Ordering;
use std::fmt;

use crate::{Result, VolasError};

/// A dtype-preserving binary arithmetic op for `Column::binary` (`+`, `-`, `*`).
/// True division is always float, so it is `Column::div`, not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
}

/// Element-wise arithmetic of a column with its right operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    /// A dtype-preserving `+ - *`.
    Bin(BinOp),
    /// True division.
    Div,
    /// Floor division.
    FloorDiv,
}

impl ArithOp {
    pub(crate) fn float_domain_name(self) -> &'static str {
        match self {
            Self::Bin(_) => "arithmetic",
            Self::Div => "`/`",
            Self::FloorDiv => "`//`",
        }
    }
}

/// A three-valued logical op for `Column::logical` (`&`, `|`, `^`, Kleene semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    /// Logical AND (a present `false` short-circuits to `false`).
    And,
    /// Logical OR (a present `true` short-circuits to `true`).
    Or,
    /// Logical XOR (missing if either operand is missing).
    Xor,
}

/// An element-wise comparison op (`==`, `!=`, `<`, `<=`, `>`, `>=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// IEEE comparison of valid inputs. Only `!=` holds when their order is undefined.
    #[inline]
    pub(crate) fn matches_optional(self, o: Option<Ordering>) -> bool {
        o.map_or(self == CmpOp::Ne, |o| self.matches(o))
    }

    /// Whether `ordering` (the result of comparing two **present** values)
    /// satisfies this op.
    pub fn matches(self, o: Ordering) -> bool {
        match self {
            CmpOp::Eq => o == Ordering::Equal,
            CmpOp::Ne => o != Ordering::Equal,
            CmpOp::Lt => o == Ordering::Less,
            CmpOp::Le => o != Ordering::Greater,
            CmpOp::Gt => o == Ordering::Greater,
            CmpOp::Ge => o != Ordering::Less,
        }
    }
}

/// Numeric clip bound with its integer origin preserved until the output dtype is known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClipBound {
    Integer(i64),
    Float(f64),
    /// The exact float64 encoding of an integer outside int64.
    WideInteger(f64),
}

impl fmt::Display for ClipBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(i) => i.fmt(f),
            Self::Float(x) | Self::WideInteger(x) => x.fmt(f),
        }
    }
}

/// How tied values share ranks (pandas `rank(method=)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMethod {
    /// Mean of the tied positions (pandas default).
    Average,
    /// Lowest tied position.
    Min,
    /// Highest tied position.
    Max,
    /// Distinct, in order of appearance.
    First,
    /// Ties share one rank; the next group is +1 (no gaps).
    Dense,
}

impl RankMethod {
    /// Parse a canonical rank method name (`"average"`, `"min"`, `"max"`, `"first"`, `"dense"`).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "average" => Ok(Self::Average),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "first" => Ok(Self::First),
            "dense" => Ok(Self::Dense),
            _ => Err(VolasError::Value(format!(
                "rank method must be 'average', 'min', 'max', 'first', or 'dense', got {name:?}"
            ))),
        }
    }
}

/// A self-contained element-wise or running operation a column applies to itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnaryOp {
    Abs,
    Neg,
    Not,
    Round { decimals: i32 },
    CumSum,
    CumProd,
    CumMax,
    CumMin,
    Clip { lower: Option<ClipBound>, upper: Option<ClipBound> },
    Diff { n: isize },
    Shift { n: isize },
    FillDir { forward: bool },
    Rank { method: RankMethod, ascending: bool, pct: bool },
    /// The boolean mask of present (`present = true`) or missing cells.
    NaMask { present: bool },
}

/// Element-wise floating-point math transform (returns `F64`, preserving validity).
///
/// Out-of-domain inputs (e.g. `Sqrt` of a negative, `Asin`/`Acos` outside `[-1, 1]`,
/// `Ln`/`Log2`/`Log10` of a negative) yield `NaN`, matching IEEE 754 and TA-Lib.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryFloatOp {
    Acos,
    Asin,
    Atan,
    Ceil,
    Cos,
    Cosh,
    Exp,
    Floor,
    Ln,
    Log2,
    Log10,
    Sin,
    Sinh,
    Sqrt,
    Tan,
    Tanh,
    Trunc,
}

impl UnaryFloatOp {
    /// Apply this scalar float transform to a single `f64` value.
    #[inline]
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Self::Acos => x.acos(),
            Self::Asin => x.asin(),
            Self::Atan => x.atan(),
            Self::Ceil => x.ceil(),
            Self::Cos => x.cos(),
            Self::Cosh => x.cosh(),
            Self::Exp => x.exp(),
            Self::Floor => x.floor(),
            Self::Ln => x.ln(),
            Self::Log2 => x.log2(),
            Self::Log10 => x.log10(),
            Self::Sin => x.sin(),
            Self::Sinh => x.sinh(),
            Self::Sqrt => x.sqrt(),
            Self::Tan => x.tan(),
            Self::Tanh => x.tanh(),
            Self::Trunc => x.trunc(),
        }
    }
}
