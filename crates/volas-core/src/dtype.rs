//! Minimal dtype model for the OHLCV / numeric-time-series domain.

/// The logical data type of a [`crate::Column`].
///
/// Deliberately small (the OHLCV / numeric-time-series domain). Every dtype
/// tracks missing cells (`NA`) uniformly through its [`crate::Validity`] bitmap,
/// independent of present values (`NaN` in `F64` / `F32` is a present IEEE 754
/// floating-point value, distinct from missingness; `Datetime` stores `i64`
/// nanoseconds since the Unix epoch and tracks `NaT` in its [`crate::Validity`]
/// bitmap).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DType {
    /// 64-bit float (the OHLCV / indicator type).
    F64,
    /// 32-bit float (narrow storage).
    F32,
    /// Boolean (comparison / signal results).
    Bool,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer (narrow storage).
    I32,
    /// Datetime stored as i64 nanoseconds since the Unix epoch.
    Datetime,
    /// UTF-8 string. Reported as `str`, matching pandas 3.0's default string
    /// dtype (pandas <= 2.x called these columns `object`).
    Utf8,
}

impl DType {
    /// Every dtype variant — the single machine-readable source the dtype
    /// vocabulary of the Python-side test matrix is generated from: adding a variant
    /// here auto-extends that matrix.
    pub const ALL: [DType; 7] = [
        DType::F64,
        DType::F32,
        DType::Bool,
        DType::I64,
        DType::I32,
        DType::Datetime,
        DType::Utf8,
    ];

    /// A short, stable name for the dtype.
    #[doc(hidden)]
    pub fn name(&self) -> &'static str {
        match self {
            DType::F64 => "float64",
            DType::F32 => "float32",
            DType::Bool => "bool",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::Datetime => "datetime64[ns]",
            DType::Utf8 => "str",
        }
    }

    /// Look up a canonical dtype name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|dtype| dtype.name() == name)
    }

    /// Whether this is a floating-point dtype (for promotion).
    #[doc(hidden)]
    pub fn is_float(&self) -> bool {
        matches!(self, DType::F64 | DType::F32)
    }

    /// Whether this is a numeric dtype — the float and integer kinds (`F64` / `F32`
    /// / `I64` / `I32`), but **not** `Bool`. The single predicate the DataFrame
    /// numeric APIs (`round`, `describe`, `corr` / `cov`, `sem` / `skew` / `kurt`)
    /// and assignment coercion share, so narrow dtypes are never silently dropped.
    #[doc(hidden)]
    pub fn is_numeric(&self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::I64 | DType::I32)
    }

    /// Element width in bytes for fixed-width dtypes (`0` for variable-width `Utf8`).
    #[doc(hidden)]
    #[inline]
    pub const fn fixed_byte_width(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::Datetime => 8,
            DType::F32 | DType::I32 => 4,
            DType::Bool => 1,
            DType::Utf8 => 0,
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
