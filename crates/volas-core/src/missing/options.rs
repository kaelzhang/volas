//! Missing-value policies and float fact metadata.

/// Policy controlling how valid floating-point `NaN` values are treated during computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NanPolicy {
    /// Propagate valid `NaN` values according to IEEE-754 arithmetic.
    Propagate,
    /// Ignore valid `NaN` values as if they were absent from the reduction or window.
    Omit,
    /// Reject valid `NaN` inputs with [`crate::VolasError::Value`].
    Raise,
}

impl NanPolicy {
    /// Parse a user-facing `nan_policy` string (`"propagate"`, `"omit"`, or `"raise"`).
    #[doc(hidden)]
    pub fn parse(value: &str) -> crate::Result<Self> {
        match value {
            "propagate" => Ok(Self::Propagate),
            "omit" => Ok(Self::Omit),
            "raise" => Ok(Self::Raise),
            _ => Err(crate::VolasError::Value(format!(
                "nan_policy must be 'propagate', 'omit' or 'raise', got {value:?}"
            ))),
        }
    }

    /// Canonical string representation (`"propagate"`, `"omit"`, or `"raise"`).
    #[doc(hidden)]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Propagate => "propagate",
            Self::Omit => "omit",
            Self::Raise => "raise",
        }
    }

    /// Stable numeric code for state-word encoding (`0` / `1` / `2`).
    #[doc(hidden)]
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::Propagate => 0,
            Self::Omit => 1,
            Self::Raise => 2,
        }
    }

    /// Decode a numeric code produced by [`Self::code`].
    #[doc(hidden)]
    #[inline]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Propagate),
            1 => Some(Self::Omit),
            2 => Some(Self::Raise),
            _ => None,
        }
    }
}

/// Canonical float key bits for grouping, deduplication, and rolling `nunique`:
/// all NaN payloads collapse to one canonical bit pattern, and `±0.0` collapse to `+0.0`.
#[inline]
pub fn float_key(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

/// Mode controlling whether floating-point `NaN` values are preserved or imported as missing (`NA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatNaNMode {
    /// Keep floating-point `NaN` as a valid (present) value.
    Preserve,
    /// Convert floating-point `NaN` to missing (`NA`) on import.
    AsNA,
}

impl FloatNaNMode {
    /// Whether an otherwise valid floating-point input becomes NA during import.
    #[doc(hidden)]
    #[inline]
    pub fn is_na(self, value: impl Into<f64>) -> bool {
        self == Self::AsNA && value.into().is_nan()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFacts {
    pub has_nan: bool,
    pub has_infinity: bool,
}
