//! Missing-value policies, clock modes, indicator options, and float fact metadata.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NanPolicy {
    Propagate,
    Omit,
    Raise,
}

impl NanPolicy {
    /// Parse a user-facing `nan_policy` string (`"propagate"`, `"omit"`, or `"raise"`).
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
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Propagate => "propagate",
            Self::Omit => "omit",
            Self::Raise => "raise",
        }
    }

    /// Stable numeric code for state-word encoding (`0` / `1` / `2`).
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::Propagate => 0,
            Self::Omit => 1,
            Self::Raise => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clock {
    Observations,
    Positions,
}

impl Clock {
    /// Stable numeric code for state-word encoding (`0` = observations, `1` = positions).
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::Observations => 0,
            Self::Positions => 1,
        }
    }

    /// Canonical state-serialization name (`"observations"` or `"positions"`).
    /// Note: the public `window_basis` parameter uses `"rows"` for [`Clock::Positions`].
    #[inline]
    pub const fn state_name(self) -> &'static str {
        match self {
            Self::Observations => "observations",
            Self::Positions => "positions",
        }
    }

    /// Parse a state-serialization name produced by [`Self::state_name`].
    #[inline]
    pub fn parse_state_name(value: &str) -> Option<Self> {
        match value {
            "observations" => Some(Self::Observations),
            "positions" => Some(Self::Positions),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndicatorOptions {
    pub nan_policy: NanPolicy,
    pub recursive_clock: Clock,
    pub window_clock: Clock,
}

impl Default for IndicatorOptions {
    fn default() -> Self {
        Self { nan_policy: NanPolicy::Propagate, recursive_clock: Clock::Observations, window_clock: Clock::Observations }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatNaNMode {
    Preserve,
    AsNA,
}

impl FloatNaNMode {
    /// Whether an otherwise valid floating-point input becomes NA during import.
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
