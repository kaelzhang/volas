//! Clock modes and indicator options owned by the compute layer.

use volas_core::NanPolicy;

/// Time-progression basis for rolling windows and recursive indicators across missing rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clock {
    /// Advance only on present (non-missing) observations; missing rows preserve state.
    Observations,
    /// Advance on every row position, including missing rows.
    Positions,
}

impl Clock {
    /// Stable numeric code for state-word encoding (`0` = observations, `1` = positions).
    #[doc(hidden)]
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::Observations => 0,
            Self::Positions => 1,
        }
    }

    /// Decode a numeric code produced by [`Self::code`].
    #[doc(hidden)]
    #[inline]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Observations),
            1 => Some(Self::Positions),
            _ => None,
        }
    }

    /// Canonical state-serialization name (`"observations"` or `"positions"`).
    /// Note: the public `window_basis` parameter uses `"rows"` for [`Clock::Positions`].
    #[doc(hidden)]
    #[inline]
    pub const fn state_name(self) -> &'static str {
        match self {
            Self::Observations => "observations",
            Self::Positions => "positions",
        }
    }

    /// Parse a state-serialization name produced by [`Self::state_name`].
    #[doc(hidden)]
    #[inline]
    pub fn parse_state_name(value: &str) -> Option<Self> {
        match value {
            "observations" => Some(Self::Observations),
            "positions" => Some(Self::Positions),
            _ => None,
        }
    }
}

/// Execution options governing NaN handling and clock progression for indicators and directives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndicatorOptions {
    /// How valid floating-point `NaN` values are handled during evaluation.
    pub nan_policy: NanPolicy,
    /// Clock basis used by recursive indicator states across missing rows.
    pub recursive_clock: Clock,
    /// Clock basis used by fixed-window indicator operations across missing rows.
    pub window_clock: Clock,
}

impl Default for IndicatorOptions {
    fn default() -> Self {
        Self {
            nan_policy: NanPolicy::Propagate,
            recursive_clock: Clock::Observations,
            window_clock: Clock::Observations,
        }
    }
}
