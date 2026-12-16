//! Bound command argument values and bare-command lookup owned by `spec`.

use volas_time::TimeFrame;

/// A bound argument value: the result of parsing a raw token once against its
/// spec bound (or taking the spec default). The variant is fixed per argument
/// position by the command spec, so the typed accessors are infallible at the
/// dispatch / lookback boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum ArgValue {
    /// A window / period / count / matype selector (`ArgBound::IntMin` / `IntRange`).
    Usize(usize),
    /// A signed integer (`ArgBound::OneOfI64` / `I64Min`): a direction, trading-day count.
    I64(i64),
    /// A finite float (`ArgBound::Finite` / `FloatMin` / `FloatGt` / `FloatRange`).
    F64(f64),
    /// A bar time frame (`ArgBound::TimeFrame`), parsed by [`TimeFrame::from_label`].
    TimeFrame(TimeFrame),
}

impl ArgValue {
    /// Extract a `usize` argument. The spec bound fixed this position's variant,
    /// so a mismatch is a spec/dispatch disagreement, never user input.
    pub fn as_usize(&self) -> usize {
        match self {
            ArgValue::Usize(v) => *v,
            _ => unreachable!("argument is not a usize: {self:?}"), // LCOV_EXCL_LINE
        }
    }

    /// Extract an `i64` argument.
    pub fn as_i64(&self) -> i64 {
        match self {
            ArgValue::I64(v) => *v,
            _ => unreachable!("argument is not an i64: {self:?}"), // LCOV_EXCL_LINE
        }
    }

    /// Extract an `f64` argument.
    pub fn as_f64(&self) -> f64 {
        match self {
            ArgValue::F64(v) => *v,
            _ => unreachable!("argument is not an f64: {self:?}"), // LCOV_EXCL_LINE
        }
    }

    /// Extract a time-frame argument.
    pub fn as_time_frame(&self) -> TimeFrame {
        match self {
            ArgValue::TimeFrame(v) => *v,
            _ => unreachable!("argument is not a time frame: {self:?}"), // LCOV_EXCL_LINE
        }
    }

    /// The canonical source token for this value, used by `stringify`. Integers
    /// render without a decimal point; floats keep their natural form.
    pub fn to_token(&self) -> String {
        match self {
            ArgValue::Usize(v) => v.to_string(),
            ArgValue::I64(v) => v.to_string(),
            ArgValue::F64(v) => number_token(*v),
            ArgValue::TimeFrame(v) => v.label().to_string(),
        }
    }
}

/// Canonical source token for a float scalar or argument value: an exact finite
/// whole number is its exact integer digits without a decimal point (`2`,
/// `100000000000000000000`, never a saturated integer cast nor a shortened form the
/// exact integer reading would reject), any other value its shortest decimal form.
pub(crate) fn number_token(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v}")
    }
}

/// Whether `name` written bare (no colon, no arguments) is a built-in command it can
/// run as: every argument has a default and every input a default column (`repeat`,
/// whose input is a required `@` operand, cannot run bare).
pub fn is_bare_command(name: &str) -> bool {
    super::command_spec(&super::normalize(name), None).is_some_and(|spec| spec.usable_bare())
}
