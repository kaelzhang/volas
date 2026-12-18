//! Parameter domains owned by the published window helpers.
use std::fmt;

use volas_core::{RankMethod, Result, VolasError};

/// Invalid window-helper input, rejected before the kernel reads any rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WindowError {
    /// `min_periods` exceeded `window`.
    MinPeriods,
    /// EWM `alpha` was outside `(0, 1]`.
    Alpha,
    /// Invalid or ambiguous EWM decay specification (`com`, `span`, `halflife`, or `alpha`).
    DecaySpec(&'static str),
    /// Quantile `q` was outside `[0, 1]` or `NaN`.
    Quantile,
    /// Unsupported rolling rank method name.
    Rank(String),
    /// Paired window inputs had different lengths.
    Shape,
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MinPeriods => f.write_str("min_periods must be <= window"),
            Self::Alpha => f.write_str("ewm alpha must satisfy 0 < alpha <= 1"),
            Self::DecaySpec(message) => f.write_str(message),
            Self::Quantile => f.write_str("quantile q must be in [0, 1]"),
            Self::Rank(s) => write!(
                f,
                "rank method must be 'average', 'min' or 'max', got {s:?}"
            ),
            Self::Shape => f.write_str("window inputs must have equal lengths"),
        }
    }
}
impl std::error::Error for WindowError {}

impl From<WindowError> for VolasError {
    fn from(error: WindowError) -> Self {
        VolasError::Value(error.to_string())
    }
}

/// Check the rolling geometry; `usize::MAX` denotes expanding.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `window == 0` or `min_periods > window`.
pub fn validate_window(window: usize, min_periods: usize) -> Result<()> {
    crate::params::validate_period(window)?;
    if min_periods > window {
        return Err(WindowError::MinPeriods.into());
    }
    Ok(())
}

/// Check typed rolling / expanding geometry.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if a fixed span is `0` or `min_periods` exceeds it.
pub(crate) fn validate_span(span: crate::WindowSpan, min_periods: crate::ObsCount) -> Result<()> {
    match span {
        crate::WindowSpan::Fixed(crate::RowSpan(window)) => validate_window(window, min_periods.0),
        crate::WindowSpan::Expanding => Ok(()),
    }
}

/// Check the resolved decay, including a decay supplied through another spelling.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `alpha` is not in `(0, 1]`.
pub fn validate_alpha(alpha: f64) -> Result<()> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(WindowError::Alpha.into());
    }
    Ok(())
}

/// Resolve an exponentially weighted decay factor from exactly one of
/// `com`, `span`, `halflife`, or `alpha`.
pub fn resolve_alpha(
    com: Option<f64>,
    span: Option<f64>,
    halflife: Option<f64>,
    alpha: Option<f64>,
) -> Result<f64> {
    let given = [
        com.is_some(),
        span.is_some(),
        halflife.is_some(),
        alpha.is_some(),
    ];
    if given.iter().filter(|&&g| g).count() != 1 {
        return Err(WindowError::DecaySpec(
            "ewm requires exactly one of com / span / halflife / alpha",
        )
        .into());
    }
    if let Some(c) = com {
        if !(c >= 0.0 && c.is_finite()) {
            return Err(WindowError::DecaySpec("ewm com must be finite and >= 0").into());
        }
        return Ok(1.0 / (1.0 + c));
    }
    if let Some(s) = span {
        if !(s >= 1.0 && s.is_finite()) {
            return Err(WindowError::DecaySpec("ewm span must be finite and >= 1").into());
        }
        return Ok(2.0 / (s + 1.0));
    }
    if let Some(h) = halflife {
        if !(h > 0.0 && h.is_finite()) {
            return Err(WindowError::DecaySpec(
                "ewm halflife must be finite and > 0",
            )
            .into());
        }
        return Ok(-(-(2.0f64.ln()) / h).exp_m1());
    }
    let a = alpha.expect("exactly one spelling is set");
    validate_alpha(a)?;
    Ok(a)
}

pub(super) fn validate_pair(x: &[f64], y: &[f64]) -> Result<()> {
    if x.len() != y.len() {
        return Err(WindowError::Shape.into());
    }
    Ok(())
}

/// Validate the quantile arguments independently of the data.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `q` is outside `[0, 1]` or `NaN`.
pub fn validate_quantile(q: f64) -> Result<()> {
    volas_numeric::validate_quantile(q).map_err(|_| WindowError::Quantile.into())
}

/// Validate the rank arguments independently of the data.
/// Rolling rank supports only `Average`, `Min`, and `Max`; `First` and `Dense` are rejected.
///
/// # Errors
///
/// Returns [`VolasError::Value`] if `method` is [`RankMethod::First`] or [`RankMethod::Dense`].
pub fn validate_rank(method: RankMethod) -> Result<()> {
    match method {
        RankMethod::Average | RankMethod::Min | RankMethod::Max => Ok(()),
        RankMethod::First => Err(WindowError::Rank("first".into()).into()),
        RankMethod::Dense => Err(WindowError::Rank("dense".into()).into()),
    }
}

pub(super) fn padded_len(rows: usize, forward: usize) -> Result<usize> {
    rows.checked_add(forward)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("centered window"))
}
