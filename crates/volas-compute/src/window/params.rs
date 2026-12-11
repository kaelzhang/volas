//! Parameter domains owned by the published window helpers.
use std::fmt;

use volas_core::{QuantileInterpolation, RankMethod};

/// Invalid window-helper input, rejected before the kernel reads any rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowError {
    Window,
    MinPeriods,
    Alpha,
    DecaySpec(&'static str),
    Quantile,
    Rank(String),
    Shape,
    Padding,
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Window => f.write_str("rolling window must be >= 1"),
            Self::MinPeriods => f.write_str("min_periods must be <= window"),
            Self::Alpha => f.write_str("ewm alpha must satisfy 0 < alpha <= 1"),
            Self::DecaySpec(message) => f.write_str(message),
            Self::Quantile => f.write_str("quantile q must be in [0, 1]"),
            Self::Rank(s) => write!(
                f,
                "rank method must be 'average', 'min' or 'max', got {s:?}"
            ),
            Self::Shape => f.write_str("window inputs must have equal lengths"),
            Self::Padding => {
                f.write_str("rank data_len must describe the data before trailing padding")
            }
        }
    }
}
impl std::error::Error for WindowError {}

/// Check the rolling geometry; `usize::MAX` denotes expanding.
pub fn validate_window(window: usize, min_periods: usize) -> Result<(), WindowError> {
    if window == 0 {
        return Err(WindowError::Window);
    }
    if min_periods > window {
        return Err(WindowError::MinPeriods);
    }
    Ok(())
}

/// Check the resolved decay, including a decay supplied through another spelling.
pub fn validate_alpha(alpha: f64) -> Result<(), WindowError> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(WindowError::Alpha);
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
) -> std::result::Result<f64, WindowError> {
    let given = [
        com.is_some(),
        span.is_some(),
        halflife.is_some(),
        alpha.is_some(),
    ];
    if given.iter().filter(|&&g| g).count() != 1 {
        return Err(WindowError::DecaySpec(
            "ewm requires exactly one of com / span / halflife / alpha",
        ));
    }
    if let Some(c) = com {
        if !(c >= 0.0 && c.is_finite()) {
            return Err(WindowError::DecaySpec("ewm com must be finite and >= 0"));
        }
        return Ok(1.0 / (1.0 + c));
    }
    if let Some(s) = span {
        if !(s >= 1.0 && s.is_finite()) {
            return Err(WindowError::DecaySpec("ewm span must be finite and >= 1"));
        }
        return Ok(2.0 / (s + 1.0));
    }
    if let Some(h) = halflife {
        if !(h > 0.0 && h.is_finite()) {
            return Err(WindowError::DecaySpec(
                "ewm halflife must be finite and > 0",
            ));
        }
        return Ok(-(-(2.0f64.ln()) / h).exp_m1());
    }
    let a = alpha.expect("exactly one spelling is set");
    validate_alpha(a)?;
    Ok(a)
}

pub(super) fn validate_pair(x: &[f64], y: &[f64]) -> Result<(), WindowError> {
    if x.len() != y.len() {
        return Err(WindowError::Shape);
    }
    Ok(())
}

/// Validate the quantile arguments independently of the data.
pub fn validate_quantile(
    q: f64,
    _interpolation: QuantileInterpolation,
) -> std::result::Result<(), WindowError> {
    volas_core::validate_quantile(q).map_err(|_| WindowError::Quantile)
}

/// Validate the rank arguments independently of the data.
/// Rolling rank supports only `Average`, `Min`, and `Max`; `First` and `Dense` are rejected.
pub fn validate_rank(method: RankMethod) -> std::result::Result<(), WindowError> {
    match method {
        RankMethod::Average | RankMethod::Min | RankMethod::Max => Ok(()),
        RankMethod::First => Err(WindowError::Rank("first".into())),
        RankMethod::Dense => Err(WindowError::Rank("dense".into())),
    }
}
