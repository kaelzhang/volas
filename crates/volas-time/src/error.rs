//! Domain errors for time-frame alignment, coarsening, aggregation, and forming bars.

use volas_core::VolasError;

use crate::time_frame::TimeFrame;

/// A failed time-grid, coarsening, forming-bar, or aggregation operation.
#[derive(Debug, Clone, PartialEq)]
pub enum TimeError {
    Core(VolasError),
    MissingOverrideColumn { column: String },
    LabelOffGrid { interval: TimeFrame, label: String },
    CoarsenIncompatible { from: TimeFrame, to: TimeFrame },
    InvalidFormingBar(String),
}

impl std::fmt::Display for TimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Core(error) => std::fmt::Display::fmt(error, f),
            Self::MissingOverrideColumn { column } => {
                write!(f, "aggregation spec: column {column:?} is not in the input frame")
            }
            Self::LabelOffGrid { interval, label } => write!(
                f,
                "time_frame {}: label {label} is not a period start",
                interval.label(),
            ),
            Self::CoarsenIncompatible { from, to } => write!(
                f,
                "cannot cumulate {} -> {}: the target is not a whole multiple of the source frame",
                from.label(),
                to.label(),
            ),
            Self::InvalidFormingBar(detail) => {
                write!(f, "invalid forming bar: {detail}")
            }
        }
    }
}

impl std::error::Error for TimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(error) => Some(error),
            _ => None,
        }
    }
}

impl From<VolasError> for TimeError {
    fn from(error: VolasError) -> Self {
        Self::Core(error)
    }
}
