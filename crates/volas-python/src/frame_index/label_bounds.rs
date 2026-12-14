//! Inclusive label slice bounds on ordered indexes.

use pyo3::prelude::*;
use pyo3::types::{PySlice, PyString};
use volas_core::{Index, IndexKind, Label, SliceBound};

use crate::errors::pyerr;

enum BoundKind {
    Open,
    Outside,
    Label(SliceBound),
}

impl BoundKind {
    fn label(&self) -> Option<&SliceBound> {
        match self {
            Self::Label(label) => Some(label),
            Self::Open | Self::Outside => None,
        }
    }
}

/// Resolve a label slice on an integer index (`Range`, `IntRange`, `Int64`) using exact
/// numeric bounds ([`volas_core::IntBound`]), without converting `i64` labels to `f64`
/// or calling `__index__` / `__float__` / comparison dunders. Error formatting is
/// deferred until the caller drops any live frame borrow.
pub(super) fn integer_label_slice<'py>(
    slice: &Bound<'py, PySlice>,
    index: &Index,
    reversed: bool,
) -> Result<(usize, usize), crate::array_like::DeferredError<'py>> {
    let kind = if matches!(index.kind(), IndexKind::Range { .. }) {
        "a range"
    } else {
        "an int64"
    };
    let bound = |obj: &Bound<'py, PyAny>| -> Result<Option<volas_core::IntBound>, crate::array_like::DeferredError<'py>> {
        if obj.is_none() {
            return Ok(None);
        }
        if crate::coerce::is_masked_numpy_scalar(obj)? {
            return Err(crate::convert::masked_label_error().into());
        }
        match crate::array_like::integer_index_label(obj)? {
            Some(crate::array_like::NumericLabel::Ordered(bound)) => Ok(Some(bound)),
            Some(crate::array_like::NumericLabel::Nan) => {
                Err(crate::array_like::DeferredError::MissingLabel(obj.clone()))
            }
            None => Err(crate::array_like::DeferredError::BadSliceBound {
                kind,
                obj: obj.clone(),
            }),
        }
    };
    let (lower, upper) = match reversed {
        true => (slice.getattr("stop")?, slice.getattr("start")?),
        false => (slice.getattr("start")?, slice.getattr("stop")?),
    };
    let lo = bound(&lower)?;
    let hi = bound(&upper)?;
    match index.numeric_label_slice(lo, hi).map_err(pyerr)? {
        volas_core::NumericSlice::Bounds(a, b) => Ok((a, b)),
        volas_core::NumericSlice::MissingBound { right } => {
            Err(crate::array_like::DeferredError::MissingSliceBound {
                obj: if right { upper } else { lower },
                right,
            })
        }
    }
}

/// The lower and upper bound of a string (`tz == None`) or datetime (`tz == Some`)
/// label slice (`None` for an open end; `reversed`, a negative step, makes `stop` the
/// lower one), each tagged with whether it was written as a string. A bound of an
/// incomparable type raises `TypeError` without calling `__index__`.
///
/// A string bound on a `DatetimeIndex` written as a partial date (`'2024-01'`,
/// `'2024-01-02 10'`, …) names a period, as pandas reads it: a start bound is the
/// period's first instant and a stop bound its last, so `df.loc['2024-01':'2024-02']`
/// holds both whole months ([`Tz::period_of_text`](volas_core::Tz::period_of_text)).
pub(super) fn label_bounds<'py>(
    index: &Index,
    slice: &Bound<'py, PySlice>,
    tz: Option<&volas_core::Tz>,
    reversed: bool,
) -> Result<(usize, usize), crate::array_like::DeferredError<'py>> {
    let bound = |obj: Bound<'py, PyAny>, stop: bool| -> Result<BoundKind, crate::array_like::DeferredError<'py>> {
        if obj.is_none() {
            return Ok(BoundKind::Open);
        }
        let text = obj.is_instance_of::<PyString>();
        let label = match tz {
            None => {
                if text {
                    Label::Str(obj.extract()?)
                } else {
                    return Err(crate::array_like::DeferredError::BadSliceBound {
                        kind: "a string",
                        obj,
                    });
                }
            }
            Some(tz) if text => {
                let raw = obj.extract::<String>()?;
                let parsed = tz
                    .period_of_text(&raw, volas_core::PeriodGranularity::Second)
                    .and_then(|period| match period {
                        Some((start, end)) => Ok(Some(if stop { end - 1 } else { start })),
                        None => {
                            let instant = volas_core::datetime::locate_ns_in_tz(&raw, tz)?;
                            Ok(if stop {
                                instant.slice_end_ns()
                            } else {
                                instant.slice_start_ns()
                            })
                        }
                    });
                let ns = match parsed {
                    Ok(Some(ns)) => ns,
                    Ok(None) => return Ok(BoundKind::Outside),
                    Err(err @ volas_core::VolasError::Value(_)) => {
                        return Err(crate::array_like::DeferredError::InvalidDatetimeSliceBound {
                            obj,
                            cause: pyerr(err),
                        });
                    }
                    Err(err) => return Err(pyerr(err).into()),
                };
                Label::I64(ns)
            }
            Some(tz) => match crate::convert::parse_ts_for_slice_bound(&obj, tz) {
                Ok(ns) => Label::I64(ns),
                Err(crate::convert::LabelBoundTsError::BadType) => {
                    return Err(crate::array_like::DeferredError::BadSliceBound {
                        kind: "a datetime",
                        obj,
                    });
                }
                Err(crate::convert::LabelBoundTsError::Other(e)) => return Err(e.into()),
            },
        };
        Ok(BoundKind::Label(if text {
            SliceBound::text(label)
        } else {
            SliceBound::exact(label)
        }))
    };
    let (lower, upper) = match reversed {
        true => (slice.getattr("stop")?, slice.getattr("start")?),
        false => (slice.getattr("start")?, slice.getattr("stop")?),
    };
    let (lower, upper) = (bound(lower, false)?, bound(upper, true)?);
    if matches!(lower, BoundKind::Outside) || matches!(upper, BoundKind::Outside) {
        return Ok((0, 0));
    }
    index.label_slice(lower.label(), upper.label()).map_err(pyerr).map_err(Into::into)
}
