//! Inclusive label slice bounds on ordered indexes.

use pyo3::prelude::*;
use pyo3::types::{PySlice, PyString};
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::{Index, IndexKind, Label, SliceBound};

use super::{as_bool_mask, selection_positions, slice_step, stepped, HeldVec, Labels, RowAxis, RowSel};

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

/// Resolve a one-dimensional sequence of row labels (list, tuple, 1-D ndarray,
/// `Series`, pandas `Index`, `range`, ...) to row positions. Returns `None` for
/// text, bytes, non-sequences, and arrays whose rank is not 1 (0-D scalars and
/// 2-D+ arrays).
fn label_sequence_positions<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
    budget: &mut MemoryBudget,
) -> Result<Option<HeldVec<usize>>, crate::array_like::DeferredError<'py>> {
    if !crate::sequence::is_sequence(sel)? {
        return Ok(None);
    }
    let mut pending: Option<crate::array_like::DeferredError<'py>> = None;
    let mut res = budget.try_reserve(0, "row labels").map_err(pyerr)?;
    let positions = crate::sequence::sequence_with_funded(
        sel,
        "row labels",
        &mut res,
        budget,
        |item| match labels.locate(&item) {
            Ok(pos) => Ok(std::ops::ControlFlow::Continue(Some(pos))),
            Err(err) => {
                pending = Some(err);
                Ok(std::ops::ControlFlow::Break(()))
            }
        },
    )?;
    if let Some(err) = pending {
        return Err(err);
    }
    match positions {
        Some(raw) => Ok(Some(HeldVec::try_from_reservation(raw, res).map_err(pyerr)?)),
        None => Ok(None),
    }
}

/// Resolve a `loc` row selector over `labels`: a single label reduces the axis
/// (`RowAxis::One`); a label slice, a year / month string (its period), any 1-D
/// label sequence or a boolean mask keeps it (`RowAxis::Rows`).
pub(crate) fn loc_row_axis_labels<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
    height: usize,
    writing: bool,
    budget: &mut MemoryBudget,
) -> Result<RowAxis, crate::array_like::DeferredError<'py>> {
    if let Ok(slice) = sel.cast::<PySlice>() {
        return Ok(RowAxis::Rows(label_rows(&*labels.index_in(budget)?, slice)?));
    }
    if let Some(positions) = as_bool_mask(sel, height, "row", writing, budget, |scope| labels.index_in(scope))? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(positions) = label_sequence_positions(sel, labels, budget)? {
        return Ok(RowAxis::Rows(RowSel::Positions(positions)));
    }
    if let Some(period) = period_rows(sel, labels, budget)? {
        return Ok(RowAxis::Rows(period));
    }
    Ok(RowAxis::One(labels.locate(sel)?))
}

/// Resolve a `loc` row selector (bool-mask / label-slice / label / 1-D label
/// sequence) to row positions.
pub(crate) fn loc_positions<'py>(
    sel: &Bound<'py, PyAny>,
    labels: &Labels<'_>,
    height: usize,
    budget: &mut MemoryBudget,
) -> Result<HeldVec<usize>, crate::array_like::DeferredError<'py>> {
    let row = loc_row_axis_labels(sel, labels, height, true, budget)?;
    Ok(selection_positions(row, budget)?)
}

/// The rows a year or a month string selects among `labels` on a datetime index — its
/// whole period (pandas partial-string indexing), as positions among them; `None` for
/// any other key. A period no row falls in is a `KeyError`. The one reading of a period
/// key, for every `.loc` read and write.
pub(crate) fn period_rows(
    key: &Bound<'_, PyAny>, labels: &Labels<'_>, budget: &mut MemoryBudget,
) -> PyResult<Option<RowSel>> {
    let Ok(text) = key.extract::<String>() else {
        return Ok(None);
    };
    let IndexKind::Datetime(stamps, tz) = labels.index.kind() else {
        return Ok(None);
    };
    let Some((lo, hi)) = tz
        .period_of_text(&text, volas_core::PeriodGranularity::YearMonth)
        .map_err(pyerr)?
    else {
        return Ok(None);
    };
    let slice = &stamps.as_slice()[labels.rows.clone()];
    if labels.index.is_strict_datetime() {
        let start = slice.partition_point(|&ns| ns < lo);
        let end = slice.partition_point(|&ns| ns < hi);
        if start == end {
            return Err(pyerr(volas_core::VolasError::Key(format!("label {text:?} not found"))));
        }
        return Ok(Some(RowSel::range(start, end)));
    }
    let count = slice.iter().filter(|&&ns| ns >= lo && ns < hi).count();
    if count == 0 {
        return Err(pyerr(volas_core::VolasError::Key(format!("label {text:?} not found"))));
    }
    let mut res = budget.try_reserve(0, "period row positions").map_err(pyerr)?;
    let mut positions =
        try_alloc_exact_vec::<usize>(count, &mut res, "period row positions").map_err(pyerr)?;
    for (i, &ns) in slice.iter().enumerate() {
        if ns >= lo && ns < hi {
            positions.push(i);
        }
    }
    Ok(Some(RowSel::Positions(
        HeldVec::try_from_reservation(positions, res).map_err(pyerr)?,
    )))
}

/// The rows a label slice (`df.loc[lo:hi:step]`, both bounds inclusive) selects — the
/// one owner of label-slice semantics, for every `.loc` form and `df['a':'b']`. A
/// negative step reads the slice from its far end: `start` is then the upper bound.
pub(crate) fn label_rows<'py>(
    index: &Index,
    slice: &Bound<'py, PySlice>,
) -> Result<RowSel, crate::array_like::DeferredError<'py>> {
    let step = slice_step(slice)?;
    let (a, b) = match index.kind() {
        IndexKind::Range { .. } | IndexKind::IntRange(_) | IndexKind::Int64(_) => {
            integer_label_slice(slice, index, step < 0)?
        }
        IndexKind::Str(_) => label_bounds(index, slice, None, step < 0)?,
        IndexKind::Datetime(_, tz) => label_bounds(index, slice, Some(tz), step < 0)?,
    };
    Ok(RowSel::Stride(stepped(a, b, step)))
}
