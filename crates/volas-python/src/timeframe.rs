//! `volas.TimeFrame` + the time-frame / aggregator resolvers shared by the
//! tf-aware DataFrame (`time_frame` constructor arg, `cumulate`).

use pyo3::prelude::*;
use pyo3::types::PyDict;

use volas_time::{Agg, AggSpec, TimeFrame};

use crate::pyerr;

/// ``volas.TimeFrame`` — an OHLCV sampling period.
///
/// Pass a predefined class constant as the ``time_frame`` argument to
/// ``volas.DataFrame(..., time_frame=...)`` or ``df.cumulate(...)``:
/// ``s1``, ``m1``, ``m3``, ``m5``, ``m15``,
/// ``m30``, ``H1``, ``H2``, ``H4``, ``H6``, ``H8``, ``H12``, ``D1``, ``D3``,
/// ``W1``, ``M1``, ``Y1`` (label strings like ``'5m'`` / ``'1d'`` also work).
///
/// For streaming updates, feed new fine-grained bars to the resulting frame
/// with ``df.append(...)``.
///
/// Usage::
///
///     df.cumulate(volas.TimeFrame.D1)   # daily bars
///     df.cumulate('15m')                # same idea, by label
#[pyclass(name = "TimeFrame", module = "volas_rs")]
#[derive(Clone)]
pub struct PyTimeFrame {
    inner: TimeFrame,
}

/// What a time frame reduces to: `(getattr, (TimeFrame, name))`.
type Reduced<'py> = (Bound<'py, PyAny>, (Bound<'py, pyo3::types::PyType>, &'static str));

#[pymethods]
#[allow(non_snake_case)]
impl PyTimeFrame {
    fn __str__(&self) -> String {
        self.inner.label().to_string()
    }
    /// `pickle` / `copy` support: a time frame is the class attribute of its name, so
    /// it reduces to `getattr(TimeFrame, name)` — the same object back.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let getattr = slf.py().import("builtins")?.getattr("getattr")?;
        Ok((getattr, (slf.get_type(), slf.borrow().attribute())))
    }

    /// The class attribute that is this frame (`TimeFrame.D1`): a Python expression
    /// evaluating to it.
    fn __repr__(&self) -> String {
        format!("TimeFrame.{}", self.attribute())
    }
    #[classattr]
    fn s1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Sec1,
        }
    }
    #[classattr]
    fn m1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Min1,
        }
    }
    #[classattr]
    fn m3() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Min3,
        }
    }
    #[classattr]
    fn m5() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Min5,
        }
    }
    #[classattr]
    fn m15() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Min15,
        }
    }
    #[classattr]
    fn m30() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Min30,
        }
    }
    #[classattr]
    fn H1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour1,
        }
    }
    #[classattr]
    fn H2() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour2,
        }
    }
    #[classattr]
    fn H4() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour4,
        }
    }
    #[classattr]
    fn H6() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour6,
        }
    }
    #[classattr]
    fn H8() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour8,
        }
    }
    #[classattr]
    fn H12() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Hour12,
        }
    }
    #[classattr]
    fn D1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Day1,
        }
    }
    #[classattr]
    fn D3() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Day3,
        }
    }
    #[classattr]
    fn W1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Week1,
        }
    }
    #[classattr]
    fn M1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Month1,
        }
    }
    #[classattr]
    fn Y1() -> PyTimeFrame {
        PyTimeFrame {
            inner: TimeFrame::Year1,
        }
    }
}

impl PyTimeFrame {
    /// The name of the class attribute holding this frame (see the `#[classattr]`s).
    pub(crate) fn attribute(&self) -> &'static str {
        match self.inner {
            TimeFrame::Sec1 => "s1",
            TimeFrame::Min1 => "m1",
            TimeFrame::Min3 => "m3",
            TimeFrame::Min5 => "m5",
            TimeFrame::Min15 => "m15",
            TimeFrame::Min30 => "m30",
            TimeFrame::Hour1 => "H1",
            TimeFrame::Hour2 => "H2",
            TimeFrame::Hour4 => "H4",
            TimeFrame::Hour6 => "H6",
            TimeFrame::Hour8 => "H8",
            TimeFrame::Hour12 => "H12",
            TimeFrame::Day1 => "D1",
            TimeFrame::Day3 => "D3",
            TimeFrame::Week1 => "W1",
            TimeFrame::Month1 => "M1",
            TimeFrame::Year1 => "Y1",
        }
    }
}

/// Resolve a `TimeFrame` from a `PyTimeFrame` or a label string.
pub(crate) fn resolve_time_frame(obj: &Bound<'_, PyAny>) -> PyResult<TimeFrame> {
    if let Ok(tf) = obj.extract::<PyRef<PyTimeFrame>>() {
        return Ok(tf.inner);
    }
    if let Ok(s) = obj.extract::<String>() {
        return TimeFrame::from_label(&s).map_err(pyerr);
    }
    Err(crate::errors::type_err(
        "time_frame must be a TimeFrame or a label string like '5m'",
    ))
}

/// Build an aggregation spec from the OHLCV defaults plus optional overrides
/// (`{'volume': 'sum', 'open': 'first', ...}`).
/// Build the aggregation spec, validating that every cumulator key
/// names an existing column when the target frame's names are known — a
/// misspelled key would otherwise be SILENTLY ignored, leaving the user
/// convinced they overrode an aggregation they did not.
/// Record a column key in `seen`, rejecting two distinct dict keys that alias
/// the same column position.
pub(crate) fn record_unique_column_key(
    seen: &mut volas_core::SeededHashMap<usize, String>,
    pos: usize,
    key: String,
    actual: &str,
    op: &str,
) -> PyResult<()> {
    if let Some(prev) = seen.insert(pos, key) {
        let current = seen.get(&pos).expect("just inserted");
        return Err(crate::errors::val_err(format!(
            "{op}: conflicting keys {prev:?} and {current:?} both name column {actual:?}"
        )));
    }
    Ok(())
}

pub(crate) fn build_agg_spec_for(
    cumulators: Option<&Bound<'_, PyDict>>,
    frame: &volas_core::DataFrame,
    is_computed: impl Fn(&str) -> bool,
) -> PyResult<AggSpec> {
    let mut spec = AggSpec::ohlcv();
    if let Some(dict) = cumulators {
        let items = crate::sequence::dict_items(dict);
        let mut seen: volas_core::SeededHashMap<usize, String> =
            volas_core::SeededHashMap::with_capacity_and_hasher(items.len(), Default::default());
        for entry in items {
            let (k, v) = entry?;
            let name: String = k.extract()?;
            let pos = require_cumulator_column(&name, crate::frame::PyDataFrame::column_position(frame, &name).ok())?;
            let actual = frame.names()[pos].as_str();
            admit_cumulator_column(&name, is_computed(actual))?;
            record_unique_column_key(&mut seen, pos, name, actual, "cumulators")?;
            let agg_name: String = v.extract().map_err(|_| {
                crate::errors::type_err("cumulator values must be aggregator names like 'sum'")
            })?;
            spec.set(actual.to_string(), Agg::from_name(&agg_name).map_err(pyerr)?);
        }
    }
    Ok(spec)
}

pub(crate) fn require_cumulator_column(name: &str, position: Option<usize>) -> PyResult<usize> {
    position.ok_or_else(|| {
        crate::errors::val_err(format!("cumulators: column {name:?} does not exist in the frame"))
    })
}

pub(crate) fn admit_cumulator_column(name: &str, is_cached: bool) -> PyResult<()> {
    if is_cached {
        return Err(crate::errors::val_err(format!(
            "cumulators: {name:?} names a cached directive column"
        )));
    }
    Ok(())
}
