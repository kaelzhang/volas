//! The arguments every `Series` / `DataFrame` reduction (`sum`, `mean`, `min`, …)
//! takes: the `axis` it reduces over, and the arguments NumPy's reduction functions
//! pass when they hand a non-array to the method of the same name (`np.sum(df)` calls
//! `df.sum(axis=None, out=None)`, `np.mean(df)` adds `dtype=None`, a `keepdims` the
//! caller gave is passed on). The one rule (pandas 3's): `axis` is `0` (down the index:
//! a frame reduces each column) or `None` (every cell to one scalar, where pandas
//! defines it); `dtype` / `out` are `None` and `keepdims` is `False` — a reduction
//! returns a new scalar or Series in its own dtype, so any other value raises rather
//! than being silently ignored.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[allow(unused_imports)]
use crate::*;

/// The `axis` argument of a reduction as given: read without judging it, so the
/// error for an axis the object cannot reduce over names the object and the method
/// ([`over`]).
pub(crate) enum Axis {
    /// `None`: every cell.
    Cells,
    /// `0`: down the index (each column of a frame; a Series' one column).
    Index,
    /// `1`: across the columns.
    Columns,
    /// Anything else (its `repr`).
    Unknown(String),
}

impl<'py> FromPyObject<'_, 'py> for Axis {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if ob.is_none() {
            return Ok(Axis::Cells);
        }
        // Text axis names are unsupported and retain the method-specific diagnostic.
        if !ob.is_instance_of::<pyo3::types::PyString>() {
            let integer = crate::convert::integer_argument(&ob, "axis")?;
            match applies(integer.extract::<i64>())? {
                Some(0) => return Ok(Axis::Index),
                Some(1) => return Ok(Axis::Columns),
                _ => {}
            }
        }
        Ok(Axis::Unknown(ob.repr()?.to_string()))
    }
}

/// What a reduction reduces over.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Over {
    /// Each column (a Series: its one column).
    EachColumn,
    /// Every cell of a frame, to one scalar.
    EveryCell,
}

/// The object a reduction is a method of.
#[derive(Clone, Copy)]
pub(crate) enum Of {
    Series,
    /// A frame; `every_cell` when the reduction is defined over every cell (pandas 3
    /// refuses `axis=None` for `count`, `nunique`, `idxmax`, `idxmin`, `quantile`).
    DataFrame { every_cell: bool },
}

/// The NumPy arguments a reduction is given (`None` where it takes no such argument).
#[derive(Clone, Copy, Default)]
pub(crate) struct NumpyArgs<'a, 'py> {
    pub(crate) dtype: Option<&'a Bound<'py, PyAny>>,
    pub(crate) out: Option<&'a Bound<'py, PyAny>>,
    pub(crate) keepdims: bool,
}

/// What reduction `name` of `of` reduces over for `axis`, after checking the NumPy
/// arguments (the module rule).
pub(crate) fn over(of: Of, name: &str, axis: &Axis, numpy: NumpyArgs<'_, '_>) -> PyResult<Over> {
    let owner = match of {
        Of::Series => "Series",
        Of::DataFrame { .. } => "DataFrame",
    };
    let unsupported = |what: &str| {
        PyValueError::new_err(format!("the '{what}' parameter is not supported by {owner}.{name}()"))
    };
    for (given, what) in [(numpy.dtype, "dtype"), (numpy.out, "out")] {
        if given.is_some_and(|v| !v.is_none()) {
            return Err(unsupported(what));
        }
    }
    if numpy.keepdims {
        return Err(unsupported("keepdims"));
    }
    let no_axis = |repr: &str| PyValueError::new_err(format!("No axis named {repr} for object type {owner}"));
    match (of, axis) {
        (Of::Series, Axis::Cells | Axis::Index) => Ok(Over::EachColumn),
        (Of::Series, Axis::Columns) => Err(no_axis("1")),
        (Of::DataFrame { .. }, Axis::Index) => Ok(Over::EachColumn),
        (Of::DataFrame { every_cell: true }, Axis::Cells) => Ok(Over::EveryCell),
        (Of::DataFrame { every_cell: false }, Axis::Cells) => Err(no_axis("None")),
        (Of::DataFrame { every_cell }, Axis::Columns) => Err(PyValueError::new_err(format!(
            "DataFrame.{name}() reduces each column (axis=0){}; a row-wise reduction (axis=1) is not supported",
            if every_cell { " or every cell (axis=None)" } else { "" }
        ))),
        (_, Axis::Unknown(repr)) => Err(no_axis(repr)),
    }
}
