//! Python boundary for bounded rolling-window frames (`window=` / `max_lookback=`).
//! Bounded-window construction rules, retention state, compaction, warm-up
//! observation, and checkpoint carryover all live in `volas_directive::live`.

use pyo3::prelude::*;
use volas_compute::IndicatorOptions;
use volas_core::MemoryBudget;
use volas_directive::live::{
    BoundRejection, BoundedError, BoundedLookback, BoundedOptions,
};

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

/// The windowed-frame lookback bound — how `max_lookback=` is supplied: either an
/// explicit row count, or a list of directives whose warm-up and resume reach
/// determine it.
pub(crate) enum LookbackBound {
    Count(crate::convert::PyCount),
    Directives(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for LookbackBound {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match crate::convert::index_integer(&ob)? {
            Some(integer) => Ok(Self::Count(crate::convert::PyCount::from_py_int(&integer)?)),
            None => Ok(Self::Directives(crate::sequence::string_items(
                &ob,
                "lookback directives",
            )?)),
        }
    }
}

pub(crate) fn format_bound_rejection(rejection: BoundRejection) -> PyErr {
    let message = rejection.to_string();
    let hint = if rejection.is_declared {
        format!("Use df['{}'].", rejection.canonical)
    } else {
        format!("Use DataFrame(data, window={}, max_lookback=[..., '{}']) and read df['{}'].",
            rejection.window, rejection.text, rejection.canonical)
    };
    crate::errors::val_err(format!("{message} {hint}"))
}

pub(crate) fn format_bounded_error(error: BoundedError) -> PyErr {
    match error {
        BoundedError::Core(error) => pyerr(error),
        BoundedError::Service(error) => crate::errors::service_pyerr(error),
        BoundedError::EmptyDirectives => crate::errors::val_err(format!(
            "{error}. Pass max_lookback=0 for an empty lookback."
        )),
        BoundedError::DeclarableConflict(ref conflict) => crate::errors::val_err(format!(
            "{error} For example, df.rename(columns={{{:?}: {:?}}}).",
            conflict.data_column, format!("{}_data", conflict.data_column)
        )),
        BoundedError::KeptMarginExceeded { ref text, .. } => crate::errors::val_err(format!(
            "{error} Add {text:?} to max_lookback or drop the column first."
        )),
        BoundedError::MissingDirectiveDeclaration => crate::errors::val_err(format!(
            "{error} Supply a directive in columns or max_lookback."
        )),
    }
}

pub(crate) fn require_directive_declaration(bounds: &mut Option<BoundedOptions>) -> PyResult<()> {
    BoundedOptions::require_directive_in(bounds).map_err(format_bounded_error)
}

/// Validate the Python windowing arguments before any data is touched and build
/// `volas_directive::live::BoundedOptions`.
pub(crate) fn bounds(
    window: Option<crate::convert::PyCount>,
    max_lookback: Option<LookbackBound>,
    options: IndicatorOptions,
) -> PyResult<Option<BoundedOptions>> {
    let Some(w) = window else {
        if max_lookback.is_some() {
            return Err(crate::errors::val_err(
                "max_lookback only applies to a windowed frame — pass window=",
            ));
        }
        return Ok(None);
    };
    let w = match w {
        crate::convert::PyCount::Negative => 0,
        count => count.into_non_negative("window")?,
    };
    if w == 0 {
        BoundedOptions::new(0, BoundedLookback::Count(0), options).map_err(format_bounded_error)?;
    }
    let lookback = match max_lookback {
        None => {
            return Err(crate::errors::val_err(
                "a windowed frame needs its lookback bound — pass max_lookback= \
                 (an int, or a list of directives to derive it from)",
            ))
        }
        Some(LookbackBound::Count(l)) => {
            BoundedLookback::Count(l.into_non_negative("max_lookback")?)
        }
        Some(LookbackBound::Directives(inds)) => BoundedLookback::Directives(inds),
    };
    BoundedOptions::new(w, lookback, options)
        .map(Some)
        .map_err(format_bounded_error)
}

impl PyDataFrame {
    /// This freshly built frame, bounded by `bounds` when given, charged against `budget`.
    pub(crate) fn bounded(
        self,
        bounds: Option<BoundedOptions>,
        budget: &mut MemoryBudget,
    ) -> PyResult<Self> {
        let inner = match bounds {
            Some(b) => self
                .inner
                .into_bounded(b, None, budget)
                .map_err(format_bounded_error)?,
            None => self.inner,
        };
        Ok(Self::from_live(inner))
    }
}
