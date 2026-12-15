//! Python boundary for bounded rolling-window frames (`window=` / `max_lookback=`).
//! Bounded-window construction rules, retention state, compaction, warm-up
//! observation, and checkpoint carryover all live in `volas_directive::live`.

use pyo3::prelude::*;
use volas_compute::IndicatorOptions;
use volas_core::{MemoryBudget, MemoryReservation};
use volas_directive::live::{
    BoundRejection, BoundRejectionKind, BoundedError, BoundedLookback, BoundedOptions,
    ServiceError,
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
    let reason = match rejection.kind {
        BoundRejectionKind::WindowLookback { required, kept } => format!(
            "it reads {required} rows before each row, more than the {kept} it keeps (max_lookback)"
        ),
        BoundRejectionKind::Accumulating => {
            "it carries a running accumulator (a class-2 directive)".to_string()
        }
        BoundRejectionKind::Counted => "it counts a run of rows (a class-3 directive)".to_string(),
        BoundRejectionKind::Recursive { capacity } => format!(
            "each of its values depends on every row before it, and the frame keeps only its \
             last {capacity} rows"
        ),
    };
    if rejection.is_declared {
        return crate::errors::val_err(format!(
            "cannot compute '{}' from this windowed frame's rows: {reason}. It is declared — \
             read its column df['{}'].",
            rejection.text, rejection.canonical
        ));
    }
    crate::errors::val_err(format!(
        "cannot compute '{}' on this windowed frame: {reason}. Declare it when constructing \
         the frame — DataFrame(data, window={}, max_lookback=[..., '{}']) — and read its \
         column df['{}'], or compute it on an unbounded frame.",
        rejection.text, rejection.window, rejection.text, rejection.text
    ))
}

pub(crate) fn format_service_error(err: ServiceError) -> PyErr {
    match err {
        ServiceError::Bound(rejection) => format_bound_rejection(rejection),
        ServiceError::Core(err) => pyerr(err),
    }
}

pub(crate) fn format_bounded_error(err: BoundedError) -> PyErr {
    match err {
        BoundedError::DeclarableConflict(conflict) => {
            if conflict.data_column == conflict.canonical {
                crate::errors::val_err(format!(
                    "cannot declare '{}': its column name '{}' is a data column of this \
                     DataFrame. Rename the data column — df.rename(columns={{'{}': \
                     '{}_data'}}) — or declare another directive.",
                    conflict.text, conflict.canonical, conflict.canonical, conflict.canonical
                ))
            } else {
                crate::errors::val_err(format!(
                    "cannot declare '{}': its column name '{}' shares directive identity \
                     with data column '{}' of this DataFrame. Rename the data column — \
                     df.rename(columns={{'{}': '{}_data'}}) — or declare another directive.",
                    conflict.text,
                    conflict.canonical,
                    conflict.data_column,
                    conflict.data_column,
                    conflict.data_column
                ))
            }
        }
        BoundedError::KeptMarginExceeded {
            text,
            kept,
            required,
        } => crate::errors::val_err(format!(
            "cannot keep '{text}' on a windowed frame with max_lookback={kept}: it reads \
             {required} rows before each row. Declare it in max_lookback, or drop the column \
             first."
        )),
        BoundedError::MissingDirectiveDeclaration => crate::errors::val_err(
            "non-default indicator options require a directive in columns or max_lookback",
        ),
        BoundedError::Core(err) => pyerr(err),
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
    let lookback = match max_lookback {
        None => {
            BoundedOptions::new(w, BoundedLookback::Count(0), options).map_err(pyerr)?;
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
        .map_err(|err| match err {
            volas_core::VolasError::Value(message) if message == "window lookback directives must not be empty" => {
                crate::errors::val_err(
                    "max_lookback=[] declares no directive — pass the directives the frame \
                     computes, or an int (max_lookback=0 for none)",
                )
            }
            err => pyerr(err),
        })
}

impl PyDataFrame {
    /// This freshly built frame, bounded by `bounds` when given, charged against `budget`.
    pub(crate) fn bounded(
        self,
        bounds: Option<BoundedOptions>,
        reservation: Option<MemoryReservation>,
        budget: &mut MemoryBudget,
    ) -> PyResult<Self> {
        let tf = self.tf;
        let inner = match bounds {
            Some(b) => self
                .inner
                .into_bounded(b, reservation, budget)
                .map_err(format_bounded_error)?,
            None => self.inner,
        };
        Ok(Self::from_parts(inner, tf))
    }
}
