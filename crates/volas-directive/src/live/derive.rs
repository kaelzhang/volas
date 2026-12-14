//! Pure-Rust derivation modes and time-frame state transitions for `LiveFrame`.

use std::collections::HashMap;

use volas_core::{DataFrame, MemoryBudget, Result};
use volas_time::FormingBar;

use super::LiveFrame;

/// Whether a derived frame continues the source series (retaining origin,
/// cached directives, checkpoints, and lead) or starts a new series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derivation {
    Continue,
    NewSeries,
}

/// How a derived frame keeps or updates a time-frame source's [`FormingBar`].
pub enum TfDerivation<'a> {
    /// Drop any time-frame state (plain frame result).
    Drop,
    /// Keep the source's time-frame state unchanged (same bars, same open period).
    Keep,
    /// Project the open period onto the derived frame's data columns.
    Project,
    /// Re-seed from the derived rows when they still form a strict `DatetimeIndex`,
    /// else drop.
    Relabel,
    /// Rename the open period's columns and cumulators.
    Rename(&'a HashMap<String, String>),
    /// Re-zone the open period's bars if every bar stays on the target grid.
    Rezone(&'a dyn Fn(&DataFrame, &mut MemoryBudget) -> Result<DataFrame>),
    /// Install a freshly built time-frame state (coarser `cumulate`).
    Replace(Box<FormingBar>),
}

impl TfDerivation<'_> {
    /// Apply this derivation rule to `source`'s optional [`FormingBar`] for the
    /// derived [`LiveFrame`], admitting any projection work against `budget`.
    pub fn apply(
        self,
        source: Option<&FormingBar>,
        derived: &LiveFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Box<FormingBar>>> {
        match self {
            Self::Drop => Ok(None),
            Self::Keep => source
                .map(|t| t.try_clone(budget).map(Box::new))
                .transpose(),
            Self::Project => match source {
                Some(t) => {
                    let data = derived.data_frame()?;
                    Ok(Some(Box::new(t.projected(&data, budget)?)))
                }
                None => Ok(None),
            },
            Self::Relabel => match source {
                Some(t) => {
                    let data = derived.data_frame()?;
                    Ok(t.relabelled(&data)?.map(Box::new))
                }
                None => Ok(None),
            },
            Self::Rename(mapping) => match source {
                Some(t) => Ok(Some(Box::new(t.renamed(mapping)?))),
                None => Ok(None),
            },
            Self::Rezone(rezone) => match source {
                Some(t) => {
                    let data = derived.data_frame()?;
                    Ok(t.rezoned(&data, budget, rezone)?.map(Box::new))
                }
                None => Ok(None),
            },
            Self::Replace(t) => Ok(Some(t)),
        }
    }
}
