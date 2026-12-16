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
                Some(t) => budget.transient(|scope| {
                    let data = derived.data_frame_in(scope)?;
                    Ok(Some(Box::new(t.projected(&data, scope)?)))
                }),
                None => Ok(None),
            },
            Self::Relabel => match source {
                Some(t) => budget.transient(|scope| {
                    let data = derived.data_frame_in(scope)?;
                    Ok(t.relabelled(&data, scope)?.map(Box::new))
                }),
                None => Ok(None),
            },
            Self::Rename(mapping) => match source {
                Some(t) => Ok(Some(Box::new(t.renamed(mapping, budget)?))),
                None => Ok(None),
            },
            Self::Rezone(rezone) => match source {
                Some(t) => budget.transient(|scope| {
                    let data = derived.data_frame_in(scope)?;
                    Ok(t.rezoned(&data, scope, rezone)?.map(Box::new))
                }),
                None => Ok(None),
            },
            Self::Replace(t) => Ok(Some(t)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{Column, Index, IndexKind, Tz, VolasError};
    use volas_time::{AggSpec, TimeFrame};

    #[test]
    fn every_forming_bar_derivation_admits_its_buffers_on_the_supplied_budget() {
        let data = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![8.0])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
        ).unwrap();
        let derived = LiveFrame::new(data).unwrap();
        let mut host = MemoryBudget::host_default();
        let source = FormingBar::seeded(TimeFrame::Min1, AggSpec::ohlcv(), derived.frame(), &mut host).unwrap();
        let mapping = HashMap::from([("close".to_owned(), "open".to_owned())]);
        let rezone = |bars: &DataFrame, _: &mut MemoryBudget| bars.try_clone();
        let mut budget = MemoryBudget::with_cap(Some(0));
        for derivation in [
            TfDerivation::Keep, TfDerivation::Project, TfDerivation::Relabel,
            TfDerivation::Rename(&mapping), TfDerivation::Rezone(&rezone),
        ] {
            assert!(matches!(derivation.apply(Some(&source), &derived, &mut budget), Err(VolasError::Memory(_))));
            assert_eq!(budget.committed(), 0);
        }
    }
}
