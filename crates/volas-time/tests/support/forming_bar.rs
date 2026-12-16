//! Inputs and callback capture for forming-period tests.

use volas_core::{DataFrame, IndexKind, MemoryBudget, Result, Tz};
use super::{AggSpec, FormingBar, TimeFrame};

#[allow(dead_code)]
pub(crate) fn restore_raw_period(
    timeframe: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar> {
    let key = match data.index().kind() {
        IndexKind::Datetime(labels, tz) if !labels.is_empty() => timeframe.period_start(labels[0], tz)?,
        _ => 0,
    };
    FormingBar::from_restored(timeframe, spec, data.try_clone()?, key, None, budget)
}

#[allow(dead_code)]
pub(crate) fn capture_checked(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
    mut check: impl FnMut(&str, i64) -> Result<()>,
) -> Result<(DataFrame, bool)> {
    let mut result = None;
    bar.fold_batch_into(
        &mut result, fine, tz, index_name, budget,
        |_, name, value| check(name, value),
        |result, rows, replaces, _| {
            *result = Some((rows.try_clone()?, replaces));
            Ok(())
        },
        |error| error,
    )?;
    Ok(result.expect("a nonempty fine batch publishes rows"))
}

#[allow(dead_code)]
pub(crate) fn capture_batch(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<(DataFrame, bool)> {
    capture_checked(bar, fine, tz, index_name, budget, |_, _| Ok(()))
}
