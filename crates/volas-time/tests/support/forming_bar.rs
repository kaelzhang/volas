//! Fixtures using the same Time boundaries as a live companion frame.

use volas_core::{DataFrame, MemoryBudget, Result, Tz};
use volas_time::{aggregate_period, AggSpec, FormingBar, FormingEdit, TimeFrame};

#[allow(dead_code)]
pub(crate) fn restore_raw_period(
    interval: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar> {
    if data.height() == 0 {
        return FormingBar::seeded(interval, spec, data, budget).map_err(Into::into);
    }
    let display = aggregate_period(data, &spec, interval, &data.index().tz())?;
    let mut source = MemoryBudget::host_default();
    let forming = FormingBar::from_bars(data.try_clone()?, interval, spec, &mut source)?;
    checkpoint(&forming, &display, budget)
}

#[allow(dead_code)]
pub(crate) fn checkpoint(
    forming: &FormingBar,
    display: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar> {
    let scratch = MemoryBudget::host_default();
    let workspace = scratch.workspace("time checkpoint fixture");
    let mut encoded = workspace.vec(0)?;
    forming.encode_state(&mut encoded, &workspace)?;
    FormingBar::restore(display, encoded.as_slice(), budget).map_err(Into::into)
}

#[allow(dead_code)]
pub(crate) fn capture_checked(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
    check: impl FnMut(&str, i64) -> Result<()>,
) -> Result<(DataFrame, bool)> {
    let mut scope = budget.scope();
    let next = bar.prepare(FormingEdit::Append { fine, tz, index_name }, check, &mut scope)?;
    let result = (
        next.rows().expect("a nonempty fine batch publishes rows").try_clone_in_budget(&mut scope)?,
        next.replaces_last(),
    );
    next.land();
    scope.commit();
    Ok(result)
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
