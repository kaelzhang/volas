//! Fixtures using the same Time boundaries as a live companion frame.

use volas_core::{DataFrame, MemoryBudget, Result as CoreResult, Tz};
use volas_time::{aggregate_period, AggSpec, FormingBar, FormingEdit, TimeError, TimeFrame};

#[allow(dead_code)]
pub(crate) fn restore_raw_period(
    interval: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar, TimeError> {
    if data.height() == 0 {
        return FormingBar::seeded(interval, spec, data, budget);
    }
    let display = aggregate_period(data, &spec, interval, &data.index().tz())?;
    let mut source = MemoryBudget::unbounded();
    let forming = FormingBar::from_bars(data.try_clone()?, interval, spec, &mut source)?;
    checkpoint(&forming, &display, budget)
}

#[allow(dead_code)]
pub(crate) fn checkpoint(
    forming: &FormingBar,
    display: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar, TimeError> {
    let mut scratch = MemoryBudget::unbounded();
    let mut scope = scratch.scope();
    let encoded = {
        let mut sink = scope.sink("time checkpoint fixture");
        let mut encoded = sink.vec(0)?;
        forming.encode_state(&mut encoded, &mut sink)?;
        encoded
    };
    scope.commit();
    FormingBar::restore(display, encoded.as_slice(), budget)
}

#[allow(dead_code)]
pub(crate) fn capture_checked(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
    check: impl FnMut(&str, i64) -> CoreResult<()>,
) -> Result<(DataFrame, bool), TimeError> {
    let next = bar.prepare(FormingEdit::Append { fine, tz, index_name }, check, budget)?;
    let result = (
        next.rows().expect("a nonempty fine batch publishes rows").try_clone_in_budget(budget)?,
        next.replaces_last(),
    );
    next.land();
    Ok(result)
}

#[allow(dead_code)]
pub(crate) fn capture_batch(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<(DataFrame, bool), TimeError> {
    capture_checked(bar, fine, tz, index_name, budget, |_, _| Ok(()))
}
