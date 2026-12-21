//! Fixtures using the same Time boundaries as a live companion frame.

use volas_core::budget::MemoryBudget;
use volas_core::{DataFrame, Result as CoreResult, Tz};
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
    let mut source = MemoryBudget::tracked();
    let forming = FormingBar::from_bars(data.try_clone()?, interval, spec, &mut source)?;
    checkpoint(&forming, &display, budget)
}

#[allow(dead_code)]
pub(crate) fn checkpoint(
    forming: &FormingBar,
    display: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<FormingBar, TimeError> {
    let scratch = MemoryBudget::tracked();
    let mut res = scratch.try_reserve(0, "time checkpoint fixture")?;
    let mut encoded = Vec::new();
    forming.encode_state_funded(&mut encoded, &mut res)?;
    let restored = FormingBar::restore_funded(display, &encoded, budget);
    drop(encoded);
    drop(res);
    restored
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
    let next = bar.prepare(
        FormingEdit::Append {
            fine,
            tz,
            index_name,
        },
        check,
        budget,
    )?;
    let result = (
        next.rows()
            .expect("a nonempty fine batch publishes rows")
            .try_clone_funded(budget)?,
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
