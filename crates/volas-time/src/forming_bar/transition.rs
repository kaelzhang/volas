//! Stage a period edit and its coarse output before either is published.

use std::borrow::Cow;

use volas_core::dataframe::PreparedRowAppend;
use volas_core::{BudgetScope, DataFrame, MemoryBudget, Result, SliceMode, Tz, VolasError};

use crate::agg::TimeError;
use crate::fold_input::single_row_slice;
use crate::fold_plan::{check_column_i64, own_slice, CheckI64};
use crate::time_frame::require_datetime;

use super::{check_tz_awareness, FoldOutcome, FormingBar, FormingState, RunningAggregate};

/// A proposed change to the retained fine rows.
pub enum FormingEdit<'a> {
    Append { fine: &'a DataFrame, tz: &'a Tz, index_name: Option<&'a str> },
    Follow {
        before: Option<&'a DataFrame>,
        after: Option<&'a DataFrame>,
        empty_next: Option<&'a DataFrame>,
    },
    Refold,
}

/// Validated period state and any coarse rows that accompany it.
#[must_use = "land the transition to publish its staged period"]
pub struct FormingTransition<'a, 'e> {
    publication: Publication<'a, 'e>,
    rows: Option<DataFrame>,
    replaces_last: bool,
}

enum Publication<'a, 'e> {
    State { destination: &'a mut FormingState, next: Option<FormingState> },
    Refold { aggregate: &'a mut Option<RunningAggregate>, next: RunningAggregate },
    Tail {
        append: PreparedRowAppend<'a, 'e>,
        aggregate: &'a mut RunningAggregate,
        next: RunningAggregate,
    },
}

impl FormingTransition<'_, '_> {
    /// The coarse run, with a replacement coarse row first when applicable.
    pub fn rows(&self) -> Option<&DataFrame> {
        self.rows.as_ref()
    }

    pub fn replaces_last(&self) -> bool {
        self.replaces_last
    }

    /// Publish the staged period.
    pub fn land(self) {
        drop(self.land_with_rows());
    }

    pub(super) fn land_with_rows(self) -> Option<DataFrame> {
        match self.publication {
            Publication::State { destination, next: Some(next) } => *destination = next,
            Publication::State { next: None, .. } => {}
            Publication::Refold { aggregate, next } => *aggregate = Some(next),
            Publication::Tail { append, aggregate, next } => {
                append.land();
                *aggregate = next;
            }
        }
        self.rows
    }
}

impl FormingBar {
    pub fn prepare<'a, 'e>(
        &'a mut self,
        edit: FormingEdit<'e>,
        check_integer: impl FnMut(&str, i64) -> Result<()>,
        scope: &mut BudgetScope<'_>,
    ) -> std::result::Result<FormingTransition<'a, 'e>, TimeError> {
        let mut check = check_integer;
        let transition = match edit {
            FormingEdit::Append { fine, tz, index_name } => {
                let (timestamps, zone) = self.validate_fine_batch(fine, tz, scope)?;
                if timestamps.is_empty() {
                    self.transition(None, None, false)
                } else {
                    self.stage_append(fine, timestamps, zone, tz, index_name, &mut check, scope)?
                }
            }
            FormingEdit::Follow { before, after, empty_next } => {
                self.admit_in(scope)?;
                let state = self.follow_state(before, after, empty_next, scope)?;
                if let Some(after) = after.filter(|_| before.is_some()) {
                    for (name, column) in after.names().iter().zip(after.columns()) {
                        check_column_i64(name, column, &mut check)?;
                    }
                }
                if let Some(state) = &state {
                    state.admit_in(scope)?;
                }
                self.transition(state, None, false)
            }
            FormingEdit::Refold => {
                self.admit_in(scope)?;
                let FormingState::Open { bars, aggregate, .. } = &mut self.state else {
                    return Err(VolasError::Value("cumulation period has no bars".into()).into());
                };
                let next = RunningAggregate::new_in_budget(
                    bars, &self.spec, self.time_frame, &bars.index().tz(), Some(&mut check), scope,
                )?;
                let row = next.current().try_clone_in_budget(scope)?;
                FormingTransition {
                    publication: Publication::Refold { aggregate, next },
                    rows: Some(row),
                    replaces_last: true,
                }
            }
        };
        Ok(transition)
    }

    pub(crate) fn transition<'a, 'e>(
        &'a mut self,
        state: Option<FormingState>,
        rows: Option<DataFrame>,
        replaces_last: bool,
    ) -> FormingTransition<'a, 'e> {
        FormingTransition {
            publication: Publication::State { destination: &mut self.state, next: state },
            rows,
            replaces_last,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_append<'a, 'e>(
        &'a mut self,
        fine: &'e DataFrame,
        timestamps: &[i64],
        source_tz: &Tz,
        target_tz: &Tz,
        index_name: Option<&str>,
        check: &mut CheckI64<'_>,
        scope: &mut BudgetScope<'_>,
    ) -> std::result::Result<FormingTransition<'a, 'e>, TimeError> {
        self.admit_in(scope)?;
        let raw = self.raw_bars_or_seed();
        let tz = raw.map_or_else(|| target_tz.clone(), |raw| raw.index().tz());
        check_tz_awareness(source_tz, &tz)?;
        let mut cursor = self.time_frame.period_cursor(&tz);
        let first_key = cursor.period_start(timestamps[0])?;
        let open_key = self.open_key();
        let last_ts = self.last_ts();
        let replaces = open_key == Some(first_key);
        if let (Some(key), Some(last)) = (open_key, last_ts) {
            if timestamps[0] < last || first_key < key || (first_key != key && timestamps[0] == last) {
                return Err(period_order_error().into());
            }
        }
        let admitted = match raw {
            Some(raw) => raw.admit_data_rows_in_budget(fine, scope)?,
            None => {
                self.spec.check(fine)?;
                Cow::Borrowed(fine)
            }
        };
        let can_tail = timestamps.len() == 1
            && replaces
            && matches!(&admitted, Cow::Borrowed(_))
            && matches!(self.state, FormingState::Open { aggregate: Some(_), .. });
        if can_tail {
            let Cow::Borrowed(borrowed) = admitted else {
                unreachable!("checked borrowed");
            };
            let borrowed: &'e DataFrame = borrowed;
            let replace_fine = Some(timestamps[0]) == last_ts;
            let FormingState::Open { bars, aggregate: Some(aggregate), .. } = &mut self.state else {
                unreachable!("checked open aggregate");
            };
            let next = aggregate.advance(borrowed, &self.spec, replace_fine, check, scope)?;
            let row = next.current().try_clone_in_budget(scope)?;
            let plan = bars.index().admit_input(borrowed.index())?.row_plan(0, 0)?;
            let append = bars.prepare_row_append(borrowed, true, plan, scope)?;
            return Ok(FormingTransition {
                publication: Publication::Tail { append, aggregate, next },
                rows: Some(row),
                replaces_last: true,
            });
        }
        let name = match &self.state {
            FormingState::Open { bars, .. } => bars.index().name(),
            FormingState::EmptySeed(seed) => seed.index().name().or(index_name),
            FormingState::Unseeded => index_name.or_else(|| fine.index().name()),
        };
        let fine = admitted.as_ref();
        let mut rows: Option<DataFrame> = None;
        let mut state = None;
        let mut start = 0;
        let mut key = first_key;
        while start < timestamps.len() {
            let mut end = start + 1;
            let mut next_key = None;
            while end < timestamps.len() {
                let candidate = cursor.period_start(timestamps[end]);
                if !candidate.as_ref().is_ok_and(|next| *next == key) {
                    next_key = Some(candidate);
                    break;
                }
                end += 1;
            }
            let run = if start == 0 && end == timestamps.len() {
                Cow::Borrowed(fine)
            } else {
                Cow::Owned(fine.slice_rows_in_budget(start, end, SliceMode::ReadOnly, scope)?)
            };
            let stamps = &timestamps[start..end];
            let (bars, aggregate) = if start == 0 && replaces {
                let FormingState::Open { bars, aggregate, .. } = &self.state else {
                    unreachable!("a replacement belongs to an open period");
                };
                let mut next = bars.try_clone_in_budget(scope)?;
                let replace_fine = Some(stamps[0]) == last_ts;
                let aggregate = if let (1, Some(aggregate)) = (stamps.len(), aggregate) {
                    let aggregate = aggregate.advance(&run, &self.spec, replace_fine, check, scope)?;
                    append_raw(&mut next, &run, scope)?;
                    aggregate
                } else {
                    append_raw(&mut next, &run, scope)?;
                    RunningAggregate::new_in_budget(
                        &next, &self.spec, self.time_frame, &tz, Some(check), scope,
                    )?
                };
                (next, aggregate)
            } else {
                let bars = own_run(&run, stamps, name, &tz, scope)?;
                let aggregate = RunningAggregate::new_in_budget(
                    &bars, &self.spec, self.time_frame, &tz, Some(check), scope,
                )?;
                (bars, aggregate)
            };
            bars.admit_storage_in(scope)?;
            if let Some(output) = &mut rows {
                output.append_new_with_budget(aggregate.current(), scope)?;
            } else {
                rows = Some(aggregate.current().try_clone_in_budget(scope)?);
            }
            state = Some(FormingState::Open { bars, key, aggregate: Some(aggregate) });
            start = end;
            if let Some(next_key) = next_key {
                key = next_key?;
            }
        }
        drop(admitted);
        Ok(self.transition(state, rows, replaces))
    }

    pub(crate) fn fold_bar_checked(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_one(bar, row, false, budget, check)
    }

    pub(super) fn fold_one(
        &mut self,
        bar: &DataFrame,
        row: usize,
        rollover_only: bool,
        budget: &mut MemoryBudget,
        check: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        let (_, incoming_tz) = require_datetime(bar.index(), false, "an open period needs a DatetimeIndex")?;
        let mut scope = budget.scope();
        if row >= bar.height() {
            self.validate_fine_bar(bar, &mut scope)?;
        }
        let fine = single_row_slice(bar, row, &mut scope)?;
        let (timestamps, _) = require_datetime(fine.index(), false, "an open period needs a DatetimeIndex")?;
        let tz = self.raw_bars_or_seed().map_or_else(|| incoming_tz.clone(), |raw| raw.index().tz());
        let closed = self.open_key();
        let replace_fine = self.last_ts() == Some(timestamps[0]);
        self.admit_in(&mut scope)?;
        let key = self.time_frame.period_start(timestamps[0], &tz)?;
        if rollover_only && closed.is_some_and(|closed| key <= closed) {
            return Err(VolasError::Value(
                "period aggregate restart requires a later period on the same grid".into(),
            ));
        }
        if Some(key) == closed {
            let ts = timestamps[0];
            if self.last_ts().is_some_and(|last| ts < last) {
                return Err(period_order_error());
            }
            if let FormingState::Open { bars, aggregate: Some(aggregate), .. } = &mut self.state {
                check_tz_awareness(incoming_tz, &tz)?;
                let input = bars.admit_data_rows_in_budget(&fine, &mut scope)?;
                let next = aggregate.advance(&input, &self.spec, replace_fine, check, &mut scope)?;
                let row = next.current().try_clone_in_budget(&mut scope)?;
                let plan = bars.index().admit_input(input.index())?.row_plan(0, 0)?;
                let append = bars.prepare_row_append(&input, true, plan, &mut scope)?;
                let transition = FormingTransition {
                    publication: Publication::Tail { append, aggregate, next },
                    rows: Some(row),
                    replaces_last: true,
                };
                let row = transition.land_with_rows().expect("a fine bar produces a coarse row");
                scope.commit();
                return Ok(FoldOutcome::Updated { row, replaced_last_fine: replace_fine });
            }
        }
        let transition = self.prepare(
            FormingEdit::Append { fine: &fine, tz: &tz, index_name: bar.index().name() }, check, &mut scope,
        )?;
        let row = transition.land_with_rows().expect("a fine bar produces a coarse row");
        scope.commit();
        Ok(match closed.filter(|closed| *closed != key) {
            Some(closed_key) => FoldOutcome::RolledOver { closed_key, new_row: row },
            None => FoldOutcome::Updated { row, replaced_last_fine: replace_fine },
        })
    }
}

fn own_run(
    fine: &DataFrame,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let strict = timestamps.windows(2).all(|pair| pair[0] < pair[1]);
    let end = if strict { fine.height() } else { 1 };
    let mut scope = budget.scope();
    let mut bars = own_slice(fine, 0..end, &timestamps[..end], name, tz, &mut scope)?;
    if !strict {
        for row in 1..fine.height() {
            let mut scratch = scope.scope();
            let incoming = single_row_slice(fine, row, &mut scratch)?;
            bars.append_in_window(&incoming, 0, 0, &mut scratch)?;
            scratch.commit();
        }
    }
    scope.commit();
    Ok(bars)
}

fn append_raw(bars: &mut DataFrame, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<()> {
    if fine.index().is_strict_datetime() {
        return bars.append_in_window(fine, 0, 0, budget);
    }
    for row in 0..fine.height() {
        let mut scope = budget.scope();
        let incoming = single_row_slice(fine, row, &mut scope)?;
        bars.append_in_window(&incoming, 0, 0, &mut scope)?;
        scope.commit();
    }
    Ok(())
}

fn period_order_error() -> VolasError {
    VolasError::Value(
        "cannot append an out-of-order bar to a period-aggregated DataFrame (its timestamp precedes the forming period's latest bar)".into(),
    )
}
