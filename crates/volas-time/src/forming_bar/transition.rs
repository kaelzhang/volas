//! Stage a period edit and its coarse output before either is published.

use std::borrow::Cow;
use std::marker::PhantomData;

use volas_core::budget::{capacity_overflow, BudgetArg, LeaseBag, MemoryBudget};
use volas_core::dataframe::PreparedRowAppendFunded;
use volas_core::{ColumnView, CombineOp, DataFrame, InstantNs, Result, SliceMode, Tz, VolasError};

use crate::agg::AggSpec;
use crate::error::TimeError;
use crate::fold_input::single_row_slice;
use crate::fold_plan::{
    check_column_i64, checked_add_bytes, checked_array_bytes, own_slice, own_slice_bytes,
    own_slice_funded, row_positions, slice_rows_admitted_funded, CheckI64, ROLE,
};
use crate::time_frame::require_datetime;

use super::{
    check_tz_awareness, FoldOutcome, FormingBar, FormingState, RunningAggregate,
    RunningAggregatePlan,
};

/// A proposed change to the retained fine rows.
pub enum FormingEdit<'a> {
    Append {
        fine: &'a DataFrame,
        tz: &'a Tz,
        index_name: Option<&'a str>,
    },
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
    leases: LeaseBag,
    _edit: PhantomData<&'e ()>,
}

enum Publication<'a, 'e> {
    State {
        destination: &'a mut FormingState,
        leases_dst: &'a mut LeaseBag,
        next: Option<FormingState>,
    },
    Refold {
        aggregate: &'a mut Option<RunningAggregate>,
        leases_dst: &'a mut LeaseBag,
        next: RunningAggregate,
    },
    Tail {
        append: PreparedRowAppendFunded<'a, 'e>,
        aggregate: &'a mut RunningAggregate,
        leases_dst: &'a mut LeaseBag,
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
            Publication::State {
                destination,
                leases_dst,
                next: Some(next),
            } => {
                *destination = next;
                *leases_dst = self.leases;
            }
            Publication::State { next: None, .. } => {}
            Publication::Refold {
                aggregate,
                leases_dst,
                next,
            } => {
                *aggregate = Some(next);
                *leases_dst = self.leases;
            }
            Publication::Tail {
                append,
                aggregate,
                leases_dst,
                next,
            } => {
                append.land();
                *aggregate = next;
                *leases_dst = self.leases;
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
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<FormingTransition<'a, 'e>, TimeError> {
        let budget = budget.ar7_budget();
        self.prepare_funded(edit, check_integer, &budget)
    }

    pub(crate) fn prepare_funded<'a, 'e>(
        &'a mut self,
        edit: FormingEdit<'e>,
        check_integer: impl FnMut(&str, i64) -> Result<()>,
        budget: &MemoryBudget,
    ) -> std::result::Result<FormingTransition<'a, 'e>, TimeError> {
        let mut check = check_integer;
        let transition = match edit {
            FormingEdit::Append {
                fine,
                tz,
                index_name,
            } => {
                let (timestamps, zone) = self.validate_fine_batch(fine, tz, budget)?;
                if timestamps.is_empty() {
                    self.transition(None, None, false)
                } else {
                    self.stage_append(fine, timestamps, zone, tz, index_name, &mut check, budget)?
                }
            }
            FormingEdit::Follow {
                before,
                after,
                empty_next,
            } => {
                let _held = self.admit_on(budget)?;
                let state = self.follow_state(before, after, empty_next, budget)?;
                if let Some(after) = after.filter(|_| before.is_some()) {
                    for (name, column) in after.names().iter().zip(after.columns()) {
                        check_column_i64(name, column, &mut check)?;
                    }
                }
                let mut owners = Vec::new();
                self.spec.collect_owners(&mut owners)?;
                if let Some(state) = &state {
                    state.collect_owners(&mut owners)?;
                } else {
                    self.state.collect_owners(&mut owners)?;
                }
                let staged = LeaseBag::admit_owners(owners, budget, "forming bar")?;
                let mut next_leases = self.leases.clone();
                next_leases.replace_for_ledger(budget.ledger_id(), staged)?;
                self.transition_with_leases(state, None, false, next_leases)
            }
            FormingEdit::Refold => {
                let _held = self.admit_on(budget)?;
                let FormingState::Open {
                    bars, aggregate, ..
                } = &mut self.state
                else {
                    return Err(VolasError::Value("cumulation period has no bars".into()).into());
                };
                let next = RunningAggregate::new_funded(
                    bars,
                    &self.spec,
                    self.time_frame,
                    &bars.index().tz(),
                    Some(&mut check),
                    budget,
                )?;
                let mut owners = Vec::new();
                self.spec.collect_owners(&mut owners)?;
                bars.collect_owners(&mut owners)?;
                next.collect_owners(&mut owners)?;
                let staged = LeaseBag::admit_owners(owners, budget, "forming bar")?;
                let mut next_leases = self.leases.clone();
                next_leases.replace_for_ledger(budget.ledger_id(), staged)?;
                let row = next.current().try_clone_funded(budget)?;
                FormingTransition {
                    publication: Publication::Refold {
                        aggregate,
                        leases_dst: &mut self.leases,
                        next,
                    },
                    rows: Some(row),
                    replaces_last: true,
                    leases: next_leases,
                    _edit: PhantomData,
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
        let leases = self.leases.clone();
        self.transition_with_leases(state, rows, replaces_last, leases)
    }

    pub(crate) fn transition_with_leases<'a, 'e>(
        &'a mut self,
        state: Option<FormingState>,
        rows: Option<DataFrame>,
        replaces_last: bool,
        leases: LeaseBag,
    ) -> FormingTransition<'a, 'e> {
        FormingTransition {
            publication: Publication::State {
                destination: &mut self.state,
                leases_dst: &mut self.leases,
                next: state,
            },
            rows,
            replaces_last,
            leases,
            _edit: PhantomData,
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
        budget: &MemoryBudget,
    ) -> std::result::Result<FormingTransition<'a, 'e>, TimeError> {
        let _held = self.admit_on(budget)?;
        let raw = self.raw_bars_or_seed();
        let tz = raw.map_or_else(|| target_tz.clone(), |raw| raw.index().tz());
        check_tz_awareness(source_tz, &tz)?;
        let mut cursor = self.time_frame.period_cursor(&tz);
        let first_key = InstantNs(cursor.period_start(timestamps[0])?);
        let open_key = self.open_key_ns();
        let last_ts = self.last_ts();
        let replaces = open_key == Some(first_key);
        if let (Some(key), Some(last)) = (open_key, last_ts) {
            if timestamps[0] < last
                || first_key < key
                || (first_key != key && timestamps[0] == last)
            {
                return Err(period_order_error().into());
            }
        }
        let admitted = match raw {
            Some(raw) => raw.admit_data_rows_funded(fine, budget)?,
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
            let replace_fine = Some(timestamps[0]) == last_ts;
            let FormingState::Open {
                bars,
                aggregate: Some(aggregate),
                ..
            } = &mut self.state
            else {
                unreachable!("checked open aggregate");
            };
            let mut owners = Vec::new();
            self.spec.collect_owners(&mut owners)?;
            bars.collect_owners(&mut owners)?;
            let plan = bars.index().admit_input(borrowed.index())?.row_plan(0, 0)?;
            let append = bars.prepare_row_append_funded(borrowed, true, plan, budget)?;
            let next = aggregate.advance(borrowed, &self.spec, replace_fine, check, budget)?;
            next.collect_owners(&mut owners)?;
            let staged = LeaseBag::admit_owners(owners, budget, "forming bar")?;
            let mut next_leases = self.leases.clone();
            next_leases.replace_for_ledger(budget.ledger_id(), staged)?;
            let row = next.current().try_clone_funded(budget)?;
            return Ok(FormingTransition {
                publication: Publication::Tail {
                    append,
                    aggregate,
                    leases_dst: &mut self.leases,
                    next,
                },
                rows: Some(row),
                replaces_last: true,
                leases: next_leases,
                _edit: PhantomData,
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
                let candidate = cursor.period_start(timestamps[end]).map(InstantNs);
                if !candidate.as_ref().is_ok_and(|next| *next == key) {
                    next_key = Some(candidate);
                    break;
                }
                end += 1;
            }
            let run = if start == 0 && end == timestamps.len() {
                Cow::Borrowed(fine)
            } else {
                Cow::Owned(slice_rows_admitted_funded(
                    fine,
                    start,
                    end,
                    SliceMode::ReadOnly,
                    budget,
                    ROLE,
                )?)
            };
            let stamps = &timestamps[start..end];
            let (bars, aggregate) = if start == 0 && replaces {
                let FormingState::Open {
                    bars, aggregate, ..
                } = &self.state
                else {
                    unreachable!("a replacement belongs to an open period");
                };
                let replace_fine = Some(stamps[0]) == last_ts;
                if stamps.len() == 1 {
                    let floor = same_period_replaces_floor(
                        bars,
                        &run,
                        &self.spec,
                        replace_fine,
                        aggregate.is_none(),
                    )?;
                    let pf = budget.try_reserve(floor, "folded frame bytes")?;
                    drop(pf);
                }
                let mut next = bars.try_clone_funded(budget)?;
                let aggregate = if let (1, Some(aggregate)) = (stamps.len(), aggregate) {
                    append_raw(&mut next, &run, budget)?;
                    aggregate.advance(&run, &self.spec, replace_fine, check, budget)?
                } else {
                    append_raw(&mut next, &run, budget)?;
                    RunningAggregate::new_funded(
                        &next,
                        &self.spec,
                        self.time_frame,
                        &tz,
                        Some(check),
                        budget,
                    )?
                };
                (next, aggregate)
            } else if stamps.windows(2).all(|pair| pair[0] < pair[1]) {
                let key_arr = [key.0];
                let positions = row_positions(run.height(), budget)?;
                let plan = RunningAggregatePlan::new(
                    &run,
                    positions.as_slice(),
                    &key_arr,
                    &self.spec,
                    budget,
                )?;
                let slice_bytes = own_slice_bytes(&run, 0..run.height(), stamps)?;
                let agg_bytes = plan.total_bytes(&self.spec)?;
                let total_bytes = checked_add_bytes(slice_bytes, agg_bytes, ROLE)?;
                let mut stage_pf = budget.try_reserve(total_bytes, ROLE)?;
                let bars = own_slice_funded(
                    &run,
                    0..run.height(),
                    stamps,
                    name,
                    &tz,
                    Some(&mut stage_pf),
                    budget,
                )?;
                let aggregate = plan
                    .execute_funded_with_share(
                        &self.spec,
                        name,
                        &tz,
                        Some(&mut stage_pf),
                        Some(check),
                        Some(bars.columns()),
                        budget,
                    )
                    .map_err(VolasError::from)?;
                drop(stage_pf);
                drop(positions);
                (bars, aggregate)
            } else {
                let bars = own_run(&run, stamps, name, &tz, budget)?;
                let aggregate = RunningAggregate::new_funded(
                    &bars,
                    &self.spec,
                    self.time_frame,
                    &tz,
                    Some(check),
                    budget,
                )?;
                (bars, aggregate)
            };
            if let Some(output) = &mut rows {
                output.append_new_funded(aggregate.current(), budget)?;
            } else {
                rows = Some(aggregate.current().try_clone_funded(budget)?);
            }
            state = Some(FormingState::open(bars, key, Some(aggregate)));
            start = end;
            if let Some(next_key) = next_key {
                key = next_key?;
            }
        }
        drop(admitted);
        let mut next_leases = self.leases.clone();
        if let Some(next_state) = &state {
            let mut owners = Vec::new();
            self.spec.collect_owners(&mut owners)?;
            next_state.collect_owners(&mut owners)?;
            let final_bag = LeaseBag::admit_owners(owners, budget, "forming bar")?;
            next_leases.replace_for_ledger(budget.ledger_id(), final_bag)?;
        }
        Ok(self.transition_with_leases(state, rows, replaces, next_leases))
    }

    pub(crate) fn fold_bar_checked(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &MemoryBudget,
        check: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> std::result::Result<FoldOutcome, TimeError> {
        self.fold_one(bar, row, false, budget, check)
    }

    pub(super) fn fold_one(
        &mut self,
        bar: &DataFrame,
        row: usize,
        rollover_only: bool,
        budget: &MemoryBudget,
        check: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> std::result::Result<FoldOutcome, TimeError> {
        let (_, incoming_tz) =
            require_datetime(bar.index(), false, "an open period needs a DatetimeIndex")?;
        if row >= bar.height() {
            self.validate_fine_bar(bar, budget)?;
        }
        let fine = single_row_slice(bar, row, budget)?;
        let (timestamps, _) =
            require_datetime(fine.index(), false, "an open period needs a DatetimeIndex")?;
        let tz = self
            .raw_bars_or_seed()
            .map_or_else(|| incoming_tz.clone(), |raw| raw.index().tz());
        let closed = self.open_key_ns();
        let replace_fine = self.last_ts() == Some(timestamps[0]);
        let _held = self.admit_on(budget)?;
        let key = InstantNs(self.time_frame.period_start(timestamps[0], &tz)?);
        if rollover_only && closed.is_some_and(|closed| key <= closed) {
            return Err(VolasError::Value(
                "period aggregate restart requires a later period on the same grid".into(),
            )
            .into());
        }
        let transition = self.prepare_funded(
            FormingEdit::Append {
                fine: &fine,
                tz: &tz,
                index_name: bar.index().name(),
            },
            check,
            budget,
        )?;
        let row = transition
            .land_with_rows()
            .expect("a fine bar produces a coarse row");
        Ok(match closed.filter(|closed| *closed != key) {
            Some(closed_key) => FoldOutcome::RolledOver {
                closed_key: closed_key.0,
                new_row: row,
            },
            None => FoldOutcome::Updated {
                row,
                replaced_last_fine: replace_fine,
            },
        })
    }
}

fn own_run(
    fine: &DataFrame,
    timestamps: &[i64],
    name: Option<&str>,
    tz: &Tz,
    budget: &MemoryBudget,
) -> Result<DataFrame> {
    let strict = timestamps.windows(2).all(|pair| pair[0] < pair[1]);
    let end = if strict { fine.height() } else { 1 };
    let mut bars = own_slice(fine, 0..end, &timestamps[..end], name, tz, budget)?;
    if !strict {
        for row in 1..fine.height() {
            let incoming = single_row_slice(fine, row, budget)?;
            bars.append_in_window_funded(&incoming, 0, 0, budget)?;
        }
    }
    Ok(bars)
}

fn append_raw(bars: &mut DataFrame, fine: &DataFrame, budget: &MemoryBudget) -> Result<()> {
    if fine.index().is_strict_datetime() {
        return bars.append_in_window_funded(fine, 0, 0, budget);
    }
    for row in 0..fine.height() {
        let incoming = single_row_slice(fine, row, budget)?;
        bars.append_in_window_funded(&incoming, 0, 0, budget)?;
    }
    Ok(())
}

fn same_period_replaces_floor(
    bars: &DataFrame,
    run: &DataFrame,
    spec: &AggSpec,
    replace_fine: bool,
    rebuilds_aggregate: bool,
) -> Result<u128> {
    let kept_bars = if replace_fine {
        bars.height().saturating_sub(1)
    } else {
        bars.height()
    };
    let final_rows = kept_bars
        .checked_add(1)
        .ok_or_else(|| capacity_overflow(ROLE))?;
    let mut total = 0u128;
    for (name, (b_col, r_col)) in bars
        .names()
        .iter()
        .zip(bars.columns().iter().zip(run.columns()))
    {
        let next_col = match (b_col.view(), r_col.view()) {
            (ColumnView::Str(b_sb, _), ColumnView::Str(r_sb, _)) => {
                let b_off = checked_array_bytes::<i64>(
                    kept_bars
                        .checked_add(1)
                        .ok_or_else(|| capacity_overflow(ROLE))?,
                    ROLE,
                )?;
                let b_payload = b_sb.slice_bytes(0, kept_bars).saturating_sub(b_off);
                let r_payload = if r_col.is_valid(0) {
                    r_sb.slice_bytes(0, 1).saturating_sub(16)
                } else {
                    0
                };
                let off = checked_array_bytes::<i64>(
                    final_rows
                        .checked_add(1)
                        .ok_or_else(|| capacity_overflow(ROLE))?,
                    ROLE,
                )?;
                checked_add_bytes(off, checked_add_bytes(b_payload, r_payload, ROLE)?, ROLE)?
            }
            (ColumnView::F64(_, _), _) => checked_array_bytes::<f64>(final_rows, ROLE)?,
            (ColumnView::F32(_, _), _) => checked_array_bytes::<f32>(final_rows, ROLE)?,
            (ColumnView::I64(_, _) | ColumnView::Datetime(_, _), _) => {
                checked_array_bytes::<i64>(final_rows, ROLE)?
            }
            (ColumnView::I32(_, _), _) => checked_array_bytes::<i32>(final_rows, ROLE)?,
            (ColumnView::Bool(_, _), _) => checked_array_bytes::<bool>(final_rows, ROLE)?,
            _ => 0,
        };
        total = checked_add_bytes(total, next_col, ROLE)?;
        if rebuilds_aggregate {
            if let (ColumnView::Str(b_sb, _), ColumnView::Str(r_sb, _)) =
                (b_col.view(), r_col.view())
            {
                let op = spec.op_for(name);
                let agg_col = if op == CombineOp::Replace && r_col.is_valid(0) {
                    let r_slice = r_sb.slice_bytes(0, 1);
                    checked_add_bytes(r_slice, r_slice.saturating_sub(16), ROLE)?
                } else if op == CombineOp::Keep && kept_bars > 0 && b_col.is_valid(0) {
                    let b0_slice = b_sb.slice_bytes(0, 1);
                    checked_add_bytes(b0_slice, b0_slice.saturating_sub(16), ROLE)?
                } else if op == CombineOp::Keep && kept_bars == 0 && r_col.is_valid(0) {
                    r_sb.slice_bytes(0, 1).saturating_sub(16)
                } else {
                    0
                };
                total = checked_add_bytes(total, agg_col, ROLE)?;
            }
        }
    }
    Ok(total)
}

fn period_order_error() -> VolasError {
    VolasError::Value(
        "cannot append an out-of-order bar to a period-aggregated DataFrame (its timestamp precedes the forming period's latest bar)".into(),
    )
}
