//! Cumulation: group fine bars into coarser periods and aggregate.

use std::borrow::Cow;

use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{AdmittedVec, capacity_overflow};
use volas_core::{
    Buffer, DataFrame, IndexKind, MemoryBudget, Result, RowGroups, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_plan::{
    defer_overflow, own_slice, row_positions, slice_copy_bytes, FrameFold, GridLabels, OpenSpare,
    ROLE,
};
use crate::forming_bar::{FormingBar, FormingEdit, FormingState, RunningAggregate, RunningAggregatePlan};
use crate::time_frame::{period_key, TimeFrame};

/// An incremental OHLCV cumulator. Its forming period owns the fine rows
/// and both running checkpoints.
pub struct Cumulator {
    tf: TimeFrame,
    spec: AggSpec,
    closed: Option<DataFrame>,
    forming: Option<FormingBar>,
}

impl Cumulator {
    /// A fresh cumulator for the given grid and aggregation assignments.
    pub fn new(tf: TimeFrame, spec: AggSpec) -> Self {
        Self { tf, spec, closed: None, forming: None }
    }

    /// Ingest an initial batch on the host budget.
    pub fn from_frame(fine: &DataFrame, tf: TimeFrame, spec: AggSpec) -> Result<Self> {
        Self::from_frame_in_budget(fine, tf, spec, &mut MemoryBudget::host_default())
    }

    /// Ingest an initial batch. A representability error in the open period
    /// is reported when its aggregate is requested or the period closes.
    pub fn from_frame_in_budget(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        spec.check(fine)?;
        cumulation_index(fine)?;
        let mut scope = budget.scope();
        let mut cumulator = Self::new(tf, spec);
        let (closed, state) = if fine.height() == 0 {
            let empty = fine.try_clone_in_budget(&mut scope)?;
            let closed = cumulator.spec.empty_aggregate_frame(&empty, &mut scope)?;
            (Some(closed), FormingState::EmptySeed(empty))
        } else {
            cumulator.stage_grouped(fine, true, &mut scope)?
        };
        let mut forming = FormingBar::from_admitted(tf, cumulator.spec.clone(), FormingState::Unseeded);
        forming.transition(Some(state), None, false).land();
        forming.admit_in(&mut scope)?;
        if let Some(closed) = &closed {
            closed.admit_storage_in(&mut scope)?;
        }
        cumulator.forming = Some(forming);
        cumulator.closed = closed;
        scope.commit();
        Ok(cumulator)
    }

    /// Append fine rows as one atomic operation, retaining the trailing period.
    pub fn append(&mut self, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<()> {
        let raw = self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed);
        if raw.is_none() {
            self.spec.check(fine)?;
        }
        let (timestamps, fine_tz) = cumulation_index(fine)?;
        if timestamps.is_empty() {
            if let Some(raw) = raw {
                budget.transient(|scope| raw.plan_append_in_window(fine, 0, 0, scope).map(drop))?;
            }
            return Err(VolasError::Value("the data frame to be appended is empty".into()));
        }
        let mut scope = budget.scope();
        if let Some(closed) = &self.closed {
            closed.admit_storage_in(&mut scope)?;
        }
        if let Some(forming) = &self.forming {
            forming.admit_in(&mut scope)?;
        }

        if let Some(forming) = &mut self.forming {
            if let (1, Some(current)) = (timestamps.len(), forming.current_row()) {
                let tz = current.index().tz();
                let key = self.tf.period_start(timestamps[0], &tz)?;
                let error = if Some(key) == forming.open_key() {
                    match forming.fold_bar(fine, 0, &mut scope) {
                        Ok(_) => {
                            scope.commit();
                            return Ok(());
                        }
                        Err(error) => error,
                    }
                } else {
                    let closing = Some(current.try_clone_in_budget(&mut scope)?);
                    match forming.prepare(
                        FormingEdit::Append { fine, tz: fine_tz, index_name: fine.index().name() },
                        |_, _| Ok(()), &mut scope,
                    ) {
                        Ok(transition) => {
                            land_closed(&mut self.closed, closing, &mut scope)?;
                            transition.land();
                            scope.commit();
                            return Ok(());
                        }
                        Err(error) => error.into(),
                    }
                };
                if !matches!(error, VolasError::Overflow(_) | VolasError::PrecisionLoss(_)) {
                    return Err(error);
                }
            }
        }

        let (closing, state) = self.stage_grouped(fine, false, &mut scope)?;
        if let Some(forming) = &mut self.forming {
            let transition = forming.transition(Some(state), None, false);
            land_closed(&mut self.closed, closing, &mut scope)?;
            transition.land();
        } else {
            let mut forming = FormingBar::from_admitted(self.tf, self.spec.clone(), FormingState::Unseeded);
            forming.admit_in(&mut scope)?;
            let transition = forming.transition(Some(state), None, false);
            land_closed(&mut self.closed, closing, &mut scope)?;
            transition.land();
            self.forming = Some(forming);
        }
        scope.commit();
        Ok(())
    }

    fn stage_grouped(
        &self,
        fine: &DataFrame,
        materializing: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(Option<DataFrame>, FormingState)> {
        let mut scope = budget.scope();
        let raw = match self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed) {
            Some(held) => {
                let mut raw = held.try_clone_in_budget(&mut scope)?;
                raw.append_in_window(fine, 0, 0, &mut scope)?;
                Cow::Owned(raw)
            }
            None => Cow::Borrowed(fine),
        };
        let (ts, tz) = cumulation_index(&raw)?;
        let runs = PeriodRuns::new(ts, self.tf, tz, &mut scope)?;
        let (closing, bars, aggregate) =
            CumulatePlan::new(&raw, ts, &runs, &self.spec, materializing, &mut scope)?
                .execute(&mut scope, &self.spec, tz)?;
        let key = *runs.keys.as_slice().last().expect("non-empty cumulation has a period");
        bars.admit_storage_in(&mut scope)?;
        if let Some(aggregate) = &aggregate {
            aggregate.current().admit_storage_in(&mut scope)?;
        }
        if let Some(closing) = &closing {
            closing.admit_storage_in(&mut scope)?;
        }
        scope.commit();
        Ok((closing, FormingState::Open { bars, key, aggregate }))
    }

    /// Closed periods plus the current coarse row. The serving budget keeps
    /// the returned storage charged through its last view. Shared capacity
    /// is charged once.
    pub fn frame(&self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let open = self.last(&mut scope)?;
        let frame = match (&self.closed, open) {
            (Some(closed), Some(open)) => {
                closed.admit_storage_in(&mut scope)?;
                concat_snapshot(closed, &open, &mut scope)?
            }
            (Some(closed), None) => closed.try_clone_in_budget(&mut scope)?,
            (None, Some(open)) => open,
            (None, None) => DataFrame::from_columns_in_budget(Vec::new(), Vec::new(), 0, &mut scope)?,
        };
        scope.commit();
        Ok(frame)
    }

    /// Consume this cumulator and return its frame and independently owned
    /// forming period on the serving budget.
    pub fn into_parts(self, budget: &mut MemoryBudget) -> Result<(DataFrame, Option<FormingBar>)> {
        self.into_output(true, budget)
    }

    /// Consume this cumulator and return its coarse frame.
    pub fn into_frame(self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.into_output(false, budget).map(|(frame, _)| frame)
    }

    fn into_output(
        mut self,
        keep_forming: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(DataFrame, Option<FormingBar>)> {
        let mut scope = budget.scope();
        let open = self.last(&mut scope)?;
        if !keep_forming {
            self.forming = None;
        }
        if let Some(forming) = &self.forming {
            forming.admit_in(&mut scope)?;
        }
        if let Some(closed) = &self.closed {
            closed.admit_storage_in(&mut scope)?;
        }
        land_closed(&mut self.closed, open, &mut scope)?;
        let frame = match self.closed {
            Some(frame) => frame,
            None => DataFrame::from_columns_in_budget(Vec::new(), Vec::new(), 0, &mut scope)?,
        };
        scope.commit();
        Ok((frame, self.forming))
    }

    /// Return the currently open coarse row, if any. Its backing allocations
    /// stay charged until the last view drops. Shared capacity counts once.
    pub fn last(&self, budget: &mut MemoryBudget) -> Result<Option<DataFrame>> {
        let Some(forming) = &self.forming else { return Ok(None) };
        let mut scope = budget.scope();
        let row = match (forming.current_row(), forming.bars()) {
            (Some(row), _) => Some(row.try_clone_in_budget(&mut scope)?),
            (None, Some(bars)) => {
                Some(aggregate_bound_period(bars, &self.spec, self.tf, &bars.index().tz(),
                    bars.index().name(), &mut scope)?)
            }
            (None, None) => None,
        };
        scope.commit();
        Ok(row)
    }

    /// The retained period or raw schema seed.
    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_ref()
    }
}

fn land_closed(
    closed: &mut Option<DataFrame>, incoming: Option<DataFrame>, budget: &mut MemoryBudget,
) -> Result<()> {
    if let Some(incoming) = incoming {
        if let Some(target) = closed {
            target.append_new_with_budget(&incoming, budget)?;
        } else {
            *closed = Some(incoming);
        }
    }
    Ok(())
}

fn cumulation_index(frame: &DataFrame) -> Result<(&[i64], &Tz)> {
    crate::time_frame::require_datetime(frame.index(), true, "cumulation target must have a DatetimeIndex")
}

/// Materialize closed rows and the open row into a single snapshot with
/// exact-capacity value and label buffers.
fn concat_snapshot(
    closed: &DataFrame,
    open: &DataFrame,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let total_rows = closed
        .height()
        .checked_add(open.height())
        .ok_or_else(|| capacity_overflow("cumulated frame height"))?;
    let (closed_ts, tz) = cumulation_index(closed)?;
    let (open_ts, _) = cumulation_index(open)?;
    let width = closed.width();
    let total_bytes = closed
        .columns()
        .iter()
        .zip(open.columns())
        .fold(0u128, |acc, (c, o)| {
            acc.saturating_add(c.slice_bytes(0, c.len()))
                .saturating_add(o.slice_bytes(0, o.len()))
        });
    let mut scope = budget.scope();
    scope.check_transient(total_rows, total_bytes, ROLE)?;
    let idx_ws = scope.workspace(ROLE);
    let mut ts = idx_ws.vec(total_rows)?;
    ts.try_extend_from_slice(closed_ts, &idx_ws)?;
    ts.try_extend_from_slice(open_ts, &idx_ws)?;
    let index = volas_core::Index::new_in_budget(
        closed.index().name().map(str::to_owned),
        IndexKind::Datetime(Buffer::from_admitted(ts, &idx_ws)?, tz.clone()),
        &mut scope,
    )?;
    let col_ws = scope.workspace(ROLE);
    let mut columns = col_ws.vec(width)?;
    for (c_col, o_col) in closed.columns().iter().zip(open.columns()) {
        let segs = [
            ColumnSegment::Slice(c_col, 0..c_col.len()),
            ColumnSegment::Slice(o_col, 0..o_col.len()),
        ];
        columns.try_push(volas_core::Column::join_segments_in(&segs, &mut scope)?, &col_ws)?;
    }
    let name_ws = scope.workspace(ROLE);
    let mut names = name_ws.vec(width)?;
    for name in closed.names() {
        names.try_push(name.clone(), &name_ws)?;
    }
    let frame = DataFrame::from_admitted_parts(names, columns, index, &mut scope)?;
    scope.commit();
    Ok(frame)
}

/// One-shot resample of `df` (must have a `DatetimeIndex`) into `tf` periods.
///
/// # Errors
///
/// Returns an error if `df` lacks a `DatetimeIndex`, `spec` is incompatible with `df`,
/// aggregation overflows, or allocation fails.
pub fn cumulate(df: &DataFrame, tf: TimeFrame, spec: &AggSpec) -> Result<DataFrame> {
    let mut budget = MemoryBudget::host_default();
    Cumulator::from_frame_in_budget(df, tf, spec.clone(), &mut budget)?.into_frame(&mut budget)
}

/// Split a sorted timestamp slice into `[start, end)` runs of the same period
/// (equal [`TimeFrame::period_start`] on `tz`'s local grid).
struct PeriodRuns {
    keys: AdmittedVec<i64>,
    starts: AdmittedVec<usize>,
    kept: AdmittedVec<usize>,
}

impl PeriodRuns {
    fn new(ts: &[i64], tf: TimeFrame, tz: &Tz, budget: &mut MemoryBudget) -> Result<Self> {
        let workspace = budget.workspace("period runs");
        let kept = row_positions(ts.len(), budget)?;
        let mut runs = Self { keys: workspace.vec(0)?, starts: workspace.vec(0)?, kept };
        let mut cursor = tf.period_cursor(tz);
        for (i, &stamp) in ts.iter().enumerate() {
            let key = cursor.period_start(stamp)?;
            if runs.keys.as_slice().last() != Some(&key) {
                push_run(&mut runs.keys, key, &workspace)?;
                push_run(&mut runs.starts, i, &workspace)?;
            }
        }
        Ok(runs)
    }

    fn groups(&self, count: usize, raw_height: usize) -> Result<RowGroups<'_>> {
        let starts = self.starts.as_slice();
        RowGroups::from_offsets(
            &self.kept.as_slice()[..starts[count]], &starts[..=count], raw_height,
        ).map_err(|(_, error)| error)
    }
}

fn push_run<T>(
    runs: &mut AdmittedVec<T>, value: T, workspace: &volas_core::materialization::AdmittedWorkspace,
) -> Result<()> {
    if runs.len() == runs.capacity() {
        let additional = runs.capacity().max(4);
        runs.try_reserve_exact(additional, workspace)?;
    }
    runs.try_push(value, workspace)
}

struct CumulatePlan<'g, 's> {
    closing: Option<(FrameFold<'g, 's>, GridLabels<'g>)>,
    open_start: usize,
    open_ts: &'s [i64],
    aggregate: RunningAggregatePlan<'g, 's>,
    source: &'s DataFrame,
}

impl<'g, 's> CumulatePlan<'g, 's> {
    fn new(
        raw: &'s DataFrame,
        ts: &'s [i64],
        runs: &'g PeriodRuns,
        spec: &AggSpec,
        materializing: bool,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let closed = runs.keys.len() - 1;
        let start = runs.starts.as_slice()[closed];
        let closing = if closed != 0 {
            let groups = runs.groups(closed, raw.height())?;
            let capacity = if materializing {
                closed.checked_mul(2)
                    .ok_or_else(|| capacity_overflow("closed periods"))?
                    .max(4)
            } else {
                closed
            };
            let labels = GridLabels::new(&runs.keys.as_slice()[..closed], capacity);
            let spare = materializing.then(|| OpenSpare {
                closed_groups: closed,
                rows: closed,
                open: start..raw.height(),
            });
            let fold = FrameFold::new_with_offsets(
                raw,
                groups,
                Some(&runs.starts.as_slice()[..=closed]),
                spec,
                spare,
                budget,
            )?;
            fold.check()?;
            Some((fold, labels))
        } else {
            None
        };
        let aggregate = RunningAggregatePlan::new(
            raw,
            &runs.kept.as_slice()[start..],
            runs.keys.as_slice()[closed..].first_chunk::<1>().unwrap(),
            spec,
            budget,
        )?;
        Ok(Self {
            closing,
            open_start: start,
            open_ts: &ts[start..],
            aggregate,
            source: raw,
        })
    }

    fn execute(
        self,
        budget: &mut MemoryBudget,
        spec: &AggSpec,
        tz: &Tz,
    ) -> Result<(Option<DataFrame>, DataFrame, Option<RunningAggregate>)> {
        let mut scope = budget.scope();
        let closing_bytes = self.closing.as_ref().map_or(0, |(fold, _)| fold.estimated_bytes());
        let open_bytes = slice_copy_bytes(self.source, self.open_start..self.source.height());
        let agg_bytes = self.aggregate.estimated_bytes();
        let total_bytes = closing_bytes
            .saturating_add(open_bytes)
            .saturating_add(agg_bytes);
        scope.check_transient(self.source.height(), total_bytes, ROLE)?;
        let name = self.source.index().name();
        let closing = match self.closing {
            Some((fold, labels)) => {
                Some(fold.execute(labels.execute(name, tz, &mut scope)?, &mut scope, None)?)
            }
            None => None,
        };
        let open = own_slice(
            self.source,
            self.open_start..self.source.height(),
            self.open_ts,
            name,
            tz,
            &mut scope,
        )?;
        let aggregate = defer_overflow(self.aggregate.execute(spec, tz, None, &mut scope))?;
        scope.commit();
        Ok((closing, open, aggregate))
    }
}

/// Aggregate one period's raw bars into a single coarse row (1-row frame) on the
/// period grid of `tz` — the zone that owns the grid (a tf frame's own zone, never
/// an incoming bar's). The index label is the period's grid **start**,
/// [`TimeFrame::period_start`] of the first raw timestamp, in `tz`. Sub-day
/// labels follow the local grid and longer periods follow the local calendar.
///
/// # Errors
///
/// Returns an error if `bars` is empty or lacks a `DatetimeIndex`, `spec` is incompatible,
/// period bucketing overflows, or allocation fails.
pub fn aggregate_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
) -> Result<DataFrame> {
    aggregate_period_named(
        period,
        spec,
        tf,
        tz,
        period.index().name(),
        &mut MemoryBudget::host_default(),
    )
}

pub(crate) fn aggregate_period_named(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    spec.check(period)?;
    aggregate_bound_period(period, spec, tf, tz, name, budget)
}

fn aggregate_bound_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let key = [period_key(period, tf, tz)?];
    let mut scope = budget.scope();
    let positions = row_positions(period.height(), &mut scope)?;
    let groups = RowGroups::single(positions.as_slice(), period.height()).map_err(|(_, error)| error)?;
    let fold = FrameFold::new(period, groups, spec, None, &mut scope)?;
    fold.check()?;
    let labels = GridLabels::new(&key, 1);
    let output = fold.execute(labels.execute(name, tz, &mut scope)?, &mut scope, None)?;
    drop(positions);
    output.admit_storage_in(&mut scope)?;
    scope.commit();
    Ok(output)
}

#[cfg(test)]
mod tests;
