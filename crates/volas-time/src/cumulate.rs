//! Cumulation: group fine bars into coarser periods and aggregate.

use std::borrow::Cow;

use volas_core::column::join::ColumnSegment;
use volas_core::materialization::{capacity_overflow, AdmittedVec, AllocSink};
use volas_core::{
    DataFrame, IndexKind, InstantNs, MemoryBudget, Result, RowGroups, Tz, VolasError,
};

use crate::agg::AggSpec;
use crate::error::TimeError;
use crate::fold_plan::{
    defer_overflow, own_slice_bytes, own_slice_parts_in, row_positions, FrameFold, GridLabels,
    OpenSpare, ROLE,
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
    pub fn from_frame(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
    ) -> std::result::Result<Self, TimeError> {
        Self::from_frame_in_budget(fine, tf, spec, &mut MemoryBudget::unbounded())
    }

    /// Ingest an initial batch. A representability error in the open period
    /// is reported when its aggregate is requested or the period closes.
    pub fn from_frame_in_budget(
        fine: &DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, TimeError> {
        spec.check(fine)?;
        cumulation_index(fine)?;
        let mut cumulator = Self::new(tf, spec);
        let (closed, state) = if fine.height() == 0 {
            let empty = fine.try_clone_in_budget(budget)?;
            let closed = cumulator.spec.empty_aggregate_frame(&empty, budget)?;
            (Some(closed), FormingState::EmptySeed(empty))
        } else {
            cumulator.stage_grouped(fine, true, budget)?
        };
        let mut scope = budget.scope();
        let admitted_spec = cumulator.spec.admitted_in(&mut scope)?;
        let forming = FormingBar::from_admitted(tf, admitted_spec, state);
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
    pub fn append(
        &mut self,
        fine: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), TimeError> {
        let raw = self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed);
        if raw.is_none() {
            self.spec.check(fine)?;
        }
        let (timestamps, fine_tz) = cumulation_index(fine)?;
        if timestamps.is_empty() {
            if let Some(raw) = raw {
                raw.plan_append_in_window(fine, 0, 0, budget)?;
            }
            return Err(VolasError::Value("the data frame to be appended is empty".into()).into());
        }
        let _held = {
            let mut scope = budget.scope();
            if let Some(closed) = &self.closed {
                closed.admit_storage_in(&mut scope)?;
            }
            if let Some(forming) = &self.forming {
                forming.admit_in(&mut scope)?;
            }
            scope.commit_leased()
        };

        if let Some(forming) = &mut self.forming {
            if let (1, Some(current)) = (timestamps.len(), forming.current_row()) {
                let tz = current.index().tz();
                let key = InstantNs(self.tf.period_start(timestamps[0], &tz)?);
                let closing = if forming.open_key_ns().is_some_and(|open| key > open) {
                    Some(current.try_clone_in_budget(budget)?)
                } else {
                    None
                };
                match forming.prepare(
                    FormingEdit::Append { fine, tz: fine_tz, index_name: fine.index().name() },
                    |_, _| Ok(()),
                    budget,
                ) {
                    Ok(transition) => {
                        land_closed(&mut self.closed, closing, budget)?;
                        transition.land();
                        let mut scope = budget.scope();
                        if let Some(closed) = &self.closed {
                            closed.admit_storage_in(&mut scope)?;
                        }
                        if let Some(forming) = &self.forming {
                            forming.admit_in(&mut scope)?;
                        }
                        scope.commit();
                        return Ok(());
                    }
                    Err(TimeError::Core(VolasError::Overflow(_) | VolasError::PrecisionLoss(_))) => {}
                    Err(error) => return Err(error),
                }
            }
        }

        let (closing, state) = self.stage_grouped(fine, false, budget)?;
        if let Some(forming) = &mut self.forming {
            let transition = forming.transition(Some(state), None, false);
            land_closed(&mut self.closed, closing, budget)?;
            transition.land();
            let mut scope = budget.scope();
            if let Some(closed) = &self.closed {
                closed.admit_storage_in(&mut scope)?;
            }
            if let Some(forming) = &self.forming {
                forming.admit_in(&mut scope)?;
            }
            scope.commit();
        } else {
            let forming = {
                let mut scope = budget.scope();
                let admitted_spec = self.spec.admitted_in(&mut scope)?;
                let forming = FormingBar::from_admitted(self.tf, admitted_spec, state);
                forming.admit_in(&mut scope)?;
                scope.commit();
                forming
            };
            land_closed(&mut self.closed, closing, budget)?;
            self.forming = Some(forming);
            let mut scope = budget.scope();
            if let Some(closed) = &self.closed {
                closed.admit_storage_in(&mut scope)?;
            }
            if let Some(forming) = &self.forming {
                forming.admit_in(&mut scope)?;
            }
            scope.commit();
        }
        Ok(())
    }

    fn stage_grouped(
        &self,
        fine: &DataFrame,
        materializing: bool,
        budget: &mut MemoryBudget,
    ) -> Result<(Option<DataFrame>, FormingState)> {
        let raw = match self.forming.as_ref().and_then(FormingBar::raw_bars_or_seed) {
            Some(held) => {
                let mut raw = held.try_clone_in_budget(budget)?;
                raw.append_in_window(fine, 0, 0, budget)?;
                Cow::Owned(raw)
            }
            None => Cow::Borrowed(fine),
        };
        let (ts, tz) = cumulation_index(&raw)?;
        let runs = PeriodRuns::new(ts, self.tf, tz, budget)?;
        let (closing, bars, aggregate) =
            CumulatePlan::new(&raw, ts, &runs, &self.spec, materializing, budget)?
                .execute(budget, &self.spec, tz)?;
        let key = InstantNs(*runs.keys.as_slice().last().expect("non-empty cumulation has a period"));
        let mut scope = budget.scope();
        bars.admit_storage_in(&mut scope)?;
        if let Some(aggregate) = &aggregate {
            aggregate.current().admit_storage_in(&mut scope)?;
        }
        if let Some(closing) = &closing {
            closing.admit_storage_in(&mut scope)?;
        }
        scope.commit();
        Ok((closing, FormingState::open(bars, key, aggregate)))
    }

    /// Closed periods plus the current coarse row. The serving budget keeps
    /// the returned storage charged through its last view. Shared capacity
    /// is charged once.
    pub fn frame(&self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let _held = {
            let mut scope = budget.scope();
            if let Some(closed) = &self.closed {
                closed.admit_storage_in(&mut scope)?;
            }
            scope.commit_leased()
        };
        let open = self.last(budget)?;
        match (&self.closed, open) {
            (Some(closed), Some(open)) => concat_snapshot(closed, &open, budget),
            (Some(closed), None) => closed.try_clone_in_budget(budget),
            (None, Some(open)) => Ok(open),
            (None, None) => DataFrame::from_columns_in_budget(Vec::new(), Vec::new(), 0, budget),
        }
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
        let open = self.last(budget)?;
        if !keep_forming {
            self.forming = None;
        }
        let _held = {
            let mut scope = budget.scope();
            if let Some(forming) = &self.forming {
                forming.admit_in(&mut scope)?;
            }
            if let Some(closed) = &self.closed {
                closed.admit_storage_in(&mut scope)?;
            }
            scope.commit_leased()
        };
        land_closed(&mut self.closed, open, budget)?;
        let frame = match self.closed {
            Some(frame) => frame,
            None => DataFrame::from_columns_in_budget(Vec::new(), Vec::new(), 0, budget)?,
        };
        let mut scope = budget.scope();
        if let Some(forming) = &self.forming {
            forming.admit_in(&mut scope)?;
        }
        frame.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok((frame, self.forming))
    }

    /// Return the currently open coarse row, if any. Its backing allocations
    /// stay charged until the last view drops. Shared capacity counts once.
    pub fn last(&self, budget: &mut MemoryBudget) -> Result<Option<DataFrame>> {
        let Some(forming) = &self.forming else { return Ok(None) };
        match (forming.current_row(), forming.bars()) {
            (Some(row), _) => Ok(Some(row.try_clone_in_budget(budget)?)),
            (None, Some(bars)) => Ok(Some(aggregate_bound_period(
                bars,
                &self.spec,
                self.tf,
                &bars.index().tz(),
                bars.index().name(),
                budget,
            )?)),
            (None, None) => Ok(None),
        }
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
    let mut scope = budget.scope();
    let (names, columns, index) = {
        let mut sink = scope.sink(ROLE);
        let mut ts = sink.vec::<i64>(total_rows)?;
        ts.try_extend_from_slice(closed_ts, &mut sink)?;
        ts.try_extend_from_slice(open_ts, &mut sink)?;
        let ts_buf = sink.buffer(ts)?;
        let mut columns = sink.vec::<volas_core::Column>(width)?;
        let mut names = sink.vec::<String>(width)?;
        let index = volas_core::Index::new_in(
            closed.index().name().map(str::to_owned),
            IndexKind::Datetime(ts_buf, tz.clone()),
            &mut sink,
        )?;
        for (c_col, o_col) in closed.columns().iter().zip(open.columns()) {
            let segs = [
                ColumnSegment::Slice(c_col, 0..c_col.len()),
                ColumnSegment::Slice(o_col, 0..o_col.len()),
            ];
            let joined = volas_core::column::join::join_segments_in(&segs, &mut sink)?;
            columns.try_push(joined, &mut sink)?;
        }
        for name in closed.names() {
            names.try_push(name.clone(), &mut sink)?;
        }
        (names, columns, index)
    };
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
pub fn cumulate(
    df: &DataFrame,
    tf: TimeFrame,
    spec: &AggSpec,
) -> std::result::Result<DataFrame, TimeError> {
    let mut budget = MemoryBudget::unbounded();
    Cumulator::from_frame_in_budget(df, tf, spec.clone(), &mut budget)?
        .into_frame(&mut budget)
        .map_err(Into::into)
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
        let kept = row_positions(ts.len(), budget)?;
        let mut scope = budget.scope();
        let runs = {
            let mut sink = scope.sink("period runs");
            let mut runs = Self { keys: sink.vec(0)?, starts: sink.vec(0)?, kept };
            let mut cursor = tf.period_cursor(tz);
            for (i, &stamp) in ts.iter().enumerate() {
                let key = cursor.period_start(stamp)?;
                if runs.keys.as_slice().last() != Some(&key) {
                    push_run(&mut runs.keys, key, &mut sink)?;
                    push_run(&mut runs.starts, i, &mut sink)?;
                }
            }
            runs
        };
        scope.commit();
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
    runs: &mut AdmittedVec<T>, value: T, sink: &mut AllocSink<'_, '_>,
) -> Result<()> {
    if runs.len() == runs.capacity() {
        let additional = runs.capacity().max(4);
        runs.try_reserve_exact(additional, sink)?;
    }
    runs.try_push(value, sink)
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
            let fold = FrameFold::new(raw, groups, spec, spare, budget)?;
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
        let closing_bytes = self.closing.as_ref().map_or(0, |(fold, labels)| {
            labels.bytes().saturating_add(fold.execute_bytes())
        });
        let open_bytes = own_slice_bytes(
            self.source,
            self.open_start..self.source.height(),
            self.open_ts,
        );
        let agg_bytes = self.aggregate.output_bytes(spec);
        let total_bytes = closing_bytes
            .saturating_add(open_bytes)
            .saturating_add(agg_bytes);
        let name = self.source.index().name();
        let width = self.source.width();
        let mut scope = budget.scope();
        if let Some((fold, _)) = &self.closing {
            fold.admit_shared(&mut scope)?;
        }
        self.aggregate.admit_shared(&mut scope)?;
        let (closing_parts, open_parts, agg_parts) = {
            let mut sink = scope.pre_reserve(ROLE, width, total_bytes)?;
            let closing_parts = match self.closing {
                Some((fold, labels)) => {
                    let index = labels.execute_in(name, tz, &mut sink)?;
                    let (names, columns) = fold.execute_parts_in(&mut sink, None, None)?;
                    Some((names, columns, index))
                }
                None => None,
            };
            let open_parts = own_slice_parts_in(
                self.source,
                self.open_start..self.source.height(),
                self.open_ts,
                name,
                tz,
                &mut sink,
            )?;
            let agg_parts = defer_overflow(
                self.aggregate.execute_parts_in(spec, name, tz, None, None, &mut sink),
            )?;
            (closing_parts, open_parts, agg_parts)
        };
        let closing = match closing_parts {
            Some((names, columns, index)) => {
                Some(DataFrame::from_admitted_parts(names, columns, index, &mut scope)?)
            }
            None => None,
        };
        let (open_names, open_cols, open_index) = open_parts;
        let open = DataFrame::from_admitted_parts(open_names, open_cols, open_index, &mut scope)?;
        let aggregate = match agg_parts {
            Some((names, columns, index, checkpoint)) => Some(RunningAggregate::from_parts(
                names, columns, index, checkpoint, &mut scope,
            )?),
            None => None,
        };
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
) -> std::result::Result<DataFrame, TimeError> {
    aggregate_period_named(
        period,
        spec,
        tf,
        tz,
        period.index().name(),
        &mut MemoryBudget::unbounded(),
    )
}

pub(crate) fn aggregate_period_named(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> std::result::Result<DataFrame, TimeError> {
    spec.check(period)?;
    aggregate_bound_period(period, spec, tf, tz, name, budget).map_err(Into::into)
}

fn aggregate_bound_period(
    period: &DataFrame,
    spec: &AggSpec,
    tf: TimeFrame,
    tz: &Tz,
    name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let key = [period_key(period, tf, tz)?.0];
    let positions = row_positions(period.height(), budget)?;
    let groups = RowGroups::single(positions.as_slice(), period.height()).map_err(|(_, error)| error)?;
    let fold = FrameFold::new(period, groups, spec, None, budget)?;
    fold.check()?;
    let labels = GridLabels::new(&key, 1);
    let index = labels.execute(name, tz, budget)?;
    let output = fold.execute(index, budget, None)?;
    drop(positions);
    let mut scope = budget.scope();
    output.admit_storage_in(&mut scope)?;
    scope.commit();
    Ok(output)
}

#[cfg(test)]
mod tests;
