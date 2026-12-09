//! Cumulation: group fine bars into coarser periods and aggregate.

use std::borrow::Cow;

use volas_core::{Column, DataFrame, Derivation, IndexKind, MaterializationPlan, MemoryBudget, Result, RowGroups, Tz, VolasError};
use crate::fold_plan::{defer_overflow, frame_output_floor, row_positions, words, FrameFold, GridLabels, OpenSpare, ROLE};
use crate::period_aggregate::PeriodPlan;

use crate::agg::AggSpec;
use crate::open_period::OpenPeriod;
use crate::RawFineInput;
use crate::PeriodAggregate;
use crate::time_frame::TimeFrame;

/// The displayed frame and the state of its optional open period.
pub type CumulatorParts = (DataFrame, Option<OpenPeriod>, Option<PeriodAggregate>, Option<DataFrame>);

/// A stateful, incremental OHLCV cumulator (the live `cum_append` engine). The
/// currently-open period's bars are held explicitly as an [`OpenPeriod`] — there is
/// no hidden frame metadata.
pub struct Cumulator {
    tf: TimeFrame,
    spec: AggSpec,
    /// Finalized coarse rows (closed periods).
    closed: Option<DataFrame>,
    /// The input schema of a zero-row seed, including its time grid.
    empty_seed: Option<DataFrame>,
    /// The fine bars of the still-open (last) period.
    open: Option<OpenPeriod>,
    /// Absent only before any bar or while the open period cannot aggregate (an
    /// integer overflow is reported by frame/last, or when the period closes).
    aggregate: Option<PeriodAggregate>,
    fold_layout: Option<volas_core::FoldLayout>,
}

impl Cumulator {
    /// A fresh cumulator for `tf` with aggregation `spec`.
    pub fn new(tf: TimeFrame, spec: AggSpec) -> Self {
        Cumulator {
            tf,
            spec,
            closed: None,
            empty_seed: None,
            open: None,
            aggregate: None,
            fold_layout: None,
        }
    }

    /// Construct and ingest an initial batch, reserving its closed output for
    /// consuming materialization and the first live append. An unrepresentable
    /// open result is reported when requested or closed. An empty datetime batch
    /// keeps its schema without an open period.
    pub fn from_frame(fine: &DataFrame, tf: TimeFrame, spec: AggSpec) -> Result<Self> {
        let mut cumulator = Self::new(tf, spec);
        if fine.height() == 0 {
            // A one-shot empty result still owns its schema and datetime grid. Live
            // append keeps its non-empty contract; no open period exists to fold yet.
            cumulator.spec.check(fine)?;
            if !matches!(fine.index().kind(), IndexKind::Datetime(..)) {
                return Err(VolasError::Value("cumulation target must have a DatetimeIndex".into()));
            }
            let empty = fine.derive_slice(0, 0, Derivation::NewSeries)?;
            cumulator.closed = Some(empty_aggregate(&empty, &cumulator.spec)?);
            cumulator.empty_seed = Some(empty);
        } else {
            cumulator.append_inner(fine, true)?;
        }
        Ok(cumulator)
    }

    /// Construct from a raw feed admitted through the cumulation re-send boundary.
    pub fn from_raw(fine: &RawFineInput, tf: TimeFrame, spec: AggSpec) -> Result<Self> {
        Self::from_frame(&fine.frame, tf, spec)
    }

    /// Feed validated raw fine bars; equal consecutive timestamps were collapsed
    /// at raw admission, before any ordinary frame exists.
    pub fn append_raw(&mut self, fine: &RawFineInput) -> Result<()> {
        self.append(&fine.frame)
    }

    /// Feed fine bars (must have a `DatetimeIndex`). Periods that close are
    /// finalized; the trailing period stays open for the next call. All or nothing:
    /// the closed rows and the next open period are built aside, and the cumulator
    /// takes them only once every step has succeeded, so on an error it is unchanged.
    pub fn append(&mut self, fine: &DataFrame) -> Result<()> {
        self.append_inner(fine, false)
    }

    fn append_inner(&mut self, fine: &DataFrame, materializing: bool) -> Result<()> {
        if fine.height() == 0 {
            return Err(VolasError::Value(
                "the data frame to be appended is empty".into(),
            ));
        }
        self.spec.check(fine)?;

        let mut budget = MemoryBudget::host_default();
        match self.append_one(fine, &mut budget) {
            Ok(true) => return Ok(()),
            // The general fold distinguishes an overflowing open period from
            // a period that must be finalized before publishing the input.
            Ok(false) | Err(VolasError::Overflow(_)) => {}
            Err(error) => return Err(error),
        }

        // raw = the still-open period's bars + the incoming bars.
        let raw = match &self.open {
            Some(open) => {
                let mut raw = open.bars().clone();
                raw.append(fine)?;
                Cow::Owned(raw)
            }
            None => match &self.empty_seed {
                // An empty seed has no open bars, but owns the schema and grid.
                // Normal frame admission converts the incoming zone and dtypes
                // before period boundaries are computed.
                Some(empty) => {
                    let mut raw = empty.clone();
                    raw.append(fine)?;
                    Cow::Owned(raw)
                }
                None if fine.has_computed() => Cow::Owned(fine.derive_slice(0, fine.height(), Derivation::NewSeries)?),
                None => Cow::Borrowed(fine),
            },
        };

        let (ts, tz): (&[i64], &Tz) = match raw.index().kind() {
            IndexKind::Datetime(v, tz) if raw.index().is_strict_datetime() => (v, tz),
            _ => {
                return Err(VolasError::Value(
                    "cumulation target must have a DatetimeIndex".into(),
                ))
            }
        };

        // Index admission owns the no-NaT / strict-order proof. Cumulation
        // consumes that stored fact instead of rescanning the timeline.
        let runs = PeriodRuns::new(ts, self.tf, tz, &mut budget)?;
        let (closing, open, aggregate) =
            CumulatePlan::new(&raw, &runs, &self.spec, materializing, &budget)?
                .execute(&mut budget, &self.spec, self.tf, tz)?;

        // Commit: one atomic append of the closed rows, then the open period.
        if let Some(rows) = closing {
            match &mut self.closed {
                Some(closed) => closed.append_new_with_budget(&rows, Some(&mut budget))?,
                None => self.closed = Some(rows),
            }
        }
        self.open = Some(open);
        self.aggregate = aggregate;
        self.empty_seed = None;
        Ok(())
    }

    /// The live path never clones or scans the raw open period. Invalid / bulk
    /// feeds take the general transactional path, retaining its error ordering.
    fn append_one(&mut self, fine: &DataFrame, budget: &mut MemoryBudget) -> Result<bool> {
        let (Some(open), Some(aggregate)) = (&mut self.open, &mut self.aggregate) else { return Ok(false) };
        let IndexKind::Datetime(ts, _) = fine.index().kind() else { return Ok(false) };
        if ts.len() != 1 { return Ok(false); }
        let mut layout = self.fold_layout.clone();
        let admitted = volas_core::FoldLayout::admit_cached(
            &mut layout, None, open.bars(), fine,
            |n| self.spec.agg_for(n).as_combine_op(), self.spec.reduction_options(),
        )?;
        let proof = admitted.bar(0)?;
        let bars = proof.rows();
        let tz = open.bars().index().tz();
        let timed = crate::TimedBar::new(&proof, self.tf, &tz)?;
        let key = timed.key();
        let open_key = match aggregate.current().index().kind() {
            IndexKind::Datetime(keys, _) => keys[0],
            _ => unreachable!("an aggregate has a datetime index"), // LCOV_EXCL_LINE
        };
        if key > open_key && timed.timestamp() > open.last_ts() {
            let mut mat = MaterializationPlan::new(ROLE, 2);
            let open_plan = bars.plan_owned_slice(0, 1, &mut mat);
            let key = [key];
            let index = GridLabels::new(&mut mat, &key, 1);
            let row = proof.plan_reduction(&mut mat)?;
            let mut admitted = mat.admit(budget)?;
            let name = open.bars().index().name().map(str::to_owned);
            let next = OpenPeriod::new(open_plan.execute(&mut admitted, name.clone(), tz.clone())?)?;
            let current = row.execute(index.execute(name.as_deref(), &tz, &mut admitted)?, &mut admitted)?;
            let next_aggregate = Some(PeriodAggregate::from_current(current.into_frame(), &timed, budget)?);
            admitted.finish();
            match &mut self.closed {
                Some(closed) => closed.append_new_with_budget(aggregate.current(), Some(budget))?,
                None => self.closed = Some(aggregate.current().clone()),
            }
            self.open = Some(next);
            self.aggregate = next_aggregate;
        } else {
            let push = open.check_timed(&timed)?;
            aggregate.publish_bar(push, None, budget)?;
        }
        self.fold_layout = layout;
        Ok(true)
    }

    /// The current cumulated frame: closed periods plus the open period
    /// aggregated as the (live) last row.
    pub fn frame(&self) -> Result<DataFrame> {
        let open_coarse = self.last()?;
        match (&self.closed, open_coarse) {
            (Some(closed), Some(open)) => {
                let mut out = closed.clone();
                out.append(&open)?;
                Ok(out)
            }
            (Some(closed), None) => Ok(closed.clone()),
            (None, Some(open)) => Ok(open),
            (None, None) => DataFrame::new(Vec::new(), Vec::new(), None),
        }
    }

    /// Consume the output buffers, retaining the raw open bars and running aggregate
    /// for a caller that will continue the live series. Moves closed buffers without
    /// snapshot COW; `from_frame` reserves room for the forming row and live append.
    /// The fourth element is the zero-row raw seed from `from_frame`, if still held.
    /// Errors from the open period retain `last`'s timing.
    pub fn into_parts(self) -> Result<CumulatorParts> {
        let open_coarse = self.last()?;
        let Self { closed, open, aggregate, empty_seed, .. } = self;
        let frame = match (closed, open_coarse) {
            (Some(mut closed), Some(coarse)) => { closed.append(&coarse)?; closed }
            (Some(closed), None) => closed,
            (None, Some(coarse)) => coarse,
            (None, None) => DataFrame::new(Vec::new(), Vec::new(), None)?,
        };
        Ok((frame, open, aggregate, empty_seed))
    }

    /// Consume a one-shot cumulator without snapshotting its closed history.
    pub fn into_frame(self) -> Result<DataFrame> {
        self.into_parts().map(|(frame, _, _, _)| frame)
    }

    /// The current open period aggregated into a single (live) coarse bar, or
    /// `None` if nothing is open. O(columns) for a valid open aggregate.
    pub fn last(&self) -> Result<Option<DataFrame>> {
        if let Some(aggregate) = &self.aggregate { return Ok(Some(aggregate.current().clone())); }
        match &self.open {
            Some(open) => Ok(Some(aggregate_open(open, &self.spec, self.tf)?)),
            None => Ok(None),
        }
    }

    /// The still-open period's fine bars (`None` if nothing is open) — lets a caller
    /// carry the folding state forward after a one-shot `cumulate`, so further fine
    /// bars fold into the same forming period.
    pub fn open_period(&self) -> Option<&OpenPeriod> {
        self.open.as_ref()
    }

    /// The running state carried with the open period into a live frame.
    pub fn period_aggregate(&self) -> Option<&PeriodAggregate> {
        self.aggregate.as_ref()
    }
}

/// One-shot resample of `df` (must have a `DatetimeIndex`) into `tf` periods.
pub fn cumulate(df: &DataFrame, tf: TimeFrame, spec: &AggSpec) -> Result<DataFrame> {
    Cumulator::from_frame(df, tf, spec.clone())?.into_frame()
}

fn empty_aggregate(source: &DataFrame, spec: &AggSpec) -> Result<DataFrame> {
    let columns = source.names().iter().zip(source.columns()).map(|(name, column)| {
        let dtype = spec.agg_for(name).as_combine_op().result_dtype(column.dtype());
        if dtype == column.dtype() {
            Ok(column.clone())
        } else {
            Column::na_of(dtype, 0)
        }
    }).collect::<Result<Vec<_>>>()?;
    DataFrame::new(source.names().to_vec(), columns, Some((**source.index()).clone()))
}

/// The open period aggregated on the grid of its own bars' zone (every bar the
/// cumulator holds went through the datetime-index check of `append`).
fn aggregate_open(open: &OpenPeriod, spec: &AggSpec, tf: TimeFrame) -> Result<DataFrame> {
    aggregate_period(open.bars(), spec, tf, &open.bars().index().tz())
}

/// Split a sorted timestamp slice into `[start, end)` runs of the same period
/// (equal [`TimeFrame::period_start`] on `tz`'s local grid).
struct PeriodRuns {
    keys: Vec<i64>,
    starts: Vec<usize>,
    kept: Vec<usize>,
}

impl PeriodRuns {
    fn new(ts: &[i64], tf: TimeFrame, tz: &Tz, budget: &mut MemoryBudget) -> Result<Self> {
        let kept = row_positions(ts.len(), budget)?;
        let mut runs = Self { keys: Vec::new(), starts: Vec::new(), kept };
        let mut cursor = tf.period_cursor(tz);
        for (i, &stamp) in ts.iter().enumerate() {
            let key = cursor.period_start(stamp)?;
            if runs.keys.last() != Some(&key) {
                reserve_run(&mut runs.keys, budget)?;
                reserve_run(&mut runs.starts, budget)?;
                runs.keys.push(key);
                runs.starts.push(i);
            }
        }
        Ok(runs)
    }

    fn groups(&self, count: usize, raw_height: usize) -> Result<RowGroups<'_>> {
        RowGroups::from_offsets(&self.kept[..self.starts[count]], &self.starts[..=count], raw_height)
            .map_err(|(_, error)| error)
    }

}

fn reserve_run<T>(values: &mut Vec<T>, budget: &mut MemoryBudget) -> Result<()> {
    if values.len() == values.capacity() {
        let capacity = values.capacity().saturating_mul(2).max(4);
        let mut mat = MaterializationPlan::new(ROLE, capacity);
        let slot = words::<T>(&mut mat, capacity);
        // The current allocation is released by a successful reservation.
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        admitted.reserve_existing(slot, values, capacity - values.len())?;
        admitted.finish();
        drop(scope);
        let added = capacity - values.len();
        budget.charge_persistent(added, added as u128 * std::mem::size_of::<T>() as u128, ROLE)?;
    }
    Ok(())
}

struct CumulatePlan<'g, 's> {
    mat: MaterializationPlan,
    closing: Option<(FrameFold<'g, 's>, GridLabels<'g>)>,
    open: volas_core::FrameSlicePlan<'s>,
    aggregate: PeriodPlan<'g, 's>,
    source: &'s DataFrame,
}

impl<'g, 's> CumulatePlan<'g, 's> {
    fn new(
        raw: &'s DataFrame, runs: &'g PeriodRuns, spec: &AggSpec, materializing: bool, budget: &MemoryBudget,
    ) -> Result<Self> {
        let closed = runs.keys.len() - 1;
        let start = runs.starts[closed];
        let mut mat = MaterializationPlan::new(ROLE, closed + raw.height() - start);
        let closing = if closed != 0 {
            let groups = runs.groups(closed, raw.height())?;
            let capacity = if materializing { (closed * 2).max(4) } else { closed };
            let labels = GridLabels::new(&mut mat, &runs.keys[..closed], capacity);
            let spare = materializing.then(|| {
                let open_rows = raw.height() - start;
                let raw_bytes = frame_output_floor(raw, open_rows, |_, dtype| dtype)
                    + raw.index().slice_bytes(start, raw.height());
                OpenSpare {
                    closed_groups: closed,
                    rows: closed,
                    open: start..raw.height(),
                    coexisting_bytes: raw_bytes + PeriodPlan::output_floor(raw, open_rows, spec),
                    budget,
                }
            });
            let fold = FrameFold::new(&mut mat, raw, groups, spec, spare)?;
            fold.check()?;
            Some((fold, labels))
        } else {
            None
        };
        let open = raw.plan_owned_slice(start, raw.height(), &mut mat);
        let aggregate = PeriodPlan::new(&mut mat, raw, &runs.kept[start..], runs.keys[closed..].first_chunk::<1>().unwrap(), spec)?;
        Ok(Self { mat, closing, open, aggregate, source: raw })
    }

    fn execute(
        self, budget: &mut MemoryBudget, spec: &AggSpec, tf: TimeFrame, tz: &Tz,
    ) -> Result<(Option<DataFrame>, OpenPeriod, Option<PeriodAggregate>)> {
        let mut budget = budget.scope();
        let mut admitted = self.mat.admit(&mut budget)?;
        let name = self.source.index().name();
        let closing = match self.closing {
            Some((fold, labels)) => Some(fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted)?),
            None => None,
        };
        let open = OpenPeriod::new(self.open.execute(&mut admitted, name.map(str::to_owned), tz.clone())?)?;
        let aggregate = self.aggregate.execute(&mut admitted, spec, tf, tz, open.last_ts(), &mut budget);
        let aggregate = defer_overflow(aggregate)?;
        if aggregate.is_some() { admitted.finish(); }
        budget.commit();
        Ok((closing, open, aggregate))
    }
}

/// Aggregate one period's raw bars into a single coarse row (1-row frame) on the
/// period grid of `tz` — the zone that owns the grid (a tf frame's own zone, never
/// an incoming bar's). The index label is the period's grid **start**,
/// [`TimeFrame::period_start`] of the first raw timestamp (every TimeFrame has a
/// fixed grid origin and a bar's label is origin + n·delta, e.g. a 15-minute bar labels :00/:15/:30/:45 — never the first
/// raw timestamp, which can sit anywhere inside the period), in `tz`.
pub fn aggregate_period(period: &DataFrame, spec: &AggSpec, tf: TimeFrame, tz: &Tz) -> Result<DataFrame> {
    aggregate_period_named(period, spec, tf, tz, period.index().name(), &mut MemoryBudget::host_default())
}

pub(crate) fn aggregate_period_named(
    period: &DataFrame, spec: &AggSpec, tf: TimeFrame, tz: &Tz, name: Option<&str>, budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    let key = [period_key(period, tf, tz)?];
    let positions = row_positions(period.height(), budget)?;
    let groups = RowGroups::single(&positions, period.height()).map_err(|(_, error)| error)?;
    let mut mat = MaterializationPlan::new(ROLE, 1);
    let fold = FrameFold::new(&mut mat, period, groups, spec, None)?;
    fold.check()?;
    let labels = GridLabels::new(&mut mat, &key, 1);
    let mut admitted = mat.admit(budget)?;
    let output = fold.execute(labels.execute(name, tz, &mut admitted)?, &mut admitted)?;
    admitted.finish();
    Ok(output)
}

pub(crate) fn period_key(period: &DataFrame, tf: TimeFrame, tz: &Tz) -> Result<i64> {
    let ts: &[i64] = match period.index().kind() {
        IndexKind::Datetime(v, _) if !v.is_empty() => v,
        IndexKind::Datetime(..) => return Err(VolasError::Value("cumulation period has no bars".into())),
        _ => return Err(VolasError::Value("cumulation period must have a DatetimeIndex".into())),
    };
    let mut cursor = tf.period_cursor(tz);
    let start_ns = cursor.period_start(ts[0])?;
    for &ns in &ts[1..] {
        if cursor.period_start(ns)? != start_ns {
            return Err(VolasError::Value("cumulation period contains multiple periods".into()));
        }
    }

    Ok(start_ns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{datetime, Column, Index};

    #[test]
    fn materializing_checks_coexisting_outputs_before_pricing_text() {
        let spec = AggSpec::new(crate::Agg::Last, []);
        let keys = [0, 1_000_000_000, 1_000_000_001];
        let raw = DataFrame::new(
            vec!["label".into(), "flag".into()],
            vec![
                Column::str(vec!["closed".into(), "previous".into(), "open".repeat(64)]),
                Column::bool(vec![true, false, true]),
            ],
            Some(Index::new(None, IndexKind::Datetime(keys.to_vec().into(), Tz::Utc)).unwrap()),
        ).unwrap();
        let mut planning = MemoryBudget::host_default();
        let runs = PeriodRuns::new(&keys, TimeFrame::Sec1, &Tz::Utc, &mut planning).unwrap();

        let columns = (2 * std::mem::size_of::<Column>()) as u128;
        let closing = columns + 4 * 8 + 4 * 8 + 8;
        let raw_open = columns + 2 * 8 + 3 * 8 + 2;
        let endpoints = 2 * (columns + 2 * 8 + 1) + 8
            + (2 * std::mem::size_of::<(usize, usize, volas_core::CombineOp)>()) as u128;
        let floor = closing + raw_open + endpoints;
        let committed = 13;
        let mut insufficient = MemoryBudget::with_cap(Some((committed + floor - 1) as u64));
        insufficient.charge_persistent(1, committed, ROLE).unwrap();
        assert!(matches!(
            CumulatePlan::new(&raw, &runs, &spec, true, &insufficient),
            Err(VolasError::Memory(message)) if message.contains(&format!("{} bytes exceed", committed + floor))
        ));
        assert_eq!(insufficient.committed(), committed);

        let mut exact_floor = MemoryBudget::with_cap(Some(floor as u64));
        let plan = CumulatePlan::new(&raw, &runs, &spec, true, &exact_floor).unwrap();
        assert!(matches!(
            plan.execute(&mut exact_floor, &spec, TimeFrame::Sec1, &Tz::Utc),
            Err(VolasError::Memory(message)) if message.contains("memory budget")
        ));
        assert_eq!(exact_floor.committed(), 0);
    }

    #[test]
    fn closing_and_both_open_checkpoints_share_one_budget() {
        let spec = AggSpec::new(crate::Agg::Last, []);
        let keys = [0, 1_000_000_000, 1_000_000_001];
        let raw = DataFrame::new(
            vec!["label".into()],
            vec![Column::str(vec!["closed".into(), "previous".into(), "open".into()])],
            Some(Index::new(None, IndexKind::Datetime(keys.into_iter().collect(), Tz::Utc)).unwrap()),
        ).unwrap();
        let mut planning = MemoryBudget::host_default();
        let runs = PeriodRuns::new(&keys, TimeFrame::Sec1, &Tz::Utc, &mut planning).unwrap();
        let mut measured = MemoryBudget::host_default();
        CumulatePlan::new(&raw, &runs, &spec, true, &measured).unwrap()
            .execute(&mut measured, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
        let bytes = measured.committed() as u64;

        let mut insufficient = MemoryBudget::with_cap(Some(bytes - 1));
        assert!(matches!(
            CumulatePlan::new(&raw, &runs, &spec, true, &insufficient).unwrap()
                .execute(&mut insufficient, &spec, TimeFrame::Sec1, &Tz::Utc),
            Err(VolasError::Memory(message)) if message.contains("memory budget")
        ));
        assert_eq!(insufficient.committed(), 0);

        let mut exact = MemoryBudget::with_cap(Some(bytes));
        let (closed, open, aggregate) = CumulatePlan::new(&raw, &runs, &spec, true, &exact).unwrap()
            .execute(&mut exact, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
        let values = |frame: &DataFrame, expected: &[&str]| {
            assert_eq!(frame.height(), expected.len());
            for (row, expected) in expected.iter().enumerate() {
                assert_eq!(frame.columns()[0].str_at(row), Some(*expected));
            }
        };
        let aggregate = aggregate.unwrap();
        values(&closed.unwrap(), &["closed"]);
        values(open.bars(), &["previous", "open"]);
        values(aggregate.current(), &["open"]);
        values(aggregate.prefix(true).unwrap(), &["previous"]);
        assert_eq!(exact.remaining(), 0);
    }

    #[test]
    fn consumption_keeps_closed_buffers_and_snapshot_isolation() {
        let fine = DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![1., 2., 3.])],
            Some(Index::new(None, IndexKind::Datetime(vec![0, 60_000_000_000, 120_000_000_000].into(), Tz::Utc)).unwrap())).unwrap();
        let cum = Cumulator::from_frame(&fine, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
        let closed = cum.closed.as_ref().unwrap();
        let values = closed.columns()[0].as_f64().unwrap().as_ptr();
        let labels = match closed.index().kind() { IndexKind::Datetime(v, _) => v.as_ptr(), _ => unreachable!() };
        let (out, open, aggregate, empty_seed) = cum.into_parts().unwrap();
        assert_eq!(values, out.columns()[0].as_f64().unwrap().as_ptr());
        match out.index().kind() { IndexKind::Datetime(v, _) => assert_eq!(labels, v.as_ptr()), _ => unreachable!() }
        assert!(out.equals(&fine));
        assert_eq!(open.unwrap().bars().height(), 1);
        assert!(aggregate.is_some());
        assert!(empty_seed.is_none());
        // A snapshot taken first holds the forming row it appended: consuming the
        // cumulator afterwards yields equal rows of its own.
        let viewed = Cumulator::from_frame(&fine, TimeFrame::Min1, AggSpec::ohlcv()).unwrap();
        let earlier = viewed.frame().unwrap();
        assert!(viewed.into_frame().unwrap().equals(&earlier) && earlier.equals(&fine));
        let snapshot = out.clone();
        let mut changed = out;
        let next = DataFrame::new(vec!["volume".into()], vec![Column::f64(vec![4.])],
            Some(Index::new(None, IndexKind::Datetime(vec![180_000_000_000].into(), Tz::Utc)).unwrap())).unwrap();
        changed.append(&next).unwrap();
        assert!(snapshot.equals(&fine));
        assert_eq!(changed.height(), 4);

        let (empty, open, aggregate, empty_seed) =
            Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv()).into_parts().unwrap();
        assert_eq!(empty.height(), 0);
        assert!(open.is_none() && aggregate.is_none() && empty_seed.is_none());
        let closed_only = Cumulator { closed: Some(fine.clone()), ..Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv()) };
        assert!(closed_only.into_frame().unwrap().equals(&fine));
    }

    #[test]
    fn empty_batch_keeps_its_schema_and_grid_without_an_open_period() {
        let empty = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap().with_name(Some("time".into())))).unwrap();
        let mut cum = Cumulator::from_frame(&empty, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
        assert!(cum.frame().unwrap().equals(&empty));
        assert!(cum.last().unwrap().is_none());
        assert!(cum.open_period().is_none());
        assert!(cum.period_aggregate().is_none());
        assert!(cum.append(&empty).is_err());
        let next = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![2])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap().with_name(Some("time".into())))).unwrap();
        cum.append(&next).unwrap();
        assert!(cum.period_aggregate().unwrap().current().equals(&next));
        // The public snapshot accessor and consuming output expose the same revised
        // forming value, without adding a re-sent timestamp to the period's sum.
        let revised = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![3])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap().with_name(Some("time".into())))).unwrap();
        cum.append(&revised).unwrap();
        assert!(cum.period_aggregate().unwrap().current().equals(&revised));
        assert!(cum.into_frame().unwrap().equals(&revised));
        assert!(cumulate(&empty, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap().equals(&empty));
        let plain = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![])], None).unwrap();
        assert!(Cumulator::from_frame(&plain, TimeFrame::Min5, AggSpec::ohlcv()).is_err());
        let text = DataFrame::new(vec!["volume".into()], vec![Column::str(vec![])],
            Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap())).unwrap();
        assert!(Cumulator::from_frame(&text, TimeFrame::Min5, AggSpec::ohlcv()).is_err());
    }

    #[test]
    fn an_empty_cumulator_uses_its_seed_timezone_for_the_first_bucket() {
        let empty = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap())).unwrap();
        let mut cum = Cumulator::from_frame(&empty, TimeFrame::Hour1, AggSpec::ohlcv()).unwrap();
        let next = DataFrame::new(vec!["volume".into()], vec![Column::i64(vec![2])],
            Some(Index::new(None, IndexKind::Datetime(vec![600_000_000_000].into(), Tz::fixed(1800).unwrap())).unwrap())).unwrap();
        cum.append(&next).unwrap();
        let out = cum.into_frame().unwrap();
        match out.index().kind() {
            IndexKind::Datetime(stamps, tz) => {
                assert_eq!(stamps.as_slice(), &[0]);
                assert_eq!(tz, &Tz::Utc);
            }
            _ => panic!("expected datetime index"), // LCOV_EXCL_LINE
        }
    }

    fn frame(
        times: &[&str],
        open: &[f64],
        high: &[f64],
        low: &[f64],
        close: &[f64],
        vol: &[f64],
    ) -> DataFrame {
        let idx: Vec<i64> = times
            .iter()
            .map(|t| datetime::parse_ns(t).unwrap())
            .collect();
        DataFrame::new(
            vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "volume".into(),
            ],
            vec![
                Column::f64(open.to_vec()),
                Column::f64(high.to_vec()),
                Column::f64(low.to_vec()),
                Column::f64(close.to_vec()),
                Column::f64(vol.to_vec()),
            ],
            Some(Index::new(None, IndexKind::Datetime(idx.into(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    }

    fn raw(
        times: &[&str], open: &[f64], high: &[f64], low: &[f64], close: &[f64], vol: &[f64],
    ) -> RawFineInput {
        RawFineInput::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
            vec![Column::f64(open.to_vec()), Column::f64(high.to_vec()), Column::f64(low.to_vec()), Column::f64(close.to_vec()), Column::f64(vol.to_vec())],
            times.iter().map(|t| datetime::parse_ns(t).unwrap()).collect(),
            Tz::Utc, None,
        ).unwrap()
    }

    // Five 1-minute bars in one 5-minute period, plus one in the next.
    fn sample() -> DataFrame {
        frame(
            &[
                "2020-01-01 00:00:00",
                "2020-01-01 00:01:00",
                "2020-01-01 00:02:00",
                "2020-01-01 00:03:00",
                "2020-01-01 00:04:00",
                "2020-01-01 00:05:00",
            ],
            &[10.0, 11.0, 12.0, 13.0, 14.0, 20.0],
            &[15.0, 16.0, 17.0, 18.0, 19.0, 25.0],
            &[5.0, 6.0, 7.0, 8.0, 9.0, 15.0],
            &[11.0, 12.0, 13.0, 14.0, 15.0, 21.0],
            &[100.0, 100.0, 100.0, 100.0, 100.0, 50.0],
        )
    }

    #[test]
    fn cumulate_5m_aggregates_each_group() {
        let df = sample();
        let out = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
        assert_eq!(out.height(), 2);
        // first period (00:00..00:04): open=10 high=19 low=5 close=15 volume=500
        assert_eq!(out.column("open").unwrap().as_f64().unwrap()[0], 10.0);
        assert_eq!(out.column("high").unwrap().as_f64().unwrap()[0], 19.0);
        assert_eq!(out.column("low").unwrap().as_f64().unwrap()[0], 5.0);
        assert_eq!(out.column("close").unwrap().as_f64().unwrap()[0], 15.0);
        assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[0], 500.0);
        // second period (00:05): single bar
        assert_eq!(out.column("open").unwrap().as_f64().unwrap()[1], 20.0);
        assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[1], 50.0);
        // index = period-start timestamps
        match out.index().kind() {
            IndexKind::Datetime(v, _) => {
                assert_eq!(v[0], datetime::parse_ns("2020-01-01 00:00:00").unwrap());
                assert_eq!(v[1], datetime::parse_ns("2020-01-01 00:05:00").unwrap());
            }
            _ => panic!("expected DatetimeIndex"), // LCOV_EXCL_LINE
        }
    }

    #[test]
    fn cumulate_is_idempotent() {
        let df = sample();
        let once = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
        let twice = cumulate(&once, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
        assert!(once.equals(&twice));
    }

    #[test]
    fn incremental_matches_one_shot() {
        let df = sample();
        let one_shot = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();

        let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        for i in 0..df.height() {
            cum.append(&df.slice_data(i, i + 1).unwrap()).unwrap();
        }
        assert!(cum.frame().unwrap().equals(&one_shot));
    }

    #[test]
    fn cumulator_empty_then_open_only() {
        let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        // nothing fed yet: empty frame, no live bar
        assert_eq!(cum.frame().unwrap().height(), 0);
        assert!(cum.last().unwrap().is_none());
        // feed part of the first period: only an open period exists
        cum.append(&sample().slice_data(0, 2).unwrap()).unwrap();
        assert!(cum.last().unwrap().is_some());
        assert_eq!(cum.frame().unwrap().height(), 1);
    }

    #[test]
    fn dedup_keeps_last_same_timestamp() {
        // two bars share 00:00:00 — the later one (volume 7) overrides the first.
        let df = raw(
            &[
                "2020-01-01 00:00:00",
                "2020-01-01 00:00:00",
                "2020-01-01 00:01:00",
            ],
            &[10.0, 99.0, 12.0],
            &[15.0, 99.0, 17.0],
            &[5.0, 99.0, 7.0],
            &[11.0, 99.0, 13.0],
            &[100.0, 7.0, 100.0],
        );
        let out = Cumulator::from_raw(&df, TimeFrame::Min5, AggSpec::ohlcv()).unwrap().into_frame().unwrap();
        assert_eq!(out.height(), 1);
        // volume = 7 (dup kept) + 100 = 107, not 100 + 7 + 100
        assert_eq!(out.column("volume").unwrap().as_f64().unwrap()[0], 107.0);
        // open = first kept = the second 00:00 bar's open (99)
        assert_eq!(out.column("open").unwrap().as_f64().unwrap()[0], 99.0);
    }

    /// The open period a cumulation hands over holds one bar per timestamp: a re-sent
    /// bar inside the fed bars (its first copy superseded) is not kept, so the open
    /// period reduces to the batch aggregate of the same feed.
    #[test]
    fn the_open_period_keeps_no_superseded_bar() {
        let df = raw(
            &["2020-01-01 00:00:00", "2020-01-01 00:01:00", "2020-01-01 00:01:00"],
            &[10.0, 11.0, 12.0],
            &[12.0, 30.0, 13.0],
            &[9.0, 9.5, 9.5],
            &[11.0, 12.0, 12.5],
            &[10.0, 5.0, 7.0],
        );
        let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        cum.append_raw(&df).unwrap();
        let open = cum.open_period().unwrap();
        assert_eq!(open.bars().height(), 2);
        assert_eq!(open.bars().column("high").unwrap().as_f64().unwrap(), &[12.0, 13.0][..]);
        let batch = Cumulator::from_raw(&df, TimeFrame::Min5, AggSpec::ohlcv()).unwrap().into_frame().unwrap();
        assert!(cum.frame().unwrap().equals(&batch));
        // the next call re-sends 00:01 again: the result is the batch of the last-wins feed
        let resend = frame(&["2020-01-01 00:01:00"], &[12.0], &[13.5], &[9.5], &[12.9], &[8.0]);
        cum.append(&resend).unwrap();
        let out = cum.frame().unwrap();
        assert_eq!(out.column("high").unwrap().as_f64().unwrap(), &[13.5][..]);
        assert_eq!(out.column("volume").unwrap().as_f64().unwrap(), &[18.0][..]);
    }

    /// Periods closing over several calls are kept in order: each call's closed rows
    /// join the earlier ones in one append.
    #[test]
    fn closed_periods_accumulate_across_calls() {
        let df = sample();
        let mut cum = Cumulator::new(TimeFrame::Min1, AggSpec::ohlcv());
        cum.append(&df.slice_data(0, 3).unwrap()).unwrap();
        cum.append(&df.slice_data(3, 6).unwrap()).unwrap();
        assert!(cum.frame().unwrap().equals(&cumulate(&df, TimeFrame::Min1, &AggSpec::ohlcv()).unwrap()));
    }

    /// A rejected append leaves the cumulator exactly as it was — its open period
    /// included — whichever step rejects it, so the next append continues the period.
    #[test]
    fn a_rejected_append_changes_nothing() {
        let at = |s: &str| datetime::parse_ns(s).unwrap();
        let vol = |ts: &[i64], v: &[i64]| {
            DataFrame::new(
                vec!["volume".into()],
                vec![Column::i64(v.to_vec())],
                Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
            )
            .unwrap()
        };
        let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        cum.append(&vol(&[at("2020-01-01 00:00:00")], &[i64::MAX])).unwrap();
        let before = cum.frame().unwrap();
        // the closing period's sum overflows, after the open period was extended
        let overflow = vol(&[at("2020-01-01 00:01:00"), at("2020-01-01 00:05:00")], &[1, 1]);
        assert!(matches!(cum.append(&overflow).unwrap_err(), VolasError::Overflow(_)));
        // a NaT bar, judged after the open period is extended
        assert!(Index::new(None, IndexKind::Datetime(vec![i64::MIN].into(), Tz::Utc)).is_err());
        assert!(cum.frame().unwrap().equals(&before));
        cum.append(&vol(&[at("2020-01-01 00:06:00")], &[2])).unwrap();
        let out = cum.frame().unwrap();
        assert_eq!(out.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX, 2][..]);
    }

    #[test]
    fn empty_append_errors() {
        let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());
        let empty = DataFrame::new(
            vec!["open".into()],
            vec![Column::f64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap()),
        )
        .unwrap();
        assert!(cum.append(&empty).is_err());
    }

    #[test]
    fn non_datetime_index_errors() {
        let df = DataFrame::new(
            vec!["open".into()],
            vec![Column::f64(vec![1.0, 2.0])],
            None, // RangeIndex
        )
        .unwrap();
        assert!(cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).is_err());
    }

    #[test]
    fn aggregate_period_rejects_non_datetime_index() {
        // append's guard shadows this one in the public path, so call it directly.
        let df = DataFrame::new(vec!["open".into()], vec![Column::f64(vec![1.0])], None).unwrap();
        assert!(aggregate_period(&df, &AggSpec::ohlcv(), TimeFrame::Min5, &Tz::Utc).is_err());
        // an empty period has no bar to label: an error, not an index panic
        let empty = frame(&[], &[], &[], &[], &[], &[]);
        let err = aggregate_period(&empty, &AggSpec::ohlcv(), TimeFrame::Min5, &Tz::Utc).unwrap_err();
        assert!(err.to_string().contains("no bars"), "{err}");
    }

    /// The period grid belongs to the zone passed in, not to the bars' own index
    /// zone: a UTC-indexed bar aggregated on a +08:00 grid starts at the +08:00
    /// local midnight and carries that zone.
    #[test]
    fn aggregate_period_uses_the_grid_zone() {
        let bar = frame(&["2024-01-02 20:00:00"], &[1.0], &[1.0], &[1.0], &[1.0], &[1.0]);
        let sh = Tz::parse("+08:00").unwrap();
        let out = aggregate_period(&bar, &AggSpec::ohlcv(), TimeFrame::Day1, &sh).unwrap();
        match out.index().kind() {
            IndexKind::Datetime(v, tz) => {
                // 20:00Z is 04:00 on 01-03 in +08:00, whose day starts at 01-02 16:00Z
                assert_eq!(v.as_slice(), &[datetime::parse_ns("2024-01-02 16:00:00").unwrap()]);
                assert_eq!(*tz, sh);
            }
            other => panic!("{other:?}"), // LCOV_EXCL_LINE
        }
    }

    /// Sub-day periods follow real instants on the local grid: the repeated
    /// 01:00 hour of a New York fall-back is two bars (pandas `resample('1h')`
    /// gives the same two 01:00 bars), while the day stays one bar.
    #[test]
    fn dst_fall_back_repeated_hour_is_two_bars() {
        let ny = Tz::parse("America/New_York").unwrap();
        let mut times = Vec::new();
        let mut t = datetime::parse_ns("2026-11-01 04:00:00").unwrap();
        while t < datetime::parse_ns("2026-11-01 08:00:00").unwrap() {
            times.push(t);
            t += 60_000_000_000;
        }
        let n = times.len();
        let df = DataFrame::new(
            vec!["volume".into()],
            vec![Column::f64(vec![1.0; n])],
            Some(Index::new(None, IndexKind::Datetime(times.into(), ny)).unwrap()),
        )
        .unwrap();
        let spec = AggSpec::ohlcv();
        let hourly = cumulate(&df, TimeFrame::Hour1, &spec).unwrap();
        let labels: Vec<i64> = match hourly.index().kind() {
            IndexKind::Datetime(v, _) => v.to_vec(),
            _ => unreachable!(), // LCOV_EXCL_LINE
        };
        let at = |s: &str| datetime::parse_ns(s).unwrap();
        // 00:00 EDT, 01:00 EDT, 01:00 EST, 02:00 EST
        assert_eq!(labels, vec![at("2026-11-01 04:00:00"), at("2026-11-01 05:00:00"),
                                at("2026-11-01 06:00:00"), at("2026-11-01 07:00:00")]);
        assert_eq!(hourly.columns()[0].as_f64().unwrap(), &[60.0, 60.0, 60.0, 60.0][..]);
        assert_eq!(cumulate(&df, TimeFrame::Day1, &spec).unwrap().height(), 1);
    }

    /// A period start outside the instant range raises (never a panic).
    #[test]
    fn a_period_start_outside_the_range_is_an_error() {
        let df = DataFrame::new(
            vec!["volume".into()],
            vec![Column::f64(vec![1.0])],
            Some(Index::new(None, IndexKind::Datetime(vec![i64::MIN + 1].into(), Tz::Utc)).unwrap()),
        )
        .unwrap();
        let err = cumulate(&df, TimeFrame::Week1, &AggSpec::ohlcv()).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(_)), "{err}");
    }

    /// A coarse bar is labelled with its grid period START (origin + n·delta), not
    /// the first raw timestamp. A 5-minute period
    /// whose first bar arrives mid-period (09:07) still labels 09:05.
    #[test]
    fn label_is_period_start_not_first_bar() {
        let df = frame(
            &["2024-01-02 09:07:00", "2024-01-02 09:09:00", "2024-01-02 09:11:00"],
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0],
        );
        let out = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
        let labels: Vec<i64> = match out.index().kind() {
            IndexKind::Datetime(v, _) => v.to_vec(),
            _ => unreachable!(), // LCOV_EXCL_LINE
        };
        assert_eq!(
            labels,
            vec![
                datetime::parse_ns("2024-01-02 09:05:00").unwrap(),
                datetime::parse_ns("2024-01-02 09:10:00").unwrap(),
            ]
        );
    }

    #[test]
    fn empty_nonzero_origin_slice_cumulates_as_new_series_at_origin_zero() {
        let base = sample();
        let empty = base.slice_data(3, 3).unwrap();
        assert_eq!((empty.origin(), empty.height()), (3, 0));

        let mut cum = Cumulator::from_frame(&empty, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
        assert_eq!(cum.frame().unwrap().origin(), 0);

        let bars = frame(
            &["2020-01-01 00:00:00", "2020-01-01 00:05:00", "2020-01-01 00:10:00"],
            &[10.0, 20.0, 30.0],
            &[15.0, 25.0, 35.0],
            &[5.0, 15.0, 25.0],
            &[10.0, 20.0, 30.0],
            &[1.0, 2.0, 3.0],
        );
        cum.append(&bars).unwrap();
        assert_eq!(cum.frame().unwrap().origin(), 0);
        assert_eq!(cum.open_period().unwrap().bars().origin(), 0);
        assert_eq!(cum.into_frame().unwrap().origin(), 0);
    }

    #[test]
    fn multi_period_cumulation_open_period_starts_at_origin_zero() {
        let df = sample();
        let cum = Cumulator::from_frame(&df, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
        let open = cum.open_period().unwrap();
        assert_eq!(open.bars().origin(), 0);
        assert_eq!(open.select(&["close".to_string()]).unwrap().bars().origin(), 0);
        assert_eq!(cum.into_frame().unwrap().origin(), 0);
    }
}
