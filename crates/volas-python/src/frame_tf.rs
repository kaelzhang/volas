//! The time-frame (tf) state of a cumulating DataFrame and its one owner: the live
//! fold — `fold_append`, the per-bar tf-cumulation hot path that updates the forming
//! bar in place — and the rule every other change of a tf frame's rows or data
//! columns keeps the open period in line with.


use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{
    BufferKind, CellWrites, Column, DataFrame, Derivation, FoldLayout, IndexKind, Lifetime, LosslessCast,
    MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
};
use volas_time::{AggSpec, OpenPeriod, PeriodAggregate, TimeFrame};

#[allow(unused_imports)]
use crate::*;

enum FollowColumn<'a> {
    Missing(volas_core::DType, PlanSlot),
    Retain {
        casts: Option<(LosslessCast<'a>, LosslessCast<'a>)>,
        cell: &'a Column,
    },
}

/// Live cumulation state carried by a tf-aware DataFrame (set via the `time_frame`
/// constructor arg or `cumulate`): the target frame, the per-column aggregators, and
/// the fine bars of the still-open (forming) period — `df.iloc[-1]` is that period's
/// running bar, which `append` keeps updating. Its fields are its own: it is built by
/// its constructors ([`seeded`](Self::seeded), [`from_cumulated`](Self::from_cumulated),
/// [`reseeded`](Self::reseeded), [`projected`](Self::projected)) and changed only by the
/// fold ([`PyDataFrame::fold_append`]) and the one write entry ([`write`](Self::write)).
///
/// Invariant: `open`'s columns are the frame's data columns — every column but the
/// cached directive ones — in the frame's order and the raw input dtypes. Each
/// aggregator produces its own result dtype for the display. The forming row is
/// the cumulation of `open` — except in a column that became data after the
/// period's bars were folded (added, or a cached column
/// overwritten): the fine bars never carried it, so they hold it as missing, and the
/// written forming cell stands only until the next fold makes it missing (stale and
/// visibly so, never a wrong number).
#[derive(Clone)]
pub(crate) struct TfState {
    time_frame: TimeFrame,
    cumulators: AggSpec,
    /// The bars of the current open period — the small frame whose cumulation is the
    /// forming last row (`None` only while the frame is empty), one bar per timestamp.
    /// It starts as the last constructed row, or the first bar of a new period; a bar
    /// with the same timestamp as its last bar replaces that bar rather than
    /// double-counting.
    open: Option<OpenPeriod>,
    /// Zero-row raw data columns and index until the first period opens.
    empty_raw_seed: Option<DataFrame>,
    /// The current open period's key — its start on the frame's grid
    /// (`TimeFrame::period_start`) — **lazily memoized** (`None` until recomputed).
    /// The key is invariant while a period is forming — only a rollover changes it —
    /// so caching it lets `fold_append` skip a second `period_start` on every
    /// same-period bar.
    open_key: Option<i64>,
    /// The raw period's aggregate and before-last checkpoint. A schema / forming
    /// value write invalidates it; ordinary folds and last-bar corrections update
    /// it in O(columns), independently of the raw period's length.
    aggregate: Option<PeriodAggregate>,
    /// Raw schema and its projection onto the displayed data columns.
    /// Schema writes clear this; materialization changes `names`.
    fold_plan: Option<FoldLayout>,
    /// The displayed row is not yet the reduction of the raw bars (a construction
    /// seed, a single-bar write, or a column added as missing). Publish the owner
    /// reduction on the next fold; never classify the displayed accumulator as input.
    refold_next: bool,
}

/// The timezone and timestamp slice of a strict (NaT-free, strictly increasing)
/// `DatetimeIndex`; `None` for any other index kind or order.
fn datetime_index_slice(index: &volas_core::Index) -> Option<(&volas_core::Tz, &[i64])> {
    match (index.kind(), index.is_strict_datetime()) {
        (IndexKind::Datetime(labels, tz), true) => Some((tz, labels.as_slice())),
        _ => None,
    }
}

/// The last (forming) row of `frame` as a bar of its data columns, at its own label
/// (`None` when the frame has no row).
fn forming_row(frame: &DataFrame) -> PyResult<Option<DataFrame>> {
    frame
        .height()
        .checked_sub(1)
        .map(|last| frame.data_rows(last, last + 1).map_err(pyerr))
        .transpose()
}

/// The last row of `frame` as a bar of its data columns, at its own label — a
/// constructed forming bar, the single entry of an open period.
fn forming_bar(frame: &DataFrame) -> PyResult<OpenPeriod> {
    let row = forming_row(frame)?.expect("a frame with rows");
    OpenPeriod::new(row).map_err(pyerr)
}

/// A change to a tf frame's cells or data columns, checked against it — every error it
/// can raise already raised — holding the frame it lands on: what [`TfState::write`]
/// takes.
pub(crate) enum TfWrite<'a> {
    /// Cell writes ([`DataFrame::check_writes`]), landing in place.
    Cells(CellWrites<'a>),
    /// A column write: `next` is the frame `inner` as the write leaves it, a copy
    /// sharing every buffer the write does not replace.
    Frame { inner: &'a mut DataFrame, next: DataFrame },
}

impl TfWrite<'_> {
    /// The frame, as it is before the change lands.
    fn frame(&self) -> &DataFrame {
        match self {
            TfWrite::Cells(w) => w.frame(),
            TfWrite::Frame { inner, .. } => inner,
        }
    }

    /// The forming row as this change leaves it: a bar of the data columns after it
    /// (`None` when the frame has no row). O(columns + cells written) — the forming row
    /// alone, never a copy of the frame.
    fn forming(&self) -> PyResult<Option<DataFrame>> {
        match self {
            TfWrite::Cells(w) => w
                .frame()
                .height()
                .checked_sub(1)
                .map(|last| w.data_row_after(last).map_err(pyerr))
                .transpose(),
            TfWrite::Frame { next, .. } => forming_row(next),
        }
    }

    /// Whether this change surely leaves the forming row and the data columns as they
    /// are — cell writes that reach neither the forming row nor a cached column. Then
    /// the open period, which follows only those, stands unjudged.
    fn leaves_forming_row(&self) -> bool {
        match self {
            TfWrite::Cells(w) => w.frame().height().checked_sub(1).is_some_and(|last| !w.may_change_data_row(last)),
            TfWrite::Frame { .. } => false,
        }
    }

    /// Land the change on its frame.
    fn land(self) {
        match self {
            TfWrite::Cells(w) => w.land(),
            TfWrite::Frame { inner, next } => *inner = next,
        }
    }
}

impl TfState {
    /// The tf state of a frame built from `frame`'s rows as bars of `time_frame` — the
    /// one seed rule, for the `time_frame` constructor argument and for a re-labelled or
    /// re-typed copy alike: the rows need a `DatetimeIndex` without `NaT`, in time order;
    /// each row is a bar labelled with its period start, and the last one is the forming
    /// bar — the open period's first and only bar, so a finer bar of its period folds
    /// into it (it must not already hold the finer bars appended after it). Every data
    /// column's aggregator is checked against its dtype first.
    pub(crate) fn seeded(time_frame: TimeFrame, cumulators: AggSpec, frame: &DataFrame) -> PyResult<TfState> {
        let Some((tz, labels)) = datetime_index_slice(frame.index()) else {
            return Err(PyValueError::new_err(
                "time_frame requires a DatetimeIndex \
                 (build one with to_datetime(df[col]) then df.set_index(col))",
            ));
        };
        Self::admit_labels(time_frame, tz, labels.iter().copied())?;
        let data = frame.derive_data(0, frame.height(), Derivation::NewSeries).map_err(pyerr)?;
        cumulators.check(&data).map_err(pyerr)?; // dtype x aggregator, before the state exists
        let (open, empty_raw_seed) = if frame.height() == 0 {
            (None, Some(data))
        } else {
            (Some(forming_bar(frame)?), None)
        };
        Ok(TfState { time_frame, cumulators, open, empty_raw_seed, open_key: None, aggregate: None, fold_plan: None, refold_next: true })
    }

    /// A constructor with no bars can give its display the result dtypes up front.
    /// The seed still holds the input dtypes for the first append.
    pub(crate) fn type_empty_display(&self, frame: &mut DataFrame) -> PyResult<()> {
        if let Some(seed) = &self.empty_raw_seed {
            for (name, raw) in seed.names().iter().zip(seed.columns()) {
                let result = self.cumulators.agg_for(name).as_combine_op().result_dtype(raw.dtype());
                if result != raw.dtype() {
                    frame.set_column(name, Column::na_of(result, 0).map_err(pyerr)?).map_err(pyerr)?;
                }
            }
        }
        Ok(())
    }

    /// The tf state of a `cumulate` result carries its raw bars or empty raw seed.
    pub(crate) fn from_cumulated(
        time_frame: TimeFrame,
        cumulators: AggSpec,
        open: Option<OpenPeriod>,
        aggregate: Option<PeriodAggregate>,
        empty_raw_seed: Option<DataFrame>,
    ) -> TfState {
        TfState { time_frame, cumulators, open, empty_raw_seed, open_key: None, aggregate, fold_plan: None, refold_next: false }
    }

    /// This state's time frame and aggregators over the rows of `frame` (a re-labelled or
    /// re-typed copy): [`seeded`](Self::seeded) anew.
    pub(crate) fn reseeded(&self, frame: &DataFrame) -> PyResult<TfState> {
        let mut cumulators = self.cumulators.clone();
        cumulators.retain_columns(frame);
        let mut t = TfState::seeded(self.time_frame, cumulators, frame)?;
        if frame.height() == 0 {
            t.empty_raw_seed = Some(self.empty_seed_for(frame)?);
        }
        Ok(t)
    }

    /// This state for `inner`, a column projection of its frame (the same rows): the open
    /// period keeps every bar of the data columns `inner` keeps; a column the projection
    /// turns into data enters the bars as missing.
    pub(crate) fn projected(&self, inner: &DataFrame) -> PyResult<TfState> {
        let mut t = self.clone();
        t.cumulators.retain_columns(inner);
        let row = forming_row(inner)?;
        t.follow(row.as_ref(), row.as_ref())?; // every kept value is unchanged
        if inner.height() == 0 {
            t.empty_raw_seed = Some(t.empty_seed_for(inner)?);
        }
        Ok(t)
    }

    /// This state's time frame and aggregators over `frame`, a derivation of its frame
    /// whose rows are re-selected, re-labelled or re-typed: the time-frame frame of those
    /// rows ([`reseeded`](Self::reseeded)) when they are still bars — a `DatetimeIndex`
    /// without `NaT`, in time order — else none (a plain frame).
    pub(crate) fn relabelled(&self, frame: &DataFrame) -> PyResult<Option<TfState>> {
        if datetime_index_slice(frame.index()).is_some() {
            self.reseeded(frame).map(Some)
        } else {
            Ok(None)
        }
    }

    /// This state for its frame's data columns renamed by `mapping`: each renamed column
    /// keeps its aggregator and its fine bars in the open period.
    pub(crate) fn renamed(&self, mapping: &std::collections::HashMap<String, String>) -> PyResult<TfState> {
        let open = match &self.open {
            Some(o) => Some(OpenPeriod::new(o.bars().rename(mapping).map_err(pyerr)?).map_err(pyerr)?),
            None => None,
        };
        let empty_raw_seed = self.empty_raw_seed.as_ref().map(|raw| raw.rename(mapping)).transpose().map_err(pyerr)?;
        Ok(TfState {
            time_frame: self.time_frame,
            cumulators: self.cumulators.renamed(mapping),
            open,
            empty_raw_seed,
            open_key: None,
            aggregate: None,
            fold_plan: None,
            refold_next: self.refold_next,
        })
    }

    /// This state for `frame`, its frame's rows in another zone (or wall clock anchored
    /// in one), with `rezone` moving the open period's bars there alike: kept when every
    /// row of `frame` is still the start of its period on the grid in the new zone and the
    /// open period's bars fall in the last row's period; else none — the rows are no
    /// longer bars of the frame's grid (e.g. day bars of one zone seen from another), and
    /// the result is a plain frame.
    pub(crate) fn rezoned(
        &self,
        frame: &DataFrame,
        rezone: impl Fn(&DataFrame) -> volas_core::Result<DataFrame>,
    ) -> PyResult<Option<TfState>> {
        let IndexKind::Datetime(labels, tz) = frame.index().kind() else {
            return Ok(None); // LCOV_EXCL_LINE (a time-frame frame's index is a DatetimeIndex)
        };
        let on_grid = |ns: i64| self.time_frame.period_start(ns, tz).is_ok_and(|p| p == ns);
        if !labels.iter().all(|&ns| on_grid(ns)) {
            return Ok(None);
        }
        let open = match &self.open {
            None => None,
            Some(o) => {
                let bars = rezone(o.bars()).map_err(pyerr)?;
                let last = labels.last().copied();
                let IndexKind::Datetime(ts, _) = bars.index().kind() else {
                    return Ok(None); // LCOV_EXCL_LINE (bars have a DatetimeIndex)
                };
                if !ts.iter().all(|&t| self.time_frame.period_start(t, tz).ok() == last) {
                    return Ok(None);
                }
                Some(OpenPeriod::new(bars).map_err(pyerr)?)
            }
        };
        let empty_raw_seed = self.empty_raw_seed.as_ref().map(rezone).transpose().map_err(pyerr)?;
        Ok(Some(TfState {
            time_frame: self.time_frame,
            cumulators: self.cumulators.clone(),
            open,
            empty_raw_seed,
            open_key: None,
            aggregate: None,
            fold_plan: None,
            refold_next: self.refold_next,
        }))
    }

    /// What a serializer carries of this state: the time frame, the aggregators, the
    /// open period's fine bars, whether the forming row still awaits its first
    /// fold, and the raw seed of an empty frame.
    pub(crate) fn carried(&self) -> (TimeFrame, &AggSpec, Option<&DataFrame>, bool, Option<&DataFrame>) {
        (
            self.time_frame,
            &self.cumulators,
            self.open.as_ref().map(OpenPeriod::bars),
            self.refold_next,
            self.empty_raw_seed.as_ref(),
        )
    }

    /// Main-frame bars are labelled by exact period starts. Return the final
    /// period start after checking every label of the strict datetime index.
    pub(crate) fn admit_labels(
        time_frame: TimeFrame, tz: &volas_core::Tz, labels: impl Iterator<Item = i64>,
    ) -> PyResult<Option<i64>> {
        let mut periods = time_frame.period_cursor(tz);
        let mut last = None;
        for ns in labels {
            if periods.period_start(ns).map_err(pyerr)? != ns {
                let label = volas_core::datetime::format_ns_offset(ns, tz);
                let interval = time_frame.label();
                return Err(PyValueError::new_err(format!(
                    "time_frame {interval}: label {label} is not a period start; use df.cumulate('{interval}')"
                )));
            }
            last = Some(ns);
        }
        Ok(last)
    }

    /// Validate the frame-level invariants of a restored time-frame state before
    /// materializing any open-period columns: strict datetime index, cumulator overrides
    /// and dtypes belonging to `empty_data`, and open-period presence matching `has_rows`.
    /// Returns the forming period's start instant when `has_rows` holds.
    pub(crate) fn admit_restored_header(
        has_rows: bool,
        main_tz: Option<&volas_core::Tz>,
        main_last_ns: Option<i64>,
        empty_data: &DataFrame,
        time_frame: TimeFrame,
        cumulators: &AggSpec,
        has_open: bool,
    ) -> PyResult<Option<i64>> {
        let refuse = |why: &str| PyValueError::new_err(format!("the time_frame state is not the frame's own: {why}"));
        let Some(tz) = main_tz else {
            return Err(refuse("its frame has no DatetimeIndex (without NaT, in time order)"));
        };
        for name in cumulators.override_names() {
            crate::timeframe::require_cumulator_column(name, empty_data.column_pos(name))?;
        }
        cumulators.check(empty_data).map_err(pyerr)?;
        if has_open != has_rows {
            return Err(refuse("\"open\" must hold the forming period's bars exactly when the frame has rows"));
        }
        Ok(main_last_ns.and_then(|ns| time_frame.period_start(ns, tz).ok()))
    }

    /// Validate the open period's schema and timestamps against the frame's data columns
    /// and forming period before materializing its column buffers, and again on the
    /// materialized buffers in [`restored`](Self::restored).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_restored_open_meta(
        &self,
        spec: &AggSpec,
        data_names: &[String],
        data_dtypes: &[volas_core::DType],
        main_tz: &volas_core::Tz,
        time_frame: TimeFrame,
        forming: Option<i64>,
        open_names: &[String],
        open_dtypes: &[volas_core::DType],
        open_tz: Option<&volas_core::Tz>,
        mut open_ts: impl Iterator<Item = i64>,
    ) -> PyResult<()> {
        let refuse = |why: &str| PyValueError::new_err(format!("the time_frame state is not the frame's own: {why}"));
        let Some(zone) = open_tz else {
            return Err(refuse("\"open\" bars without a DatetimeIndex (without NaT, in time order)"));
        };
        let matching_schema = open_names == data_names
            && data_dtypes.len() == data_names.len()
            && open_dtypes.len() == open_names.len()
            && data_names.iter().zip(data_dtypes).zip(open_dtypes).all(|((name, &display), &raw)| {
                let op = spec.agg_for(name).as_combine_op();
                op.supports(raw) && display == op.result_dtype(raw)
            });
        let period = |ns: i64| time_frame.period_start(ns, main_tz).ok();
        if !matching_schema || zone != main_tz || forming.is_none() || !open_ts.all(|ns| period(ns) == forming) {
            return Err(refuse("\"open\" holds other bars than the forming period's of its data columns"));
        }
        Ok(())
    }

    /// Build a restored time-frame state from materialized Rust-owned buffers,
    /// validating header, schema and forming-period timestamps through this
    /// owner's single rules so no mutation between Phase 1 and Phase 2 can survive.
    pub(crate) fn restored(
        frame: &DataFrame,
        time_frame: TimeFrame,
        cumulators: AggSpec,
        open: Option<DataFrame>,
        refold_next: bool,
        empty_raw_seed: Option<DataFrame>,
    ) -> PyResult<TfState> {
        let main_dt = datetime_index_slice(frame.index());
        let (main_tz, main_last_ns) = (main_dt.map(|(tz, _)| tz), main_dt.and_then(|(_, l)| l.last().copied()));
        let data = frame.derive_data(0, frame.height(), Derivation::NewSeries).map_err(pyerr)?;
        let forming = Self::admit_restored_header(
            frame.height() > 0, main_tz, main_last_ns, &data, time_frame, &cumulators, open.is_some(),
        )?;
        let seed_matches = match &empty_raw_seed {
            None => frame.height() != 0,
            Some(seed) => frame.height() == 0 && seed.height() == 0 && !seed.has_computed()
                && seed.index() == data.index() && seed.names() == data.names()
                && seed.names().iter().zip(seed.columns()).zip(data.columns()).all(|((name, raw), display)| {
                    let op = cumulators.agg_for(name).as_combine_op();
                    op.supports(raw.dtype()) && op.result_dtype(raw.dtype()) == display.dtype()
                }),
        };
        if !seed_matches {
            return Err(PyValueError::new_err(
                "raw_schema must match the empty time frame's index and aggregate columns",
            ));
        }
        let mut state = Self::from_cumulated(time_frame, cumulators, None, None, empty_raw_seed);
        if let Some(bars) = &open {
            let tz = main_tz.expect("admit_restored_header required a strict DatetimeIndex");
            let data_dtypes: Vec<volas_core::DType> = data.columns().iter().map(Column::dtype).collect();
            let open_dtypes: Vec<volas_core::DType> = bars.columns().iter().map(Column::dtype).collect();
            let open_dt = datetime_index_slice(bars.index());
            let (open_tz, open_ts) = (open_dt.map(|(z, _)| z), open_dt.map_or(&[][..], |(_, ts)| ts));
            state.admit_restored_open_meta(
                &state.cumulators, data.names(), &data_dtypes, tz, time_frame, forming,
                bars.names(), &open_dtypes, open_tz, open_ts.iter().copied(),
            )?;
        }
        let (tz, labels) = main_dt.expect("admit_restored_header required a strict DatetimeIndex");
        Self::admit_labels(time_frame, tz, labels.iter().copied())?;
        for name in frame.names().iter().filter(|name| frame.is_computed(name)) {
            crate::timeframe::admit_cumulator_column(name, state.cumulators.has_assignment(name))?;
        }
        state.open = open.map(OpenPeriod::new).transpose().map_err(pyerr)?;
        state.refold_next = refold_next;
        Ok(state)
    }

    /// The target time frame.
    pub(crate) fn time_frame(&self) -> TimeFrame {
        self.time_frame
    }

    /// Compare effective aggregators through their owner, for the current data schema.
    pub(crate) fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.cumulators.equivalent_for(spec, names)
    }

    /// The raw data columns against which an incoming bar is admitted.
    pub(crate) fn raw_bars_or_seed(&self) -> &DataFrame {
        self.open.as_ref().map(OpenPeriod::bars).or(self.empty_raw_seed.as_ref())
            .expect("a live time frame has raw bars or an empty seed")
    }

    /// Carry the raw dtypes of surviving columns onto an empty frame's index.
    /// New or retyped columns enter the raw schema with their displayed dtype.
    fn empty_seed_for(&self, frame: &DataFrame) -> PyResult<DataFrame> {
        let held = self.raw_bars_or_seed();
        let mut names = Vec::new();
        let mut columns = Vec::new();
        for (pos, (name, display)) in frame.names().iter().zip(frame.columns()).enumerate() {
            if frame.is_computed_at(pos) {
                continue;
            }
            let op = self.cumulators.agg_for(name).as_combine_op();
            let dtype = held.column(name).ok().map(Column::dtype)
                .filter(|&dtype| op.supports(dtype) && op.result_dtype(dtype) == display.dtype())
                .unwrap_or(display.dtype());
            if !op.supports(dtype) {
                return Err(pyerr(op.unsupported(dtype)));
            }
            let expected = op.result_dtype(dtype);
            if expected != display.dtype() {
                return Err(pyerr(volas_core::VolasError::DType(format!(
                    "fold column {name:?} requires {expected}, got {}", display.dtype(),
                ))));
            }
            let column = if dtype == display.dtype() {
                display.clone()
            } else {
                Column::na_of(dtype, 0).map_err(pyerr)?
            };
            names.push(name.clone());
            columns.push(column);
        }
        DataFrame::new(names, columns, Some((**frame.index()).clone())).map_err(pyerr)
    }

    /// THE write entry of a tf frame: `change` (cells written, a column added or
    /// replaced) is checked already, and the open period follows what it LEAVES in the
    /// forming row, however many writes reached it (see [`follow`](Self::follow)) — judged
    /// on the forming row alone, before anything lands. Only then does the change land,
    /// so a refused write leaves the frame unchanged. A change that surely leaves the
    /// forming row and the data columns as they are (cells of closed rows only, no cached
    /// column) leaves the open period as it is: it lands at once, at a plain write's cost.
    pub(crate) fn write(&mut self, change: TfWrite<'_>) -> PyResult<()> {
        if change.leaves_forming_row() {
            change.land();
            return Ok(());
        }
        let mut state = self.clone();
        // Keep schema writes staged until both the frame and its empty seed are ready.
        if let TfWrite::Frame { next, .. } = &change {
            if next.height() == 0 {
                state.empty_raw_seed = Some(self.empty_seed_for(next)?);
            }
        }
        let before = forming_row(change.frame())?;
        let after = change.forming()?;
        state.follow(before.as_ref(), after.as_ref())?;
        change.land();
        *self = state;
        Ok(())
    }

    /// Start the next period from the incoming raw bar on the target's index.
    /// Publish the open state only after the new aggregate row has landed.
    #[inline(never)]
    fn rollover(
        &mut self,
        target: &mut DataFrame,
        bar: &DataFrame,
        timed: &volas_time::TimedBar<'_, '_, '_, '_>,
        tz: &volas_core::Tz,
    ) -> PyResult<()> {
        let source = bar.index().as_ref();
        let name = target.index().name();
        let raw = if matches!(source.kind(), IndexKind::Datetime(_, zone) if zone == tz)
            && source.name() == name
        {
            bar.derive_slice(0, bar.height(), Derivation::NewSeries).map_err(pyerr)?
        } else {
            let index = source.clone().with_tz(tz.clone()).with_name(name.map(str::to_owned));
            DataFrame::new(bar.names().to_vec(), bar.columns().to_vec(), Some(index)).map_err(pyerr)?
        };
        let open = OpenPeriod::new(raw).map_err(pyerr)?;
        let aggregate = PeriodAggregate::start(target, timed).map_err(pyerr)?;
        self.aggregate = Some(aggregate);
        self.open = Some(open);
        self.empty_raw_seed = None;
        self.open_key = Some(timed.key());
        self.refold_next = false;
        Ok(())
    }

    /// Bring the open period in line with `after`, the forming row `before` once the
    /// frame's rows or data columns changed in place (same height) — each a bar of the
    /// frame's data columns at the forming row (`None` for a frame without rows), which
    /// is all the rule reads. For each data column of `after`:
    /// - its aggregator must fold its dtype (else `TypeError`);
    /// - a column the open period's bars do not carry (a new data column, a cached column
    ///   become data) enters them as missing, so the next fold makes its forming cell
    ///   missing;
    /// - a column they carry keeps its bars — converted losslessly to a new dtype — while
    ///   its forming value is unchanged; a new forming value rewrites the period's one
    ///   bar, and over several fine bars (no single bar to rewrite) is refused with
    ///   `ValueError`. A column whose bars cannot take a new dtype losslessly counts as a
    ///   new forming value.
    fn follow(&mut self, before: Option<&DataFrame>, after: Option<&DataFrame>) -> PyResult<()> {
        self.aggregate = None; // rebuilt from the changed raw bars, never from the written coarse cell
        self.fold_plan = None;
        let (Some(before), Some(after)) = (before, after) else {
            self.open = None;
            self.open_key = None;
            return Ok(());
        };
        let Some(open) = &self.open else {
            self.open = Some(OpenPeriod::new(after.clone()).map_err(pyerr)?); // LCOV_EXCL_LINE (a frame with rows has an open period)
            return Ok(()); // LCOV_EXCL_LINE
        };
        let held = open.bars();
        let n = held.height();
        let mut mat = MaterializationPlan::new("open period bytes", n);
        let output = mat.push(
            BufferKind::RawWords { count: after.width(), elem_bytes: std::mem::size_of::<Column>() },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut changes = volas_core::reserve_rows(after.width(), "open period column plans").map_err(pyerr)?;
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.cumulators.agg_for(name).as_combine_op();
            if !op.supports(dtype) {
                return Err(pyerr(volas_core::VolasError::DType(format!(
                    "cumulators: cannot {} the {dtype} column {name:?}",
                    op.name()
                ))));
            }
            let action = match held.column(name) {
                Ok(bars) => {
                    let planned = bars.plan_lossless_cast(dtype, &mut mat, Lifetime::Persistent, 0);
                    let casts = if let Some(bars) = defer_non_memory(planned)? {
                        // The old forming row has the same data schema as the held bars.
                        let was = before.column(name).map_err(pyerr)?;
                        let before = was.plan_lossless_cast(
                            dtype, &mut mat, Lifetime::Transient { stage: 1 }, 1,
                        ).map_err(pyerr)?;
                        Some((bars, before))
                    } else {
                        None
                    };
                    FollowColumn::Retain { casts, cell }
                }
                Err(_) => FollowColumn::Missing(dtype, mat.push(
                    Column::na_buffer_kind(dtype, n), SharingMode::Owned, Lifetime::Persistent,
                )),
            };
            changes.push(action);
        }
        let mut admitted = mat.admit(&mut MemoryBudget::host_default()).map_err(pyerr)?;
        let mut columns = admitted.alloc_vec(output, changes.len()).map_err(pyerr)?;
        for (name, action) in after.names().iter().zip(changes) {
            let next = match action {
                FollowColumn::Missing(dtype, slot) => {
                    self.refold_next = true;
                    Column::na_of_admitted(dtype, n, &mut admitted, slot).map_err(pyerr)?
                }
                FollowColumn::Retain { casts, cell } => {
                    let kept = if let Some((bars, before)) = casts {
                        if let Some(bars) = defer_non_memory(bars.execute(&mut admitted))? {
                            defer_non_memory(before.execute(&mut admitted))?
                                .filter(|was| was.equals_exact(cell)).map(|_| bars)
                        } else {
                            before.discard(&mut admitted);
                            None
                        }
                    } else {
                        None
                    };
                    match kept {
                        Some(bars) => bars,
                        None if n == 1 => {
                            self.refold_next = true;
                            cell.clone()
                        }
                        None => return Err(PyValueError::new_err(format!(
                            "cannot overwrite column {name:?} of the forming row: it is the cumulation \
                             of the {n} fine bars folded into the open period, so no single value \
                             replaces it exactly. Write to closed rows, or re-send the latest fine bar \
                             with corrected values."
                        ))),
                    }
                }
            };
            columns.push(next);
        }
        admitted.finish();
        let names = after.names().to_vec();
        let bars = DataFrame::new(names, columns, Some((**held.index()).clone())).map_err(pyerr)?;
        self.open = Some(OpenPeriod::new(bars).map_err(pyerr)?);
        Ok(())
    }
}

impl PyDataFrame {
    /// Fold incoming bars into a tf-aware frame. The open period's bars are kept in a
    /// small frame (`tfs.open`, one bar per timestamp). A bar stamped like the latest
    /// fine bar replaces it, and an earlier timestamp is rejected. The cumulation
    /// replaces `inner`'s last (forming) row and marks that row stale in cached
    /// columns. A bar of a later period
    /// starts a new small frame and appends a new forming row. Assumes `self.tf` is
    /// `Some`.
    ///
    /// All or nothing: bars must have ordered, present timestamps and are admitted
    /// against the raw schema and given exactly its data columns
    /// ([`DataFrame::admit_data_rows`]: no cached or unknown column, matching index
    /// awareness, values converted losslessly, a data column a bar lacks a missing
    /// value), so the open period, the fold and the refold read one complete bar
    /// whatever the append form left out. Several bars are folded on a staged
    /// suffix. The destination admits the whole suffix before it publishes the
    /// rows. Then the staged open period and its checkpoints are installed.
    pub(crate) fn fold_append(&mut self, fine: &DataFrame) -> PyResult<()> {
        let fine_ts: &[i64] = match fine.index().kind() {
            IndexKind::Datetime(v, _) => v.as_slice(),
            _ => {
                return Err(PyValueError::new_err(
                    "append to a time_frame DataFrame requires a DatetimeIndex",
                ))
            }
        };
        // a live fold must see present, non-decreasing
        // timestamps: a NaT bar has no period (symmetric with the cumulate() entry's
        // rejection), and a bar earlier than the latest one already folded would roll
        // over into a non-monotonic index / fold later bars into the wrong period. Late
        // or disordered feed data must be handled explicitly by the caller, never
        // silently corrupt the OHLCV.
        // Admitted before the order is judged: an instant and a wall clock do not compare.
        let tfs = self.tf.as_ref().unwrap();
        // The raw period has no cached columns. Use the displayed frame's
        // admission to report a cached-column input with its data selection.
        if self.inner.has_computed() && fine.names().iter().any(|name| self.inner.is_computed(name)) {
            let _ = self.inner.admit_data_rows(fine).map_err(pyerr)?;
        }
        let raw = tfs.raw_bars_or_seed();
        let mut plan = tfs.fold_plan.clone();
        let bars = FoldLayout::admit_cached(
            &mut plan, Some(&self.inner), raw, fine,
            |name| tfs.cumulators.agg_for(name).as_combine_op(), tfs.cumulators.reduction_options(),
        ).map_err(pyerr)?;
        let result = if bars.rows().height() > 1 {
            self.fold_batch(&bars, &mut MemoryBudget::host_default())
        } else {
            self.fold_bars::<false>(&bars).map(|_| ())
        };
        if result.is_ok() {
            self.tf.as_mut().unwrap().fold_plan = plan;
        }
        result.map_err(|e| fold_order_error(&self.inner, self.tf.as_ref().unwrap(), fine_ts, e))
    }

    #[cold]
    #[inline(never)]
    fn fold_batch(&mut self, bars: &volas_core::AdmittedBars<'_, '_>, budget: &mut MemoryBudget) -> PyResult<()> {
        let probe = self.inner.forming_fold_probe_with_budget(budget).map_err(pyerr)?;
        let mut staged = Self::from_parts(probe, self.tf.clone(), None);
        let first = staged.inner.height();
        let replaced = staged.fold_bars::<true>(bars)?;
        let suffix = staged
            .inner
            .data_rows(if replaced { 0 } else { first }, staged.inner.height())
            .map_err(pyerr)?;
        drop(staged.inner);
        self.inner.append(&suffix).map_err(pyerr)?;
        self.tf = staged.tf;
        Ok(())
    }

    /// Fold admitted bars of the frame's data columns, in time order (see
    /// [`fold_append`](Self::fold_append)), one by one. A staged batch also
    /// reports whether it changed the original forming row.
    #[inline(never)]
    fn fold_bars<const TRACK_REPLACEMENT: bool>(&mut self, admitted: &volas_core::AdmittedBars<'_, '_>) -> PyResult<bool> {
        let bars = admitted.rows();
        let PyDataFrame { inner, tf, .. } = self;
        let tfs = tf.as_deref_mut().expect("fold_append on a plain frame");
        let frame = tfs.time_frame;
        // Borrow the bars' timestamps (they outlive this fn) — no per-bar Vec clone.
        let fine_ts: &[i64] = match bars.index().kind() {
            IndexKind::Datetime(v, _) => v.as_slice(),
            _ => unreachable!("checked by fold_append"), // LCOV_EXCL_LINE
        };
        // The period grid belongs to the FRAME's zone (its index zone; a frame with no
        // rows yet takes the first bar's), never to an incoming bar's: bars are instants,
        // and the frame decides which local day / hour they fall in.
        let tz = match inner.index().kind() {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => bars.index().tz(), // LCOV_EXCL_LINE (a tf frame's index is datetime)
        };
        let mut replaced = false;
        for i in 0..fine_ts.len() {
            // A period is identified by its start on the frame's grid.
            let proof = admitted.bar(i).map_err(pyerr)?;
            let timed = volas_time::TimedBar::new(&proof, frame, &tz).map_err(pyerr)?;
            let key = timed.key();
            // Compute lazy metadata aside too: a rejected publish changes no state.
            // Successful folds memoize the invariant open key below.
            let same_period = match tfs.open.as_ref() {
                None => false,
                Some(open) => {
                    let open_key = match tfs.open_key {
                        Some(k) => k,
                        None => frame.period_start(open.last_ts(), &tz).map_err(pyerr)?,
                    };
                    open_key == key
                }
            };
            // The forming-bar update only reads the bar, so borrow it directly for the
            // common single-row append (no slice copy).
            let bar = proof.rows();
            if !same_period {
                // Roll over: the previous forming bar is final in `inner`; the new row is a
                // stale row like any appended one, resumed from the state as of the closed
                // bar (never stepping the closed bar again). The open period switches only
                // once the row is in.
                tfs.rollover(inner, bar, &timed, &tz)?;
                continue;
            }
            if TRACK_REPLACEMENT && i == 0 { replaced = true; }
            let open = tfs.open.as_mut().unwrap();
            if let Some(aggregate) = &mut tfs.aggregate {
                let push = open.check_timed(&timed).map_err(pyerr)?;
                aggregate.fold_bar(inner, push).map_err(pyerr)?;
            } else {
                // Admit the update on a staged period so a correction can repair
                // the raw bars before replaying the bucket and rebuilding its checkpoints.
                let mut next = open.clone();
                next.push_bar(&proof).map_err(pyerr)?;
                let aggregate = PeriodAggregate::new(&next, &tfs.cumulators, frame, &tz).map_err(pyerr)?;
                let layout = FoldLayout::new(
                    next.bars(), |name| tfs.cumulators.agg_for(name).as_combine_op(),
                    tfs.cumulators.reduction_options(),
                ).and_then(|layout| layout.project(inner)).map_err(pyerr)?;
                layout.check_refold(inner, next.bars()).and_then(|fold| fold.land()).map_err(pyerr)?;
                *open = next;
                tfs.aggregate = Some(aggregate);
            }
            tfs.open_key = Some(key);
            tfs.refold_next = false;
        }
        Ok(replaced)
    }
}

/// Treat a refused lossless cast as an unavailable conversion while propagating
/// host-memory admission errors.
fn defer_non_memory<T>(result: volas_core::Result<T>) -> PyResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ volas_core::VolasError::Memory(_)) => Err(pyerr(error)),
        Err(_) => Ok(None),
    }
}

/// Preserve the established late-feed diagnostic without repeating the checked
/// Index boundary on a successful append. Rejections have not published a bar.
#[cold]
fn fold_order_error(inner: &DataFrame, state: &TfState, incoming: &[i64], error: PyErr) -> PyErr {
    let previous = state.open.as_ref().map(OpenPeriod::last_ts).or_else(|| match inner.index().kind() {
        IndexKind::Datetime(ts, _) => ts.last().copied(),
        _ => None,
    });
    if incoming.first().zip(previous).is_some_and(|(&first, previous)| first < previous) {
        PyValueError::new_err("cannot append an out-of-order bar to a time_frame DataFrame (its timestamp precedes the forming period's latest bar); handle late / re-ordered feed data before folding so the OHLCV stays monotonic")
    } else { error }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAG_BYTES: usize = 137;

    fn bar(timestamp: i64, volume: f64, tag: &str) -> DataFrame {
        DataFrame::new(
            ["volume", "tag", "open", "high", "low"].map(str::to_owned).into(),
            vec![Column::f64(vec![volume]), Column::str(vec![tag.into()]),
                Column::f64(vec![4.]), Column::f64(vec![5.]), Column::f64(vec![3.])],
            Some(volas_core::Index::new(None, IndexKind::Datetime(vec![timestamp].into(), volas_core::Tz::Utc)).unwrap()),
        ).unwrap()
    }

    fn forming_frame() -> PyDataFrame {
        let tag = "x".repeat(TAG_BYTES);
        let mut displayed = bar(0, 10., &tag);
        let directive = "ema:1@volume";
        let parsed = volas_directive::parse(directive).unwrap();
        let node = PyDataFrame::bind(&displayed, &parsed, directive).unwrap();
        volas_directive::frame_runtime::PreparedCache::prepare(
            &displayed, &std::sync::Arc::new(node), directive, 0, volas_core::IndicatorOptions::default(),
        ).unwrap().publish(&mut displayed).unwrap();
        let open = OpenPeriod::new(bar(0, 10., &tag)).unwrap();
        let frame = TimeFrame::from_label("1h").unwrap();
        let mut spec = AggSpec::ohlcv();
        spec.set("tag", volas_time::Agg::First);
        let aggregate = PeriodAggregate::new(&open, &spec, frame, &volas_core::Tz::Utc).unwrap();
        let tf = TfState::from_cumulated(frame, spec, Some(open), Some(aggregate), None);
        PyDataFrame::from_parts(displayed, Some(Box::new(tf)), None)
    }

    #[test]
    fn refused_batch_probe_leaves_frame_unchanged() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let mut frame = forming_frame();
            let before = frame.inner.try_clone().unwrap();
            let continuation = frame.inner.continuation().unwrap();
            let mut incoming = bar(1, 2., "");
            incoming.append_new(&bar(2, 3., "")).unwrap();
            let tf = frame.tf.as_ref().unwrap();
            let mut layout = None;
            let bars = FoldLayout::admit_cached(
                &mut layout, Some(&frame.inner), tf.raw_bars_or_seed(), &incoming,
                |name| tf.cumulators.agg_for(name).as_combine_op(), tf.cumulators.reduction_options(),
            ).unwrap();
            let error = frame.fold_batch(&bars, &mut MemoryBudget::with_cap(Some(0))).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            assert!(frame.inner.equals(&before));
            assert_eq!(frame.inner.continuation().unwrap(), continuation);
            assert_eq!(frame.tf.as_ref().unwrap().open.as_ref().unwrap().last_ts(), 0);
        });
    }

    fn assert_checkpoint_refusal_is_atomic(size: usize, align: usize) {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let mut frame = forming_frame();
            let mut reference = forming_frame();
            // The tag is kept in the displayed row; the raw append adds zero payload bytes.
            let incoming = bar(1, 2., "");
            let (result, fired) = crate::entry_budget::refuse_next_layout(size, align, || frame.append_rows(&incoming));
            assert!(fired, "checkpoint allocation was not attempted");
            assert_eq!(frame.inner.column("volume").unwrap().get_f64(0), 10., "refused append changed displayed volume (append result: {result:?})");
            assert!(result.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            assert!(frame.inner.equals(&reference.inner));
            assert_eq!(frame.inner.continuation().unwrap(), reference.inner.continuation().unwrap());
            assert!(!frame.inner.has_stale_computed());
            assert_eq!(frame.revision(), 0);

            let state = frame.tf.as_ref().unwrap();
            let open = state.open.as_ref().unwrap();
            let aggregate = state.aggregate.as_ref().unwrap();
            assert!(open.bars().equals(reference.tf.as_ref().unwrap().open.as_ref().unwrap().bars()));
            assert_eq!(open.last_ts(), 0);
            assert_eq!(state.open_key, None);
            assert!(aggregate.current().equals(open.bars()));
            assert!(aggregate.prefix(true).is_none());

            frame.append_rows(&incoming).unwrap();
            reference.append_rows(&incoming).unwrap();
            assert_eq!(frame.inner.column("volume").unwrap().get_f64(0), 12.);
            assert!(frame.inner.equals(&reference.inner));
            assert!(frame.inner.has_stale_computed());
            let state = frame.tf.as_ref().unwrap();
            let expected = reference.tf.as_ref().unwrap();
            assert!(state.open.as_ref().unwrap().bars().equals(expected.open.as_ref().unwrap().bars()));
            assert_eq!(state.open.as_ref().unwrap().last_ts(), 1);
            let aggregate = state.aggregate.as_ref().unwrap();
            assert!(aggregate.current().equals(expected.aggregate.as_ref().unwrap().current()));
            assert_eq!(aggregate.prefix(true).unwrap().column("volume").unwrap().get_f64(0), 10.);
        });
    }

    #[test]
    fn same_period_append_reservation_failure_leaves_frame_unchanged() {
        // The shared checkpoint must copy the exact first tag before it can overwrite it.
        assert_checkpoint_refusal_is_atomic(TAG_BYTES, 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    fn same_period_append_admission_failure_leaves_frame_unchanged() {
        // Five columns need ten snapshot slots. The ninth debug audit slot grows
        // its vector out of the eight inline entries (two u128s plus flags/padding).
        assert_checkpoint_refusal_is_atomic(9 * 3 * size_of::<u128>(), align_of::<u128>());
    }

    #[test]
    fn rust_cumulator_propagates_same_period_checkpoint_reservation_failure() {
        let tag = "x".repeat(TAG_BYTES);
        let seed = bar(0, 10., &tag);
        let incoming = bar(1, 2., "");
        let frame = TimeFrame::from_label("1h").unwrap();
        let mut spec = AggSpec::ohlcv();
        spec.set("tag", volas_time::Agg::First);
        let mut cum = volas_time::Cumulator::new(frame, spec);
        cum.append(&seed).unwrap();

        let (result, fired) = crate::entry_budget::refuse_next_layout(TAG_BYTES, 1, || cum.append(&incoming));
        assert!(fired, "checkpoint allocation was not attempted");
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert!(cum.last().unwrap().unwrap().equals(&seed));
        cum.append(&incoming).unwrap();
        let (output, open, _, _) = cum.into_parts().unwrap();
        assert_eq!(output.column("volume").unwrap().get_f64(0), 12.);
        assert_eq!(open.unwrap().last_ts(), 1);
    }

    #[test]
    fn restored_rejects_non_datetime_frame_at_owner() {
        crate::entry_budget::initialize();
        Python::attach(|_py| {
            let plain = DataFrame::new(
                vec!["close".into()],
                vec![Column::f64(vec![1.0, 2.0])],
                None,
            )
            .unwrap();
            let tf = TimeFrame::from_label("1h").unwrap();
            let spec = AggSpec::new(volas_time::Agg::Last, Vec::new());
            assert!(TfState::restored(&plain, tf, spec, None, false, None).is_err());
        });
    }

    #[test]
    fn defer_non_memory_propagates_memory_and_defers_other_errors() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let mem = defer_non_memory::<usize>(Err(volas_core::VolasError::Memory("oom".into())));
            assert!(mem.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            let ovf = defer_non_memory::<usize>(Err(volas_core::VolasError::Overflow("ovf".into())));
            assert_eq!(ovf.unwrap(), None);
            assert_eq!(defer_non_memory::<usize>(Ok(7)).unwrap(), Some(7));
        });
    }
}
