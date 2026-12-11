//! Single aggregate root for a forming (still-open) OHLCV period: owns the
//! open period's fine bars, running aggregate + before-last checkpoint, cached
//! fold layout, open period key, and two-phase serialization admission.

use std::collections::HashMap;

use volas_core::{
    datetime, Column, DType, DataFrame, Index, IndexKind, MaterializationPlan, MemoryBudget,
    Result, SliceMode, Tz, ValueConflict, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::{single_row_slice, AdmittedBar, FoldLayout};
use crate::fold_plan::{GridLabels, ROLE};
use crate::time_frame::{period_key, TimeFrame};

/// Outcome of folding a single fine bar into a [`FormingBar`].
#[derive(Clone, Debug)]
pub enum FoldOutcome {
    /// Same-period append or re-sent revision: updates the target coarse
    /// frame's last row.
    Updated {
        row: DataFrame,
        replaced_last_fine: bool,
    },
    /// Cross-period rollover: closes the previous period and emits the first
    /// row of the new period.
    RolledOver { closed_key: i64, new_row: DataFrame },
}

/// Borrowed snapshot of a [`FormingBar`]'s persisted state for serialization.
pub struct FormingBarSnapshot<'a> {
    pub time_frame: TimeFrame,
    pub spec: &'a AggSpec,
    pub open_bars: Option<&'a DataFrame>,
    pub empty_raw_seed: Option<&'a DataFrame>,
}

/// Unmaterialized open-period metadata validated before allocating buffers.
pub struct RestoredOpenMeta<'a> {
    pub spec: &'a AggSpec,
    pub data_names: &'a [String],
    pub data_dtypes: &'a [DType],
    pub main_tz: &'a Tz,
    pub time_frame: TimeFrame,
    pub forming_key: Option<i64>,
    pub open_names: &'a [String],
    pub open_dtypes: &'a [DType],
    pub open_tz: Option<&'a Tz>,
}

mod aggregate;
mod follow;
#[cfg(test)]
mod tests;

pub(crate) use aggregate::{RunningAggregate, RunningAggregatePlan, TimedBar};

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub(super) enum FormingState {
    Unseeded,
    EmptySeed(DataFrame),
    Open {
        bars: DataFrame,
        key: i64,
        aggregate: Option<RunningAggregate>,
        layout: Option<FoldLayout>,
    },
}

/// Single aggregate root for a live forming OHLCV period.
///
/// Owns the target [`TimeFrame`], per-column [`AggSpec`], and a closed
/// three-state lifecycle (`Unseeded`, `EmptySeed`, or `Open` with fine bars,
/// period key, running aggregate checkpoint, and cached fold layout).
#[derive(Clone)]
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
}

impl FormingBar {
    /// Build a forming bar from the fine bars of one open period, computing
    /// its initial running aggregate within `budget`.
    pub fn from_bars(
        bars: DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let tz = validate_open_bars(&bars)?;
        spec.check(&bars)?;
        let key = period_key(&bars, tf, &tz)?;
        let aggregate = RunningAggregate::new_in_budget(&bars, &spec, tf, &tz, budget)?;
        Ok(Self {
            time_frame: tf,
            spec,
            state: FormingState::Open {
                bars,
                key,
                aggregate: Some(aggregate),
                layout: None,
            },
        })
    }

    /// Build a forming bar from already-cumulated parts (either open fine bars
    /// or a zero-row raw seed).
    pub fn from_cumulated(
        tf: TimeFrame,
        spec: AggSpec,
        open_bars: Option<DataFrame>,
        empty_raw_seed: Option<DataFrame>,
    ) -> Result<Self> {
        Self::from_parts(tf, spec, open_bars, empty_raw_seed, None)
    }

    pub(crate) fn from_parts(
        tf: TimeFrame,
        spec: AggSpec,
        open_bars: Option<DataFrame>,
        empty_raw_seed: Option<DataFrame>,
        aggregate: Option<RunningAggregate>,
    ) -> Result<Self> {
        let state = match (open_bars, empty_raw_seed) {
            (Some(bars), _) => {
                let tz = validate_open_bars(&bars)?;
                let key = period_key(&bars, tf, &tz)?;
                FormingState::Open {
                    bars,
                    key,
                    aggregate,
                    layout: None,
                }
            }
            (None, Some(seed)) => FormingState::EmptySeed(seed),
            (None, None) => FormingState::Unseeded,
        };
        Ok(Self {
            time_frame: tf,
            spec,
            state,
        })
    }

    /// Validate that every label of a strict `DatetimeIndex` is an exact
    /// period start on `time_frame`'s grid in `tz`, returning the final period
    /// start (or `None` when empty).
    pub fn admit_labels(
        time_frame: TimeFrame,
        tz: &Tz,
        labels: impl Iterator<Item = i64>,
    ) -> Result<Option<i64>> {
        let mut periods = time_frame.period_cursor(tz);
        let mut last = None;
        for ns in labels {
            if periods.period_start(ns)? != ns {
                let label = datetime::format_ns_offset(ns, tz);
                let interval = time_frame.label().to_string();
                return Err(VolasError::value_conflict(
                    ValueConflict::LabelOffTimeFrameGrid { interval, label },
                ));
            }
            last = Some(ns);
        }
        Ok(last)
    }

    /// Phase-1 restoration header validation: verifies strict `DatetimeIndex`,
    /// cumulator overrides and dtypes against `empty_data`, and open-period
    /// presence matching `has_rows`. Returns the forming period's start instant
    /// when `has_rows` holds.
    pub fn admit_restored_header(
        has_rows: bool,
        main_tz: Option<&Tz>,
        main_last_ns: Option<i64>,
        empty_data: &DataFrame,
        time_frame: TimeFrame,
        cumulators: &AggSpec,
        has_open: bool,
    ) -> Result<Option<i64>> {
        let refuse = |why: &str| {
            VolasError::Value(format!(
                "the time_frame state is not the frame's own: {why}"
            ))
        };
        let Some(tz) = main_tz else {
            return Err(refuse(
                "its frame has no DatetimeIndex (without NaT, in time order)",
            ));
        };
        for name in cumulators.override_names() {
            if empty_data.column_pos(name).is_none() {
                return Err(VolasError::Value(format!(
                    "cumulators: column {name:?} does not exist in the frame"
                )));
            }
        }
        cumulators.check(empty_data)?;
        if has_open != has_rows {
            return Err(refuse(
                "\"open\" must hold the forming period's bars exactly when the frame has rows",
            ));
        }
        main_last_ns
            .map(|ns| time_frame.period_start(ns, tz))
            .transpose()
    }

    /// Phase-1 open-bar schema and timestamp validation before materializing
    /// open-period column buffers.
    pub fn admit_restored_open_meta(
        meta: &RestoredOpenMeta<'_>,
        open_ts: impl Iterator<Item = i64>,
    ) -> Result<()> {
        let refuse = |why: &str| {
            VolasError::Value(format!(
                "the time_frame state is not the frame's own: {why}"
            ))
        };
        let Some(zone) = meta.open_tz else {
            return Err(refuse(
                "\"open\" bars without a DatetimeIndex (without NaT, in time order)",
            ));
        };
        let matching_schema = meta.open_names == meta.data_names
            && meta.data_dtypes.len() == meta.data_names.len()
            && meta.open_dtypes.len() == meta.open_names.len()
            && meta
                .data_names
                .iter()
                .zip(meta.data_dtypes)
                .zip(meta.open_dtypes)
                .all(|((name, &display), &raw)| {
                    let op = meta.spec.agg_for(name).as_combine_op();
                    op.supports(raw) && display == op.result_dtype(raw)
                });
        let mut cursor = meta.time_frame.period_cursor(meta.main_tz);
        let mut saw_any = false;
        let mut all_in_period = true;
        for ns in open_ts {
            saw_any = true;
            if Some(cursor.period_start(ns)?) != meta.forming_key {
                all_in_period = false;
                break;
            }
        }
        if !matching_schema
            || zone != meta.main_tz
            || meta.forming_key.is_none()
            || !saw_any
            || !all_in_period
        {
            return Err(refuse(
                "\"open\" holds other bars than the forming period's of its data columns",
            ));
        }
        Ok(())
    }

    /// Phase-2 full restoration from materialized buffers, re-validating
    /// header, seed, open-bar metadata, and main-frame labels.
    pub fn from_restored(
        data: &DataFrame,
        time_frame: TimeFrame,
        cumulators: AggSpec,
        open_bars: Option<DataFrame>,
        empty_raw_seed: Option<DataFrame>,
    ) -> Result<Self> {
        let main_dt = datetime_index_slice(data.index());
        let (main_tz, main_last_ns) = (
            main_dt.map(|(tz, _)| tz),
            main_dt.and_then(|(_, l)| l.last().copied()),
        );
        let forming = Self::admit_restored_header(
            data.height() > 0,
            main_tz,
            main_last_ns,
            data,
            time_frame,
            &cumulators,
            open_bars.is_some(),
        )?;
        let seed_matches = match &empty_raw_seed {
            None => data.height() != 0,
            Some(seed) => {
                data.height() == 0
                    && seed.height() == 0
                    && seed.index() == data.index()
                    && seed.names() == data.names()
                    && seed
                        .names()
                        .iter()
                        .zip(seed.columns())
                        .zip(data.columns())
                        .all(|((name, raw), display)| {
                            let op = cumulators.agg_for(name).as_combine_op();
                            op.supports(raw.dtype())
                                && op.result_dtype(raw.dtype()) == display.dtype()
                        })
            }
        };
        if !seed_matches {
            return Err(VolasError::Value(
                "raw_schema must match the empty time frame's index and aggregate columns".into(),
            ));
        }
        if let Some(bars) = &open_bars {
            let tz = main_tz.expect("admit_restored_header required a strict DatetimeIndex");
            let data_dtypes: Vec<DType> = data.columns().iter().map(Column::dtype).collect();
            let open_dtypes: Vec<DType> = bars.columns().iter().map(Column::dtype).collect();
            let open_dt = datetime_index_slice(bars.index());
            let (open_tz, open_ts) = (
                open_dt.map(|(z, _)| z),
                open_dt.map_or(&[][..], |(_, ts)| ts),
            );
            Self::admit_restored_open_meta(
                &RestoredOpenMeta {
                    spec: &cumulators,
                    data_names: data.names(),
                    data_dtypes: &data_dtypes,
                    main_tz: tz,
                    time_frame,
                    forming_key: forming,
                    open_names: bars.names(),
                    open_dtypes: &open_dtypes,
                    open_tz,
                },
                open_ts.iter().copied(),
            )?;
            validate_open_bars(bars)?;
        }
        let (tz, labels) = main_dt.expect("admit_restored_header required a strict DatetimeIndex");
        Self::admit_labels(time_frame, tz, labels.iter().copied())?;
        let state = match (open_bars, empty_raw_seed) {
            (Some(bars), _) => FormingState::Open {
                bars,
                key: forming.expect("admit_restored_header returned a forming key"),
                aggregate: None,
                layout: None,
            },
            (None, Some(seed)) => FormingState::EmptySeed(seed),
            (None, None) => FormingState::Unseeded,
        };
        Ok(Self {
            time_frame,
            spec: cumulators,
            state,
        })
    }

    /// Fold one fine bar `bar[row]` into this forming period.
    ///
    /// - If the bar falls in the current period (increasing timestamp or re-sent
    ///   latest timestamp), updates the open bars and running aggregate in place
    ///   and returns [`FoldOutcome::Updated`].
    /// - If the bar opens a later period, closes the current period and returns
    ///   [`FoldOutcome::RolledOver`].
    /// - On any error, `self` is unchanged.
    pub fn fold_bar(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<FoldOutcome> {
        self.fold_bar_checked(bar, row, budget, &mut |_, _| Ok(()))
    }

    pub(crate) fn fold_bar_with_rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_bar_inner(bar, row, budget, &mut |_, _| Ok(()), on_rollover)
    }

    pub(crate) fn fold_bar_checked(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_bar_inner(bar, row, budget, check_i64, |_, _| Ok(()))
    }

    fn fold_bar_inner(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<FoldOutcome> {
        let (outcome, growth) = {
            let mut scope = budget.scope();
            let single = single_row_slice(bar, row, row_out_of_bounds, &mut scope)?;
            if !matches!(self.state, FormingState::Open { .. }) {
                let after_transient = scope.committed();
                let new_row = self.start_first_bar(&single, &mut scope, check_i64)?;
                let growth = scope.committed().saturating_sub(after_transient);
                (
                    FoldOutcome::Updated {
                        row: new_row,
                        replaced_last_fine: false,
                    },
                    growth,
                )
            } else {
                let FormingState::Open {
                    bars: open_bars,
                    key: open_key,
                    aggregate,
                    layout: held_layout,
                } = &self.state
                else {
                    unreachable!("checked Open above");
                };
                let open_key = *open_key;
                let has_aggregate = aggregate.is_some();
                let tz = open_bars.index().tz();
                let last_ts = last_timestamp(open_bars)?;

                let mut layout = held_layout.clone();
                let admitted = FoldLayout::admit_cached(
                    &mut layout,
                    open_bars,
                    &single,
                    |n| self.spec.agg_for(n).as_combine_op(),
                    self.spec.reduction_options(),
                    &mut scope,
                )?;
                let after_transient = scope.committed();
                let proof = admitted.bar(0)?;
                let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
                let key = timed.key();

                let outcome = if key > open_key && timed.timestamp() > last_ts {
                    let new_row =
                        self.commit_rollover(&proof, &timed, &mut scope, check_i64, on_rollover)?;
                    self.set_layout(layout);
                    FoldOutcome::RolledOver {
                        closed_key: open_key,
                        new_row,
                    }
                } else if key != open_key {
                    return Err(VolasError::Value(
                        "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp"
                            .into(),
                    ));
                } else if !has_aggregate && timed.timestamp() == last_ts {
                    let mut corrected = open_bars.try_clone()?;
                    let append = proof.prepare_append(&mut corrected)?;
                    let replaced_last_fine = append.replaces();
                    append.reserve(&mut scope)?.land();
                    let agg = RunningAggregate::new_in_budget(
                        &corrected,
                        &self.spec,
                        self.time_frame,
                        &tz,
                        &mut scope,
                    )?;
                    let row = agg.current().try_clone()?;
                    check_row_i64(&row, check_i64)?;
                    self.state = FormingState::Open {
                        bars: corrected,
                        key: open_key,
                        aggregate: Some(agg),
                        layout,
                    };
                    FoldOutcome::Updated {
                        row,
                        replaced_last_fine,
                    }
                } else {
                    let FormingState::Open {
                        bars: open_bars,
                        aggregate,
                        layout: held_layout,
                        ..
                    } = &mut self.state
                    else {
                        unreachable!("checked Open above");
                    };
                    if aggregate.is_none() {
                        *aggregate = Some(RunningAggregate::new_in_budget(
                            open_bars,
                            &self.spec,
                            self.time_frame,
                            &tz,
                            &mut scope,
                        )?);
                    }
                    let aggregate = aggregate.as_mut().expect("initialized above");
                    let append = proof.prepare_append(open_bars)?;
                    let replaced_last_fine = append.replaces();
                    aggregate.publish_bar_checked(append, &timed, last_ts, &mut scope, check_i64)?;
                    let row = aggregate.current().try_clone()?;
                    *held_layout = layout;
                    FoldOutcome::Updated {
                        row,
                        replaced_last_fine,
                    }
                };
                let growth = scope.committed().saturating_sub(after_transient);
                (outcome, growth)
            }
        };
        if growth > 0 {
            budget.charge_persistent(1, growth, ROLE)?;
        }
        Ok(outcome)
    }

    /// Explicitly roll over to a later period starting with `bar[row]`,
    /// returning the new period's initial coarse row.
    pub fn rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let (new_row, growth) = {
            let mut scope = budget.scope();
            let single = single_row_slice(bar, row, row_out_of_bounds, &mut scope)?;
            if !matches!(self.state, FormingState::Open { .. }) {
                let after_transient = scope.committed();
                let new_row = self.start_first_bar(&single, &mut scope, &mut |_, _| Ok(()))?;
                let growth = scope.committed().saturating_sub(after_transient);
                (new_row, growth)
            } else {
                let FormingState::Open {
                    bars: open_bars,
                    key: open_key,
                    layout: held_layout,
                    ..
                } = &self.state
                else {
                    unreachable!("checked Open above");
                };
                let open_key = *open_key;
                let tz = open_bars.index().tz();
                let last_ts = last_timestamp(open_bars)?;

                let mut layout = held_layout.clone();
                let admitted = FoldLayout::admit_cached(
                    &mut layout,
                    open_bars,
                    &single,
                    |n| self.spec.agg_for(n).as_combine_op(),
                    self.spec.reduction_options(),
                    &mut scope,
                )?;
                let after_transient = scope.committed();
                let proof = admitted.bar(0)?;
                let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
                if timed.key() <= open_key || timed.timestamp() <= last_ts {
                    return Err(VolasError::Value(
                        "period aggregate restart requires a later period on the same grid".into(),
                    ));
                }
                let new_row = self.commit_rollover(
                    &proof,
                    &timed,
                    &mut scope,
                    &mut |_, _| Ok(()),
                    |_, _| Ok(()),
                )?;
                self.set_layout(layout);
                let growth = scope.committed().saturating_sub(after_transient);
                (new_row, growth)
            }
        };
        if growth > 0 {
            budget.charge_persistent(1, growth, ROLE)?;
        }
        Ok(new_row)
    }

    fn set_layout(&mut self, next: Option<FoldLayout>) {
        if let FormingState::Open { layout, .. } = &mut self.state {
            *layout = next;
        }
    }

    fn commit_rollover(
        &mut self,
        proof: &AdmittedBar<'_, '_>,
        timed: &TimedBar<'_, '_, '_, '_>,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<DataFrame> {
        let (index_name, prev_row) = match &self.state {
            FormingState::Open {
                bars, aggregate, ..
            } => (
                bars.index().name(),
                aggregate.as_ref().map(RunningAggregate::current),
            ),
            _ => unreachable!("rollover requires an open period"),
        };
        let mut scope = budget.scope();
        let (next_open, new_row, next_agg) =
            materialize_new_period(proof, timed, index_name, &mut scope)?;
        check_row_i64(&new_row, check_i64)?;
        if let Some(prev_row) = prev_row {
            on_rollover(prev_row, &mut scope)?;
        }
        scope.commit();
        self.state = FormingState::Open {
            bars: next_open,
            key: timed.key(),
            aggregate: Some(next_agg),
            layout: None,
        };
        Ok(new_row)
    }

    /// Re-aggregate the open period's fine bars from scratch within `budget`,
    /// returning the freshly reduced coarse row.
    pub fn refold(&mut self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let FormingState::Open {
            bars: open_bars,
            key,
            aggregate,
            ..
        } = &mut self.state
        else {
            return Err(VolasError::Value("cumulation period has no bars".into()));
        };
        let tz = validate_open_bars(open_bars)?;
        let next_key = period_key(open_bars, self.time_frame, &tz)?;
        let next_agg =
            RunningAggregate::new_in_budget(open_bars, &self.spec, self.time_frame, &tz, budget)?;
        let row = next_agg.current().try_clone()?;
        *key = next_key;
        *aggregate = Some(next_agg);
        Ok(row)
    }

    pub fn time_frame(&self) -> TimeFrame {
        self.time_frame
    }

    pub fn spec(&self) -> &AggSpec {
        &self.spec
    }

    pub fn open_key(&self) -> Option<i64> {
        match &self.state {
            FormingState::Open { key, .. } => Some(*key),
            _ => None,
        }
    }

    pub fn last_ts(&self) -> Option<i64> {
        self.bars().and_then(|bars| last_timestamp(bars).ok())
    }

    pub fn bars(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { bars, .. } => Some(bars),
            _ => None,
        }
    }

    pub fn empty_raw_seed(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::EmptySeed(seed) => Some(seed),
            _ => None,
        }
    }

    pub fn raw_bars_or_seed(&self) -> &DataFrame {
        match &self.state {
            FormingState::Open { bars, .. } => bars,
            FormingState::EmptySeed(seed) => seed,
            FormingState::Unseeded => {
                panic!("a live time frame has raw bars or an empty seed")
            }
        }
    }

    /// Return a borrowed snapshot of the persisted state for serialization.
    pub fn snapshot(&self) -> FormingBarSnapshot<'_> {
        FormingBarSnapshot {
            time_frame: self.time_frame,
            spec: &self.spec,
            open_bars: self.bars(),
            empty_raw_seed: self.empty_raw_seed(),
        }
    }

    /// Build a forming bar seeded from `data`'s already-aggregated bars on `tf`'s
    /// grid: validates a strict `DatetimeIndex`, checks every label is a period
    /// start, checks `spec` against `data`, and keeps either the last row as the
    /// forming bar or `data` itself as the empty raw seed.
    pub fn seeded(tf: TimeFrame, spec: AggSpec, data: &DataFrame) -> Result<Self> {
        let Some((tz, labels)) = datetime_index_slice(data.index()) else {
            return Err(VolasError::Value(
                "time_frame requires a DatetimeIndex".into(),
            ));
        };
        let last_key = Self::admit_labels(tf, tz, labels.iter().copied())?;
        spec.check(data)?;
        let state = match last_key {
            None => FormingState::EmptySeed(data.try_clone()?),
            Some(key) => {
                let last = data.height() - 1;
                FormingState::Open {
                    bars: data.slice_rows(last, last + 1, SliceMode::LiveAppend)?,
                    key,
                    aggregate: None,
                    layout: None,
                }
            }
        };
        Ok(Self {
            time_frame: tf,
            spec,
            state,
        })
    }

    /// Type an empty display frame's columns to their aggregate result dtypes up front
    /// while preserving the raw input dtypes in `empty_raw_seed`.
    pub fn type_empty_display(&self, frame: &mut DataFrame) -> Result<()> {
        if let FormingState::EmptySeed(seed) = &self.state {
            for (name, raw) in seed.names().iter().zip(seed.columns()) {
                let result = self.spec.result_dtype(name, raw.dtype());
                if result != raw.dtype() {
                    frame.set_column(name, Column::na_of(result, 0)?)?;
                }
            }
        }
        Ok(())
    }

    /// Compare effective aggregators against `spec` for the given data column `names`.
    pub fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.spec.equivalent_for(spec, names)
    }

    /// Re-seed this forming bar over `data` (a re-labelled or re-typed derivation),
    /// retaining surviving column overrides and raw seed dtypes when empty.
    pub fn reseeded(&self, data: &DataFrame) -> Result<Self> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        let mut next = Self::seeded(self.time_frame, spec, data)?;
        if data.height() == 0 {
            next.state = FormingState::EmptySeed(self.empty_seed_for(data)?);
        }
        Ok(next)
    }

    /// Re-seed over `data` when it still has a strict `DatetimeIndex`; otherwise
    /// return `Ok(None)` (the derived frame becomes a plain frame).
    pub fn relabelled(&self, data: &DataFrame) -> Result<Option<Self>> {
        if datetime_index_slice(data.index()).is_some() {
            self.reseeded(data).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Project this forming bar onto `data` (a column projection of its frame's data
    /// columns), bringing the open period's bars in line within `budget`.
    pub fn projected(&self, data: &DataFrame, budget: &mut MemoryBudget) -> Result<Self> {
        let mut next = self.clone();
        next.spec.retain_columns(data);
        let growth = {
            let mut scope = budget.scope();
            let row = data
                .height()
                .checked_sub(1)
                .map(|last| data.slice_rows_in_budget(last, last + 1, SliceMode::ReadOnly, &mut scope))
                .transpose()?;
            let after_transient = scope.committed();
            let empty_next = (data.height() == 0).then_some(data);
            next.follow(row.as_ref(), row.as_ref(), empty_next, &mut scope)?;
            scope.committed().saturating_sub(after_transient)
        };
        if growth > 0 {
            budget.charge_persistent(1, growth, ROLE)?;
        }
        Ok(next)
    }

    /// Rename data columns and aggregator overrides by `mapping`.
    pub fn renamed(&self, mapping: &HashMap<String, String>) -> Result<Self> {
        let state = match &self.state {
            FormingState::Unseeded => FormingState::Unseeded,
            FormingState::EmptySeed(raw) => FormingState::EmptySeed(raw.rename(mapping)?),
            FormingState::Open { bars, key, .. } => FormingState::Open {
                bars: bars.rename(mapping)?,
                key: *key,
                aggregate: None,
                layout: None,
            },
        };
        Ok(Self {
            time_frame: self.time_frame,
            spec: self.spec.renamed(mapping),
            state,
        })
    }

    /// Move the open period's bars and empty seed into `data`'s timezone using `rezone`.
    /// Returns `Ok(None)` if any label of `data` or any open bar falls off the target grid.
    pub fn rezoned(
        &self,
        data: &DataFrame,
        rezone: impl Fn(&DataFrame) -> Result<DataFrame>,
    ) -> Result<Option<Self>> {
        let IndexKind::Datetime(labels, tz) = data.index().kind() else {
            return Ok(None);
        };
        let mut cursor = self.time_frame.period_cursor(tz);
        if !labels
            .iter()
            .all(|&ns| cursor.period_start(ns).is_ok_and(|p| p == ns))
        {
            return Ok(None);
        }
        let state = match &self.state {
            FormingState::Unseeded => FormingState::Unseeded,
            FormingState::EmptySeed(seed) => FormingState::EmptySeed(rezone(seed)?),
            FormingState::Open { bars, .. } => {
                let Some(key) = labels.last().copied() else {
                    return Ok(None);
                };
                let moved = rezone(bars)?;
                let IndexKind::Datetime(ts, _) = moved.index().kind() else {
                    return Ok(None);
                };
                if !ts.iter().all(|&t| cursor.period_start(t).ok() == Some(key)) {
                    return Ok(None);
                }
                validate_open_bars(&moved)?;
                FormingState::Open {
                    bars: moved,
                    key,
                    aggregate: None,
                    layout: None,
                }
            }
        };
        Ok(Some(Self {
            time_frame: self.time_frame,
            spec: self.spec.clone(),
            state,
        }))
    }
}

pub(super) fn row_out_of_bounds() -> VolasError {
    VolasError::Shape("forming bar row index is out of bounds".into())
}

fn materialize_new_period(
    proof: &AdmittedBar<'_, '_>,
    timed: &TimedBar<'_, '_, '_, '_>,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
) -> Result<(DataFrame, DataFrame, RunningAggregate)> {
    let bars = proof.rows();
    let tz = timed.zone();
    let key = [timed.key()];
    let mut mat = MaterializationPlan::new(ROLE, 2);
    let open_plan = bars.plan_owned_slice(0, 1, &mut mat);
    let labels = GridLabels::new(&mut mat, &key, 1);
    let row_plan = proof.plan_reduction(&mut mat)?;
    let mut scope = budget.scope();
    let mut admitted = mat.admit(&mut scope)?;
    let name = index_name.map(str::to_owned);
    let next_open = open_plan.execute(&mut admitted, name.clone(), tz.clone())?;
    let current = row_plan
        .execute(
            labels.execute(name.as_deref(), tz, &mut admitted)?,
            &mut admitted,
        )?
        .into_frame();
    let new_row = current.try_clone()?;
    let next_agg = RunningAggregate::from_current(current, timed, &mut scope)?;
    admitted.finish();
    scope.commit();
    Ok((next_open, new_row, next_agg))
}

fn validate_open_bars(bars: &DataFrame) -> Result<Tz> {
    match bars.index().kind() {
        IndexKind::Datetime(ts, tz) => {
            if ts.is_empty() {
                return Err(VolasError::Value(
                    "an open period needs at least one bar".into(),
                ));
            }
            Ok(tz.clone())
        }
        _ => Err(VolasError::Value(
            "an open period needs a DatetimeIndex".into(),
        )),
    }
}

fn last_timestamp(bars: &DataFrame) -> Result<i64> {
    match bars.index().kind() {
        IndexKind::Datetime(ts, _) if !ts.is_empty() => Ok(ts[ts.len() - 1]),
        IndexKind::Datetime(..) => Err(VolasError::Value(
            "an open period needs at least one bar".into(),
        )),
        _ => Err(VolasError::Value(
            "an open period needs a DatetimeIndex".into(),
        )),
    }
}

fn defer_non_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(None),
    }
}

fn datetime_index_slice(index: &Index) -> Option<(&Tz, &[i64])> {
    match (index.kind(), index.is_strict_datetime()) {
        (IndexKind::Datetime(labels, tz), true) => Some((tz, labels.as_slice())),
        _ => None,
    }
}

pub(super) fn check_tz_awareness(bar_tz: &Tz, target_tz: &Tz) -> Result<()> {
    if bar_tz.is_aware() != target_tz.is_aware() {
        let (bar_kind, frame_kind) = if bar_tz.is_aware() {
            ("tz-aware", "tz-naive")
        } else {
            ("tz-naive", "tz-aware")
        };
        return Err(VolasError::Value(format!(
            "cannot append a {bar_kind} bar to a {frame_kind} time_frame DataFrame"
        )));
    }
    Ok(())
}

pub(super) fn check_row_i64(
    row: &DataFrame,
    check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
) -> Result<()> {
    for (name, col) in row.names().iter().zip(row.columns()) {
        if let volas_core::column::fold::FoldValue::Number(volas_core::Scalar::I64(v)) =
            col.fold_value_at(0)
        {
            check_i64(name, v)?;
        }
    }
    Ok(())
}
