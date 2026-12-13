//! Single aggregate root for a forming (still-open) OHLCV period: owns the
//! open period's fine bars, running aggregate checkpoint, cached fold layout,
//! open period key, and two-phase serialization admission.

use std::collections::HashMap;

use volas_core::materialization::MemoryReservation;
use volas_core::{
    datetime, Column, DType, DataFrame, Index, IndexKind, MemoryBudget,
    Result, SliceMode, Tz, ValueConflict, VolasError,
};

use crate::agg::AggSpec;
use crate::fold_input::{single_row_slice, AdmittedBar, FoldLayout};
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
mod validate;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_budget;

pub(crate) use aggregate::{materialize_new_period, RunningAggregate, RunningAggregatePlan, TimedBar};
use validate::{
    validate_empty_raw_seed_input, validate_open_bars_input, validate_seeded_grid_input,
};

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
pub struct FormingBar {
    time_frame: TimeFrame,
    spec: AggSpec,
    state: FormingState,
    reservation: MemoryReservation,
}

impl Clone for FormingBar {
    fn clone(&self) -> Self {
        Self {
            time_frame: self.time_frame,
            spec: self.spec.clone(),
            state: self.state.clone(),
            reservation: MemoryReservation::untracked(),
        }
    }
}

impl FormingBar {
    /// Build a forming bar from the fine bars of one open period within `budget`.
    /// Reserves the forming bar's retained resident bytes on `budget`.
    ///
    /// # Errors
    /// Returns an error on invalid input/spec, non-datetime index, overflow, or budget refusal.
    pub fn from_bars(
        bars: DataFrame,
        tf: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let tz = validate_open_bars_input(&bars, &spec)?;
        let key = period_key(&bars, tf, &tz)?;
        let aggregate = budget.transient(|scope| {
            RunningAggregate::new_in_budget(&bars, &spec, tf, &tz, scope)
        })?;
        let mut fb = Self {
            time_frame: tf,
            spec,
            state: FormingState::Open {
                bars,
                key,
                aggregate: Some(aggregate),
                layout: None,
            },
            reservation: MemoryReservation::untracked(),
        };
        fb.sync_reservation(budget)?;
        Ok(fb)
    }

    /// Build a forming bar from already-cumulated parts (either open fine bars
    /// or a zero-row raw seed).
    #[doc(hidden)] pub fn from_cumulated(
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
            (Some(_), Some(_)) => {
                return Err(VolasError::Value(
                    "forming bar cannot have both open bars and an empty raw seed".into(),
                ));
            }
            (Some(bars), None) => {
                let tz = validate_open_bars_input(&bars, &spec)?;
                let key = period_key(&bars, tf, &tz)?;
                FormingState::Open {
                    bars,
                    key,
                    aggregate,
                    layout: None,
                }
            }
            (None, Some(seed)) => {
                validate_empty_raw_seed_input(&seed, &spec)?;
                FormingState::EmptySeed(seed)
            }
            (None, None) => FormingState::Unseeded,
        };
        Ok(Self {
            time_frame: tf,
            spec,
            state,
            reservation: MemoryReservation::untracked(),
        })
    }

    /// Validate that every label of a strict `DatetimeIndex` is an exact
    /// period start on `time_frame`'s grid in `tz`, returning the final period
    /// start (or `None` when empty).
    #[doc(hidden)] pub fn admit_labels(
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
    #[doc(hidden)] pub fn admit_restored_header(
        has_rows: bool,
        main_tz: Option<&Tz>,
        main_last_ns: Option<i64>,
        empty_data: &DataFrame,
        time_frame: TimeFrame,
        cumulators: &AggSpec,
        has_open: bool,
    ) -> Result<Option<i64>> {
        let Some(tz) = main_tz else {
            return Err(restore_mismatch(
                "its frame has no DatetimeIndex (without NaT, in time order)",
            ));
        };
        for name in cumulators.override_names() {
            if empty_data.column_pos(name).is_none() {
                return Err(VolasError::Value(format!(
                    "aggregation spec: column {name:?} does not exist in the frame"
                )));
            }
        }
        cumulators.check(empty_data)?;
        if has_open != has_rows {
            return Err(restore_mismatch(
                "open-period bars must be present exactly when the frame has rows",
            ));
        }
        main_last_ns
            .map(|ns| time_frame.period_start(ns, tz))
            .transpose()
    }

    /// Phase-1 open-bar schema and timestamp validation before materializing
    /// open-period column buffers.
    #[doc(hidden)] pub fn admit_restored_open_meta(
        meta: &RestoredOpenMeta<'_>,
        open_ts: impl Iterator<Item = i64>,
    ) -> Result<()> {
        let Some(zone) = meta.open_tz else {
            return Err(restore_mismatch(
                "open-period bars require a DatetimeIndex (without NaT, in time order)",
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
                    let op = meta.spec.op_for(name);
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
            return Err(restore_mismatch(
                "open-period bars do not match the forming period of its data columns",
            ));
        }
        Ok(())
    }

    /// Phase-2 full restoration from materialized buffers, re-validating
    /// header, seed, open-bar metadata, and main-frame labels.
    #[doc(hidden)] pub fn from_restored(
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
                            let op = cumulators.op_for(name);
                            op.supports(raw.dtype())
                                && op.result_dtype(raw.dtype()) == display.dtype()
                        })
            }
        };
        if !seed_matches {
            return Err(VolasError::Value(
                "raw schema must match the empty period frame's index and aggregate columns".into(),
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
            validate_open_bars_input(bars, &cumulators)?;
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
            reservation: MemoryReservation::untracked(),
        })
    }

    /// Fold fine bar `bar[row]` into this forming period (updating in place or
    /// rolling over to a later period). Commits the signed net change in retained
    /// bytes to `budget` (refunding released bytes on rollover). On any error,
    /// `self` and `budget` are unchanged.
    ///
    /// # Errors
    /// Returns an error on out-of-bounds row, schema/order mismatch, overflow, or budget refusal.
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
        self.fold_bar_inner(bar, row, budget, false, &mut |_, _| Ok(()), on_rollover)
    }

    pub(crate) fn fold_bar_checked(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.fold_bar_inner(bar, row, budget, true, check_i64, |_, _| Ok(()))
    }

    fn fold_bar_inner(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        settle_net: bool,
        check_i64: &mut impl FnMut(&str, i64) -> Result<()>,
        on_rollover: impl FnOnce(&DataFrame, &mut MemoryBudget) -> Result<()>,
    ) -> Result<FoldOutcome> {
        self.with_open_bar_step(
            bar,
            row,
            budget,
            settle_net,
            check_i64,
            |new_row| FoldOutcome::Updated {
                row: new_row,
                replaced_last_fine: false,
            },
            |this, open_key, tz, last_ts, proof, timed, scope, check_i64| {
                let key = timed.key();
                let has_aggregate = matches!(
                    &this.state,
                    FormingState::Open {
                        aggregate: Some(_),
                        ..
                    }
                );
                if key > open_key && timed.timestamp() > last_ts {
                    let new_row =
                        this.commit_rollover(proof, timed, scope, check_i64, on_rollover)?;
                    Ok(FoldOutcome::RolledOver {
                        closed_key: open_key,
                        new_row,
                    })
                } else if key != open_key {
                    Err(VolasError::Value(
                        "period aggregate push requires an increasing bar in the same period, or a re-send of its latest timestamp"
                            .into(),
                    ))
                } else if !has_aggregate && timed.timestamp() == last_ts {
                    let FormingState::Open {
                        bars: open_bars, ..
                    } = &this.state
                    else {
                        unreachable!("checked Open above");
                    };
                    let mut corrected = open_bars.try_clone()?;
                    let append = proof.prepare_append(&mut corrected)?;
                    let replaced_last_fine = append.replaces();
                    append.reserve(scope)?.land();
                    let agg = RunningAggregate::new_in_budget(
                        &corrected,
                        &this.spec,
                        this.time_frame,
                        tz,
                        scope,
                    )?;
                    let row = agg.current().try_clone()?;
                    check_row_i64(&row, check_i64)?;
                    this.state = FormingState::Open {
                        bars: corrected,
                        key: open_key,
                        aggregate: Some(agg),
                        layout: None,
                    };
                    Ok(FoldOutcome::Updated {
                        row,
                        replaced_last_fine,
                    })
                } else {
                    let FormingState::Open {
                        bars: open_bars,
                        aggregate,
                        ..
                    } = &mut this.state
                    else {
                        unreachable!("checked Open above");
                    };
                    let mut new_agg = if aggregate.is_none() {
                        Some(RunningAggregate::new_in_budget(
                            open_bars,
                            &this.spec,
                            this.time_frame,
                            tz,
                            scope,
                        )?)
                    } else {
                        None
                    };
                    let target_agg = new_agg
                        .as_mut()
                        .or(aggregate.as_mut())
                        .expect("initialized above");
                    let append = proof.prepare_append(open_bars)?;
                    let replaced_last_fine = append.replaces();
                    let row = target_agg
                        .publish_bar_checked(append, timed, last_ts, scope, check_i64)?;
                    if let Some(agg) = new_agg {
                        *aggregate = Some(agg);
                    }
                    Ok(FoldOutcome::Updated {
                        row,
                        replaced_last_fine,
                    })
                }
            },
        )
    }

    /// Roll over to a later period starting with `bar[row]`, returning the new coarse row.
    /// Commits the signed net change in retained bytes to `budget` (refunding released bytes).
    ///
    /// # Errors
    /// Returns an error if `bar[row]` does not open a later period, schema mismatches, or `budget` refuses.
    pub fn rollover(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.with_open_bar_step(
            bar,
            row,
            budget,
            true,
            &mut |_, _| Ok(()),
            |new_row| new_row,
            |this, open_key, _tz, last_ts, proof, timed, scope, check_i64| {
                if timed.key() <= open_key || timed.timestamp() <= last_ts {
                    return Err(VolasError::Value(
                        "period aggregate restart requires a later period on the same grid".into(),
                    ));
                }
                this.commit_rollover(proof, timed, scope, check_i64, |_, _| Ok(()))
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_open_bar_step<R, C: FnMut(&str, i64) -> Result<()>>(
        &mut self,
        bar: &DataFrame,
        row: usize,
        budget: &mut MemoryBudget,
        settle_net: bool,
        check_i64: &mut C,
        on_first: impl FnOnce(DataFrame) -> R,
        on_open: impl FnOnce(
            &mut Self,
            i64,
            &Tz,
            i64,
            &crate::fold_input::AdmittedBar<'_, '_>,
            &TimedBar,
            &mut MemoryBudget,
            &mut C,
        ) -> Result<R>,
    ) -> Result<R> {
        if settle_net && !self.reservation.is_tracked_by(budget) {
            let rows = self.bars().map_or(0, DataFrame::height);
            budget.check_transient(rows, self.retained_bytes(), "forming bar")?;
        }
        let out = budget.transient(|scope| -> Result<R> {
            if row >= bar.height() {
                self.validate_fine_bar(bar, scope)?;
                volas_core::bounds::check_pos(row, bar.height(), "forming bar row")?;
            }
            let single = single_row_slice(bar, row, scope)?;
            if !matches!(self.state, FormingState::Open { .. }) {
                scope.mark_transient();
                let new_row = self.start_first_bar(&single, scope, check_i64)?;
                drop(single);
                return Ok(on_first(new_row));
            }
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
                |n| self.spec.op_for(n),
                self.spec.reduction_options(),
                scope,
            )?;
            scope.mark_transient();
            let proof = admitted.bar()?;
            let timed = TimedBar::new(&proof, self.time_frame, &tz)?;
            let res = on_open(
                self,
                open_key,
                &tz,
                last_ts,
                &proof,
                &timed,
                scope,
                check_i64,
            );
            drop(admitted);
            let out = res?;
            self.set_layout(layout);
            drop(single);
            Ok(out)
        })?;
        if settle_net {
            self.sync_reservation(budget)?;
        }
        Ok(out)
    }

    /// Bytes currently reserved by this forming bar on its budget ledger.
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    pub(crate) fn adopt_reservation(&mut self, reservation: MemoryReservation) {
        self.reservation = reservation;
    }

    pub(crate) fn sync_reservation(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        let rows = self.bars().map_or(0, DataFrame::height);
        self.reservation
            .try_resize(budget, rows, self.retained_bytes(), "forming bar")
    }

    /// Measured retained storage bytes of the open forming period (fine bars and
    /// running aggregate), or the empty schema seed when unopen.
    #[doc(hidden)] pub fn retained_bytes(&self) -> u128 {
        match &self.state {
            FormingState::Unseeded => 0,
            FormingState::EmptySeed(seed) => seed.storage_bytes(),
            FormingState::Open {
                bars, aggregate, ..
            } => bars
                .storage_bytes()
                .saturating_add(aggregate.as_ref().map_or(0, RunningAggregate::retained_bytes)),
        }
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

    /// Re-aggregate the open period's fine bars from scratch within `budget`.
    /// Resizes this forming bar's reservation on `budget` before publishing.
    ///
    /// # Errors
    /// Returns an error if no period is open, aggregation fails, or `budget` refuses allocation.
    pub fn refold(&mut self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let (next_key, next_agg, row, rows, after) = {
            let FormingState::Open { bars: open_bars, .. } = &self.state else {
                return Err(VolasError::Value("cumulation period has no bars".into()));
            };
            let tz = validate_open_bars_input(open_bars, &self.spec)?;
            let next_key = period_key(open_bars, self.time_frame, &tz)?;
            let (next_agg, row) = budget.transient(|scope| -> Result<_> {
                let next_agg = RunningAggregate::new_in_budget(open_bars, &self.spec, self.time_frame, &tz, scope)?;
                let row = next_agg.current().try_clone()?;
                Ok((next_agg, row))
            })?;
            let after = open_bars.storage_bytes().saturating_add(next_agg.retained_bytes());
            (next_key, next_agg, row, open_bars.height(), after)
        };
        self.reservation.try_resize(budget, rows, after, "forming bar")?;
        if let FormingState::Open { key, aggregate, .. } = &mut self.state {
            *key = next_key;
            *aggregate = Some(next_agg);
        }
        Ok(row)
    }

    /// Target [`TimeFrame`] for this forming bar.
    pub fn time_frame(&self) -> TimeFrame { self.time_frame }

    /// Per-column [`AggSpec`] used to fold bars into this period.
    pub fn spec(&self) -> &AggSpec { &self.spec }

    /// Grid start timestamp (UTC epoch nanoseconds) of the open period, if any.
    pub fn open_key(&self) -> Option<i64> {
        match &self.state { FormingState::Open { key, .. } => Some(*key), _ => None }
    }

    /// Latest fine-bar timestamp (UTC epoch nanoseconds) folded into the open period, if any.
    pub fn last_ts(&self) -> Option<i64> { self.bars().and_then(|bars| last_timestamp(bars).ok()) }

    /// Retained fine bars belonging to the currently open period, if any.
    pub fn bars(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::Open { bars, .. } => Some(bars), _ => None }
    }

    #[doc(hidden)] pub fn empty_raw_seed(&self) -> Option<&DataFrame> {
        match &self.state { FormingState::EmptySeed(seed) => Some(seed), _ => None }
    }

    #[doc(hidden)] pub fn raw_bars_or_seed(&self) -> Option<&DataFrame> {
        match &self.state {
            FormingState::Open { bars, .. } => Some(bars),
            FormingState::EmptySeed(seed) => Some(seed),
            FormingState::Unseeded => None,
        }
    }

    /// Return a borrowed snapshot of the persisted state for serialization.
    #[doc(hidden)] pub fn snapshot(&self) -> FormingBarSnapshot<'_> {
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
    #[doc(hidden)] pub fn seeded(tf: TimeFrame, spec: AggSpec, data: &DataFrame) -> Result<Self> {
        let (tz, labels) = validate_seeded_grid_input(data, &spec)?;
        let last_key = Self::admit_labels(tf, tz, labels.iter().copied())?;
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
            reservation: MemoryReservation::untracked(),
        })
    }

    /// Type an empty display frame's columns to their aggregate result dtypes up front
    /// while preserving the raw input dtypes in `empty_raw_seed`.
    #[doc(hidden)] pub fn type_empty_display(&self, frame: &mut DataFrame) -> Result<()> {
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
    #[doc(hidden)] pub fn same_cumulators(&self, spec: &AggSpec, names: &[String]) -> bool {
        self.spec.equivalent_for(spec, names)
    }

    /// Re-seed this forming bar over `data` (a re-labelled or re-typed derivation),
    /// retaining surviving column overrides and raw seed dtypes when empty.
    #[doc(hidden)] pub fn reseeded(&self, data: &DataFrame) -> Result<Self> {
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
    #[doc(hidden)] pub fn relabelled(&self, data: &DataFrame) -> Result<Option<Self>> {
        if datetime_index_slice(data.index()).is_some() {
            self.reseeded(data).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Project this forming bar onto `data` (a column projection of its frame's data
    /// columns), bringing the open period's bars in line within `budget`.
    #[doc(hidden)] pub fn projected(&self, data: &DataFrame, budget: &mut MemoryBudget) -> Result<Self> {
        let mut next = self.clone();
        next.spec.retain_columns(data);
        budget.transient(|scope| -> Result<()> {
            let row = data
                .height()
                .checked_sub(1)
                .map(|last| data.slice_rows_in_budget(last, last + 1, SliceMode::ReadOnly, scope))
                .transpose()?;
            let empty_next = (data.height() == 0).then_some(data);
            next.follow(row.as_ref(), row.as_ref(), empty_next, scope)?;
            drop(row);
            Ok(())
        })?;
        Ok(next)
    }

    /// Rename data columns and aggregator overrides by `mapping`.
    #[doc(hidden)] pub fn renamed(&self, mapping: &HashMap<String, String>) -> Result<Self> {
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
            reservation: MemoryReservation::untracked(),
        })
    }

    /// Move the open period's bars and empty seed into `data`'s timezone using `rezone`.
    /// Returns `Ok(None)` if any label of `data` or any open bar falls off the target grid.
    #[doc(hidden)] pub fn rezoned(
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
                validate_open_bars_input(&moved, &self.spec)?;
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
            reservation: MemoryReservation::untracked(),
        }))
    }
}

fn restore_mismatch(why: &str) -> VolasError {
    VolasError::Value(format!(
        "restored period state does not match its frame: {why}"
    ))
}

pub(super) fn open_bar_timestamps(bars: &DataFrame) -> Result<(&[i64], &Tz)> {
    match bars.index().kind() {
        IndexKind::Datetime(ts, tz) if !ts.is_empty() => Ok((ts.as_slice(), tz)),
        IndexKind::Datetime(..) => Err(VolasError::Value(
            "an open period needs at least one bar".into(),
        )),
        _ => Err(VolasError::Value(
            "an open period needs a DatetimeIndex".into(),
        )),
    }
}

fn last_timestamp(bars: &DataFrame) -> Result<i64> {
    let (ts, _) = open_bar_timestamps(bars)?;
    Ok(ts[ts.len() - 1])
}

fn defer_non_memory<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error @ VolasError::Memory(_)) => Err(error),
        Err(_) => Ok(None),
    }
}

pub(super) fn datetime_index_slice(index: &Index) -> Option<(&Tz, &[i64])> {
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
            "cannot append a {bar_kind} bar to a {frame_kind} period-aggregated DataFrame"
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
