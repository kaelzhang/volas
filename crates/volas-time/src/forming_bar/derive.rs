//! Derivations and restoration of independently budgeted forming periods.

use std::collections::HashMap;

use volas_core::{
    datetime, DataFrame, IndexKind, MemoryBudget, Result, SliceMode, Tz, ValueConflict,
    VolasError,
};

use crate::agg::AggSpec;
use crate::time_frame::{period_key, require_datetime, TimeFrame};

use super::validate::{
    validate_empty_raw_seed_input, validate_open_bars_input, validate_seeded_grid_input,
};
use super::{
    FormingBar, FormingState, MemoryReservation, RestoredOpenMeta,
    RunningAggregate,
};

impl FormingBar {
    fn from_state(
        time_frame: TimeFrame,
        spec: AggSpec,
        state: FormingState,
        mut scope: volas_core::BudgetScope<'_>,
    ) -> Result<Self> {
        let resident = state.allocation_bytes(None, None, &mut scope)?;
        let mut reservation = MemoryReservation::default();
        reservation.publish_from_scope(
            scope, state.rows(), resident, resident, "forming bar", |_| Ok::<_, VolasError>(()),
        )?;
        Ok(Self { time_frame, spec, state, reservation })
    }

    /// Clone this forming bar and reserve its capacity-based retained bytes on `budget`.
    ///
    /// # Errors
    /// Returns an error if `budget` refuses the clone's retained bytes.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let rows = self.state.rows();
        let resident = self.state.allocation_bytes(None, None, budget)?;
        let mut reservation = MemoryReservation::try_reserve(budget, rows, resident, "forming bar")?;
        let state = budget.transient(|scope| self.state.try_stage(scope))?;
        reservation.shrink_to(state.allocation_bytes(None, None, budget)?);
        Ok(Self { time_frame: self.time_frame, spec: self.spec.clone(), state, reservation })
    }

    pub(super) fn stage_shared_state(&self, budget: &mut volas_core::BudgetScope<'_>) -> Result<Self> {
        Ok(Self {
            time_frame: self.time_frame,
            spec: self.spec.clone(),
            state: self.state.try_stage(budget)?,
            reservation: MemoryReservation::default(),
        })
    }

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
        let resident = DataFrame::allocated_union_bytes_in_budget([&bars], budget)?;
        let mut reservation = MemoryReservation::try_reserve(
            budget, bars.height(), resident, "forming bar",
        )?;
        let mut scope = budget.scope();
        let aggregate = RunningAggregate::new_in_budget(&bars, &spec, tf, &tz, None, None, &mut scope)?;
        let state = FormingState::Open {
            bars,
            key,
            aggregate: Some(aggregate),
        };
        let count = state.rows();
        let bytes = state.allocation_bytes(None, None, &mut scope)?;
        reservation.publish_from_scope(
            scope, count, bytes, bytes, "forming bar", |_| Ok::<_, VolasError>(()),
        )?;
        Ok(Self { time_frame: tf, spec, state, reservation })
    }

    /// Attach a state whose schema and grid were admitted by the Cumulator.
    pub(crate) fn from_admitted(
        time_frame: TimeFrame,
        spec: AggSpec,
        state: FormingState,
    ) -> Self {
        Self { time_frame, spec, state, reservation: MemoryReservation::default() }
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
        let tz = require_restored_zone(main_tz, "its frame has no DatetimeIndex")?;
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
        let zone = require_restored_zone(meta.open_tz, "open-period bars require a DatetimeIndex")?;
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
                    crate::agg::check_display_dtype(op, name, raw, display).is_ok()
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

    /// Attach materialized raw bars after the caller admits the restoration
    /// header and schema. For an open period, `last_ts` is the last display
    /// label. An empty raw schema has no display label.
    #[doc(hidden)]
    pub fn from_restored(
        tf: TimeFrame,
        spec: AggSpec,
        bars: DataFrame,
        last_ts: i64,
        reservation: Option<MemoryReservation>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        require_datetime(bars.index(), true, "restored period bars need a DatetimeIndex")?;
        let state = if bars.height() == 0 {
            validate_empty_raw_seed_input(&bars, &spec)?;
            FormingState::EmptySeed(bars)
        } else {
            let tz = validate_open_bars_input(&bars, &spec)?;
            let key = tf.period_start(last_ts, &tz)?;
            if last_ts != key || period_key(&bars, tf, &tz)? != key {
                return Err(restore_mismatch(
                    "open-period bars do not match the forming period of its data columns",
                ));
            }
            FormingState::Open { bars, key, aggregate: None }
        };
        let mut reservation = reservation.unwrap_or_default();
        let bytes = state.allocation_bytes(None, None, budget)?;
        reservation.try_resize(budget, state.rows(), bytes, "forming bar")?;
        Ok(Self { time_frame: tf, spec, state, reservation })
    }

    /// Seed the open period from the last row of a display frame on the grid.
    #[doc(hidden)]
    pub fn seeded(
        tf: TimeFrame,
        spec: AggSpec,
        data: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::seed_from_display(tf, spec, data, budget, |data, scope| super::clone_frame(data, scope, "frame columns"))
    }

    fn seed_from_display(
        tf: TimeFrame,
        spec: AggSpec,
        data: &DataFrame,
        budget: &mut MemoryBudget,
        empty_seed: impl FnOnce(&DataFrame, &mut volas_core::BudgetScope<'_>) -> Result<DataFrame>,
    ) -> Result<Self> {
        let (tz, labels) = validate_seeded_grid_input(data, &spec)?;
        let mut scope = budget.scope();
        let state = match Self::admit_labels(tf, tz, labels.iter().copied())? {
            None => FormingState::EmptySeed(empty_seed(data, &mut scope)?),
            Some(key) => {
                let end = data.height();
                let bars = data.slice_rows_in_budget(end - 1, end, SliceMode::LiveAppend, &mut scope)?;
                FormingState::Open { bars, key, aggregate: None }
            }
        };
        Self::from_state(tf, spec, state, scope)
    }

    /// Re-seed over derived data and keep compatible raw dtypes for an empty schema.
    #[doc(hidden)]
    pub fn reseeded(&self, data: &DataFrame, budget: &mut MemoryBudget) -> Result<Self> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        Self::seed_from_display(self.time_frame, spec, data, budget, |empty, _scope| {
            self.empty_seed_for(empty)
        })
    }

    /// Re-seed over derived data when its index is strictly chronological.
    #[doc(hidden)]
    pub fn relabelled(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Self>> {
        if data.index().is_strict_datetime() {
            self.reseeded(data, budget).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Project this forming bar onto `data` (a column projection of its frame's data
    /// columns), bringing the open period's bars in line within `budget`.
    #[doc(hidden)] pub fn projected(&self, data: &DataFrame, budget: &mut MemoryBudget) -> Result<Self> {
        let mut spec = self.spec.clone();
        spec.retain_columns(data);
        let mut scope = budget.scope();
        let state = (|scope: &mut volas_core::BudgetScope<'_>| -> Result<FormingState> {
            let row = data.height().checked_sub(1)
                .map(|last| data.slice_rows_in_budget(last, last + 1, SliceMode::ReadOnly, scope))
                .transpose()?;
            let empty = (data.height() == 0).then_some(data);
            match self.follow_state(row.as_ref(), row.as_ref(), empty, scope)? {
                Some(state) => Ok(state),
                None => self.state.try_stage(scope),
            }
        })(&mut scope)?;
        Self::from_state(self.time_frame, spec, state, scope)
    }

    /// Rename data columns and aggregator overrides by `mapping`.
    #[doc(hidden)]
    pub fn renamed(
        &self,
        mapping: &HashMap<String, String>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let (state, spec) = match &self.state {
            FormingState::Unseeded => (FormingState::Unseeded, self.spec.clone()),
            FormingState::EmptySeed(raw) => {
                let renamed = raw.rename_in_budget(mapping, &mut scope)?;
                let spec = self.spec.renamed(raw.names(), renamed.names());
                (FormingState::EmptySeed(renamed), spec)
            }
            FormingState::Open { bars, key, .. } => {
                let renamed = bars.rename_in_budget(mapping, &mut scope)?;
                let spec = self.spec.renamed(bars.names(), renamed.names());
                (FormingState::Open {
                    bars: renamed, key: *key, aggregate: None,
                }, spec)
            }
        };
        Self::from_state(self.time_frame, spec, state, scope)
    }

    /// Move the open period's bars and empty seed into `data`'s timezone using `rezone`
    /// within `budget`, reserving the resulting forming bar's retained bytes on `budget`.
    /// Returns `Ok(None)` if any label of `data` or any open bar falls off the target grid.
    #[doc(hidden)]
    pub fn rezoned(
        &self,
        data: &DataFrame,
        budget: &mut MemoryBudget,
        rezone: impl Fn(&DataFrame, &mut MemoryBudget) -> Result<DataFrame>,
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
        let mut scope = budget.scope();
        let state = (|scope: &mut volas_core::BudgetScope<'_>| -> Result<Option<FormingState>> {
            match &self.state {
                FormingState::Unseeded => Ok(Some(FormingState::Unseeded)),
                FormingState::EmptySeed(seed) => {
                    Ok(Some(FormingState::EmptySeed(rezone(seed, scope)?)))
                }
                FormingState::Open { bars, .. } => {
                    let Some(key) = labels.last().copied() else {
                        return Ok(None);
                    };
                    let moved = rezone(bars, scope)?;
                    let IndexKind::Datetime(ts, _) = moved.index().kind() else {
                        return Ok(None);
                    };
                    if !ts.iter().all(|&t| cursor.period_start(t).ok() == Some(key)) {
                        return Ok(None);
                    }
                    validate_open_bars_input(&moved, &self.spec)?;
                    Ok(Some(FormingState::Open {
                        bars: moved,
                        key,
                        aggregate: None,
                    }))
                }
            }
        })(&mut scope)?;
        let Some(state) = state else {
            return Ok(None);
        };
        Self::from_state(self.time_frame, self.spec.clone(), state, scope).map(Some)
    }
}

fn require_restored_zone<'a>(zone: Option<&'a Tz>, role: &'static str) -> Result<&'a Tz> {
    zone.ok_or_else(|| restore_mismatch(&format!("{role} (without NaT, in time order)")))
}

fn restore_mismatch(why: &str) -> VolasError {
    VolasError::Value(format!(
        "restored period state does not match its frame: {why}"
    ))
}


#[cfg(test)]
mod raw_part_validation {
    use super::*;
    use volas_core::{Column, Index};

    fn frame(labels: &[i64], col: Column) -> DataFrame {
        DataFrame::new(
            vec!["volume".to_owned()],
            vec![col],
            Some(Index::new(None, IndexKind::Datetime(labels.to_vec().into(), Tz::Utc)).unwrap()),
        ).unwrap()
    }

    #[test]
    fn raw_seeds_require_empty_datetime_schema_and_exclude_open_bars() {
        let tf = TimeFrame::Min5;
        let spec = AggSpec::ohlcv();
        let empty_text = frame(&[], Column::str(vec![]));
        let empty_range =
            DataFrame::new(vec!["volume".to_owned()], vec![Column::f64(vec![])], None).unwrap();
        let nonempty_range_text = DataFrame::new(
            vec!["volume".to_owned()], vec![Column::str(vec!["bad".to_owned()])], None,
        ).unwrap();
        let open = frame(&[0], Column::f64(vec![1.0]));
        let empty = frame(&[], Column::f64(vec![]));

        assert!(matches!(
            FormingBar::from_restored(tf, spec.clone(), empty_text, 0, None, &mut MemoryBudget::host_default()),
            Err(VolasError::DType(_)),
        ));
        assert!(matches!(
            FormingBar::from_restored(tf, spec.clone(), empty_range, 0, None, &mut MemoryBudget::host_default()),
            Err(VolasError::DType(_)),
        ));
        assert!(matches!(
            validate_empty_raw_seed_input(&open, &spec),
            Err(VolasError::Value(_)),
        ));
        assert!(
            validate_empty_raw_seed_input(&nonempty_range_text, &spec)
                .is_err(),
        );
        assert!(matches!(
            FormingBar::admit_restored_header(false, Some(&Tz::Utc), None, &empty, tf, &spec, true),
            Err(VolasError::Value(_)),
        ));
    }
}
