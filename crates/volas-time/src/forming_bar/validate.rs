//! Unified schema/dtype/spec validation entries per `FormingBar` input kind.
//!
//! Every check that depends only on schema, dtype, index kind, or `AggSpec`
//! runs here before any empty-input short-circuit.

use volas_core::{DataFrame, InstantNs, MemoryBudget, Tz, VolasError};

use crate::agg::{check_display_dtype, AggSpec};
use crate::error::TimeError;
use crate::time_frame::{require_datetime, TimeFrame};

use super::{check_tz_awareness, FormingBar};

pub(super) fn check_labels(
    interval: TimeFrame,
    tz: &Tz,
    labels: &[i64],
) -> std::result::Result<Option<InstantNs>, TimeError> {
    let mut cursor = interval.period_cursor(tz);
    for &ns in labels {
        if cursor.period_start(ns)? != ns {
            let label = volas_core::datetime::format_ns_offset(ns, tz);
            return Err(TimeError::LabelOffGrid { interval, label });
        }
    }
    Ok(labels.last().copied().map(InstantNs))
}

/// Validate the fine bars of an open period.
/// Runs index-kind and `spec.check` before the non-empty check.
pub(super) fn validate_open_bars_input(bars: &DataFrame, spec: &AggSpec) -> std::result::Result<Tz, TimeError> {
    let (ts, tz) = require_datetime(bars.index(), true, "an open period needs a DatetimeIndex")?;
    spec.check(bars)?;
    if ts.is_empty() {
        return Err(VolasError::Value("an open period needs at least one bar".into()).into());
    }
    Ok(tz.clone())
}

/// Validate a zero-row raw seed before constructing or restoring a period.
/// Runs index-kind and `spec.check` before the zero-row height check.
pub(super) fn validate_empty_raw_seed_input(seed: &DataFrame, spec: &AggSpec) -> std::result::Result<(), TimeError> {
    require_datetime(seed.index(), true, "an empty raw seed needs a DatetimeIndex")?;
    spec.check(seed)?;
    if seed.height() != 0 {
        return Err(VolasError::Value(
            "an empty raw seed must have zero rows".into(),
        ).into());
    }
    Ok(())
}

/// Validate an already-aggregated grid frame (`seeded`, `reseeded`, `relabelled`).
/// Runs strict `DatetimeIndex` and `spec.check` before label iteration or empty handling.
pub(super) fn validate_seeded_grid_input<'a>(
    data: &'a DataFrame,
    spec: &AggSpec,
) -> std::result::Result<(&'a Tz, &'a [i64]), TimeError> {
    let (labels, tz) = require_datetime(
        data.index(), true, "period aggregation requires a DatetimeIndex",
    )?;
    spec.check(data)?;
    if !labels.is_empty() {
        for (name, col) in data.names().iter().zip(data.columns()) {
            check_display_dtype(spec.op_for(name), name, col.dtype(), col.dtype())?;
        }
    }
    Ok((tz, labels))
}

impl FormingBar {
    /// Validate an incoming fine batch before its publication boundary.
    /// Runs `DatetimeIndex`, tz-awareness, and schema/dtype/spec validation before
    /// any empty-batch short-circuit.
    pub(super) fn validate_fine_batch<'a>(
        &self,
        fine: &'a DataFrame,
        target_tz: &Tz,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(&'a [i64], &'a Tz), TimeError> {
        let (fine_ts, fine_tz) = require_datetime(
            fine.index(), false, "append to a period-aggregated DataFrame requires a DatetimeIndex",
        )?;
        check_tz_awareness(fine_tz, target_tz)?;
        if !fine.index().is_strict_datetime()
            && (fine_ts.contains(&volas_core::datetime::NAT)
                || fine_ts.windows(2).any(|pair| pair[0] > pair[1]))
        {
            return Err(VolasError::Value("fine bars must be in time order without NaT".into()).into());
        }
        match self.raw_bars_or_seed() {
            None if fine.height() == 0 => self.spec.check(fine)?,
            Some(schema_src) if fine.height() == 0 => {
                let mut scope = budget.scope();
                schema_src.plan_append_in_window(fine, 0, 0, &mut scope)?;
            }
            _ => {}
        }
        Ok((fine_ts, fine_tz))
    }

    /// Validate an incoming single-bar frame (`fold_bar`, `rollover`)
    /// before any row-bounds / empty-frame short-circuit.
    pub(super) fn validate_fine_bar(
        &self,
        bar: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), TimeError> {
        require_datetime(bar.index(), false, "an open period needs a DatetimeIndex")?;
        match self.raw_bars_or_seed() {
            None => self.spec.check(bar),
            Some(schema_src) => {
                let mut scope = budget.scope();
                if bar.height() == 0 {
                    schema_src.plan_append_in_window(bar, 0, 0, &mut scope)?;
                } else {
                    schema_src.admit_data_rows_in_budget(bar, &mut scope)?;
                }
                Ok(())
            }
        }
    }
}
