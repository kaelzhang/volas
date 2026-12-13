//! Unified schema/dtype/spec validation entries per `FormingBar` input kind.
//!
//! Every check that depends only on schema, dtype, index kind, or `AggSpec`
//! runs here before any empty-input short-circuit.

use volas_core::{DataFrame, IndexKind, MemoryBudget, Result, Tz, VolasError};

use crate::agg::AggSpec;

use super::{check_tz_awareness, datetime_index_slice, open_bar_timestamps, FormingBar};

/// Validate open fine bars (`from_bars`, `from_cumulated`, `follow`, `refold`, `rezoned`).
/// Runs index-kind and `spec.check` before the non-empty check.
pub(super) fn validate_open_bars_input(bars: &DataFrame, spec: &AggSpec) -> Result<Tz> {
    if !matches!(bars.index().kind(), IndexKind::Datetime(..)) {
        return Err(VolasError::Value(
            "an open period needs a DatetimeIndex".into(),
        ));
    }
    spec.check(bars)?;
    let (_, tz) = open_bar_timestamps(bars)?;
    Ok(tz.clone())
}

/// Validate a zero-row raw seed (`from_cumulated` / `from_parts`).
/// Runs index-kind and `spec.check` before the zero-row height check.
pub(super) fn validate_empty_raw_seed_input(seed: &DataFrame, spec: &AggSpec) -> Result<()> {
    if datetime_index_slice(seed.index()).is_none() {
        return Err(VolasError::Value(
            "an empty raw seed needs a DatetimeIndex".into(),
        ));
    }
    spec.check(seed)?;
    if seed.height() != 0 {
        return Err(VolasError::Value(
            "an empty raw seed must have zero rows".into(),
        ));
    }
    Ok(())
}

/// Validate an already-aggregated grid frame (`seeded`, `reseeded`, `relabelled`).
/// Runs strict `DatetimeIndex` and `spec.check` before label iteration or empty handling.
pub(super) fn validate_seeded_grid_input<'a>(
    data: &'a DataFrame,
    spec: &AggSpec,
) -> Result<(&'a Tz, &'a [i64])> {
    let Some((tz, labels)) = datetime_index_slice(data.index()) else {
        return Err(VolasError::Value(
            "period aggregation requires a DatetimeIndex".into(),
        ));
    };
    spec.check(data)?;
    Ok((tz, labels))
}

impl FormingBar {
    /// Validate an incoming fine batch (`fold_batch`, `fold_batch_checked`, `fold_batch_into`).
    /// Runs `DatetimeIndex`, tz-awareness, and schema/dtype/spec validation before
    /// any empty-batch short-circuit.
    pub(super) fn validate_fine_batch<'a>(
        &self,
        fine: &'a DataFrame,
        target_tz: &Tz,
        budget: &mut MemoryBudget,
    ) -> Result<(&'a [i64], &'a Tz)> {
        let (fine_ts, fine_tz): (&[i64], &Tz) = match fine.index().kind() {
            IndexKind::Datetime(v, tz) => (v.as_slice(), tz),
            _ => {
                return Err(VolasError::Value(
                    "append to a period-aggregated DataFrame requires a DatetimeIndex".into(),
                ));
            }
        };
        check_tz_awareness(fine_tz, target_tz)?;
        match self.raw_bars_or_seed() {
            None => self.spec.check(fine)?,
            Some(schema_src) if fine.height() == 0 => {
                let mut check_scope = budget.scope();
                check_scope.mark_transient();
                let _ = schema_src.admit_data_rows_in_budget(fine, &mut check_scope)?;
            }
            Some(_) => {}
        }
        Ok((fine_ts, fine_tz))
    }

    /// Validate an incoming single-bar frame (`fold_bar`, `rollover`, `start_first_bar_inner`)
    /// before any row-bounds / empty-frame short-circuit.
    pub(super) fn validate_fine_bar(
        &self,
        bar: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        match self.raw_bars_or_seed() {
            None => {
                if !matches!(bar.index().kind(), IndexKind::Datetime(..)) {
                    return Err(VolasError::Value(
                        "an open period needs a DatetimeIndex".into(),
                    ));
                }
                self.spec.check(bar)
            }
            Some(schema_src) => {
                let mut check_scope = budget.scope();
                check_scope.mark_transient();
                let _ = schema_src.admit_data_rows_in_budget(bar, &mut check_scope)?;
                Ok(())
            }
        }
    }
}
