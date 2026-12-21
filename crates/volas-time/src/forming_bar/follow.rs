use std::mem::size_of;

use volas_core::budget::{try_alloc_exact_vec, BudgetArg, MemoryBudget};
use volas_core::{Column, CombineOp, DataFrame, Result, VolasError};

use crate::agg::check_display_dtype;
use crate::error::TimeError;
use crate::time_frame::period_key;

use super::{
    defer_non_memory, last_timestamp, validate_open_bars_input, FormingBar, FormingEdit,
    FormingState,
};

impl FormingBar {
    /// Bring the raw period into line with a display write.
    #[doc(hidden)]
    pub fn follow(
        &mut self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), TimeError> {
        let budget = budget.ar7_budget();
        self.prepare_funded(
            FormingEdit::Follow {
                before,
                after,
                empty_next,
            },
            |_, _| Ok(()),
            &budget,
        )?
        .land();
        Ok(())
    }

    pub(super) fn follow_state(
        &self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &MemoryBudget,
    ) -> std::result::Result<Option<FormingState>, TimeError> {
        let next_empty_seed = if let Some(frame) = empty_next {
            if frame.height() != 0 {
                return Err(
                    VolasError::Shape("an empty period seed requires an empty display".into())
                        .into(),
                );
            }
            let seed = self.empty_seed_for(frame, budget)?;
            super::validate::validate_empty_raw_seed_input(&seed, &self.spec)?;
            Some(seed)
        } else {
            None
        };
        let (Some(before), Some(after)) = (before, after) else {
            let next_state = if let Some(seed) = next_empty_seed {
                Some(FormingState::EmptySeed(seed))
            } else if !matches!(self.state, FormingState::EmptySeed(_)) {
                Some(FormingState::Unseeded)
            } else {
                None
            };
            return Ok(next_state);
        };
        if before.height() != 1 || after.height() != 1 {
            return Err(VolasError::Shape("a forming display edit requires one row".into()).into());
        }
        let FormingState::Open {
            bars: held,
            key: open_key,
            ..
        } = &self.state
        else {
            let tz = validate_open_bars_input(after, &self.spec)?;
            let key = period_key(after, self.time_frame, &tz)?;
            if last_timestamp(after)? != key.0 {
                return Err(VolasError::Value(
                    "forming display row must be on the time-frame grid".into(),
                )
                .into());
            }
            let cloned = after.try_clone_funded(budget)?;
            return Ok(Some(FormingState::open(cloned, key, None)));
        };
        let open_key = *open_key;
        let (_, after_tz) = crate::time_frame::require_datetime(
            after.index(),
            true,
            "forming display row requires a DatetimeIndex",
        )?;
        if *after_tz != held.index().tz() || last_timestamp(after)? != open_key.0 {
            return Err(VolasError::Value(
                "forming display row must match the open period".into(),
            )
            .into());
        }
        let n = held.height();
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            check_display_dtype(op, name, dtype, dtype)?;
        }
        let mut res = budget.try_reserve(0, "open period columns")?;
        let mut columns =
            try_alloc_exact_vec::<Column>(after.width(), &mut res, "open period columns")?;
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            let next = match held.column(name) {
                Ok(bars)
                    if op.supports(bars.dtype())
                        && op.result_dtype(bars.dtype()) == dtype
                        && (bars.dtype() != dtype || op == CombineOp::Count) =>
                {
                    let was = before.column(name)?;
                    if was.equals_exact(cell) {
                        bars.clone()
                    } else if n == 1 && op != CombineOp::Count {
                        cell.clone()
                    } else {
                        return Err(forming_row_overwrite_error(name, n).into());
                    }
                }
                Ok(bars) => {
                    let kept = if let Some(cast_bars) =
                        defer_non_memory(bars.convert_lossless_funded(dtype, budget))?
                    {
                        let was = before.column(name)?;
                        defer_non_memory(was.convert_lossless_funded(dtype, budget))?
                            .filter(|was| was.equals_exact(cell))
                            .map(|_| cast_bars)
                    } else {
                        None
                    };
                    match kept {
                        Some(cast_bars) => cast_bars,
                        None if n == 1 => cell.clone(),
                        None => return Err(forming_row_overwrite_error(name, n).into()),
                    }
                }
                Err(_) => Column::na_of_funded(dtype, n, &mut res)?,
            };
            columns.push(next);
        }
        let col_bytes = (columns.capacity() as u128)
            .saturating_mul(size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = res
            .carve_retained(col_bytes, "open period columns")?
            .into_hold()?;
        drop(res);
        let bars = after.same_schema_funded(columns, cols_hold, held.index().clone(), budget)?;
        Ok(Some(FormingState::open(bars, open_key, None)))
    }

    pub(super) fn empty_seed_for(
        &self,
        frame: &DataFrame,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let held = self.raw_bars_or_seed();
        let mut res = budget.try_reserve(0, "empty period columns")?;
        let mut columns =
            try_alloc_exact_vec::<Column>(frame.width(), &mut res, "empty period columns")?;
        for (name, display) in frame.names().iter().zip(frame.columns()) {
            let op = self.spec.op_for(name);
            let dtype = held
                .and_then(|h| h.column(name).ok())
                .map(Column::dtype)
                .filter(|&dtype| op.supports(dtype) && op.result_dtype(dtype) == display.dtype())
                .unwrap_or(display.dtype());
            check_display_dtype(op, name, dtype, display.dtype())?;
            let column = if dtype == display.dtype() {
                display.clone()
            } else {
                crate::agg::empty_column(dtype, &mut res)?
            };
            columns.push(column);
        }
        let col_bytes = (columns.capacity() as u128)
            .saturating_mul(size_of::<Column>() as u128)
            .min(u64::MAX as u128) as u64;
        let cols_hold = res
            .carve_retained(col_bytes, "empty period columns")?
            .into_hold()?;
        drop(res);
        frame.same_schema_funded(columns, cols_hold, frame.index().clone(), budget)
    }
}

fn forming_row_overwrite_error(name: &str, n: usize) -> VolasError {
    VolasError::Value(format!(
        "cannot overwrite column {name:?} of the forming row: it is the cumulation \
         of the {n} fine bars folded into the open period, so no single value \
         replaces it exactly. Write to closed rows, or re-send the latest fine bar \
         with corrected values."
    ))
}
