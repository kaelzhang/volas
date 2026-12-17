use volas_core::column::join::ColumnSegment;
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};

use crate::agg::check_display_dtype;
use crate::time_frame::period_key;

use super::{
    defer_non_memory, last_timestamp, validate_open_bars_input, FormingBar, FormingEdit, FormingState,
};

impl FormingBar {
    /// Bring the raw period into line with a display write.
    #[doc(hidden)]
    pub fn follow(
        &mut self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut scope = budget.scope();
        self.prepare(FormingEdit::Follow { before, after, empty_next }, |_, _| Ok(()), &mut scope)?
            .land();
        scope.commit();
        Ok(())
    }

    pub(super) fn follow_state(
        &self,
        before: Option<&DataFrame>,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<Option<FormingState>> {
        let next_empty_seed = if let Some(frame) = empty_next {
            if frame.height() != 0 {
                return Err(VolasError::Shape("an empty period seed requires an empty display".into()));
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
            return Err(VolasError::Shape("a forming display edit requires one row".into()));
        }
        let FormingState::Open {
            bars: held,
            key: open_key,
            ..
        } = &self.state
        else {
            let tz = validate_open_bars_input(after, &self.spec)?;
            let key = period_key(after, self.time_frame, &tz)?;
            if last_timestamp(after)? != key {
                return Err(VolasError::Value("forming display row must be on the time-frame grid".into()));
            }
            let mut scope = budget.scope();
            let cloned = after.try_clone_in_budget(&mut scope)?;
            scope.commit();
            return Ok(Some(FormingState::Open {
                bars: cloned,
                key,
                aggregate: None,
            }));
        };
        let open_key = *open_key;
        let (_, after_tz) = crate::time_frame::require_datetime(
            after.index(), true, "forming display row requires a DatetimeIndex",
        )?;
        if *after_tz != held.index().tz() || last_timestamp(after)? != open_key {
            return Err(VolasError::Value("forming display row must match the open period".into()));
        }
        let n = held.height();
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            check_display_dtype(op, name, dtype, dtype)?;
        }
        let mut scope = budget.scope();
        let workspace = scope.workspace("open period columns");
        let mut columns = workspace.vec(after.width())?;
        for (name, cell) in after.names().iter().zip(after.columns()) {
            let dtype = cell.dtype();
            let op = self.spec.op_for(name);
            let next = match held.column(name) {
                Ok(bars)
                    if op.supports(bars.dtype())
                        && op.result_dtype(bars.dtype()) == dtype
                        && (bars.dtype() != dtype || op == volas_core::CombineOp::Count) =>
                {
                    let was = before.column(name)?;
                    if was.equals_exact(cell) {
                        bars.admit_storage_in(&mut scope)?;
                        bars.clone()
                    } else if n == 1 && op != volas_core::CombineOp::Count {
                        cell.admit_storage_in(&mut scope)?;
                        cell.clone()
                    } else {
                        return Err(forming_row_overwrite_error(name, n));
                    }
                }
                Ok(bars) => {
                    let kept = if let Some(cast_bars) =
                        defer_non_memory(bars.convert_lossless(dtype, &mut scope))?
                    {
                        let was = before.column(name)?;
                        defer_non_memory(was.convert_lossless(dtype, &mut scope))?
                            .filter(|was| was.equals_exact(cell))
                            .map(|_| cast_bars)
                    } else {
                        None
                    };
                    match kept {
                        Some(cast_bars) => cast_bars,
                        None if n == 1 => {
                            cell.admit_storage_in(&mut scope)?;
                            cell.clone()
                        }
                        None => return Err(forming_row_overwrite_error(name, n)),
                    }
                }
                Err(_) => {
                    let segs = [ColumnSegment::Slice(cell, 0..0), ColumnSegment::Missing(n)];
                    Column::join_segments_in(&segs, &mut scope)?
                }
            };
            columns.try_push(next, &workspace)?;
        }
        let (columns, directory) = columns.into_parts();
        let bars = after.same_schema(columns, held.index().clone())?;
        drop(directory);
        bars.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(Some(FormingState::Open {
            bars,
            key: open_key,
            aggregate: None,
        }))
    }

    pub(super) fn empty_seed_for(&self, frame: &DataFrame, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let held = self.raw_bars_or_seed();
        let mut scope = budget.scope();
        let workspace = scope.workspace("empty period columns");
        let mut columns = workspace.vec(frame.width())?;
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
                Column::na_of(dtype, 0)?
            };
            columns.try_push(column, &workspace)?;
        }
        let (columns, directory) = columns.into_parts();
        let seed = frame.same_schema(columns, frame.index().clone())?;
        drop(directory);
        seed.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(seed)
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
