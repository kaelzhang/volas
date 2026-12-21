//! Fine-row selection and checkpoint storage.

use std::borrow::Cow;

use volas_core::budget::MemoryBudget;
use volas_core::{DataFrame, Result, SliceMode};

use crate::fold_plan::{slice_rows_admitted_funded, ROLE};

pub(crate) fn single_row_slice<'a>(
    frame: &'a DataFrame,
    row: usize,
    budget: &MemoryBudget,
) -> Result<Cow<'a, DataFrame>> {
    volas_core::bounds::check_pos(row, frame.height(), "forming bar row")?;
    if frame.height() == 1 {
        Ok(Cow::Borrowed(frame))
    } else {
        Ok(Cow::Owned(slice_rows_admitted_funded(
            frame,
            row,
            row + 1,
            SliceMode::ReadOnly,
            budget,
            ROLE,
        )?))
    }
}

mod bound;
pub(crate) use bound::{checkpoint_seed_bytes, CheckpointFold};
