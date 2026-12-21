//! Fine-row selection and checkpoint storage.

use std::borrow::Cow;

use volas_core::{DataFrame, MemoryBudget, Result, SliceMode};

pub(crate) fn single_row_slice<'a>(
    frame: &'a DataFrame,
    row: usize,
    budget: &mut MemoryBudget,
) -> Result<Cow<'a, DataFrame>> {
    volas_core::bounds::check_pos(row, frame.height(), "forming bar row")?;
    if frame.height() == 1 {
        Ok(Cow::Borrowed(frame))
    } else {
        Ok(Cow::Owned(frame.slice_rows_in_budget(row, row + 1, SliceMode::ReadOnly, budget)?))
    }
}

mod bound;
pub(crate) use bound::{CheckpointFold, CheckpointSeedLayout};
