//! `Column` convenience gather, in-place compaction, and string gather capacity sizing.

use super::*;

impl Column {
    /// Gather the given positions into a new column (fancy indexing).
    #[doc(hidden)]
    pub fn take(&self, idx: &[usize]) -> Result<Column> {
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "column gather")?;
        let (spare_rows, spare_bytes) =
            if !idx.is_empty() && matches!(self.data, ColumnValues::Str(_)) {
                (1, 8)
            } else {
                (0, 0)
            };
        let out = self.gather_funded_with_spare(idx, None, spare_rows, spare_bytes, &mut res)?;
        drop(res);
        Ok(out)
    }

    /// Commit the allocation-free in-place half of compaction for a column where
    /// `can_compact_in_place` returned `true`.
    pub(crate) fn compact_in_place(&mut self, start: usize, end: usize) {
        match &mut self.data {
            ColumnValues::F64(v) => v.compact_in_place(start, end),
            ColumnValues::F32(v) => v.compact_in_place(start, end),
            _ => unreachable!("only float columns compact in place"), // LCOV_EXCL_LINE
        }
    }
}

pub(crate) fn str_gather_capacities(
    rows_len: usize,
    size: u128,
    spare: usize,
    bytes: usize,
) -> Result<(usize, u128)> {
    if spare == 0 && bytes == 0 {
        return Ok((rows_len, size));
    }
    let extra = bytes as u128;
    let capacity = if spare == 0 {
        size.saturating_add(extra)
    } else {
        size.saturating_mul(2).max(size.saturating_add(extra))
    };
    let capacity = if capacity == 0 || spare == 0 { capacity } else { capacity.max(8) };
    let row_capacity = rows_len
        .checked_add(spare)
        .and_then(|n| n.checked_add(usize::from(spare != 0)))
        .ok_or_else(|| crate::budget::capacity_overflow("string offsets"))?;
    Ok((row_capacity, capacity))
}
