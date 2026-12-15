//! Logical footprints and physical backing capacity of frames.

use std::hash::Hash;

use super::{Column, DataFrame, Index, Result};
use crate::materialization::grow_hashmap_with_base;
use crate::{MemoryBudget, SeededHashMap};
use crate::column::capacity::{AllocationGrowth, ResidentAllocation};

/// Resident and peak buffer capacities for a prepared row mutation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowGrowthLayout {
    pub peak_bytes: u128,
    pub retained_bytes: u128,
}

// The inline array covers the usual narrow frame without any heap allocation.
// Wider frames use the same growth admission as other Core identity tables.
const INLINE_IDENTITIES: usize = 32;
const CENSUS_ROLE: &str = "frame storage identities";

type GrowthPart<K> = (K, u128, Option<u128>, u128);

fn accumulate<K: Copy + Eq + Hash>(
    parts: impl IntoIterator<Item = Result<GrowthPart<K>>>,
    budget: &MemoryBudget,
) -> Result<RowGrowthLayout> {
    let mut inline = [None; INLINE_IDENTITIES];
    let mut len = 0;
    let mut table: SeededHashMap<K, u8> = Default::default();
    let mut layout = RowGrowthLayout::default();
    for part in parts {
        let (id, current, replacement, temporary) = part?;
        layout.peak_bytes += temporary;
        layout.retained_bytes += replacement.unwrap_or(0);
        if current == 0 {
            continue;
        }
        let flags = if table.capacity() != 0 {
            if !table.contains_key(&id) && table.len() == table.capacity() {
                grow_hashmap_with_base(budget, 0, &mut table, usize::MAX, CENSUS_ROLE)?;
            }
            table.entry(id).or_default()
        } else if let Some(pos) = inline[..len]
            .iter()
            .position(|entry| entry.is_some_and(|(key, _)| key == id))
        {
            &mut inline[pos].as_mut().expect("occupied identity").1
        } else if len < INLINE_IDENTITIES {
            len += 1;
            &mut inline[len - 1].insert((id, 0)).1
        } else {
            grow_hashmap_with_base(budget, 0, &mut table, len + 1, CENSUS_ROLE)?;
            table.extend(inline.into_iter().flatten());
            table.entry(id).or_default()
        };

        let needed = if replacement.is_some() { 1 } else { 3 };
        if *flags & 1 == 0 {
            layout.peak_bytes += current;
        }
        if needed & !*flags & 2 != 0 {
            layout.retained_bytes += current;
        }
        *flags |= needed;
    }
    layout.peak_bytes = layout.peak_bytes.max(layout.retained_bytes);
    Ok(layout)
}

pub(crate) fn distinct_bytes<K: Copy + Eq + Hash>(
    parts: impl IntoIterator<Item = (K, u128)>,
    budget: &MemoryBudget,
) -> Result<u128> {
    let parts = parts.into_iter().map(|(id, bytes)| Ok((id, bytes, None, 0)));
    Ok(accumulate(parts, budget)?.retained_bytes)
}

fn parts(
    visit: impl FnOnce(&mut dyn FnMut(AllocationGrowth)) -> Result<()>,
) -> impl Iterator<Item = Result<(ResidentAllocation, u128, Option<u128>, u128)>> {
    let mut parts = [const { None }; 5];
    let mut count = 0;
    let result = visit(&mut |part| {
        parts[count] = Some(Ok((part.id, part.current, part.replacement, part.publication_bytes)));
        count += 1;
    });
    if let Err(err) = result {
        parts[count] = Some(Err(err));
    }
    parts.into_iter().flatten()
}

type ResidentParts = std::iter::Flatten<std::array::IntoIter<Option<(ResidentAllocation, u128)>, 4>>;

fn column_parts(column: &Column) -> ResidentParts {
    resident_parts(|visit| column.visit_resident_allocations(visit))
}

fn index_parts(index: &Index) -> ResidentParts {
    resident_parts(|visit| index.visit_resident_allocations(visit))
}

fn resident_parts(
    visit: impl FnOnce(&mut dyn FnMut(ResidentAllocation, u128)),
) -> ResidentParts {
    let mut parts = [None; 4];
    let mut count = 0;
    visit(&mut |id, bytes| {
        parts[count] = Some((id, bytes));
        count += 1;
    });
    parts.into_iter().flatten()
}

impl DataFrame {
    /// Distinct logical column footprints plus the logical index footprint.
    #[doc(hidden)]
    pub fn storage_bytes(&self) -> u128 {
        crate::column::capacity::distinct_column_bytes(&self.columns, Column::storage_bytes)
            .saturating_add(self.index.slice_bytes(0, self.index.len()))
    }

    /// Allocated capacity of the distinct backing column and index buffers.
    /// Includes spare buffer capacity. The frame's schema and fixed metadata
    /// are outside this measurement.
    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        Self::allocated_storage_bytes_in_budget(
            &self.columns, Some(&self.index), &mut MemoryBudget::host_default(),
        ).expect("frame storage census")
    }

    #[doc(hidden)]
    pub fn allocated_storage_bytes_in_budget<'a>(
        columns: impl IntoIterator<Item = &'a Column>,
        index: Option<&Index>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        let parts = columns.into_iter().flat_map(column_parts).chain(index.into_iter().flat_map(index_parts));
        distinct_bytes(parts, budget)
    }

    /// Retained storage after replacing one column's prepared validity.
    #[doc(hidden)]
    pub fn storage_with_validity_in_budget<'a>(
        &'a self, pos: usize, validity: &crate::Validity, other: impl IntoIterator<Item = &'a Column>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        crate::bounds::check_pos(pos, self.width(), "column position")?;
        let columns = self.columns.iter().enumerate().flat_map(|(at, column)| {
            if at == pos {
                resident_parts(|visit| column.visit_allocations_with_validity(validity, visit))
            } else {
                column_parts(column)
            }
        });
        let parts = columns.chain(other.into_iter().flat_map(column_parts)).chain(index_parts(&self.index));
        distinct_bytes(parts, budget)
    }

    /// Backing allocations coexisting across unpublished versions of one holder.
    #[doc(hidden)]
    pub fn allocated_union_bytes_in_budget<'a>(
        frames: impl IntoIterator<Item = &'a Self>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        let parts = frames.into_iter().flat_map(|frame| {
            frame.columns.iter().flat_map(column_parts).chain(index_parts(&frame.index))
        });
        distinct_bytes(parts, budget)
    }

    /// Capacity at preparation and after appending validated incoming rows.
    #[doc(hidden)]
    pub fn row_growth_layout_in_budget(
        &self,
        incoming: &Self,
        replaces_last: bool,
        budget: &mut MemoryBudget,
    ) -> Result<RowGrowthLayout> {
        let added = incoming.height.saturating_sub(usize::from(replaces_last));
        let replaces = replaces_last && incoming.height != 0 && self.height != 0;
        let len = self.height.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow("frame row growth"))?;
        crate::index::admit_rows(len)?;
        let leads = self.leads_with(incoming);
        let columns = self.columns.iter().enumerate().flat_map(|(pos, column)| {
            parts(move |visit| {
                if added == 0 && !replaces {
                    column.visit_resident_allocations(|id, bytes| visit(AllocationGrowth::new(id, bytes, None)));
                    Ok(())
                } else {
                    let source = Self::source_of(&self.names[pos], pos, incoming, leads)
                        .map(|index| &incoming.columns[index]);
                    column.visit_frame_growth(added, source, replaces, visit)
                }
            })
        });
        let index = parts(|visit| self.index.visit_frame_growth(
            incoming.index(), added, replaces, !super::admit_prepare::index_arc_is_exclusive(&self.index), visit,
        ));
        accumulate(columns.chain(index), budget)
    }
}
