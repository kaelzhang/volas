//! Logical footprints and physical backing capacity of frames.

use super::{Column, DataFrame, Index, Result};
use crate::column::capacity::{AllocationGrowth, ResidentAllocation};

/// Resident and peak buffer capacities for a prepared row mutation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowGrowthLayout {
    pub peak_bytes: u128,
    pub retained_bytes: u128,
}

/// Keep identity records on the stack in chunks. Complete chunks are sorted
/// so a wide frame can find earlier owners without rescanning their columns.
struct Seen<'a, K> {
    previous: Option<&'a Self>,
    entries: [Option<(K, u8)>; 64],
    len: usize,
}

impl<K: Copy + Ord> Seen<'_, K> {
    fn flags(&self, key: K) -> u8 {
        let mut flags = self.entries[..self.len].iter().flatten()
            .filter(|(stored, _)| *stored == key)
            .fold(0, |flags, (_, stored)| flags | *stored);
        let mut section = self.previous;
        while let Some(seen) = section {
            if let Ok(index) = seen.entries.binary_search_by_key(&Some(key), |entry| entry.map(|(id, _)| id)) {
                flags |= seen.entries[index].expect("complete identity block").1;
            }
            section = seen.previous;
        }
        flags
    }
}

fn accumulate<K: Copy + Ord>(
    previous: Option<&Seen<'_, K>>,
    parts: &mut impl Iterator<Item = Result<(K, u128, Option<u128>, u128)>>,
    layout: &mut RowGrowthLayout,
) -> Result<()> {
    let mut seen = Seen { previous, entries: [None; 64], len: 0 };
    for part in parts.by_ref() {
        let (id, current, replacement, temporary) = part?;
        layout.peak_bytes += temporary;
        layout.retained_bytes += replacement.unwrap_or(0);
        if current == 0 {
            continue;
        }
        let needed = if replacement.is_some() { 1 } else { 3 };
        let flags = seen.flags(id);
        if needed & !flags == 0 {
            continue;
        }
        if flags & 1 == 0 {
            layout.peak_bytes += current;
        }
        if needed & !flags & 2 != 0 {
            layout.retained_bytes += current;
        }
        // Merge the two phases into the same entry before sorting. That makes
        // a single match sufficient in each complete chunk.
        if let Some(existing) = seen.entries[..seen.len].iter_mut().flatten().find(|(key, _)| *key == id) {
            existing.1 |= needed;
            continue;
        }
        seen.entries[seen.len] = Some((id, needed));
        seen.len += 1;
        if seen.len == seen.entries.len() {
            seen.entries.sort_unstable_by_key(|entry| entry.map(|(key, _)| key));
            return accumulate(Some(&seen), parts, layout);
        }
    }
    Ok(())
}

pub(crate) fn distinct_bytes<K: Copy + Ord>(parts: impl IntoIterator<Item = (K, u128)>) -> u128 {
    let mut layout = RowGrowthLayout::default();
    accumulate(None, &mut parts.into_iter().map(|(id, bytes)| Ok((id, bytes, None, 0))), &mut layout)
        .expect("resident capacity measurement is infallible");
    layout.retained_bytes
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
        Self::allocated_storage_bytes(&self.columns, Some(&self.index))
    }

    #[doc(hidden)]
    pub fn allocated_storage_bytes<'a>(
        columns: impl IntoIterator<Item = &'a Column>,
        index: Option<&Index>,
    ) -> u128 {
        distinct_bytes(columns.into_iter().flat_map(column_parts).chain(index.into_iter().flat_map(index_parts)))
    }

    /// Backing allocations coexisting across unpublished versions of one holder.
    #[doc(hidden)]
    pub fn allocated_union_bytes<'a>(frames: impl IntoIterator<Item = &'a Self>) -> u128 {
        distinct_bytes(frames.into_iter().flat_map(|frame| {
            frame.columns.iter().flat_map(column_parts).chain(index_parts(&frame.index))
        }))
    }

    /// Capacity at preparation and after appending validated incoming rows.
    #[doc(hidden)]
    pub fn row_growth_layout(&self, incoming: &Self, replaces_last: bool) -> Result<RowGrowthLayout> {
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
            incoming.index(), added, replaces, std::sync::Arc::strong_count(&self.index) > 1, visit,
        ));
        let mut layout = RowGrowthLayout::default();
        accumulate(None, &mut columns.chain(index), &mut layout)?;
        layout.peak_bytes = layout.peak_bytes.max(layout.retained_bytes);
        Ok(layout)
    }
}
