//! Immutable grouping proof: counts, nonempty groups and every position are
//! checked once, then shared by all columns of the same height.
use super::*;
use crate::{AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode, ValiditySpec};

type GroupResult<T> = std::result::Result<T, (usize, VolasError)>;

/// Checked row groups bound to a source height. Their immutable positions cannot
/// change between validation and publication or lie about the output count.
#[derive(Clone, Copy)]
pub struct RowGroups<'a> {
    source_len: usize,
    rows: Groups<'a>,
}

#[derive(Clone, Copy)]
enum Groups<'a> {
    Nested(&'a [Vec<usize>]),
    Flat(&'a [usize], &'a [usize]),
    Single(&'a [usize]),
}

impl<'a> RowGroups<'a> {
    /// Validate nonempty groups and all source positions.
    pub fn new(groups: &'a [Vec<usize>], source_len: usize) -> GroupResult<Self> {
        validate(groups.iter().map(Vec::as_slice), source_len)?;
        Ok(Self { source_len, rows: Groups::Nested(groups) })
    }

    /// Validate flat positions and group offsets, including both endpoints.
    /// Empty grouping is represented by empty positions and offsets `[0]`.
    pub fn from_offsets(positions: &'a [usize], offsets: &'a [usize], source_len: usize) -> GroupResult<Self> {
        if offsets.first() != Some(&0) || offsets.last() != Some(&positions.len()) {
            return Err(group_error(0));
        }
        for (i, w) in offsets.windows(2).enumerate() {
            if w[0] >= w[1] || w[1] > positions.len() { return Err(group_error(i)); }
        }
        validate(offsets.windows(2).map(|w| &positions[w[0]..w[1]]), source_len)?;
        Ok(Self { source_len, rows: Groups::Flat(positions, offsets) })
    }

    /// Validate a single group without allocating a list of groups.
    pub fn single(positions: &'a [usize], source_len: usize) -> GroupResult<Self> {
        validate(std::iter::once(positions), source_len)?;
        Ok(Self { source_len, rows: Groups::Single(positions) })
    }

    /// Retain an admitted prefix without scanning its positions again.
    pub fn prefix(&self, count: usize) -> Self {
        let rows = match self.rows {
            Groups::Nested(rows) => Groups::Nested(&rows[..count.min(rows.len())]),
            Groups::Flat(rows, offsets) => {
                let count = count.min(offsets.len() - 1);
                Groups::Flat(&rows[..offsets[count]], &offsets[..=count])
            }
            Groups::Single(_) if count == 0 => Groups::Nested(&[]),
            Groups::Single(rows) => Groups::Single(rows),
        };
        Self { source_len: self.source_len, rows }
    }

    fn len(self) -> usize {
        match self.rows {
            Groups::Nested(rows) => rows.len(),
            Groups::Flat(_, offsets) => offsets.len() - 1,
            Groups::Single(_) => 1,
        }
    }

    /// Reduce into a fresh column, with first-append headroom for strings.
    pub fn reduce(&self, source: &Column, op: CombineOp) -> GroupResult<Column> {
        self.reduce_inner(source, op, 0, 0, true)
    }

    /// Reduce with capacity for subsequent rows and UTF-8 payload bytes.
    pub fn reduce_with_spare(&self, source: &Column, op: CombineOp, spare_rows: usize, spare_bytes: usize) -> GroupResult<Column> {
        self.reduce_inner(source, op, spare_rows, spare_bytes, false)
    }

    fn reduce_inner(&self, source: &Column, op: CombineOp, spare: usize, bytes: usize, headroom: bool) -> GroupResult<Column> {
        let mut mat = MaterializationPlan::new("column values", self.len());
        let fold = self.plan_fold_inner(&mut mat, source, op, spare, bytes, headroom)?;
        let mut admitted = mat.admit(&mut MemoryBudget::host_default()).map_err(|error| (0, error))?;
        let reduced = fold.execute(&mut admitted)?;
        admitted.finish();
        Ok(reduced)
    }

    /// Bind one column's reduction and capacity to its slot in a shared plan.
    pub fn plan_fold<'c>(
        &self, mat: &mut MaterializationPlan, source: &'c Column, op: CombineOp, spare: usize, bytes: usize,
    ) -> GroupResult<FoldPlan<'a, 'c>> {
        self.plan_fold_inner(mat, source, op, spare, bytes, false)
    }

    fn plan_fold_inner<'c>(
        &self, mat: &mut MaterializationPlan, source: &'c Column, op: CombineOp, spare: usize, bytes: usize, headroom: bool,
    ) -> GroupResult<FoldPlan<'a, 'c>> {
        if source.len() != self.source_len { return Err(group_error(0)); }
        let dtype = source.dtype();
        if !op.supports(dtype) { return Err((0, op.unsupported(dtype))); }
        let count = self.len();
        let capacity = match &source.data {
            ColumnData::Str(buffer, valid) => {
                let (payload, missing) = match self.rows {
                    Groups::Nested(rows) => string_payload(buffer, valid, op, rows.iter().map(Vec::as_slice)),
                    Groups::Flat(rows, offsets) => string_payload(buffer, valid, op, offsets.windows(2).map(|w| &rows[w[0]..w[1]])),
                    Groups::Single(rows) => string_payload(buffer, valid, op, std::iter::once(rows)),
                };
                let (rows, bytes) = if headroom && count != 0 {
                    (count + 1, payload.saturating_add(8))
                } else {
                    super::gather::str_gather_capacities(count, payload, spare, bytes).map_err(|error| (0, error))?
                };
                FoldStorage {
                    rows: count, spare_rows: rows - count, payload_bytes: payload, spare_bytes: bytes - payload,
                    validity: bitmap(count, missing),
                }
            }
            _ => {
                count.checked_add(spare).ok_or_else(|| (0, crate::materialization::reservation_error(count, "column values")))?;
                let rows = match dtype {
                    DType::Bool => super::fold::reserved_capacity::<bool>(count, spare),
                    _ => super::fold::reserved_capacity::<u64>(count, spare),
                };
                let masked = matches!(dtype, DType::I64 | DType::I32 | DType::Bool) && source.has_missing();
                FoldStorage { rows, validity: bitmap(count, masked), ..FoldStorage::empty() }
            }
        };
        let slot = mat.push(capacity.buffer_kind(dtype), SharingMode::Owned, Lifetime::Persistent);
        Ok(FoldPlan { groups: *self, source, op, capacity, slot })
    }
}

pub(super) struct FoldStorage {
    pub rows: usize,
    pub spare_rows: usize,
    pub payload_bytes: u128,
    pub spare_bytes: u128,
    pub validity: ValiditySpec,
}

impl FoldStorage {
    fn empty() -> Self {
        Self { rows: 0, spare_rows: 0, payload_bytes: 0, spare_bytes: 0, validity: ValiditySpec::None }
    }

    fn buffer_kind(&self, dtype: DType) -> BufferKind {
        let Self { rows, spare_rows, payload_bytes, spare_bytes, validity } = *self;
        if dtype == DType::Utf8 {
            BufferKind::StrColumn { rows, spare_rows, payload_bytes, spare_bytes, validity }
        } else {
            BufferKind::FixedColumn { dtype, rows, spare: 0, validity }
        }
    }
}

/// The immutable input, operation and output capacity of one grouped fold.
pub struct FoldPlan<'g, 'c> {
    groups: RowGroups<'g>,
    source: &'c Column,
    op: CombineOp,
    capacity: FoldStorage,
    slot: PlanSlot,
}

impl FoldPlan<'_, '_> {
    /// Execute the operation and allocate from the slot registered by its plan.
    pub fn execute(self, admitted: &mut AdmittedPlan) -> GroupResult<Column> {
        let Self { groups, source, op, capacity, slot } = self;
        match groups.rows {
            Groups::Nested(rows) => source.reduce_groups_admitted(op, rows.iter().map(Vec::as_slice), capacity, admitted, slot),
            Groups::Flat(rows, offsets) => source.reduce_groups_admitted(op, offsets.windows(2).map(|w| &rows[w[0]..w[1]]), capacity, admitted, slot),
            Groups::Single(rows) => source.reduce_groups_admitted(op, std::iter::once(rows), capacity, admitted, slot),
        }
    }
}

fn bitmap(rows: usize, needed: bool) -> ValiditySpec {
    if needed { ValiditySpec::Bitmap { rows } } else { ValiditySpec::None }
}

fn string_payload<'a>(
    buffer: &crate::StrBuffer, valid: &Validity, op: CombineOp, groups: impl Iterator<Item = &'a [usize]>,
) -> (u128, bool) {
    let mut bytes = 0u128;
    let mut missing = false;
    for rows in groups {
        match super::fold::string_endpoint(buffer, valid, op, rows) {
            Some(text) => bytes = bytes.saturating_add(text.len() as u128),
            None => missing = true,
        }
    }
    (bytes, missing)
}

fn validate<'a>(groups: impl Iterator<Item = &'a [usize]>, source_len: usize) -> GroupResult<()> {
    for (i, rows) in groups.enumerate() {
        if rows.is_empty() || rows.iter().any(|&row| row >= source_len) { return Err(group_error(i)); }
    }
    Ok(())
}

#[cold]
fn group_error(i: usize) -> (usize, VolasError) {
    (i, VolasError::Shape("invalid aggregation group or source height".into()))
}
