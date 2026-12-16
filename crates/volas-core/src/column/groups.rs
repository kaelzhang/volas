//! Immutable grouping proof: counts, nonempty groups and every position are
//! checked once, then shared by all columns of the same height.
use super::*;
use crate::{AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, NanPolicy, PlanSlot, ReductionOptions, SharingMode, ValiditySpec};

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
    ///
    /// # Errors
    ///
    /// Returns `(group_index, error)` if any group is empty or any position is `>= source_len`.
    pub fn new(groups: &'a [Vec<usize>], source_len: usize) -> GroupResult<Self> {
        validate(groups.iter().map(Vec::as_slice), source_len)?;
        Ok(Self { source_len, rows: Groups::Nested(groups) })
    }

    /// Validate flat positions and group offsets, including both endpoints.
    /// Empty grouping is represented by empty positions and offsets `[0]`.
    ///
    /// # Errors
    ///
    /// Returns `(group_index, error)` if `offsets` are invalid/non-monotonic, any group is
    /// empty, or any position is `>= source_len`.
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
    #[doc(hidden)]
    pub fn single(positions: &'a [usize], source_len: usize) -> GroupResult<Self> {
        validate(std::iter::once(positions), source_len)?;
        Ok(Self { source_len, rows: Groups::Single(positions) })
    }

    /// Retain an admitted prefix without scanning its positions again.
    #[doc(hidden)]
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

    /// Whether the only group selects the only source row exactly once.
    #[doc(hidden)]
    pub fn covers_singleton(self) -> bool {
        self.source_len == 1 && self.len() == 1 && self.selections().next() == Some(&[0][..])
    }

    /// Reduce into a fresh column, with first-append headroom for strings.
    ///
    /// # Errors
    ///
    /// Returns `(group_index, error)` if `source.len()` mismatches, `op` is unsupported for
    /// `source`'s dtype, reduction overflows, or allocation fails.
    pub fn reduce(&self, source: &Column, op: CombineOp) -> GroupResult<Column> {
        self.reduce_inner(source, op, 0, 0, true)
    }

    /// Reduce with capacity for subsequent rows and UTF-8 payload bytes.
    ///
    /// # Errors
    ///
    /// Returns `(group_index, error)` if `source.len()` mismatches, `op` is unsupported for
    /// `source`'s dtype, reduction overflows, or allocation fails.
    pub fn reduce_with_spare(&self, source: &Column, op: CombineOp, spare_rows: usize, spare_bytes: usize) -> GroupResult<Column> {
        self.reduce_inner(source, op, spare_rows, spare_bytes, false)
    }

    fn reduce_inner(&self, source: &Column, op: CombineOp, spare: usize, bytes: usize, headroom: bool) -> GroupResult<Column> {
        let count = self.len();
        let capacity = FoldCapacity { spare, bytes, headroom };
        let role = "column values";
        let mut budget = MemoryBudget::host_default();
        if source.len() == self.source_len && op.supports(source.dtype()) && op.result_dtype(source.dtype()) == DType::Utf8 {
            let lower = capacity.text_storage(count, 0, false).map_err(|error| (0, error))?;
            let kind = lower.buffer_kind(DType::Utf8);
            kind.check_layout(role).map_err(|error| (0, error))?;
            budget.check_transient(count, kind.bytes(), role).map_err(|error| (0, error))?;
        }
        let mut mat = MaterializationPlan::new(role, count);
        let fold = self.plan_fold_inner(&mut mat, source, op, ReductionOptions::default(), capacity)?;
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope).map_err(|error| (0, error))?;
        let reduced = fold.execute(&mut admitted)?;
        admitted.finish();
        scope.commit();
        Ok(reduced)
    }

    /// Bind one column's reduction and capacity to its slot in a shared plan.
    #[doc(hidden)]
    pub fn plan_fold<'c>(
        &self,
        mat: &mut MaterializationPlan,
        source: &'c Column,
        op: CombineOp,
        options: ReductionOptions,
        spare: usize,
        bytes: usize,
    ) -> GroupResult<FoldPlan<'a, 'c>> {
        self.plan_fold_inner(mat, source, op, options, FoldCapacity { spare, bytes, headroom: false })
    }

    fn selections(self) -> impl ExactSizeIterator<Item = &'a [usize]> {
        (0..self.len()).map(move |i| match self.rows {
            Groups::Nested(rows) => rows[i].as_slice(),
            Groups::Flat(rows, offsets) => &rows[offsets[i]..offsets[i + 1]],
            Groups::Single(rows) => rows,
        })
    }

    fn plan_fold_inner<'c>(
        &self,
        mat: &mut MaterializationPlan,
        source: &'c Column,
        op: CombineOp,
        options: ReductionOptions,
        capacity: FoldCapacity,
    ) -> GroupResult<FoldPlan<'a, 'c>> {
        let spare = capacity.spare;
        if source.len() != self.source_len { return Err(group_error(0)); }
        let dtype = source.dtype();
        if !op.supports(dtype) { return Err((0, op.unsupported(dtype))); }

        let count = self.len();
        let output = op.result_dtype(dtype);
        let capacity = if output == DType::Utf8 {
            let mut payload = 0u128;
            let mut missing = false;
            for rows in self.selections() {
                match source.string_endpoint_bytes(op, rows.iter().copied(), options) {
                    Some(bytes) => payload += bytes as u128,
                    None => missing = true,
                }
            }
            capacity.text_storage(count, payload, missing).map_err(|error| (0, error))?
        } else {
            let missing = count != 0 && op != CombineOp::Count && (source.has_missing()
                || (dtype.is_float() && options.nan_policy == NanPolicy::Omit)
                || (options.min_count > 1 && self.selections().any(|rows| rows.len() < options.min_count)));
            let validity = bitmap(count, missing);
            count.checked_add(spare)
                .ok_or_else(|| (0, crate::materialization::capacity_overflow("column values")))?;
            let rows = if output == DType::Bool {
                super::fold::reserved_capacity::<bool>(count, spare)
            } else {
                super::fold::reserved_capacity::<u64>(count, spare)
            };
            FoldStorage { rows, validity, ..FoldStorage::empty() }
        };
        let slot = mat.push(capacity.buffer_kind(output), SharingMode::Owned, Lifetime::Persistent);
        let workspace = op.numeric_reduction().filter(|_| count != 0 && dtype.is_numeric()).map(|operation| {
            let bytes = crate::NumericFold::workspace_bytes(dtype, operation);
            let slot = mat.push(BufferKind::Overhead { bytes: bytes as u128 }, SharingMode::Owned, Lifetime::Transient { stage: 0 });
            (slot, bytes)
        });
        Ok(FoldPlan { groups: *self, source, op, options, capacity, slot, workspace })
    }
}

struct FoldCapacity {
    spare: usize,
    bytes: usize,
    headroom: bool,
}

impl FoldCapacity {
    fn text_storage(&self, count: usize, payload: u128, missing: bool) -> Result<FoldStorage> {
        let (rows, bytes) = if self.headroom && count != 0 {
            (count + 1, payload.saturating_add(8))
        } else {
            super::gather::str_gather_capacities(count, payload, self.spare, self.bytes)?
        };
        Ok(FoldStorage {
            rows: count,
            spare_rows: rows - count,
            payload_bytes: payload,
            spare_bytes: bytes - payload,
            validity: bitmap(count, missing),
        })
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
    options: ReductionOptions,
    capacity: FoldStorage,
    slot: PlanSlot,
    workspace: Option<(PlanSlot, usize)>,
}

impl FoldPlan<'_, '_> {
    /// Execute the operation and allocate from the slot registered by its plan.
    pub fn execute(self, admitted: &mut AdmittedPlan) -> GroupResult<Column> {
        let Self { groups, source, op, options, capacity, slot, workspace } = self;
        // Numeric folds over these operations have fixed-size state. Their
        // scratch budget is derived from the caller's admitted plan.
        let bytes = workspace.map_or(0usize, |(slot, bytes)| {
            admitted.claim_external(slot, bytes as u128);
            bytes
        });
        let mut budget = admitted.derive_budget(bytes as u128);
        let output = super::fold::FoldOutput { capacity, admitted, slot };
        source.reduce_groups_admitted(op, options, groups.selections(), output, &mut budget)
    }
}

fn bitmap(rows: usize, needed: bool) -> ValiditySpec {
    if needed { ValiditySpec::Bitmap { rows } } else { ValiditySpec::None }
}

fn validate<'a>(groups: impl Iterator<Item = &'a [usize]>, source_len: usize) -> GroupResult<()> {
    for (i, rows) in groups.enumerate() {
        if rows.is_empty() {
            return Err(group_error(i));
        }
        for &row in rows {
            crate::bounds::check_pos(row, source_len, "row index")
                .map_err(|err| (i, err))?;
        }
    }
    Ok(())
}

#[cold]
fn group_error(i: usize) -> (usize, VolasError) {
    (i, VolasError::Shape("invalid aggregation group or source height".into()))
}
