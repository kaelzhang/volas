//! Immutable grouping proof: counts, nonempty groups and every position are
//! checked once, then shared by all columns of the same height.
use super::*;
use crate::{MemoryBudget, NanPolicy, ReductionOptions};

pub type GroupResult<T> = std::result::Result<T, (usize, VolasError)>;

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

    #[doc(hidden)]
    pub fn len(self) -> usize {
        match self.rows {
            Groups::Nested(rows) => rows.len(),
            Groups::Flat(_, offsets) => offsets.len() - 1,
            Groups::Single(_) => 1,
        }
    }

    #[doc(hidden)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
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
        let capacity = FoldCapacity { spare, bytes, headroom };
        let mut budget = MemoryBudget::try_tracked().map_err(|err| (0, err))?;
        let fold = self.plan_fold_inner(source, op, ReductionOptions::default(), capacity)?;
        fold.execute(&mut budget)
    }

    /// Bind one column's reduction and capacity for budgeted execution.
    #[doc(hidden)]
    pub fn plan_fold<'c>(
        &self,
        source: &'c Column,
        op: CombineOp,
        options: ReductionOptions,
        spare: usize,
        bytes: usize,
    ) -> GroupResult<FoldPlan<'a, 'c>> {
        self.plan_fold_inner(source, op, options, FoldCapacity { spare, bytes, headroom: false })
    }

    pub(super) fn selections(self) -> impl ExactSizeIterator<Item = &'a [usize]> {
        (0..self.len()).map(move |i| match self.rows {
            Groups::Nested(rows) => rows[i].as_slice(),
            Groups::Flat(rows, offsets) => &rows[offsets[i]..offsets[i + 1]],
            Groups::Single(rows) => rows,
        })
    }

    fn plan_fold_inner<'c>(
        &self,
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
            count.checked_add(spare)
                .ok_or_else(|| (0, crate::materialization::capacity_overflow("column values")))?;
            let rows = if output == DType::Bool {
                super::fold::reserved_capacity::<bool>(count, spare)
            } else {
                super::fold::reserved_capacity::<u64>(count, spare)
            };
            FoldStorage { rows, has_nulls: missing, ..FoldStorage::empty() }
        };
        Ok(FoldPlan { groups: *self, source, op, options, capacity })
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
            has_nulls: missing,
        })
    }
}

pub(super) struct FoldStorage {
    pub rows: usize,
    pub spare_rows: usize,
    pub payload_bytes: u128,
    pub spare_bytes: u128,
    pub has_nulls: bool,
}

impl FoldStorage {
    fn empty() -> Self {
        Self { rows: 0, spare_rows: 0, payload_bytes: 0, spare_bytes: 0, has_nulls: false }
    }
}

/// The immutable input, operation and output capacity of one grouped fold.
pub struct FoldPlan<'g, 'c> {
    pub(super) groups: RowGroups<'g>,
    pub(super) source: &'c Column,
    pub(super) op: CombineOp,
    pub(super) options: ReductionOptions,
    pub(super) capacity: FoldStorage,
}

impl FoldPlan<'_, '_> {
    /// Byte footprint of materializing this column's fold output (buffers,
    /// owner headers, and validity).
    #[doc(hidden)]
    pub fn output_bytes(&self) -> u128 {
        use crate::materialization::{AllocLayout as _, BufferLayout, ValidityLayout};
        let output = self.op.result_dtype(self.source.dtype());
        let cap = &self.capacity;
        let values = match output {
            DType::Utf8 => {
                let total_rows = cap
                    .rows
                    .saturating_add(cap.spare_rows)
                    .saturating_add(1);
                let total_bytes = cap.payload_bytes.saturating_add(cap.spare_bytes);
                let offsets = BufferLayout::<i64>::new(total_rows).exact_bytes().unwrap_or(u128::MAX);
                let data = match usize::try_from(total_bytes) {
                    Ok(bytes) => BufferLayout::<u8>::new(bytes).exact_bytes().unwrap_or(u128::MAX),
                    Err(_) => total_bytes.saturating_add(Buffer::<u8>::VEC_OWNER_BYTES as u128),
                };
                offsets.saturating_add(data)
            }
            DType::Bool => BufferLayout::<bool>::new(cap.rows).exact_bytes().unwrap_or(u128::MAX),
            DType::F32 => BufferLayout::<f32>::new(cap.rows).exact_bytes().unwrap_or(u128::MAX),
            DType::I32 => BufferLayout::<i32>::new(cap.rows).exact_bytes().unwrap_or(u128::MAX),
            DType::F64 => BufferLayout::<f64>::new(cap.rows).exact_bytes().unwrap_or(u128::MAX),
            DType::I64 | DType::Datetime => BufferLayout::<i64>::new(cap.rows).exact_bytes().unwrap_or(u128::MAX),
        };
        let validity = if cap.has_nulls {
            ValidityLayout::new(self.groups.len()).exact_bytes().unwrap_or(u128::MAX)
        } else {
            0
        };
        values.saturating_add(validity)
    }

    /// Execute the operation and fund its output on `budget`.
    pub fn execute(self, budget: &mut MemoryBudget) -> GroupResult<Column> {
        let mut scope = budget.scope();
        let result = {
            let mut sink = scope.sink("fold output");
            self.execute_in(&mut sink)?
        };
        scope.commit();
        Ok(result)
    }

    /// Execute the operation and fund its output from `sink`.
    pub fn execute_in(self, sink: &mut crate::AllocSink<'_, '_>) -> GroupResult<Column> {
        let Self { groups, source, op, options, capacity } = self;
        let output = super::fold::FoldOutput { capacity };
        source.reduce_groups_in(op, options, groups.selections(), output, sink)
    }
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
