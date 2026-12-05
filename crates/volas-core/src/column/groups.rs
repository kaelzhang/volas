//! Immutable grouping proof: counts, nonempty groups and every position are
//! checked once, then shared by all columns of the same height.
use super::*;

type GroupResult<T> = std::result::Result<T, (usize, VolasError)>;

/// Checked row groups bound to a source height. Its immutable positions cannot
/// change between validation and publication or lie about the output count.
pub struct RowGroups<'a> {
    source_len: usize,
    rows: Groups<'a>,
}
enum Groups<'a> {
    Nested(&'a [Vec<usize>]),
    Flat(&'a [usize], &'a [usize]),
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

    /// Retain an admitted prefix without scanning its positions again.
    pub fn prefix(&self, count: usize) -> Self {
        let rows = match self.rows {
            Groups::Nested(rows) => Groups::Nested(&rows[..count.min(rows.len())]),
            Groups::Flat(rows, offsets) => {
                let count = count.min(offsets.len() - 1);
                Groups::Flat(&rows[..offsets[count]], &offsets[..=count])
            }
        };
        Self { source_len: self.source_len, rows }
    }

    /// Reduce into a fresh, correctly sized column.
    pub fn reduce(&self, source: &Column, op: CombineOp) -> GroupResult<Column> {
        self.reduce_inner(source, op, 0, 0, true)
    }

    /// Reduce with capacity for subsequent rows and UTF-8 payload bytes.
    pub fn reduce_with_spare(&self, source: &Column, op: CombineOp, spare_rows: usize, spare_bytes: usize) -> GroupResult<Column> {
        self.reduce_inner(source, op, spare_rows, spare_bytes, false)
    }

    fn reduce_inner(&self, source: &Column, op: CombineOp, spare_rows: usize, spare_bytes: usize, first_append_headroom: bool) -> GroupResult<Column> {
        if source.len() != self.source_len { return Err(group_error(0)); }
        match self.rows {
            Groups::Nested(rows) => source.reduce_groups_with_spare(op, rows.iter().map(Vec::as_slice), spare_rows, spare_bytes, first_append_headroom),
            Groups::Flat(rows, offsets) => source.reduce_groups_with_spare(op, offsets.windows(2).map(|w| &rows[w[0]..w[1]]), spare_rows, spare_bytes, first_append_headroom),
        }
    }

    /// Exact reserved bytes for [`Self::reduce_with_spare`] on `source`.
    pub fn reduce_bytes(&self, source: &Column, op: CombineOp, spare_rows: usize, spare_bytes: usize) -> u128 {
        match self.rows {
            Groups::Nested(rows) => source.reduce_groups_bytes(op, rows.iter().map(Vec::as_slice), spare_rows, spare_bytes),
            Groups::Flat(rows, offsets) => source.reduce_groups_bytes(op, offsets.windows(2).map(|w| &rows[w[0]..w[1]]), spare_rows, spare_bytes),
        }
    }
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

impl Column {
    /// Exact reserved bytes for [`Self::reduce_groups_with_spare`] over `groups`.
    pub(crate) fn reduce_groups_bytes<'a>(
        &self,
        op: CombineOp,
        groups: impl ExactSizeIterator<Item = &'a [usize]>,
        spare_rows: usize,
        spare_bytes: usize,
    ) -> u128 {
        let count = groups.len();
        match &self.data {
            ColumnData::Str(b, v) => {
                let (mut data_size, mut has_nulls) = (0u128, false);
                for rows in groups {
                    let first = rows[0];
                    let (present, last) = super::fold::endpoint_scan(first, rows[1..].iter().copied(), |r| v.is_valid(r));
                    if present {
                        let pos = if op == CombineOp::Replace { last } else { first };
                        data_size = data_size.saturating_add(b.get(pos).len() as u128);
                    } else {
                        has_nulls = true;
                    }
                }
                super::gather::str_gather_reserved_bytes(count, data_size, spare_rows, spare_bytes, has_nulls)
            }
            _ => self.fixed_reduce_bytes(count, spare_rows),
        }
    }

    /// Exact reserved bytes for reducing the contiguous row range `first..=last` into one row.
    pub fn reduce_range_bytes(&self, op: CombineOp, first: usize, last: usize) -> u128 {
        match &self.data {
            ColumnData::Str(b, v) => {
                let present = (first..=last).all(|r| v.is_valid(r));
                let data_size = if present {
                    let pos = if op == CombineOp::Replace { last } else { first };
                    b.get(pos).len() as u128
                } else {
                    0
                };
                super::gather::str_gather_reserved_bytes(1, data_size, 0, 0, !present)
            }
            _ => self.fixed_reduce_bytes(1, 0),
        }
    }

    fn fixed_reduce_bytes(&self, count: usize, spare: usize) -> u128 {
        let reserved = match self.dtype() {
            DType::Bool => super::fold::reserved_capacity::<bool>(count, spare),
            _ => super::fold::reserved_capacity::<u64>(count, spare),
        };
        let nullable = matches!(self.dtype(), DType::I64 | DType::I32 | DType::Bool);
        let validity = if nullable && self.has_missing() {
            crate::ValiditySpec::Bitmap { rows: count }
        } else {
            crate::ValiditySpec::None
        };
        crate::BufferKind::FixedColumn {
            dtype: self.dtype(),
            rows: reserved,
            spare: 0,
            validity,
        }
        .bytes()
    }
}
