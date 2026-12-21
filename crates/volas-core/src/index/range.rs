//! Arithmetic labels: describe, slice and compare a row axis without storage.

use super::{range_overflow, LabelOrder};
use crate::bounds::admit_rows;
use crate::{Result, VolasError};

/// A regularly spaced selection of row positions in traversal order.
#[derive(Clone, Copy)]
pub struct RowStride {
    pub(super) first: usize,
    pub(super) len: usize,
    pub(super) step: isize,
}

impl RowStride {
    /// Select `len` positions beginning at `first`, separated by signed `step`.
    pub fn new(first: usize, len: usize, step: isize) -> Self {
        Self { first, len, step }
    }

    /// The first position, number of positions, and signed stride.
    pub fn parts(self) -> (usize, usize, isize) {
        (self.first, self.len, self.step)
    }

    fn last(self) -> Result<i128> {
        admit_rows(self.len)?;
        if self.step == 0 {
            return Err(VolasError::Value("row stride cannot be zero".into()));
        }
        Ok(self.first as i128 + self.step as i128 * self.len.saturating_sub(1) as i128)
    }

    pub(crate) fn check(self, height: usize) -> Result<()> {
        let last = self.last()?;
        if self.len > 0 && (self.first >= height || !(0..height as i128).contains(&last)) {
            return Err(VolasError::Index("row stride is out of bounds".into()));
        }
        Ok(())
    }

    /// Iterate a stride whose endpoints have been checked.
    pub(crate) fn iter(self) -> impl ExactSizeIterator<Item = usize> + Clone {
        (0..self.len).map(move |i| self.first.wrapping_add_signed(self.step.wrapping_mul(i as isize)))
    }

    /// Materialize the positions funded from `sink` only when the caller actually needs a gather.
    #[doc(hidden)]
    pub fn positions_in(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<crate::AdmittedVec<usize>> {
        if usize::try_from(self.last()?).is_err() {
            return Err(VolasError::Index("row stride is out of bounds".into()));
        }
        let mut pos_sink = sink.with_role("strided row positions");
        let mut positions = pos_sink.vec::<usize>(self.len)?;
        for pos in self.iter() {
            positions.try_push(pos, &mut pos_sink)?;
        }
        drop(pos_sink);
        Ok(positions)
    }
}

/// A selection of rows in traversal order.
#[derive(Clone, Copy)]
pub enum RowSelection<'a> {
    Stride(RowStride),
    Positions(&'a [usize]),
}

impl RowSelection<'_> {
    /// The half-open bounds of a consecutive, forward selection. An empty
    /// stride keeps its start, and an empty position list starts at row zero.
    pub fn contiguous_range(self) -> Option<(usize, usize)> {
        let (first, len) = match self {
            Self::Stride(s) if s.step != 0 && (s.step == 1 || s.len <= 1) => (s.first, s.len),
            Self::Positions(p) if p.windows(2).all(|w| w[1] == w[0].wrapping_add(1)) => {
                (p.first().copied().unwrap_or(0), p.len())
            }
            _ => return None,
        };
        Some((first, first.checked_add(len)?))
    }
}

/// A validated finite arithmetic progression of distinct int64 labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeLabels {
    first: i64,
    step: i64,
    len: usize,
}

impl RangeLabels {
    pub(super) fn unit(first: i64, len: usize) -> Self {
        Self {
            first,
            step: 1,
            len,
        }
    }

    pub fn checked(first: i64, step: i64, len: usize) -> Result<Self> {
        admit_rows(len)?;
        if step == 0 {
            return Err(VolasError::Value("range index step cannot be zero".into()));
        }
        let last = first as i128 + step as i128 * len.saturating_sub(1) as i128;
        if i64::try_from(last).is_err() {
            return Err(range_overflow());
        }
        Ok(Self { first, step, len })
    }

    /// The first label, the signed stride, and the number of labels.
    pub fn parts(self) -> (i64, i64, usize) {
        (self.first, self.step, self.len)
    }

    pub fn len(self) -> usize {
        self.len
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }

    pub(super) fn order(self) -> LabelOrder {
        LabelOrder {
            increasing: self.len <= 1 || self.step > 0,
            decreasing: self.len <= 1 || self.step < 0,
        }
    }

    pub(super) fn at(self, position: usize) -> i64 {
        // Validated endpoints keep the result in int64. The intermediate
        // product alone can exceed int64 when the first label offsets it.
        self.first
            .wrapping_add(self.step.wrapping_mul(position as i64))
    }

    pub(super) fn last(self) -> Option<i64> {
        self.len.checked_sub(1).map(|i| self.at(i))
    }

    pub fn iter(self) -> impl ExactSizeIterator<Item = i64> {
        (0..self.len).map(move |i| self.at(i))
    }

    pub(super) fn slice(self, start: usize, end: usize) -> Self {
        let first = (self.first as i128 + self.step as i128 * start as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        Self {
            first,
            len: end - start,
            ..self
        }
    }

    pub(super) fn position(self, label: i64) -> Option<usize> {
        if (label < self.first && self.step > 0) || (label > self.first && self.step < 0) {
            return None;
        }
        let offset = label.abs_diff(self.first);
        let width = self.step.unsigned_abs();
        let position = offset / width;
        (offset.is_multiple_of(width) && position < self.len as u64).then_some(position as usize)
    }

    pub(super) fn bounds(self, lo: Option<i64>, hi: Option<i64>) -> (usize, usize) {
        let first = self.first as i128;
        let width = self.step.unsigned_abs() as i128;
        let direction = if self.len <= 1 {
            1
        } else {
            self.step.signum() as i128
        };
        let normalized = |x: i64| (x as i128 - first) * direction;
        let clamp = |i: i128| i.clamp(0, self.len as i128) as usize;
        let start = lo.map_or(0, |x| clamp(-(-normalized(x)).div_euclid(width)));
        let end = hi.map_or(self.len, |x| clamp(normalized(x).div_euclid(width) + 1));
        (start, end.max(start))
    }

    pub(super) fn same_labels(self, other: Self) -> bool {
        self.len == other.len
            && (self.len == 0 || self.first == other.first)
            && (self.len <= 1 || self.step == other.step)
    }

    /// Append into already-prepared tail storage without allocating.
    pub(super) fn append_prepared(self, out: &mut crate::buffer::Buffer<i64>) {
        if self.step == 1 {
            out.extend_generated(self.len, |i| self.first.wrapping_add(i as i64));
        } else {
            out.extend_generated(self.len, |i| self.at(i));
        }
    }

    /// The first label of `self` also in `other`. The overlap solves two
    /// congruences inside their common inclusive interval, even for reverse axes.
    pub(super) fn first_overlap(self, other: Self) -> Option<i64> {
        let (a, b) = (self.last()?, other.last()?);
        let lo = self.first.min(a).max(other.first.min(b)) as i128;
        let hi = self.first.max(a).min(other.first.max(b)) as i128;
        if lo > hi {
            return None;
        }
        let m = self.step.unsigned_abs() as i128;
        let n = other.step.unsigned_abs() as i128;
        let (gcd, inverse) = gcd_coefficient(m, n);
        let delta = other.first as i128 - self.first as i128;
        if delta % gcd != 0 {
            return None;
        }
        let period = m * (n / gcd);
        let k = ((delta / gcd).rem_euclid(n / gcd) * inverse).rem_euclid(n / gcd);
        let residue = (self.first as i128 + m * k).rem_euclid(period);
        let label = if self.step > 0 {
            lo + (residue - lo).rem_euclid(period)
        } else {
            hi - (hi - residue).rem_euclid(period)
        };
        (lo..=hi).contains(&label).then_some(label as i64)
    }
}

/// Greatest common divisor and the coefficient of `a` in Bézout's identity.
fn gcd_coefficient(mut a: i128, mut b: i128) -> (i128, i128) {
    let (mut x, mut y) = (1, 0);
    while b != 0 {
        let q = a / b;
        (a, b) = (b, a % b);
        (x, y) = (y, x - q * y);
    }
    (a, x)
}

#[cfg(test)]
mod tests {

    #[test]
    fn consecutive_explicit_positions_form_a_half_open_range() {
        let selection = super::RowSelection::Positions(&[4, 5]);
        assert_eq!(selection.contiguous_range(), Some((4, 6)));
    }

    use super::*;
    use crate::{Column, Index, Label, MAX_ROWS};

    #[test]
    fn overlap_matches_materialized_labels_for_both_directions() {
        for first in -3..=3 {
            for other_first in -3..=3 {
                for step in [-5, -2, -1, 1, 2, 5] {
                    for other_step in [-4, -3, -1, 1, 3, 4] {
                        let a = RangeLabels::checked(first, step, 5).unwrap();
                        let b = RangeLabels::checked(other_first, other_step, 4).unwrap();
                        assert_eq!(
                            a.first_overlap(b),
                            a.iter().find(|x| b.iter().any(|y| y == *x))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_range_routes_overlaps_and_continuations_without_materializing() {
        let range = Index::integer_range(None, 20, -2, 5).unwrap();
        let overlap = Index::integer_range(None, 13, 3, 4).unwrap();
        let mut target = range.clone();
        assert!(matches!(target.extend(&overlap), Err(VolasError::DuplicateIndexLabel { .. })));
        assert_eq!(target, range);
        assert_eq!(range.continuation_clash(8, 0..5), Some(20));
        assert_eq!(range.continuation_clash(8, 1..4), Some(18));
        assert_eq!(range.continuation_clash(8, 8..9), None);
        let mut budget = crate::MemoryBudget::tracked();
        let i64_labels = |idx: &Index| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("labels");
                idx.to_i64_labels_in(&mut sink)
            };
            if out.is_ok() { scope.commit(); }
            out.map(|v| v.as_slice().to_vec())
        };
        let argsort = |idx: &Index, asc: bool| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("argsort");
                idx.argsort_in(asc, &mut sink).unwrap()
            };
            scope.commit();
            out.as_slice().to_vec()
        };
        assert_eq!(argsort(&range, true), [4, 3, 2, 1, 0]);
        assert_eq!(argsort(&range, false), [0, 1, 2, 3, 4]);
        assert!(target.extend(&Index::positional(2).unwrap()).is_err());
        target.extend(&Index::positional(1).unwrap()).unwrap();
        assert_eq!(i64_labels(&target).unwrap(), [20, 18, 16, 14, 12, 13]);
        let mut target = Index::new(None, crate::IndexKind::Int64(vec![7, 6, 2].into())).unwrap();
        target
            .extend(&Index::integer_range(None, -4, -1, 3).unwrap())
            .unwrap();
        assert_eq!(i64_labels(&target).unwrap(), [7, 6, 2, -4, -5, -6]);
        let _ = &mut budget;
    }

    #[test]
    fn stride_geometry_handles_extreme_labels_and_count() {
        let i64_labels = |idx: &Index| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("labels");
                idx.to_i64_labels_in(&mut sink).unwrap()
            };
            scope.commit();
            out.as_slice().to_vec()
        };
        let positions = |stride: RowStride| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("positions");
                stride.positions_in(&mut sink)
            };
            if out.is_ok() { scope.commit(); }
            out.map(|v| v.as_slice().to_vec())
        };
        let extremes = Index::integer_range(None, i64::MIN, u64::MAX as i128, 2).unwrap();
        assert_eq!(i64_labels(&extremes), [i64::MIN, i64::MAX]);
        assert!(matches!(
            Index::integer_range(None, 0, u64::MAX as i128, 3),
            Err(VolasError::Overflow(_))
        ));
        assert!(matches!(
            Index::integer_range(None, 1, i128::MAX, 2),
            Err(VolasError::Overflow(_))
        ));
        assert!(matches!(
            Index::integer_range(None, 1, 0, 2),
            Err(VolasError::Value(_))
        ));
        assert!(matches!(
            Index::integer_range(None, 0, 1, MAX_ROWS + 1),
            Err(VolasError::Value(_))
        ));
        let single = Index::integer_range(None, 10, i128::MIN, 1).unwrap();
        assert_eq!(single.label_at(0), Label::I64(10));
        assert_eq!(
            single
                .label_slice(None, Some(&super::super::SliceBound::exact(Label::I64(9))))
                .unwrap(),
            (0, 0)
        );
        assert_eq!(positions(RowStride::new(8, 3, -3)).unwrap(), [8, 5, 2]);
        assert!(positions(RowStride::new(8, 4, -3)).is_err());
        assert!(RowStride::new(8, 4, -3).check(9).is_err());
        assert!(positions(RowStride::new(1, 1, 0)).is_err());
        assert!(positions(RowStride::new(0, MAX_ROWS, 1)).is_err());
    }

    #[test]
    fn explicit_range_answers_label_queries_from_its_parameters() {
        let i64_labels = |idx: &Index| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("labels");
                idx.to_i64_labels_in(&mut sink)
            };
            if out.is_ok() { scope.commit(); }
            out.map(|v| v.as_slice().to_vec())
        };
        let mut budget = crate::MemoryBudget::tracked();
        assert!(matches!(
            Index::integer_range(None, i64::MAX, 1, 2),
            Err(VolasError::Overflow(_))
        ));
        let rising = Index::integer_range(None, 10, 2, 3).unwrap();
        let falling = Index::integer_range(None, 10, -2, 3).unwrap();
        assert_eq!(rising.position_in(&Label::I64(8), 0..3), None);
        assert_eq!(falling.position_in(&Label::I64(12), 0..3), None);
        assert_eq!(falling.position_in(&Label::I64(6), 0..3), Some(2));
        assert_eq!(i64_labels(&falling.take_in_budget(&[2, 0], &mut budget).unwrap()).unwrap(), [6, 10]);
        let unit = Index::integer_range(None, -3, 1, 4).unwrap();
        assert_eq!(i64_labels(&unit.take_in_budget(&[3, 0], &mut budget).unwrap()).unwrap(), [0, -3]);
        assert_eq!(i64_labels(&unit).unwrap(), [-3, -2, -1, 0]);
        let mut target = rising.clone();
        target
            .extend(&Index::new(None, crate::IndexKind::Int64(vec![17, 19].into())).unwrap())
            .unwrap();
        assert_eq!(i64_labels(&target).unwrap(), [10, 12, 14, 17, 19]);
        let mut target = rising.clone();
        assert!(target
            .extend(&Index::new(None, crate::IndexKind::Int64(vec![12].into())).unwrap())
            .is_err());
        assert_eq!(target, rising);
        let text = Index::new(None, crate::IndexKind::Str(["b", "a"].into_iter().collect())).unwrap();
        assert!(matches!(i64_labels(&text), Err(VolasError::DType(_))));
        assert_eq!(text.continuation_clash(1, 0..2), None);
    }

    #[test]
    fn scalar_broadcast_keeps_dtypes_and_missing_values() {
        let mut budget = crate::MemoryBudget::tracked();
        let inputs = [
            Column::i32(vec![2]),
            Column::f32(vec![2.0]),
            Column::datetime(vec![1]).unwrap(),
            Column::bool(vec![true]),
            Column::i64_from_options([None]),
            Column::str_from_options_in_budget([None], &mut budget).unwrap(),
            Column::str(vec!["é".into()]),
        ];
        let repeat_first = |col: &Column, count: usize| {
            let mut b = crate::MemoryBudget::tracked();
            let mut scope = b.scope();
            let out = {
                let mut sink = scope.sink("repeat_first");
                col.repeat_first_in(count, &mut sink)
            };
            if out.is_ok() { scope.commit(); }
            out
        };
        for col in inputs {
            for count in [0, 1, 3, 65] {
                assert!(repeat_first(&col, count)
                    .unwrap()
                    .equals_exact(&col.take(&vec![0; count]).unwrap()));
            }
        }
        assert!(repeat_first(&Column::i32(vec![]), 1).is_err());
    }
}
