//! Label-slice boundary lookup on [`Index`].

use crate::error::{Result, VolasError};

use super::{Index, IndexKind, Label, LabelOrder, LabelRun, SliceBound};

impl Index {
    /// `[start, end)` positions of the inclusive label slice `[lo, hi]` (pandas
    /// `.loc[lo:hi]`); either bound may be `None` for open-ended. Numeric labels
    /// compare by value, string labels by code point.
    ///
    /// The search follows the index's [`LabelOrder`] (pandas `slice_locs`):
    /// - non-decreasing labels: the rows with `lo <= label <= hi` (a bound need not
    ///   be a label of the index);
    /// - otherwise non-increasing labels: the rows with `lo >= label >= hi`;
    /// - neither (int / str labels need only be unique): each bound is located by
    ///   the position of its one equal label, and the slice runs between the two.
    ///   A bound that is not a label, or that labels several rows, is a
    ///   [`VolasError::Key`] — an ordered comparison would select rows outside the
    ///   requested labels.
    ///
    /// A bound of the other label kind (a string against a numeric index, or the
    /// reverse) is a [`VolasError::DType`].
    #[doc(hidden)]
    pub fn label_slice(
        &self,
        lo: Option<&SliceBound>,
        hi: Option<&SliceBound>,
    ) -> Result<(usize, usize)> {
        match &self.kind {
            IndexKind::Range { start: first, len } => {
                let (lo, hi) = (i64_bound(lo, "a range")?, i64_bound(hi, "a range")?);
                let clamp = |x: i128| (x - *first as i128).clamp(0, *len as i128) as usize;
                let start = lo.map_or(0, |l| clamp(l as i128));
                let end = hi.map_or(*len, |h| clamp(h as i128 + 1));
                Ok((start, end.max(start)))
            }
            IndexKind::IntRange(labels) => {
                let (lo, hi) = (i64_bound(lo, "an int64")?, i64_bound(hi, "an int64")?);
                Ok(labels.bounds(lo, hi))
            }
            IndexKind::Int64(v) => {
                let (lo, hi) = (i64_bound(lo, "an int64")?, i64_bound(hi, "an int64")?);
                slice_bounds(v.as_slice(), self.order, lo.as_ref(), hi.as_ref(), |x| {
                    x.to_string()
                })
            }
            IndexKind::Datetime(v, _) => {
                let (lo, hi) = (i64_bound(lo, "a datetime")?, i64_bound(hi, "a datetime")?);
                Ok(increasing_bounds(v.as_slice(), lo.as_ref(), hi.as_ref()))
            }
            IndexKind::Str(v) => {
                let (lo, hi) = (str_bound(lo)?, str_bound(hi)?);
                slice_bounds(&v.cells(), self.order, lo, hi, |x| format!("'{x}'"))
            }
        }
    }
}

/// A numeric slice bound: an integer / datetime label, or `None` (open-ended).
/// A string label against the numeric index of `kind` is a `DType` error.
fn i64_bound(bound: Option<&SliceBound>, kind: &str) -> Result<Option<i64>> {
    match bound.map(|b| &b.label) {
        None => Ok(None),
        Some(Label::I64(x)) => Ok(Some(*x)),
        Some(Label::Str(s)) => Err(VolasError::DType(format!(
            "cannot do slice indexing on {kind} index with these indexers [{s}] of type str"
        ))),
    }
}

/// A string slice bound, or `None` (open-ended). An integer / datetime label
/// against a string index is a `DType` error.
fn str_bound(bound: Option<&SliceBound>) -> Result<Option<&str>> {
    match bound.map(|b| &b.label) {
        None => Ok(None),
        Some(Label::Str(s)) => Ok(Some(s.as_str())),
        Some(Label::I64(x)) => Err(VolasError::DType(format!(
            "cannot do slice indexing on a string index with these indexers [{x}] of type int"
        ))),
    }
}

/// Search present increasing labels; datetime construction already proves this
/// order, while the generic integer/string search selects it from its fact.
pub(super) fn increasing_bounds<R: LabelRun + ?Sized>(
    labels: &R,
    lo: Option<&R::Label>,
    hi: Option<&R::Label>,
) -> (usize, usize) {
    let start = lo.map_or(0, |lo| labels.partition_point(|x| x < lo));
    let end = hi.map_or(labels.count(), |hi| labels.partition_point(|x| x <= hi));
    (start, end.max(start))
}

/// The `[start, end)` positions of the inclusive slice `[lo, hi]` over `labels`
/// whose monotonicity is `order` (the rule of [`Index::label_slice`]). An ordered
/// index is binary-searched; an unordered one locates each bound exactly.
/// `render` spells a label in a `Key` error.
fn slice_bounds<R: LabelRun + ?Sized>(
    labels: &R,
    order: LabelOrder,
    lo: Option<&R::Label>,
    hi: Option<&R::Label>,
    render: impl Fn(&R::Label) -> String,
) -> Result<(usize, usize)> {
    let n = labels.count();
    let (start, end) = if order.increasing {
        return Ok(increasing_bounds(labels, lo, hi));
    } else if order.decreasing {
        (
            lo.map_or(0, |lo| labels.partition_point(|x| x > lo)),
            hi.map_or(n, |hi| labels.partition_point(|x| x >= hi)),
        )
    } else {
        let exact = |bound: &R::Label, side: &str| -> Result<usize> {
            match labels.position(bound) {
                Some(p) => Ok(p),
                None => Err(VolasError::Key(format!(
                    "Cannot get {side} slice bound for non-monotonic index with a missing \
                     label {}. Either sort the index or specify an existing label.",
                    render(bound)
                ))),
            }
        };
        (
            lo.map_or(Ok(0), |lo| exact(lo, "left"))?,
            hi.map_or(Ok(n), |hi| exact(hi, "right").map(|p| p + 1))?,
        )
    };
    Ok((start, end.max(start)))
}
