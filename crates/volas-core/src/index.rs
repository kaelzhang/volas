//! Index: the row labels shared by a frame and the series drawn from it.

use crate::column::Column;
use crate::datetime::NAT;
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::strbuf::{StrBuffer, StrCells};
use crate::tz::Tz;
mod admission;
mod numeric;
mod period;
mod range;
pub(crate) use admission::{AppendMode, AppendPlan, PreparedIndex};
use admission::ValidatedLabels;
#[doc(hidden)]
pub use admission::{AppendTail, IndexInput, RangeStep, Replacement, RowPlan};
pub use numeric::{IntBound, NumericSlice};
pub use period::{PeriodGranularity, PeriodRows};
pub use range::{RangeLabels, RowSelection, RowStride};

/// The most rows a frame (and the index it shares with its series) holds: every row of
/// its widest representation — an 8-byte value or label per row — fits one allocation
/// of at most `isize::MAX` bytes, the bound Rust and NumPy put on an array. Stored
/// columns and labels never exceed it; a row count that arrives without storage (a
/// range index, a zero-column batch, an append of unlabelled rows) is admitted against
/// it ([`admit_rows`]) before anything is sized by it.
pub const MAX_ROWS: usize = isize::MAX as usize / std::mem::size_of::<i64>();

/// The row-capacity rule: `rows` is a height a frame can have, or a `Value` error.
#[inline]
pub fn admit_rows(rows: usize) -> Result<()> {
    if rows > MAX_ROWS { return Err(row_capacity_error(rows)); }
    Ok(())
}

#[cold]
#[inline(never)]
fn row_capacity_error(rows: usize) -> VolasError {
    VolasError::Value(format!("a frame holds at most {MAX_ROWS} rows, not {rows}"))
}

/// Row labels plus an optional name.
///
/// `name` is index-wide metadata (pandas `Index.name`): it is recorded by
/// `set_index` (from the source column), restored by `reset_index`, and shown in
/// a frame's / series' repr. It is `None` for an unnamed index (the default
/// `Range` index, a freshly built datetime index, …).
///
/// `kind` is the label storage. A `Datetime` kind carries its own [`Tz`]:
/// storage is always UTC epoch-ns, but the tz governs how those instants render
/// and how bare-string / day-bucket matching maps to wall-clock time (see
/// [`crate::tz`]). Both the name and a datetime kind's tz ride with the shared
/// `Arc<Index>`, so a frame and every series drawn from it agree on them for free.
///
/// The index also owns the **order** of its labels ([`LabelOrder`]): computed
/// once when the labels are built and kept current by [`extend`](Self::extend)
/// in O(appended labels), so a label slice never rescans the labels to learn it.
/// The labels are reachable only through [`kind`](Self::kind) (read-only), which
/// keeps the stored order true to them.
#[derive(Clone, Debug, PartialEq)]
pub struct Index {
    /// Optional index name (pandas `Index.name`); `None` when unnamed.
    name: Option<String>,
    /// The label storage / kind.
    kind: IndexKind,
    /// Whether the labels are non-decreasing / non-increasing.
    order: LabelOrder,
}

/// The monotonicity of an index's labels (pandas `is_monotonic_increasing` /
/// `is_monotonic_decreasing`): numeric labels by value, string labels by code
/// point. An empty or single-label index is both. A label slice searches by this order — see
/// [`Index::label_slice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LabelOrder {
    increasing: bool,
    decreasing: bool,
}

impl LabelOrder {
    /// The order of no labels: both directions hold.
    const EMPTY: LabelOrder = LabelOrder { increasing: true, decreasing: true };
    /// Neither direction holds.
    const NONE: LabelOrder = LabelOrder { increasing: false, decreasing: false };

    /// This order after `added` labels follow a sequence whose last label is
    /// `last`: one comparison per appended label, and none once neither direction
    /// holds any more.
    fn extended<R: LabelRun + ?Sized>(mut self, last: Option<&R::Label>, added: &R) -> LabelOrder {
        let mut prev = last;
        for i in 0..added.count() {
            if self == LabelOrder::NONE {
                break;
            }
            let x = added.at(i);
            self = self.step(prev, x);
            prev = Some(x);
        }
        self
    }

    /// This order after `x` follows `prev`.
    #[inline]
    fn step<T: Ord + ?Sized>(mut self, prev: Option<&T>, x: &T) -> LabelOrder {
        if let Some(p) = prev {
            self.increasing &= p <= x;
            self.decreasing &= p >= x;
        }
        self
    }

    /// The order of `labels` (one pass).
    fn of<R: LabelRun + ?Sized>(labels: &R) -> LabelOrder {
        LabelOrder::EMPTY.extended(None, labels)
    }

    /// A proven strictly increasing sequence (empty/singleton also decreases).
    fn ascending(len: usize) -> Self { Self { increasing: true, decreasing: len <= 1 } }

    /// The first position of `x` in `labels`, labels of this order: a binary search
    /// when they are monotonic — O(log n) — a scan otherwise.
    fn find<R: LabelRun + ?Sized>(self, labels: &R, x: &R::Label) -> Option<usize> {
        let at = if self.increasing {
            labels.partition_point(|l| l < x)
        } else if self.decreasing {
            labels.partition_point(|l| l > x)
        } else {
            return labels.position(x);
        };
        (at < labels.count() && labels.at(at) == x).then_some(at)
    }
}

/// Labels read by position — numeric labels (`[i64]`) and string labels
/// ([`StrCells`]) alike — so one order, search and uniqueness rule serves both.
trait LabelRun {
    type Label: Ord + std::hash::Hash + ?Sized;
    fn count(&self) -> usize;
    fn at(&self, i: usize) -> &Self::Label;

    /// The first position whose label fails `pred`, the labels partitioned by it.
    fn partition_point(&self, pred: impl Fn(&Self::Label) -> bool) -> usize {
        let (mut lo, mut hi) = (0, self.count());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.at(mid)) { lo = mid + 1; } else { hi = mid; }
        }
        lo
    }

    /// The first position of a label equal to `x`.
    fn position(&self, x: &Self::Label) -> Option<usize> {
        (0..self.count()).position(|i| self.at(i) == x)
    }

    /// Whether every label is below (`increasing`) or above the next one.
    fn strictly(&self, increasing: bool) -> bool {
        (1..self.count()).all(|i| {
            if increasing { self.at(i - 1) < self.at(i) } else { self.at(i - 1) > self.at(i)
            }
        })
    }
}

impl LabelRun for [i64] {
    type Label = i64;
    #[inline]
    fn count(&self) -> usize { self.len() }
    #[inline]
    fn at(&self, i: usize) -> &i64 { &self[i] }
    #[inline]
    fn partition_point(&self, pred: impl Fn(&i64) -> bool) -> usize { <[i64]>::partition_point(self, pred) }
    #[inline]
    fn position(&self, x: &i64) -> Option<usize> { self.iter().position(|l| l == x) }
    #[inline]
    fn strictly(&self, increasing: bool) -> bool {
        if increasing { self.windows(2).all(|w| w[0] < w[1]) } else { self.windows(2).all(|w| w[0] > w[1]) }
    }
}

impl LabelRun for StrCells<'_> {
    type Label = str;
    #[inline]
    fn count(&self) -> usize { self.len() }
    #[inline]
    fn at(&self, i: usize) -> &str { self.get(i) }
}

/// The label storage backing an [`Index`].
///
/// Defaults to an implicit `0..n` range; a `Datetime` kind is the common OHLCV
/// case (i64 nanoseconds since the Unix epoch); a `Str` kind (pandas
/// object/string index) supports symbol-keyed lookup.
#[derive(Clone, Debug, PartialEq)]
pub enum IndexKind {
    /// Implicit consecutive integer labels `start..start + len` — the positions of a
    /// series (`0..n`), kept implicit when a slice starts later (pandas `RangeIndex`).
    Range {
        /// The first label.
        start: i64,
        /// The number of labels.
        len: usize,
    },
    /// Explicit integer labels forming an arithmetic progression.
    IntRange(RangeLabels),
    /// Explicit integer labels.
    Int64(crate::buffer::Buffer<i64>),
    /// Datetime labels as i64 nanoseconds since the Unix epoch, with a display /
    /// matching timezone (UTC by default).
    Datetime(crate::buffer::Buffer<i64>, Tz),
    /// String labels (pandas object/string index), in the shared string storage:
    /// a clone is a snapshot, and appends land past it in place.
    Str(StrBuffer),
}

/// A single row-index label: an integer / datetime (`I64`, ns) or a string
/// (`Str`). It decouples label *lookup* from the index's storage so the same
/// `.loc` / `.at` / `.loc[a:b]` / `drop` paths serve every index kind.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Label {
    /// An integer or datetime-ns label.
    I64(i64),
    /// A string label.
    Str(String),
}

impl Label {
    /// The i64 payload, if this is an `I64` label.
    pub fn as_i64(&self) -> Option<i64> {
        if let Label::I64(v) = self {
            Some(*v)
        } else {
            None
        }
    }

    /// The string payload, if this is a `Str` label.
    pub fn as_str(&self) -> Option<&str> {
        if let Label::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }
}

/// One bound of a label slice (`.loc[lo:hi]`): the label, and whether it was
/// written as **text** (a string parsed into the label). The text fact matters on
/// a datetime index only, where pandas reads a string bound as a partial-date
/// value rather than an exact label (see [`Index::label_slice`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SliceBound {
    /// The bound's label.
    pub label: Label,
    /// Whether the label was parsed from a string.
    pub from_text: bool,
}

impl SliceBound {
    /// A bound given as a label value (an int, a timestamp, …).
    pub fn exact(label: Label) -> SliceBound {
        SliceBound { label, from_text: false }
    }

    /// A bound given as a string, parsed into `label`.
    pub fn text(label: Label) -> SliceBound {
        SliceBound { label, from_text: true }
    }
}

impl DType {
    /// Whether a column of this dtype can label rows — datetime, integer and string
    /// labels; float and bool values are no labels. The one rule
    /// [`Index::from_column_tz`] applies, published so that a caller planning an index
    /// refuses it by its dtype before reading a value.
    #[doc(hidden)] pub fn check_label(self) -> Result<()> {
        match self {
            DType::Datetime | DType::I64 | DType::I32 | DType::Utf8 => Ok(()),
            other => Err(VolasError::DType(format!(
                "cannot use a {other} column as an index (only datetime / integer / string)"
            ))),
        }
    }
}

impl Index {
    /// Construct an index after validating every label invariant (datetime: no NaT, strictly
    /// increasing; integer/string: unique). # Errors: returns `Value`/`Overflow`/`Memory` on invalid labels or OOM.
    #[inline]
    pub fn new(name: Option<String>, kind: IndexKind) -> Result<Index> {
        Self::new_in_budget(name, kind, &crate::MemoryBudget::host_default())
    }

    /// Construct an index after validating every label invariant against `budget`.
    #[doc(hidden)] #[inline]
    pub fn new_in_budget(
        name: Option<String>,
        kind: IndexKind,
        budget: &crate::MemoryBudget,
    ) -> Result<Index> {
        ValidatedLabels::check_in_budget(kind, budget).map(|labels| Self::from_validated(name, labels))
    }

    /// Construct a checked, unnamed positional index without moving a generic
    /// label descriptor across the admission boundary.
    #[doc(hidden)] #[inline]
    pub fn positional(len: usize) -> Result<Self> {
        ValidatedLabels::range(0, len).map(|labels| Self::from_validated(None, labels))
    }

    /// An explicitly labelled arithmetic range. Even if its first label is
    /// zero, append treats these labels as explicit integers.
    #[doc(hidden)] pub fn integer_range(name: Option<String>, first: i64, step: i128, len: usize) -> Result<Self> {
        match i64::try_from(step) {
            Ok(step) => Self::new(name, IndexKind::IntRange(RangeLabels::checked(first, step, len)?)),
            // A stride wider than int64 cannot fit more than two i64 labels.
            Err(_) => {
                if len <= 1 {
                    return Self::integer_range(name, first, step.signum(), len);
                }
                if len > 2 { return Err(range_overflow()); }
                let last = (first as i128).checked_add(step).and_then(|n| i64::try_from(n).ok())
                    .ok_or_else(range_overflow)?;
                Self::new(name, IndexKind::Int64(vec![first, last].into()))
            }
        }
    }

    /// The first label, signed stride, and length, for a range-backed axis.
    #[doc(hidden)] pub fn range_parameters(&self) -> Option<(i64, i64, usize)> {
        self.range_labels().map(RangeLabels::parts)
    }

    fn range_labels(&self) -> Option<RangeLabels> { self.kind.range_labels() }

    /// Select a strided set of positions from an arithmetic range. The caller
    /// can use a gather when the axis is explicitly stored.
    pub(crate) fn strided_range(&self, selection: RowStride) -> Result<Option<Self>> {
        self.range_labels().map(|labels| {
            let (first, step, _) = labels.parts();
            let first = if selection.len == 0 { first } else { labels.at(selection.first) };
            Self::integer_range(self.name.clone(), first, step as i128 * selection.step as i128, selection.len)
        }).transpose()
    }

    /// Inherit the representable length of admitted physical column storage.
    #[inline]
    pub(crate) fn for_column(column: &Column) -> Self {
        Self::for_extent(column.extent())
    }

    /// Consume an already admitted physical extent without reading storage again.
    #[inline]
    pub(crate) fn for_extent(extent: crate::column::ColumnExtent) -> Self {
        Self::from_validated(None, ValidatedLabels::extent(extent))
    }

    /// Whether this index carries the checked strictly increasing datetime fact.
    #[doc(hidden)] pub fn is_strict_datetime(&self) -> bool {
        matches!(self.kind, IndexKind::Datetime(..)) && self.order.increasing
    }

    /// Check the opaque construction fact in O(1), including internal admissions.
    #[inline]
    pub(crate) fn validate(&self) -> Result<()> {
        if matches!(self.kind, IndexKind::Datetime(..)) && !self.order.increasing {
            return Err(datetime_order_error());
        }
        Ok(())
    }

    /// The only publication point for owned labels and their validation proof.
    fn from_validated(name: Option<String>, labels: ValidatedLabels) -> Self {
        let (kind, order) = labels.into_parts();
        Self { name, kind, order }
    }

    /// The label storage / kind.
    pub fn kind(&self) -> &IndexKind {
        &self.kind
    }

    /// The index name, if any (pandas `Index.name`).
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Return this index with its name set (builder; consumes `self`).
    #[doc(hidden)] pub fn with_name(mut self, name: Option<String>) -> Index {
        self.name = name;
        self
    }

    /// Build an unnamed index from a column (for `set_index`): a `Datetime`
    /// column becomes a `DatetimeIndex`, an `I64` column an `Int64Index`, a `Str`
    /// column a string index. Float / bool columns are not valid labels.
    #[doc(hidden)] pub fn from_column(col: &Column) -> Result<Index> {
        Index::from_column_tz(col, Tz::Naive)
    }

    /// Build an unnamed index from a column, tagging a `Datetime` column with
    /// `tz` (otherwise the tz is ignored).
    ///
    /// An `I64` / `Str` column carrying `volas.NA` is rejected: an int/str index
    /// has no missing-label representation, so building one would silently turn
    /// each NA into its physical placeholder (`0` / `""`) — an ordinary label a
    /// `.loc` lookup can match. Datetime labels cannot contain `NaT`.
    #[doc(hidden)] pub fn from_column_tz(col: &Column, tz: Tz) -> Result<Index> {
        col.dtype().check_label()?;
        let kind_name = match col.dtype() {
            DType::Datetime => "datetime",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::Utf8 => "str",
            _ => unreachable!("refused by DType::check_label"), // LCOV_EXCL_LINE
        };
        require_no_missing_labels(col, kind_name)?;
        let kind = col.to_index_kind(tz)?;
        Index::new(None, kind)
    }

    /// The timezone of a `Datetime` index ([`Tz::Naive`] for every other kind).
    pub fn tz(&self) -> Tz {
        match &self.kind {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => Tz::Naive,
        }
    }

    /// Return this index with its timezone set (no-op for a non-datetime index);
    /// the name is preserved.
    #[doc(hidden)] pub fn with_tz(mut self, tz: Tz) -> Index {
        if let IndexKind::Datetime(_, cur) = &mut self.kind {
            *cur = tz;
        }
        self
    }

    /// Number of labels.
    pub fn len(&self) -> usize {
        match &self.kind {
            IndexKind::Range { len, .. } => *len,
            IndexKind::IntRange(labels) => labels.len(),
            IndexKind::Int64(v) => v.len(),
            IndexKind::Datetime(v, _) => v.len(),
            IndexKind::Str(v) => v.len(),
        }
    }

    /// The label at position `i` (for membership tests like `drop`).
    ///
    /// Panics if `i` is outside the index.
    #[doc(hidden)] pub fn label_at(&self, i: usize) -> Label {
        #[cfg(test)]
        tests_cost::record_label_read();
        match &self.kind {
            IndexKind::Range { start, len } => {
                assert!(i < *len, "index position out of bounds");
                Label::I64(start + i as i64)
            }
            IndexKind::IntRange(labels) => {
                assert!(i < labels.len(), "index position out of bounds");
                Label::I64(labels.at(i))
            }
            IndexKind::Int64(v) => Label::I64(v[i]),
            IndexKind::Datetime(v, _) => Label::I64(v[i]),
            IndexKind::Str(v) => Label::Str(v.get(i).to_owned()),
        }
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Materialize the numeric labels as `i64`. Numeric indexes only — string
    /// indexes are handled by their own paths (`label_slice` / `append` guard).
    #[doc(hidden)] pub fn to_i64_labels(&self) -> Result<Vec<i64>> {
        use admission::IndexLabels;
        match self.kind.labels() {
            IndexLabels::Range(labels) => labels.materialize(labels.len()),
            IndexLabels::Int64(v) | IndexLabels::Datetime(v, _) => {
                let mut out = crate::reserve_rows(v.len(), "index labels")?;
                out.extend_from_slice(v);
                Ok(out)
            }
            IndexLabels::Str(_) => Err(VolasError::DType("string indexes have no int64 labels".into())),
        }
    }

    /// Byte footprint of materializing `[start, end)` of this index.
    #[doc(hidden)] #[inline]
    pub fn slice_bytes(&self, start: usize, end: usize) -> u128 {
        self.slice_buffer_kind(start, end).bytes()
    }

    /// Capacity of the backing label allocations held by this index.
    #[doc(hidden)] #[inline]
    pub fn allocated_bytes(&self) -> u128 {
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(v) | IndexKind::Datetime(v, _) => v.allocated_bytes(),
            IndexKind::Str(v) => v.allocated_bytes(),
        }
    }

    /// Gather the given positions (preserving name and datetime tz). # Errors: `Index`/`Value`/`Memory` on out-of-bounds or invalid labels.
    pub fn take(&self, idx: &[usize]) -> Result<Index> {
        self.take_validated(idx)
    }

    /// Value equality of the **labels** (pandas `.equals` index semantics): a
    /// `RangeIndex` equals the same integer labels materialized as `Int64`, but an
    /// integer index never equals a datetime or string index. The index *name* and
    /// a datetime *tz* (display metadata) are ignored.
    #[doc(hidden)] pub fn label_eq(&self, other: &Index) -> bool {
        use IndexKind::*;
        match (&self.kind, &other.kind) {
            (Int64(a), Int64(b)) => a == b,
            (Int64(v), Range { .. } | IntRange(_)) | (Range { .. } | IntRange(_), Int64(v)) => {
                let range = self.range_labels().or_else(|| other.range_labels()).unwrap();
                v.len() == range.len() && v.iter().copied().eq(range.iter())
            }
            (Range { .. } | IntRange(_), Range { .. } | IntRange(_)) =>
                self.range_labels().unwrap().same_labels(other.range_labels().unwrap()),
            (Datetime(a, _), Datetime(b, _)) => a == b,
            (Str(a), Str(b)) => a == b,
            _ => false, // different label kinds are never equal
        }
    }

    /// The alignment rule for a positional binary operation between two labelled
    /// operands (arithmetic, comparison, `where` / `mask`, pairwise windows): the
    /// labels must be equal ([`label_eq`](Self::label_eq): the same instants, the
    /// index name and display zone ignored), and a tz-naive datetime index never
    /// aligns with a tz-aware one (a wall clock is not an instant). volas pairs by
    /// position and never re-aligns by label, so anything else is an error.
    #[doc(hidden)] pub fn require_aligned(&self, other: &Index) -> Result<()> {
        if let (IndexKind::Datetime(_, a), IndexKind::Datetime(_, b)) = (&self.kind, &other.kind) {
            if a.is_aware() != b.is_aware() {
                return Err(VolasError::Value(
                    "cannot align a tz-naive index with a tz-aware index; tz_localize the \
                     naive one first — one built from an aware frame's `.index` (its UTC \
                     instants) takes `.tz_localize('UTC').tz_convert(zone)`"
                        .into(),
                ));
            }
        }
        if self.label_eq(other) {
            Ok(())
        } else {
            Err(VolasError::Value(
                "operands have different indexes; volas aligns by position, not by label — \
                 reindex or slice them to a common index first"
                    .into(),
            ))
        }
    }

    /// The positions that sort the index by label (`sort_index`). Numeric kinds
    /// sort numerically, a string index lexicographically.
    #[doc(hidden)] pub fn argsort(&self, ascending: bool) -> Result<Vec<usize>> {
        let mut idx = crate::reserve_rows(self.len(), "row positions for index sorting")?;
        idx.extend(0..self.len());
        let cmp_dir = |o: std::cmp::Ordering| if ascending { o } else { o.reverse() };
        match &self.kind {
            IndexKind::Str(v) => idx.sort_unstable_by(|&a, &b| cmp_dir(v.get(a).cmp(v.get(b)))),
            IndexKind::Int64(v) | IndexKind::Datetime(v, _) => {
                idx.sort_unstable_by(|&a, &b| cmp_dir(v[a].cmp(&v[b])))
            }
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {
                if ascending != self.order.increasing {
                    idx.reverse();
                }
            }
        }
        Ok(idx)
    }

    /// Materialize the labels as a [`Column`] (for `reset_index`).
    #[doc(hidden)] pub fn to_column(&self) -> Result<Column> {
        Ok(match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => Column::i64(self.to_i64_labels()?),
            IndexKind::Int64(v) => Column::from_dense_i64_buffer(v.clone()),
            IndexKind::Datetime(v, _) => Column::from_dense_datetime_buffer(v.clone()),
            IndexKind::Str(v) => Column::from_dense_str_buffer(v.clone()),
        })
    }

    /// The append rule for an incoming row set's labels — the one
    /// predicate every append path checks before it writes anything:
    /// - a datetime index takes datetime rows only, of the same awareness (a tz-naive
    ///   wall clock is not an instant); aware rows of another zone are the same
    ///   instants, so they are kept in this index's zone. A `NaT` label is rejected:
    ///   a missing instant has no place in the order;
    /// - an integer index takes integer rows, or unlabelled (`RangeIndex`) rows, which
    ///   continue the labels from the last one (`last + 1`, ...) — checked, and never
    ///   onto a label the index already holds;
    /// - a `RangeIndex` takes unlabelled or integer rows; a string index string rows.
    ///
    /// The order of explicit labels (a datetime index only increases, an integer or
    /// string one stays unique) is checked by this owner's append admission plan.
    #[doc(hidden)] pub fn check_append(&self, other: &Index) -> Result<()> {
        use IndexKind::*;
        match (&self.kind, &other.kind) {
            (Range { .. }, Range { .. } | Int64(_) | IntRange(_))
            | (Int64(_) | IntRange(_), Int64(_) | IntRange(_))
            | (Str(_), Str(_)) => Ok(()),
            (Datetime(_, a), Datetime(_, b)) if a.is_aware() == b.is_aware() => Ok(()),
            (Int64(a), Range { start: 0, len: k }) => continuation(a, *k).map(drop),
            (IntRange(a), Range { start: 0, len: k }) => continuation_from(a.last(), *k).map(drop),
            (Int64(_) | IntRange(_), Range { .. }) => Ok(()),
            (mine, theirs) => Err(VolasError::Value(format!(
                "cannot append rows with a {} to a frame with a {}{}",
                if matches!(&other.kind, Range { start, .. } if *start != 0) { "integer index" } else { other.kind_text() },
                self.kind_text(),
                match (mine, theirs) {
                    (Datetime(..), Range { start: 0, .. }) => " — label the rows with their timestamps",
                    (Datetime(_, a), Datetime(..)) if a.is_aware() => {
                        " — tz_localize the rows to their zone first"
                    }
                    (Datetime(..), Datetime(..)) => " — tz_localize the frame first",
                    _ => "",
                }
            ))),
        }
    }

    /// Whether these are rows without labels of their own: a `RangeIndex` from 0 (a
    /// fresh frame's positions), which an append continues from the frame's last label.
    /// A `RangeIndex` starting later (a slice) carries its labels.
    #[doc(hidden)] pub fn is_unlabelled(&self) -> bool {
        matches!(self.kind, IndexKind::Range { start: 0, .. })
    }

    /// How the index kind reads in a message.
    fn kind_text(&self) -> &'static str {
        match &self.kind {
            IndexKind::Range { .. } => "RangeIndex",
            IndexKind::Int64(_) | IndexKind::IntRange(_) => "integer index",
            IndexKind::Datetime(_, tz) if tz.is_aware() => "tz-aware DatetimeIndex",
            IndexKind::Datetime(..) => "tz-naive DatetimeIndex",
            IndexKind::Str(_) => "string index",
        }
    }

    /// Extend in place by the labels of `other`, keeping this index's name and tz.
    /// Validates before mutating so on error the index is unchanged.
    /// # Errors: returns `Value`/`DType`/`Overflow`/`Memory` if `other` violates kind, timezone, ordering, or uniqueness rules.
    pub fn extend(&mut self, other: &Index) -> Result<()> {
        let plan = self.plan_append(other, AppendMode::Extend)?;
        let prepared = self.prepare_append(&plan)?;
        self.commit_append(plan, prepared);
        Ok(())
    }

    /// Reinterpret a naive `DatetimeIndex`'s wall clock as `tz` (or strip the
    /// timezone when `tz` is `None`), admitted against `budget`.
    #[doc(hidden)] pub fn tz_localize(&self, tz: Option<Tz>, budget: &mut crate::MemoryBudget) -> Result<Index> {
        let (values, cur) = match &self.kind {
            IndexKind::Datetime(v, cur) => (v, cur),
            _ => return Err(VolasError::DType("tz_localize requires a DatetimeIndex".into())),
        };
        let target = match tz {
            Some(_) if cur.is_aware() => {
                return Err(VolasError::DType(format!(
                    "index is already tz-aware ({}); use tz_convert",
                    cur.name()
                )));
            }
            Some(target) => target,
            None if !cur.is_aware() => return Ok(self.clone()),
            None => Tz::Naive,
        };
        let n = values.len();
        let bytes = (n as u128).saturating_mul(std::mem::size_of::<i64>() as u128);
        let mut scope = budget.scope();
        scope.charge_persistent(n, bytes, "tz_localize index")?;
        let shifted = target.localize_values(values, cur)?;
        let index = Index::new_in_budget(None, IndexKind::Datetime(shifted.into(), target), &scope)?
            .with_name(self.name.clone());
        scope.commit();
        Ok(index)
    }

    /// Change an aware `DatetimeIndex`'s display timezone without moving any instant.
    #[doc(hidden)] pub fn tz_convert(&self, tz: Tz) -> Result<Index> {
        match &self.kind {
            IndexKind::Datetime(_, cur) if cur.is_aware() => Ok(self.clone().with_tz(tz)),
            IndexKind::Datetime(..) => Err(VolasError::DType(
                "cannot tz_convert a tz-naive DatetimeIndex; use tz_localize to anchor it first".into(),
            )),
            _ => Err(VolasError::DType("tz_convert requires a DatetimeIndex".into())),
        }
    }

    /// Position of the first label equal to `label` among the positions `rows` (a
    /// window's retained or visible rows). `None` when none there has it, or the kinds
    /// differ. Searched by the stored [`LabelOrder`]: O(log rows) over ordered labels
    /// (a time series), a scan over unordered ones — never a copy of the labels.
    #[doc(hidden)] pub fn position_in(&self, label: &Label, rows: std::ops::Range<usize>) -> Option<usize> {
        let first = rows.start;
        match (&self.kind, label) {
            (IndexKind::Range { start, len }, Label::I64(v)) => {
                let at = usize::try_from(v.checked_sub(*start)?).ok()?;
                return (at < *len).then_some(at).filter(|p| rows.contains(p));
            }
            (IndexKind::IntRange(labels), Label::I64(v)) => {
                return labels.position(*v).filter(|p| rows.contains(p));
            }
            (IndexKind::Int64(vs) | IndexKind::Datetime(vs, _), Label::I64(v)) => {
                self.order.find(vs.get(rows)?, v)
            }
            (IndexKind::Str(vs), Label::Str(s)) => {
                self.order.find(&vs.cells().range(rows)?, s.as_str())
            }
            _ => None,
        }
        .map(|p| p + first)
    }

    /// Position of the first label exactly equal to `label` ([`position_in`](Self::position_in)
    /// every row). Returns `None` if the label's kind does not match the index's kind.
    #[doc(hidden)] pub fn position_of(&self, label: &Label) -> Option<usize> {
        self.position_in(label, 0..self.len())
    }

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
    #[doc(hidden)] pub fn label_slice(
        &self,
        lo: Option<&SliceBound>,
        hi: Option<&SliceBound>,
    ) -> Result<(usize, usize)> {
        match &self.kind {
            IndexKind::Range { start: first, len } => {
                let (lo, hi) = (i64_bound(lo, "a range")?, i64_bound(hi, "a range")?);
                // the labels are first..first + len, at positions 0..len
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
fn increasing_bounds<R: LabelRun + ?Sized>(labels: &R, lo: Option<&R::Label>, hi: Option<&R::Label>) -> (usize, usize) {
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

/// The single label-invariant owner, used by every explicit constructor.
fn validate_labels(kind: &IndexKind, budget: &crate::MemoryBudget) -> Result<LabelOrder> {
    match kind {
        IndexKind::Datetime(labels, _) => {
            if labels.first() == Some(&NAT) || labels.windows(2).any(|w| w[1] == NAT || w[0] >= w[1]) {
                return invalid_datetime_labels(labels, budget);
            }
            Ok(LabelOrder::ascending(labels.len()))
        }
        IndexKind::Int64(labels) => require_unique_labels(labels.as_slice(), "int64", budget),
        IndexKind::IntRange(labels) => Ok(labels.order()),
        IndexKind::Str(labels) => require_unique_labels(&labels.cells(), "str", budget),
        IndexKind::Range { start, len } => {
            validate_range(*start, *len)?;
            Ok(LabelOrder::ascending(*len))
        }
    }
}

/// The range invariant shared by explicit construction and append plans.
#[inline]
fn validate_range(start: i64, len: usize) -> Result<()> {
    admit_rows(len)?;
    // an admitted length's last offset is an int64 (`MAX_ROWS < i64::MAX`)
    if len > 0 && start.checked_add((len - 1) as i64).is_none() {
        return Err(range_overflow());
    }
    Ok(())
}

/// Keep allocation and error construction out of positional factories and steps.
#[cold]
#[inline(never)]
fn range_overflow() -> VolasError { VolasError::Overflow("range index labels overflow int64".into()) }

/// Detailed failures stay off the valid, single-pass datetime construction path.
#[cold]
#[inline(never)]
fn invalid_datetime_labels(labels: &[i64], budget: &crate::MemoryBudget) -> Result<LabelOrder> {
    if labels.contains(&NAT) {
        return Err(VolasError::Value(
            "a DatetimeIndex must be without NaT; drop or fill the missing index timestamps first".into()));
    }
    require_unique_labels(labels, "datetime", budget)?;
    Err(datetime_order_error())
}

fn datetime_order_error() -> VolasError {
    VolasError::Value("a DatetimeIndex must be strictly increasing (monotonic, time-sorted); sort the rows by time first".into())
}

fn duplicate_label_error(kind: &str) -> VolasError {
    VolasError::Value(format!("cannot use a {kind} column with duplicate labels as an index (label access assumes unique labels)"))
}

/// Reject building an index from a column that carries `volas.NA`: with no
/// missing-label representation for `int64` / `str`, the NA's physical
/// placeholder (`0` / `""`) would become an ordinary, lookup-matchable label.
fn require_no_missing_labels(col: &Column, kind: &str) -> Result<()> {
    if col.null_count() > 0 {
        return Err(VolasError::Value(format!(
            "cannot use a {kind} column containing volas.NA as an index (a missing \
             label has no {kind} representation); drop or fill the NA rows first"
        )));
    }
    Ok(())
}

/// Label access assumes unique labels (a duplicate-label
/// index makes `.loc[label]` ill-defined (one row or many?), so it is rejected
/// at creation — the same creation-time guard as the NA-label rule above.
fn require_unique_labels<R: LabelRun + ?Sized>(labels: &R, kind: &str,
    budget: &crate::MemoryBudget,
) -> Result<LabelOrder> {
    if labels.strictly(true) {
        // The same pass proves uniqueness and order for an increasing index.
        return Ok(LabelOrder { increasing: true, decreasing: labels.count() <= 1 });
    }
    unique_unordered_labels_in_budget(labels, kind, budget)
}

#[cfg(test)]
fn unique_unordered_labels<R: LabelRun + ?Sized>(labels: &R, kind: &str) -> Result<LabelOrder> {
    unique_unordered_labels_in_budget(labels, kind, &crate::MemoryBudget::host_default())
}

/// Strictly decreasing labels also prove uniqueness without a set. Only
/// unordered labels need hashing, admitted against `budget` and reserved
/// fallibly in progressive chunks so early duplicates avoid full preallocation.
#[cold]
#[inline(never)]
fn unique_unordered_labels_in_budget<R: LabelRun + ?Sized>(
    labels: &R,
    kind: &str,
    budget: &crate::MemoryBudget,
) -> Result<LabelOrder> {
    if labels.strictly(false) {
        return Ok(LabelOrder { increasing: labels.count() <= 1, decreasing: true });
    }
    let total = labels.count();
    let bytes = crate::materialization::hashtable_bytes(total, size_of::<&R::Label>());
    budget.check_transient(total, bytes, "index label uniqueness table")?;
    let mut seen = crate::SeededHashSet::default();
    crate::grow_hashset_in_budget(budget, &mut seen, total, "index label uniqueness table")?;
    for i in 0..total {
        let label = labels.at(i);
        if seen.len() == seen.capacity() {
            crate::grow_hashset_in_budget(
                budget,
                &mut seen, total, "index label uniqueness table",
            )?;
        }
        if !seen.insert(label) {
            return Err(duplicate_label_error(kind));
        }
    }
    Ok(LabelOrder::NONE)
}

/// The first label `k` unlabelled rows take after the integer labels `labels`
/// (`last + 1`, or 0 after none), with checked arithmetic over the continued labels
/// `next ..= next + k - 1`. Whether one of them is already held is the frame's rule
/// over the rows it retains ([`Index::continuation_clash`]). No rows (`k == 0`) take
/// no label.
fn continuation(labels: &[i64], k: usize) -> Result<i64> {
    continuation_from(labels.last().copied(), k)
}

fn continuation_from(last: Option<i64>, k: usize) -> Result<i64> {
    let overflow = || {
        VolasError::Overflow(format!(
            "cannot continue the integer index past {} with {k} unlabelled rows",
            last.unwrap_or(0)
        ))
    };
    let next = match last {
        Some(last) if k > 0 => last.checked_add(1).ok_or_else(overflow)?,
        Some(last) => return Ok(last), // no rows: nothing continues
        None => 0,
    };
    let Some(span) = k.checked_sub(1) else { return Ok(next);
    };
    i64::try_from(span).ok().and_then(|s| next.checked_add(s)).ok_or_else(overflow)?;
    Ok(next)
}

#[cfg(test)] mod tests_order;
#[cfg(test)] mod tests;
#[cfg(test)] mod tests_invariants;
#[cfg(test)] mod tests_cost;
