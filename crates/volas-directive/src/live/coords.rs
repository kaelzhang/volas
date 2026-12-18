//! Typed row coordinates (`AbsRow`, `PhysRow`, `VisRow`, `AbsRange`) and the
//! read-only visible window view ([`VisibleView`]) owning all coordinate space
//! conversions for [`super::LiveFrame`].

use std::ops::Range;

use volas_core::{DataFrame, MemoryBudget, Result, SliceMode};

/// Absolute row coordinate across the full logical history of a [`super::LiveFrame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct AbsRow(pub usize);

/// Physical row coordinate inside a [`DataFrame`]'s backing columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PhysRow(pub usize);

/// Visible row coordinate inside a [`VisibleView`] (`0..visible_len`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct VisRow(pub usize);

/// Half-open absolute row range `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbsRange {
    pub start: AbsRow,
    pub end: AbsRow,
}

impl AbsRow {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }

    #[inline]
    pub const fn checked_add(self, offset: usize) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn checked_sub(self, offset: usize) -> Option<Self> {
        match self.0.checked_sub(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn saturating_sub(self, offset: usize) -> Self {
        Self(self.0.saturating_sub(offset))
    }

    #[inline]
    pub const fn to_phys(self, origin: AbsRow) -> Option<PhysRow> {
        match self.0.checked_sub(origin.0) {
            Some(v) => Some(PhysRow(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn distance_from(self, earlier: AbsRow) -> Option<usize> {
        self.0.checked_sub(earlier.0)
    }

    #[inline]
    pub const fn to_core_physical(self) -> volas_core::PhysicalRow {
        volas_core::PhysicalRow(self.0)
    }
}

impl PhysRow {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }

    #[inline]
    pub const fn checked_add(self, offset: usize) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn saturating_sub(self, offset: usize) -> Self {
        Self(self.0.saturating_sub(offset))
    }

    #[inline]
    pub const fn to_abs(self, origin: AbsRow) -> Option<AbsRow> {
        origin.checked_add(self.0)
    }
}

impl VisRow {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl AbsRange {
    #[inline]
    pub const fn new(start: AbsRow, end: AbsRow) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn len(self) -> usize {
        self.end.0.saturating_sub(self.start.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start.0 >= self.end.0
    }

    #[inline]
    pub const fn contains(self, row: AbsRow) -> bool {
        row.0 >= self.start.0 && row.0 < self.end.0
    }

    #[inline]
    pub const fn into_usize_range(self) -> Range<usize> {
        self.start.0..self.end.0
    }

    #[inline]
    pub const fn from_usize_range(range: Range<usize>) -> Self {
        Self {
            start: AbsRow(range.start),
            end: AbsRow(range.end),
        }
    }
}

/// Read-only visible window view over a [`super::LiveFrame`].
///
/// All visible-to-physical coordinate translations go through this type;
/// raw physical offsets are never exposed to external callers.
#[derive(Clone, Copy, Debug)]
pub struct VisibleView<'a> {
    frame: &'a DataFrame,
    phys_start: PhysRow,
    visible_len: usize,
    origin: AbsRow,
}

impl<'a> VisibleView<'a> {
    #[inline]
    pub(crate) fn new(
        frame: &'a DataFrame,
        phys_start: PhysRow,
        visible_len: usize,
        origin: AbsRow,
    ) -> Self {
        Self {
            frame,
            phys_start,
            visible_len,
            origin,
        }
    }

    /// Number of visible rows exposed by this view.
    #[inline]
    pub fn height(&self) -> usize {
        self.visible_len
    }

    /// Number of columns in the underlying frame.
    #[inline]
    pub fn width(&self) -> usize {
        self.frame.width()
    }

    /// Absolute coordinate of visible row 0.
    #[inline]
    pub fn origin(&self) -> AbsRow {
        self.origin
    }

    /// Whether this view exposes zero visible rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.visible_len == 0
    }

    /// Borrow the underlying physical [`DataFrame`] for column metadata / schema
    /// inspection only; does not expose the visible window's physical offset.
    #[inline]
    pub fn physical_frame(&self) -> &'a DataFrame {
        self.frame
    }

    /// Map a visible row coordinate `row` to its physical row coordinate, or
    /// `None` if `row` is outside `0..self.height()`.
    #[inline]
    pub fn resolve_visible_row(&self, row: VisRow) -> Option<PhysRow> {
        (row.0 < self.visible_len).then(|| PhysRow(self.phys_start.0 + row.0))
    }

    /// Map a visible row slice `[start, start + len)` to its physical row range,
    /// or `None` if the slice overflows or exceeds `self.height()`.
    #[inline]
    pub fn resolve_visible_slice(&self, start: VisRow, len: usize) -> Option<Range<PhysRow>> {
        let end = start.0.checked_add(len)?;
        (end <= self.visible_len)
            .then(|| PhysRow(self.phys_start.0 + start.0)..PhysRow(self.phys_start.0 + end))
    }

    /// Materialize the visible window as a read-only [`DataFrame`] slice charged
    /// to `budget`.
    pub fn slice_frame_in(&self, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.frame.slice_rows_in_budget(
            self.phys_start.0,
            self.phys_start.0 + self.visible_len,
            SliceMode::ReadOnly,
            budget,
        )
    }

    #[inline]
    pub(crate) fn phys_start(&self) -> PhysRow {
        self.phys_start
    }

    #[inline]
    pub(crate) fn phys_range(&self) -> Range<usize> {
        self.phys_start.0..(self.phys_start.0 + self.visible_len)
    }

    #[inline]
    pub(crate) fn is_full_physical_frame(&self) -> bool {
        self.phys_start.0 == 0 && self.visible_len == self.frame.height()
    }
}
