//! Typed row spans, observation counts, and window extents for compute kernels.

/// Position span measured in row slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RowSpan(pub usize);

impl RowSpan {
    /// Return the raw number of row slots.
    #[inline]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Count of present observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ObsCount(pub usize);

impl ObsCount {
    /// Return the raw observation count.
    #[inline]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Trailing window extent: either a fixed row span or an expanding prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSpan {
    Fixed(RowSpan),
    Expanding,
}

impl WindowSpan {
    /// Return the fixed row span, or `None` when expanding.
    #[inline]
    pub const fn fixed(self) -> Option<RowSpan> {
        match self {
            Self::Fixed(span) => Some(span),
            Self::Expanding => None,
        }
    }
}
