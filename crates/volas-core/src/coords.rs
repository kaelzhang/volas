//! Transparent leaf coordinate types shared across volas crates.

/// Zero-based physical row position in a stored column or frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PhysicalRow(pub usize);

impl PhysicalRow {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

/// Zero-based column position in a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ColPos(pub usize);

/// UTC instant in nanoseconds since the Unix epoch (`i64::MIN` is `NaT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct InstantNs(pub i64);
