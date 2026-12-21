//! Prepared index state and staged column installation for AR7 [`DataFrame`]
//! row appends and replacements.

use crate::index::{PreparedIndex, SharedIndex};

use super::DataFrame;

/// Prepared index state for a frame row transaction: either unchanged, an
/// in-place reservation, or a staged `SharedIndex` copy swapped only at commit.
pub(super) enum PreparedFrameIndex {
    Unchanged,
    Range(Option<SharedIndex>),
    InPlace(PreparedIndex),
    Staged(SharedIndex, PreparedIndex),
}

impl DataFrame {
    pub(super) fn install_staged_columns(&mut self, staged: Vec<(usize, crate::Column)>) {
        for (pos, column) in staged {
            self.columns[pos] = column;
        }
    }
}
