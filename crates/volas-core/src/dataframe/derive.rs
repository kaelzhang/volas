//! Convenience derivations on [`DataFrame`] backed by AR7 `*_funded` kernels.

use crate::budget::{MemoryBudget, MemoryHold};
use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{Index, IndexKind};

use super::DataFrame;

impl DataFrame {
    // If the selected step does not fit i64, the label buffer must be
    // materialized inside the same budgeted gather as the columns.
    pub(super) fn strided_index_without_label_storage(
        &self,
        stride: crate::index::RowStride,
    ) -> Result<Option<Index>> {
        let Some((_, step, _)) = self.index.range_parameters() else {
            return Ok(None);
        };
        let mut positions = stride.iter();
        if let (Some(first), Some(second)) = (positions.next(), positions.next()) {
            let step = (second as i128 - first as i128) * i128::from(step);
            if i64::try_from(step).is_err() {
                return Ok(None);
            }
        }
        self.index.strided_range(stride)
    }

    /// Build a new frame over this frame's column names and index holding freshly
    /// transformed or cast `columns`.
    #[doc(hidden)]
    pub fn derive_new_series_columns(&self, columns: Vec<Column>) -> Result<DataFrame> {
        self.same_schema_funded(
            columns,
            MemoryHold::empty(),
            self.index.clone(),
            &MemoryBudget::tracked(),
        )
    }

    /// Remove the named columns, ignoring absent names.
    #[doc(hidden)]
    pub fn drop_columns(&self, names: &[String]) -> Result<DataFrame> {
        let mut dropped = vec![false; self.names().len()];
        for name in names {
            if let Some(pos) = self.column_pos(name) {
                dropped[pos] = true;
            }
        }
        let keep: Vec<String> = self
            .names()
            .iter()
            .enumerate()
            .filter(|&(i, _)| !dropped[i])
            .map(|(_, n)| n.clone())
            .collect();
        self.project_funded(&keep, 0, self.height, &MemoryBudget::tracked())
    }

    /// Re-label the frame by `labels` (one per row; a datetime column's labels in
    /// zone `tz`, the index named `name`).
    #[doc(hidden)]
    pub fn with_labels(
        &self,
        labels: &Column,
        tz: crate::tz::Tz,
        name: Option<String>,
    ) -> Result<DataFrame> {
        if labels.len() != self.height {
            return Err(VolasError::Shape(format!(
                "index length {} != frame height {}",
                labels.len(),
                self.height
            )));
        }
        let index = Index::from_column_tz_funded(labels, tz, &MemoryBudget::tracked())?
            .with_name(name);
        self.reindexed(index)
    }

    /// Change the DatetimeIndex's **display / matching** timezone without moving any
    /// instant (pandas `tz_convert`).
    #[doc(hidden)]
    pub fn tz_convert(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        self.reindexed(self.index.tz_convert(tz)?)
    }

    /// Tag the DatetimeIndex's zone directly, without the naive-axis guard of
    /// [`Self::tz_convert`] — for importers (`from_pandas`).
    #[doc(hidden)]
    pub fn set_index_tz(&self, tz: crate::tz::Tz) -> Result<DataFrame> {
        match self.index.kind() {
            IndexKind::Datetime(..) => self.reindexed((*self.index).clone().with_tz(tz)),
            _ => Err(VolasError::DType(
                "set_index_tz requires a DatetimeIndex".into(),
            )),
        }
    }

    fn reindexed(&self, index: Index) -> Result<DataFrame> {
        let budget = MemoryBudget::tracked();
        let shared_index = crate::index::SharedIndex::try_new_funded(index)?;
        let mut res = budget.try_reserve(0, "frame columns")?;
        let (columns, cols_hold) =
            super::funded::clone_columns_funded(&self.columns, &mut res, "frame columns")?;
        self.same_schema_funded(columns, cols_hold, shared_index, &budget)
    }
}
