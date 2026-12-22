//! Row landing helpers for [`DataFrame`] appends, last-row replacements, and
//! forming-row folds.

use crate::column::Column;
use crate::index::{AppendPlan, RowPlan};

use super::admit_prepare::PreparedFrameIndex;
use super::DataFrame;

impl DataFrame {
    /// Consume the Column and Index owners' capacity preparation without allocating.
    pub(super) fn land_rows(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: RowPlan<'_>,
        index: PreparedFrameIndex,
    ) {
        let added = plan.appended();
        match plan {
            RowPlan::Range(step) => {
                if let PreparedFrameIndex::Range(staged) = index {
                    if let Some(staged) = staged {
                        self.index = staged;
                    }
                    self.index
                        .get_mut()
                        .expect("prepared index is unique")
                        .apply_range_step(step);
                }
                self.push_columns::<0>(rows, leads, added);
            }
            RowPlan::Replacement(_) => {
                self.write_last_row(rows, 0, leads);
                for col in &mut self.columns {
                    col.finish_growth();
                }
                #[cfg(debug_assertions)]
                self.debug_check();
            }
            RowPlan::Append(tail) => {
                let plan = tail.into_plan();
                if plan.replaces() {
                    self.write_last_row(rows, 0, leads);
                    self.commit_prepared_plan::<1>(rows, leads, plan, index);
                } else {
                    self.commit_prepared_plan::<0>(rows, leads, plan, index);
                }
            }
        }
    }

    fn commit_prepared_plan<const START: usize>(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: AppendPlan<'_>,
        index: PreparedFrameIndex,
    ) {
        let added = plan.appended();
        match index {
            PreparedFrameIndex::Unchanged => {}
            PreparedFrameIndex::InPlace(prepared) => {
                self.index
                    .get_mut()
                    .expect("prepared index is unique")
                    .commit_append(plan, prepared);
            }
            PreparedFrameIndex::Staged(staged, prepared) => {
                self.index = staged;
                self.index
                    .get_mut()
                    .expect("staged index is unique")
                    .commit_append(plan, prepared);
            }
            PreparedFrameIndex::Range(_) => unreachable!("range step commits through RowPlan::Range"), // LCOV_EXCL_LINE
        }
        self.push_columns::<START>(rows, leads, added);
    }

    fn push_columns<const START: usize>(&mut self, rows: &DataFrame, leads: bool, oh: usize) {
        if leads {
            let w = rows.width();
            for (dst, src) in self.columns.iter_mut().zip(&rows.columns) {
                if START == 0 {
                    dst.append_whole(src.whole());
                } else {
                    dst.append_from::<START>(src);
                }
            }
            for pos in w..self.names().len() {
                self.pad_rows(pos, oh);
            }
        } else {
            for pos in 0..self.schema.names.len() {
                let n = &self.schema.names[pos];
                match rows.column_pos(n) {
                    Some(j) => {
                        if START == 0 {
                            self.columns[pos].append_whole(rows.columns[j].whole());
                        } else {
                            self.columns[pos].append_from::<START>(&rows.columns[j]);
                        }
                    }
                    None => self.pad_rows(pos, oh),
                }
            }
        }
        self.height += oh;
        #[cfg(debug_assertions)]
        self.debug_check();
    }

    /// Whether `rows` carries this frame's leading columns, in order.
    pub(super) fn leads_with(&self, rows: &DataFrame) -> bool {
        rows.width() <= self.width() && self.names()[..rows.width()] == rows.names()[..]
    }

    /// Grow the column at `pos` by `n` missing rows.
    fn pad_rows(&mut self, pos: usize, n: usize) {
        self.columns[pos].append_na(n);
    }

    /// `src`'s column for this frame's column `pos` (named `name`): positional when
    /// `src` carries this frame's leading columns (`leads`), else looked up by name.
    pub(super) fn source_of(name: &str, pos: usize, src: &DataFrame, leads: bool) -> Option<usize> {
        match leads {
            true => (pos < src.width()).then_some(pos),
            false => src.column_pos(name),
        }
    }

    fn write_last_row(&mut self, src: &DataFrame, src_row: usize, leads: bool) {
        self.write_last_row_with(|pos, name| {
            Self::source_of(name, pos, src, leads).map(|j| (&src.columns[j], src_row))
        });
    }

    fn write_last_row_with<'a>(&mut self, source: impl Fn(usize, &str) -> Option<(&'a Column, usize)>) {
        let last = self.height - 1;
        for pos in 0..self.columns.len() {
            let dst = &mut self.columns[pos];
            match source(pos, &self.schema.names[pos]) {
                Some((column, row)) => dst.set_last_from_admitted(last, column, row),
                None => dst.set_last_na_admitted(last),
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_admit.rs"]
mod tests;
