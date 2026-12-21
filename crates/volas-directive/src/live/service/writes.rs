//! Forming-bar attachment and transactional write operations on [`LiveFrame`].

use volas_core::budget::{try_alloc_exact_vec, BudgetArg, MemoryBudget};
use volas_core::{CastTarget, CellWrite, Column, DataFrame, IndexKind, VolasError};
use volas_time::{AggSpec, FormingBar, FormingEdit, TimeFrame};

use super::super::coords::VisRow;
use super::super::transaction::FrameTransaction;
use super::super::{namespace, LiveConflict, LiveFrame, ServiceError};

impl LiveFrame {
    pub fn with_forming_bar(
        frame: DataFrame,
        forming: FormingBar,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<Self, ServiceError> {
        let mut budget = budget.ar7_budget(); // M26 compat
        let mut live = Self::new_funded(frame, &budget)?;
        forming.validate_against(live.frame())?;
        let forming = forming.try_clone(&mut budget)?;
        live.forming = Some(Box::new(forming));
        Ok(live)
    }

    pub fn attach_forming_bar(
        &mut self,
        interval: TimeFrame,
        spec: AggSpec,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), ServiceError> {
        let mut budget = budget.ar7_budget(); // M26 compat
        let ledger_id = budget.ledger_id();
        let leases = self.admit_on(&budget, "attach forming bar")?;
        let data = self.data_frame_funded(&budget)?;
        let forming = FormingBar::seeded(interval, spec, &data, &mut budget)?;
        let mut typed_frame = None;
        if self.height() == 0 {
            let needs_retype = self
                .frame
                .names()
                .iter()
                .zip(self.frame.columns())
                .any(|(name, col)| {
                    !self.is_computed(name)
                        && forming.spec().op_for(name).result_dtype(col.dtype()) != col.dtype()
                });
            if needs_retype {
                let mut cloned = self.frame.try_clone_funded(&budget)?;
                for pos in 0..cloned.width() {
                    let name = &self.frame.names()[pos];
                    if self.is_computed(name) {
                        continue;
                    }
                    let col = &self.frame.columns()[pos];
                    let target = forming.spec().op_for(name).result_dtype(col.dtype());
                    if target != col.dtype() {
                        let empty = col.astype_funded(CastTarget::DType(target), &budget)?;
                        cloned.replace_column_at(pos, empty)?;
                    }
                }
                typed_frame = Some(cloned);
            }
        }
        drop(data);
        if let Some(frame) = typed_frame {
            self.frame = frame;
        }
        self.forming = Some(Box::new(forming));
        self.serving_leases.set(ledger_id, leases)?;
        Ok(())
    }

    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_deref()
    }

    pub fn append_rows(
        &mut self,
        rows: &DataFrame,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), ServiceError> {
        let mut budget = budget.ar7_budget(); // M26 compat
        self.check_data_rows(rows)?;
        let Some(mut forming) = self.forming.take() else {
            return self
                .append_physical_rows(rows, &budget)
                .map_err(|error| self.append_error(error));
        };
        let tz = match self.frame.index().kind() {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => rows.index().tz(),
        };
        let index_name = self.frame.index().name().map(str::to_owned);
        let result = (|| {
            let transition = forming.prepare(
                FormingEdit::Append {
                    fine: rows,
                    tz: &tz,
                    index_name: index_name.as_deref(),
                },
                |name, value| self.check_history_integer(name, value),
                &mut budget,
            )?;
            if let Some(folded) = transition.rows() {
                self.append_physical_folded(folded, transition.replaces_last(), &budget)
                    .map_err(|error| self.append_error(error))?;
            }
            transition.land();
            Ok(())
        })();
        self.forming = Some(forming);
        result
    }

    pub fn append_folded(
        &mut self,
        rows: &DataFrame,
        replace_last: bool,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), ServiceError> {
        let mut budget = budget.ar7_budget(); // M26 compat
        self.check_data_rows(rows)?;
        if self.forming.is_none() {
            return self
                .append_physical_folded(rows, replace_last, &budget)
                .map_err(|error| self.append_error(error));
        }
        if rows.height() == 0 {
            return Ok(());
        }
        let forming_label = self
            .height()
            .checked_sub(1)
            .map(|last| self.frame.index().label_at(last));
        if forming_label.is_some()
            && (forming_label == Some(rows.index().label_at(0))) != replace_last
        {
            return Err(VolasError::Index(
                "folded append does not match the forming row label and replacement mode".into(),
            )
            .into());
        }
        let mut tx = FrameTransaction::begin(self, &budget)?;
        let append_res = tx
            .candidate_mut()
            .append_physical_folded(rows, replace_last, &budget);
        if let Err(error) = append_res {
            return Err(tx.target().append_error(error));
        }
        tx.candidate_mut().forming =
            if rows.height() == 1 && replace_last && forming_label.is_some() {
                tx.target()
                    .follow_forming(tx.candidate(), &budget)?
                    .map(Box::new)
            } else {
                let data = tx.candidate().data_frame_funded(&budget)?;
                let forming = tx.target().forming.as_ref().expect("forming bar checked");
                Some(Box::new(forming.reseeded(&data, &mut budget)?))
            };
        let _ = tx.publish();
        Ok(())
    }

    fn append_error(&self, error: VolasError) -> ServiceError {
        let margin_start = self
            .window()
            .map_or(0, |w| self.frame.height().saturating_sub(w.window_and_margin()));
        let visible_start = self.visible_view().phys_start().as_usize();
        match error {
            VolasError::DuplicateIndexLabel { label, position }
                if (margin_start..visible_start).contains(&position) =>
            {
                ServiceError::Conflict(LiveConflict::RetainedLabel { label })
            }
            error => ServiceError::Core(error),
        }
    }

    pub fn admit_assignment(
        &self,
        introduced: &[&str],
        adds_rows: bool,
    ) -> std::result::Result<(), ServiceError> {
        if adds_rows
            && (self.forming.is_some()
                || (self.window().is_some()
                    && !matches!(self.frame.index().kind(), IndexKind::Range { .. })))
        {
            return Err(VolasError::Value(
                "cannot add rows by assigning a column to this empty frame; append rows with a matching index"
                    .into(),
            )
            .into());
        }
        namespace::check_introduced_columns(self, introduced)
    }

    pub fn assign_column(
        &mut self,
        name: &str,
        values: Column,
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), ServiceError> {
        let budget = budget.ar7_budget(); // M26 compat
        let converts_cached_column = self.is_computed(name);
        let names = [name];
        let introduced = if converts_cached_column || !self.frame.has_column(name) {
            &names[..]
        } else {
            &[]
        };
        let adds_rows = self.height() == 0 && self.width() == 0 && !values.is_empty();
        self.admit_assignment(introduced, adds_rows)?;
        let mut tx = FrameTransaction::begin(self, &budget)?;
        let (col, protected_rows) = tx
            .candidate()
            .prepare_whole_column_funded(name, values, &budget)?;
        tx.candidate_mut()
            .stage_data_column(name, col, protected_rows, &budget)?;
        tx.candidate_mut().prune_window_declarations();
        tx.candidate_mut().observe_warmup(&budget);
        if adds_rows {
            if let Some(keep) = tx
                .candidate()
                .window()
                .and_then(|window| window.compaction_keep(tx.candidate().height()))
            {
                tx.candidate_mut().compact_to_in(keep, &budget)?;
            }
        }
        let followed = tx.target().follow_forming(tx.candidate(), &budget)?;
        tx.candidate_mut().forming = followed.map(Box::new);
        let _ = tx.publish();
        Ok(())
    }

    fn follow_forming(
        &self,
        next: &Self,
        budget: &MemoryBudget,
    ) -> std::result::Result<Option<FormingBar>, ServiceError> {
        let Some(forming) = self.forming.as_ref() else {
            return Ok(None);
        };
        let before = self
            .height()
            .checked_sub(1)
            .map(|row| self.data_slice_funded(row, row + 1, budget))
            .transpose()?;
        let after = next
            .height()
            .checked_sub(1)
            .map(|row| next.data_slice_funded(row, row + 1, budget))
            .transpose()?;
        let empty_next = if next.height() == 0 {
            Some(next.data_slice_funded(0, 0, budget)?)
        } else {
            None
        };
        let mut b = budget.clone();
        let mut next_forming = forming.try_clone(&mut b)?;
        next_forming
            .prepare(
                FormingEdit::Follow {
                    before: before.as_ref(),
                    after: after.as_ref(),
                    empty_next: empty_next.as_ref(),
                },
                |name, value| next.check_history_integer(name, value),
                &mut b,
            )?
            .land();
        Ok(Some(next_forming))
    }

    pub fn clear_forming_bar(&mut self) {
        self.forming = None;
    }

    pub fn write_cells(
        &mut self,
        writes: &[CellWrite],
        budget: &mut impl BudgetArg,
    ) -> std::result::Result<(), ServiceError> {
        let budget = budget.ar7_budget(); // M26 compat
        let view = self.visible_view();
        let len = view.height();
        let mut res = budget.try_reserve(0, "visible cell writes")?;
        let mut introduced =
            try_alloc_exact_vec::<&str>(writes.len(), &mut res, "visible cell writes")?;
        let mut physical =
            try_alloc_exact_vec::<CellWrite>(writes.len(), &mut res, "visible cell writes")?;
        for write in writes {
            let name = self.frame.names().get(write.col).ok_or_else(|| {
                VolasError::Shape(format!(
                    "cell write column {} is outside the frame",
                    write.col
                ))
            })?;
            if write.rows.is_empty() {
                continue;
            }
            if self.is_computed(name) && !introduced.contains(&name.as_str()) {
                introduced.push(name.as_str());
            }
            let mut rows =
                try_alloc_exact_vec::<usize>(write.rows.len(), &mut res, "visible cell writes")?;
            for &row in &write.rows {
                volas_core::bounds::check_pos(row, len, "row")?;
                let phys = view
                    .resolve_visible_row(VisRow(row))
                    .ok_or_else(|| VolasError::Index("row write is out of bounds".into()))?;
                rows.push(phys.as_usize());
            }
            physical.push(CellWrite {
                col: write.col,
                rows,
                values: write.values.clone(),
            });
        }
        let admit_res = self.admit_assignment(&introduced, false);
        let had_introduced = !introduced.is_empty();
        drop(introduced);
        if let Err(err) = admit_res {
            drop(physical);
            drop(res);
            return Err(err);
        }
        if physical.is_empty() {
            drop(physical);
            drop(res);
            return Ok(());
        }
        let follows = self.forming.is_some()
            && (had_introduced
                || self
                    .height()
                    .checked_sub(1)
                    .is_some_and(|row| self.may_change_data_row(&physical, row)));
        let apply_res = if !follows && self.window.is_none() {
            self.apply_cell_writes(&physical, &budget).map_err(Into::into)
        } else {
            (|| -> std::result::Result<(), ServiceError> {
                let mut tx = FrameTransaction::begin(self, &budget)?;
                tx.candidate_mut().apply_cell_writes(&physical, &budget)?;
                tx.candidate_mut().prune_window_declarations();
                tx.candidate_mut().observe_warmup(&budget);
                if follows {
                    let followed = tx.target().follow_forming(tx.candidate(), &budget)?;
                    tx.candidate_mut().forming = followed.map(Box::new);
                }
                let _ = tx.publish();
                Ok(())
            })()
        };
        drop(physical);
        drop(res);
        apply_res
    }
}
