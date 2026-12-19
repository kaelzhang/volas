//! Row selections and schema edits determine which history the result can continue.

use std::collections::HashMap;
use std::ops::Range;

use volas_core::index::{RowSelection as CoreSelection, RowStride};
use volas_core::{CastTarget, DataFrame, MemoryBudget, VolasError, Tz};
use volas_time::{AggSpec, Cumulator, TimeFrame};

use super::coords::VisRow;
use super::{LiveConflict, LiveFrame, ServiceError};

pub enum RowSelection<'a> {
    Contiguous(std::ops::Range<usize>),
    Strided(RowStride),
    Positions(&'a [usize]),
}

pub enum FrameEdit<'a> {
    DropColumns(&'a [&'a str]),
    RenameColumns(&'a [(String, String)]),
    SetIndex(&'a str),
    ResetIndex { label: Option<&'a str> },
    Rezone(Tz),
    Localize(Option<Tz>),
    CastColumns(&'a [(String, CastTarget<'a>)]),
    CastColumnsWithRole(&'a [(String, CastTarget<'a>)], &'static str),
}

impl LiveFrame {
    /// Slice physical rows. A slice ending at the open bar keeps its raw period.
    pub fn slice_rows(
        &self, start: usize, end: usize, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut next = self.slice_rows_core(start, end, volas_core::SliceMode::ReadOnly, budget)?;
        if let Some(forming) = self.forming.as_ref() {
            next.forming = if next.height() != 0 && end >= self.height() {
                Some(Box::new(forming.try_clone(budget)?))
            } else {
                let data = next.data_frame_in_budget(budget)?;
                forming.relabelled(&data, budget)?.map(Box::new)
            };
        }
        Ok(next)
    }

    pub fn select_rows(
        &self, selection: RowSelection<'_>, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let view = self.visible_view();
        let len = view.height();
        let check_range = |range: Range<usize>| {
            if range.start > range.end {
                return Err(VolasError::Index("row selection is out of bounds".into()));
            }
            let phys = view
                .resolve_visible_slice(VisRow(range.start), range.end - range.start)
                .ok_or_else(|| VolasError::Index("row selection is out of bounds".into()))?;
            Ok((phys.start.as_usize(), phys.end.as_usize()))
        };
        let selection = match selection {
            RowSelection::Contiguous(range) => {
                let (start, end) = check_range(range)?;
                let mut next = self.slice_rows(start, end, budget)?;
                next.window = None;
                return Ok(next);
            }
            RowSelection::Strided(stride) => {
                let (first, count, step) = stride.parts();
                if step == 0 {
                    return Err(VolasError::Value("row stride cannot be zero".into()).into());
                }
                if count > 0 {
                    volas_core::bounds::check_pos(first, len, "row")?;
                    let last = (count as i128 - 1).checked_mul(step as i128)
                        .and_then(|offset| (first as i128).checked_add(offset))
                        .ok_or_else(|| VolasError::Index("row stride is out of bounds".into()))?;
                    if !(0..len as i128).contains(&last) {
                        return Err(VolasError::Index("row stride is out of bounds".into()).into());
                    }
                } else if first > len {
                    return Err(VolasError::Index("row stride is out of bounds".into()).into());
                }
                CoreSelection::Stride(stride)
            }
            RowSelection::Positions(positions) => {
                for &row in positions {
                    volas_core::bounds::check_pos(row, len, "row")?;
                }
                CoreSelection::Positions(positions)
            }
        };
        if let Some((first, end)) = selection.contiguous_range() {
            let (start, end) = check_range(first..end)?;
            let mut next = self.slice_rows(start, end, budget)?;
            next.window = None;
            return Ok(next);
        }
        let data = match selection {
            CoreSelection::Stride(stride) => {
                let (first, count, step) = stride.parts();
                let phys_first = view.phys_start().as_usize() + first;
                self.take_data_stride_in_budget(RowStride::new(phys_first, count, step), budget)?
            }
            CoreSelection::Positions(positions) => {
                let physical = {
                    let mut scope = budget.scope();
                    let physical = {
                        let mut sink = scope.sink("physical row positions");
                        let mut physical = sink.vec(positions.len())?;
                        for &row in positions {
                            let phys = view
                                .resolve_visible_row(VisRow(row))
                                .ok_or_else(|| VolasError::Index("row selection is out of bounds".into()))?;
                            physical.try_push(phys.as_usize(), &mut sink)?;
                        }
                        physical
                    };
                    scope.commit();
                    physical
                };
                self.take_data(physical.as_slice(), budget)?
            }
        };
        let forming = self.forming.as_ref()
            .map(|forming| forming.relabelled(&data, budget))
            .transpose()?.flatten();
        let mut next = Self::new_in_budget(data, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }

    pub fn project_columns(
        &self, columns: &[&str], budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let frame = {
            let (names, _text_owners) = {
                let mut scope = budget.scope();
                let res = {
                    let mut sink = scope.sink("projected column names");
                    let mut names = sink.vec(columns.len())?;
                    let mut text_owners = sink.vec(columns.len())?;
                    for &name in columns {
                        let mut text = sink.string(name.len())?;
                        text.try_push_str(name, &mut sink)?;
                        let (name, owner) = text.into_parts();
                        names.try_push(name, &mut sink)?;
                        text_owners.try_push(owner, &mut sink)?;
                    }
                    (names, text_owners)
                };
                scope.commit();
                res
            };
            if columns.iter().all(|name| {
                self.frame.has_column(name) && !self.stale_computed_names().any(|stale| stale == *name)
            }) {
                let phys = self.visible_view().phys_range();
                self.frame
                    .project_in_budget(names.as_slice(), phys.start, phys.end, budget)
                    .map_err(ServiceError::from)?
            } else {
                let mut staged = self.clone_untracked(budget)?;
                staged.materialize_projection(names.as_slice(), None, budget)?.0
            }
        };
        let forming = self.forming.as_ref()
            .map(|forming| forming.projected(&frame, budget))
            .transpose()?;
        let mut next = Self::new_in_budget(frame, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }

    pub fn edit(
        &self, edit: FrameEdit<'_>, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        if let FrameEdit::DropColumns(names) = edit {
            if let Some(cause) = self.stale_cause() {
                if !names.iter().any(|name| self.stale_computed_names().any(|stale| stale == *name)) {
                    let columns = self.stale_computed_names().map(str::to_owned).collect();
                    return Err(ServiceError::Conflict(LiveConflict::StaleComputed {
                        columns,
                        cause,
                    }));
                }
            }
            let mut source = self.clone_untracked(budget)?;
            for name in self.frame.names() {
                if self.is_computed(name) && !names.contains(&name.as_str()) {
                    source.refresh_cached(Some(name), budget)?;
                }
            }
            let selected = source.drop_columns(names, budget)?;
            let phys = selected.visible_view().phys_range();
            let mut next = selected.slice_rows(phys.start, phys.end, budget)?;
            next.window = None;
            if let Some(forming) = self.forming.as_ref() {
                let data = next.data_frame_in_budget(budget)?;
                next.forming = Some(Box::new(forming.projected(&data, budget)?));
            }
            return Ok(next);
        }

        let phys = self.visible_view().phys_range();
        let base = self.data_slice_in_budget(phys.start, phys.end, budget)?;
        let resolve = |name: &str| {
            super::namespace::data_column_name_in(&base, name, false)
                .ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))
        };
        let (frame, forming) = match edit {
            FrameEdit::RenameColumns(names) => {
                let mut mapping = HashMap::with_capacity(names.len());
                for (from, to) in names {
                    if let Some(from) = super::namespace::data_column_name_in(&base, from, false) {
                        if mapping.insert(from.clone(), to.clone()).is_some() {
                            return Err(VolasError::Value(format!("duplicate rename for column {from:?}")).into());
                        }
                    }
                }
                let frame = base.rename_in_budget(&mapping, budget)?;
                let forming = self.forming.as_ref()
                    .map(|forming| forming.renamed(&mapping, budget)).transpose()?;
                (frame, forming)
            }
            FrameEdit::SetIndex(name) => {
                let frame = base.set_index_in_budget(&resolve(name)?, budget)?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::ResetIndex { label } => {
                let frame = base.reset_index_in_budget(label, budget)?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::Rezone(tz) => {
                let frame = base.tz_convert(tz.clone())?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    forming.rezoned(&frame, budget, |bars, _| bars.tz_convert(tz.clone()))?
                } else {
                    None
                };
                (frame, forming)
            }
            FrameEdit::Localize(tz) => {
                let frame = base.tz_localize(tz.clone(), budget)?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    forming.rezoned(&frame, budget, |bars, budget| {
                        bars.tz_localize(tz.clone(), budget)
                    })?
                } else {
                    None
                };
                (frame, forming)
            }
            FrameEdit::CastColumns(targets) | FrameEdit::CastColumnsWithRole(targets, _) => {
                let role = match edit {
                    FrameEdit::CastColumnsWithRole(_, role) => role,
                    _ => "cast columns",
                };
                let selected = {
                    let mut scope = budget.scope();
                    let selected = {
                        let mut sink = scope.sink("cast column selections");
                        let mut selected = sink.vec(targets.len())?;
                        for (name, target) in targets {
                            let name = resolve(name)?;
                            selected.try_push((base.require_column_pos(&name)?, *target), &mut sink)?;
                        }
                        selected
                    };
                    scope.commit();
                    selected
                };
                let frame = base.cast_columns_with_role(selected.as_slice(), role, budget)?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::DropColumns(_) => unreachable!("drop continues the existing series"),
        };
        let mut live = Self::new_in_budget(frame, budget)?;
        live.forming = forming.map(Box::new);
        Ok(live)
    }

    fn relabel_forming(&self, data: &DataFrame, budget: &mut MemoryBudget) -> std::result::Result<Option<volas_time::FormingBar>, volas_time::TimeError> {
        self.forming.as_ref()
            .map(|forming| forming.relabelled(data, budget))
            .transpose()
            .map(Option::flatten)
    }

    pub fn cumulate(
        &self, target: TimeFrame, spec: AggSpec, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let phys = self.visible_view().phys_range();
        let data = self.data_slice_in_budget(phys.start, phys.end, budget)?;
        spec.check(&data)?;
        if let Some(forming) = self.forming.as_ref() {
            forming.check_coarsen(target)?;
        }
        let (frame, forming) = match self.forming.as_ref() {
            Some(forming) if forming.time_frame() == target => {
                if !forming.same_cumulators(&spec, data.names()) {
                    return Err(VolasError::Value(
                        "cannot cumulate to the same time frame with different cumulators".into(),
                    ).into());
                }
                (data, Some(forming.try_clone(budget)?))
            }
            _ => Cumulator::from_frame_in_budget(&data, target, spec, budget)?.into_parts(budget)?,
        };
        let mut next = Self::new_in_budget(frame, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }
}
