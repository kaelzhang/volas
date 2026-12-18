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
}

impl LiveFrame {
    /// Slice physical rows. A slice ending at the open bar keeps its raw period.
    pub fn slice_rows(
        &self, start: usize, end: usize, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
        let mut next = self.slice_rows_core(start, end, volas_core::SliceMode::ReadOnly, &mut scope)?;
        if let Some(forming) = self.forming.as_ref() {
            next.forming = if next.height() != 0 && end >= self.height() {
                Some(Box::new(forming.try_clone(&mut scope)?))
            } else {
                let data = next.data_frame_in(&mut scope)?;
                forming.relabelled(&data, &mut scope)?.map(Box::new)
            };
        }
        scope.commit();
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
        let mut scope = budget.scope();
        let data = match selection {
            CoreSelection::Stride(stride) => {
                let (first, count, step) = stride.parts();
                let phys_first = view.phys_start().as_usize() + first;
                self.take_data_stride_in_budget(RowStride::new(phys_first, count, step), &mut scope)?
            }
            CoreSelection::Positions(positions) => {
                let workspace = scope.workspace("physical row positions");
                let mut physical = workspace.vec(positions.len())?;
                for &row in positions {
                    let phys = view
                        .resolve_visible_row(VisRow(row))
                        .ok_or_else(|| VolasError::Index("row selection is out of bounds".into()))?;
                    physical.try_push(phys.as_usize(), &workspace)?;
                }
                self.take_data_in_budget(physical.as_slice(), &mut scope)?
            }
        };
        let forming = self.forming.as_ref()
            .map(|forming| forming.relabelled(&data, &mut scope))
            .transpose()?.flatten();
        let mut next = Self::new_in(data, &mut scope)?;
        next.forming = forming.map(Box::new);
        scope.commit();
        Ok(next)
    }

    pub fn project_columns(
        &self, columns: &[&str], budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
        let frame = {
            let workspace = scope.workspace("projected column names");
            let mut names = workspace.vec(columns.len())?;
            let mut text_owners = workspace.vec(columns.len())?;
            for &name in columns {
                let mut text = workspace.string(name.len())?;
                text.try_push_str(name, &workspace)?;
                let (name, owner) = text.into_parts();
                names.try_push(name, &workspace)?;
                text_owners.try_push(owner, &workspace)?;
            }
            if columns.iter().all(|name| {
                self.frame.has_column(name) && !self.stale_computed_names().any(|stale| stale == *name)
            }) {
                let phys = self.visible_view().phys_range();
                self.frame
                    .project_in_budget(names.as_slice(), phys.start, phys.end, &mut scope)
                    .map_err(ServiceError::from)?
            } else {
                let mut staged = self.clone_untracked_in(&mut scope)?;
                staged.materialize_projection(names.as_slice(), None, &mut scope)?.0
            }
        };
        let forming = self.forming.as_ref()
            .map(|forming| forming.projected(&frame, &mut scope))
            .transpose()?;
        let mut next = Self::new_in(frame, &mut scope)?;
        next.forming = forming.map(Box::new);
        scope.commit();
        Ok(next)
    }

    pub fn edit(
        &self, edit: FrameEdit<'_>, budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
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
            let mut source = self.clone_untracked_in(&mut scope)?;
            for name in self.frame.names() {
                if self.is_computed(name) && !names.contains(&name.as_str()) {
                    source.refresh_cached(Some(name), &mut scope)?;
                }
            }
            let selected = source.drop_columns(names, &mut scope)?;
            let phys = selected.visible_view().phys_range();
            let mut next = selected.slice_rows(phys.start, phys.end, &mut scope)?;
            next.window = None;
            if let Some(forming) = self.forming.as_ref() {
                let data = next.data_frame_in(&mut scope)?;
                next.forming = Some(Box::new(forming.projected(&data, &mut scope)?));
            }
            scope.commit();
            return Ok(next);
        }

        let phys = self.visible_view().phys_range();
        let base = self.data_slice_in_budget(phys.start, phys.end, &mut scope)?;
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
                let frame = base.rename_in_budget(&mapping, &mut scope)?;
                let forming = self.forming.as_ref()
                    .map(|forming| forming.renamed(&mapping, &mut scope)).transpose()?;
                (frame, forming)
            }
            FrameEdit::SetIndex(name) => {
                let frame = base.set_index_in_budget(&resolve(name)?, &mut scope)?;
                let forming = self.relabel_forming(&frame, &mut scope)?;
                (frame, forming)
            }
            FrameEdit::ResetIndex { label } => {
                let frame = base.reset_index_in_budget(label, &mut scope)?;
                let forming = self.relabel_forming(&frame, &mut scope)?;
                (frame, forming)
            }
            FrameEdit::Rezone(tz) => {
                let frame = base.tz_convert(tz.clone())?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    forming.rezoned(&frame, &mut scope, |bars, _| bars.tz_convert(tz.clone()))?
                } else {
                    None
                };
                (frame, forming)
            }
            FrameEdit::Localize(tz) => {
                let frame = base.tz_localize(tz.clone(), &mut scope)?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    forming.rezoned(&frame, &mut scope, |bars, budget| {
                        bars.tz_localize(tz.clone(), budget)
                    })?
                } else {
                    None
                };
                (frame, forming)
            }
            FrameEdit::CastColumns(targets) => {
                let workspace = scope.workspace("cast column selections");
                let mut selected = workspace.vec(targets.len())?;
                for (name, target) in targets {
                    let name = resolve(name)?;
                    selected.try_push((base.require_column_pos(&name)?, *target), &workspace)?;
                }
                let frame = base.cast_columns(selected.as_slice(), &mut scope)?;
                let forming = self.relabel_forming(&frame, &mut scope)?;
                (frame, forming)
            }
            FrameEdit::DropColumns(_) => unreachable!("drop continues the existing series"),
        };
        let mut live = Self::new_in(frame, &mut scope)?;
        live.forming = forming.map(Box::new);
        scope.commit();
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
        let mut scope = budget.scope();
        let phys = self.visible_view().phys_range();
        let data = self.data_slice_in_budget(phys.start, phys.end, &mut scope)?;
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
                (data, Some(forming.try_clone(&mut scope)?))
            }
            _ => Cumulator::from_frame_in_budget(&data, target, spec, &mut scope)?.into_parts(&mut scope)?,
        };
        let mut next = Self::new_in(frame, &mut scope)?;
        next.forming = forming.map(Box::new);
        scope.commit();
        Ok(next)
    }
}
