//! Row selections and schema edits determine which history the result can continue.

use std::collections::HashMap;
use std::ops::Range;

use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, MemoryBudget,
};
use volas_core::index::{RowSelection as CoreSelection, RowStride};
use volas_core::{CastTarget, DataFrame, Tz, VolasError};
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
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        self.slice_rows_funded(start, end, budget)
    }

    pub(super) fn slice_rows_funded(
        &self,
        start: usize,
        end: usize,
        budget: &MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        self.slice_rows_funded_inner(start, end, true, budget)
    }

    fn slice_rows_funded_inner(
        &self,
        start: usize,
        end: usize,
        keep_window: bool,
        budget: &MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut next = self.slice_rows_core(start, end, volas_core::SliceMode::ReadOnly, budget)?;
        if !keep_window {
            next.window = None;
        }
        if let Some(forming) = self.forming.as_ref() {
            let mut b = budget.clone();
            next.forming = if next.height() != 0 && end >= self.height() {
                Some(Box::new(forming.try_clone(&mut b)?))
            } else {
                let data = next.data_frame_funded(budget)?;
                forming.relabelled(&data, &mut b)?.map(Box::new)
            };
        }
        let leases = next.admit_on(budget, "sliced live frame")?;
        next.serving_leases.set(budget.ledger_id(), leases)?;
        Ok(next)
    }

    pub fn select_rows(
        &self,
        selection: RowSelection<'_>,
        budget: &mut MemoryBudget,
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
                return self.slice_rows_funded_inner(start, end, false, budget);
            }
            RowSelection::Strided(stride) => {
                let (first, count, step) = stride.parts();
                if step == 0 {
                    return Err(VolasError::Value("row stride cannot be zero".into()).into());
                }
                if count > 0 {
                    volas_core::bounds::check_pos(first, len, "row")?;
                    let last = (count as i128 - 1)
                        .checked_mul(step as i128)
                        .and_then(|offset| (first as i128).checked_add(offset))
                        .ok_or_else(|| VolasError::Index("row stride is out of bounds".into()))?;
                    if !(0..len as i128).contains(&last) {
                        return Err(
                            VolasError::Index("row stride is out of bounds".into()).into(),
                        );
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
            return self.slice_rows_funded_inner(start, end, false, budget);
        }
        let data = match selection {
            CoreSelection::Stride(stride) => {
                let (first, count, step) = stride.parts();
                let phys_first = view.phys_start().as_usize() + first;
                self.take_data_stride_funded(RowStride::new(phys_first, count, step), budget)?
            }
            CoreSelection::Positions(positions) => {
                if view.phys_start().as_usize() == 0 {
                    self.take_data_funded(positions, budget)?
                } else {
                    let mut res = budget.try_reserve(0, "physical row positions")?;
                    let mut physical = try_alloc_exact_vec::<usize>(
                        positions.len(),
                        &mut res,
                        "physical row positions",
                    )?;
                    for &row in positions {
                        let phys = view
                            .resolve_visible_row(VisRow(row))
                            .ok_or_else(|| {
                                VolasError::Index("row selection is out of bounds".into())
                            })?;
                        physical.push(phys.as_usize());
                    }
                    let out = self.take_data_funded(&physical, budget);
                    drop(physical);
                    drop(res);
                    out?
                }
            }
        };
        let mut b = budget.clone();
        let forming = self
            .forming
            .as_ref()
            .map(|forming| forming.relabelled(&data, &mut b))
            .transpose()?
            .flatten();
        let mut next = Self::new_funded(data, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }

    pub fn project_columns(
        &self,
        columns: &[&str],
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let frame = {
            let mut res = budget.try_reserve(0, "projected column names")?;
            let mut names = try_alloc_exact_vec::<String>(
                columns.len(),
                &mut res,
                "projected column names",
            )?;
            for &name in columns {
                let mut text =
                    try_alloc_exact_string(name.len(), &mut res, "projected column names")?;
                text.push_str(name);
                names.push(text);
            }
            let result = if columns.iter().all(|name| {
                self.frame.has_column(name)
                    && !self.stale_computed_names().any(|stale| stale == *name)
            }) {
                let phys = self.visible_view().phys_range();
                self.frame
                    .project_funded(&names, phys.start, phys.end, budget)
                    .map_err(ServiceError::from)
            } else {
                let mut staged = self.clone_for_transaction(budget)?;
                staged
                    .materialize_projection(&names, None, budget)
                    .map(|(df, _)| df)
            };
            drop(names);
            drop(res);
            result?
        };
        let mut b = budget.clone();
        let forming = self
            .forming
            .as_ref()
            .map(|forming| forming.projected(&frame, &mut b))
            .transpose()?;
        let mut next = Self::new_funded(frame, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }

    pub fn edit(
        &self,
        edit: FrameEdit<'_>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        if let FrameEdit::DropColumns(names) = edit {
            if let Some(cause) = self.stale_cause() {
                if !names
                    .iter()
                    .any(|name| self.stale_computed_names().any(|stale| stale == *name))
                {
                    let columns = self.stale_computed_names().map(str::to_owned).collect();
                    return Err(ServiceError::Conflict(LiveConflict::StaleComputed {
                        columns,
                        cause,
                    }));
                }
            }
            let mut source = self.clone_for_transaction(budget)?;
            for name in self.frame.names() {
                if self.is_computed(name) && !names.contains(&name.as_str()) {
                    source.refresh_cached_funded(Some(name), budget)?;
                }
            }
            let selected = source.drop_columns_funded(names, budget)?;
            let phys = selected.visible_view().phys_range();
            let mut next = selected.slice_rows_funded_inner(phys.start, phys.end, false, budget)?;
            if let Some(forming) = self.forming.as_ref() {
                let data = next.data_frame_funded(budget)?;
                let mut b = budget.clone();
                next.forming = Some(Box::new(forming.projected(&data, &mut b)?));
                let leases = next.admit_on(budget, "sliced live frame")?;
                next.serving_leases.set(budget.ledger_id(), leases)?;
            }
            return Ok(next);
        }

        let phys = self.visible_view().phys_range();
        let base = self.data_slice_funded(phys.start, phys.end, budget)?;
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
                            return Err(VolasError::Value(format!(
                                "duplicate rename for column {from:?}"
                            ))
                            .into());
                        }
                    }
                }
                let frame = base.rename_funded(&mapping, budget)?;
                let mut b = budget.clone();
                let forming = self
                    .forming
                    .as_ref()
                    .map(|forming| forming.renamed(&mapping, &mut b))
                    .transpose()?;
                (frame, forming)
            }
            FrameEdit::SetIndex(name) => {
                let frame = base.set_index_funded(&resolve(name)?, budget)?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::ResetIndex { label } => {
                let frame = base.reset_index_funded(label, budget)?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::Rezone(tz) => {
                let frame = base.tz_convert(tz.clone())?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    let mut b = budget.clone();
                    forming.rezoned(&frame, &mut b, |bars, _| bars.tz_convert(tz.clone()))?
                } else {
                    None
                };
                (frame, forming)
            }
            FrameEdit::Localize(tz) => {
                let frame = base.tz_localize_funded(tz.clone(), budget)?;
                let forming = if let Some(forming) = self.forming.as_ref() {
                    let mut b = budget.clone();
                    forming.rezoned(&frame, &mut b, |bars, b| {
                        bars.tz_localize_funded(tz.clone(), b)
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
                let mut res = budget.try_reserve(0, "cast column selections")?;
                let mut selected = try_alloc_exact_vec::<(usize, CastTarget<'_>)>(
                    targets.len(),
                    &mut res,
                    "cast column selections",
                )?;
                for (name, target) in targets {
                    let name = resolve(name)?;
                    selected.push((base.require_column_pos(&name)?, *target));
                }
                let frame_res = base.cast_columns_with_role_funded(&selected, role, budget);
                drop(selected);
                drop(res);
                let frame = frame_res?;
                let forming = self.relabel_forming(&frame, budget)?;
                (frame, forming)
            }
            FrameEdit::DropColumns(_) => unreachable!("drop continues the existing series"),
        };
        let mut live = Self::new_funded(frame, budget)?;
        live.forming = forming.map(Box::new);
        Ok(live)
    }

    fn relabel_forming(
        &self,
        data: &DataFrame,
        budget: &MemoryBudget,
    ) -> std::result::Result<Option<volas_time::FormingBar>, volas_time::TimeError> {
        let mut b = budget.clone();
        self.forming
            .as_ref()
            .map(|forming| forming.relabelled(data, &mut b))
            .transpose()
            .map(Option::flatten)
    }

    pub fn cumulate(
        &self,
        target: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let phys = self.visible_view().phys_range();
        let data = self.data_slice_funded(phys.start, phys.end, budget)?;
        spec.check(&data)?;
        if let Some(forming) = self.forming.as_ref() {
            forming.check_coarsen(target)?;
        }
        let mut b = budget.clone();
        let (frame, forming) = match self.forming.as_ref() {
            Some(forming) if forming.time_frame() == target => {
                if !forming.same_cumulators(&spec, data.names()) {
                    return Err(VolasError::Value(
                        "cannot cumulate to the same time frame with different cumulators".into(),
                    )
                    .into());
                }
                (data, Some(forming.try_clone(&mut b)?))
            }
            _ => Cumulator::from_frame_in_budget(&data, target, spec, &mut b)?
                .into_parts(&mut b)?,
        };
        let mut next = Self::new_funded(frame, budget)?;
        next.forming = forming.map(Box::new);
        Ok(next)
    }
}
