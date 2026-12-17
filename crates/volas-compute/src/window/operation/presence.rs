//! Window positions and present-row counts for native column kernels.

use std::collections::HashMap;

use volas_core::{NanPolicy, Scalar};
use volas_core::column::reduce::reduction_special;

use super::{
    AdmittedWorkspace, Column, KernelRow, ReductionOptions, Result,
    classify_row, distinct_bytes, distinct_capacity,
};

#[derive(Clone)]
pub(super) struct PresenceRows<P> {
    rows: usize,
    present: P,
    window: usize,
    forward: usize,
    row: usize,
    start: usize,
    end: usize,
    count: usize,
    first: usize,
    last: Option<usize>,
}

pub(super) struct Presence {
    pub(super) covered: usize,
    pub(super) count: usize,
    first: Option<usize>,
    last: Option<usize>,
}

impl Presence {
    fn position(&self, minimum: usize, last: bool) -> Option<usize> {
        if self.count < minimum {
            None
        } else if last {
            self.last
        } else {
            self.first
        }
    }
}

pub(super) fn column_presence(source: &Column, window: usize, forward: usize) -> PresenceRows<impl Fn(usize) -> bool + Clone + '_> {
    PresenceRows::new(source.len(), window, forward, move |row| source.is_valid(row))
}

impl<P: Fn(usize) -> bool> PresenceRows<P> {
    fn new(rows: usize, window: usize, forward: usize, present: P) -> Self {
        Self { rows, present, window, forward, row: 0, start: 0, end: 0, count: 0, first: 0, last: None }
    }
}

impl<P: Fn(usize) -> bool> Iterator for PresenceRows<P> {
    type Item = Presence;

    fn next(&mut self) -> Option<Self::Item> {
        if self.row == self.rows {
            return None;
        }
        let right = self.row + self.forward + 1;
        let left = right.saturating_sub(self.window);
        let end = right.min(self.rows);
        while self.end < end {
            if (self.present)(self.end) {
                self.count += 1;
                self.last = Some(self.end);
            }
            self.end += 1;
        }
        while self.start < left {
            if (self.present)(self.start) {
                self.count -= 1;
            }
            self.start += 1;
        }
        self.first = self.first.max(left);
        while self.first < end && !(self.present)(self.first) {
            self.first += 1;
        }
        self.row += 1;
        Some(Presence {
            covered: end - left,
            count: self.count,
            first: (self.first < end).then_some(self.first),
            last: self.last.filter(|&row| row >= left),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.rows - self.row;
        (remaining, Some(remaining))
    }
}

impl<P: Fn(usize) -> bool> ExactSizeIterator for PresenceRows<P> {}

pub(super) fn positions(
    source: &Column, window: usize, minimum: usize, forward: usize, last: bool, options: ReductionOptions,
) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(source.len(), window, forward, move |row| {
        classify_row(&[source], row, options.nan_policy) != KernelRow::Gap
    });
    let nan = PresenceRows::new(source.len(), window, forward, move |row| {
        source.dtype().is_float() && classify_row(&[source], row, NanPolicy::Propagate) == KernelRow::NaN
    });
    // Raise is checked before layout and allocation, with the absolute row.
    let options = ReductionOptions {
        min_count: minimum.max(options.min_count),
        nan_policy: if options.nan_policy == NanPolicy::Raise { NanPolicy::Propagate } else { options.nan_policy },
        ..options
    };
    selected.zip(actual).zip(nan).map(move |((row, actual), nan)| {
        match reduction_special(
            source.dtype(), row.count, actual.count != actual.covered,
            options.nan_policy == NanPolicy::Propagate && nan.count != 0, options, 1,
        ).expect("raise checked during operand validation") {
            Some(Scalar::NA(_)) => None,
            Some(_) => nan.first,
            None => row.position(1, last),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn distinct_values(source: &Column, window: usize, forward: usize, minimum: usize,
    options: ReductionOptions, workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let rows = source.len();
    let capacity = distinct_capacity(rows, window);
    workspace.check(rows, distinct_bytes(capacity))?;
    let mut counts = HashMap::new();
    counts.try_reserve(capacity).map_err(|_| volas_core::materialization::reservation_error(capacity, "window rows"))?;
    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
    let get = |row| (row < rows && observed(row)).then(|| source.get_f64(row));
    let mut raw_out = workspace.alloc_vec(rows, 0)?;
    super::super::nunique_into(rows + forward, window, forward, get, &mut raw_out, counts);
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(rows, window, forward, observed);
    let mut validity = crate::column_kernel::AdmittedValidity::new(rows, workspace)?;
    for (value, (actual, selected)) in raw_out.iter_mut().zip(actual.zip(selected)) {
        // An explicitly ready empty window has a distinct count of zero.
        let empty = selected.count == 0 && minimum == 0 && options.min_count <= 1;
        let present = (empty || selected.count >= minimum.max(options.min_count))
            && (options.skipna || actual.count == actual.covered);
        if !present {
            *value = 0;
        }
        validity.push(present);
    }
    let out = workspace.adopt_vec(raw_out)?;
    let validity = validity.finish(workspace)?;
    let buffer = volas_core::Buffer::from_admitted(out, workspace)?;
    Column::from_i64_buffer(buffer, validity)
}

pub(super) fn optional_gather_in_workspace(
    source: &Column,
    positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    use volas_core::{Buffer, DType, StrBuffer};
    let len = positions.len();
    let mut valid = crate::column_kernel::AdmittedValidity::new(len, workspace)?;
    match source.dtype() {
        DType::F64 => {
            let mut values = workspace.vec::<f64>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.try_push(source.get_f64(i), workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(0.0, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
        }
        DType::F32 => {
            let mut values = workspace.vec::<f32>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    let v = match source.numeric_scalar_at(i)? {
                        volas_core::Scalar::F32(v) => v,
                        _ => source.get_f64(i) as f32,
                    };
                    values.try_push(v, workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(0.0, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            Column::from_f32_buffer(Buffer::from_admitted(values, workspace)?, validity)
        }
        DType::I64 => {
            let src = source.as_i64().expect("I64 column");
            let mut values = workspace.vec::<i64>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.try_push(src[i], workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(0, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            Column::from_i64_buffer(Buffer::from_admitted(values, workspace)?, validity)
        }
        DType::I32 => {
            let mut values = workspace.vec::<i32>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    let v = match source.numeric_scalar_at(i)? {
                        volas_core::Scalar::I32(v) => v,
                        _ => source.get_f64(i) as i32,
                    };
                    values.try_push(v, workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(0, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            Column::from_i32_buffer(Buffer::from_admitted(values, workspace)?, validity)
        }
        DType::Bool => {
            let src = source.as_bool().expect("Bool column");
            let mut values = workspace.vec::<bool>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.try_push(src[i], workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(false, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            crate::column_kernel::bool_column_from_admitted(values, validity, workspace)
        }
        DType::Datetime => {
            let src = source.as_datetime().expect("Datetime column");
            let mut values = workspace.vec::<i64>(len)?;
            for pos in positions {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.try_push(src[i], workspace)?;
                    valid.push(true);
                } else {
                    values.try_push(0, workspace)?;
                    valid.push(false);
                }
            }
            let validity = valid.finish(workspace)?;
            Column::from_datetime_buffer(Buffer::from_admitted(values, workspace)?, validity)
        }
        DType::Utf8 => {
            let total_bytes: usize = positions
                .clone()
                .filter_map(|p| p.filter(|&i| source.is_valid(i)).and_then(|i| source.str_at(i)).map(str::len))
                .sum();
            let mut offsets = workspace.vec::<i64>(len + 1)?;
            let mut data = workspace.vec::<u8>(total_bytes)?;
            offsets.try_push(0, workspace)?;
            for pos in positions {
                if let Some(s) = pos.filter(|&i| source.is_valid(i)).and_then(|i| source.str_at(i)) {
                    data.try_extend_from_slice(s.as_bytes(), workspace)?;
                    valid.push(true);
                } else {
                    valid.push(false);
                }
                offsets.try_push(data.len() as i64, workspace)?;
            }
            let validity = valid.finish(workspace)?;
            let str_buf = StrBuffer::try_from_buffers(
                Buffer::from_admitted(offsets, workspace)?,
                Buffer::from_admitted(data, workspace)?,
                &validity,
            )?;
            Column::from_str_buffer(str_buf, validity)
        }
    }
}
