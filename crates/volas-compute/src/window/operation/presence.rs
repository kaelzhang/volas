//! Window positions and present-row counts for native column kernels.

use std::collections::HashMap;

use volas_core::{NanPolicy, Scalar};
use volas_core::column::reduce::reduction_special;

use super::{
    AdmittedPlan, AdmittedWorkspace, Column, KernelRow, PlanSlot, ReductionOptions, Result,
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
    options: ReductionOptions, workspace: &AdmittedWorkspace, admitted: &mut AdmittedPlan, slot: PlanSlot,
) -> Result<Column> {
    let rows = source.len();
    let capacity = distinct_capacity(rows, window);
    workspace.check(rows, distinct_bytes(capacity))?;
    let mut counts = HashMap::new();
    counts.try_reserve(capacity).map_err(|_| volas_core::materialization::reservation_error(capacity, "window rows"))?;
    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
    let get = |row| (row < rows && observed(row)).then(|| source.get_f64(row));
    let mut out = admitted.alloc_vec(slot, rows)?;
    super::super::nunique_into(rows + forward, window, forward, get, &mut out, counts);
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(rows, window, forward, observed);
    let validity = admitted.alloc_validity_from_iter(slot, rows, out.iter_mut().zip(actual.zip(selected)).map(|(value, (actual, selected))| {
        // An explicitly ready empty window has a distinct count of zero.
        let empty = selected.count == 0 && minimum == 0 && options.min_count <= 1;
        let present = (empty || selected.count >= minimum.max(options.min_count))
            && (options.skipna || actual.count == actual.covered);
        if !present { *value = 0; }
        present
    }))?;
    Column::i64_with(out, validity)
}
