//! Window positions, present-row counts, and funded native outputs for column kernels.

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, FundedStrBuilder, FundedValidityBuilder,
    MemoryReservation,
};
use volas_core::column::reduce::reduction_special;
use volas_core::missing::JointCellFact;
use volas_core::{DType, NanPolicy, Scalar};

use crate::buf::{drop_vec, finish_vec_buffer, i64_column_from_vec};
use crate::missing::column_facts;
use super::{classify_row, Column, KernelRow, ReductionOptions, Result, WindowMetric};

#[derive(Default)]
pub(super) struct Samples {
    pub(super) present: usize,
    pub(super) gaps: usize,
    pub(super) nans: usize,
    positive_infinity: usize,
    negative_infinity: usize,
}

impl Samples {
    pub(super) fn update(&mut self, inputs: &[&Column], row_class: KernelRow, row: usize, entering: bool) {
        self.update_class(column_facts(inputs, row), row_class != KernelRow::Gap, entering);
    }

    fn update_class(&mut self, class: JointCellFact, present: bool, entering: bool) {
        let update = |count: &mut usize| {
            if entering { *count += 1; } else { *count -= 1; }
        };
        if class == JointCellFact::Na {
            update(&mut self.gaps);
        } else if present {
            update(&mut self.present);
            match class {
                JointCellFact::Nan => update(&mut self.nans),
                JointCellFact::PositiveInfinity => update(&mut self.positive_infinity),
                JointCellFact::NegativeInfinity => update(&mut self.negative_infinity),
                JointCellFact::MixedInfinity => {
                    update(&mut self.positive_infinity);
                    update(&mut self.negative_infinity);
                }
                _ => {}
            }
        }
    }

    pub(super) fn read(&self, metric: WindowMetric, finite: f64) -> f64 {
        use WindowMetric::*;
        if matches!(metric, Rank { .. }) {
            return finite;
        }
        match (self.positive_infinity != 0, self.negative_infinity != 0) {
            (false, false) => finite,
            (pos, neg) => match metric {
                Sum | Mean if pos && neg => f64::NAN,
                Sum | Mean if pos => f64::INFINITY,
                Sum | Mean => f64::NEG_INFINITY,
                Min | Max | Median | Quantile { .. } | Mode | Rank { .. } => finite,
                _ => f64::NAN,
            },
        }
    }
}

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

pub(super) fn column_presence(
    source: &Column,
    window: usize,
    forward: usize,
) -> PresenceRows<impl Fn(usize) -> bool + Clone + '_> {
    PresenceRows::new(source.len(), window, forward, move |row| source.is_valid(row))
}

impl<P: Fn(usize) -> bool> PresenceRows<P> {
    pub(super) fn new(rows: usize, window: usize, forward: usize, present: P) -> Self {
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
    source: &Column,
    window: usize,
    minimum: usize,
    forward: usize,
    last: bool,
    options: ReductionOptions,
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
            source.dtype(),
            row.count,
            actual.count != actual.covered,
            options.nan_policy == NanPolicy::Propagate && nan.count != 0,
            options,
            1,
        )
        .expect("raise checked during operand validation")
        {
            Some(Scalar::NA(_)) => None,
            Some(_) => nan.first,
            None => row.position(1, last),
        }
    })
}

pub(super) fn gather_output_bytes(source: &Column, utf8_payload_bytes: usize) -> u128 {
    let n = source.len() as u128;
    match source.dtype() {
        DType::F64 | DType::I64 | DType::Datetime => n.saturating_mul(8),
        DType::F32 | DType::I32 => n.saturating_mul(4),
        DType::Bool => n,
        DType::Utf8 => n
            .saturating_add(1)
            .saturating_mul(8)
            .saturating_add(utf8_payload_bytes as u128),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn distinct_values_funded(
    source: &Column,
    window: usize,
    forward: usize,
    minimum: usize,
    options: ReductionOptions,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let rows = source.len();
    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
    let is_present = |actual: Presence, selected: Presence| {
        // An explicitly ready empty window has a distinct count of zero.
        let empty = selected.count == 0 && minimum == 0 && options.min_count <= 1;
        (empty || selected.count >= minimum.max(options.min_count))
            && (options.skipna || actual.count == actual.covered)
    };
    let mut out = try_alloc_exact_vec::<i64>(rows, res, role)?;
    out.resize(rows, 0);
    {
        let buckets = distinct_buckets(rows, window);
        let mut slots = try_alloc_exact_vec::<(u64, usize)>(buckets, res, role)?;
        slots.resize(buckets, (0, 0));
        let mut counts = super::super::DistinctCounts::from_slots(slots.as_mut_slice());
        let get = |row| (row < rows && observed(row)).then(|| source.get_f64(row));
        super::super::nunique_into(rows + forward, window, forward, get, out.as_mut_slice(), &mut counts);
        drop_vec(slots, res);
    }
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(rows, window, forward, observed);
    let validity = {
        let mut valid = FundedValidityBuilder::new(rows, res);
        for (value, (actual, selected)) in out.as_mut_slice().iter_mut().zip(actual.zip(selected)) {
            let present = is_present(actual, selected);
            if !present {
                *value = 0;
            }
            valid.push(present)?;
        }
        valid.finish()?
    };
    i64_column_from_vec(out, validity, res, role)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optional_gather_funded(
    source: &Column,
    positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let len = positions.len();
    macro_rules! build_fixed {
        ($ty:ty, $zero:expr, $ctor:expr, $read:expr) => {{
            let mut values = try_alloc_exact_vec::<$ty>(len, res, role)?;
            for pos in positions.clone() {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.push(($read)(i)?);
                } else {
                    values.push($zero);
                }
            }
            let validity = {
                let mut valid = FundedValidityBuilder::new(len, res);
                for pos in positions {
                    valid.push(pos.is_some_and(|i| source.is_valid(i)))?;
                }
                valid.finish()?
            };
            let buffer = finish_vec_buffer(values, res, role)?;
            $ctor(buffer, validity)
        }};
    }
    match source.dtype() {
        DType::F64 => build_fixed!(f64, 0.0, Column::from_f64_buffer, |i| {
            Ok::<f64, volas_core::VolasError>(source.get_f64(i))
        }),
        DType::F32 => build_fixed!(f32, 0.0, Column::from_f32_buffer, |i| {
            Ok::<f32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::F32(v) => v,
                _ => source.get_f64(i) as f32,
            })
        }),
        DType::I64 => {
            let src = source.as_i64().expect("I64 column");
            build_fixed!(i64, 0, Column::from_i64_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        DType::I32 => build_fixed!(i32, 0, Column::from_i32_buffer, |i| {
            Ok::<i32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::I32(v) => v,
                _ => source.get_f64(i) as i32,
            })
        }),
        DType::Bool => {
            let src = source.as_bool().expect("Bool column");
            build_fixed!(bool, false, Column::from_bool_buffer, |i| {
                Ok::<bool, volas_core::VolasError>(src[i])
            })
        }
        DType::Datetime => {
            let src = source.as_datetime().expect("Datetime column");
            build_fixed!(i64, 0, Column::from_datetime_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        DType::Utf8 => {
            let mut payload = 0usize;
            for pos in positions.clone() {
                if let Some(s) = pos
                    .filter(|&i| source.is_valid(i))
                    .and_then(|i| source.str_at(i))
                {
                    payload = payload
                        .checked_add(s.len())
                        .ok_or_else(|| capacity_overflow("string bytes"))?;
                }
            }
            let mut utf8 = FundedStrBuilder::try_with_capacity(len, payload, res)?;
            for pos in positions.clone() {
                if let Some(s) = pos
                    .filter(|&i| source.is_valid(i))
                    .and_then(|i| source.str_at(i))
                {
                    utf8.try_push(s)?;
                } else {
                    utf8.try_push("")?;
                }
            }
            let str_buf = utf8.finish()?;
            let validity = {
                let mut valid = FundedValidityBuilder::new(len, res);
                for pos in positions {
                    let is_valid = pos
                        .filter(|&i| source.is_valid(i))
                        .and_then(|i| source.str_at(i))
                        .is_some();
                    valid.push(is_valid)?;
                }
                valid.finish()?
            };
            Column::from_str_buffer(str_buf, validity)
        }
    }
}

pub(super) fn distinct_buckets(rows: usize, window: usize) -> usize {
    let active = window.min(rows);
    if active == 0 {
        0
    } else {
        active
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .max(4)
    }
}

pub(super) fn integer_output_funded(
    cells: impl ExactSizeIterator<Item = Option<i64>> + Clone,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    let len = cells.len();
    let mut values = try_alloc_exact_vec::<i64>(len, res, role)?;
    for cell in cells.clone() {
        values.push(cell.unwrap_or_default());
    }
    let validity = {
        let mut valid = FundedValidityBuilder::new(len, res);
        for cell in cells {
            valid.push(cell.is_some())?;
        }
        valid.finish()?
    };
    i64_column_from_vec(values, validity, res, role)
}

/// Single metadata-only upper-bound decision for whether a trailing/centered
/// window plan may emit interior nulls (`M16(b)`), returning bitmap bytes if so.
#[inline]
pub(super) fn possible_validity_bytes(
    rows: usize,
    window: usize,
    forward: usize,
    required_min: usize,
    source: &Column,
    other: Option<&Column>,
) -> u128 {
    let max_covered = window.min(rows);
    let last_covered = rows.saturating_sub(rows.saturating_add(forward).saturating_sub(window));
    let trailing_geometry_null =
        forward > 0 && last_covered < required_min && required_min <= max_covered;
    let may_have_interior_null = trailing_geometry_null
        || source.null_count() > 0
        || other.is_some_and(|col| col.null_count() > 0);
    if may_have_interior_null {
        (rows.div_ceil(64) as u128).saturating_mul(8)
    } else {
        0
    }
}
