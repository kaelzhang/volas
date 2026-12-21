//! Window positions, present-row counts, and funded native outputs for column kernels.

use volas_core::column::reduce::reduction_special;
use volas_core::materialization::{
    AdmittedValidityBuilder, AllocLayout, AllocPlan, AllocSink, BufferLayout, FundedPlan,
    LayoutToken, Utf8BufferLayout, ValidityLayout, VecLayout,
};
use volas_core::missing::JointCellFact;
use volas_core::{DType, NanPolicy, Scalar, Validity};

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

#[derive(Clone, Copy, Debug)]
pub(super) enum GatherOutputToken {
    F64(LayoutToken<BufferLayout<f64>>),
    F32(LayoutToken<BufferLayout<f32>>),
    I64(LayoutToken<BufferLayout<i64>>),
    I32(LayoutToken<BufferLayout<i32>>),
    Bool(LayoutToken<BufferLayout<bool>>),
    Datetime(LayoutToken<BufferLayout<i64>>),
    Utf8(LayoutToken<Utf8BufferLayout>),
}

impl GatherOutputToken {
    pub(super) fn plan_output(
        source: &Column,
        utf8_payload_bytes: usize,
        plan: &mut AllocPlan,
    ) -> Result<Self> {
        let n = source.len();
        Ok(match source.dtype() {
            DType::F64 => Self::F64(plan.output(BufferLayout::<f64>::new(n))?),
            DType::F32 => Self::F32(plan.output(BufferLayout::<f32>::new(n))?),
            DType::I64 => Self::I64(plan.output(BufferLayout::<i64>::new(n))?),
            DType::I32 => Self::I32(plan.output(BufferLayout::<i32>::new(n))?),
            DType::Bool => Self::Bool(plan.output(BufferLayout::<bool>::new(n))?),
            DType::Datetime => Self::Datetime(plan.output(BufferLayout::<i64>::new(n))?),
            DType::Utf8 => Self::Utf8(plan.output(Utf8BufferLayout::new(n, utf8_payload_bytes))?),
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn distinct_values_funded(
    source: &Column,
    window: usize,
    forward: usize,
    minimum: usize,
    options: ReductionOptions,
    out_token: LayoutToken<BufferLayout<i64>>,
    counts_token: LayoutToken<VecLayout<(u64, usize)>>,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    funded: &FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let rows = source.len();
    let observed = |row| classify_row(&[source], row, options.nan_policy) != KernelRow::Gap;
    let is_present = |actual: Presence, selected: Presence| {
        // An explicitly ready empty window has a distinct count of zero.
        let empty = selected.count == 0 && minimum == 0 && options.min_count <= 1;
        (empty || selected.count >= minimum.max(options.min_count))
            && (options.skipna || actual.count == actual.covered)
    };
    let mut out = funded.alloc(out_token)?;
    out.resize(rows, 0);
    {
        let mut slots = funded.alloc_scratch(counts_token)?;
        let cap = slots.capacity();
        for _ in 0..cap {
            slots.try_push((0, 0), aux_sink)?;
        }
        let mut counts = super::super::DistinctCounts::from_slots(slots.as_mut_slice());
        let get = |row| (row < rows && observed(row)).then(|| source.get_f64(row));
        super::super::nunique_into(rows + forward, window, forward, get, out.as_mut_slice(), &mut counts);
    }
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(rows, window, forward, observed);
    let mut valid = LazyValidity::new(rows, validity_token);
    for (value, (actual, selected)) in out.as_mut_slice().iter_mut().zip(actual.zip(selected)) {
        let present = is_present(actual, selected);
        if !present {
            *value = 0;
        }
        valid.push(present, funded)?;
    }
    let validity = valid.finish()?;
    let buffer = out.finish()?;
    Column::from_i64_buffer(buffer, validity)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn optional_gather_funded(
    source: &Column,
    positions: impl ExactSizeIterator<Item = Option<usize>> + Clone,
    values_token: GatherOutputToken,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    funded: &FundedPlan<'_, '_>,
) -> Result<Column> {
    let len = positions.len();
    let build_validity = |positions: &mut dyn Iterator<Item = bool>| -> Result<Validity> {
        let mut valid = LazyValidity::new(len, validity_token);
        for is_valid in positions {
            valid.push(is_valid, funded)?;
        }
        valid.finish()
    };
    macro_rules! build_fixed {
        ($token:expr, $zero:expr, $ctor:expr, $read:expr) => {{
            let mut values = funded.alloc($token)?;
            for pos in positions.clone() {
                if let Some(i) = pos.filter(|&i| source.is_valid(i)) {
                    values.push(($read)(i)?);
                } else {
                    values.push($zero);
                }
            }
            let mut mask_iter = positions.map(|pos| pos.is_some_and(|i| source.is_valid(i)));
            let validity = build_validity(&mut mask_iter)?;
            let buffer = values.finish()?;
            $ctor(buffer, validity)
        }};
    }
    match values_token {
        GatherOutputToken::F64(token) => build_fixed!(token, 0.0, Column::from_f64_buffer, |i| {
            Ok::<f64, volas_core::VolasError>(source.get_f64(i))
        }),
        GatherOutputToken::F32(token) => build_fixed!(token, 0.0, Column::from_f32_buffer, |i| {
            Ok::<f32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::F32(v) => v,
                _ => source.get_f64(i) as f32,
            })
        }),
        GatherOutputToken::I64(token) => {
            let src = source.as_i64().expect("I64 column");
            build_fixed!(token, 0, Column::from_i64_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        GatherOutputToken::I32(token) => build_fixed!(token, 0, Column::from_i32_buffer, |i| {
            Ok::<i32, volas_core::VolasError>(match source.numeric_scalar_at(i)? {
                Scalar::I32(v) => v,
                _ => source.get_f64(i) as i32,
            })
        }),
        GatherOutputToken::Bool(token) => {
            let src = source.as_bool().expect("Bool column");
            build_fixed!(token, false, Column::from_bool_buffer, |i| {
                Ok::<bool, volas_core::VolasError>(src[i])
            })
        }
        GatherOutputToken::Datetime(token) => {
            let src = source.as_datetime().expect("Datetime column");
            build_fixed!(token, 0, Column::from_datetime_buffer, |i| {
                Ok::<i64, volas_core::VolasError>(src[i])
            })
        }
        GatherOutputToken::Utf8(token) => {
            let mut utf8 = funded.alloc(token)?;
            for pos in positions.clone() {
                if let Some(s) = pos
                    .filter(|&i| source.is_valid(i))
                    .and_then(|i| source.str_at(i))
                {
                    utf8.push(s)?;
                } else {
                    utf8.push_empty()?;
                }
            }
            let mut mask_iter = positions.map(|pos| {
                pos.filter(|&i| source.is_valid(i))
                    .and_then(|i| source.str_at(i))
                    .is_some()
            });
            let validity = build_validity(&mut mask_iter)?;
            let str_buf = utf8.finish()?;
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
    values_token: LayoutToken<BufferLayout<i64>>,
    validity_token: Option<LayoutToken<ValidityLayout>>,
    funded: &FundedPlan<'_, '_>,
) -> Result<Column> {
    let len = cells.len();
    let mut values = funded.alloc(values_token)?;
    for cell in cells.clone() {
        values.push(cell.unwrap_or_default());
    }
    let mut valid = LazyValidity::new(len, validity_token);
    for cell in cells {
        valid.push(cell.is_some(), funded)?;
    }
    let validity = valid.finish()?;
    let buffer = values.finish()?;
    Column::from_i64_buffer(buffer, validity)
}

/// Single metadata-only upper-bound decision for whether a trailing/centered
/// window plan pre-funds a [`ValidityLayout`] bitmap (`M16(b)`).
///
/// Never scans input values. When `None` is returned, [`LazyValidity`] still
/// allocates a [`ValidityLayout`] lazily through [`FundedPlan::growth_sink`] if
/// a data-dependent interior null occurs, so nulls can never be silently dropped.
#[inline]
pub(super) fn plan_possible_validity(
    plan: &mut AllocPlan,
    rows: usize,
    window: usize,
    forward: usize,
    required_min: usize,
    source: &Column,
    other: Option<&Column>,
) -> Result<Option<LayoutToken<ValidityLayout>>> {
    let max_covered = window.min(rows);
    let last_covered = rows.saturating_sub(rows.saturating_add(forward).saturating_sub(window));
    let trailing_geometry_null =
        forward > 0 && last_covered < required_min && required_min <= max_covered;
    let may_have_interior_null = trailing_geometry_null
        || source.null_count() > 0
        || other.is_some_and(|col| col.null_count() > 0);
    may_have_interior_null
        .then(|| plan.output(ValidityLayout::new(rows)))
        .transpose()
}

/// Lazy output validity builder for window kernels (`M16(b)`).
///
/// Tracks a dense/missing-prefix fast path with zero bitmap allocation until
/// the first output row that is null after a valid row. At that row, allocates
/// a [`ValidityLayout`] bitmap (from a pre-funded token when present, or
/// incrementally from [`FundedPlan::growth_sink`]), back-filling earlier rows.
pub(super) struct LazyValidity {
    len: usize,
    written: usize,
    prefix_missing: usize,
    saw_valid: bool,
    token: Option<LayoutToken<ValidityLayout>>,
    builder: Option<AdmittedValidityBuilder>,
}

impl LazyValidity {
    #[inline]
    pub(super) fn new(len: usize, token: Option<LayoutToken<ValidityLayout>>) -> Self {
        Self {
            len,
            written: 0,
            prefix_missing: 0,
            saw_valid: false,
            token,
            builder: None,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, is_valid: bool, funded: &FundedPlan<'_, '_>) -> Result<()> {
        if let Some(builder) = &mut self.builder {
            builder.push(is_valid);
        } else if is_valid {
            self.saw_valid = true;
        } else if !self.saw_valid {
            self.prefix_missing += 1;
        } else {
            let mut builder = match self.token.take() {
                Some(tok) => funded.alloc(tok)?,
                None => ValidityLayout::new(self.len).allocate(&mut funded.growth_sink())?,
            };
            for _ in 0..self.prefix_missing {
                builder.push(false);
            }
            for _ in self.prefix_missing..self.written {
                builder.push(true);
            }
            builder.push(false);
            self.builder = Some(builder);
        }
        self.written += 1;
        Ok(())
    }

    #[inline]
    pub(super) fn finish(self) -> Result<Validity> {
        if let Some(builder) = self.builder {
            builder.finish()
        } else if self.prefix_missing == 0 {
            Ok(Validity::dense())
        } else {
            Ok(Validity::missing_prefix(
                self.len,
                self.prefix_missing.min(self.len),
            ))
        }
    }
}
