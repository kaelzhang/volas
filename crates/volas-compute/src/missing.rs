//! Participation and absolute row mapping for indicator and window kernels.

#[cfg(test)]
use volas_core::Validity;
#[cfg(test)]
use crate::IndicatorOptions;
use std::ops::Range;

use volas_core::materialization::{AdmittedVec, AllocSink};
use volas_core::missing::{CellFact, JointCellFact, joint_cell_fact};
use volas_core::{Column, NanPolicy, Result, VolasError};

/// Whether a generated range advances the observation-clock ATR under Omit.
#[inline]
pub(crate) fn range_participates(range: f64) -> bool {
    !range.is_nan()
}

#[inline(always)]
pub(crate) fn is_nan(value: f64) -> bool { value.is_nan() }

#[inline]
pub(crate) fn any_nan(values: &[f64]) -> bool { volas_core::missing::any_nan(values) }

mod pointwise;
pub(crate) use pointwise::{map_terms_in, Finiteness};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelRow {
    Gap,
    Value,
    NaN,
}

/// Classify the operands of a row whose physical bounds have been admitted.
pub(crate) fn column_facts(inputs: &[&Column], row: usize) -> JointCellFact {
    joint_cell_fact(inputs.iter().map(|column| {
        column.cell_fact(row).expect("admitted indicator row")
    }))
}

pub(crate) fn participation(fact: JointCellFact, policy: NanPolicy) -> KernelRow {
    match fact {
        JointCellFact::Na => KernelRow::Gap,
        JointCellFact::Nan if policy == NanPolicy::Omit => KernelRow::Gap,
        JointCellFact::Nan => KernelRow::NaN,
        _ => KernelRow::Value,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelClock {
    Pointwise,
    Recursive,
    Window { span: usize },
}

#[derive(Clone, Debug)]
pub(crate) enum ObservationRows<'a> {
    Dense(Range<usize>),
    Selected(&'a [usize]),
}

pub(crate) struct ObservationPlan {
    rows: Range<usize>,
    participating: Range<usize>,
    selected: Option<AdmittedVec<usize>>,
    classes: Option<AdmittedVec<KernelRow>>,
}

pub(crate) fn validate_inputs(
    inputs: &[&Column],
    rows: &Range<usize>,
    clock: KernelClock,
    policy: NanPolicy,
) -> Result<()> {
    validate_inputs_at(inputs, rows, 0, clock, policy)
}

pub(crate) fn validate_inputs_at(
    inputs: &[&Column],
    rows: &Range<usize>,
    origin: usize,
    clock: KernelClock,
    policy: NanPolicy,
) -> Result<()> {
    if let KernelClock::Window { span } = clock { crate::params::validate_period(span)?; }
    validate_numeric_shapes(inputs, rows, origin)?;
    validate_f64_inputs_in_range(inputs, rows.clone(), origin)?;
    if policy == NanPolicy::Raise {
        for row in rows.clone() {
            validate_nan_row_at(inputs, row, origin + row, policy)?;
        }
    }
    Ok(())
}

/// Admit exactly representable Int64 operands over the declared physical rows.
pub fn validate_f64_inputs_in_range(inputs: &[&Column], rows: Range<usize>, origin: usize) -> Result<()> {
    if rows.start > rows.end || inputs.iter().any(|input| rows.end > input.len()) {
        return Err(VolasError::Shape("operand lengths or observation range differ".into()));
    }
    origin.checked_add(rows.end).ok_or_else(|| VolasError::Value("indicator range overflows".into()))?;
    for (slot, input) in inputs.iter().enumerate() {
        let Some(values) = input.as_i64() else { continue };
        if inputs[..slot].iter().any(|&other| std::ptr::eq(*input, other)) {
            continue;
        }
        for row in rows.clone() {
            if input.is_valid(row) {
                validate_integer(values[row]).map_err(|error| input_error_at_row(error, origin + row))?;
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_numeric_shapes(inputs: &[&Column], rows: &Range<usize>, origin: usize) -> Result<()> {
    if rows.start > rows.end || inputs.iter().any(|input| {
        input.len() != inputs[0].len() || rows.end > input.len()
    }) {
        return Err(VolasError::Shape("operand lengths or observation range differ".into()));
    }
    if origin.checked_add(rows.end).is_none() {
        return Err(VolasError::Value("indicator range overflows".into()));
    }
    for input in inputs {
        input.require_numeric()?;
    }
    Ok(())
}

pub(crate) fn validate_integer(value: i64) -> Result<()> {
    if volas_core::numeric::in_f64_domain(value) {
        Ok(())
    } else {
        Err(volas_core::numeric::outside_f64_domain(value, "an indicator"))
    }
}

pub(crate) fn validate_nan_row_at(
    inputs: &[&Column],
    row: usize,
    report_row: usize,
    policy: NanPolicy,
) -> Result<()> {
    admit_joint(column_facts(inputs, row), policy)
        .map(|_| ())
        .map_err(|error| input_error_at_row(error, report_row))
}

fn is_row_input_error(error: &VolasError) -> bool {
    matches!(
        error,
        VolasError::Value(_)
            | VolasError::Overflow(_)
            | VolasError::PrecisionLoss(_)
            | VolasError::InvalidCastValue(_)
    )
}

const ROW_SUFFIX: &str = " at row ";
pub(crate) const NAN_INPUT_MESSAGE: &str = "NaN in an indicator input";

/// Attach the row where a numeric input or derived value was first read.
pub fn input_error_at_row(error: VolasError, row: usize) -> VolasError {
    if !is_row_input_error(&error) {
        return error;
    }
    error.map_message(|message| {
        if message.contains(ROW_SUFFIX) {
            message
        } else {
            format!("{message}{ROW_SUFFIX}{row}")
        }
    })
}

pub(crate) fn nan_input_error_at_row(row: usize) -> VolasError {
    input_error_at_row(VolasError::Value(NAN_INPUT_MESSAGE.into()), row)
}

/// Borrow an uninterrupted finite float64 input without inspecting each row.
pub(crate) fn is_dense_float(input: &Column) -> bool {
    input.dtype().is_float()
        && !input.validity().has_nulls()
        && input.input_fact() <= volas_core::missing::InputFact::Finite
}

/// Whether `input` is an uninterrupted float column whose values stay inside
/// the plain-arithmetic magnitude band.
pub(crate) fn is_dense_within_band(input: &Column) -> bool {
    input.dtype().is_float()
        && !input.validity().has_nulls()
        && input.input_fact_with_floor() == volas_core::missing::InputFact::WithinBand
}

pub(crate) fn dense_f64(input: &Column) -> Option<&[f64]> {
    is_dense_float(input).then(|| input.as_f64()).flatten()
}

pub(crate) fn classify_row(inputs: &[&Column], row: usize, policy: NanPolicy) -> KernelRow {
    participation(column_facts(inputs, row), policy)
}

/// Apply `policy` to a joint observation, rejecting NaN under `NanPolicy::Raise`.
pub(crate) fn admit_participation(
    facts: impl IntoIterator<Item = CellFact>,
    policy: NanPolicy,
) -> Result<KernelRow> {
    admit_joint(joint_cell_fact(facts), policy)
}

fn admit_joint(fact: JointCellFact, policy: NanPolicy) -> Result<KernelRow> {
    let row = participation(fact, policy);
    if row == KernelRow::NaN && policy == NanPolicy::Raise {
        return Err(VolasError::Value(NAN_INPUT_MESSAGE.into()));
    }
    Ok(row)
}

/// Apply `policy` to a single optional float value, rejecting NaN under `NanPolicy::Raise`.
pub(crate) fn admit_value(value: Option<f64>, policy: NanPolicy) -> Result<KernelRow> {
    admit_participation([CellFact::of_f64(value)], policy)
}

/// Row index immediately after the `prior`-th participating observation in `rows`,
/// or `usize::MAX` if fewer than `prior` participating observations exist.
pub fn observation_end(
    inputs: &[&Column],
    rows: Range<usize>,
    prior: usize,
    policy: NanPolicy,
) -> usize {
    if prior == 0 {
        return rows.start;
    }
    rows.filter(|&row| classify_row(inputs, row, policy) != KernelRow::Gap)
        .nth(prior - 1)
        .map_or(usize::MAX, |row| row + 1)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ObservationPlanTokens {
    classes: Option<volas_core::materialization::LayoutToken<volas_core::materialization::VecLayout<KernelRow>>>,
    selected: Option<volas_core::materialization::LayoutToken<volas_core::materialization::VecLayout<usize>>>,
}

impl ObservationPlanTokens {
    pub(crate) fn release(&self, plan: &mut volas_core::materialization::AllocPlan) {
        if let Some(classes) = &self.classes {
            plan.release_scratch(classes);
        }
        if let Some(selected) = &self.selected {
            plan.release_scratch(selected);
        }
    }
}

pub(crate) struct FundedObservationPlan<'f> {
    rows: Range<usize>,
    classes: Option<volas_core::materialization::ScratchGuard<'f, AdmittedVec<KernelRow>>>,
    _selected: Option<volas_core::materialization::ScratchGuard<'f, AdmittedVec<usize>>>,
}

impl FundedObservationPlan<'_> {
    pub(crate) fn row(&self, absolute: usize) -> KernelRow {
        if !self.rows.contains(&absolute) {
            KernelRow::Gap
        } else if let Some(classes) = &self.classes {
            classes.as_slice()[absolute - self.rows.start]
        } else {
            KernelRow::Value
        }
    }
}

impl ObservationPlan {
    pub(crate) fn plan_scratch(
        rows: Range<usize>,
        plan: &mut volas_core::materialization::AllocPlan,
        classify: impl Fn(usize) -> KernelRow,
    ) -> Result<ObservationPlanTokens> {
        if rows.is_empty() {
            return Ok(ObservationPlanTokens {
                classes: None,
                selected: None,
            });
        }
        let mut count = 0usize;
        let mut participating = rows.end..rows.end;
        let mut all_values = true;
        for absolute in rows.clone() {
            let class = classify(absolute);
            all_values &= class == KernelRow::Value;
            if class != KernelRow::Gap {
                if count == 0 {
                    participating.start = absolute;
                }
                count += 1;
                participating.end = absolute + 1;
            }
        }
        let classes = if all_values {
            None
        } else {
            Some(plan.scratch(volas_core::materialization::VecLayout::<KernelRow>::new(rows.len()))?)
        };
        let selected = if count == participating.len() {
            None
        } else {
            Some(plan.scratch(volas_core::materialization::VecLayout::<usize>::new(count))?)
        };
        Ok(ObservationPlanTokens { classes, selected })
    }

    pub(crate) fn classify_funded<'f>(
        rows: Range<usize>,
        tokens: ObservationPlanTokens,
        funded: &'f volas_core::materialization::FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
        classify: impl Fn(usize) -> KernelRow,
    ) -> Result<FundedObservationPlan<'f>> {
        let classes = if let Some(token) = tokens.classes {
            let mut classes = funded.alloc_scratch(token)?;
            for row in rows.clone() {
                classes.try_push(classify(row), aux_sink)?;
            }
            Some(classes)
        } else {
            None
        };
        let selected = if let Some(token) = tokens.selected {
            let mut selected = funded.alloc_scratch(token)?;
            if let Some(classes) = &classes {
                for (offset, class) in classes.as_slice().iter().enumerate() {
                    if *class != KernelRow::Gap {
                        selected.try_push(rows.start + offset, aux_sink)?;
                    }
                }
            }
            Some(selected)
        } else {
            None
        };
        Ok(FundedObservationPlan {
            rows,
            classes,
            _selected: selected,
        })
    }

    pub(crate) fn classify(
        rows: Range<usize>,
        sink: &mut AllocSink<'_, '_>,
        classify: impl Fn(usize) -> KernelRow,
    ) -> Result<Self> {
        let mut count = 0usize;
        let mut participating = rows.end..rows.end;
        let mut all_values = true;
        for absolute in rows.clone() {
            let class = classify(absolute);
            all_values &= class == KernelRow::Value;
            if class != KernelRow::Gap {
                if count == 0 {
                    participating.start = absolute;
                }
                count += 1;
                participating.end = absolute + 1;
            }
        }
        let dense_participating = count == participating.len();
        let classes = if all_values {
            None
        } else {
            let mut classes = sink.vec(rows.len())?;
            for row in rows.clone() {
                classes.try_push(classify(row), sink)?;
            }
            Some(classes)
        };
        let selected = if dense_participating {
            None
        } else {
            let mut selected = sink.vec(count)?;
            if let Some(classes) = &classes {
                for (offset, class) in classes.as_slice().iter().enumerate() {
                    if *class != KernelRow::Gap {
                        selected.try_push(rows.start + offset, sink)?;
                    }
                }
            }
            Some(selected)
        };
        Ok(Self { rows, participating, selected, classes })
    }

    pub(crate) fn row(&self, absolute: usize) -> KernelRow {
        if !self.rows.contains(&absolute) {
            KernelRow::Gap
        } else if let Some(classes) = &self.classes {
            classes.as_slice()[absolute - self.rows.start]
        } else {
            KernelRow::Value
        }
    }

    pub(crate) fn observations(&self) -> ObservationRows<'_> {
        self.selected.as_ref().map_or_else(
            || ObservationRows::Dense(self.participating.clone()),
            |selected| ObservationRows::Selected(selected.as_slice()),
        )
    }

    pub(crate) fn observed_before(&self, absolute: usize) -> usize {
        match self.observations() {
            ObservationRows::Dense(rows) => absolute.min(rows.end).saturating_sub(rows.start),
            ObservationRows::Selected(rows) => rows.partition_point(|&row| row < absolute),
        }
    }
}

/// Scatter a compact `f64` observation result back to its original `positions` in a `len`-row column.
pub(crate) fn scatter_f64_column(
    len: usize,
    positions: &[usize],
    compact: &Column,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let mut values = sink.vec(len)?;
    let mut obs = 0usize;
    for row in 0..len {
        if obs < positions.len() && positions[obs] == row {
            let ok = compact.is_valid(obs);
            values.try_push(if ok { compact.get_f64(obs) } else { 0.0 }, sink)?;
            obs += 1;
        } else {
            values.try_push(0.0, sink)?;
        }
    }
    let validity = {
        let mut valid = sink.validity(len)?;
        let mut obs = 0usize;
        for row in 0..len {
            if obs < positions.len() && positions[obs] == row {
                valid.push(compact.is_valid(obs))?;
                obs += 1;
            } else {
                valid.push(false)?;
            }
        }
        valid.finish()?
    };
    crate::buf::f64_column_from_admitted(values, validity, sink)
}

/// Whether every input has the same length — the shape a multi-input kernel that reads
/// its inputs unchecked requires; such a kernel gives an empty result otherwise.
#[inline]
pub(crate) fn same_len(inputs: &[&[f64]]) -> bool {
    inputs.windows(2).all(|w| w[0].len() == w[1].len())
}

/// Whether any operand of a numerical term is NaN.
/// Branch-free, so a term's check compiles to a select.
#[inline(always)]
pub(crate) fn any_of(reads: &[f64]) -> bool {
    reads.iter().fold(false, |acc, &x| acc | x.is_nan())
}

/// The per-row term rule: `value`, the term computed from `reads`, unless one of those
/// inputs is missing — then the term is missing (NaN) whatever `value` came out as.
#[inline(always)]
pub(crate) fn term(reads: &[f64], value: f64) -> f64 {
    if any_of(reads) { f64::NAN } else { value }
}

// Scalar adapters keep cold admission's array materialization out of the caller.
// IEEE infinities remain operands in the scalar price projections.
#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term2(a: f64, b: f64, value: f64) -> f64 {
    term(&[a, b], value)
}

#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term3(a: f64, b: f64, c: f64, value: f64) -> f64 {
    term(&[a, b, c], value)
}

#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term4(a: f64, b: f64, c: f64, d: f64, value: f64) -> f64 {
    term(&[a, b, c, d], value)
}

/// [`term`] for a term of several values (all missing together).
#[inline(always)]
pub(crate) fn terms<const K: usize>(reads: &[f64], values: [f64; K]) -> [f64; K] {
    if any_of(reads) { [f64::NAN; K] } else { values }
}

/// The finite-window rule over a whole series: set `out[i]` to NaN for every row `i`
/// whose window — the `span` rows of `x` ending at `i` — holds a missing value. For a
/// reduction that is not a running sum (an extremum, its position, a tracker's count):
/// its clean windows are already exact, and this leaves them alone. One scan when `x`
/// has a missing value, otherwise the scan that finds none.
#[inline(never)]
pub(crate) fn blank_windows(out: &mut [f64], x: &[f64], span: usize) {
    let n = out.len().min(x.len());
    if !any_nan(&x[..n]) {
        return;
    }
    blank_missing_windows(out, &x[..n], span);
}

#[cold]
#[inline(never)]
fn blank_missing_windows(out: &mut [f64], x: &[f64], span: usize) {
    blank_missing_slots(x, span, |i| out[i] = f64::NAN);
}

#[cold]
#[inline(never)]
fn blank_missing_slots(x: &[f64], span: usize, mut blank: impl FnMut(usize)) {
    let n = x.len();
    let first = x.iter().position(|v| v.is_nan()).unwrap_or(n);
    let mut last = first;
    for (i, &value) in x.iter().enumerate().skip(first) {
        if value.is_nan() { last = i; }
        if i - last < span { blank(i); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_observations(
        inputs: &[&Column],
        rows: Range<usize>,
        clock: KernelClock,
        options: IndicatorOptions,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<ObservationPlan> {
        validate_inputs(inputs, &rows, clock, options.nan_policy)?;
        ObservationPlan::classify(rows, sink, |row| classify_row(inputs, row, options.nan_policy))
    }

    impl ObservationPlan {
        fn publish(
            &self,
            values: Vec<f64>,
            validity: Validity,
            sink: &mut AllocSink<'_, '_>,
        ) -> Result<Column> {
            let count = self.observed_before(self.rows.end);
            if values.len() != count || !validity.covers(count) {
                return Err(VolasError::Shape("result does not match its observations".into()));
            }
            if count == self.rows.len() {
                return Column::f64_with(values, validity);
            }
            let len = self.rows.len();
            let mut output = sink.vec(len)?;
            let mut observed = 0;
            for absolute in self.rows.clone() {
                if self.row(absolute) != KernelRow::Gap {
                    let ok = validity.is_valid(observed);
                    output.try_push(if ok { values[observed] } else { 0.0 }, sink)?;
                    observed += 1;
                } else {
                    output.try_push(0.0, sink)?;
                }
            }
            let out_validity = {
                let mut out_validity = sink.validity(len)?;
                let mut observed = 0;
                for absolute in self.rows.clone() {
                    if self.row(absolute) != KernelRow::Gap {
                        out_validity.push(validity.is_valid(observed))?;
                        observed += 1;
                    } else {
                        out_validity.push(false)?;
                    }
                }
                out_validity.finish()?
            };
            crate::buf::f64_column_from_admitted(output, out_validity, sink)
        }
    }

    const NAN: f64 = f64::NAN;

    #[test]
    fn publication_scatter_keeps_absolute_rows_and_distinguishes_nan_from_warmup() {
        use volas_core::MemoryBudget;

        let source = Column::f64_with(
            vec![0.0, f64::INFINITY, NAN, NAN, 4.0],
            Validity::from_valid_iter(5, [true, true, false, true, true]).unwrap(),
        ).unwrap();
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let mut sink = scope.sink("observation test workspace");
        let rows = plan_observations(&[&source], 1..5, KernelClock::Recursive, IndicatorOptions::default(), &mut sink).unwrap();
        assert!(matches!(rows.observations(), ObservationRows::Selected([1, 3, 4])));
        assert_eq!(rows.observed_before(3), 1);
        assert_eq!(rows.row(1), KernelRow::Value);
        assert_eq!(rows.row(2), KernelRow::Gap);
        assert_eq!(rows.row(3), KernelRow::NaN);
        let validity = Validity::from_valid_iter(3, [true, true, false]).unwrap();
        let output = rows.publish(vec![f64::INFINITY, NAN, 0.0], validity, &mut sink).unwrap();
        drop(sink);
        scope.commit();
        assert_eq!(output.validity_mask(true).unwrap(), [true, false, true, false]);
        assert_eq!(output.get_f64(0), f64::INFINITY);
        assert!(output.get_f64(2).is_nan());
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// A per-row term that reads a missing input is missing, whatever value its formula
    /// came out as (a `max`, a comparison or a zero-base branch would step over it).
    #[test]
    fn a_term_reading_a_missing_input_is_missing() {
        assert!(any_of(&[1.0, NAN]) && !any_of(&[1.0, f64::INFINITY]) && !any_of(&[]));
        assert_eq!(term(&[1.0, 2.0], 3.0), 3.0);
        assert!(term(&[1.0, NAN], NAN.max(1.0)).is_nan());
        assert_eq!(term(&[f64::INFINITY], f64::INFINITY), f64::INFINITY);
        assert_eq!(terms(&[1.0], [1.0, 2.0]), [1.0, 2.0]);
        assert!(terms(&[NAN], [1.0, 2.0]).iter().all(|x| x.is_nan()));
    }

    /// A window holding a missing row is missing for exactly the rows whose window
    /// holds it; the rows before and after are left alone.
    #[test]
    fn a_window_holding_a_missing_row_is_blanked() {
        assert!(any_nan(&[1.0, NAN]) && !any_nan(&[1.0, 2.0]));
        let x = [1.0, 2.0, NAN, 4.0, 5.0, 6.0, NAN];
        let mut out = [9.0; 7];
        blank_windows(&mut out, &x, 3);
        assert_eq!(bits(&out), bits(&[9.0, 9.0, NAN, NAN, NAN, 9.0, NAN]));
        // span 1: the row itself only; nothing missing: untouched
        let mut out = [9.0; 7];
        blank_windows(&mut out, &x, 1);
        assert_eq!(bits(&out), bits(&[9.0, 9.0, NAN, 9.0, 9.0, 9.0, NAN]));
        let mut out = [9.0; 3];
        blank_windows(&mut out, &[1.0, 2.0, 3.0], 2);
        assert_eq!(out, [9.0; 3]);
        // An infinity participates in the calculation.
        let mut out = [9.0; 4];
        blank_windows(&mut out, &[1.0, f64::INFINITY, 3.0, 4.0], 2);
        assert_eq!(out, [9.0; 4]);
    }

    #[test]
    fn scan_checks_every_lane_and_tail() {
        for len in 0..=70 {
            let clean: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => f64::MAX,
                    1 => -f64::MAX,
                    2 => -0.0,
                    _ => 0.0,
                })
                .collect();
            assert!(!any_nan(&clean), "clean length {len}");
            for i in 0..len {
                for bad in [f64::NAN, -f64::NAN] {
                    let mut x = clean.clone();
                    x[i] = bad;
                    assert!(any_nan(&x), "length {len}, lane {i}, {bad}");
                }
            }
        }
    }

}
