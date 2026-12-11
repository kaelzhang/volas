use super::*;
use crate::column_kernel::{admit, output, run};
use crate::missing::{KernelClock, KernelRow, ObservationPlan, ObservationRows, classify_row, validate_inputs, validate_row_at};
use volas_core::{Clock, NanPolicy};

fn lagged<const N: usize>(
    inputs: [&Column; N], lag: usize, reads_current: bool, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
    evaluate: impl Fn([f64; N], [f64; N]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    validate_inputs(&inputs, &(0..0), KernelClock::Pointwise, NanPolicy::Propagate)?;
    if origin.checked_add(len).is_none() {
        return Err(VolasError::Value("indicator range overflows".into()));
    }
    let classify = |row| classify_row(&inputs, row, options.nan_policy);
    // Intermediate rows can advance the clock. Only the active endpoints are
    // operands of the expression.
    let current_blocks_gap = reads_current || options.window_clock == Clock::Observations;
    let integers = inputs.iter().any(|input| input.dtype() == volas_core::DType::I64);
    if options.nan_policy == NanPolicy::Raise || integers {
        let check = |(prior, row)| -> Result<()> {
            let previous = classify(prior);
            let current = classify(row);
            if previous == KernelRow::Gap || (current_blocks_gap && current == KernelRow::Gap) {
                return Ok(());
            }
            validate_row_at(&inputs, prior, origin + prior, options.nan_policy)?;
            if reads_current {
                validate_row_at(&inputs, row, origin + row, options.nan_policy)?;
            }
            Ok(())
        };
        if options.window_clock == Clock::Positions {
            (lag..len).map(|row| (row - lag, row)).try_for_each(check)?;
        } else {
            let observations = (0..len).filter(|&row| classify(row) != KernelRow::Gap);
            observations.clone().zip(observations.skip(lag)).try_for_each(check)?;
        }
    }
    let eval_pair = |row: usize, current_class: KernelRow, prior: usize, prior_class: KernelRow| {
        match (current_class, prior_class) {
            (_, KernelRow::Gap) => None,
            (KernelRow::NaN, _) if reads_current => Some(f64::NAN),
            (_, KernelRow::NaN) => Some(f64::NAN),
            _ => {
                let current = if reads_current { inputs.map(|input| input.get_f64(row)) } else { [0.0; N] };
                let previous = inputs.map(|input| input.get_f64(prior));
                Some(evaluate(current, previous))
            }
        }
    };
    if lag == 1 {
        return admit(len, 1, 0, budget, |_, admitted, slot| {
            let mut previous: Option<(usize, KernelRow)> = None;
            output(admitted, slot, len, (0..len).map(|row| {
                let current_class = classify(row);
                if current_blocks_gap && current_class == KernelRow::Gap { return None; }
                let (prior, prior_class) = if options.window_clock == Clock::Positions {
                    let prior = row.checked_sub(1)?;
                    (prior, classify(prior))
                } else {
                    previous.replace((row, current_class))?
                };
                eval_pair(row, current_class, prior, prior_class)
            }))
        });
    }
    admit(len, 1, ObservationPlan::scratch_bytes(len), budget, |workspace, admitted, slot| {
        let rows = ObservationPlan::classify(0..len, workspace, classify)?;
        let mut observed = 0usize;
        let observations = rows.observations();
        output(admitted, slot, len, (0..len).map(|row| {
            let current_class = rows.row(row);
            if current_blocks_gap && current_class == KernelRow::Gap { return None; }
            let prior = if options.window_clock == Clock::Positions {
                row.checked_sub(lag)?
            } else {
                let index = observed;
                observed += 1;
                match &observations {
                    ObservationRows::Dense(dense) => dense.start + index.checked_sub(lag)?,
                    ObservationRows::Selected(selected) => selected[index.checked_sub(lag)?],
                }
            };
            eval_pair(row, current_class, prior, rows.row(prior))
        }))
    })
}

macro_rules! momentum {
    ($name:ident, $metric:ident) => {
        pub fn $name(
            data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            let kernel = IndicatorKernel::LaggedMomentum { period, metric: Momentum::$metric };
            IndicatorCodec::new(kernel, options)?.column(&[data], 0, budget)
        }
    };
}

momentum!(mom, Mom);
momentum!(roc, Roc);
momentum!(rocp, Rocp);
momentum!(rocr, Rocr);
momentum!(rocr100, Rocr100);

pub fn change(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    lagged([data], period - 1, true, 0, options, budget, |[current], [prior]| Momentum::Change.value(current, prior))
}

pub fn tr(
    high: &Column, low: &Column, close: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::TrueRange, options)?.column(&[high, low, close], 0, budget)
}

pub fn cdp(
    high: &Column, low: &Column, close: &Column, line: CdpLine, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    cdp_from(high, low, close, line, 0, options, budget)
}

pub fn cdp_from(
    high: &Column, low: &Column, close: &Column, line: CdpLine, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    prior_level([high, low, close], origin, options, budget, |values| raw::cdp_level(values, line))
}

pub fn pivot_points(
    high: &Column, low: &Column, close: &Column, line: PivotLine,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    pivot_points_from(high, low, close, line, 0, options, budget)
}

pub fn pivot_points_from(
    high: &Column, low: &Column, close: &Column, line: PivotLine, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    prior_level([high, low, close], origin, options, budget, |values| raw::pivot_level(values, line))
}

fn prior_level(
    inputs: [&Column; 3], origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
    project: impl Fn([f64; 3]) -> f64,
) -> Result<Column> {
    lagged(inputs, 1, false, origin, options, budget, |_, prior| project(prior))
}

pub fn generic_ma(
    data: &Column, period: usize, matype: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    validate_period(period)?;
    let stage = raw::MaStage::new(period, matype)
        .ok_or_else(|| VolasError::Value("unknown moving average type".into()))?;
    IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), options)?.column(&[data], origin, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn ichimoku(
    high: &Column, low: &Column, close: &Column, tenkan: usize, kijun: usize, senkou_b: usize,
    line: IchimokuLine, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    for value in [tenkan, kijun, senkou_b] {
        validate_period(value)?;
    }
    if high.len() != close.len() || low.len() != close.len() {
        return Err(VolasError::Shape("Ichimoku operand lengths differ".into()));
    }
    match line {
        IchimokuLine::Tenkan => midprice(high, low, tenkan, origin, options, budget),
        IchimokuLine::Kijun => midprice(high, low, kijun, origin, options, budget),
        IchimokuLine::Chikou => pointwise([close], origin, options, budget, |[close]| close),
        IchimokuLine::SenkouA | IchimokuLine::SenkouB => {
            let (period, lines, suffix_period) = match line {
                IchimokuLine::SenkouA => (tenkan.max(kijun), 4, kijun),
                _ => (senkou_b, 2, senkou_b),
            };
            let lookback = warmup(period).saturating_add(kijun);
            batch::evaluate_with_support([high, low], lookback, [&[(kijun, lookback)]; 2], origin, options, budget, |[high, low], workspace| {
                let suffix = if suffix_period <= high.len() {
                    suffix_period as u128 * size_of::<(f64, f64)>() as u128
                } else {
                    0
                };
                workspace.check(high.len(), crate::raw::KernelWorkset::values(high.len()).peak_bytes * lines + suffix)?;
                // These two lines do not use the close.
                raw::ichimoku_with_workspace(high, low, high, tenkan, kijun, senkou_b, line, false, Some(&workspace))
            })
        }
    }
}

/// Confirm a causal pivot high/low: a bar's extremum over `[i - left, i + right]`
/// is emitted only at the confirmation bar `i + right`, with no back-fill of earlier rows.
pub fn pivot(
    source: &Column, left: usize, right: usize, high: bool, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let lookback = left.saturating_add(right);
    let len = source.len();
    run(&[source], origin, KernelClock::Window { span: lookback.saturating_add(1) }, options, 1, budget, |rows, _, admitted, slot| {
        let observations = rows.observations();
        let position = |row| match &observations {
            ObservationRows::Dense(positions) => positions.start + row,
            ObservationRows::Selected(positions) => positions[row],
        };
        let positions = options.window_clock == Clock::Positions;
        let mut observed = 0usize;
        output(admitted, slot, len, (0..len).map(|absolute| {
            if rows.row(absolute) == KernelRow::Gap {
                return None;
            }
            let row = if positions { absolute } else {
                let row = observed;
                observed += 1;
                row
            };
            let first = row.checked_sub(lookback)?;
            let absolute_at = |row| if positions { row } else { position(row) };
            let window = first..=row;
            if window.clone().any(|row| rows.row(absolute_at(row)) == KernelRow::Gap) {
                return None;
            }
            if window.clone().any(|row| rows.row(absolute_at(row)) == KernelRow::NaN) {
                return Some(f64::NAN);
            }
            let pivot = row - right;
            let value = source.get_f64(absolute_at(pivot));
            window.into_iter().all(|row| {
                if row == pivot {
                    return true;
                }
                let other = source.get_f64(absolute_at(row));
                if high { value > other } else { value < other }
            }).then_some(value)
        }))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn kdj_k(
    high: &Column, low: &Column, close: &Column, period_rsv: usize, period_k: usize, init: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    kdj([high, low, close], period_rsv, period_k, 1, init, KdjLine::K, options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn kdj_d(
    high: &Column, low: &Column, close: &Column, period_rsv: usize, period_k: usize, period_d: usize, init: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    kdj([high, low, close], period_rsv, period_k, period_d, init, KdjLine::D, options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn kdj_j(
    high: &Column, low: &Column, close: &Column, period_rsv: usize, period_k: usize, period_d: usize, init: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    kdj([high, low, close], period_rsv, period_k, period_d, init, KdjLine::J, options, budget)
}

#[allow(clippy::too_many_arguments)]
fn kdj(
    inputs: [&Column; 3], period_rsv: usize, period_k: usize, period_d: usize, init: f64,
    line: KdjLine, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::Kdj { period_rsv, period_k, period_d, init, line };
    IndicatorCodec::new(kernel, options)?.column(&inputs, 0, budget)
}

/// Apply O(1) trailing Kleene AND over the last `period` three-valued truths,
/// admitting the output boolean column and validity bitmap through `budget`.
fn kleene_all_column(
    role: &'static str,
    rows: usize,
    period: usize,
    budget: &mut MemoryBudget,
    mut truth_at: impl FnMut(usize) -> Option<bool>,
) -> Result<Column> {
    use volas_core::{BufferKind, DType, Lifetime, MaterializationPlan, SharingMode, ValiditySpec};

    let mut plan = MaterializationPlan::new(role, rows);
    let slot = plan.next_slot();
    plan.push(BufferKind::FixedColumn {
        dtype: DType::Bool, rows, spare: 0, validity: ValiditySpec::Bitmap { rows },
    }, SharingMode::Owned, Lifetime::Persistent);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let mut values = admitted.alloc_vec(slot, rows)?;
    let mut validity = admitted.alloc_validity_builder(slot, rows)?;

    let (mut last_false, mut last_unknown) = (None, None);
    for row in 0..rows {
        match truth_at(row) {
            Some(true) => {}
            Some(false) => last_false = Some(row),
            None => last_unknown = Some(row),
        }
        let left = (row + 1).saturating_sub(period);
        let has_false = last_false.is_some_and(|at| at >= left);
        let known = period != 0 && (has_false
            || (row + 1 >= period && last_unknown.is_none_or(|at| at < left)));
        values.push(known && !has_false);
        validity.extend([known]);
    }
    let result = Column::bool_with(values, validity.finish())?;
    admitted.finish();
    scope.commit();
    Ok(result)
}

/// Compare consecutive observations (or positions under `Clock::Positions`) and apply
/// Kleene AND to the last `repeat` comparisons.
pub fn increase(
    data: &Column, repeat: usize, direction: i32, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    increase_from(data, repeat, direction, 0, options, budget)
}

/// [`increase`] reporting participating `NaN` errors against `origin`-based absolute rows.
pub fn increase_from(
    data: &Column, repeat: usize, direction: i32, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use std::cmp::Ordering;

    data.require_numeric()?;
    let len = data.len();
    if origin.checked_add(len).is_none() {
        return Err(VolasError::Value("indicator range overflows".into()));
    }
    let integers = data.as_i64();
    let classify = |row| classify_row(&[data], row, options.nan_policy);
    if options.nan_policy == NanPolicy::Raise && repeat > 0 && integers.is_none() {
        if options.window_clock == Clock::Positions {
            for row in 1..len {
                if classify(row - 1) != KernelRow::Gap && classify(row) != KernelRow::Gap {
                    validate_row_at(&[data], row - 1, origin + row - 1, options.nan_policy)?;
                    validate_row_at(&[data], row, origin + row, options.nan_policy)?;
                }
            }
        } else {
            let mut prev: Option<usize> = None;
            for row in 0..len {
                if classify(row) == KernelRow::Gap { continue; }
                if let Some(p) = prev.replace(row) {
                    validate_row_at(&[data], p, origin + p, options.nan_policy)?;
                    validate_row_at(&[data], row, origin + row, options.nan_policy)?;
                }
            }
        }
    }
    let desired = match direction.signum() {
        1 => Some(Ordering::Greater),
        -1 => Some(Ordering::Less),
        _ => None,
    };
    let compare = |row: usize, previous: usize| {
        let order = match integers {
            Some(values) => Some(values[row].cmp(&values[previous])),
            None => data.get_f64(row).partial_cmp(&data.get_f64(previous)),
        };
        desired.is_some_and(|want| order == Some(want))
    };
    if options.window_clock == Clock::Positions {
        return kleene_all_column("increase output", len, repeat, budget, |row| {
            let previous = row.checked_sub(1)
                .filter(|&p| classify(p) != KernelRow::Gap && classify(row) != KernelRow::Gap)?;
            Some(compare(row, previous))
        });
    }
    let output = volas_core::materialization::BufferKind::FixedColumn {
        dtype: volas_core::DType::Bool,
        rows: len,
        spare: 0,
        validity: volas_core::materialization::ValiditySpec::Bitmap { rows: len },
    };
    let mut plan = volas_core::materialization::MaterializationPlan::new("increase output", len);
    let slot = plan.push(output, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let mut values = admitted.alloc_vec(slot, len)?;
    let mut validity = admitted.alloc_validity_builder(slot, len)?;
    let mut prev_row: Option<usize> = None;
    let mut observed = 0usize;
    let mut last_false: Option<usize> = None;
    let mut last_unknown: Option<usize> = None;
    for row in 0..len {
        if classify(row) == KernelRow::Gap {
            values.push(false);
            validity.extend([false]);
            continue;
        }
        let step = prev_row.replace(row).map(|previous| compare(row, previous));
        match step {
            Some(true) => {}
            Some(false) => last_false = Some(observed),
            None => last_unknown = Some(observed),
        }
        let left = (observed + 1).saturating_sub(repeat);
        let has_false = last_false.is_some_and(|at| at >= left);
        let known = repeat != 0 && (has_false
            || (observed + 1 >= repeat && last_unknown.is_none_or(|at| at < left)));
        observed += 1;
        values.push(known && !has_false);
        validity.extend([known]);
    }
    let result = Column::bool_with(values, validity.finish())?;
    admitted.finish();
    scope.commit();
    Ok(result)
}

/// Apply Kleene AND to the last `period` truth values of a numeric or boolean column.
pub fn repeat(
    data: &Column, period: usize, budget: &mut MemoryBudget,
) -> Result<Column> {
    data.require_numeric()?;
    kleene_all_column("repeat output", data.len(), period, budget, |row| data.truth_at(row))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn increase_raise_keeps_exact_i64_and_reports_origin() {
        let mut budget = MemoryBudget::host_default();
        let raise_obs = IndicatorOptions {
            nan_policy: NanPolicy::Raise,
            window_clock: Clock::Observations,
            ..Default::default()
        };
        let raise_pos = IndicatorOptions {
            nan_policy: NanPolicy::Raise,
            window_clock: Clock::Positions,
            ..Default::default()
        };
        let large = 1i64 << 53;
        let ints = Column::i64_from_options([Some(large), Some(large + 1), None, Some(large + 2)]);
        let out = increase(&ints, 1, 1, raise_obs, &mut budget).unwrap();
        let bits: Vec<_> = (0..out.len()).map(|i| out.is_valid(i).then(|| out.as_bool().unwrap()[i])).collect();
        assert_eq!(bits, [None, Some(true), None, Some(true)]);

        let obs_nan = Column::f64_with(
            vec![1.0, 0.0, f64::NAN],
            volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap(),
        ).unwrap();
        let err = increase_from(&obs_nan, 1, 1, 100, raise_obs, &mut budget).unwrap_err();
        assert!(matches!(&err, VolasError::Value(m) if m.ends_with(" at row 102")), "{err}");

        let pos_nan = Column::f64(vec![1.0, 2.0, f64::NAN]);
        let err = increase_from(&pos_nan, 1, 1, 100, raise_pos, &mut budget).unwrap_err();
        assert!(matches!(&err, VolasError::Value(m) if m.ends_with(" at row 102")), "{err}");

        let omit_obs = IndicatorOptions {
            nan_policy: NanPolicy::Omit,
            window_clock: Clock::Observations,
            ..Default::default()
        };
        let with_nan = Column::f64(vec![1.0, f64::NAN, 2.0, 1.5]);
        let out = increase(&with_nan, 1, 1, omit_obs, &mut budget).unwrap();
        let bits: Vec<_> = (0..out.len()).map(|i| out.is_valid(i).then(|| out.as_bool().unwrap()[i])).collect();
        assert_eq!(bits, [None, None, Some(true), Some(false)]);

        let overflow = increase_from(&with_nan, 1, 1, usize::MAX, raise_obs, &mut budget).unwrap_err();
        assert!(matches!(overflow, VolasError::Value(_)), "{overflow}");
    }
}
