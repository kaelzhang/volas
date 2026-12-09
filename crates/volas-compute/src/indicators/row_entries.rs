use super::*;
use crate::column_kernel::{admit, output, run};
use crate::missing::{KernelClock, KernelRow, ObservationPlan, ObservationRows, classify_row, input_error_at_row, validate_inputs};
use volas_core::{Clock, NanPolicy};

fn lagged(
    data: &Column, lag: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
    evaluate: impl Fn(f64, f64) -> f64,
) -> Result<Column> {
    let len = data.len();
    let inputs = [data];
    data.require_numeric()?;
    let classify = |row| classify_row(&inputs, row, options.nan_policy);
    // Intermediate rows can advance the clock. Only the two endpoints are
    // operands of the expression.
    if options.nan_policy == NanPolicy::Raise || data.as_i64().is_some() {
        let check = |(prior, row)| {
            let previous = classify(prior);
            let current = classify(row);
            if previous == KernelRow::Gap || current == KernelRow::Gap {
                return Ok(());
            }
            if options.nan_policy == NanPolicy::Raise && (previous == KernelRow::NaN || current == KernelRow::NaN) {
                return Err(input_error_at_row(VolasError::Value("NaN in an indicator operand".into()), row));
            }
            if let Some(values) = data.as_i64() {
                for value in [values[prior], values[row]] {
                    if !volas_core::numeric::in_f64_domain(value) {
                        return Err(input_error_at_row(volas_core::numeric::outside_f64_domain(value, "a lagged indicator"), row));
                    }
                }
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
    admit(len, 1, ObservationPlan::scratch_bytes(len), budget, |workspace, admitted, slot| {
        let rows = ObservationPlan::classify(0..len, workspace, classify)?;
        let mut observed = 0usize;
        let observations = rows.observations();
        output(admitted, slot, len, (0..len).map(|row| {
            if rows.row(row) == KernelRow::Gap { return None; }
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
            match (rows.row(row), rows.row(prior)) {
                (_, KernelRow::Gap) => None,
                (KernelRow::NaN, _) | (_, KernelRow::NaN) => Some(f64::NAN),
                _ => Some(evaluate(data.get_f64(row), data.get_f64(prior))),
            }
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
    lagged(data, period - 1, options, budget, |current, prior| Momentum::Change.value(current, prior))
}

pub fn tr(
    high: &Column, low: &Column, close: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::TrueRange, options)?.column(&[high, low, close], 0, budget)
}

pub fn cdp(
    high: &Column, low: &Column, close: &Column, line: CdpLine, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    prior_level([high, low, close], options, budget, |values| raw::cdp_level(values, line))
}

pub fn pivot_points(
    high: &Column, low: &Column, close: &Column, line: PivotLine,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    prior_level([high, low, close], options, budget, |values| raw::pivot_level(values, line))
}

fn prior_level(
    inputs: [&Column; 3], options: IndicatorOptions, budget: &mut MemoryBudget,
    project: impl Fn([f64; 3]) -> f64,
) -> Result<Column> {
    let len = inputs[0].len();
    if options.window_clock == Clock::Positions {
        let rows = 0..len.saturating_sub(1);
        validate_inputs(&inputs, &rows, KernelClock::Pointwise, options.nan_policy)?;
        return admit(len, 1, 0, budget, |_, admitted, slot| {
            output(admitted, slot, len, (0..len).map(|row| {
                let previous = row.checked_sub(1)?;
                match classify_row(&inputs, previous, options.nan_policy) {
                    KernelRow::Gap => None,
                    KernelRow::NaN => Some(f64::NAN),
                    KernelRow::Value => Some(project(inputs.map(|input| input.get_f64(previous)))),
                }
            }))
        });
    }
    if inputs.iter().any(|input| input.len() != len) {
        return Err(VolasError::Shape("operand lengths or observation range differ".into()));
    }
    for input in inputs {
        input.require_numeric()?;
    }
    let classify = |row| classify_row(&inputs, row, options.nan_policy);
    let integers = inputs.iter().any(|input| input.dtype() == volas_core::DType::I64);
    if integers || options.nan_policy == NanPolicy::Raise {
        let mut previous = None;
        for row in 0..len {
            let class = classify(row);
            if class == KernelRow::Gap {
                continue;
            }
            if let Some((prior, prior_class)) = previous {
                if options.nan_policy == NanPolicy::Raise && prior_class == KernelRow::NaN {
                    return Err(VolasError::Value(format!("NaN in an indicator input at row {prior}")));
                }
                if integers {
                    for input in inputs {
                        if let Some(values) = input.as_i64() {
                            let value = values[prior];
                            if !volas_core::numeric::in_f64_domain(value) {
                                return Err(input_error_at_row(
                                    volas_core::numeric::outside_f64_domain(value, "an indicator"),
                                    prior,
                                ));
                            }
                        }
                    }
                }
            }
            previous = Some((row, class));
        }
    }
    admit(len, 1, 0, budget, |_, admitted, slot| {
        let mut previous = None;
        output(admitted, slot, len, (0..len).map(|row| {
            let class = classify(row);
            if class == KernelRow::Gap {
                return None;
            }
            let (prior, prior_class) = previous.replace((row, class))?;
            match prior_class {
                KernelRow::Gap => None,
                KernelRow::NaN => Some(f64::NAN),
                KernelRow::Value => Some(project(inputs.map(|input| input.get_f64(prior)))),
            }
        }))
    })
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
    line: IchimokuLine, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    for value in [tenkan, kijun, senkou_b] {
        validate_period(value)?;
    }
    if high.len() != close.len() || low.len() != close.len() {
        return Err(VolasError::Shape("Ichimoku operand lengths differ".into()));
    }
    match line {
        IchimokuLine::Tenkan => midprice(high, low, tenkan, options, budget),
        IchimokuLine::Kijun => midprice(high, low, kijun, options, budget),
        IchimokuLine::Chikou => pointwise([close], options, budget, |[close]| close),
        IchimokuLine::SenkouA | IchimokuLine::SenkouB => {
            let period = if matches!(line, IchimokuLine::SenkouA) { tenkan.max(kijun) } else { senkou_b };
            let lookback = warmup(period).saturating_add(kijun);
            batch::evaluate_with_support([high, low], lookback, [&[(kijun, lookback)]; 2], options, budget, |[high, low], _| {
                // These two lines do not use the close.
                Ok(raw::ichimoku(high, low, high, tenkan, kijun, senkou_b, line))
            })
        }
    }
}

pub fn pivot(
    source: &Column, left: usize, right: usize, high: bool, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let lookback = left.saturating_add(right);
    let len = source.len();
    run(&[source], KernelClock::Window { span: lookback.saturating_add(1) }, options, 1, budget, |rows, _, admitted, slot| {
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

/// Compare consecutive positions and apply Kleene AND to the last `repeat` comparisons.
pub fn increase(
    data: &Column, repeat: usize, direction: i32, _options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use std::cmp::Ordering;
    use volas_core::{BufferKind, DType, Lifetime, MaterializationPlan, SharingMode, ValiditySpec};

    data.require_numeric()?;
    let rows = data.len();
    let mut plan = MaterializationPlan::new("increase output", rows);
    let slot = plan.next_slot();
    plan.push(BufferKind::FixedColumn {
        dtype: DType::Bool, rows, spare: 0, validity: ValiditySpec::Bitmap { rows },
    }, SharingMode::Owned, Lifetime::Persistent);
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let mut values = admitted.alloc_vec(slot, rows)?;
    let mut validity = admitted.alloc_validity_builder(slot, rows)?;

    let desired = match direction.signum() {
        1 => Some(Ordering::Greater),
        -1 => Some(Ordering::Less),
        _ => None,
    };
    let integers = data.as_i64();
    let (mut last_false, mut last_unknown) = (None, None);
    for row in 0..rows {
        match row.checked_sub(1).filter(|&previous| data.is_valid(previous) && data.is_valid(row)) {
            None => last_unknown = Some(row),
            Some(previous) => {
                let order = match integers {
                    Some(values) => Some(values[row].cmp(&values[previous])),
                    None => data.get_f64(row).partial_cmp(&data.get_f64(previous)),
                };
                if !desired.is_some_and(|want| order == Some(want)) {
                    last_false = Some(row);
                }
            }
        }
        let left = (row + 1).saturating_sub(repeat);
        let has_false = last_false.is_some_and(|at| at >= left);
        let known = repeat != 0 && (has_false
            || (row + 1 >= repeat && last_unknown.is_none_or(|at| at < left)));
        values.push(known && !has_false);
        validity.extend([known]);
    }
    let result = Column::bool_with(values, validity.finish())?;
    admitted.finish();
    scope.commit();
    Ok(result)
}
