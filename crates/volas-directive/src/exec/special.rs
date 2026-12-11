//! Non-recurrence command dispatch — statistical windows, clock checks,
//! candlestick patterns, and `repeat`/`style`.

use super::*;
use volas_core::{Result, VolasError};
use crate::types::ArgValue;
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Clock, Column, QuantileInterpolation, RankMethod};

/// Bind the same metric for both the working plan and the rolling kernel.
fn window_metric(name: &str, args: &[ArgValue]) -> Option<(WindowMetric, usize)> {
    use WindowMetric::*;
    let metric = match name {
        "median" => Median,
        "quantile" => Quantile { q: arg_f64(args, 1), interpolation: QuantileInterpolation::Linear },
        "rank" => Rank { method: RankMethod::Max, ascending: true, pct: true },
        "skew" => Skew,
        "kurt" => Kurt,
        "sem" => Sem(1),
        "dev" => Dev,
        "mode" => Mode,
        _ => return None,
    };
    Some((metric, arg_usize(args, 0)))
}

/// Statistical window directives follow `options.window_clock` (observation clock by
/// default; positional when `window_clock == Clock::Positions`).
pub(crate) fn window_request(name: &str, args: &[ArgValue], options: IndicatorOptions) -> Option<WindowRequest> {
    let (metric, period) = window_metric(name, args)?;
    Some(WindowRequest::Trailing {
        window: period, min_periods: period, center: false, metric,
        options: volas_core::ReductionOptions {
            skipna: true, min_count: period, nan_policy: options.nan_policy,
        },
    })
}

pub(crate) fn validate_clocks(cmd: &crate::exec_resume::BoundCommand<'_>, options: IndicatorOptions) -> Result<()> {
    if options.recursive_clock == Clock::Positions
        && crate::exec_resume::recurrence::kernel(cmd)?
            .is_some_and(|kernel| !kernel.supports_recursive_position_clock())
    {
        return Err(VolasError::Directive(format!("'{}' does not support recursive_clock=positions", cmd.name)));
    }
    Ok(())
}

pub(super) fn window(ops: &Operands<'_>, request: WindowRequest) -> Result<Column> {
    let close = ops.column(0, "close")?;
    let frame = ops.frame().with_resident(owned_bytes(&close));
    let options = frame.options();
    if options.window_clock == Clock::Observations {
        return observation_window(&close, request, ops.origin(), options, &mut frame.budget());
    }
    request.run_from(&close, None, ops.origin(), &mut frame.budget())
}

fn observation_window(
    close: &Column,
    request: WindowRequest,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut volas_core::MemoryBudget,
) -> Result<Column> {
    let WindowRequest::Trailing { metric, .. } = request else {
        return request.run_from(close, None, origin, budget);
    };
    let policy = if matches!(metric, WindowMetric::Rank { .. }) {
        volas_core::NanPolicy::Propagate
    } else {
        options.nan_policy
    };
    let n = close.len();
    let is_float = close.dtype().is_float();
    let omit_nan = policy == volas_core::NanPolicy::Omit && is_float;
    let has_gaps = close.has_missing()
        || (omit_nan && (0..n).any(|row| close.is_valid(row) && close.get_f64(row).is_nan()));
    if !has_gaps {
        return request.run_from(close, None, origin, budget);
    }
    close.require_numeric()?;
    if let Some(values) = close.as_i64() {
        for (row, &value) in values.iter().enumerate() {
            if close.is_valid(row) && !volas_core::numeric::in_f64_domain(value) {
                return Err(volas_core::numeric::outside_f64_domain(value, "an indicator")
                    .map_message(|msg| format!("{msg} at row {}", origin + row)));
            }
        }
    } else if policy == volas_core::NanPolicy::Raise && is_float {
        for row in 0..n {
            if close.is_valid(row) && close.get_f64(row).is_nan() {
                return Err(VolasError::Value(format!(
                    "NaN in an indicator input at row {}",
                    origin + row
                )));
            }
        }
    }
    let is_gap = |row: usize| !close.is_valid(row) || (omit_nan && close.get_f64(row).is_nan());
    let count = (0..n).filter(|&row| !is_gap(row)).count();
    let mut scope = budget.scope();
    if count == 0 {
        let out = Column::na_of(volas_core::DType::F64, n)?;
        let out_bytes = out.storage_bytes();
        scope.commit_net(n, out_bytes, "windowed column bytes")?;
        return Ok(out);
    }
    let compact_bytes = count as u128 * (size_of::<usize>() as u128 + 8);
    scope.check_transient(count, compact_bytes, "windowed column bytes")?;
    let mut positions = Vec::new();
    volas_core::reserve_row_storage(count, "windowed column bytes", |c| positions.try_reserve_exact(c))?;
    let mut compact_vals = Vec::new();
    volas_core::reserve_row_storage(count, "windowed column bytes", |c| compact_vals.try_reserve_exact(c))?;
    for row in 0..n {
        if !is_gap(row) {
            positions.push(row);
            compact_vals.push(close.get_f64(row));
        }
    }
    let compact_col = Column::f64(compact_vals);
    let compact_out = request.run_from(&compact_col, None, 0, &mut scope)?;
    drop(compact_col);
    let out_bytes = n as u128 * 8 + n.div_ceil(64) as u128 * 8;
    scope.check_transient(
        n,
        out_bytes + count as u128 * size_of::<usize>() as u128,
        "windowed column bytes",
    )?;
    let mut values = Vec::new();
    volas_core::reserve_row_storage(n, "windowed column bytes", |c| values.try_reserve_exact(c))?;
    values.resize(n, 0.0);
    let mut obs = 0usize;
    let validity = volas_core::Validity::from_valid_iter(
        n,
        (0..n).map(|row| {
            if obs < positions.len() && positions[obs] == row {
                let ok = compact_out.is_valid(obs);
                if ok {
                    values[row] = compact_out.get_f64(obs);
                }
                obs += 1;
                ok
            } else {
                false
            }
        }),
    )?;
    drop((compact_out, positions));
    let out = Column::f64_with(values, validity)?;
    let bytes = out.storage_bytes();
    scope.commit_net(n, bytes, "windowed column bytes")?;
    Ok(out)
}

#[expect(clippy::ptr_arg, reason = "budgeting depends on whether the operand owns its column")]
pub(super) fn owned_bytes(input: &std::borrow::Cow<'_, Column>) -> u128 {
    match input {
        std::borrow::Cow::Owned(column) => column.storage_bytes(),
        std::borrow::Cow::Borrowed(_) => 0,
    }
}

pub(super) fn style(ops: &Operands<'_>, bullish: bool) -> Result<Column> {
    let open = ops.column(0, "open")?;
    let close = ops.column_in(1, "close", owned_bytes(&open))?;
    let op = if bullish { crate::types::Op::Gt } else { crate::types::Op::Lt };
    let frame = ops.frame().with_resident(owned_bytes(&open) + owned_bytes(&close));
    crate::element::binary_column(op, &close, &open, ops.origin(), frame.storage())
}

pub(super) fn repeat(ops: &Operands<'_>, period: usize) -> Result<Column> {
    let column = ops.column(0, "")?;
    let frame = ops.frame().with_resident(owned_bytes(&column));
    volas_compute::indicators::repeat(&column, period, &mut frame.budget())
}

pub(super) fn candle(ops: &Operands<'_>, pattern: &str, args: &[ArgValue]) -> Result<Column> {
    use volas_compute::indicators::{CandleColumnPattern, candle_column_pattern};

    let (pattern, _) = candle_column_pattern(pattern).expect("candle pattern validated by command binding");

    let open = ops.column(0, "open")?;
    let mut owned = owned_bytes(&open);
    let high = ops.column_in(1, "high", owned)?;
    owned += owned_bytes(&high);
    let low = ops.column_in(2, "low", owned)?;
    owned += owned_bytes(&low);
    let close = ops.column_in(3, "close", owned)?;
    owned += owned_bytes(&close);
    let frame = ops.frame().with_resident(owned);
    let mut budget = frame.budget();
    let origin = ops.origin();
    let options = frame.options();
    match pattern {
        CandleColumnPattern::Plain(kernel) => kernel(&open, &high, &low, &close, origin, options, &mut budget),
        CandleColumnPattern::Penetration { f, .. } => {
            f(&open, &high, &low, &close, arg_f64(args, 0), origin, options, &mut budget)
        }
    }
}

#[cfg(test)]
mod tests {
    use volas_core::{Column, DataFrame, IndicatorOptions, NanPolicy, Validity};
    use crate::{execute, parse};

    fn bool_options(col: &Column) -> Vec<Option<bool>> {
        let bools = col.as_bool().unwrap();
        (0..col.len()).map(|i| col.is_valid(i).then_some(bools[i])).collect()
    }

    #[test]
    fn style_directives_match_open_close_comparisons_and_missing_rows() {
        let df_bull = DataFrame::new(
            vec!["open".into(), "close".into()],
            vec![
                Column::f64_with(vec![1.0, 2.0, 0.0], Validity::from_valid_iter(3, [true, true, false]).unwrap()).unwrap(),
                Column::f64(vec![2.0, 1.0, 3.0]),
            ],
            None,
        ).unwrap();
        let bull = execute(&df_bull, &parse("style.bullish").unwrap(), IndicatorOptions::default()).unwrap();
        assert_eq!(bool_options(&bull), vec![Some(true), Some(false), None]);

        let df_bear = DataFrame::new(
            vec!["open".into(), "close".into()],
            vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![2.0, 1.0])],
            None,
        ).unwrap();
        let bear = execute(&df_bear, &parse("style.bearish").unwrap(), IndicatorOptions::default()).unwrap();
        assert_eq!(bool_options(&bear), vec![Some(false), Some(true)]);
    }

    #[test]
    fn style_directives_preserve_nonfinite_ieee_values_and_read_footprints() {
        let c: Vec<f64> = (0..80).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect();
        let original = [
            c.iter().map(|x| x - 1.0).collect::<Vec<_>>(),
            c.iter().map(|x| x + 2.0).collect::<Vec<_>>(),
            c.iter().map(|x| x - 2.0).collect::<Vec<_>>(),
            c,
            vec![1000.0; 80],
        ];
        let opts = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
        let eval = |x: &[Vec<f64>; 5]| -> [Vec<Option<bool>>; 2] {
            let df = DataFrame::new(
                vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
                x.iter().map(|v| Column::f64(v.clone())).collect(),
                None,
            ).unwrap();
            [
                bool_options(&execute(&df, &parse("style.bullish").unwrap(), opts).unwrap()),
                bool_options(&execute(&df, &parse("style.bearish").unwrap(), opts).unwrap()),
            ]
        };
        let baseline = eval(&original);
        for slot in 0..5 {
            for lane in [0, 1, 31, 63, 79] {
                for bad in [f64::INFINITY, f64::NEG_INFINITY] {
                    let mut inf = original.clone();
                    let mut nan = original.clone();
                    inf[slot][lane] = bad;
                    nan[slot][lane] = f64::NAN;
                    let infinite = eval(&inf);
                    let poisoned = eval(&nan);
                    let first_read = if matches!(slot, 0 | 3) { lane } else { 80 };
                    for k in 0..2 {
                        assert_eq!(infinite[k][..first_read], baseline[k][..first_read]);
                        assert_eq!(poisoned[k][..first_read], baseline[k][..first_read]);
                        if matches!(slot, 0 | 3) {
                            assert_eq!(poisoned[k][lane], Some(false));
                        }
                    }
                }
            }
        }
    }
}
