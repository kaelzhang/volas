//! Prove which outputs can be recomputed from a retained suffix.

use std::{borrow::Cow, ops::Range};

use volas_core::{Clock, Column, DataFrame, IndicatorOptions, NanPolicy, Result};

use crate::exec::{operand, execute_with_resident};
use crate::spec::History;
use crate::types::{Ast, Bound, BoundNode, Command, Node};

fn uses_observations(cmd: &Command<Bound>, options: IndicatorOptions) -> bool {
    let name = cmd.name.as_str();
    // MAVP's bank needs enough complete inputs to leave its warm-up even
    // when the seeded averages subsequently consume physical positions.
    name == "mavp" || (options.window_clock == Clock::Observations
        && !matches!(name, "increase" | "repeat" | "cdp" | "pivot_points")
        && crate::exec::cycle::window_request(name, &cmd.args.values, options).is_none())
}

/// These slots advance the trailing window. Other inputs can affect the
/// result at its own row, such as the current close read by Williams %R.
fn history_slots(cmd: &Command<Bound>) -> Range<usize> {
    match (cmd.name.as_str(), cmd.sub.as_deref()) {
        ("tr", _) => 2..3,
        ("willr" | "rsv", _) | ("stochf", Some("k")) => 0..2,
        _ => input_slots(cmd),
    }
}

fn input_slots(cmd: &Command<Bound>) -> Range<usize> {
    match (cmd.name.as_str(), cmd.sub.as_deref()) {
        ("ichimoku", Some("chikou")) => 2..3,
        ("ichimoku", _) => 0..2,
        _ => 0..cmd.args.spec.series.len(),
    }
}

pub(crate) fn needs_observation_prefix(node: &BoundNode, options: IndicatorOptions) -> bool {
    match node {
        Node::Unary { operand, .. } => needs_observation_prefix(operand, options),
        Node::Binary { left, right, .. } => needs_observation_prefix(left, options) || needs_observation_prefix(right, options),
        _ => super::as_command(node).is_some_and(|cmd| {
            (cmd.args.spec.lookback_of(&cmd.args) != 0 && uses_observations(&cmd, options))
                || input_slots(&cmd).any(|slot| operand(&cmd.series, slot)
                    .is_some_and(|input| needs_observation_prefix(input, options)))
        }),
    }
}

/// The first row whose value and validity agree with a full-history evaluation.
/// An operand's synthetic warm-up cannot count toward its consumer's window.
fn exact_from(df: &DataFrame, node: &BoundNode, end: usize, options: IndicatorOptions, resident: u128) -> Result<usize> {
    Ok(match node {
        Node::Unary { operand, .. } => exact_from(df, operand, end, options, resident)?,
        Node::Binary { left, op, right } => {
            let left = exact_from(df, left, end, options, resident)?;
            let right = exact_from(df, right, end, options, resident)?;
            left.max(right).saturating_add(op.lookback())
        }
        _ => match super::as_command(node) {
            Some(cmd) => command_exact_from(df, &cmd, end, options, resident)?,
            None => 0,
        },
    })
}

fn command_exact_from(
    df: &DataFrame, cmd: &Command<Bound>, end: usize, options: IndicatorOptions, mut resident: u128,
) -> Result<usize> {
    if cmd.args.spec.history(&cmd.args.values) == History::Recursive {
        return Ok(usize::MAX);
    }
    if options.window_clock == Clock::Observations {
        let average = match (cmd.name.as_str(), cmd.sub.as_deref()) {
            ("stoch", Some("d")) => Some((3, "stoch", Some("k"))),
            ("stoch", Some("k")) | ("stochf", Some("d")) => Some((1, "rsv", None)),
            _ => None,
        };
        if let Some((slot, name, sub)) = average {
            // A smoothing stage consumes the preceding stage's actual output.
            // A missing close need not stop the extrema from advancing, and
            // an omitted K value need not advance the moving average.
            let mut input = cmd.clone();
            input.name = name.into();
            input.sub = sub.map(str::to_owned);
            input.args.spec = crate::spec::command_spec(name, sub).expect("stochastic input command");
            if name == "rsv" {
                input.args.values = vec![cmd.args.values[0].clone()].into_boxed_slice();
            }
            let first = command_exact_from(df, &input, end, options, resident)?;
            let prior = volas_compute::raw::indicators::generic_ma_lookback(
                cmd.args.values[slot].as_usize(), cmd.args.values[slot + 1].as_usize(),
            );
            if prior == 0 { return Ok(first); }
            if end.saturating_sub(first) < prior { return Ok(usize::MAX); }
            let mut ast = Ast::bound(Node::Command(input));
            ast.frame_bound = true;
            let input = execute_with_resident(df, &ast, options, resident)?;
            return Ok(observation_end(first..end, prior, |row| participates(&input, row, options.nan_policy)));
        }
    }
    let prior = cmd.args.spec.lookback_of(&cmd.args.values);
    let history = history_slots(cmd);
    let (mut first, mut first_history) = (0, 0);
    for slot in input_slots(cmd) {
        if let Some(node) = operand(&cmd.series, slot) {
            let exact = exact_from(df, node, end, options, resident)?;
            if history.contains(&slot) {
                first_history = first_history.max(exact);
            }
            first = first.max(exact);
        }
    }
    if prior == 0 || !uses_observations(cmd, options) {
        return Ok(first.max(first_history.saturating_add(prior)));
    }
    if first > end || end.saturating_sub(first_history) < prior {
        return Ok(usize::MAX);
    }
    let mut inputs: [Option<Cow<'_, Column>>; crate::operands::SLOTS] = std::array::from_fn(|_| None);
    for slot in history.clone() {
        let column = match operand(&cmd.series, slot) {
            Some(Node::Data(name)) => Cow::Borrowed(df.column(name)?),
            Some(node) => {
                let mut ast = Ast::bound(node.clone());
                ast.frame_bound = true;
                let column = execute_with_resident(df, &ast, options, resident)?;
                resident = resident.saturating_add(column.storage_bytes());
                Cow::Owned(column)
            }
            None => Cow::Borrowed(df.column(cmd.args.spec.series[slot])?),
        };
        inputs[slot] = Some(column);
    }
    let inputs = &inputs[history];
    if cmd.name == "hv" && options.nan_policy == NanPolicy::Omit {
        // A return participates only when both neighboring observations are
        // finite positive prices. A missing price skips the observation,
        // while an invalid log return skips only the downstream window.
        let close = inputs[0].as_ref().expect("HV has one price input");
        let mut previous = false;
        let mut remaining = prior - 1;
        for row in first_history..end {
            if !participates(close, row, options.nan_policy) { continue; }
            let price = close.get_f64(row);
            let positive = price.is_finite() && price > 0.0;
            if previous && positive {
                remaining = remaining.saturating_sub(1);
            }
            if remaining == 0 {
                return Ok((row + 1).max(first));
            }
            previous = positive;
        }
        return Ok(usize::MAX);
    }
    Ok(first.max(observation_end(first_history..end, prior, |row| {
        inputs.iter().flatten().all(|input| participates(input, row, options.nan_policy))
    })))
}

fn observation_end(rows: Range<usize>, prior: usize, mut participates: impl FnMut(usize) -> bool) -> usize {
    rows.filter(|&row| participates(row)).nth(prior - 1).map_or(usize::MAX, |row| row + 1)
}

fn participates(column: &Column, row: usize, policy: NanPolicy) -> bool {
    column.is_valid(row) && (policy != NanPolicy::Omit
        || !column.dtype().is_float() || !column.get_f64(row).is_nan())
}

pub(crate) fn window_context_is_exact(
    df: &DataFrame, node: &Ast, from: usize, options: IndicatorOptions, resident: u128,
) -> Result<bool> {
    Ok(exact_from(df, node.node(), from, options, resident)? <= from)
}
