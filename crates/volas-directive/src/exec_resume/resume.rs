//! Resume directive execution over only the new tail rows, bit-identical to a
//! full recompute (the per-directive `execute_resume*` dispatch).

use crate::complete::BoundCommand;
use crate::exec::{arg_f64, arg_usize};
use crate::operands::{Frame, Operands};
use crate::spec::Resume;
use crate::types::Ast;
use volas_compute::raw::indicators as ind;
use volas_core::{Column, DataFrame, MemoryBudget, Result};

use super::{bound, recursive, resume_of, shape, window_start};

/// Resume `node` from `prev_state` over rows `[from_row, end)` (`end` at most the
/// frame's height), returning those rows as a [`Column`] and the state as of the last
/// of them. `None` when `node` has no resume kernel, or the resume declines (the caller
/// falls back to a recompute). The values are bit-identical to a fresh full recompute,
/// so writing them into the stale rows keeps the cached column exact. Stopping before
/// the last row reads the inputs' leading rows in place (no copy of the frame), so a
/// refresh of several rows obtains the state before the last one too.
///
/// It reads a trailing window of the frame (see `window_start`).
///
/// `prev_state` is a state this process formed, or one [`admits_state`](super::admits_state)
/// admitted from outside it (a pickle's): words of another line are declined or computed
/// with, never trusted to size or index anything.
///
/// `since` is the absolute position of the row the column's history starts at: when it
/// lies before the frame's row 0 (the frame dropped its head), a resume missing complete
/// rows of the history it reads declines rather than restart the recursion. The frame's
/// own `origin` (`DataFrame::origin`) places its rows: recursive *value* indicators
/// ignore it; the absolute-position index family adds it, so emitted positions are the
/// series' own on every path.
pub fn execute_resume(
    df: &DataFrame,
    node: &Ast,
    prev_state: &[f64],
    from_row: usize,
    end: usize,
    since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    resume_for(df.into(), node, prev_state, from_row..end, since, super::prefix::Use::Preserve)
}

#[doc(hidden)]
pub fn execute_resume_in(
    df: &DataFrame, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
    budget: &mut MemoryBudget,
) -> Result<Option<(Column, Vec<f64>)>> {
    let frame = Frame::from(df);
    let rows = rows.start..rows.end.min(df.height());
    if rows.start > rows.end || !super::holds_operands(df, node, rows.start, since) {
        return Ok(None);
    }
    let workspace = match node.continuation() {
        crate::types::Continuation::Own(_) => super::plan::DirectiveExecPlan::resume_own_in(frame, node, prev_state, rows.clone(), budget)?,
        crate::types::Continuation::Chain(_) => {
            super::plan::DirectiveExecPlan::resume_chain_in(frame, node, prev_state, rows.clone(), budget)?
        }
        crate::types::Continuation::None => return Ok(None),
    };
    resume_for(frame.with_storage(Some(&workspace)), node, prev_state, rows, since, super::prefix::Use::Preserve)
}

pub(crate) fn resume_for(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
    prefix: super::prefix::Use,
) -> Result<Option<(Column, Vec<f64>)>> {
    if super::chain::chained(node) {
        if !super::holds_operands(df.data(), node, rows.start, since) { return Ok(None); }
        return super::chain::resume(df, node, prev_state, rows, since, prefix, true);
    }
    let resumed = resume_carried(df, node, prev_state, rows.clone(), since, prefix)?;
    if resumed.is_some() || df.origin() != since || !super::prefix::requires_prefix_checkpoint(node) {
        return Ok(resumed);
    }
    let end = rows.end.min(df.height());
    if rows.start > end || !super::state::admits(node, prev_state) {
        return Ok(None);
    }
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::resume_storage(df, node, end, prev_state.len())
    }).transpose()?;
    let df = df.with_fallback_storage(storage.as_ref());
    if !super::prefix::needs_stage(df, node, prev_state, rows.start..end)? {
        return Ok(None);
    }
    let Some((values, live)) = super::prefix::admit(df, node, prev_state, rows.start..end)? else {
        return Ok(None);
    };
    if prefix == super::prefix::Use::Values {
        return Ok(Some((values, live)));
    }
    drop(live);
    let state = continued!(super::prefix::seal(df.with_resident(values.storage_bytes()), node, end)?);
    Ok(Some((values, state)))
}

pub(super) fn resume_carried(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
    prefix: super::prefix::Use,
) -> Result<Option<(Column, Vec<f64>)>> {
    if !super::holds_operands(df.data(), node, rows.start, since) {
        return Ok(None);
    }
    if super::chain::chained(node) {
        super::chain::resume(df, node, prev_state, rows, since, prefix, false)
    } else {
        let mut out = Vec::new();
        let state = resume_into(df, node, prev_state, rows, since, prefix, &mut out)?;
        Ok(state.map(|state| (Column::f64(out), state)))
    }
}

#[cold]
#[inline(never)]
pub(super) fn restart_deferred(
    df: Frame<'_>, node: &Ast, rows: std::ops::Range<usize>, mode: super::prefix::Use,
    carried_words: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    let head = (rows.end < df.height()).then(|| df.slice_data_for_execution(0, rows.end, df.storage(), 0)).transpose()?;
    let (frame, bytes) = head.as_ref().map_or((df, 0), |(head, bytes)| (df.sliced(head), *bytes));
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::resume_storage_in(frame, node, rows.end, carried_words, bytes)
    }).transpose()?;
    let frame = frame.with_fallback_storage(storage.as_ref()).with_resident(bytes);
    let (values, state, _, _) = continued!(super::propagate_memory(super::states::execute_marked(frame, node, &[]))?);
    let state = match mode {
        super::prefix::Use::Values => state,
        super::prefix::Use::Preserve => {
            drop(state);
            super::prefix::seal(frame.with_resident(values.storage_bytes()), node, rows.end)?
        }
    };
    Ok(Some((values.slice(rows.start, rows.end)?, continued!(state))))
}

/// Appends rows `[from_row, end)` to `out` and returns the carried state.
/// Chained nodes may produce a boolean column and use `execute_resume` instead.
pub(crate) fn resume_into(
    df: Frame<'_>,
    node: &Ast,
    prev_state: &[f64],
    rows: std::ops::Range<usize>,
    since: usize,
    prefix: super::prefix::Use,
    out: &mut Vec<f64>,
) -> Result<Option<Vec<f64>>> {
    let (from_row, end) = (rows.start, rows.end);
    let crate::types::Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let resume = resume_of(cmd);
    let end = end.min(df.height());
    if from_row > end {
        return Ok(None);
    }
    let bc = bound(cmd);
    if let Some(super::recurrence::Codec::Volatility(codec)) = super::recurrence::codec(bc.name, bc.sub, bc.args) {
        let state = continued!(super::state::Node::read(prev_state));
        let required = state.unseeded_rows().unwrap_or(codec.seed_rows());
        if !super::recurrence::enough_rows(df.origin(), from_row, since, required) { return Ok(None); }
    }
    let start = window_start(node, cmd, from_row);
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::resume_own_in(df, node, prev_state, from_row..end, &mut MemoryBudget::host_default())
    }).transpose()?;
    let df = df.with_fallback_storage(storage.as_ref());
    let recursive = recursive(cmd);
    let raw_tail = recursive || from_row >= node.resume_rows();
    let at = out.len();
    let resumed = super::state::resume(df, &bc, start, prev_state, from_row, end, out, raw_tail, |ops, kernel, from, out, resident| {
        if !recursive && resume == Resume::Step { step_rows(ops, &bc, kernel, from, out, since) }
        else { resume_rows(ops, &bc, kernel, from, out, since, prefix, resident) }
    });
    if !matches!(resumed, Ok(Some(_))) {
        out.truncate(at);
    }
    resumed
}

/// Appends a finite-window command's rows `[from, len)` of `ops` to `out`, one step at a time.
fn step_rows(ops: &Operands, cmd: &BoundCommand, prev_state: &[f64], from: usize, out: &mut Vec<f64>, since: usize) -> Result<Option<Vec<f64>>> {
    let rows = from..ops.len();
    if cmd.name == "ma" && !rows.is_empty() {
        let values = continued!(super::propagate_memory(ops.f64(0, "close"))?);
        let (period, matype) = (arg_usize(cmd.args, 0), arg_usize(cmd.args, 1));
        return step_window(ops.frame(), rows, prev_state, out, |row, prev, next| {
            ind::ma_step(&values, period, matype, row, prev, next)
        });
    }
    if let Some(projection) = super::window::finite_composition(cmd.name, cmd.sub, cmd.args) {
        let prices = continued!(super::propagate_memory(ops.f64(0, "close"))?);
        let mut frame = ops.frame();
        let upgraded = if super::window::is_projection_state(&projection, prev_state) {
            None
        } else {
            let bytes = size_of_val(prev_state) as u128;
            let resident = bytes + out.capacity() as u128 * 8;
            let words = continued!(super::window::seed_legacy_projection(&projection, ops, &prices, from, since, resident)?);
            frame = frame.with_resident(bytes);
            Some(words)
        };
        return try_step_window(frame, rows, upgraded.as_deref().unwrap_or(prev_state), out, |row, prev, next, _| {
            super::window::projection_step(&projection, &prices, ops.origin(), row, prev, next)
        });
    }
    let state = try_step_window(ops.frame(), rows, prev_state, out, |row, prev, next, resident| {
        super::window::step(ops, cmd, prev, row, next, resident)
    })?;
    continued!(super::propagate_memory(ops.check_failed())?);
    Ok(state)
}

fn step_window(
    df: Frame<'_>, rows: std::ops::Range<usize>, prev_state: &[f64], out: &mut Vec<f64>,
    mut step: impl FnMut(usize, &[f64], &mut [f64]) -> Option<f64>,
) -> Result<Option<Vec<f64>>> {
    try_step_window(df, rows, prev_state, out, |row, prev, next, _| Ok(step(row, prev, next)))
}

fn try_step_window(
    df: Frame<'_>, rows: std::ops::Range<usize>, prev_state: &[f64], out: &mut Vec<f64>,
    mut step: impl FnMut(usize, &[f64], &mut [f64], u128) -> Result<Option<f64>>,
) -> Result<Option<Vec<f64>>> {
    let held = size_of_val(prev_state) as u128 + out.capacity() as u128 * 8;
    let mut prev = df.alloc(prev_state.len(), "continuation state", held)?;
    let mut next = df.alloc(prev_state.len(), "continuation state", held + prev.capacity() as u128 * 8)?;
    prev.extend_from_slice(prev_state);
    next.extend_from_slice(prev_state);
    let at = out.len();
    df.reserve(out, rows.len(), "directive output values", size_of_val(prev_state) as u128 + (prev.capacity() as u128 + next.capacity() as u128) * 8)?;
    let resident = size_of_val(prev_state) as u128
        + (out.capacity() as u128 + prev.capacity() as u128 + next.capacity() as u128) * 8;
    for row in rows {
        let Some(value) = step(row, &prev, &mut next, resident)? else {
            out.truncate(at);
            return Ok(None);
        };
        out.push(value);
        std::mem::swap(&mut prev, &mut next);
    }
    Ok(Some(prev))
}

/// Appends the bound command's rows `[from_row, ops.len())` to `out` and returns its state.
#[allow(clippy::too_many_arguments)]
pub(super) fn resume_rows(
    ops: &Operands,
    cmd: &BoundCommand,
    prev_state: &[f64],
    from_row: usize,
    out: &mut Vec<f64>,
    since: usize,
    prefix: super::prefix::Use,
    resident: u128,
) -> Result<Option<Vec<f64>>> {
    let (name, sub, args) = (cmd.name, cmd.sub, cmd.args);
    if let Some(codec) = super::recurrence::codec(name, sub, args) {
        return codec.resume(ops, from_row, prev_state, out, resident);
    }
    let close = || ops.f64(0, "close");
    Ok(match (name, sub) {
        ("mavp", _) => {
            let mavp = super::mavp::Mavp::new(args).with_storage(ops.frame().storage());
            let (real, periods) = (continued!(super::propagate_memory(close())?), continued!(super::propagate_memory(ops.f64_required(1))?));
            if !mavp.recursive() {
                let first_real = ops.first_real_row(0, since);
                return mavp.resume(&real, &periods, (ops.origin(), first_real), prev_state, from_row, out);
            }
            if prefix == super::prefix::Use::Preserve {
                return mavp.resume_preserved(&real, &periods, prev_state, from_row, out);
            }
            return mavp.resume_values(&real, &periods, prev_state, from_row, out);
        }
        ("crsi", _) => {
            let real = continued!(super::propagate_memory(close())?);
            return ind::try_crsi_resume(
                &real, arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2), from_row, prev_state, out,
                ops.frame().storage(), 0,
            );
        }
        ("stoch_momentum", sub) => ind::stoch_momentum_resume(
            &continued!(super::propagate_memory(ops.f64(0, "high"))?), &continued!(super::propagate_memory(ops.f64(1, "low"))?), &continued!(super::propagate_memory(ops.f64(2, "close"))?),
            arg_usize(args, 0), arg_usize(args, 1), sub.map(|_| arg_usize(args, 2)), from_row, prev_state, out),

        ("obv", _) => {
            let real = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(1, "volume"))?);
            ind::obv_resume(&real, &volume, from_row, continued!(shape(prev_state)), out)
        }
        ("ad", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(3, "volume"))?);
            ind::ad_resume(&high, &low, &close, &volume, from_row, continued!(shape(prev_state)), out)
        }
        ("adosc", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(3, "volume"))?);
            let fast = arg_usize(args, 0);
            let slow = arg_usize(args, 1);
            ind::adosc_resume(
                &high, &low, &close, &volume, fast, slow, from_row, prev_state, out,
            )
        }

        // Group A cumulative / EMA-recursion family (volas-exclusive).
        ("pvt", _) => {
            let close = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(1, "volume"))?);
            ind::pvt_resume(&close, &volume, from_row, continued!(shape(prev_state)), out)
        }
        ("nvi", _) => {
            let close = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(1, "volume"))?);
            ind::nvi_resume(&close, &volume, from_row, continued!(shape(prev_state)), out)
        }
        ("pvi", _) => {
            let close = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(1, "volume"))?);
            ind::pvi_resume(&close, &volume, from_row, continued!(shape(prev_state)), out)
        }
        ("efi", _) => {
            let close = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let volume = continued!(super::propagate_memory(ops.f64(1, "volume"))?);
            return ind::try_efi_resume(
                &close, &volume, arg_usize(args, 0), from_row, continued!(shape(prev_state)), out, ops.frame().with_resident(resident).storage(),
            );
        }
        ("tsi", _) => {
            ind::tsi_resume_with(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                arg_usize(args, 1),
                from_row,
                continued!(shape(prev_state)),
                ops.all_bounded(),
                out,
            )
        }
        ("mass_index", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let st =
                continued!(ind::mass_index_resume(&high, &low, arg_usize(args, 0), from_row, prev_state, out));
            Some(st)
        }


        // Group B cumulative family (volas-exclusive): resume the running line.
        ("wad", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::wad_resume(&high, &low, &close, from_row, continued!(shape(prev_state)), out)
        }
        ("asi", _) => {
            let open = continued!(super::propagate_memory(ops.f64(0, "open"))?);
            let high = continued!(super::propagate_memory(ops.f64(1, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(2, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(3, "close"))?);
            ind::asi_resume(
                &open,
                &high,
                &low,
                &close,
                arg_f64(args, 0),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }

        // SAR family — resume the state machine from the carried tuple. A resume at
        // `from_row < 2` (the SAR bootstrap needs bars 0 and 1) returns `None` and falls back.
        ("sar", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            ind::sar_resume_with(
                &high,
                &low,
                arg_f64(args, 0),
                arg_f64(args, 1),
                from_row,
                prev_state,
                out,
                ops.all_bounded(),
            )
        }
        ("sarext", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            // `start_value` (arg 0) only steers the bar-1 bootstrap, never re-run on resume.
            ind::sarext_resume_with(
                &high,
                &low,
                arg_f64(args, 1),
                arg_f64(args, 2),
                arg_f64(args, 3),
                arg_f64(args, 4),
                arg_f64(args, 5),
                arg_f64(args, 6),
                arg_f64(args, 7),
                from_row,
                prev_state,
                out,
                ops.all_bounded(),
            )
        }

        ("dema", _) => {
            ind::dema_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        ("tema", _) => {
            ind::tema_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        ("t3", _) => {
            ind::t3_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                arg_f64(args, 1),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        ("trix", _) => {
            ind::trix_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        // KAMA's sliding-sum resume can decline (short retained head) → None falls back.
        ("kama", _) => {
            ind::kama_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }

        ("macd", None) => {
            ind::macd_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                arg_usize(args, 1),
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        ("macd", Some(line @ ("signal" | "histogram"))) => {
            ind::macd_signal_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                arg_usize(args, 1),
                arg_usize(args, 2),
                line == "histogram",
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }
        ("macdfix", None) => {
            ind::macd_resume(&continued!(super::propagate_memory(close())?), 12, 26, from_row, continued!(shape(prev_state)), out)
        }
        ("macdfix", Some(line @ ("signal" | "histogram"))) => {
            ind::macd_signal_resume(
                &continued!(super::propagate_memory(close())?),
                12,
                26,
                arg_usize(args, 0),
                line == "histogram",
                from_row,
                continued!(shape(prev_state)),
                out,
            )
        }

        // Wilder-smoothing family — resume the running average(s) over the new rows.
        // Each reads only `…[from_row-1..]` (the per-bar term needs the prior bar), so a
        // resume at `from_row == 0` returns `None` (falls back). DM/DI/DX/ADX/ADXR pull
        // high/low(/close); RSI/CMO/ATR/NATR their named series.
        ("rsi", _) => {
            ind::rsi_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("cmo", _) => {
            ind::cmo_resume(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("plus_dm", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            ind::plus_dm_resume(
                &high,
                &low,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("minus_dm", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            ind::minus_dm_resume(
                &high,
                &low,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("plus_di", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::plus_di_resume(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("minus_di", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::minus_di_resume(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("dx", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::dx_resume(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("adx", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::adx_resume(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }
        ("adxr", _) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            ind::adxr_resume(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                from_row,
                prev_state,
                out,
            )
        }

        // Hilbert-transform family — reconstruct the shared core + per-output tail and
        // step the recurrence over the new rows. A resume at/under the core warm-up
        // (or, for the price-windowed trendline/trendmode, before a full dominant-cycle
        // window is visible) returns `None` and falls back to the full recompute.
        ("ht_dcperiod", _) => {
            ind::ht_dcperiod_resume(&continued!(super::propagate_memory(close())?), from_row, prev_state, out)
        }
        ("ht_phasor", sub) => {
            ind::ht_phasor_resume(
                &continued!(super::propagate_memory(close())?),
                sub == Some("quadrature"),
                from_row,
                prev_state,
                out,
            )
        }
        ("ht_dcphase", _) => {
            ind::ht_dcphase_resume(&continued!(super::propagate_memory(close())?), from_row, prev_state, out)
        }
        ("ht_sine", sub) => {
            ind::ht_sine_resume(
                &continued!(super::propagate_memory(close())?),
                sub == Some("leadsine"),
                from_row,
                prev_state,
                out,
            )
        }
        ("ht_trendline", _) => {
            ind::ht_trendline_resume(&continued!(super::propagate_memory(close())?), from_row, prev_state, out)
        }
        ("ht_trendmode", _) => {
            ind::ht_trendmode_resume(&continued!(super::propagate_memory(close())?), from_row, prev_state, out)
        }
        ("mama", sub) => {
            ind::mama_resume(
                &continued!(super::propagate_memory(close())?),
                arg_f64(args, 0),
                arg_f64(args, 1),
                sub == Some("fama"),
                from_row,
                prev_state,
                out,
            )
        }

        // StochRSI carries its Wilder pair, recent RSI values and generic D stage.
        ("stochrsi", Some(line @ ("k" | "d"))) => {
            let is_d = line == "d";
            ind::stochrsi_resume_in(
                &continued!(super::propagate_memory(close())?),
                arg_usize(args, 0),
                arg_usize(args, 1),
                is_d,
                arg_usize(args, 2),
                arg_usize(args, 3),
                from_row,
                prev_state,
                out,
                ops.frame().storage(),
            )?
        }

        // KDJ — resume the recursive %K (+ %D for `.d`/`.j`) from the carried state; RSV is
        // finite-memory, recomputed over the windowed high/low/close tail.
        ("kdj", Some(line @ ("k" | "d" | "j"))) => {
            let high = continued!(super::propagate_memory(ops.f64(0, "high"))?);
            let low = continued!(super::propagate_memory(ops.f64(1, "low"))?);
            let close = continued!(super::propagate_memory(ops.f64(2, "close"))?);
            let period_rsv = arg_usize(args, 0);
            let period_k = arg_usize(args, 1);
            let kline = match line {
                "k" => ind::KdjLine::K,
                "d" => ind::KdjLine::D,
                _ => ind::KdjLine::J,
            };
            let period_d = if line == "k" {
                3
            } else {
                arg_usize(args, 2)
            };
            ind::kdj_resume(
                &high, &low, &close, period_rsv, period_k, period_d, kline, from_row, prev_state,
                out,
            )
        }

        _ => return step_rows(ops, cmd, prev_state, from_row, out, since),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(open: Vec<f64>) -> DataFrame {
        DataFrame::new(vec!["open".into()], vec![Column::f64(open)], None).unwrap()
    }

    #[test]
    fn a_sink_keeps_its_prefix_through_retries_scatter_and_empty_tails() {
        let node = crate::parse("rsi:3@open").unwrap();
        let clean: Vec<f64> = (0..50).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        for missing in [vec![], vec![18, 22, 24], (20..50).collect()] {
            let mut open = clean.clone();
            for i in missing {
                open[i] = f64::NAN;
            }
            let df = frame(open);
            let state = super::super::initial_state(&df, &node, 20).unwrap().unwrap();
            let mut out = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)];
            let prefix: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
            use super::super::prefix::Use::Preserve;
            let next = resume_into((&df).into(), &node, &state, 20..49, df.origin(), Preserve, &mut out).unwrap().unwrap();
            let last = resume_into((&df).into(), &node, &next, 49..50, df.origin(), Preserve, &mut out).unwrap().unwrap();
            let end = resume_into((&df).into(), &node, &last, 50..50, df.origin(), Preserve, &mut out).unwrap().unwrap();
            assert_eq!(out[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), prefix);
            let full = crate::exec::execute(&df, &node).unwrap().to_f64_vec().unwrap();
            assert_eq!(out.len(), 32);
            assert!(out[2..].iter().zip(&full[20..]).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(end, last);
        }
    }

    #[test]
    fn sparse_smoothing_resume_counts_converted_and_gathered_inputs_together() {
        let node = crate::parse("ema:2@open").unwrap();
        let cells = [Some(2), Some(4), Some(8), Some(16)].into_iter()
            .chain((0..32).map(|i| (i % 2 == 0).then_some(i + 32)));
        let df = DataFrame::new(vec!["open".into()], vec![Column::i64_from_options(cells)], None).unwrap();
        let state = super::super::initial_state(&df, &node, 4).unwrap().unwrap();
        let storage = super::super::plan::test_workspace(100 * size_of::<f64>());
        let frame = Frame::from(&df).with_storage(Some(&storage));
        let mut out = vec![-0.0_f64];
        let result = resume_into(frame, &node, &state, 4..36, 0, super::super::prefix::Use::Preserve, &mut out);
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn a_declined_sink_keeps_its_prefix_after_an_in_place_attempt() {
        let node = crate::parse("rsi:3@open").unwrap();
        let mut open: Vec<f64> = (0..40).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        let mut state = super::super::initial_state(&frame(open.clone()), &node, 20).unwrap().unwrap();
        state.push(0.0); // an invalid serialized state declines without touching the sink
        open[20..30].fill(f64::NAN);
        let df = frame(open).slice_data(18, 40).unwrap();
        let mut out = vec![-0.0];
        use super::super::prefix::Use::Preserve;
        assert!(resume_into((&df).into(), &node, &state, 12..df.height(), df.origin(), Preserve, &mut out).unwrap().is_none());
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), vec![(-0.0f64).to_bits()]);
        let chained = crate::parse("rsi:3@open > 50").unwrap();
        assert!(resume_into((&df).into(), &chained, &state, 12..df.height(), df.origin(), Preserve, &mut out).unwrap().is_none());
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn step_rows_checks_its_output_against_live_state_and_preserves_the_prefix() {
        let node = crate::parse("ma:2@open").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = bound(cmd);
        let df = frame(vec![1.0, 2.0, 3.0]);
        let storage = super::super::plan::test_workspace(9 * size_of::<f64>());
        let ops = Operands::new(Frame::from(&df).with_storage(Some(&storage)), cmd.series);
        let pass = volas_compute::pass::KernelPass::run(|states| {
            volas_compute::raw::kernels::sma_pass(&[1.0, 2.0], 2, 0, states)
        }).unwrap();
        let mut out = vec![-0.0_f64];
        let result = step_rows(&ops, &cmd, &pass.after, 2, &mut out, df.origin());
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn stochrsi_resume_refuses_the_rsi_window_without_publishing_values() {
        let node = crate::parse("stochrsi.k:2,5,3,0@open").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = bound(cmd);
        let close = [2.0, 3.0, 1.0, 4.0, 4.5, 3.5, 4.0, 5.0];
        let state = ind::stochrsi_final_state(&close[..7], 2, 5, false, 3, 0, 0).unwrap();
        let df = frame(close.to_vec());
        let storage = super::super::plan::test_workspace(5 * size_of::<f64>());
        let ops = Operands::new(Frame::from(&df).with_storage(Some(&storage)), cmd.series);
        let mut out = vec![-0.0_f64];
        let result = resume_rows(&ops, &cmd, &state, 7, &mut out, 0, super::super::prefix::Use::Preserve, 0);
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn step_window_refuses_over_host_row_ranges_without_modifying_sink() {
        let mut out = vec![1.0];
        let df = frame(Vec::new());
        assert!(step_window(Frame::from(&df), 0..(1usize << 53), &[1.0], &mut out, |_, _, _| Some(0.0)).is_err());
        assert_eq!(out, vec![1.0]);
    }
}
