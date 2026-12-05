//! Capture a recursive indicator's carried state after a full compute, so an
//! append can resume over only the new tail rows (per-directive `initial_state`).

use crate::exec::{arg_f64, arg_usize};
use crate::operands::{Frame, Operands};
use crate::complete::BoundCommand;
use crate::types::Ast;
use volas_compute::raw::indicators as ind;
use volas_core::DataFrame;

use super::{bound, recursive};

/// The carried state of `node` as of `df`'s row `end - 1` (`end` at most the frame's
/// height): what a full computation over the rows `[0, end)` ends with, read in place
/// (no copy of the frame). `None` when `node` has no resume (its spec's
/// [`crate::spec::Resume::Recompute`]): the caller then recomputes.
///
/// A recursive command's state is captured over the complete rows of its inputs, so it
/// describes the last complete row (see `crate::complete`). A finite-window command's
/// running sums are stepped from row 0, so the state is the one a continuation of the
/// whole history carries, representation and all.
pub fn initial_state(df: &DataFrame, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    initial_state_in(df.into(), node, end)
}

pub(super) fn initial_state_in(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    let end = end.min(df.height());
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::execution(df, node, end, super::plan::ExecMode::WithStates)
    }).transpose()?;
    let df = df.with_storage(df.storage().or(storage));
    if super::chain::chained(node) {
        return super::chain::capture(df, node, end, false);
    }
    let crate::types::Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let recursive = recursive(cmd);
    let cmd = &bound(cmd);
    if recursive {
        let kernel = crate::complete::state(df, cmd.series, end, |ops| state_of(ops, cmd))?.unwrap_or_default();
        return super::state::capture(df, cmd, end, kernel, true);
    }
    let ops = Operands::rows(df, cmd.series, 0, end);
    if !super::state::kept(&ops, cmd) {
        return Ok(None); // a window line frames no state before its reach
    }
    let kernel = match super::window::state(&ops, cmd)? {
        Some(kernel) => Some(kernel),
        None => state_of(&ops, cmd)?,
    };
    continued!(super::propagate_memory(ops.check_failed())?);
    let kernel = continued!(kernel);
    super::state::capture(df, cmd, end, kernel, false)
}

/// The final state of the bound command `cmd` over every row `ops` reads. A state sized
/// by the command's periods is built only when those rows keep it
/// ([`super::state::kept`]) — after the arm has read its inputs, which a recursion's
/// frame records.
pub(super) fn state_of(ops: &Operands, cmd: &BoundCommand) -> volas_core::Result<Option<Vec<f64>>> {
    if cmd.name == "mavp" {
        let real = continued!(super::propagate_memory(ops.f64(0, "close"))?);
        let periods = continued!(super::propagate_memory(ops.f64_required(1))?);
        if !super::state::kept(ops, cmd) { return Ok(None); }
        return super::mavp::Mavp::new(cmd.args).with_storage(ops.frame().storage()).state(&real, &periods, ops.origin());
    }
    if cmd.name == "crsi" {
        let real = continued!(super::propagate_memory(ops.f64(0, "close"))?);
        return ind::try_crsi_final_state(
            &real, arg_usize(cmd.args, 0), arg_usize(cmd.args, 1), arg_usize(cmd.args, 2), ops.frame().storage(), 0,
        );
    }
    if matches!((cmd.name, cmd.sub), ("apo" | "ppo" | "macdext", None)) && !ops.probing() {
        if let Some(pass) = super::propagate_memory(super::batch::compute(ops, cmd, &[], 0))?.flatten() {
            return Ok(Some(pass.after));
        }
    }
    match kernel_state(ops, cmd) {
        Some(kernel) => Ok(Some(kernel)),
        None => super::window::state(ops, cmd),
    }
}

fn kernel_state(ops: &Operands, cmd: &BoundCommand) -> Option<Vec<f64>> {
    let (name, sub, args) = (cmd.name, cmd.sub, cmd.args);
    let kept = super::state::kept(ops, cmd);
    match (name, sub) {
        ("obv", _) => {
            let real = ops.f64(0, "close").ok()?;
            let volume = ops.f64(1, "volume").ok()?;
            ind::obv_final_state(&real, &volume)
        }
        ("ad", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            let volume = ops.f64(3, "volume").ok()?;
            ind::ad_final_state(&high, &low, &close, &volume)
        }
        ("adosc", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            let volume = ops.f64(3, "volume").ok()?;
            let fast = arg_usize(args, 0);
            let slow = arg_usize(args, 1);
            ind::adosc_final_state(&high, &low, &close, &volume, fast, slow)
        }

        ("stoch_momentum", sub) => {
            let (high, low, close) = (ops.f64(0, "high").ok()?, ops.f64(1, "low").ok()?, ops.f64(2, "close").ok()?);
            if !kept { return None; }
            ind::stoch_momentum_final_state(&high, &low, &close, arg_usize(args, 0), arg_usize(args, 1), sub.map(|_| arg_usize(args, 2)))
        }

        // Group A cumulative / EMA-recursion family (volas-exclusive).
        ("pvt", _) => {
            let close = ops.f64(0, "close").ok()?;
            let volume = ops.f64(1, "volume").ok()?;
            ind::pvt_final_state(&close, &volume)
        }
        ("nvi", _) => {
            let close = ops.f64(0, "close").ok()?;
            let volume = ops.f64(1, "volume").ok()?;
            ind::nvi_final_state(&close, &volume)
        }
        ("pvi", _) => {
            let close = ops.f64(0, "close").ok()?;
            let volume = ops.f64(1, "volume").ok()?;
            ind::pvi_final_state(&close, &volume)
        }
        ("efi", _) => {
            let close = ops.f64(0, "close").ok()?;
            let volume = ops.f64(1, "volume").ok()?;
            ind::efi_final_state(&close, &volume, arg_usize(args, 0))
        }
        ("tsi", _) => ind::tsi_final_state_with(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            ops.all_bounded(),
        ),
        ("mass_index", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            ind::mass_index_final_state_with(&high, &low, arg_usize(args, 0), ops.origin(), ops.known_input_fact().is_some_and(|fact| fact.is_bounded()))
        }

        // Keltner Channels (Group B): the middle line reuses the EMA state; the bands carry
        // the EMA + ATR pair.
        ("keltner", None) => ind::ema_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("keltner", Some(_)) | ("kcw", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            let state = if cmd.name == "kcw" { ind::kcw_final_state } else { ind::keltner_band_final_state };
            state(
                &close,
                &high,
                &low,
                arg_usize(args, 0),
                arg_usize(args, 1),
            )
        }

        // Group B cumulative family (volas-exclusive): carry the running line + prior bar.
        ("wad", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            ind::wad_final_state(&high, &low, &close)
        }
        ("asi", _) => {
            let open = ops.f64(0, "open").ok()?;
            let high = ops.f64(1, "high").ok()?;
            let low = ops.f64(2, "low").ok()?;
            let close = ops.f64(3, "close").ok()?;
            ind::asi_final_state(&open, &high, &low, &close, arg_f64(args, 0))
        }
        ("supertrend", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            ind::supertrend_final_state(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                arg_f64(args, 1),
            )
        }

        // SAR family — carry the recurrence's loop state (trend, accel factor(s),
        // extreme point, current SAR, and the prior bar's high/low).
        ("sar", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            ind::sar_final_state_with(
                &high,
                &low,
                arg_f64(args, 0),
                arg_f64(args, 1),
                ops.all_bounded(),
            )
        }
        ("sarext", _) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            ind::sarext_final_state_with(
                &high,
                &low,
                arg_f64(args, 0),
                arg_f64(args, 1),
                arg_f64(args, 2),
                arg_f64(args, 3),
                arg_f64(args, 4),
                arg_f64(args, 5),
                arg_f64(args, 6),
                arg_f64(args, 7),
                ops.all_bounded(),
            )
        }

        // EMA-recursion family — carry the sub-EMA stage states (see exec's resume block).
        ("ema", _) => ind::ema_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("smma", _) => ind::smma_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("dema", _) => ind::dema_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("tema", _) => ind::tema_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        // T3's carried state is just the six EMA stages (vfactor only scales the combine,
        // not the cascade), so `t3_final_state` needs no vfactor.
        ("t3", _) => ind::t3_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("trix", _) => ind::trix_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("kama", _) => ind::kama_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            ops.origin(),
        ),

        ("macd", None) => ind::macd_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            arg_usize(args, 1),
        ),
        ("macd", Some("signal" | "histogram")) => ind::macd_signal_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            arg_usize(args, 2),
        ),
        ("macdfix", None) => {
            ind::macd_final_state(&ops.f64(0, "close").ok()?, 12, 26)
        }
        ("macdfix", Some("signal" | "histogram")) => ind::macd_signal_final_state(
            &ops.f64(0, "close").ok()?,
            12,
            26,
            arg_usize(args, 0),
        ),

        // Wilder-smoothing family — carry the running average(s). RSI/CMO carry
        // [avg_gain, avg_loss]; ATR/NATR carry the running ATR; the directional ratios
        // carry the +DM/−DM/TR Wilder sums (and ADX/ADXR additionally the running ADX /
        // its trailing window).
        ("rsi", _) => ind::rsi_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("cmo", _) => ind::cmo_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("atr", _) => ind::atr_final_state(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("natr", _) => ind::natr_final_state(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
        ),
        ("plus_dm", _) => ind::plus_dm_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("minus_dm", _) => ind::minus_dm_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("plus_di", _) => ind::plus_di_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("minus_di", _) => ind::minus_di_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("dx", _) => ind::dx_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("adx", _) => ind::adx_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),
        ("adxr", _) => ind::adxr_final_state_with(
            &ops.f64(0, "high").ok()?,
            &ops.f64(1, "low").ok()?,
            &ops.f64(2, "close").ok()?,
            arg_usize(args, 0),
            ops.all_bounded(),
        ),

        // Hilbert-transform family — carry the shared core state (WMA smoother + 4
        // Hilbert channels + homodyne discriminator) plus each output's small tail
        // (DC-phase ring, trendline iTrend triple, MAMA/FAMA accumulators). All read
        // the single `close` series (default), matching their dispatch in `execute`.
        ("ht_dcperiod", _) | ("ht_phasor", _) => {
            ind::ht_core_state(&ops.f64(0, "close").ok()?)
        }
        ("ht_dcphase", _) => ind::ht_dcphase_state(&ops.f64(0, "close").ok()?),
        ("ht_sine", _) => ind::ht_sine_state(&ops.f64(0, "close").ok()?),
        ("ht_trendline", _) => ind::ht_trendline_state(&ops.f64(0, "close").ok()?),
        ("ht_trendmode", _) => ind::ht_trendmode_state(&ops.f64(0, "close").ok()?),
        ("mama", _) => ind::mama_state(
            &ops.f64(0, "close").ok()?,
            arg_f64(args, 0),
            arg_f64(args, 1),
        ),

        // Index family — carry the incremental tracker's final running extreme
        // `[idx_abs, value]`, its index absolute (the frame's origin added), so stable
        // across a later slice.
        ("maxindex", _) | ("minmaxindex", Some("max")) => ind::maxindex_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            ops.origin(),
        ),
        ("minindex", _) | ("minmaxindex", Some("min")) => ind::minindex_final_state(
            &ops.f64(0, "close").ok()?,
            arg_usize(args, 0),
            ops.origin(),
        ),

        // StochRSI — carry the RSI Wilder pair + the recent RSI tail feeding the windows.
        ("stochrsi", Some(line @ ("k" | "d"))) => {
            let is_d = line == "d";
            let close = ops.f64(0, "close").ok()?;
            if !kept { return None; }
            ind::stochrsi_final_state(
                &close,
                arg_usize(args, 0),
                arg_usize(args, 1),
                is_d,
                arg_usize(args, 2),
                arg_usize(args, 3),
                ops.origin(),
            )
        }

        // KDJ — carry the recursive %K (and %D for `.d`/`.j`). RSV is finite-memory and is
        // recomputed on resume, not carried; the `init` seed only affects the warm-up.
        ("kdj", Some(line @ ("k" | "d" | "j"))) => {
            let high = ops.f64(0, "high").ok()?;
            let low = ops.f64(1, "low").ok()?;
            let close = ops.f64(2, "close").ok()?;
            let period_rsv = arg_usize(args, 0);
            let period_k = arg_usize(args, 1);
            let want_d = line != "k";
            let (period_d, init) = if want_d {
                (
                    arg_usize(args, 2),
                    arg_f64(args, 3),
                )
            } else {
                (3, arg_f64(args, 2))
            };
            ind::kdj_final_state(
                &high, &low, &close, period_rsv, period_k, period_d, init, want_d,
            )
        }

        _ => None,
    }
}
