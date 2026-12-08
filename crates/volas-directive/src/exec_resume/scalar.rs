//! The single-row resume step: one new row of a recursive indicator — its value and the
//! carried state as of that row — using reusable scratch. Mirrors [`super::execute_resume`]
//! arm-for-arm for every line whose spec declares a step ([`Resume::Step`]): each arm
//! calls the scalar twin of that arm's kernel, bit-identical to one iteration of its
//! loop. A cached recursive column refreshes its newest row through
//! this step (a plain append, a replaced last row, a time-frame forming row), writing the
//! advanced state into a buffer it keeps.


use crate::exec::{arg_f64, arg_usize};
use crate::spec::Resume;
use crate::types::{ArgValue, Ast};
use volas_compute::raw::indicators as ind;
use volas_core::{DataFrame, Result, dataframe::CacheSession, materialization::AdmittedWorkspace};

use super::{bound, resume_of};

/// The caller-owned workspace of [`execute_resume_step`]: the step stages the new state
/// here and publishes it to `next` only once every node and the expression succeed. Keep
/// one per thread of steps (`ResumeScratch::default()`) and reuse it; it grows to the
/// largest state it has staged.
#[derive(Default)]
pub struct ResumeScratch(Vec<f64>);

impl ResumeScratch {
    /// The first `words` words, growing the workspace only when it is too short.
    fn staged(&mut self, words: usize) -> Result<&mut [f64]> {
        if self.0.len() < words {
            volas_core::admit_storage::<f64>(words, "scalar continuation scratch")?;
            volas_core::reserve_row_storage(words, "scalar continuation scratch", |_| {
                self.0.try_reserve_exact(words - self.0.len())
            })?;
            self.0.resize(words, 0.0);
        }
        Ok(&mut self.0[..words])
    }
}

/// One row of `node` at `row`, continued from `prev_state` (the state as of the last
/// complete row before `row`): returns the row's value and writes the state as of `row`
/// into `next` (which must be `prev_state`'s length). It reads a trailing window of the
/// frame, so it costs that window, not the frame's height. A row missing an input of a
/// recursive command is NaN and does not advance the state (`next` is `prev_state`).
/// `Ok(None)` when the line has no single-row step ([`Resume::Step`]), the chain produces
/// a nullable integer column, or the step declines
/// (`row` out of range, a state of the wrong shape, or a frame that dropped complete rows
/// of the history the step reads — `since` as in [`super::execute_resume`]) — the caller
/// then takes the `Vec` resume. `prev_state` is admitted as [`super::execute_resume`]'s.
/// Memory errors from staging or recovery are returned to the caller. The step writes
/// `next` only on `Ok(Some(_))`. The step stages the new state in `scratch`, which
/// grows to fit the longest state it has seen. A kernel may allocate for recovery.
pub fn execute_resume_step(
    df: &DataFrame,
    node: &Ast,
    prev_state: &[f64],
    (row, since): (usize, usize),
    next: &mut [f64],
    scratch: &mut ResumeScratch,
) -> Result<Option<f64>> {
    scalar_step(df, node, prev_state, (row, since), next, Some(scratch), None, 0)
}

#[derive(Clone, Copy)]
pub(crate) enum StepOutcome {
    NotApplicable,
    Declined,
    Stepped(f64),
}

impl StepOutcome {
    pub(super) fn stepped(value: Option<f64>) -> Self {
        value.map_or(Self::Declined, Self::Stepped)
    }
}

pub(crate) fn advance(
    session: &mut CacheSession<'_>, df: &DataFrame, ast: &Ast, position: (usize, usize),
) -> Result<StepOutcome> {
    match super::live_row(df, ast, position) {
        Some(super::LiveRow::Smoothing(row)) => {
            return session.step_live(df, |state| row.open(state), |_, live| row.advance(live)).map(StepOutcome::stepped);
        }
        Some(super::LiveRow::Volatility(row)) => {
            return session.step_live(df, |state| row.open(state), |_, live| row.advance(live)).map(StepOutcome::stepped);
        }
        Some(super::LiveRow::Unavailable) => return Ok(StepOutcome::Declined),
        None => {}
    }
    match super::state::advance_ring(session, df, ast, position)? {
        StepOutcome::NotApplicable => session.step_words_in(df, |input, prev, _, next, workspace, resident| {
            step_prepared(input, ast, prev, position, next, workspace, resident)
        }).map(StepOutcome::stepped),
        outcome => Ok(outcome),
    }
}

/// The caller owns this candidate and publishes it only on success.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_prepared(
    df: &DataFrame, node: &Ast, prev_state: &[f64], position: (usize, usize), next: &mut [f64],
    workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    scalar_step(df, node, prev_state, position, next, None, workspace, resident)
}

#[allow(clippy::too_many_arguments)]
fn scalar_step(
    df: &DataFrame, node: &Ast, prev_state: &[f64], (row, since): (usize, usize), next: &mut [f64],
    scratch: Option<&mut ResumeScratch>, workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    if next.len() != prev_state.len() || row >= df.height()
        || !super::holds_operands(df, node, row, since) {
        return Ok(None);
    }
    if let crate::types::Continuation::Own(cmd) = node.continuation() {
        let bc = bound(cmd);
        if let Some(super::recurrence::Codec::Volatility(codec)) =
            super::recurrence::codec(bc.name, bc.sub, bc.args)
        {
            let state = continued!(super::state::Node::read(prev_state));
            let required = state.unseeded_rows().unwrap_or(codec.seed_rows());
            if !super::recurrence::enough_rows(df.origin(), row, since, required) { return Ok(None); }
        }
    }
    let step = |staged: &mut [f64]| match node.continuation() {
        crate::types::Continuation::Chain(_) => super::chain::step(df, node, prev_state, row, staged, workspace, resident),
        crate::types::Continuation::Own(cmd) if resume_of(cmd) == Resume::Step => {
            super::state::planned_step(df, &bound(cmd), prev_state, row, staged, workspace, resident, |slot, default, wanted| {
                super::row::operand(df, cmd, slot, default, wanted, &|_, _| None)
            })
        }
        _ => Ok(None),
    };
    let Some(scratch) = scratch else { return step(next); };
    let staged = scratch.staged(prev_state.len())?;
    let value = continued!(step(staged)?);
    next.copy_from_slice(staged);
    Ok(Some(value))
}

/// The step of the bound command `name` / `sub` at `row` over the prepared operands (see
/// [`execute_resume_step`]).
#[allow(clippy::too_many_arguments)] // the step's own inputs, passed through
pub(super) fn step_of(
    views: &[Option<&[f64]>; 8],
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
    prev: &[f64],
    row: usize,
    next: &mut [f64],
) -> Option<f64> {
    let p = |i| arg_usize(args, i);
    let close = || views[0];
    let pair = || Some((views[0]?, views[1]?));
    let hlc = || Some((views[0]?, views[1]?, views[2]?));
    match (name, sub) {
        ("rsi", _) => ind::rsi_resume_one(close()?, p(0), row, prev, next),
        ("cmo", _) => ind::cmo_resume_one(close()?, p(0), row, prev, next),
        ("obv", _) => {
            let (c, v) = pair()?;
            ind::obv_resume_one(c, v, row, prev, next)
        }
        ("ad", _) => {
            let (h, l, c) = hlc()?;
            let v = views[3]?;
            ind::ad_resume_one(h, l, c, v, row, prev, next)
        }
        ("dema", _) => ind::dema_resume_one(close()?, p(0), row, prev, next),
        ("tema", _) => ind::tema_resume_one(close()?, p(0), row, prev, next),
        ("t3", _) => ind::t3_resume_one(close()?, p(0), arg_f64(args, 1), row, prev, next),
        ("kama", _) => ind::kama_resume_one(close()?, p(0), row, prev, next),
        ("ht_dcperiod", _) => ind::ht_dcperiod_resume_one(close()?, row, prev, next),
        ("mama", _) => ind::mama_resume_one(close()?, arg_f64(args, 0), arg_f64(args, 1), sub == Some("fama"), row, prev, next),
        ("asi", _) => {
            let o = views[0]?;
            let h = views[1]?;
            let l = views[2]?;
            let c = views[3]?;
            ind::asi_resume_one(o, h, l, c, arg_f64(args, 0), row, prev, next)
        }
        ("macd", None) => ind::macd_resume_one(close()?, p(0), p(1), row, prev, next),
        ("macdfix", None) => ind::macd_resume_one(close()?, 12, 26, row, prev, next),
        ("macd", Some(line)) => {
            let hist = line == "histogram";
            ind::macd_signal_resume_one(close()?, p(0), p(1), p(2), hist, row, prev, next)
        }
        // macdfix: fixed 12/26, the signal period is argument 0
        ("macdfix", Some(line)) => {
            let hist = line == "histogram";
            ind::macd_signal_resume_one(close()?, 12, 26, p(0), hist, row, prev, next)
        }
        ("sar", _) => {
            let (h, l) = pair()?;
            ind::sar_resume_one(h, l, arg_f64(args, 0), arg_f64(args, 1), row, prev, next)
        }
        ("sarext", _) => {
            let (h, l) = pair()?;
            let a = |i| arg_f64(args, i);
            ind::sarext_resume_one(
                h, l, a(1), a(2), a(3), a(4), a(5), a(6), a(7), row, prev, next,
            )
        }
        ("plus_di", _) => {
            let (h, l, c) = hlc()?;
            ind::plus_di_resume_one(h, l, c, p(0), row, prev, next)
        }
        ("minus_di", _) => {
            let (h, l, c) = hlc()?;
            ind::minus_di_resume_one(h, l, c, p(0), row, prev, next)
        }
        ("dx", _) => {
            let (h, l, c) = hlc()?;
            ind::dx_resume_one(h, l, c, p(0), row, prev, next)
        }
        ("adx", _) => {
            let (h, l, c) = hlc()?;
            ind::adx_resume_one(h, l, c, p(0), row, prev, next)
        }
        ("adxr", _) => {
            let (h, l, c) = hlc()?;
            ind::adxr_resume_one(h, l, c, p(0), row, prev, next)
        }
        ("pvt", _) => {
            let (c, v) = pair()?;
            ind::pvt_resume_one(c, v, row, prev, next)
        }
        ("nvi", _) => {
            let (c, v) = pair()?;
            ind::nvi_resume_one(c, v, row, prev, next)
        }
        ("pvi", _) => {
            let (c, v) = pair()?;
            ind::pvi_resume_one(c, v, row, prev, next)
        }
        ("efi", _) => {
            let (c, v) = pair()?;
            ind::efi_resume_one(c, v, p(0), row, prev, next)
        }
        ("tsi", _) => ind::tsi_resume_one(close()?, p(0), p(1), row, prev, next),
        ("mass_index", _) => {
            let (h, l) = pair()?;
            ind::mass_index_resume_one(h, l, p(0), row, prev, next)
        }
        ("wad", _) => {
            let (h, l, c) = hlc()?;
            ind::wad_resume_one(h, l, c, row, prev, next)
        }
        // Width continues both stages before rounding them to price units.
        // the middle line is the EMA of close
        ("trix", _) => ind::trix_resume_one(close()?, p(0), row, prev, next),
        ("plus_dm", _) => {
            let (h, l) = pair()?;
            ind::plus_dm_resume_one(h, l, p(0), row, prev, next)
        }
        ("minus_dm", _) => {
            let (h, l) = pair()?;
            ind::minus_dm_resume_one(h, l, p(0), row, prev, next)
        }
        ("crsi", _) => ind::crsi_resume_one(views[0]?, arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2), row, prev, next),
        _ => unreachable!("a recursive Step command has a scalar kernel"), // LCOV_EXCL_LINE
    }
}
