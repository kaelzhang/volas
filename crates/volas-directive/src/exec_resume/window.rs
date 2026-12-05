//! Resumable window commands and composites of generic MA stages: those whose full computation carries a running
//! accumulator across the series (a sliding sum, sum of squares, weighted sum, …), and
//! the formulas of a row's own inputs (price transforms, TR, the momentum family). Each
//! resumes from the kernel's own state — its running sums in its exact operation order,
//! or nothing — one row at a time, bit-identical to recomputing the column; any other
//! finite-window command recomputes its last window instead (exact for it).
//!
//! The states and steps live next to their kernels in `volas_compute::raw`; this module
//! binds a command's arguments and inputs to them. The commands composed of moving
//! averages here (`apo`, `ppo`, `bias`, `dma`, `macdext`, `ma`) compose
//! [`MaStage`] stages, as their dispatch arms compose `ma_typed`; `mavp`'s stages are
//! [`Mavp`]'s.

use crate::exec::{arg_f64, arg_usize, hv_annualization};
use crate::operands::Operands;
use crate::complete::BoundCommand;
use crate::types::ArgValue;
use super::mavp::Mavp;
use volas_compute::raw::indicators::{self as ind, BollLine, MaStage, LinregLine};
use volas_numeric::wide::Wide;

/// The resumable state of the window or composite command `name` / `sub` over the rows `ops`
/// reads, or `None` when it carries none (a pure per-window command).
///
/// The lines of generic averages are recursions at a recursive MA type; their states —
/// sized by the averages' periods — are built only when the rows keep them
/// ([`super::state::kept`]), after the arm has read its inputs.
pub(crate) fn state(ops: &Operands, cmd: &BoundCommand) -> Option<Vec<f64>> {
    let (name, sub, args) = (cmd.name, cmd.sub, cmd.args);
    let kept = super::state::kept(ops, cmd);
    let p = |i| arg_usize(args, i);
    let close = || ops.f64(0, "close").ok();
    let hl = || Some((ops.f64(0, "high").ok()?, ops.f64(1, "low").ok()?));
    let hlc = || Some((ops.f64(0, "high").ok()?, ops.f64(1, "low").ok()?, ops.f64(2, "close").ok()?));
    let ohlc = || {
        Some((
            ops.f64(0, "open").ok()?,
            ops.f64(1, "high").ok()?,
            ops.f64(2, "low").ok()?,
            ops.f64(3, "close").ok()?,
        ))
    };
    if let Some(ppo) = recursive_ppo(name, args) {
        let data = close()?;
        return if kept { ppo.state(&data, ops.origin()) } else { None };
    }
    match (name, sub) {
        // a formula of its own row (and a fixed prior one) carries nothing
        ("avgprice" | "medprice" | "typprice" | "wclprice" | "tr" | "bop", _)
        | ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => Some(Vec::new()),
        ("ma", _) => ind::ma_state(&close()?, p(0), p(1), ops.origin()),
        ("wma", _) => ind::ma_state(&close()?, p(0), 2, ops.origin()),
        ("trima", _) => ind::trima_state(&close()?, p(0), ops.origin()),
        ("boll", None) => ind::ma_state(&close()?, p(0), 0, ops.origin()),
        ("boll", Some(_)) | ("bbw", _) => ind::boll_band_state(&close()?, p(0), ops.origin()),
        ("accbands", None) => ind::ma_state(&close()?, p(0), 0, ops.origin()),
        ("accbands", Some(band)) => {
            let (h, l) = hl()?;
            ind::accbands_band_state(&h, &l, p(0), band == "upper", ops.origin())
        }
        ("bbi", _) => ind::bbi_state(&close()?, p(0), p(1), p(2), p(3), ops.origin()),
        ("hma", _) => ind::hma_state(&close()?, p(0), ops.origin()),
        ("vwma", _) => ind::vwma_state(&close()?, &ops.f64(1, "volume").ok()?, p(0), ops.origin()),
        ("hv", _) => ind::hv_state(&close()?, p(0), ops.origin()),
        ("var" | "stddev", _) => ind::var_state(&close()?, p(0), ops.origin()),
        ("sum", _) => ind::sum_state(&close()?, p(0), ops.origin()),
        (
            "linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf",
            _,
        ) => ind::linreg_state(&close()?, p(0), ops.origin()),
        ("correl", _) => ind::correl_state(&close()?, &ops.f64_required(1).ok()?, p(0), ops.origin()),
        ("beta", _) => ind::beta_state(&close()?, &ops.f64_required(1).ok()?, p(0), ops.origin()),
        ("cci", _) => {
            let (h, l, c) = hlc()?;
            ind::cci_state(&h, &l, &c, p(0), ops.origin())
        }
        ("mfi", _) => {
            let (h, l, c) = hlc()?;
            ind::mfi_state(&h, &l, &c, &ops.f64(3, "volume").ok()?, p(0), ops.origin())
        }
        ("cog", _) => ind::cog_state(&close()?, p(0), ops.origin()),
        ("imi", _) => ind::imi_state(&ops.f64(0, "open").ok()?, &ops.f64(1, "close").ok()?, p(0), ops.origin()),
        ("ultosc", _) => {
            let (h, l, c) = hlc()?;
            ind::ultosc_state(&h, &l, &c, p(0), p(1), p(2), ops.origin())
        }
        ("cmf", _) => {
            let (h, l, c) = hlc()?;
            ind::cmf_state(&h, &l, &c, &ops.f64(3, "volume").ok()?, p(0), ops.origin())
        }
        ("dpo", _) => ind::dpo_state(&close()?, p(0), ops.origin()),
        ("emv", _) => {
            let (h, l) = hl()?;
            ind::emv_state(&h, &l, &ops.f64(2, "volume").ok()?, p(0), ops.origin())
        }
        ("kst", _) => ind::kst_state(&close()?, ops.origin()),
        ("coppock", _) => ind::coppock_state(&close()?, p(0), p(1), p(2), ops.origin()),
        ("relative_vigor", sub) => {
            let (o, h, l, c) = ohlc()?;
            ind::relative_vigor_state(&o, &h, &l, &c, p(0), sub == Some("signal"), ops.origin())
        }
        ("dkx", sub) => {
            let (o, h, l, c) = ohlc()?;
            ind::dkx_state(&o, &h, &l, &c, (sub == Some("ma")).then(|| p(0)), ops.origin())
        }
        ("wvad", _) => {
            let (o, h, l, c) = ohlc()?;
            ind::wvad_state(&o, &h, &l, &c, &ops.f64(4, "volume").ok()?, p(0), ops.origin())
        }
        ("vr", _) => ind::vr_state(&close()?, &ops.f64(1, "volume").ok()?, p(0), ops.origin()),
        ("stoch", Some("k" | "d")) | ("stochf", Some("d")) => {
            let (h, l, c) = hlc()?;
            if !kept { return None; }
            let (stages, k) = stoch_stages(name, sub, args);
            ind::stoch_state(&h, &l, &c, p(0), &stages[..k], ops.origin())
        }
        ("mavp", _) => {
            let (real, periods) = (close()?, ops.f64_required(1).ok()?);
            if !kept { return None; }
            Mavp::new(args).state(&real, &periods, ops.origin())
        }
        ("apo" | "ppo" | "bias" | "dma" | "macdext", _) => {
            let rows = close()?.len();
            if !kept { return None; }
            let a = averages(name, sub, args)?;
            if let Some(smooth) = a.smooth.filter(|stage| stage.reach() > 0) {
                let mut states = volas_compute::pass::States::default();
                composite_finite_pass(ops, rows, a, smooth, false, &mut states)?;
                return states.after;
            }
            let mut prev = composite_initial(name, sub, args, rows, ops.origin())?;
            let mut next = prev.clone();
            for row in 0..rows {
                composite_step(ops, name, sub, args, &prev, row, &mut next)?;
                std::mem::swap(&mut prev, &mut next);
            }
            Some(prev)
        }
        _ => None,
    }
}

/// One row of the finite-window command `name` / `sub` at `row` (a row of `ops`), from
/// `prev` into `next` (see [`state`]). `None` when it has no step.
pub(crate) fn step(
    ops: &Operands,
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
    prev: &[f64],
    row: usize,
    next: &mut [f64],
) -> Option<f64> {
    let p = |i| arg_usize(args, i);
    let close = || ops.f64(0, "close").ok();
    let hl = || Some((ops.f64(0, "high").ok()?, ops.f64(1, "low").ok()?));
    let hlc = || Some((ops.f64(0, "high").ok()?, ops.f64(1, "low").ok()?, ops.f64(2, "close").ok()?));
    let ohlc = || {
        Some((
            ops.f64(0, "open").ok()?,
            ops.f64(1, "high").ok()?,
            ops.f64(2, "low").ok()?,
            ops.f64(3, "close").ok()?,
        ))
    };
    if let Some(ppo) = recursive_ppo(name, args) {
        return ppo.step(*close()?.get(row)?, row.checked_add(ops.origin())?, prev, next);
    }
    match (name, sub) {
        ("maxindex" | "minindex" | "minmaxindex", _) => {
            let max = name == "maxindex" || sub == Some("max");
            ind::index_resume_one(&close()?, p(0), row, ops.origin(), max, prev, next)
        }

        // a formula of its own row (and a fixed prior one)
        ("avgprice", _) => {
            let (o, h, l, c) = ohlc()?;
            Some(ind::avgprice_value(o[row], h[row], l[row], c[row]))
        }
        ("medprice", _) => {
            let (h, l) = hl()?;
            Some(ind::medprice_value(h[row], l[row]))
        }
        ("bop", _) => {
            let (o, h, l, c) = ohlc()?;
            Some(ind::bop_value(o[row], h[row], l[row], c[row]))
        }
        ("typprice", _) => {
            let (h, l, c) = hlc()?;
            Some(ind::typprice_value(h[row], l[row], c[row]))
        }
        ("wclprice", _) => {
            let (h, l, c) = hlc()?;
            Some(ind::wclprice_value(h[row], l[row], c[row]))
        }
        ("tr", _) => {
            let (h, l, c) = hlc()?;
            Some(if row == 0 { f64::NAN } else { ind::tr_at(&h, &l, &c, row) })
        }
        ("mom" | "roc" | "rocp" | "rocr" | "rocr100", _) => Some(ind::Momentum::of(name)?.at(&close()?, p(0), row)),
        ("ma", _) => ind::ma_step(&close()?, p(0), p(1), row, prev, next),
        ("wma", _) => ind::ma_step(&close()?, p(0), 2, row, prev, next),
        ("trima", _) => ind::trima_step(&close()?, p(0), row, prev, next),
        ("boll", None) => ind::ma_step(&close()?, p(0), 0, row, prev, next),
        ("boll", Some(band)) => {
            let line = if band == "upper" { BollLine::Upper } else { BollLine::Lower };
            ind::boll_band_step(&close()?, p(0), arg_f64(args, 1), line, row, prev, next)
        }
        ("bbw", _) => ind::boll_band_step(&close()?, p(0), 0.0, BollLine::Width, row, prev, next),
        ("accbands", None) => ind::ma_step(&close()?, p(0), 0, row, prev, next),
        ("accbands", Some(band)) => {
            let (h, l) = hl()?;
            ind::accbands_band_step(&h, &l, p(0), band == "upper", row, prev, next)
        }
        ("bbi", _) => ind::bbi_step(&close()?, p(0), p(1), p(2), p(3), row, prev, next),
        ("hma", _) => ind::hma_step(&close()?, p(0), row, prev, next),
        ("vwma", _) => ind::vwma_step(&close()?, &ops.f64(1, "volume").ok()?, p(0), row, prev, next),
        ("hv", _) => ind::hv_step(&close()?, p(0), hv_annualization(args), row, prev, next),
        ("var", _) => ind::var_step(&close()?, p(0), None, row, prev, next),
        ("stddev", _) => ind::var_step(&close()?, p(0), Some(arg_f64(args, 1)), row, prev, next),
        ("sum", _) => ind::sum_step(&close()?, p(0), row, prev, next),
        ("linearreg", _) => ind::linreg_step(&close()?, p(0), LinregLine::Value, row, prev, next),
        ("linearreg_slope", _) => ind::linreg_step(&close()?, p(0), LinregLine::Slope, row, prev, next),
        ("linearreg_intercept", _) => {
            ind::linreg_step(&close()?, p(0), LinregLine::Intercept, row, prev, next)
        }
        ("linearreg_angle", _) => ind::linreg_step(&close()?, p(0), LinregLine::Angle, row, prev, next),
        ("tsf", _) => ind::linreg_step(&close()?, p(0), LinregLine::Forecast, row, prev, next),
        ("correl", _) => {
            ind::correl_step(&close()?, &ops.f64_required(1).ok()?, p(0), row, prev, next)
        }
        ("beta", _) => ind::beta_step(&close()?, &ops.f64_required(1).ok()?, p(0), row, prev, next),
        ("cci", _) => {
            let (h, l, c) = hlc()?;
            ind::cci_step(&h, &l, &c, p(0), row, prev, next)
        }
        ("mfi", _) => {
            let (h, l, c) = hlc()?;
            ind::mfi_step(&h, &l, &c, &ops.f64(3, "volume").ok()?, p(0), row, prev, next)
        }
        ("cog", _) => ind::cog_step(&close()?, p(0), row, prev, next),
        ("imi", _) => ind::imi_step(&ops.f64(0, "open").ok()?, &ops.f64(1, "close").ok()?, p(0), row, prev, next),
        ("ultosc", _) => {
            let (h, l, c) = hlc()?;
            ind::ultosc_step(&h, &l, &c, p(0), p(1), p(2), row, prev, next)
        }
        ("cmf", _) => {
            let (h, l, c) = hlc()?;
            ind::cmf_step(&h, &l, &c, &ops.f64(3, "volume").ok()?, p(0), row, prev, next)
        }
        ("dpo", _) => ind::dpo_step(&close()?, p(0), row, prev, next),
        ("emv", _) => {
            let (h, l) = hl()?;
            ind::emv_step(&h, &l, &ops.f64(2, "volume").ok()?, p(0), row, prev, next)
        }
        ("kst", _) => ind::kst_step(&close()?, row, prev, next),
        ("coppock", _) => ind::coppock_step(&close()?, p(0), p(1), p(2), row, prev, next),
        ("relative_vigor", sub) => {
            let (o, h, l, c) = ohlc()?;
            ind::relative_vigor_step(&o, &h, &l, &c, p(0), sub == Some("signal"), row, prev, next)
        }
        ("dkx", sub) => {
            let (o, h, l, c) = ohlc()?;
            ind::dkx_step(&o, &h, &l, &c, (sub == Some("ma")).then(|| p(0)), row, prev, next)
        }
        ("wvad", _) => {
            let (o, h, l, c) = ohlc()?;
            ind::wvad_step(&o, &h, &l, &c, &ops.f64(4, "volume").ok()?, p(0), row, prev, next)
        }
        ("vr", _) => ind::vr_step(&close()?, &ops.f64(1, "volume").ok()?, p(0), row, prev, next),
        ("stoch", Some("k" | "d")) | ("stochf", Some("d")) => {
            let (h, l, c) = hlc()?;
            let (stages, k) = stoch_stages(name, sub, args);
            let step = if ops.all_finite() { ind::stoch_step_complete } else { ind::stoch_step };
            step(&h, &l, &c, p(0), &stages[..k], row, prev, next)
        }
        ("apo" | "ppo" | "bias" | "dma" | "macdext", _) => composite_step(ops, name, sub, args, prev, row, next),
        _ => None, // LCOV_EXCL_LINE every line whose spec declares a step has an arm
    }
}

/// A stochastic line's smoothing stages `(period, matype)` (see `ind::stoch_step`) and
/// how many of them there are.
pub(super) fn stoch_stages(name: &str, sub: Option<&str>, args: &[ArgValue]) -> ([(usize, usize); 2], usize) {
    let p = |i| arg_usize(args, i);
    match (name, sub) {
        ("stoch", Some("d")) => ([(p(1), p(2)), (p(3), p(4))], 2),
        _ => ([(p(1), p(2)), (0, 0)], 1),
    }
}

/// The averages a composite command is made of: the line's two `(fast, slow)` and, for
/// a smoothed line, the smoother — as their dispatch arms build them.
pub(super) struct Averages {
    pub fast: MaStage,
    pub slow: MaStage,
    pub smooth: Option<MaStage>,
}

pub(super) fn averages(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<Averages> {
    let p = |i| arg_usize(args, i);
    let ma = MaStage::new;
    Some(match (name, sub) {
        ("bias", _) => Averages { fast: ma(1, 0)?, slow: ma(p(0), 0)?, smooth: None },
        ("dma", sub) => Averages {
            fast: ma(p(0), 0)?,
            slow: ma(p(1), 0)?,
            smooth: if sub.is_some() { Some(ma(p(2), 0)?) } else { None },
        },
        ("macdext", sub) => {
            let ((fp, fm), (sp, sm)) = ind::oscillator_order((p(0), p(1)), (p(2), p(3)));
            Averages {
                fast: ma(fp, fm)?,
                slow: ma(sp, sm)?,
                smooth: if sub.is_some() { Some(ma(p(4), p(5))?) } else { None },
            }
        }
        // apo / ppo, in TA-Lib's order
        _ => {
            let ((fp, fm), (sp, sm)) = ind::oscillator_order((p(0), p(2)), (p(1), p(2)));
            Averages { fast: ma(fp, fm)?, slow: ma(sp, sm)?, smooth: None }
        }
    })
}

/// Trailing recovery words for a composite's finite window or recursive state.
pub(super) fn composite_smooth_extra(smooth: MaStage) -> usize {
    let reach = smooth.reach();
    if reach > 0 { reach } else { smooth.recursive_scale_words() }
}

/// The length of a composite command's state.
fn composite_len(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<usize> {
    let a = averages(name, sub, args)?;
    let smooth = a.smooth.map_or(Some(0), |s| s.chained_len().checked_add(composite_smooth_extra(s)))?;
    a.fast.state_len().checked_add(a.slow.state_len())?.checked_add(smooth)
}

/// A composite command's state before its first row, at absolute position `origin`:
/// each average's own.
fn composite_initial(name: &str, sub: Option<&str>, args: &[ArgValue], rows: usize, origin: usize) -> Option<Vec<f64>> {
    let a = averages(name, sub, args)?;
    let mut v = a.fast.initial(rows, origin)?;
    v.extend(a.slow.initial(rows, origin)?);
    if let Some(smooth) = a.smooth {
        v.extend(smooth.chained_initial(rows, origin)?);
        v.resize(v.len().checked_add(composite_smooth_extra(smooth))?, 0.0);
    }
    Some(v)
}

/// Causal row-by-row pass for a composite whose batch path encountered an overflowing
/// intermediate leg or line: shared by batch evaluation and state-capturing passes so
/// prefix values stay invariant and unit scale resumes once extremes leave.
#[cold]
#[inline(never)]
pub(crate) fn composite_causal_pass<S: volas_compute::pass::StateSink>(
    ops: &Operands,
    rows: usize,
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
    states: &mut S,
) -> Vec<f64> {
    if let Some(a) = averages(name, sub, args) {
        if let Some(smooth) = a.smooth.filter(|stage| stage.reach() > 0) {
            let hist = matches!((name, sub), ("macdext", Some("histogram")));
            return composite_finite_pass(ops, rows, a, smooth, hist, states)
                .unwrap_or_else(|| vec![f64::NAN; rows]);
        }
    }
    let Some(mut prev) = composite_initial(name, sub, args, rows, ops.origin()) else {
        return vec![f64::NAN; rows];
    };
    let mut next = prev.clone();
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let value = composite_step(ops, name, sub, args, &prev, row, &mut next).unwrap_or(f64::NAN);
        out.push(value);
        states.record_sized(row, rows, next.len(), |dst| dst.extend_from_slice(&next));
        std::mem::swap(&mut prev, &mut next);
    }
    out
}

fn composite_finite_pass<S: volas_compute::pass::StateSink>(
    ops: &Operands, rows: usize, a: Averages, smooth: MaStage, hist: bool, states: &mut S,
) -> Option<Vec<f64>> {
    let reach = smooth.reach();
    if reach > rows {
        return None;
    }
    let origin = ops.origin();
    let data = ops.f64(0, "close").ok()?;
    let (lf, ls) = (a.fast.state_len(), a.slow.state_len());
    let mut prev = a.fast.initial(rows, origin)?;
    prev.extend(a.slow.initial(rows, origin)?);
    let mut next = prev.clone();
    let mut legs = states.child();
    let mut line = Vec::with_capacity(rows);
    let mut wide_words = Vec::with_capacity(rows);
    let mut hist_lines = if hist { Vec::with_capacity(rows) } else { Vec::new() };
    for row in 0..rows {
        let term = |i| data[i];
        let (n_fast, n_slow) = next.split_at_mut(lf);
        let f = a.fast.step(row, term, &prev[..lf], n_fast)?;
        let s = a.slow.step(row, term, &prev[lf..], n_slow)?;
        let (plain, word, wide) = composite_line(&a, n_fast, n_slow, f, s)?;
        line.push(plain);
        wide_words.push(word);
        if hist {
            hist_lines.push(wide.unwrap_or_else(|| Wide::of(plain)));
        }
        legs.record_sized(row, rows, lf + ls, |dst| dst.extend_from_slice(&next));
        std::mem::swap(&mut prev, &mut next);
    }
    let mut stage = states.child();
    let mut values = smooth.pass(&line, origin, &mut stage)?;
    states.compose(rows, &[&legs, &stage], 2 * reach, |end, out| {
        let first = end.saturating_sub(reach);
        for input in [&line, &wide_words] {
            out.resize(out.len() + reach.saturating_sub(end), 0.0);
            out.extend_from_slice(&input[first..end]);
        }
    });
    let mut recovery = ind::FiniteMeanRecovery::new(smooth)?;
    let mut last_overflow = None;
    for (row, value) in values.iter_mut().enumerate() {
        let plain = line[row];
        if plain.is_infinite() {
            last_overflow = Some(row);
        }
        let signal = recovery.push(plain, wide_words[row], COMPOSITE_LOWER_BITS);
        if value.is_nan() && last_overflow.is_some_and(|i| row - i < reach) {
            if let Some(signal) = signal {
                *value = if hist { (hist_lines[row] - signal).value() } else { signal.value() };
                continue;
            }
        }
        if hist {
            *value = plain - *value;
        }
    }
    Some(values)
}

const COMPOSITE_LOWER_BITS: i32 = -volas_numeric::scale::ScalePower::LOWER_BITS;

fn composite_line(
    a: &Averages, n_fast: &[f64], n_slow: &[f64], f: f64, s: f64,
) -> Option<(f64, f64, Option<Wide>)> {
    let plain = f - s;
    if !f.is_nan() && !s.is_nan() && (f.is_infinite() || s.is_infinite() || plain.is_infinite()) {
        let wide = composite_wide_diff(a.fast, a.slow, n_fast, n_slow, f, s)?;
        let value = wide.value();
        let word = if value.is_infinite() { wide.at(i64::from(COMPOSITE_LOWER_BITS)) } else { 0.0 };
        Some((value, word, Some(wide)))
    } else {
        Some((plain, 0.0, None))
    }
}

#[cold]
#[inline(never)]
fn composite_wide_diff(
    fast: MaStage,
    slow: MaStage,
    n_fast: &[f64],
    n_slow: &[f64],
    f: f64,
    s: f64,
) -> Option<volas_numeric::wide::Wide> {
    Some(fast.read_wide(n_fast, f)?.combine(slow.read_wide(n_slow, s)?, |x, y| x - y))
}

fn admits_wide_ring(ring: &[f64], wide: &[f64]) -> bool {
    ring.len() == wide.len()
        && ring.iter().zip(wide).all(|(&r, &w)| {
            w.is_finite()
                && if r.is_infinite() {
                    w != 0.0 && w.is_sign_positive() == r.is_sign_positive()
                } else {
                    w == 0.0
                }
        })
}

/// One row of a composite command at `row`, from `prev` into `next`.
fn composite_step(
    ops: &Operands,
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
    prev: &[f64],
    row: usize,
    next: &mut [f64],
) -> Option<f64> {
    if prev.len() != composite_len(name, sub, args)? || next.len() != prev.len() {
        return None;
    }
    let data = ops.f64(0, "close").ok()?;
    let a = averages(name, sub, args)?;
    let term = |j: usize| data[j];
    let (lf, ls) = (a.fast.state_len(), a.slow.state_len());
    let (n_fast, rest) = next.split_at_mut(lf);
    let (n_slow, n_rest) = rest.split_at_mut(ls);
    let f = a.fast.step(row, term, &prev[..lf], n_fast)?;
    let s = a.slow.step(row, term, &prev[lf..lf + ls], n_slow)?;
    Some(match (name, a.smooth) {
        ("ppo" | "bias", _) => ind::finite_ppo_row(&data, row, a.fast, a.slow, f, s),
        (_, None) => {
            if (f.is_infinite() || s.is_infinite()) && !f.is_nan() && !s.is_nan() {
                composite_wide_diff(a.fast, a.slow, n_fast, n_slow, f, s)?.value()
            } else {
                f - s
            }
        }
        (_, Some(smooth)) => {
            let prev_rest = &prev[lf + ls..];
            let hist = matches!((name, sub), ("macdext", Some("histogram")));
            if smooth.reach() > 0 {
                step_finite_smooth(&a, smooth, n_fast, n_slow, f, s, hist, row, prev_rest, n_rest)?
            } else {
                let len = smooth.chained_len();
                let (prev_smooth, prev_scale) = prev_rest.split_at(len);
                let (n_smooth, n_scale) = n_rest.split_at_mut(len);
                let line = ((f.is_nan() || s.is_nan()) || (f.is_finite() && s.is_finite())).then_some(f - s);
                return smooth.step_recursive_line(
                    row, line, || composite_wide_diff(a.fast, a.slow, n_fast, n_slow, f, s),
                    hist, prev_smooth, prev_scale, n_smooth, n_scale,
                );
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn step_finite_smooth(
    a: &Averages,
    smooth: MaStage,
    n_fast: &[f64],
    n_slow: &[f64],
    f: f64,
    s: f64,
    hist: bool,
    row: usize,
    prev_rest: &[f64],
    n_rest: &mut [f64],
) -> Option<f64> {
    let lsmooth = smooth.chained_len();
    let reach = smooth.reach();
    let (prev_smooth, prev_wide) = prev_rest.split_at(lsmooth);
    if !admits_wide_ring(&prev_smooth[smooth.state_len()..], prev_wide) {
        return None;
    }
    let (n_smooth, n_wide) = n_rest.split_at_mut(lsmooth);
    let (line, wide_word, line_wide) = composite_line(a, n_fast, n_slow, f, s)?;
    let signal = smooth.step_chained(row, line, prev_smooth, n_smooth)?;
    if reach > 1 {
        n_wide[..reach - 1].copy_from_slice(&prev_wide[1..reach]);
    }
    n_wide[reach - 1] = wide_word;
    let n_ring = &n_smooth[smooth.state_len()..];
    if signal.is_nan() && row + 1 >= reach && n_ring.iter().any(|x| x.is_infinite()) {
        if let Some(sig_wide) = smooth.wide_finite_mean(n_ring, n_wide, COMPOSITE_LOWER_BITS) {
            return Some(if hist {
                let lw = line_wide.unwrap_or_else(|| volas_numeric::wide::Wide::of(line));
                lw.combine(sig_wide, |l, sig| l - sig).value()
            } else {
                sig_wide.value()
            });
        }
    }
    Some(if hist { line - signal } else { signal })
}

pub(super) fn recursive_ppo(name: &str, args: &[ArgValue]) -> Option<ind::RecursivePpo> {
    if name != "ppo" { return None; }
    ind::RecursivePpo::new(arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2))
}

pub(super) fn composite_state_len(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<usize> {
    if let Some(ppo) = recursive_ppo(name, args) {
        return Some(ppo.state_len());
    }
    composite_len(name, sub, args)
}

pub(super) fn composite_admits(name: &str, sub: Option<&str>, args: &[ArgValue], state: &[f64]) -> bool {
    if let Some(ppo) = recursive_ppo(name, args) {
        return ppo.admits(state);
    }
    let Some(a) = averages(name, sub, args) else { return false };
    let (lf, ls) = (a.fast.state_len(), a.slow.state_len());
    let Some(expected) = composite_len(name, sub, args) else { return false };
    state.len() == expected
        && a.fast.admits_state(&state[..lf])
        && a.slow.admits_state(&state[lf..lf + ls])
        && a.smooth.is_none_or(|s| {
            let len = s.chained_len();
            let smooth_state = &state[lf + ls..lf + ls + len];
            let tail = &state[lf + ls + len..];
            s.admits_chained(smooth_state)
                && if s.reach() > 0 {
                    admits_wide_ring(&smooth_state[s.state_len()..], tail)
                } else {
                    s.admits_recursive_scale(smooth_state, tail)
                }
        })
}

#[cfg(test)]
#[path = "composite_work_tests.rs"]
mod composite_work_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_composite_rejects_an_unknown_price_scale() {
        let smooth = MaStage::ema(2);
        let state = smooth.chained_initial(2, 0).unwrap();
        let scale = [1.0, 0.0]; // Neither plain nor the composite's lowered units.
        let mut next = vec![3.0; state.len()];
        let mut next_scale = [3.0; volas_numeric::scale::ScalePower::WORDS];
        assert_eq!(smooth.step_recursive_line(
            0, Some(0.0), || Some(volas_numeric::wide::Wide::of(0.0)),
            false, &state, &scale, &mut next, &mut next_scale,
        ), None);
        assert_eq!(next, vec![3.0; state.len()]);
        assert_eq!(next_scale, [3.0; volas_numeric::scale::ScalePower::WORDS]);
    }
}
