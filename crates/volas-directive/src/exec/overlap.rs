//! Command dispatch — moving averages, SAR, and oscillator / overlap studies
//! (group 1 of the exec_command family chain).

use super::*;
use volas_core::Result;
use crate::types::ArgValue;
use volas_compute::raw::indicators as ind;
use volas_core::Column;

pub(super) fn dispatch(
    ops: &Operands,
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
) -> Result<Column> {
    let close = |i| ops.f64(i, "close");
    let f64col = |v: Vec<f64>| Ok(Column::f64(v));
    match (name, sub) {
        ("ma", _) => f64col(ma_typed(
            &close(0)?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            true,
            ops.origin(),
        )),
        ("ema", _) => f64col(ind::ema(&close(0)?, arg_usize(args, 0))),
        ("smma", _) => f64col(ind::smma(&close(0)?, arg_usize(args, 0))),
        ("wma", _) => f64col(ind::wma(&close(0)?, arg_usize(args, 0), ops.origin())),
        ("vwma", _) => {
            let close = close(0)?;
            let volume = ops.f64(1, "volume")?;
            let within_band = ops.known_input_fact() == Some(volas_core::missing::InputFact::WithinBand);
            f64col(ind::vwma_pass_with(&close, &volume, arg_usize(args, 0), ops.origin(), within_band, &mut ()))
        }
        ("alma", _) => f64col(ind::alma(
            &close(0)?,
            arg_usize(args, 0),
            arg_f64(args, 1),
            arg_f64(args, 2),
        )),
        ("hma", _) => f64col(ind::hma(&close(0)?, arg_usize(args, 0), ops.origin())),
        ("swma", _) => {
            let x = close(0)?;
            f64col(ind::swma_with(&x, ops.all_bounded()))
        }
        ("dema", _) => f64col(ind::dema(&close(0)?, arg_usize(args, 0))),
        ("tema", _) => f64col(ind::tema(&close(0)?, arg_usize(args, 0))),
        ("trima", _) => f64col(ind::trima(&close(0)?, arg_usize(args, 0), ops.origin())),
        ("t3", _) => {
            let x = close(0)?;
            f64col(ind::t3_admitted_pass(&x, arg_usize(args, 0), arg_f64(args, 1), ops.all_bounded(), &mut ()))
        }
        ("kama", _) => f64col(ind::kama(&close(0)?, arg_usize(args, 0), ops.origin())),
        // MA with a per-row variable period: the period for row i is the (truncated,
        // clamped) value of the required second `periods` series. Each distinct period's
        // MA is computed once and cached.
        ("mavp", _) => {
            let real = close(0)?;
            let periods = ops.f64_required(1)?;
            // min_p <= max_p is guaranteed by validate_cross_args (which runs
            // before dispatch), so the period clamp cannot panic.
            let min_p = arg_usize(args, 0);
            let max_p = arg_usize(args, 1);
            let matype = arg_usize(args, 2);
            let lb = ind::generic_ma_lookback(max_p, matype);
            let n = real.len();
            let mut out = vec![f64::NAN; n];
            if n <= lb { return f64col(out); }
            // Each distinct period's MA is computed once, over the sub-slice that makes its
            // first valid value land exactly at `lb` — i.e. TA-Lib re-seeds every period's
            // MA at the output start (matters for recursive MAs like EMA; windowed MAs are
            // position-independent). `cache[p] = (start, sub_ma)`; MAVP[i] = sub_ma[i-start].
            // `cache[p] = (start, sub_ma)` indexed by the clamped period directly: `p` is a
            // small bounded usize (`<= max_p`), so a flat Vec beats a HashMap whose per-bar
            // hash + probe dominated this loop. Values are unchanged — only the lookup is faster.
            let mut cache: Vec<Option<(usize, Vec<f64>)>> = vec![None; max_p + 1];
            for i in lb..n {
                let Some(p) = ind::mavp_period(periods[i], min_p, max_p) else {
                    continue; // a missing period: the row is missing
                };
                if cache[p].is_none() {
                    let start = lb - ind::generic_ma_lookback(p, matype);
                    let sub = ma_typed(&real[start..], p, matype, true, ops.origin() + start);
                    cache[p] = Some((start, sub));
                }
                let (start, sub) = cache[p].as_ref().unwrap();
                out[i] = sub[i - start];
            }
            f64col(out)
        }
        ("sar", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            f64col(ind::sar_with(
                &high,
                &low,
                arg_f64(args, 0),
                arg_f64(args, 1),
                ops.all_bounded(),
            ))
        }
        ("sarext", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            f64col(ind::sarext_with(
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
            ))
        }
        // Price oscillators: fast MA - slow MA, of a chosen MA type (default SMA).
        ("apo", _) => {
            let data = close(0)?;
            let mt = arg_usize(args, 2);
            let (fast, slow) = ((arg_usize(args, 0), mt), (arg_usize(args, 1), mt));
            let (f, s) = oscillator_mas(&data, fast, slow, ops.origin());
            if !ops.all_bounded() && (f.iter().any(|x| x.is_infinite()) || s.iter().any(|x| x.is_infinite())) {
                return f64col(scaled_oscillator_diff(&data, fast, slow, ops.origin()));
            }
            f64col((0..data.len()).map(|i| f[i] - s[i]).collect())
        }
        // MACDEXT: a MACD whose fast/slow/signal MAs each take a configurable type
        // (matypes default to SMA, not macd's fixed EMA). The line is emitted at its
        // natural start (best practice, like macd); signal/histogram follow.
        ("macdext", sub) => {
            let data = close(0)?;
            let fast = (arg_usize(args, 0), arg_usize(args, 1));
            let slow = (arg_usize(args, 2), arg_usize(args, 3));
            let (f, s) = oscillator_mas(&data, fast, slow, ops.origin());
            let inf_leg = !ops.all_bounded()
                && (f.iter().any(|x| x.is_infinite()) || s.iter().any(|x| x.is_infinite()));
            let line: Vec<f64> = (0..data.len()).map(|i| f[i] - s[i]).collect();
            match sub {
                None => {
                    if inf_leg {
                        return f64col(scaled_oscillator_diff(&data, fast, slow, ops.origin()));
                    }
                    f64col(line)
                }
                _ => {
                    let sig_spec = (arg_usize(args, 4), arg_usize(args, 5));
                    let hist = sub != Some("signal");
                    if inf_leg || (!ops.all_bounded() && line.iter().any(|x| x.is_infinite())) {
                        return f64col(scaled_macdext(&data, fast, slow, sig_spec, hist, ops.origin()));
                    }
                    // the MACD line warms up with NaN: not known complete
                    let signal = ma_typed(&line, sig_spec.0, sig_spec.1, false, ops.origin());
                    if !ops.all_bounded() && hist && signal.iter().any(|x| x.is_infinite()) {
                        return f64col(scaled_macdext(&data, fast, slow, sig_spec, true, ops.origin()));
                    }
                    if !hist {
                        f64col(signal)
                    } else {
                        f64col((0..line.len()).map(|i| line[i] - signal[i]).collect())
                    }
                }
            }
        }
        ("ppo", _) => {
            let data = close(0)?;
            let mt = arg_usize(args, 2);
            if let Some(ppo) = ind::RecursivePpo::new(arg_usize(args, 0), arg_usize(args, 1), mt) {
                return f64col(ppo.pass(&data, ops.origin(), ops.all_bounded(), &mut ()));
            }
            let ((fp, fm), (sp, sm)) = ind::oscillator_order((arg_usize(args, 0), mt), (arg_usize(args, 1), mt));
            let mut f = ma_typed(&data, fp, fm, true, ops.origin());
            let s = ma_typed(&data, sp, sm, true, ops.origin());
            let within_band = ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand);
            let fs = ind::MaStage::new(fp, fm).expect("validated fast MA stage");
            let ss = ind::MaStage::new(sp, sm).expect("validated slow MA stage");
            finite_ppo_in_place(&data, &mut f, &s, fs, ss, ops.all_bounded(), within_band);
            f64col(f)
        }

        // Group E China-market wrappers (formula-equivalent to apo/ppo, fixed to SMA).
        // bias:N ≡ ppo:1,N,0 — the percentage deviation of close from its N-period SMA.
        ("bias", _) => {
            let data = close(0)?;
            let sp = arg_usize(args, 0);
            let mut f = ma_typed(&data, 1, 0, true, ops.origin());
            let s = ma_typed(&data, sp, 0, true, ops.origin());
            let within_band = ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand);
            let fs = ind::MaStage::new(1, 0).expect("validated fast SMA stage");
            let ss = ind::MaStage::new(sp, 0).expect("validated slow SMA stage");
            finite_ppo_in_place(&data, &mut f, &s, fs, ss, ops.all_bounded(), within_band);
            f64col(f)
        }
        // dma's DDD line = SMA(fast) − SMA(slow), positional as 通达信 (≡ apo:fast,slow,0 for
        // fast ≤ slow; apo orders its averages as TA-Lib); dma.ama is the M-period SMA of that line.
        ("dma", sub) => {
            let data = close(0)?;
            let (p0, p1) = (arg_usize(args, 0), arg_usize(args, 1));
            let f = ma_typed(&data, p0, 0, true, ops.origin());
            let s = ma_typed(&data, p1, 0, true, ops.origin());
            let line: Vec<f64> = (0..data.len()).map(|i| f[i] - s[i]).collect();
            match sub {
                None => f64col(line),
                _ => {
                    let p2 = arg_usize(args, 2);
                    if !ops.all_bounded() && line.iter().any(|x| x.is_infinite()) {
                        return f64col(scaled_dma_ama(&data, p0, p1, p2, ops.origin()));
                    }
                    f64col(ma_typed(&line, p2, 0, false, ops.origin()))
                }
            }
        }

        // Group B convention-sensitive indicators.
        ("vortex", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::vortex_with(
                [&high, &low, &close],
                arg_usize(args, 0),
                sub == Some("plus"),
                ops.origin(),
                ops.all_finite(),
            ))
        }
        ("brar", Some("br")) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::brar_br(&high, &low, &close, arg_usize(args, 0), ops.origin()))
        }
        ("brar", _) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            f64col(ind::brar_ar(&open, &high, &low, arg_usize(args, 0), ops.origin()))
        }
        ("vr", _) => {
            let close = ops.f64(0, "close")?;
            let volume = ops.f64(1, "volume")?;
            f64col(ind::vr_pass_with(&close, &volume, arg_usize(args, 0), ops.origin(), ops.all_finite(), &mut ()))
        }
        ("coppock", _) => {
            let c = close(0)?;
            f64col(ind::coppock_pass_with(&c, arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2), ops.origin(), ops.clean(), &mut ()))
        }
        ("relative_vigor", sub) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            let close = ops.f64(3, "close")?;
            let n = arg_usize(args, 0);
            f64col(ind::relative_vigor_batch([&open, &high, &low, &close], n, ops.origin(), ops.input_band_hint(), sub == Some("signal"), &mut ()))
        }
        ("dkx", sub) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            let close = ops.f64(3, "close")?;
            if sub == Some("ma") {
                f64col(ind::dkx_ma(&open, &high, &low, &close, arg_usize(args, 0), ops.origin()))
            } else {
                f64col(ind::dkx(&open, &high, &low, &close, ops.origin()))
            }
        }
        ("wvad", _) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            let close = ops.f64(3, "close")?;
            let volume = ops.f64(4, "volume")?;
            f64col(ind::wvad_pass_with(&open, &high, &low, &close, &volume, arg_usize(args, 0), ops.origin(), ops.known_input_fact(), &mut ()))
        }
        ("cdp", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let line = match sub {
                Some("ah") => ind::CdpLine::Ah,
                Some("nh") => ind::CdpLine::Nh,
                Some("nl") => ind::CdpLine::Nl,
                Some("al") => ind::CdpLine::Al,
                _ => ind::CdpLine::Cdp,
            };
            f64col(ind::cdp_with(&high, &low, &close, line, ops.all_bounded()))
        }
        ("mike", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let line = match sub {
                Some("midr") => ind::MikeLine::MidR,
                Some("strongr") => ind::MikeLine::StrongR,
                Some("weaks") => ind::MikeLine::WeakS,
                Some("mids") => ind::MikeLine::MidS,
                Some("strongs") => ind::MikeLine::StrongS,
                _ => ind::MikeLine::WeakR,
            };
            f64col(ind::mike_with(&high, &low, &close, arg_usize(args, 0), line, ops.clean()))
        }
        ("keltner", sub) => {
            let ema_period = arg_usize(args, 0);
            match sub {
                None => f64col(ind::ema(&ops.f64(0, "close")?, ema_period)),
                _ => {
                    let high = ops.f64(0, "high")?;
                    let low = ops.f64(1, "low")?;
                    let close = ops.f64(2, "close")?;
                    f64col(ind::keltner_band(
                        &close,
                        &high,
                        &low,
                        ema_period,
                        arg_usize(args, 1),
                        arg_f64(args, 2),
                        sub == Some("upper"),
                    ))
                }
            }
        }
        ("stoch_momentum", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let k = arg_usize(args, 0);
            let d = arg_usize(args, 1);
            let signal = (sub == Some("signal")).then(|| arg_usize(args, 2));
            f64col(ind::stoch_momentum_pass_with(&high, &low, &close, k, d, signal, ops.all_bounded(), &mut ()))
        }
        ("ttm_squeeze", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let n = arg_usize(args, 0);
            if sub == Some("on") {
                f64col(ind::ttm_squeeze_on_with(
                    [&high, &low, &close],
                    n,
                    [arg_f64(args, 1), arg_f64(args, 2)],
                    ops.origin(),
                    ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand),
                ))
            } else {
                f64col(ind::ttm_squeeze_momentum_with(&high, &low, &close, n, ops.origin(), ops.all_bounded()))
            }
        }
        ("pivot_points", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let line = match sub {
                Some("r1") => ind::PivotLine::R1,
                Some("s1") => ind::PivotLine::S1,
                Some("r2") => ind::PivotLine::R2,
                Some("s2") => ind::PivotLine::S2,
                Some("r3") => ind::PivotLine::R3,
                Some("s3") => ind::PivotLine::S3,
                _ => ind::PivotLine::Pp,
            };
            f64col(ind::pivot_points_with(&high, &low, &close, line, ops.all_bounded()))
        }
        ("ichimoku", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let line = match sub {
                Some("kijun") => ind::IchimokuLine::Kijun,
                Some("senkou_a") => ind::IchimokuLine::SenkouA,
                Some("senkou_b") => ind::IchimokuLine::SenkouB,
                Some("chikou") => ind::IchimokuLine::Chikou,
                _ => ind::IchimokuLine::Tenkan,
            };
            f64col(ind::ichimoku_with(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                arg_usize(args, 1),
                arg_usize(args, 2),
                line,
                matches!(line, ind::IchimokuLine::Chikou) && ops.clean(),
            ))
        }
        ("wad", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::wad_with(&high, &low, &close, ops.all_bounded()))
        }
        ("asi", _) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            let close = ops.f64(3, "close")?;
            f64col(ind::asi(&open, &high, &low, &close, arg_f64(args, 0)))
        }
        ("supertrend", sub) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::supertrend(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                arg_f64(args, 1),
                sub == Some("direction"),
            ))
        }

        _ => super::momentum::dispatch(ops, name, sub, args),
    }
}

/// The fast and slow `(period, matype)` generic averages of a TA-Lib price oscillator
/// (`apo`, `ppo`, `macdext`) over `data`, in TA-Lib's order
/// ([`ind::oscillator_order`]: the longer period is the slow average).
fn oscillator_mas(data: &[f64], fast: (usize, usize), slow: (usize, usize), origin: usize) -> (Vec<f64>, Vec<f64>) {
    let ((fp, fm), (sp, sm)) = ind::oscillator_order(fast, slow);
    (ma_typed(data, fp, fm, true, origin), ma_typed(data, sp, sm, true, origin))
}

const COMPOSITE_DOWN: f64 = 1.0 / 1024.0;
const COMPOSITE_UP: f64 = 1024.0;

fn scale_finite(data: &[f64]) -> Vec<f64> {
    data.iter().map(|&x| if x.is_finite() { x * COMPOSITE_DOWN } else { f64::NAN }).collect()
}

#[cold]
#[inline(never)]
fn scaled_oscillator_diff(
    data: &[f64],
    fast: (usize, usize),
    slow: (usize, usize),
    origin: usize,
) -> Vec<f64> {
    let scaled = scale_finite(data);
    let (f, s) = oscillator_mas(&scaled, fast, slow, origin);
    (0..data.len()).map(|i| (f[i] - s[i]) * COMPOSITE_UP).collect()
}

#[cold]
#[inline(never)]
fn scaled_macdext(
    data: &[f64],
    fast: (usize, usize),
    slow: (usize, usize),
    signal: (usize, usize),
    histogram: bool,
    origin: usize,
) -> Vec<f64> {
    let scaled = scale_finite(data);
    let (f, s) = oscillator_mas(&scaled, fast, slow, origin);
    let line: Vec<f64> = (0..data.len()).map(|i| f[i] - s[i]).collect();
    let sig = ma_typed(&line, signal.0, signal.1, false, origin);
    if histogram {
        (0..line.len()).map(|i| (line[i] - sig[i]) * COMPOSITE_UP).collect()
    } else {
        sig.into_iter().map(|v| v * COMPOSITE_UP).collect()
    }
}

#[cold]
#[inline(never)]
fn scaled_dma_ama(data: &[f64], p0: usize, p1: usize, p2: usize, origin: usize) -> Vec<f64> {
    let scaled = scale_finite(data);
    let f = ma_typed(&scaled, p0, 0, true, origin);
    let s = ma_typed(&scaled, p1, 0, true, origin);
    let line: Vec<f64> = (0..data.len()).map(|i| f[i] - s[i]).collect();
    ma_typed(&line, p2, 0, false, origin)
        .into_iter()
        .map(|v| v * COMPOSITE_UP)
        .collect()
}

pub(crate) fn finite_ppo_in_place(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: ind::MaStage,
    slow_stage: ind::MaStage,
    bounded: bool,
    within_band: bool,
) {
    if within_band {
        ind::percent_oscillator_in_place(fast, slow, bounded);
        return;
    }
    let tiny = fast
        .iter()
        .zip(slow)
        .any(|(&f, &s)| !f.is_nan() && !s.is_nan() && (f.abs() < f64::MIN_POSITIVE || s.abs() < f64::MIN_POSITIVE));
    if !tiny {
        ind::percent_oscillator_in_place(fast, slow, bounded);
        return;
    }
    finite_ppo_repair(data, fast, slow, fast_stage, slow_stage);
}

#[cold]
#[inline(never)]
fn finite_ppo_repair(
    data: &[f64],
    fast: &mut [f64],
    slow: &[f64],
    fast_stage: ind::MaStage,
    slow_stage: ind::MaStage,
) {
    for (row, (f, &s)) in fast.iter_mut().zip(slow).enumerate() {
        let fv = *f;
        *f = if !fv.is_nan() && !s.is_nan() && (fv.abs() < f64::MIN_POSITIVE || s.abs() < f64::MIN_POSITIVE) {
            finite_ppo_tiny_row(data, row, fast_stage, slow_stage, fv, s)
        } else {
            ind::percent_oscillator::<false>(fv, s)
        };
    }
}

#[cold]
#[inline(never)]
pub(crate) fn finite_ppo_tiny_row(
    data: &[f64],
    row: usize,
    fast: ind::MaStage,
    slow: ind::MaStage,
    f: f64,
    s: f64,
) -> f64 {
    let span = slow.lookback() + 1;
    let win = &data[row + 1 - span..=row];
    let Some(max_exp) = win
        .iter()
        .copied()
        .filter(|&x| x != 0.0 && x.is_finite())
        .map(volas_core::float::exponent)
        .max()
    else {
        return ind::percent_oscillator::<false>(f, s);
    };
    if max_exp >= -900 {
        return ind::percent_oscillator::<false>(f, s);
    }
    let shifted: Vec<f64> = win.iter().map(|&x| volas_core::float::shift(x, -max_exp)).collect();
    let fu = fast.pass(&shifted, 0, &mut ()).and_then(|v| v.last().copied()).unwrap_or(f64::NAN);
    let su = slow.pass(&shifted, 0, &mut ()).and_then(|v| v.last().copied()).unwrap_or(f64::NAN);
    ind::percent_oscillator::<false>(fu, su)
}

#[cfg(test)]
mod tests {
    use crate::{exec::execute, parse};
    use volas_core::{Column, DataFrame};

    fn run(close: Vec<f64>, d: &str) -> Vec<f64> {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
        execute(&df, &parse(d).unwrap()).unwrap().to_f64_vec().unwrap()
    }

    /// TA-Lib `TA_INT_PO`: a slow MA of exactly zero gives 0, not ±inf.
    #[test]
    fn ppo_zero_slow_ma_gives_zero() {
        let r = run(vec![1.0, 2.0, -3.0, 4.0], "ppo:2,3,0");
        assert!(r[0].is_nan() && r[1].is_nan());
        assert_eq!(r[2], 0.0); // SMA3 = 0, SMA2 = -0.5
        assert!((r[3] - -50.0).abs() < 1e-12); // (0.5 - 1) / 1 * 100
    }

    /// The zero guard does not invent a value where the fast MA is still warming up.
    #[test]
    fn ppo_zero_slow_ma_keeps_fast_warm_up_nan() {
        assert!(super::ind::percent_oscillator::<false>(f64::NAN, 0.0).is_nan());
        assert_eq!(super::ind::percent_oscillator::<false>(1.0, 0.0), 0.0);
    }

    /// TA-Lib's oscillator order: the longer period is the slow average whichever
    /// position it is given in, so `ppo:3,2` is `ppo:2,3` (and `apo` / `macdext` alike).
    #[test]
    fn a_slow_period_given_first_is_still_the_slow_average() {
        let close = vec![1.0, -1.0, 5.0, 2.0, 7.0, 3.0];
        for (a, b) in [("ppo:3,2,0", "ppo:2,3,0"), ("apo:5,2,1", "apo:2,5,1"), ("macdext:4,1,2,0", "macdext:2,0,4,1")] {
            let (x, y) = (run(close.clone(), a), run(close.clone(), b));
            assert!(x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "{a} vs {b}");
        }
        let r = run(vec![1.0, -1.0, 5.0], "ppo:3,2,0");
        assert!(r[1].is_nan()); // SMA3 not yet defined
        assert!((r[2] - (2.0 - 5.0 / 3.0) / (5.0 / 3.0) * 100.0).abs() < 1e-12);
    }

    /// `bias:N` ≡ `ppo:1,N,0`, so a zero SMA base gives 0 the same way.
    #[test]
    fn bias_zero_base_gives_zero() {
        let r = run(vec![1.0, -1.0, 3.0], "bias:2");
        assert!(r[0].is_nan());
        assert_eq!(r[1], 0.0); // SMA2 = 0
        assert!((r[2] - 200.0).abs() < 1e-12); // (3 - 1) / 1 * 100
    }
}
