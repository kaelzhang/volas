//! Binding a batch kernel that publishes its own terminal continuation states.
use crate::{complete::BoundCommand, exec::{arg_f64, arg_usize}, operands::{Frame, Operands, Read}};
use volas_compute::{pass::{KernelPass, StateSink}, raw::{indicators as ind, kernels}};
use volas_core::missing::InputFact;

/// Run recursive batch kernels once, over exactly the recorded complete inputs.
pub(super) fn recursive_pass(df: Frame<'_>, cmd: &BoundCommand, marks: &[usize], capture: super::anchor_plan::AnchorPlan, periodic: bool) -> volas_core::Result<Option<super::states::WithAnchors>> {
    use volas_compute::missing::Input;
    let ops = Operands::new(df, cmd.series);
    ops.probe();
    super::initial_state::state_of(&ops, cmd)?;
    ops.check_failed()?;
    let reads: Vec<_> = ops.reads().collect();
    let inputs: Vec<_> = reads.iter().map(|(_, r)| Input::known(r.view(), r.has_nonfinite())).collect();
    let rows = df.complete_rows(&inputs)?;
    let mut views = (0..8).map(|_| None).collect::<Vec<_>>();
    for (slot, r) in &reads {
        views[*slot] = Some(Read::prepared(df.gather(&rows, r.view())?, Some(r.known_input_fact().and_then(InputFact::subrange).unwrap_or(InputFact::Finite))));
    }
    let complete = Operands::over(df, cmd.series, 0, views);
    if complete.len() < 2 { return Ok(None); }
    let seed = super::smoothing::codec(cmd.name, cmd.sub, cmd.args).map_or_else(
        || crate::lookback::warm_span(cmd.spec.lookback_of(cmd.args)) / 2,
        |codec| codec.layout().seed_rows,
    );
    let first = if periodic { marks.partition_point(|&end| rows.before(end) < seed) } else { 0 };
    let marks = &marks[first..];
    let plan = if periodic { capture } else {
        super::anchor_plan::AnchorPlan::for_command_rows(cmd, true, marks, Some(&rows))
    };
    let mut counts = df.alloc(marks.len(), "checkpoint marks")?;
    counts.extend(marks.iter().copied().map(|end| rows.before(end)));
    counts.sort_unstable(); counts.dedup();
    let Some(pass) = compute(&complete, cmd, &counts, plan.kernel_reserve(cmd))? else { return Ok(None); };
    let encoder = super::state::FrameEncoder::new(&ops, cmd, true, Some(&rows))?.with_kernel(&pass.after);
    let n = df.height();
    let last_missing = reads.iter().any(|(_, r)| volas_compute::missing::is_missing(r.view()[n - 1]));
    let mut points = super::state::FramedPoints::try_with_plan(marks.len(), plan.framed_reserve(), df.storage().copied())?;
    let mut kernels = pass.points.cursor();
    for &end in marks {
        let count = encoder.count_at(end);
        let kernel = if count == complete.len() { Some(pass.after.as_slice()) }
            else if count + 1 == complete.len() { Some(pass.before.as_slice()) }
            else { kernels.seek(count) };
        let Some(kernel) = kernel.or_else(|| encoder.unseeded_kernel(end)) else { return Ok(None); };
        points.capture(&encoder, end, kernel)?;
    }
    drop(pass.points);
    let before = if last_missing {
        drop(pass.before);
        encoder.try_capture(n - 1, &pass.after)?
    } else {
        encoder.try_capture_owned(n - 1, pass.before)?
    };
    let after = encoder.try_capture_owned(n, pass.after)?;
    let (Some(after), Some(before)) = (after, before) else { return Ok(None); };
    let points = points.finish()?;
    drop(complete);
    drop(ops);
    Ok(Some((volas_core::Column::f64(df.scatter(&rows, n, pass.values)?), Some(after), Some(before), points)))
}

// Keep pass framing and its input layout outside the numerical dispatch frame.
#[inline(never)]
pub(super) fn compute(
    ops: &Operands,
    cmd: &BoundCommand,
    marks: &[usize],
    planned_words: usize,
) -> volas_core::Result<Option<KernelPass>> {
    let p = |i| arg_usize(cmd.args, i);
    let close = || ops.f64(0, "close");
    let origin = ops.origin();
    if let Some(codec) = super::smoothing::codec(cmd.name, cmd.sub, cmd.args) {
        let prices = close()?;
        return KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
            codec.bound_pass(&prices, s)
        });
    }
    match (cmd.name, cmd.sub) {
        ("rocr100", _) => {
            let values = ind::rocr100(&close()?, p(0));
            // The continuation encoder frames the lagged inputs. There are no
            // arithmetic states to extract when the batch publishes a row.
            let mut points = volas_compute::pass::KernelPoints::try_with_workspace(marks.len(), 0, ops.frame().storage().copied())?;
            for &end in marks.iter().take_while(|&&end| end < values.len().saturating_sub(1)) {
                points.try_capture(end, 0, |_| {})?;
            }
            Ok(Some(KernelPass { values, after: Vec::new(), before: Vec::new(), points }))
        }
        ("cmo", _) if p(0) > 1 => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::cmo_pass_with(&x, p(0), ops.all_bounded(), s))
        }
        ("dema" | "tema" | "kama" | "t3" | "mama" | "rsi", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| match cmd.name {
                "dema" => ind::dema_pass(&x, p(0), s),
                "tema" => ind::tema_pass(&x, p(0), s),
                "kama" => ind::kama_pass(&x, p(0), origin, s),
                "t3" => ind::t3_admitted_pass(&x, p(0), arg_f64(cmd.args, 1), ops.all_bounded(), s),
                "mama" => ind::mama_pass(&x, arg_f64(cmd.args, 0), arg_f64(cmd.args, 1), cmd.sub.is_some(), s),
                _ => ind::rsi_pass_with(&x, p(0), ops.all_bounded(), s),
            })
        }
        ("crsi", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::crsi_pass_with(&x, p(0), p(1), p(2), ops.all_bounded(), s))
        }
        ("asi", _) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::asi_pass(&o, &h, &l, &c, arg_f64(cmd.args, 0), s))
        }
        ("sarext", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let arg = |i| arg_f64(cmd.args, i);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::sarext_pass_with(
                &h, &l, arg(0), arg(1), arg(2), arg(3), arg(4), arg(5), arg(6), arg(7), ops.all_bounded(), s,
            ))
        }
        ("stochrsi", _) => stochrsi(ops, cmd, marks),
        ("stoch_momentum", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::stoch_momentum_pass_with(&h, &l, &c, p(0), p(1), cmd.sub.map(|_| p(2)), ops.all_bounded(), s))
        }
        ("ma", _) if ind::generic_ma_type(p(0), p(1)) == 0 => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| kernels::sma_pass(&x, p(0), origin, s))
        }
        ("maxindex" | "minindex" | "minmaxindex", _) => {
            let x = close()?;
            if !ops.all_finite() { return Ok(None); }
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                if cmd.name == "maxindex" || cmd.sub == Some("max") {
                    ind::index_extrema_pass::<true, _>(&x, p(0), origin, true, s)
                } else {
                    ind::index_extrema_pass::<false, _>(&x, p(0), origin, true, s)
                }
            })
        }
        ("ma", _) | ("wma" | "trima" | "sum", _) => {
            let x = close()?;
            let kind = if cmd.name == "ma" { p(1) } else if cmd.name == "wma" { 2 } else { 5 };
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                if cmd.name == "sum" { ind::sum_pass(&x, p(0), origin, s) }
                else if kind == 2 { ind::wma_pass(&x, p(0), origin, s) }
                else { ind::trima_pass(&x, p(0), origin, s) }
            })
        }
        ("cci", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::cci_pass_with(&h, &l, &c, p(0), origin, ops.all_bounded(), s))
        }
        ("boll" | "accbands", None) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| kernels::sma_pass(&x, p(0), origin, s))
        }
        ("boll", Some(_)) | ("bbw", _) => {
            let x = close()?;
            let (line, times) = match cmd.sub {
                Some("upper") => (ind::BollLine::Upper, arg_f64(cmd.args, 1)),
                Some(_) => (ind::BollLine::Lower, arg_f64(cmd.args, 1)),
                None => (ind::BollLine::Width, 0.0),
            };
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::boll_band_pass(&x, p(0), times, line, origin, s))
        }
        ("bop", _) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                let mut from = 0;
                while from < c.len() {
                    let end = s.next_end(from + 1, c.len());
                    s.record(end - 1, c.len(), |_| {});
                    from = end;
                }
                ind::bop(&o, &h, &l, &c)
            })
        }
        ("vwma", _) => {
            let x = close()?;
            let v = ops.f64(1, "volume")?;
            let within_band = ops.known_input_fact() == Some(InputFact::WithinBand);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::vwma_pass_with(&x, &v, p(0), origin, within_band, s))
        }
        ("var" | "stddev", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| match cmd.name {
                "stddev" => ind::stddev_pass(&x, p(0), arg_f64(cmd.args, 1), origin, s),
                _ => ind::var_pass(&x, p(0), origin, s),
            })
        }
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => {
            let x = close()?;
            let line = crate::exec::cycle::linreg_line(cmd.name);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::linreg_pass_with(&x, p(0), line, origin, ops.all_bounded(), s))
        }
        ("mfi", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            let v = ops.f64(3, "volume")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::mfi_pass_with(&h, &l, &c, &v, p(0), origin, ops.known_input_fact(), s))
        }
        ("accbands", Some(band)) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let within_band = ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::accbands_band_pass(&h, &l, p(0), origin, band == "upper", within_band, s))
        }
        ("hv" | "hma" | "bbi" | "dpo" | "kst" | "coppock" | "cog", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| match cmd.name {
                "hv" => ind::hv_pass(&x, p(0), crate::exec::hv_annualization(cmd.args), origin, s),
                "hma" => ind::hma_pass(&x, p(0), origin, s),
                "bbi" => ind::bbi_pass(&x, p(0), p(1), p(2), p(3), origin, s),
                "dpo" => ind::dpo_pass(&x, p(0), origin, s),
                "kst" => ind::kst_pass_with(&x, origin, ops.clean(), s),
                "coppock" => ind::coppock_pass_with(&x, p(0), p(1), p(2), origin, ops.clean(), s),
                _ => ind::cog_pass(&x, p(0), origin, s),
            })
        }
        ("correl" | "beta" | "vr", _) => {
            let x = close()?;
            let y = if cmd.name == "vr" { ops.f64(1, "volume")? } else { ops.f64_required(1)? };
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| match cmd.name {
                "correl" => ind::correl_pass(&x, &y, p(0), origin, s),
                "beta" => ind::beta_pass(&x, &y, p(0), origin, s),
                _ => ind::vr_pass_with(&x, &y, p(0), origin, ops.all_finite(), s),
            })
        }
        ("imi", _) => {
            let o = ops.f64(0, "open")?;
            let c = ops.f64(1, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::imi_pass_with(&o, &c, p(0), origin, ops.known_input_fact().is_some_and(|fact| fact.is_bounded()), s))
        }
        ("emv", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let v = ops.f64(2, "volume")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::emv_pass_with(&h, &l, &v, p(0), origin, ops.input_fact_with_floor(), s))
        }
        ("cmf" | "ultosc", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            if cmd.name == "ultosc" {
                KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::ultosc_pass_with([&h, &l, &c], [p(0), p(1), p(2)], origin, ops.known_input_fact().is_some_and(|fact| fact.is_bounded()), s))
            } else {
                let v = ops.f64(3, "volume")?;
                KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::cmf_pass_with(&h, &l, &c, &v, p(0), origin, ops.clean(), s))
            }
        }
        ("relative_vigor" | "dkx" | "wvad", sub) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            if cmd.name == "wvad" {
                let v = ops.f64(4, "volume")?;
                KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ind::wvad_pass_with(&o, &h, &l, &c, &v, p(0), origin, ops.known_input_fact(), s))
            } else {
                KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| match (cmd.name, sub) {
                    ("relative_vigor", sub) => ind::relative_vigor_batch([&o, &h, &l, &c], p(0), origin, ops.input_band_hint(), sub == Some("signal"), s),
                    ("dkx", None) => ind::dkx_pass(&o, &h, &l, &c, origin, s),
                    _ => ind::dkx_ma_pass(&o, &h, &l, &c, p(0), origin, s),
                })
            }
        }
        ("apo" | "ppo" | "bias" | "dma" | "macdext", _) => averages(ops, cmd, marks, planned_words),
        ("mavp", _) => mavp(ops, cmd, marks),
        ("stoch" | "stochf", _) => stochastic(ops, cmd, marks),
        _ => Ok(None),
    }
}

/// A pass publishes both states only when both complete input tails exist.
/// Declining leaves short history to the continuation owner's warm-up capture.
fn tails(values: &[f64], reach: usize) -> Option<(&[f64], &[f64])> {
    let n = values.len();
    let before = n.checked_sub(1)?;
    Some((&values[n.checked_sub(reach)?..], &values[before.checked_sub(reach)?..before]))
}

fn append_tails(df: Frame<'_>, pass: &mut KernelPass, values: &[f64], reach: usize) -> volas_core::Result<Option<()>> {
    let Some((after, before)) = tails(values, reach) else { return Ok(None); };
    df.reserve(&mut pass.after, reach, "kernel snapshots")?;
    df.reserve(&mut pass.before, reach, "kernel snapshots")?;
    pass.after.extend_from_slice(after);
    pass.before.extend_from_slice(before);
    append_tail(&mut pass.points, values, reach)?;
    Ok(Some(()))
}

fn stage(ops: &Operands, stage: ind::MaStage, data: &[f64], marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let planned = marks.len().saturating_mul(stage.state_len());
    let mut requested = ops.frame().alloc(marks.len(), "checkpoint marks")?;
    requested.extend_from_slice(marks);
    let mut states = volas_compute::pass::States::try_with_workspace(requested, planned, ops.frame().storage().copied())?;
    let values = stage.pass(data, ops.origin(), &mut states);
    states.take_error()?;
    let (Some(values), Some(after), Some(before)) = (values, states.after, states.before) else { return Ok(None); };
    Ok(Some(KernelPass { values, after, before, points: states.points }))
}

fn averages(ops: &Operands, cmd: &BoundCommand, marks: &[usize], planned_words: usize) -> volas_core::Result<Option<KernelPass>> {
    let data = ops.f64(0, "close")?;
    if let Some(ppo) = super::window::recursive_ppo(cmd.name, cmd.args) {
        return KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| ppo.pass(&data, ops.origin(), ops.all_bounded(), s));
    }
    let Some(a) = super::window::averages(cmd.name, cmd.sub, cmd.args) else { return Ok(None); };
    let Some(mut fast) = stage(ops, a.fast, &data, marks)? else { return Ok(None); };
    let Some(slow) = stage(ops, a.slow, &data, marks)? else { return Ok(None); };
    if matches!(cmd.name, "ppo" | "bias") {
        let within_band = ops.input_fact_with_floor() == Some(InputFact::WithinBand);
        ind::finite_ppo_in_place(
            &data,
            &mut fast.values,
            &slow.values,
            a.fast,
            a.slow,
            ops.all_bounded(),
            within_band,
        );
        drop(slow.values);
    } else {
        if !ops.all_bounded()
            && (fast.values.iter().any(|x| x.is_infinite()) || slow.values.iter().any(|x| x.is_infinite()))
        {
            drop((fast, slow));
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        for (f, s) in fast.values.iter_mut().zip(slow.values) { *f -= s; }
    }
    merge_points(&mut fast.points, &slow.points, 0, 0)?;
    drop(slow.points);
    let df = ops.frame();
    df.reserve(&mut fast.after, slow.after.len(), "kernel terminal state")?;
    fast.after.extend(slow.after);
    df.reserve(&mut fast.before, slow.before.len(), "kernel terminal state")?;
    fast.before.extend(slow.before);
    if let Some(smooth) = a.smooth {
        if !ops.all_bounded() && fast.values.iter().any(|x| x.is_infinite()) {
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        let Some(mut signal) = stage(ops, smooth, &fast.values, marks)? else { return Ok(None); };
        if !ops.all_bounded() && cmd.sub == Some("histogram") && signal.values.iter().any(|x| x.is_infinite()) {
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage().copied(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        if append_tails(df, &mut signal, &fast.values, smooth.reach())?.is_none() { return Ok(None); }
        let extra = super::window::composite_smooth_extra(smooth);
        merge_points(&mut fast.points, &signal.points, 0, extra)?;
        fast.after.extend(signal.after);
        fast.after.extend(std::iter::repeat_n(0.0, extra));
        fast.before.extend(signal.before);
        fast.before.extend(std::iter::repeat_n(0.0, extra));
        if cmd.sub == Some("histogram") {
            for (f, s) in fast.values.iter_mut().zip(signal.values) { *f -= s; }
        } else { fast.values = signal.values; }
    }
    Ok(Some(fast))
}

fn mavp(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let data = ops.f64(0, "close")?;
    let periods = ops.f64_required(1)?;
    super::mavp::Mavp::new(cmd.args).with_storage(ops.frame().storage().copied()).pass(&data, &periods, ops.origin(), marks)
}

fn stochastic(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let h = ops.f64(0, "high")?;
    let l = ops.f64(1, "low")?;
    let c = ops.f64(2, "close")?;
    let raw = ind::stoch_fastk_with(&h, &l, &c, arg_usize(cmd.args, 0), ops.all_bounded());
    let (stages, count) = super::window::stoch_stages(cmd.name, cmd.sub, cmd.args);
    let Some(first) = ind::MaStage::new(stages[0].0, stages[0].1) else { return Ok(None); };
    let Some(mut result) = stage(ops, first, &raw, marks)? else { return Ok(None); };
    drop(raw);
    if count == 2 {
        let Some(smooth) = ind::MaStage::new(stages[1].0, stages[1].1) else { return Ok(None); };
        let Some(mut pass) = stage(ops, smooth, &result.values, marks)? else { return Ok(None); };
        if append_tails(ops.frame(), &mut pass, &result.values, smooth.reach())?.is_none() { return Ok(None); }
        merge_points(&mut result.points, &pass.points, 0, 0)?;
        result.after.extend(pass.after);
        result.before.extend(pass.before);
        result.values = pass.values;
    }
    Ok(Some(result))
}

fn stochrsi(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let x = ops.f64(0, "close")?;
    let p = |i| arg_usize(cmd.args, i);
    let Some(mut rsi) = KernelPass::try_run_in(marks, marks.len().saturating_mul(128), ops.frame().storage().copied(), |s| ind::rsi_pass_with(&x, p(0), ops.all_bounded(), s))? else { return Ok(None); };
    let c = p(1) - 1;
    // The RSI kernel can seed before the stochastic input ring is complete.
    let Some((after, before)) = tails(&rsi.values, c) else { return Ok(None); };
    // Release the rolling-extrema scratch before augmenting the snapshots with
    // the RSI ring, where each saved state may be almost as wide as the input.
    let raw = ind::stochrsi_from_rsi(&rsi.values, p(1));
    let df = ops.frame();
    df.reserve(&mut rsi.after, c, "kernel snapshots")?;
    df.reserve(&mut rsi.before, c, "kernel snapshots")?;
    rsi.after.extend_from_slice(after);
    rsi.before.extend_from_slice(before);
    append_tail(&mut rsi.points, &rsi.values, c)?;
    if cmd.sub == Some("d") {
        let Some(ma) = ind::MaStage::new(p(2), p(3)) else { return Ok(None); };
        let Some(mut pass) = stage(ops, ma, &raw, marks)? else { return Ok(None); };
        if append_tails(df, &mut pass, &raw, ma.reach())?.is_none() { return Ok(None); }
        merge_points(&mut rsi.points, &pass.points, 0, 0)?;
        rsi.after.extend(pass.after);
        rsi.before.extend(pass.before);
        rsi.values = pass.values;
    } else { rsi.values = raw; }
    Ok(Some(rsi))
}

/// Join component snapshots at their corresponding row counts.
fn merge_points(
    points: &mut volas_compute::pass::KernelPoints,
    part: &volas_compute::pass::KernelPoints,
    offset: usize,
    extra_zeros: usize,
) -> volas_core::Result<()> {
    let mut cursor = part.cursor();
    let mut planned_words = 0usize;
    for (end, state) in points.iter() {
        if let Some(words) = end.checked_sub(offset).and_then(|end| cursor.seek(end)) {
            planned_words = planned_words
                .saturating_add(state.len())
                .saturating_add(words.len())
                .saturating_add(extra_zeros);
        }
    }
    let mut cursor = part.cursor();
    points.try_transform(planned_words, |end, state, out| {
        let Some(words) = end.checked_sub(offset).and_then(|end| cursor.seek(end)) else { return false; };
        out.extend_from_slice(state);
        out.extend_from_slice(words);
        if extra_zeros > 0 {
            out.extend(std::iter::repeat_n(0.0, extra_zeros));
        }
        true
    })
}

fn append_tail(
    points: &mut volas_compute::pass::KernelPoints,
    values: &[f64],
    reach: usize,
) -> volas_core::Result<()> {
    let mut planned_words = 0usize;
    for (end, state) in points.iter() {
        if end >= reach {
            planned_words = planned_words.saturating_add(state.len()).saturating_add(reach);
        }
    }
    points.try_transform(planned_words, |end, state, out| {
        let Some(start) = end.checked_sub(reach) else { return false; };
        out.extend_from_slice(state);
        out.extend_from_slice(&values[start..end]);
        true
    })
}
#[cfg(test)]
mod tests;
