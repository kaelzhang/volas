//! Binding a batch kernel that publishes its own terminal continuation states.
use crate::{complete::BoundCommand, exec::{arg_f64, arg_usize}, operands::{Frame, Operands, Read}};
use volas_compute::{pass::{KernelPass, KernelPoints, StateSink}, raw::{indicators as ind, kernels}};
use volas_core::missing::InputFact;

mod average_pair;
use average_pair::{deferred_average_pair, frame_average_pair};
pub(super) use average_pair::apo_capture_plan;

/// Run recursive batch kernels once, over exactly the recorded complete inputs.
pub(super) fn recursive_pass(df: Frame<'_>, cmd: &BoundCommand, marks: &[usize], capture: super::anchor_plan::AnchorPlan, periodic: bool) -> volas_core::Result<Option<super::states::WithAnchors>> {
    use volas_compute::missing::Input;
    let ops = Operands::new(df, cmd.series);
    ops.probe();
    super::initial_state::state_of(&ops, cmd)?;
    ops.check_failed()?;
    let mut inputs: [Input<'_>; 8] = std::array::from_fn(|_| Input::known(&[], false));
    let mut input_count = 0;
    for (index, (_, read)) in ops.reads().enumerate() {
        inputs[index] = Input::known(read.view(), read.has_nonfinite());
        input_count += 1;
    }
    let mark_bytes = size_of_val(marks) as u128;
    let rows = ops.frame().with_resident(mark_bytes).complete_rows(&inputs[..input_count])?;
    let mut views: [Option<Read<'_>>; 8] = std::array::from_fn(|_| None);
    let operand_frame = ops.frame().with_resident(mark_bytes);
    let mut gathered = 0;
    for (slot, read) in ops.reads() {
        let values = operand_frame.with_resident(gathered).gather(&rows, read.view())?;
        if let std::borrow::Cow::Owned(values) = &values { gathered += values.capacity() as u128 * 8; }
        views[slot] = Some(Read::prepared(values, Some(read.known_input_fact().and_then(InputFact::subrange).unwrap_or(InputFact::Finite))));
    }
    let complete = Operands::over(operand_frame.with_resident(rows.allocated_bytes()), cmd.series, 0, views);
    if complete.len() < 2 { return Ok(None); }
    let seed = super::recurrence::codec(cmd.name, cmd.sub, cmd.args).map_or_else(
        || crate::lookback::warm_span(cmd.spec.lookback_of(cmd.args)) / 2,
        |codec| codec.seed_rows(),
    );
    let first = if periodic { marks.partition_point(|&end| rows.before(end) < seed) } else { 0 };
    let marks = &marks[first..];
    let plan = if periodic { capture } else {
        super::anchor_plan::AnchorPlan::for_command_rows(cmd, true, marks, Some(&rows))
    };
    let mut counts = complete.frame().alloc(marks.len(), "checkpoint marks", 0)?;
    counts.extend(marks.iter().copied().map(|end| rows.before(end)));
    counts.sort_unstable(); counts.dedup();
    let pair = deferred_average_pair(&complete, cmd, &counts)?
        .map(|pass| frame_average_pair(&ops, &rows, cmd, marks, plan, pass)).transpose()?.flatten();
    if let Some((values, after, before, points)) = pair {
        drop(complete);
        drop(ops);
        return Ok(Some((volas_core::Column::f64(df.scatter(&rows, df.height(), values)?), after, before, points)));
    }
    if cmd.name == "stochrsi" && cmd.sub == Some("k") && arg_usize(cmd.args, 1) > 8 {
        let Some((mut values, after, before, points)) =
            frame_stochrsi_k(&ops, &complete, &rows, cmd, marks, &counts, plan)?
        else { return Ok(None); };
        drop(complete);
        drop(ops);
        let live = size_of_val(marks) as u128 + counts.capacity() as u128 * 8
            + rows.allocated_bytes() + values.capacity() as u128 * 8
            + (after.capacity() as u128 + before.capacity() as u128) * 8
            + points.capacity() as u128 * size_of::<(usize, volas_core::StateWords)>() as u128
            + points.iter().map(|(_, state)| size_of_val(&**state) as u128
                + volas_core::StateWords::OWNED_HEADER_BYTES).sum::<u128>();
        let frame = df.with_resident(live);
        ind::stochrsi_k_in_place(&mut values, arg_usize(cmd.args, 1), frame.storage(), 0)?;
        let frame = df.with_resident(live - values.capacity() as u128 * 8);
        return Ok(Some((volas_core::Column::f64(frame.scatter(&rows, df.height(), values)?), Some(after), Some(before), points)));
    }
    let Some(pass) = compute(&complete, cmd, &counts, plan.kernel_reserve(cmd))? else { return Ok(None); };
    let encoder = super::state::FrameEncoder::new(&ops, cmd, true, Some(&rows))?.with_kernel(&pass.after);
    let n = df.height();
    let last_missing = ops.reads().any(|(_, r)| volas_compute::missing::is_missing(r.view()[n - 1]));
    let storage = complete.frame().with_resident(counts.capacity() as u128 * 8 + pass.allocated_bytes()).storage();
    let mut points = super::state::FramedPoints::try_with_layout(marks.len(), plan.framed_reserve(), plan.uniform_width, storage)?;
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
    let points = if plan.uniform_width.is_some() {
        points.finish_in(df.with_resident(mark_bytes + counts.capacity() as u128 * 8 + pass.values.capacity() as u128 * 8
            + (after.capacity() as u128 + before.capacity() as u128) * 8).storage())?
    } else {
        points.finish()?
    };
    drop(complete);
    drop(ops);
    Ok(Some((volas_core::Column::f64(df.scatter(&rows, n, pass.values)?), Some(after), Some(before), points)))
}

// Keep pass framing and its input layout outside the numerical dispatch frame.
fn run_window_kernel(
    ops: &Operands, cmd: &BoundCommand, marks: &[usize], planned_words: usize,
    run: impl FnOnce(&mut volas_compute::pass::States) -> Vec<f64>,
) -> volas_core::Result<Option<KernelPass>> {
    let workspace = ops.frame().storage();
    if let Some(width) = super::workset::uniform_kernel_words(cmd.name, cmd.sub, cmd.args) {
        KernelPass::try_run_uniform_in(marks, width, workspace, run)
    } else {
        KernelPass::try_run_in(marks, planned_words, workspace, run)
    }
}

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
    if let Some(codec) = super::recurrence::codec(cmd.name, cmd.sub, cmd.args) {
        use super::recurrence::Codec;
        let storage = ops.frame().with_resident(size_of_val(marks) as u128).storage();
        return match codec {
            Codec::Smoothing(codec) => {
                let prices = close()?;
                KernelPass::try_run_uniform_in(marks, codec.layout().snapshot_words, storage, |s| codec.bound_pass(&prices, s))
            }
            Codec::Volatility(codec) => {
                let bars = super::recurrence::bars(ops)?;
                let bounded = cmd.name == "atr" && ops.all_bounded();
                KernelPass::try_run_uniform_in(marks, codec.bound_words(), storage, |s| {
                    codec.pass(bars.each_ref().map(std::borrow::Cow::as_ref), bounded, s)
                })
            }
        };
    }
    match (cmd.name, cmd.sub) {
        ("rocr100", _) => {
            let values = ind::rocr100(&close()?, p(0));
            // The continuation encoder frames the lagged inputs. There are no
            // arithmetic states to extract when the batch publishes a row.
            let mut points = volas_compute::pass::KernelPoints::try_with_workspace(marks.len(), 0, ops.frame().storage())?;
            for &end in marks.iter().take_while(|&&end| end < values.len().saturating_sub(1)) {
                points.try_capture(end, 0, |_| {})?;
            }
            Ok(Some(KernelPass { values, after: Vec::new(), before: Vec::new(), points }))
        }
        ("cmo", _) if p(0) > 1 => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::cmo_pass_with(&x, p(0), ops.all_bounded(), s))
        }
        ("dema" | "tema" | "kama" | "t3" | "mama" | "rsi", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| match cmd.name {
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
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::crsi_pass_with(&x, p(0), p(1), p(2), ops.all_bounded(), s))
        }
        ("asi", _) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::asi_pass(&o, &h, &l, &c, arg_f64(cmd.args, 0), s))
        }
        ("sarext", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let arg = |i| arg_f64(cmd.args, i);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::sarext_pass_with(
                &h, &l, arg(0), arg(1), arg(2), arg(3), arg(4), arg(5), arg(6), arg(7), ops.all_bounded(), s,
            ))
        }
        ("stochrsi", _) => stochrsi(ops, cmd, marks),
        ("stoch_momentum", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::stoch_momentum_pass_with(&h, &l, &c, p(0), p(1), cmd.sub.map(|_| p(2)), ops.all_bounded(), s))
        }
        ("ma", _) if ind::generic_ma_type(p(0), p(1)) == 0 => {
            let x = close()?;
            run_window_kernel(ops, cmd, marks, planned_words, |s| kernels::sma_pass(&x, p(0), origin, s))
        }
        ("maxindex" | "minindex" | "minmaxindex", _) => {
            let x = close()?;
            if !ops.all_finite() { return Ok(None); }
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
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
            run_window_kernel(ops, cmd, marks, planned_words, |s| {
                if cmd.name == "sum" { ind::sum_pass(&x, p(0), origin, s) }
                else if kind == 2 && p(0) == 1 { kernels::sma_pass(&x, p(0), origin, s) }
                else if kind == 2 { ind::wma_pass(&x, p(0), origin, s) }
                else { ind::trima_pass(&x, p(0), origin, s) }
            })
        }
        ("cci", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            run_window_kernel(ops, cmd, marks, planned_words, |s| ind::cci_pass_with(&h, &l, &c, p(0), origin, ops.all_bounded(), s))
        }
        ("willr", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            let banded = ops.input_fact_with_floor() == Some(InputFact::WithinBand);
            run_window_kernel(ops, cmd, marks, planned_words, |s| {
                let mut from = 0;
                while from < c.len() {
                    let end = s.next_end(from + 1, c.len());
                    s.record(end - 1, c.len(), |_| {});
                    from = end;
                }
                ind::willr_with(&h, &l, &c, p(0), banded)
            })
        }
        ("boll" | "accbands", None) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| kernels::sma_pass(&x, p(0), origin, s))
        }
        ("boll", Some(_)) | ("bbw", _) => {
            let x = close()?;
            let (line, times) = match cmd.sub {
                Some("upper") => (ind::BollLine::Upper, arg_f64(cmd.args, 1)),
                Some(_) => (ind::BollLine::Lower, arg_f64(cmd.args, 1)),
                None => (ind::BollLine::Width, 0.0),
            };
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::boll_band_pass(&x, p(0), times, line, origin, s))
        }
        ("bop", _) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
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
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::vwma_pass_with(&x, &v, p(0), origin, within_band, s))
        }
        ("var" | "stddev", _) => {
            let x = close()?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| match cmd.name {
                "stddev" => ind::stddev_pass(&x, p(0), arg_f64(cmd.args, 1), origin, s),
                _ => ind::var_pass(&x, p(0), origin, s),
            })
        }
        ("linearreg" | "linearreg_slope" | "linearreg_intercept" | "linearreg_angle" | "tsf", _) => {
            let x = close()?;
            let line = crate::exec::cycle::linreg_line(cmd.name);
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::linreg_pass_with(&x, p(0), line, origin, ops.all_bounded(), s))
        }
        ("mfi", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            let v = ops.f64(3, "volume")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::mfi_pass_with(&h, &l, &c, &v, p(0), origin, ops.known_input_fact(), s))
        }
        ("accbands", Some(band)) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let within_band = ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand);
            run_window_kernel(ops, cmd, marks, planned_words, |s| ind::accbands_band_pass(&h, &l, p(0), origin, band == "upper", within_band, s))
        }
        ("hv" | "hma" | "bbi" | "dpo" | "kst" | "coppock" | "cog", _) => {
            let x = close()?;
            run_window_kernel(ops, cmd, marks, planned_words, |s| match cmd.name {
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
            run_window_kernel(ops, cmd, marks, planned_words, |s| match cmd.name {
                "correl" => ind::correl_pass(&x, &y, p(0), origin, s),
                "beta" => ind::beta_pass(&x, &y, p(0), origin, s),
                _ => ind::vr_pass_with(&x, &y, p(0), origin, ops.all_finite(), s),
            })
        }
        ("imi", _) => {
            let o = ops.f64(0, "open")?;
            let c = ops.f64(1, "close")?;
            KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ind::imi_pass_with(&o, &c, p(0), origin, ops.known_input_fact().is_some_and(|fact| fact.is_bounded()), s))
        }
        ("emv", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let v = ops.f64(2, "volume")?;
            run_window_kernel(ops, cmd, marks, planned_words, |s| ind::emv_pass_with(&h, &l, &v, p(0), origin, ops.input_fact_with_floor(), s))
        }
        ("cmf" | "ultosc", _) => {
            let h = ops.f64(0, "high")?;
            let l = ops.f64(1, "low")?;
            let c = ops.f64(2, "close")?;
            if cmd.name == "ultosc" {
                run_window_kernel(ops, cmd, marks, planned_words, |s| ind::ultosc_pass_with([&h, &l, &c], [p(0), p(1), p(2)], origin, ops.known_input_fact().is_some_and(|fact| fact.is_bounded()), s))
            } else {
                let v = ops.f64(3, "volume")?;
                run_window_kernel(ops, cmd, marks, planned_words, |s| ind::cmf_pass(&h, &l, &c, &v, p(0), origin, s))
            }
        }
        ("relative_vigor" | "dkx" | "wvad", sub) => {
            let o = ops.f64(0, "open")?;
            let h = ops.f64(1, "high")?;
            let l = ops.f64(2, "low")?;
            let c = ops.f64(3, "close")?;
            if cmd.name == "wvad" {
                let v = ops.f64(4, "volume")?;
                run_window_kernel(ops, cmd, marks, planned_words, |s| ind::wvad_pass_with(&o, &h, &l, &c, &v, p(0), origin, ops.known_input_fact(), s))
            } else {
                run_window_kernel(ops, cmd, marks, planned_words, |s| match (cmd.name, sub) {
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

fn extend_terminal(
    df: Frame<'_>, pass: &mut KernelPass, after: &[f64], before: &[f64], zeros: usize,
) -> volas_core::Result<()> {
    reserve_terminal(df, pass, after.len() + zeros, before.len() + zeros)?;
    pass.after.extend_from_slice(after);
    pass.before.extend_from_slice(before);
    pass.after.extend(std::iter::repeat_n(0.0, zeros));
    pass.before.extend(std::iter::repeat_n(0.0, zeros));
    Ok(())
}

fn reserve_terminal(df: Frame<'_>, pass: &mut KernelPass, after: usize, before: usize) -> volas_core::Result<()> {
    let live = pass.points.allocated_bytes() + pass.values.capacity() as u128 * 8;
    df.reserve(&mut pass.after, after, "kernel terminal state", live + pass.before.capacity() as u128 * 8)?;
    df.reserve(&mut pass.before, before, "kernel terminal state", live + pass.after.capacity() as u128 * 8)?;
    Ok(())
}

fn append_tails(df: Frame<'_>, pass: &mut KernelPass, values: &[f64], reach: usize) -> volas_core::Result<Option<()>> {
    let Some((after, before)) = tails(values, reach) else { return Ok(None); };
    reserve_terminal(df, pass, reach, reach)?;
    let live = pass.allocated_bytes() - pass.points.allocated_bytes();
    append_tail(df.with_resident(live), &mut pass.points, values, reach)?;
    pass.after.extend_from_slice(after);
    pass.before.extend_from_slice(before);
    Ok(Some(()))
}

fn stage(df: Frame<'_>, origin: usize, stage: ind::MaStage, data: &[f64], marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let planned = marks.len().saturating_mul(stage.state_len());
    let mut requested = df.alloc(marks.len(), "checkpoint marks", 0)?;
    requested.extend_from_slice(marks);
    let mut states = volas_compute::pass::States::try_with_workspace(requested, planned, df.storage())?;
    let values = stage.pass(data, origin, &mut states);
    states.take_error()?;
    let (Some(values), Some(after), Some(before)) = (values, states.after, states.before) else { return Ok(None); };
    Ok(Some(KernelPass { values, after, before, points: states.points }))
}

fn averages(ops: &Operands, cmd: &BoundCommand, marks: &[usize], planned_words: usize) -> volas_core::Result<Option<KernelPass>> {
    let data = ops.f64(0, "close")?;
    if let Some(ppo) = super::window::recursive_ppo(cmd.name, cmd.args) {
        return KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| ppo.pass(&data, ops.origin(), ops.all_bounded(), s));
    }
    if super::window::has_finite_difference(cmd.name, cmd.sub, cmd.args) {
        return KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
            super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
        });
    }
    let Some(a) = super::window::averages(cmd.name, cmd.sub, cmd.args) else { return Ok(None); };
    let df = ops.frame().with_resident(size_of_val(marks) as u128);
    let origin = ops.origin();
    let Some(mut fast) = stage(df, origin, a.fast, &data, marks)? else { return Ok(None); };
    let Some(slow) = stage(df.with_resident(fast.allocated_bytes()), origin, a.slow, &data, marks)? else { return Ok(None); };
    if matches!(cmd.name, "ppo" | "bias") {
        let within_band = ops.input_fact_with_floor() == Some(InputFact::WithinBand);
        ind::finite_ppo_in_place(&data, &mut fast.values, &slow.values, a.fast, a.slow, ops.all_bounded(), within_band)?;
        drop(slow.values);
    } else {
        if !ops.all_bounded()
            && (fast.values.iter().any(|x| x.is_infinite()) || slow.values.iter().any(|x| x.is_infinite()))
        {
            drop((fast, slow));
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        for (f, s) in fast.values.iter_mut().zip(slow.values) { *f -= s; }
    }
    let slow_bytes = slow.points.allocated_bytes()
        + (slow.after.capacity() as u128 + slow.before.capacity() as u128) * 8;
    let live = fast.allocated_bytes() - fast.points.allocated_bytes() + slow_bytes;
    merge_points(df.with_resident(live), &mut fast.points, &slow.points, 0, 0)?;
    drop(slow.points);
    let live = (slow.after.capacity() as u128 + slow.before.capacity() as u128) * 8;
    extend_terminal(df.with_resident(live), &mut fast, &slow.after, &slow.before, 0)?;
    drop((slow.after, slow.before));
    if let Some(smooth) = a.smooth {
        if !ops.all_bounded() && fast.values.iter().any(|x| x.is_infinite()) {
            drop(fast);
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        let prior = df.with_resident(fast.allocated_bytes());
        let Some(mut signal) = stage(prior, origin, smooth, &fast.values, marks)? else { return Ok(None); };
        if !ops.all_bounded() && cmd.sub == Some("histogram") && signal.values.iter().any(|x| x.is_infinite()) {
            drop((fast, signal));
            return KernelPass::try_run_in(marks, planned_words, ops.frame().storage(), |s| {
                super::window::composite_causal_pass(ops, data.len(), cmd.name, cmd.sub, cmd.args, s)
            });
        }
        if append_tails(prior, &mut signal, &fast.values, smooth.reach())?.is_none() { return Ok(None); }
        let extra = super::window::composite_smooth_extra(smooth);
        merge_stages(df, &mut fast, &signal, extra)?;
        if cmd.sub == Some("histogram") {
            for (f, s) in fast.values.iter_mut().zip(signal.values) { *f -= s; }
        } else { fast.values = signal.values; }
    }
    Ok(Some(fast))
}

fn mavp(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let data = ops.f64(0, "close")?;
    let periods = ops.f64_required(1)?;
    super::mavp::Mavp::new(cmd.args).with_storage(ops.frame().storage()).pass(&data, &periods, ops.origin(), marks)
}

fn stochastic(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let h = ops.f64(0, "high")?;
    let l = ops.f64(1, "low")?;
    let c = ops.f64(2, "close")?;
    let period = arg_usize(cmd.args, 0);
    let bounded = ops.all_bounded();
    let raw = match ops.frame().storage() {
        Some(workspace) => ind::try_stoch_fastk_with(&h, &l, &c, period, bounded, workspace, size_of_val(marks) as u128)?,
        None => ind::stoch_fastk_with(&h, &l, &c, period, bounded),
    };
    let (stages, count) = super::window::stoch_stages(cmd.name, cmd.sub, cmd.args);
    let Some(first) = ind::MaStage::new(stages[0].0, stages[0].1) else { return Ok(None); };
    let df = ops.frame().with_resident(size_of_val(marks) as u128);
    let first_frame = df.with_resident(raw.capacity() as u128 * 8);
    let Some(mut result) = stage(first_frame, ops.origin(), first, &raw, marks)? else { return Ok(None); };
    drop(raw);
    if count == 2 {
        let Some(smooth) = ind::MaStage::new(stages[1].0, stages[1].1) else { return Ok(None); };
        let prior = df.with_resident(result.allocated_bytes());
        let Some(mut pass) = stage(prior, ops.origin(), smooth, &result.values, marks)? else { return Ok(None); };
        if append_tails(prior, &mut pass, &result.values, smooth.reach())?.is_none() { return Ok(None); }
        merge_stages(df, &mut result, &pass, 0)?;
        result.values = pass.values;
    }
    Ok(Some(result))
}

/// Wide K writes the RSI tails into the final frames, then reuses the RSI values.
pub(super) fn stochrsi_k_capture_plan(
    cmd: &BoundCommand, rows: usize, period: usize, marks: usize,
) -> Option<super::anchor_plan::AnchorPlan> {
    use super::anchor_plan::{AnchorPlan, checkpoint_storage, mark_bytes, seeded_width};
    let (rsi, suffix) = ind::stochrsi_capture_layout(rows, period, marks);
    let reach = period.saturating_sub(1);
    let kernel = rsi.kernel_words.saturating_add(reach);
    let width = seeded_width(cmd, kernel)?;
    let (open, seal) = checkpoint_storage(marks, width);
    let word = size_of::<f64>() as u128;
    let values = (rows as u128).saturating_mul(word);
    let endpoints = (width as u128).saturating_mul(word).saturating_mul(2);
    let peak = if period > 8 {
        let framing = rsi.retained_bytes.saturating_add(open).saturating_add(endpoints);
        let rolling = values.saturating_add(seal).saturating_add(endpoints).saturating_add(suffix);
        rsi.peak_bytes.max(framing).max(rolling)
    } else {
        let ring = (reach as u128).saturating_mul(word);
        let rsi_terminal = (rsi.kernel_words as u128).saturating_mul(word);
        let (arena, transform_peak) = KernelPoints::reserved_capture_bytes(marks, kernel);
        let rolling = rsi.retained_bytes.saturating_add(values);
        let terminal_growth = rolling.saturating_add(ring.saturating_mul(2)).saturating_add(rsi_terminal);
        let transform = rolling.saturating_add(ring.saturating_mul(2)).saturating_add(transform_peak);
        let retained = values.saturating_add(arena).saturating_add((kernel as u128).saturating_mul(word).saturating_mul(2));
        let endpoint_growth = values.saturating_add(open).saturating_add(endpoints)
            .saturating_add((kernel as u128).saturating_mul(word));
        rsi.peak_bytes.max(rolling.saturating_add(suffix)).max(terminal_growth).max(transform)
            .max(retained.saturating_add(open)).max(endpoint_growth)
            .max(values.saturating_add(seal).saturating_add(endpoints))
    };
    Some(AnchorPlan::uniform(marks, kernel, width, peak.saturating_add(mark_bytes(marks).saturating_mul(2))))
}

fn capture_rsi(ops: &Operands, period: usize, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let x = ops.f64(0, "close")?;
    let rsi_words = ind::stochrsi_state_len(1, false, 0, 0).expect("RSI state width");
    KernelPass::try_run_uniform_in(marks, rsi_words, ops.frame().storage(),
        |s| ind::rsi_pass_with(&x, period, ops.all_bounded(), s))
}

type FramedStochRsi = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<(usize, volas_core::StateWords)>);

fn frame_stochrsi_k(
    ops: &Operands, complete: &Operands, rows: &volas_compute::missing::CompleteRows,
    cmd: &BoundCommand, marks: &[usize], counts: &[usize], plan: super::anchor_plan::AnchorPlan,
) -> volas_core::Result<Option<FramedStochRsi>> {
    use super::state::{FrameEncoder, FramedPoints};
    use volas_core::dataframe::StateWordWriter;

    let reach = arg_usize(cmd.args, 1) - 1;
    let Some(rsi) = capture_rsi(complete, arg_usize(cmd.args, 0), counts)? else { return Ok(None); };
    if tails(&rsi.values, reach).is_none() { return Ok(None); }
    let encoder = FrameEncoder::new(ops, cmd, true, Some(rows))?.with_kernel_width(rsi.after.len() + reach);
    let overhead = size_of_val(marks) as u128 + size_of_val(counts) as u128 + rows.allocated_bytes();
    let live = overhead + rsi.allocated_bytes();
    let mut points = FramedPoints::try_with_layout(marks.len(), plan.framed_reserve(), plan.uniform_width,
        ops.frame().with_resident(live).storage())?;
    let last = ops.len();
    let end_count = rsi.values.len();
    let ring_at = |end: usize| {
        let count = encoder.count_at(end);
        count.checked_sub(reach).map(|start| &rsi.values[start..count])
    };
    let write = |words: &mut StateWordWriter<'_>, kernel: &[f64], ring: &[f64]| {
        words.extend_from_slice(kernel)?;
        words.extend_from_slice(ring)
    };
    let mut cursor = rsi.points.cursor();
    for &end in marks {
        let count = encoder.count_at(end);
        let kernel = if count == end_count { Some(rsi.after.as_slice()) }
            else if count + 1 == end_count { Some(rsi.before.as_slice()) }
            else { cursor.seek(count) };
        if let Some((kernel, ring)) = kernel.zip(ring_at(end)) {
            points.capture_with(&encoder, end, kernel.len() + reach, |words| write(words, kernel, ring))?;
        } else if let Some(kernel) = encoder.unseeded_kernel(end) {
            points.capture(&encoder, end, kernel)?;
        } else {
            return Ok(None);
        }
    }
    let live = live + points.allocated_bytes();
    let capture = |end, resident, kernel: &[f64]| {
        let ring = ring_at(end).expect("validated RSI tails");
        encoder.try_capture_with(end, kernel.len() + reach, resident, |words| write(words, kernel, ring))
    };
    let before_kernel = if encoder.count_at(last - 1) == end_count { &rsi.after } else { &rsi.before };
    let Some(before) = capture(last - 1, live, before_kernel)? else { return Ok(None); };
    let Some(after) = capture(last, live + before.capacity() as u128 * 8, &rsi.after)? else { return Ok(None); };
    drop(rsi.points);
    drop(rsi.before);
    drop(rsi.after);
    let resident = overhead + (rsi.values.capacity() as u128 + before.capacity() as u128 + after.capacity() as u128) * 8;
    let points = points.finish_in(ops.frame().with_resident(resident).storage())?;
    Ok(Some((rsi.values, after, before, points)))
}

fn stochrsi(ops: &Operands, cmd: &BoundCommand, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
    let p = |i| arg_usize(cmd.args, i);
    let Some(mut rsi) = capture_rsi(ops, p(0), marks)? else { return Ok(None); };
    let c = p(1) - 1;
    // The RSI kernel can seed before the stochastic input ring is complete.
    if tails(&rsi.values, c).is_none() { return Ok(None); }
    // Release the rolling-extrema scratch before augmenting the snapshots with
    // the RSI ring, where each saved state may be almost as wide as the input.
    let live = rsi.allocated_bytes() + size_of_val(marks) as u128;
    let raw = match ops.frame().storage() {
        Some(workspace) => ind::try_stochrsi_from_rsi(&rsi.values, p(1), workspace, live)?,
        None => ind::stochrsi_from_rsi(&rsi.values, p(1)),
    };
    let df = ops.frame().with_resident(size_of_val(marks) as u128);
    let raw_frame = df.with_resident(raw.capacity() as u128 * 8);
    reserve_terminal(raw_frame, &mut rsi, c, c)?;
    let (after, before) = tails(&rsi.values, c).expect("validated RSI tails");
    rsi.after.extend_from_slice(after);
    rsi.before.extend_from_slice(before);
    let live = rsi.allocated_bytes() - rsi.points.allocated_bytes();
    append_tail(raw_frame.with_resident(live), &mut rsi.points, &rsi.values, c)?;
    if cmd.sub == Some("d") {
        let Some(ma) = ind::MaStage::new(p(2), p(3)) else { return Ok(None); };
        let prior = raw_frame.with_resident(rsi.allocated_bytes());
        let Some(mut pass) = stage(prior, ops.origin(), ma, &raw, marks)? else { return Ok(None); };
        if append_tails(prior, &mut pass, &raw, ma.reach())?.is_none() { return Ok(None); }
        drop(raw);
        merge_stages(df, &mut rsi, &pass, 0)?;
        rsi.values = pass.values;
    } else { rsi.values = raw; }
    Ok(Some(rsi))
}

fn merge_stages(df: Frame<'_>, first: &mut KernelPass, next: &KernelPass, extra: usize) -> volas_core::Result<()> {
    let frame = df.with_resident(next.allocated_bytes());
    let live = first.allocated_bytes() - first.points.allocated_bytes();
    merge_points(frame.with_resident(live), &mut first.points, &next.points, 0, extra)?;
    extend_terminal(frame, first, &next.after, &next.before, extra)
}

/// Join component snapshots at their corresponding row counts.
fn merge_points(
    frame: Frame<'_>,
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
    points.try_transform_in(frame.storage(), planned_words, |end, state, out| {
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
    frame: Frame<'_>,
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
    points.try_transform_in(frame.storage(), planned_words, |end, state, out| {
        let Some(start) = end.checked_sub(reach) else { return false; };
        out.extend_from_slice(state);
        out.extend_from_slice(&values[start..end]);
        true
    })
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod workspace_tests {
    use super::*;
    use volas_core::{Column, DataFrame, VolasError};

    #[test]
    fn stochrsi_refuses_its_raw_k_buffer_after_the_rsi_pass_fits() {
        let close = vec![10.0; 64];
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
        let node = crate::parse("stochrsi.k:2,3,3,0").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let storage = super::super::plan::test_workspace(112 * size_of::<f64>());
        let ops = Operands::new(crate::operands::Frame::from(&df).with_storage(Some(&storage)), cmd.series);
        assert!(matches!(stochrsi(&ops, &cmd, &[]), Err(VolasError::Memory(_))));
    }
}

#[cfg(test)]
mod reservation_tests {
    use super::*;
    use super::super::plan::test_workspace;
    use volas_core::{Column, DataFrame, VolasError};

    fn frame() -> DataFrame {
        let col = || Column::f64((1..=64).map(f64::from).collect());
        DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![col(), col(), col()], None).unwrap()
    }

    fn unchanged(df: &DataFrame) {
        assert!(df.column("close").unwrap().as_f64().unwrap().iter().copied().eq((1..=64).map(f64::from)));
    }

    fn command_refuses(text: &str, bytes: usize) {
        let df = frame();
        let node = crate::parse(text).unwrap();
        let workspace = test_workspace(bytes);
        let frame = Frame::from(&df).with_storage(Some(&workspace));
        assert!(matches!(crate::exec::evaluate_node(frame, node.node()), Err(VolasError::Memory(_))), "{text}");
        unchanged(&df);
    }

    #[test]
    fn workspace_refuses_crsi_streak() { command_refuses("crsi:3,2,5", 64 * 8 - 1); }

    #[test]
    fn workspace_refuses_crsi_ratios() { command_refuses("crsi:3,2,5", 2 * 64 * 8 - 1); }

    #[test]
    fn workspace_refuses_crsi_rank() { command_refuses("crsi:3,2,5", 3 * 64 * 8 - 1); }

    #[test]
    fn workspace_refuses_stoch_default_d_output() { command_refuses("stoch.d", 64 * 8 - 1); }

    #[test]
    fn workspace_refuses_stochf_default_d_output() { command_refuses("stochf.d", 64 * 8 - 1); }

    fn composite_refuses(expression: &str, bytes: usize) {
        let df = frame();
        let node = crate::parse(expression).unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let workspace = test_workspace(bytes);
        let frame = Frame::from(&df).with_storage(Some(&workspace));
        let ops = Operands::new(frame, cmd.series);
        let mut sink = volas_compute::pass::States::try_with_workspace(Vec::new(), 0, frame.storage()).unwrap();
        super::super::window::composite_causal_pass(&ops, df.height(), cmd.name, cmd.sub, cmd.args, &mut sink);
        assert!(matches!(sink.take_error(), Err(VolasError::Memory(_))));
        unchanged(&df);
    }

    fn composite_leg_bytes() -> usize {
        (ind::MaStage::new(2, 0).unwrap().state_len() + ind::MaStage::new(3, 0).unwrap().state_len()) * 16
    }

    #[test]
    fn workspace_refuses_composite_fallback_line() {
        composite_refuses("macdext.histogram:2,0,3,0,3,0", composite_leg_bytes() + 64 * 8 - 1);
    }

    #[test]
    fn workspace_refuses_composite_fallback_wide_words() {
        composite_refuses("macdext.histogram:2,0,3,0,3,0", composite_leg_bytes() + 2 * 64 * 8 - 1);
    }

    #[test]
    fn workspace_refuses_composite_fallback_histogram_lines() {
        composite_refuses("macdext.histogram:2,0,3,0,3,0",
            composite_leg_bytes() + 64 * (2 * 8 + size_of::<volas_numeric::wide::Wide>()) - 1);
    }

    #[test]
    fn workspace_refuses_composite_fallback_recovery() {
        let mean = ind::MaStage::new(3, 0).unwrap();
        let scratch = ind::FiniteMeanRecovery::storage_bytes(mean).unwrap() as usize;
        // Recursive legs still use the finite-smoother recovery. Two finite
        // legs now use a fused projection and never allocate these buffers.
        let legs = (ind::MaStage::ema(2).state_len() + ind::MaStage::ema(3).state_len()) * 16;
        composite_refuses("macdext.histogram:2,1,3,1,3,0",
            legs + 64 * (3 * 8 + size_of::<volas_numeric::wide::Wide>()) + scratch - 1);
    }

    #[test]
    fn workspace_refuses_crsi_terminal_streak() {
        let df = frame();
        let node = crate::parse("crsi:3,2,5").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let workspace = test_workspace(64 * 8 - 1);
        let frame = Frame::from(&df).with_storage(Some(&workspace));
        let ops = Operands::new(frame, cmd.series);
        assert!(matches!(super::super::initial_state::state_of(&ops, &cmd), Err(VolasError::Memory(_))));
        unchanged(&df);
    }

    #[test]
    fn workspace_refuses_crsi_resume_state_before_appending_values() {
        let close: Vec<_> = (1..=32).map(f64::from).collect();
        let state = ind::crsi_final_state(&close[..30], 3, 2, 5).unwrap();
        let mut output = vec![-0.0];
        let cap = test_workspace(size_of_val(state.as_slice()) + size_of::<f64>());
        let result = ind::try_crsi_resume(&close, 3, 2, 5, 30, &state, &mut output, Some(cap), 0);
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].to_bits(), (-0.0_f64).to_bits());
    }

    fn batch_refuses(text: &str, bytes: usize) {
        let df = frame();
        let node = crate::parse(text).unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = super::super::bound(cmd);
        let workspace = test_workspace(bytes);
        let frame = Frame::from(&df).with_storage(Some(&workspace));
        let result = compute(&Operands::new(frame, cmd.series), &cmd, &[], 0);
        assert!(matches!(result, Err(VolasError::Memory(_))), "{text}");
        unchanged(&df);
    }

    #[test]
    fn efi_value_pass_refuses_force_scratch_with_the_output_live() {
        let close = [2.0, 3.0, 5.0, 8.0];
        let volume = [4.0; 4];
        let workspace = test_workspace(size_of_val(&close) + size_of_val(&volume) - 1);
        let result = volas_compute::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(ind::efi_pass(&close, &volume, 2, sink))
        });
        assert!(matches!(result, Err(VolasError::Memory(_))));
    }

    #[test]
    fn workspace_refuses_a_tail_copy_with_both_stages_live() {
        let df = frame();
        let values = [1.0, 2.0, 3.0, 4.0];
        let mut pass = KernelPass {
            values: vec![f64::NAN, -0.0],
            after: vec![1.0],
            before: vec![2.0],
            points: volas_compute::pass::KernelPoints::default(),
        };
        // The first terminal extension fits. The second must count the enlarged first buffer.
        let bytes = size_of_val(&values) + pass.allocated_bytes() as usize + 2 * size_of::<f64>();
        let workspace = test_workspace(bytes);
        let frame = Frame::from(&df).with_storage(Some(&workspace))
            .with_resident(size_of_val(&values) as u128);
        assert!(matches!(append_tails(frame, &mut pass, &values, 2), Err(VolasError::Memory(_))));
        assert_eq!(pass.after, [1.0]);
        assert_eq!(pass.before, [2.0]);
        assert_eq!(pass.values[0].to_bits(), f64::NAN.to_bits());
        assert_eq!(pass.values[1].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn workspace_refuses_stochastic_d_with_the_first_smoothed_pass_live() {
        let width = ind::MaStage::new(3, 0).unwrap().state_len();
        batch_refuses("stoch.d:1,3,0,3,0", (2 * 64 + 2 * width) * 8);
    }

    #[test]
    fn workspace_refuses_macdext_next_stage_with_previous_stage_live() {
        batch_refuses("macdext.signal:2,0,3,0,3,0", 2 * 64 * 8 - 1);
    }

    #[test]
    fn workspace_refuses_stochastic_smoothing_with_fast_k_live() {
        batch_refuses("stoch.d:1,3,0,3,0", 2 * 64 * 8 + 16);
    }
}
