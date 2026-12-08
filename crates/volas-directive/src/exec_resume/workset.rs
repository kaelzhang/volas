//! Directive workspace classification for shared compute kernels.

use crate::operands::{Frame, SLOTS};
use crate::types::{Bound, Command, Node};
use volas_compute::missing::{CompleteRows, Input};
use volas_compute::raw::{KernelWorkset, indicators as ind};
use crate::types::ArgValue;

pub(super) fn kernel_workset(name: &str, sub: Option<&str>, args: &[ArgValue], rows: usize, capture: bool) -> Option<KernelWorkset> {
    let period = |i: usize| args[i].as_usize();
    Some(match (name, sub) {
        ("hma", _) => ind::hma_workset(rows, period(0), capture),
        ("dkx", sub) => ind::dkx_workset(rows, (sub == Some("ma")).then(|| period(0)), capture),
        ("cmf", _) => ind::cmf_workset(rows),
        ("efi", _) => KernelWorkset { retained_bytes: rows as u128 * 8, peak_bytes: rows as u128 * 16 },
        ("ultosc", _) => ind::ultosc_workset(rows, [period(0), period(1), period(2)]),
        ("hv", _) => ind::hv_workset(rows),
        ("cci", _) => ind::cci_workset(rows, period(0)),
        ("accbands", Some("upper" | "lower")) => ind::accbands_workset(rows),
        ("emv", _) => ind::emv_workset(rows),
        ("kst" | "vr" | "bbi" | "coppock" | "relative_vigor", _) => KernelWorkset::values(rows),
        _ => return None,
    })
}

/// Width of snapshots emitted directly by a single pass.
pub(super) fn uniform_kernel_words(name: &str, sub: Option<&str>, args: &[ArgValue]) -> Option<usize> {
    Some(match (name, sub) {
        ("hma", _) => ind::hma_state_len(args[0].as_usize()),
        ("dkx", sub) => ind::dkx_state_len((sub == Some("ma")).then(|| args[0].as_usize())),
        ("ultosc", _) => ind::ULTOSC_STATE_WORDS,
        ("hv", _) => ind::HV_STATE_WORDS,
        ("cci", _) => ind::CCI_STATE_WORDS,
        ("accbands", Some("upper" | "lower")) => ind::ACCBANDS_STATE_WORDS,
        ("emv", _) => ind::EMV_STATE_WORDS,
        ("kst", _) => ind::KST_STATE_WORDS,
        ("vr", _) => ind::VR_STATE_WORDS,
        ("bbi", _) => ind::BBI_STATE_WORDS,
        ("coppock", _) => ind::COPPOCK_STATE_WORDS,
        ("relative_vigor", sub) => ind::rvi_state_len(sub == Some("signal")),
        _ => return None,
    })
}

fn direct_column<'a>(
    frame: Frame<'a>, operand: Option<&crate::types::BoundNode>, default: &str,
) -> Option<(&'a volas_core::Column, usize)> {
    match operand {
        Some(Node::Data(name)) => Some((frame.data().column(name).ok()?, 0)),
        Some(Node::Name(name)) => Some((frame.data().column(name).ok()?, 0)),
        Some(Node::Command(child)) if let Some(slot) = child.args.slot => frame.try_slot(slot),
        None => Some((frame.data().column(default).ok()?, 0)),
        _ => None,
    }
}

pub(super) fn warm_replay_rows(
    df: Option<Frame<'_>>, cmd: &Command<Bound>, rows: usize, warm: usize, seed: usize,
) -> usize {
    let Some(df) = df.filter(|frame| frame.height() == rows && rows > warm) else {
        return rows.min(warm);
    };
    let mut inputs = [&[][..]; SLOTS];
    let mut count = 0;
    for (slot, default) in cmd.args.spec.series.iter().enumerate() {
        let operand = crate::exec::operand(&cmd.series, slot);
        let Some((column, offset)) = direct_column(df, operand, default) else { return rows; };
        if column.has_nonfinite() {
            let Some(values) = column.as_f64().and_then(|values| values.get(offset..offset.checked_add(warm)?)) else { return rows; };
            inputs[count] = values;
            count += 1;
        }
    }
    if count == 0 {
        return warm;
    }
    let complete = (0..warm).filter(|&row| inputs[..count].iter().all(|values| values[row].is_finite())).take(seed).count();
    // A head which cannot seed the kernel can leave all later rows to an
    // unseeded continuation, even when the complete suffix is contiguous.
    if complete < seed { rows } else { warm }
}

pub(super) fn gather_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>, rows: usize) -> u128 {
    let series = cmd.args.spec.series;
    let count = series.len();
    let bytes_per_kept_row = count as u128 * size_of::<f64>() as u128 + size_of::<usize>() as u128;
    let upper = rows as u128 * bytes_per_kept_row;
    let Some(frame) = df.filter(|frame| rows == frame.height()) else { return upper; };
    let mut inputs = [Input::known(&[], false); SLOTS];
    let mut dirty = 0;
    for (slot, default) in series.iter().enumerate() {
        let operand = crate::exec::operand(&cmd.series, slot);
        if matches!(operand, Some(Node::Scalar(number)) if match number {
            crate::types::Number::Int(_) => true,
            crate::types::Number::Float(value) => value.is_finite(),
        }) {
            continue;
        }
        let Some((column, offset)) = direct_column(frame, operand, default) else { return upper; };
        if !column.has_nonfinite() {
            continue;
        }
        let Some(source) = column.as_f64().and_then(|source| source.get(offset..offset.saturating_add(rows))) else {
            return upper;
        };
        inputs[dirty] = Input::new(source);
        dirty += 1;
    }
    let kept = CompleteRows::sparse_count(&inputs[..dirty]);
    bytes_per_kept_row * kept as u128
}

fn direct_f64<'a>(df: Option<Frame<'a>>, cmd: &Command<Bound>, rows: usize) -> Option<&'a [f64]> {
    df.and_then(|frame| {
        if rows != frame.height() {
            return None;
        }
        let (column, offset) = direct_column(frame, crate::exec::operand(&cmd.series, 0), "close")?;
        column.as_f64()?.get(offset..offset.checked_add(rows)?)
    })
}

pub(super) fn window_scratch(df: Option<Frame<'_>>, cmd: &Command<Bound>, rows: usize) -> u128 {
    let Some((metric, period)) = crate::exec::cycle::window_metric(&cmd.name, &cmd.args.values) else {
        return 0;
    };
    let values = direct_f64(df, cmd, rows);
    let plan = match values {
        Some(source) => metric.plan_f64(source, period, period),
        None => metric.plan_f64_for_extent(rows, period, period),
    };
    plan.map_or(0, |plan| plan.peak_bytes().saturating_sub(plan.retained_bytes()))
}

pub(super) fn trima_scratch(df: Option<Frame<'_>>, cmd: &Command<Bound>, rows: usize, capture: bool) -> u128 {
    if cmd.name != "trima" { return 0; }
    if capture {
        return rows as u128 * 3 * size_of::<f64>() as u128;
    }
    let period = cmd.args.values[0].as_usize();
    let plan = volas_compute::raw::indicators::trima_workset(rows, period, direct_f64(df, cmd, rows));
    plan.peak_bytes.saturating_sub(plan.retained_bytes)
}
