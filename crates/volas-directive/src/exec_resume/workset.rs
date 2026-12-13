//! Resolve any typed window input already available during directive admission.

use crate::operands::Frame;
use crate::types::{Bound, Command, Node};
use volas_core::{DType, ValiditySpec};
use volas_compute::IndicatorOptions;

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

fn direct_window_input<'a>(frame: Frame<'a>, cmd: &Command<Bound>, rows: usize) -> Option<&'a volas_core::Column> {
    let operand = crate::exec::operand(&cmd.series, 0);
    let (column, offset) = direct_column(frame, operand, "close")?;
    (offset == 0 && column.len() == rows).then_some(column)
}

/// Use the concrete source quote when it is available. Derived numeric inputs
/// use the structural bound until their values exist.
pub(super) fn window_scratch(df: Option<Frame<'_>>, cmd: &Command<Bound>, rows: usize) -> Option<u128> {
    let options = df.map_or_else(IndicatorOptions::default, Frame::options);
    let Some(request) = crate::exec::special::window_request(&cmd.name, &cmd.args.values, options) else {
        return Some(0);
    };
    let source = df.and_then(|frame| direct_window_input(frame, cmd, rows));
    let output = volas_core::BufferKind::FixedColumn {
        dtype: DType::F64, rows, spare: 0, validity: ValiditySpec::Bitmap { rows },
    };
    // Parameter/domain errors are reported by run, before allocating.
    let peak = match source {
        Some(source) => request.peak_bytes_with_options(source, None, options),
        None => request.peak_bytes_for_extent_with_options(rows, DType::F64, None, options),
    };
    let scratch = peak.map_or(0, |peak| peak.saturating_sub(output.bytes()));
    Some(scratch)
}
