//! Publication policy for stages that can first be requested in the future.
//! Terminal states need only the active stages. A boundary checkpoint has to
//! stand in for rows a future stage could need, so it materializes their seeds.

use crate::operands::Frame;
use crate::types::{Ast, Continuation};
use volas_core::{Column, DataFrame};

use super::{bound, mavp::Mavp};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Use {
    Preserve,
    Values,
}

fn own(node: &Ast) -> Option<Mavp> {
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let cmd = bound(cmd);
    if cmd.name != "mavp" { return None; }
    let mavp = Mavp::new(cmd.args);
    mavp.recursive().then_some(mavp)
}

/// Whether the ordinary cursor omits seeds that a history boundary must keep.
pub fn requires_prefix_checkpoint(node: &Ast) -> bool {
    match node.continuation() {
        Continuation::Chain(plan) => plan.nodes.iter().any(|node| own(node).is_some()),
        _ => own(node).is_some(),
    }
}

/// Recover a newly selected stage while its input still lives in the frame.
pub(super) fn admit(df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>) -> Option<(Column, Vec<f64>)> {
    let mavp = own(node)?;
    let Continuation::Own(cmd) = node.continuation() else { return None; };
    let cmd = bound(cmd);
    let prior = crate::complete::state(df, cmd.series, rows.start, |ops| {
        let real = ops.f64(0, "close").ok()?;
        ops.f64_required(1).ok()?;
        Some(real.into_owned())
    })?;
    let mut values = Vec::new();
    let next = super::state::resume(df, &cmd, 0, state, rows.start, rows.end, &mut values, true, |ops, words, from, out| {
        let (real, periods) = (ops.f64(0, "close").ok()?, ops.f64_required(1).ok()?);
        let state = mavp.admit(words, &prior, periods.get(from..)?, df.origin())?;
        let result = mavp.resume(&real, &periods, (ops.origin(), 0), &state, from, out)?;
        mavp.live(&result)
    })?;
    Some((Column::f64(values), next))
}

pub(crate) fn seal(df: Frame<'_>, node: &Ast, end: usize) -> Option<Vec<f64>> {
    if let Some(mavp) = own(node) {
        let Continuation::Own(cmd) = node.continuation() else { unreachable!() };
        let cmd = bound(cmd);
        let kernel = crate::complete::state(df, cmd.series, end, |ops| {
            let (real, periods) = (ops.f64(0, "close").ok()?, ops.f64_required(1).ok()?);
            if !ops.clean() && [real.as_ref(), periods.as_ref()].into_iter().any(volas_compute::missing::holds_missing) {
                return None; // the complete-row owner will call back after gathering
            }
            mavp.seal(&real, &periods)
        })?;
        return super::state::capture(df, &cmd, end, kernel, true);
    }
    if requires_prefix_checkpoint(node) {
        super::chain::seal(df.data(), node, end)
    } else {
        super::initial_state::initial_state_in(df, node, end)
    }
}

/// Explicit anchor requests ask for checkpoints that can replace the prefix.
/// Carry one seed bank through their boundaries instead of recreating it.
pub(super) fn anchors(df: &DataFrame, node: &Ast, marks: &[usize]) -> volas_core::Result<Vec<volas_core::Checkpoint>> {
    let mut points: Vec<volas_core::Checkpoint> = volas_core::reserve_rows(marks.len(), "checkpoint anchors")?;
    let mut held_words = 0u128;
    for &end in marks {
        let state = points.last().and_then(|point| {
            let from = point.at + 1 - df.origin();
            super::resume::resume_for(df.into(), node, point.state.as_ref()?, from..end, df.origin(), Use::Preserve)
                .map(|(_, state)| state)
        }).or_else(|| seal(df.into(), node, end));
        if let Some(point) = super::history::checkpoint(df, node, state, end, true) {
            held_words = held_words.saturating_add(point.state.as_deref().map_or(0, <[f64]>::len) as u128);
            volas_core::admit_bytes(points.len().saturating_add(1), held_words.saturating_mul(8), "checkpoint anchors")?;
            points.push(point);
        }
    }
    Ok(points)
}

/// A replay from a sealed boundary can shed its dormant stage seeds once the
/// caller publishes the new terminal cursor. The boundary keeps them.
pub fn live(node: &Ast, words: Vec<f64>) -> Option<Vec<f64>> {
    if let Some(mavp) = own(node) {
        return super::state::map_kernel(words, |kernel| mavp.live(kernel));
    }
    if requires_prefix_checkpoint(node) {
        super::chain::live(node, &words)
    } else {
        Some(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_zero_origin_prefix_does_not_publish_an_anchor() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        assert!(anchors(&df, &node, &[0]).unwrap().is_empty());
    }

    #[test]
    fn explicit_checkpoints_can_replay_periods_first_selected_after_the_anchor() {
        let close: Vec<_> = (0..1600).map(|i| 40.0 + (i as f64 * 0.1).sin()).collect();
        let periods = [vec![2.0; 1100], vec![12.0; 500]].concat();
        let df = DataFrame::new(vec!["close".into(), "p".into()],
            vec![Column::f64(close), Column::f64(periods)], None).unwrap();
        let node = crate::parse("mavp:2,30,1@close,p").unwrap();
        let (column, _, _, points) = super::super::states::execute_with_states_and_anchors(&df, &node).unwrap();
        assert_eq!(points.len(), 3);
        let (values, _, _) = super::super::history::replay_live(&df, &node, &points[1], df.height(), df.origin()).unwrap().unwrap();
        assert_eq!(values.to_f64_vec().unwrap(), column.to_f64_vec().unwrap()[1024..]);

        let raw = volas_core::Checkpoint::with_raw(
            1023,
            1024,
            ["close", "p"].into_iter()
                .map(|name| (name.into(), df.column(name).unwrap().slice(0, 1024).unwrap())).collect(),
        );
        let (_, next) = super::super::history::replay(&df, &node, &raw, 1100, df.origin()).unwrap().unwrap();
        let (values, _) = super::super::history::replay(&df, &node, &next, df.height(), df.origin()).unwrap().unwrap();
        assert_eq!(values.to_f64_vec().unwrap(), column.to_f64_vec().unwrap()[1100..]);
    }
}
