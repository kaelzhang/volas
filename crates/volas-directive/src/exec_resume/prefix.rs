//! Publication policy for stages that can first be requested in the future.
//! Terminal states need only the active stages. A boundary checkpoint has to
//! stand in for rows a future stage could need, so it materializes their seeds.

use crate::operands::{Frame, Operands};
use crate::types::{Ast, Continuation};
use volas_core::Column;
#[cfg(test)]
use volas_core::DataFrame;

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

/// A failed node can request a restart only to recover a dormant MAVP stage.
pub(super) fn needs_stage(df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>) -> volas_core::Result<bool> {
    let Some(mavp) = own(node) else { return Ok(false); };
    let Continuation::Own(cmd) = node.continuation() else { unreachable!() };
    let Some(state) = super::state::Node::read(state) else { return Ok(false); };
    let cmd = bound(cmd);
    let ops = Operands::rows(df, cmd.series, rows.start, rows.end);
    let input = || -> volas_core::Result<bool> {
        Ok(mavp.needs_stage(state.kernel, &ops.f64(0, "close")?, &ops.f64_required(1)?))
    };
    Ok(super::propagate_memory(input())?.unwrap_or(false))
}

/// Recover a newly selected stage while its input still lives in the frame.
pub(super) fn admit(df: Frame<'_>, node: &Ast, state: &[f64], rows: std::ops::Range<usize>) -> volas_core::Result<Option<(Column, Vec<f64>)>> {
    let mavp = continued!(own(node)).with_storage(df.storage());
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let cmd = bound(cmd);
    let prior = continued!(crate::complete::state(df, cmd.series, rows.start, |ops| {
        let real = continued!(super::propagate_memory(ops.f64(0, "close"))?);
        continued!(super::propagate_memory(ops.f64_required(1))?);
        let mut prior = ops.frame().alloc(real.len(), "mavp prefix", size_of_val(state) as u128)?;
        prior.extend_from_slice(&real);
        Ok(Some(prior))
    })?);
    let mut values = Vec::new();
    let next = continued!(super::state::resume(df, &cmd, 0, state, rows.start, rows.end, &mut values, true, |ops, words, from, out, _| {
        let (real, periods) = (ops.f64(0, "close")?, ops.f64_required(1)?);
        let state = continued!(mavp.admit(words, &prior, continued!(periods.get(from..)), df.origin())?);
        let result = continued!(mavp.resume(&real, &periods, (ops.origin(), 0), &state, from, out)?);
        mavp.live(&result)
    })?);
    Ok(Some((Column::f64(values), next)))
}

pub(crate) fn seal(df: Frame<'_>, node: &Ast, end: usize) -> volas_core::Result<Option<Vec<f64>>> {
    let end = end.min(df.height());
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::execution(df, node, end, super::plan::ExecMode::WithStates)
    }).transpose()?;
    let df = df.with_fallback_storage(storage.as_ref());
    if let Some(mavp) = own(node) {
        let Continuation::Own(cmd) = node.continuation() else { unreachable!() };
        let cmd = bound(cmd);
        let kernel = continued!(crate::complete::state(df, cmd.series, end, |ops| {
            let real = continued!(super::propagate_memory(ops.f64(0, "close"))?);
            let periods = continued!(super::propagate_memory(ops.f64_required(1))?);
            if !ops.clean() && [real.as_ref(), periods.as_ref()].into_iter().any(volas_compute::missing::holds_missing) {
                return Ok(None); // the complete-row owner will call back after gathering
            }
            mavp.with_storage(ops.frame().storage()).seal(&real, &periods)
        })?);
        return super::state::capture(df, &cmd, end, kernel, true);
    }
    if requires_prefix_checkpoint(node) {
        super::chain::capture(df, node, end, true)
    } else {
        super::initial_state::initial_state_in(df, node, end)
    }
}

/// Explicit anchor requests ask for checkpoints that can replace the prefix.
/// Carry one seed bank through their boundaries instead of recreating it.
pub(super) fn anchors(
    df: Frame<'_>, node: &Ast, request: &super::plan::AdmittedDirective,
) -> volas_core::Result<Vec<volas_core::Checkpoint>> {
    let df = df.with_storage(Some(&request.storage));
    let mut points: Vec<volas_core::Checkpoint> = request.storage.alloc_vec(request.marks.len(), request.marks.capacity() as u128 * size_of::<usize>() as u128)?;
    let mut held_words = 0u128;
    for &end in &request.marks {
        let state = match points.last().and_then(|point| point.state.as_ref().map(|words| (point, words))) {
            Some((point, words)) => {
                let from = point.at + 1 - df.origin();
                super::resume::resume_for(df, node, words, from..end, df.origin(), Use::Preserve)?
                    .map(|(_, state)| state)
            }
            None => None,
        };
        let state = match state { Some(state) => Some(state), None => seal(df, node, end)? };
        if let Some(point) = super::history::checkpoint(df.data(), node, state, end, true)? {
            held_words = held_words.saturating_add(point.state.as_deref().map_or(0, <[f64]>::len) as u128);
            let bytes = held_words.saturating_mul(8);
            let count = points.len().saturating_add(1);
            request.storage.check(count, bytes.saturating_add(
                (points.capacity() as u128).saturating_mul(size_of::<volas_core::Checkpoint>() as u128),
            ))?;
            points.push(point);
        }
    }
    Ok(points)
}

/// A replay from a sealed boundary can shed its dormant stage seeds once the
/// caller publishes the new terminal cursor. The boundary keeps them.
pub(super) fn live(df: Frame<'_>, node: &Ast, words: &[f64]) -> volas_core::Result<Option<Vec<f64>>> {
    if let Some(mavp) = own(node) {
        return super::state::map_kernel(df, words, |frame, kernel| {
            mavp.with_storage(frame.storage()).live(kernel)
        });
    }
    if requires_prefix_checkpoint(node) {
        return super::chain::live(df, node, words);
    }
    let mut live = df.alloc(words.len(), "live continuation words", size_of_val(words) as u128)?;
    live.extend_from_slice(words);
    Ok(Some(live))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ordinary_checkpoint_copies_its_words_into_the_live_cursor() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        let words = crate::exec::initial_state(&df, &node, df.height()).unwrap().unwrap();
        let frame = Frame::from(&df);
        let workspace = super::super::plan::test_workspace(2 * size_of_val(words.as_slice()));
        let mut live_words = live(frame.with_storage(Some(&workspace)), &node, &words).unwrap().unwrap();
        assert_eq!(live_words, words);
        live_words[0] = -1.0;
        assert_ne!(live_words[0], words[0]);
    }

    #[test]
    fn an_anchor_that_fits_alone_is_refused_when_its_point_table_is_live() {
        use crate::exec_resume::{anchor_plan::AnchorPlan, plan::{AdmittedDirective, test_workspace}};
        use volas_core::{Checkpoint, VolasError};

        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        let frame = Frame::from(&df);
        let marks = vec![df.height()];
        let words = seal(frame, &node, marks[0]).unwrap().unwrap();
        let word_bytes = size_of_val(words.as_slice());
        let bytes = (word_bytes + size_of::<f64>()).max(size_of::<Checkpoint>() + size_of::<usize>());
        assert!(bytes < size_of::<Checkpoint>() + word_bytes);
        let storage = test_workspace(bytes);
        assert_eq!(seal(frame.with_storage(Some(&storage)), &node, marks[0]).unwrap().unwrap(), words);
        assert!(storage.alloc_vec::<Checkpoint>(1, size_of::<usize>() as u128).is_ok());
        let request = AdmittedDirective { marks, capture: AnchorPlan::default(), storage };
        assert!(matches!(anchors(frame, &node, &request), Err(VolasError::Memory(message))
            if message == "cannot reserve 1 test directive workspace"));
    }

    #[test]
    fn an_empty_zero_origin_prefix_does_not_publish_an_anchor() {
        use crate::exec_resume::{anchor_plan::AnchorPlan, plan::{DirectiveExecPlan, ExecMode}};
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        let frame = Frame::from(&df);
        let plan = DirectiveExecPlan::prepare(Some(frame), &node, df.height(), ExecMode::WithStates, AnchorPlan::for_marks(&node, &[0]), 0);
        let request = plan.admit(&mut volas_core::MemoryBudget::host_default(), Some([0].into_iter())).unwrap();
        assert!(anchors(frame, &node, &request).unwrap().is_empty());
    }

    #[test]
    fn anchor_publication_charges_retained_words_and_checkpoint_metadata_together() {
        use crate::exec_resume::{anchor_plan::AnchorPlan, plan::AdmittedDirective};
        use volas_core::materialization::{MaterializationPlan, MemoryBudget};

        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0; 6])], None).unwrap();
        let node = crate::parse("ema:2").unwrap();
        let state = crate::exec::initial_state(&df, &node, df.height()).unwrap().unwrap();
        let bytes = (state.len() * size_of::<f64>()).max(size_of::<volas_core::Checkpoint>());
        let mut layout = MaterializationPlan::new("prefix checkpoint test", 1);
        let slot = layout.push_workspace(0, bytes as u128);
        let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
        let mut admitted = layout.admit(&mut budget).unwrap();
        let storage = admitted.workspace(slot).unwrap();
        admitted.finish();
        let request = AdmittedDirective { marks: vec![df.height()], capture: AnchorPlan::default(), storage };
        let actual = anchors((&df).into(), &node, &request);
        assert!(matches!(&actual, Err(volas_core::VolasError::Memory(message))
            if message == "cannot reserve 1 prefix checkpoint test"), "{actual:?}");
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
