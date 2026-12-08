//! Resume a bound directive from an admitted checkpoint.

use std::ops::Range;

use crate::operands::Frame;
use crate::types::Ast;
use volas_core::{Checkpoint, Column, DataFrame, IndicatorOptions, MemoryBudget, Result};

use super::bound;

/// Resume `node` from a checkpoint over the frame-relative half-open range `rows`.
/// `since` is the absolute start of the column's history. On success, the returned
/// checkpoint covers the last output row. `None` lets the caller replay the history.
pub fn execute_resume(
    df: &DataFrame,
    node: &Ast,
    state: &Checkpoint,
    rows: Range<usize>,
    since: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<Option<(Column, Checkpoint)>> {
    if rows.start > rows.end || rows.end > df.height() {
        return Err(volas_core::VolasError::Shape("directive resume range is outside the frame".into()));
    }
    let node = crate::bind::bind_for_execution(df, node)?;
    let end = rows.end;
    let Some(first) = df.origin().checked_add(rows.start) else { return Ok(None); };
    if state.at.checked_add(1) != Some(first) || state.at < since {
        return Ok(None);
    }

    let frame = Frame::from(df).with_options(options);
    crate::exec::validate_clocks(frame, node.node())?;
    if !super::history::applicable(frame, &node, since, state)? { return Ok(None); }
    let mut scope = budget.scope();
    let storage = match (node.continuation(), state.state.as_deref()) {
        (crate::types::Continuation::Own(_), Some(words)) => {
            super::plan::DirectiveExecPlan::resume_own_in(frame, &node, words, rows.start..end, &mut scope)?
        }
        (crate::types::Continuation::Chain(_), Some(words)) => {
            super::plan::DirectiveExecPlan::resume_chain_in(frame, &node, words, rows.start..end, &mut scope)?
        }
        (_, None) => {
            use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
            let mut plan = MaterializationPlan::new("checkpoint replay", end - rows.start);
            let slot = plan.push_workspace(0, AdmittedWorkspace::owner_bytes());
            let (admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, slot)?;
            admitted.finish();
            workspace
        }
        _ => return Ok(None),
    };
    let Some((values, point)) =
        super::history::replay_in(frame.with_storage(Some(&storage)), &node, state, end, since)?
    else { return Ok(None); };
    scope.charge_persistent(
        values.len(),
        values.storage_bytes() + super::history::checkpoint_bytes(&point),
        "directive continuation result",
    )?;
    scope.commit();
    Ok(Some((values, point)))
}

pub(crate) fn resume_for(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
    prefix: super::prefix::Use,
) -> Result<Option<(Column, Vec<f64>)>> {
    if !super::state::configured(node, prev_state, df.options()) { return Ok(None); }
    resume_carried(df, node, prev_state, rows, since, prefix)
}

pub(super) fn resume_carried(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
    prefix: super::prefix::Use,
) -> Result<Option<(Column, Vec<f64>)>> {
    if !super::holds_operands(df.data(), node, rows.start, since, df.options()) {
        return Ok(None);
    }
    match node.continuation() {
        crate::types::Continuation::Chain(_) => super::chain::resume(df, node, prev_state, rows, since, prefix, false),
        crate::types::Continuation::Own(command) => {
            let command = bound(command);
            crate::exec::cycle::validate_clocks(&command, df.options())?;
            super::recurrence::resume_seeded(df, node, &command, prev_state, rows, since)
        }
        crate::types::Continuation::None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(open: Vec<f64>) -> DataFrame {
        DataFrame::new(vec!["open".into()], vec![Column::f64(open)], None).unwrap()
    }

    #[test]
    fn a_sink_keeps_its_prefix_through_retries_scatter_and_empty_tails() {
        let node = crate::parse("rsi:3@open").unwrap();
        let clean: Vec<f64> = (0..50).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        for missing in [vec![], vec![18, 22, 24], (20..50).collect()] {
            let mut open = clean.clone();
            for i in missing {
                open[i] = f64::NAN;
            }
            let df = frame(open);
            let state = super::super::initial_state(&df, &node, 20).unwrap().unwrap();
            let mut out = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)];
            let prefix: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
            use super::super::prefix::Use::Preserve;
            let next = resume_into((&df).into(), &node, &state, 20..49, df.origin(), Preserve, &mut out).unwrap().unwrap();
            let last = resume_into((&df).into(), &node, &next, 49..50, df.origin(), Preserve, &mut out).unwrap().unwrap();
            let end = resume_into((&df).into(), &node, &last, 50..50, df.origin(), Preserve, &mut out).unwrap().unwrap();
            assert_eq!(out[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), prefix);
            let full = crate::exec::execute(&df, &node).unwrap().to_f64_vec().unwrap();
            assert_eq!(out.len(), 32);
            assert!(out[2..].iter().zip(&full[20..]).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(end, last);
        }
    }

    #[test]
    fn sparse_smoothing_resume_counts_converted_and_gathered_inputs_together() {
        let node = crate::parse("ema:2@open").unwrap();
        let cells = [Some(2), Some(4), Some(8), Some(16)].into_iter()
            .chain((0..32).map(|i| (i % 2 == 0).then_some(i + 32)));
        let df = DataFrame::new(vec!["open".into()], vec![Column::i64_from_options(cells)], None).unwrap();
        let state = super::super::initial_state(&df, &node, 4).unwrap().unwrap();
        let storage = super::super::plan::test_workspace(100 * size_of::<f64>());
        let frame = Frame::from(&df).with_storage(Some(&storage));
        let mut out = vec![-0.0_f64];
        let result = resume_into(frame, &node, &state, 4..36, 0, super::super::prefix::Use::Preserve, &mut out);
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn a_declined_sink_keeps_its_prefix_after_an_in_place_attempt() {
        let node = crate::parse("rsi:3@open").unwrap();
        let mut open: Vec<f64> = (0..40).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        let mut state = super::super::initial_state(&frame(open.clone()), &node, 20).unwrap().unwrap();
        state.push(0.0); // an invalid serialized state declines without touching the sink
        open[20..30].fill(f64::NAN);
        let df = frame(open).slice_data(18, 40).unwrap();
        let mut out = vec![-0.0];
        use super::super::prefix::Use::Preserve;
        assert!(resume_into((&df).into(), &node, &state, 12..df.height(), df.origin(), Preserve, &mut out).unwrap().is_none());
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), vec![(-0.0f64).to_bits()]);
        let chained = crate::parse("rsi:3@open > 50").unwrap();
        assert!(resume_into((&df).into(), &chained, &state, 12..df.height(), df.origin(), Preserve, &mut out).unwrap().is_none());
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn step_rows_checks_its_output_against_live_state_and_preserves_the_prefix() {
        let node = crate::parse("ma:2@open").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = bound(cmd);
        let df = frame(vec![1.0, 2.0, 3.0]);
        let storage = super::super::plan::test_workspace(9 * size_of::<f64>());
        let ops = Operands::new(Frame::from(&df).with_storage(Some(&storage)), cmd.series);
        let pass = volas_compute::pass::KernelPass::run(|states| {
            volas_compute::raw::kernels::sma_pass(&[1.0, 2.0], 2, 0, states)
        }).unwrap();
        let mut out = vec![-0.0_f64];
        let result = step_rows(&ops, &cmd, &pass.after, 2, &mut out, df.origin());
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn stochrsi_resume_refuses_the_rsi_window_without_publishing_values() {
        let node = crate::parse("stochrsi.k:2,5,3,0@open").unwrap();
        let crate::types::Continuation::Own(cmd) = node.continuation() else { panic!("expected a command"); };
        let cmd = bound(cmd);
        let close = [2.0, 3.0, 1.0, 4.0, 4.5, 3.5, 4.0, 5.0];
        let state = ind::stochrsi_final_state(&close[..7], 2, 5, false, 3, 0, 0).unwrap();
        let df = frame(close.to_vec());
        let storage = super::super::plan::test_workspace(5 * size_of::<f64>());
        let ops = Operands::new(Frame::from(&df).with_storage(Some(&storage)), cmd.series);
        let mut out = vec![-0.0_f64];
        let result = resume_rows(&ops, &cmd, &state, 7, &mut out, 0, super::super::prefix::Use::Preserve, 0);
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn step_window_refuses_over_host_row_ranges_without_modifying_sink() {
        let mut out = vec![1.0];
        let df = frame(Vec::new());
        assert!(step_window(Frame::from(&df), 0..(1usize << 53), &[1.0], &mut out, |_, _, _| Some(0.0)).is_err());
        assert_eq!(out, vec![1.0]);
    }
}
