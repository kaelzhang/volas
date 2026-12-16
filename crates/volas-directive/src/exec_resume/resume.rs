//! Resume a bound directive from an admitted checkpoint.

#[cfg(test)]
use std::ops::Range;

#[cfg(test)]
use crate::live::Checkpoint;
use crate::operands::Frame;
use crate::types::Ast;
use volas_core::{Column, Result};
#[cfg(test)]
use volas_core::MemoryBudget;

use super::bound;

/// Exercise range admission for an explicit carried record in isolation.
#[cfg(test)]
pub(crate) fn execute_resume_in(
    frame: Frame<'_>,
    node: &Ast,
    state: &Checkpoint,
    rows: Range<usize>,
    since: usize,
    budget: &mut MemoryBudget,
) -> Result<Option<(Column, Checkpoint)>> {
    if rows.start > rows.end || rows.end > frame.height() {
        return Err(volas_core::VolasError::Shape("directive resume range is outside the frame".into()));
    }
    let node = match frame.proof() {
        Some(live) => crate::live::bind_for_live(live, node)?,
        None => crate::bind::bind_for_execution(frame.data(), node)?,
    };
    let end = rows.end;
    let first = frame.origin().checked_add(rows.start)
        .ok_or_else(|| volas_core::VolasError::Shape("directive resume range is outside the frame".into()))?;
    if state.at.checked_add(1) != Some(first) || state.at < since {
        return Ok(None);
    }

    crate::exec::validate_clocks(frame.data(), frame.options(), node.node())?;
    if !super::history::applicable(frame, &node, since, state)? { return Ok(None); }
    let carried = state.state.as_ref().map_or(0, |words| {
        super::history::checkpoint_bytes(state).saturating_sub(words.charged_state_bytes(budget))
    });
    let planned = frame.with_resident(carried);
    let mut scope = budget.scope();
    let storage = match (node.continuation(), state.state.as_deref()) {
        (crate::types::Continuation::Own(_), Some(words)) => {
            super::plan::DirectiveExecPlan::resume_own_in(planned, &node, words, rows.start..end, &mut scope)?
        }
        (crate::types::Continuation::Chain(_), Some(words)) => {
            super::plan::DirectiveExecPlan::resume_chain_in(planned, &node, words, rows.start..end, &mut scope)?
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
    let admitted = frame.with_storage(&storage).with_resident(carried);
    let Some((values, point)) = super::history::replay_in(admitted, &node, state, end, since)?
    else { return Ok(None); };
    // An explicit checkpoint can be taken to a frame whose covered head was
    // removed. The cache path keeps raw coverage for as long as it is available.
    let raw_bytes = if state.state.is_none() { super::history::checkpoint_bytes(state) } else { 0 };
    let resident = values.allocated_bytes() + raw_bytes;
    let closed_at = point.binding().covered.end;
    let point = super::history::retain_checkpoint(
        admitted.with_resident(resident),
        &node,
        point,
        closed_at,
    )?;
    scope.charge_persistent(
        values.len(),
        values.allocated_bytes() + super::history::checkpoint_bytes(&point),
        "directive continuation result",
    )?;
    scope.commit();
    Ok(Some((values, point)))
}

pub(crate) fn resume_for(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    if !super::state::configured(node, prev_state, df.options()) { return Ok(None); }
    resume_carried(df, node, prev_state, rows, since)
}

pub(super) fn resume_carried(
    df: Frame<'_>, node: &Ast, prev_state: &[f64], rows: std::ops::Range<usize>, since: usize,
) -> Result<Option<(Column, Vec<f64>)>> {
    match node.continuation() {
        // The chain validates its held rows and proves the remainder's
        // observation prefix against the reconstructed slots.
        crate::types::Continuation::Chain(_) => super::chain::resume(df, node, prev_state, rows, since),
        crate::types::Continuation::Own(command)
            if super::holds_operands(df.origin(), node, rows.start, since, df.options()) =>
        {
            let command = bound(command);
            crate::exec::special::validate_clocks(&command, df.options())?;
            super::recurrence::resume_typed(df, node, &command, prev_state, rows, since)
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_compute::IndicatorOptions;
    use volas_core::DataFrame;

    fn frame(open: Vec<f64>) -> DataFrame {
        DataFrame::new(vec!["open".into()], vec![Column::f64(open)], None).unwrap()
    }

    #[test]
    fn range_resume_preserves_previous_output_across_retries_and_empty_tails() {
        let node = crate::parse("rsi:3@open").unwrap();
        let options = IndicatorOptions::default();
        let clean: Vec<f64> = (0..50).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        for missing in [vec![], vec![18, 22, 24], (20..50).collect()] {
            let mut open = clean.clone();
            for i in missing {
                open[i] = f64::NAN;
            }
            let df = frame(open);
            let state = crate::session_fixtures::capture(&df, &node, 20, options).unwrap().unwrap();
            let mut budget = MemoryBudget::host_default();
            let (tail, next) = {
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 20..49, 0, budget)
            }.unwrap().unwrap();
            let (final_row, last) = {
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &next, 49..50, 0, budget)
            }.unwrap().unwrap();
            let (empty, end) = {
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &last, 50..50, 0, budget)
            }.unwrap().unwrap();
            let mut out = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)];
            out.extend(tail.to_f64_vec().unwrap());
            out.extend(final_row.to_f64_vec().unwrap());
            assert_eq!(out[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                [(-0.0_f64).to_bits(), 0x7ff8_0000_0000_1234]);
            let full = crate::exec::execute(&df, &node, options).unwrap();
            assert_eq!(out.len(), 32);
            for (result, start) in [(&tail, 20), (&final_row, 49)] {
                assert!(result.equals(&full.slice(start, start + result.len()).unwrap()));
            }
            assert!(out[2..].iter().zip(&full.to_f64_vec().unwrap()[20..]).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(empty.is_empty());
            assert_eq!(end.binding(), last.binding());
            let bits = |point: &Checkpoint| point.state.as_deref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&end), bits(&last));
        }
    }

    #[test]
    fn sparse_integer_smoothing_resume_charges_its_working_set() {
        let node = crate::parse("ema:2@open").unwrap();
        let cells = [Some(2), Some(4), Some(8), Some(16)].into_iter()
            .chain((0..32).map(|i| (i % 2 == 0).then_some(i + 32)));
        let df = DataFrame::new(vec!["open".into()], vec![Column::i64_from_options(cells)], None).unwrap();
        let options = IndicatorOptions::default();
        let state = crate::session_fixtures::capture(&df, &node, 4, options).unwrap().unwrap();
        let mut budget = MemoryBudget::with_cap(Some((100 * size_of::<f64>()) as u64));
        let result = {
            let budget = &mut budget;
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 4..36, 0, budget)
        };
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(budget.committed(), 0);
        assert_eq!(state.at, 3);
    }

    #[test]
    fn malformed_own_and_chain_resume_preserve_the_checkpoint_and_budget() {
        let mut open: Vec<f64> = (0..40).map(|i| 40.0 + (i as f64 * 0.3).cos()).collect();
        open[20..30].fill(f64::NAN);
        let source = frame(open);
        let options = IndicatorOptions::default();
        for text in ["rsi:3@open", "rsi:3@open > 50"] {
            let node = crate::parse(text).unwrap();
            let state = crate::session_fixtures::capture(&source, &node, 30, options).unwrap().unwrap();
            let mut words = state.state.as_deref().unwrap().to_vec();
            words.push(0.0);
            let invalid = Checkpoint::with_state_in(
                state.binding().clone(),
                volas_compute::StateWords::from_vec_in(words.clone(), &mut MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let mut budget = MemoryBudget::host_default();
            assert!({
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&source, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &invalid, 30..source.height(), 0, budget)
            }.unwrap().is_none());
            assert_eq!(invalid.state.as_deref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                words.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(budget.committed(), 0);
        }
    }

    #[test]
    fn one_row_resume_refuses_an_output_that_cannot_coexist_with_its_state() {
        let node = crate::parse("ma:2@open").unwrap();
        let df = frame(vec![1.0, 2.0, 3.0]);
        let options = IndicatorOptions::default();
        let point = crate::session_fixtures::capture(&df, &node, 2, options).unwrap().unwrap();
        let prior = point.state.as_deref().unwrap().to_vec();
        let mut budget = MemoryBudget::with_cap(Some(size_of_val(prior.as_slice()) as u64));
        let result = {
            let budget = &mut budget;
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 2..3, 0, budget)
        };
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(budget.committed(), 0);
        assert_eq!(point.state.as_deref().unwrap(), prior);
    }

    #[test]
    fn stochrsi_resume_refuses_the_rsi_window_without_publishing_values() {
        let node = crate::parse("stochrsi.k:2,5,3,0@open").unwrap();
        let close = [2.0, 3.0, 1.0, 4.0, 4.5, 3.5, 4.0, 5.0];
        let df = frame(close.to_vec());
        let options = IndicatorOptions::default();
        let point = crate::session_fixtures::capture(&df, &node, 7, options).unwrap().unwrap();
        let mut budget = MemoryBudget::with_cap(Some((5 * size_of::<f64>()) as u64));
        let result = {
            let budget = &mut budget;
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 7..8, 0, budget)
        };
        assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
        assert_eq!(budget.committed(), 0);
        assert_eq!(point.at, 6);
    }

    #[test]
    fn resume_refuses_over_host_row_ranges_without_publishing_output() {
        let df = frame(Vec::new());
        let source = frame(vec![1.0]);
        let node = crate::parse("ma:2@open").unwrap();
        let options = IndicatorOptions::default();
        let point = crate::session_fixtures::capture(&source, &node, 1, options).unwrap().unwrap();
        let mut budget = MemoryBudget::host_default();
        assert!({
            let budget = &mut budget;
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 0..(1usize << 53), 0, budget)
        }.is_err());
        assert_eq!(budget.committed(), 0);
        assert_eq!(point.at, 0);
    }
}
