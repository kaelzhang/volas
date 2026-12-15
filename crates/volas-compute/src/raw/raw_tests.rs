mod aroon_reference;
mod candidate_coverage;
pub(crate) mod kernel_contract_matrix;

pub(super) fn col_to_f64(col: volas_core::Column) -> Vec<f64> {
    (0..col.len())
        .map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN })
        .collect()
}

pub(super) fn test_ws(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("raw_tests", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = volas_core::MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    ws
}

pub(super) fn ttm_squeeze_on_f64(
    h: &[f64], l: &[f64], c: &[f64], n: usize, bb_mult: f64, kc_mult: f64,
) -> Vec<f64> {
    let ws = test_ws(1 << 20);
    crate::raw::indicators::ttm_squeeze_on_projected([h, l, c], n, [bb_mult, kc_mult], &ws, false, |_, range| Ok(range)).unwrap()
}

pub(super) fn ttm_squeeze_momentum_f64(
    h: &[f64], l: &[f64], c: &[f64], n: usize, origin: usize,
) -> Vec<f64> {
    col_to_f64(
        crate::indicators::ttm_squeeze_momentum(
            &volas_core::Column::f64(h.to_vec()),
            &volas_core::Column::f64(l.to_vec()),
            &volas_core::Column::f64(c.to_vec()),
            n, origin,
            crate::IndicatorOptions::default(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap(),
    )
}

pub(super) fn chop_f64(h: &[f64], l: &[f64], c: &[f64], n: usize, origin: usize) -> Vec<f64> {
    col_to_f64(
        crate::indicators::chop(
            &volas_core::Column::f64(h.to_vec()),
            &volas_core::Column::f64(l.to_vec()),
            &volas_core::Column::f64(c.to_vec()),
            n, origin,
            crate::IndicatorOptions::default(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap(),
    )
}

pub(super) fn vortex_f64(h: &[f64], l: &[f64], c: &[f64], n: usize, plus: bool, origin: usize) -> Vec<f64> {
    col_to_f64(
        crate::indicators::vortex(
            &volas_core::Column::f64(h.to_vec()),
            &volas_core::Column::f64(l.to_vec()),
            &volas_core::Column::f64(c.to_vec()),
            n, plus, origin,
            crate::IndicatorOptions::default(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap(),
    )
}

pub(super) fn unwrap_step(outcome: crate::resume::StepOutcome) -> Option<f64> {
    match outcome {
        crate::resume::StepOutcome::Value(v) => v,
        crate::resume::StepOutcome::RescaleDeclined => panic!("unexpected rescale decline"),
    }
}

mod closed_forms;
mod compute_admission;
mod entry_preconditions;
mod exact_centered_prices;
mod finite_composite_window_work;
mod finite_indicator_projection;
#[cfg(volas_test_work)]
mod fma_paths;
mod indicator_kernel_contracts;
mod intermediate_underflow;
mod internal_ieee;
mod kernel_costs;
mod kernel_magnitude_residues;
mod magnitudes;
mod missing_row_admission;
mod missing_rule;
mod missing_window;
mod na_model_composites;
mod price_midpoints;
mod range_and_missing_edges;
mod ratio_kernel_edges;
mod raw_entry_admission;
mod raw_extent_probe;
mod raw_ieee_state_admission;
mod raw_state_atomicity;
mod recursive_kernel_edges;
mod scale_invariance;
mod selected_window_recovery;
mod smoothing_state;
mod stage_period_bounds;
mod stage_step_paths;
mod stochrsi_storage;
mod true_range_nonfinite;
mod wide_arithmetic_edges;
mod window_recovery_admission;


