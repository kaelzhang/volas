mod aroon_reference;
mod candidate_coverage;

pub(super) fn col_to_f64(col: volas_core::Column) -> Vec<f64> {
    (0..col.len())
        .map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN })
        .collect()
}

pub(super) fn test_ws(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("raw_tests", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish();
    ws
}

pub(super) fn ttm_squeeze_on_f64(
    h: &[f64], l: &[f64], c: &[f64], n: usize, bb_mult: f64, kc_mult: f64, origin: usize,
) -> Vec<f64> {
    crate::raw::indicators::ttm_squeeze_on_with_workspace(
        [h, l, c], n, [bb_mult, kc_mult], origin, None,
    )
    .unwrap()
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
            volas_core::IndicatorOptions::default(),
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
            volas_core::IndicatorOptions::default(),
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
            volas_core::IndicatorOptions::default(),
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
mod ratio_kernel_regressions;
mod raw_entry_admission;
mod raw_extent_probe;
mod raw_ieee_state_admission;
mod raw_state_atomicity;
mod recursive_kernel_edges;
mod scale_regressions;
mod smoothing_state;
mod stage_period_bounds;
mod stage_step_paths;
mod stochrsi_storage;
mod true_range_nonfinite;
mod wide_arithmetic_regressions;
mod window_recovery_admission;

#[test]
fn a_seed_bank_over_a_missing_input_declines() {
    use crate::raw::indicators::MaStage;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let data: Vec<f64> = (0..80).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
    for matype in [1, 3, 4, 8] {
        let stage = MaStage::new(10, matype).unwrap();
        let width = stage.state_len() - stage.carried_inputs() - 1;
        let lookback = stage.lookback();
        let mut states = vec![0.0; 9 * width];
        assert!(
            stage.advance_periods(2, &data, None, &mut states).is_some(),
            "MA type {matype}"
        );
        for bad in [f64::NAN, f64::INFINITY] {
            let mut holed = data.clone();
            holed[lookback - 1] = bad;
            let mut states = vec![0.0; 9 * width];
            let run = catch_unwind(AssertUnwindSafe(|| {
                stage.advance_periods(2, &holed, None, &mut states)
            }));
            if bad.is_nan() {
                assert!(
                    matches!(run, Ok(None)),
                    "MA type {matype}, NaN in the seed rows: {run:?}"
                );
            } else {
                assert!(
                    matches!(run, Ok(Some(()))),
                    "MA type {matype}, infinity in the seed rows: {run:?}"
                );
                for (i, got) in states.chunks_exact(width).enumerate() {
                    let period = i + 2;
                    let single_stage = MaStage::new(period, matype).unwrap();
                    let start = lookback - single_stage.lookback();
                    let prices = &holed[start..];
                    let mut expected = vec![0.0; width];
                    assert!(
                        single_stage
                            .advance_periods(period, prices, None, &mut expected)
                            .is_some(),
                        "MA type {matype}, period {period}"
                    );
                    for (&actual, &exp) in got.iter().zip(&expected) {
                        assert!(
                            actual.to_bits() == exp.to_bits() || (actual.is_nan() && exp.is_nan()),
                            "MA type {matype}, period {period}: {actual} vs {exp}"
                        );
                    }
                }
            }
        }
    }
}
