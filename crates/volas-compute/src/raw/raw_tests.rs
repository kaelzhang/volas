mod aroon_reference;
pub(crate) mod kernel_contract_matrix;

pub(super) fn col_to_f64(col: volas_core::Column) -> Vec<f64> {
    (0..col.len())
        .map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN })
        .collect()
}

pub(super) fn with_test_sink<R>(
    bytes: u128,
    f: impl FnOnce(&mut volas_core::materialization::AllocSink<'_, '_>) -> R,
) -> R {
    let mut budget = match u64::try_from(bytes) {
        Ok(cap) => volas_core::MemoryBudget::with_cap(cap),
        Err(_) => volas_core::MemoryBudget::tracked(),
    };
    let mut scope = budget.scope();
    let mut sink = scope.sink("raw_tests");
    f(&mut sink)
}

pub(super) fn ttm_squeeze_on_f64(
    h: &[f64], l: &[f64], c: &[f64], n: usize, bb_mult: f64, kc_mult: f64,
) -> Vec<f64> {
    with_test_sink(1 << 20, |ws| {
        crate::raw::indicators::ttm_squeeze_on_projected([h, l, c], n, [bb_mult, kc_mult], ws, false, |_, range| Ok(range))
            .unwrap()
            .as_slice()
            .to_vec()
    })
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
            &mut volas_core::MemoryBudget::unbounded(),
        )
        .unwrap(),
    )
}

mod closed_forms;
mod finite_indicator_projection;
mod intermediate_underflow;
mod internal_ieee;
mod kernel_costs;
mod kernel_magnitude_residues;
mod magnitudes;
mod missing_window;
mod price_midpoints;
mod range_and_missing_edges;
mod raw_extent_probe;
mod scale_invariance;
mod stage_period_bounds;
mod stochrsi_storage;
mod wide_arithmetic_edges;
