use volas_compute::raw::indicators::{stochrsi_from_rsi, try_stochrsi_from_rsi};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::VolasError;

fn workspace(rows: usize, cap: usize) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("raw StochRSI K", rows);
    let slot = plan.push_workspace(0, cap as u128);
    let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(cap as u64))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}");
    }
}

#[test]
fn large_stochrsi_k_fits_the_output_and_one_suffix() {
    let mut rsi: Vec<_> = (0..256).map(|i| (i % 31) as f64).collect();
    for i in [0, 31, 32, 91] { rsi[i] = f64::NAN; }
    let period = 13;
    let cap = rsi.len() * 8 + period * 16;
    let actual = try_stochrsi_from_rsi(&rsi, period, workspace(rsi.len(), cap), 0).unwrap();
    assert_bits(&actual, &stochrsi_from_rsi(&rsi, period));
    assert_eq!(actual.len(), 256);
    assert!(actual[..period].iter().all(|value| value.is_nan()));
    assert!(actual[31..45].iter().all(|value| value.is_nan()));
    assert!(actual[45].is_finite());
    assert!(matches!(
        try_stochrsi_from_rsi(&rsi, period, workspace(rsi.len(), cap - 1), 0),
        Err(VolasError::Memory(_)),
    ));
}

#[test]
fn stochrsi_k_empty_and_short_windows_keep_their_values() {
    let clean = [f64::NAN, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0];
    let all_missing = [f64::NAN; 16];
    for (rsi, period, last) in [
        (&all_missing[..], 13, f64::NAN),
        (&clean[..], 0, f64::NAN),
        (&clean[..], 8, 100.0),
        (&clean[..], 9, f64::NAN),
    ] {
        let actual = try_stochrsi_from_rsi(rsi, period, workspace(rsi.len(), rsi.len() * 8), 0).unwrap();
        assert_bits(&actual, &stochrsi_from_rsi(rsi, period));
        assert!(actual[..rsi.len() - 1].iter().all(|value| value.is_nan()));
        assert_eq!(actual.last().unwrap().to_bits(), last.to_bits());
    }
}
