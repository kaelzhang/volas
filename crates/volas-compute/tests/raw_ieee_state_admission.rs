//! Directional family nonfinite IEEE state admission and forged-word rejection
//! through IndicatorCodec (replaces legacy raw_ieee_state_admission placeholder).

use volas_compute::metadata::DirectionalLine;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};

const SENTINEL: f64 = 12345.6789;

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("raw ieee state admission", 64);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).expect("admit workspace");
    let ws = admitted.workspace(slot).expect("workspace");
    admitted.finish();
    scope.commit();
    ws
}

fn assert_bits_opt(got: Option<f64>, want: Option<f64>, label: &str) {
    match (got, want) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "{label}: got {a:?} ({:#x}) vs want {b:?} ({:#x})",
                a.to_bits(),
                b.to_bits(),
            );
        }
        (a, b) => panic!("{label}: validity mismatch: got {a:?} vs want {b:?}"),
    }
}

fn assert_untouched(buf: &[f64], label: &str) {
    assert!(
        buf.iter().all(|&x| x.to_bits() == SENTINEL.to_bits()),
        "{label}: buffer mutated on rejected state: {buf:?}",
    );
}

#[test]
fn directional_family_raw_ieee_states_resume() {
    let h = Column::f64(vec![
        10.0,
        12.0,
        14.0,
        13.0,
        15.0,
        16.0,
        f64::INFINITY,
        17.0,
    ]);
    let l = Column::f64(vec![8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    let c = Column::f64(vec![9.0, 11.0, 13.0, 12.0, 14.0, 15.0, 15.0, 16.0]);
    let h_fin = Column::f64(vec![10.0, 12.0, 14.0, 13.0, 15.0, 16.0, 16.5, 17.0]);
    let l_neg = Column::f64(vec![
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        13.0,
        f64::NEG_INFINITY,
        15.0,
    ]);
    let from = 7usize;
    let ws = workspace(1 << 20);
    let options = IndicatorOptions::default();

    let cases: [(&str, DirectionalLine, Vec<&Column>); 7] = [
        ("plus_dm", DirectionalLine::PlusMovement, vec![&h, &l]),
        (
            "minus_dm",
            DirectionalLine::MinusMovement,
            vec![&h_fin, &l_neg],
        ),
        ("plus_di", DirectionalLine::PlusIndicator, vec![&h, &l, &c]),
        (
            "minus_di",
            DirectionalLine::MinusIndicator,
            vec![&h, &l, &c],
        ),
        ("dx", DirectionalLine::Dx, vec![&h, &l, &c]),
        ("adx", DirectionalLine::Adx, vec![&h, &l, &c]),
        ("adxr", DirectionalLine::Adxr, vec![&h, &l, &c]),
    ];

    for (name, line, inputs) in cases {
        let codec = IndicatorCodec::new(IndicatorKernel::Directional { line, period: 2 }, options)
            .expect(name);
        let mut budget = MemoryBudget::with_cap(None);
        let full = codec.column(&inputs, 0, &mut budget).expect(name);
        let head_cols: Vec<Column> = inputs
            .iter()
            .map(|col| col.slice(0, from).unwrap())
            .collect();
        let head_refs: Vec<&Column> = head_cols.iter().collect();

        // Capturing across a nonfinite bar either declines cleanly or resumes bit-identically.
        let row_vals: Vec<Option<f64>> = inputs
            .iter()
            .map(|col| col.is_valid(from).then(|| col.get_f64(from)))
            .collect();
        if let Ok(captured) = codec.capture(&head_refs, 0, 0..from, &ws) {
            let mut words = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut words).expect(name);
            let mut next = vec![SENTINEL; words.len()];
            match codec.advance_scalar_words(&words, &mut next, from, &row_vals.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws)
            {
                Ok(StepOutcome::Value(got)) => {
                    let want = full.is_valid(from).then(|| full.get_f64(from));
                    assert_bits_opt(got, want, name);
                }
                Ok(StepOutcome::RescaleDeclined) => {}
                Err(_) => {
                    assert_untouched(&next, name);
                }
            }

            // Forging negative / out-of-range / nonfinite words must be rejected without mutating `next`.
            for bad in [-1.0, f64::NAN, f64::INFINITY] {
                let mut forged = words.clone();
                if let Some(first) = forged.first_mut() {
                    *first = bad;
                }
                let mut cand = vec![SENTINEL; words.len()];
                assert!(
                    codec.restore(&forged, &budget.workspace("indicator checkpoint")).is_err(),
                    "{name}: forged header {bad} must fail restore"
                );
                assert!(
                    codec
                        .advance_scalar_words(
                            &forged,
                            &mut cand,
                            from,
                            &row_vals.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
                            Clock::Observations,
                            &ws
                        )
                        .is_err(),
                    "{name}: forged header {bad} must fail advance_words"
                );
                assert_untouched(&cand, name);
            }
        }
    }
}
