use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Column, MemoryBudget, Reduction, ReductionOptions};
use volas_compute::{Clock, IndicatorOptions};

fn admitted_math(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("indicator test workspace", 128);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    workspace
}

#[test]
fn window_reduction_corr_and_cov_match_batch_for_small_and_cross_scale_inputs() {
    let workspace = admitted_math(1 << 22);
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions::default();

    let small_scale = 2.0_f64.powi(-600);
    let large_scale = 2.0_f64.powi(400);
    let sub_scale = 2.0_f64.powi(-520);

    let small: Vec<f64> = (1..=5).map(|i| i as f64 * small_scale).collect();
    let large: Vec<f64> = (1..=5).map(|i| i as f64 * large_scale).collect();
    let sub: Vec<f64> = (1..=5).map(|i| i as f64 * sub_scale).collect();
    let near_orth_x = vec![1.0, -1.0, 2.0_f64.powi(-520), -2.0_f64.powi(-520), 1.0];
    let near_orth_y = vec![1.0, 1.0, 2.0_f64.powi(-520), -2.0_f64.powi(-520), 1.0];

    // Small normal and cross-scale correlation: must recover 1.0 instead of NaN.
    for (x_vals, y_vals) in [(&small, &small), (&small, &large)] {
        let x = Column::f64(x_vals.clone());
        let y = Column::f64(y_vals.clone());
        let period = 3;
        let batch = WindowRequest::Trailing {
            window: period,
            min_periods: period,
            center: false,
            metric: WindowMetric::Corr,
            options: ReductionOptions::default(),
        }
        .run(&x, Some(&y), &mut budget)
        .unwrap();

        for kernel in [
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Corr },
            IndicatorKernel::Correlation { period },
        ] {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            let col = codec.column(&[&x, &y], 0, &mut budget).unwrap();
            for row in 0..x.len() {
                assert_eq!(col.is_valid(row), batch.is_valid(row), "corr validity at row {row}");
                if batch.is_valid(row) {
                    assert_eq!(col.get_f64(row).to_bits(), 1.0_f64.to_bits(), "corr value at row {row}");
                    assert_eq!(col.get_f64(row).to_bits(), batch.get_f64(row).to_bits(), "corr bits at row {row}");
                }
            }
            let state = codec.capture(&[&x, &y], 0, 0..4, &workspace).unwrap();
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut words).unwrap();
            let mut restored = codec.restore(&words, &workspace).unwrap();
            let StepOutcome::Value(Some(next)) = codec
                .advance_row(&mut restored, 4, &[Some(x_vals[4]), Some(y_vals[4])], Clock::Observations, &workspace)
                .unwrap()
            else {
                panic!("expected numeric value at row 4");
            };
            assert_eq!(next.to_bits(), batch.get_f64(4).to_bits());
        }
    }

    // Subnormal product covariance: must preserve subnormal precision and match batch bits.
    let x_sub = Column::f64(sub.clone());
    let y_sub = Column::f64(sub.clone());
    for ddof in [0usize, 1] {
        let period = 3;
        let batch = WindowRequest::Trailing {
            window: period,
            min_periods: period,
            center: false,
            metric: WindowMetric::Cov(ddof),
            options: ReductionOptions::default(),
        }
        .run(&x_sub, Some(&y_sub), &mut budget)
        .unwrap();
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Cov { ddof } },
            options,
        )
        .unwrap();
        let col = codec.column(&[&x_sub, &y_sub], 0, &mut budget).unwrap();
        for row in 0..x_sub.len() {
            assert_eq!(col.is_valid(row), batch.is_valid(row), "cov ddof={ddof} validity at row {row}");
            if batch.is_valid(row) {
                assert_eq!(col.get_f64(row).to_bits(), batch.get_f64(row).to_bits(), "cov ddof={ddof} bits at row {row}");
                if ddof == 1 {
                    assert_eq!(col.get_f64(row).to_bits(), 2.0_f64.powi(-1040).to_bits());
                }
            }
        }
        let state = codec.capture(&[&x_sub, &y_sub], 0, 0..4, &workspace).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let mut restored = codec.restore(&words, &workspace).unwrap();
        let StepOutcome::Value(Some(next)) = codec
            .advance_row(&mut restored, 4, &[Some(sub[4]), Some(sub[4])], Clock::Observations, &workspace)
            .unwrap()
        else {
            panic!("expected numeric value at row 4");
        };
        assert_eq!(next.to_bits(), batch.get_f64(4).to_bits());
    }

    // Trusted variances with underflowing cross product: must recover exact non-zero correlation.
    let x_orth = Column::f64(near_orth_x);
    let y_orth = Column::f64(near_orth_y);
    let batch_orth = WindowRequest::Trailing {
        window: 4,
        min_periods: 4,
        center: false,
        metric: WindowMetric::Corr,
        options: ReductionOptions::default(),
    }
    .run(&x_orth, Some(&y_orth), &mut budget)
    .unwrap();
    assert!(batch_orth.get_f64(3) > 0.0);
    for kernel in [
        IndicatorKernel::WindowReduction { period: 4, reduction: Reduction::Corr },
        IndicatorKernel::Correlation { period: 4 },
    ] {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let col = codec.column(&[&x_orth, &y_orth], 0, &mut budget).unwrap();
        assert_eq!(col.get_f64(3).to_bits(), batch_orth.get_f64(3).to_bits());
    }
}
