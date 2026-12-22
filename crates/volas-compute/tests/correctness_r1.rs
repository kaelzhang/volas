//! Round-1 correctness regression tests for `volas-compute` (`P2-C1`, `P2-I1`, `P2-I5`).

use volas_compute::resume::{
    CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, KernelPoints,
};
use volas_compute::window::{WindowMetric, WindowPlan, WindowRequest};
use volas_compute::{Clock, IndicatorOptions, ObsCount, RowSpan, WindowSpan};
use volas_core::budget::MemoryBudget;
use volas_core::{
    Column, NanPolicy, PhysicalRow, Reduction, ReductionOptions, Validity, VolasError,
};

fn state_word_bits(codec: &IndicatorCodec, state: &volas_compute::IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

#[test]
fn p2_c1_window_and_pipeline_copy_from_transactional_and_budgeted() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "p2_c1").unwrap();

    // Case A: Window::copy_from returning `false` must leave `dst` intact (no partial mutation / panic).
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction {
                period: 10,
                reduction: Reduction::Min,
            },
            IndicatorOptions {
                window_clock: Clock::Observations,
                ..IndicatorOptions::default()
            },
        )
        .unwrap();

        let dst_col = Column::f64(vec![10.0, 20.0]);
        let mut dst = codec.capture(&[&dst_col], 0, 0..2, &mut res).unwrap();
        let mut fresh = codec.capture(&[&dst_col], 0, 0..2, &mut res).unwrap();

        let mut src_vals = vec![0.0; 10];
        src_vals[0] = 1.0;
        let mut src_valid = vec![false; 10];
        src_valid[0] = true;
        let src_col =
            Column::f64_with(src_vals, Validity::from_valid_iter(10, src_valid).unwrap()).unwrap();
        let src = codec.capture(&[&src_col], 0, 0..10, &mut res).unwrap();

        let before_bits = state_word_bits(&codec, &dst);
        assert!(
            !dst.copy_from(&src),
            "Window::copy_from must return false when auxiliary capacity is smaller than src"
        );
        let after_bits = state_word_bits(&codec, &dst);
        assert_eq!(
            after_bits, before_bits,
            "Window::copy_from must not partially mutate dst on false"
        );

        let dst_step = codec
            .advance_row(&mut dst, 2, &[Some(5.0)], Clock::Observations, &mut res)
            .unwrap();
        let fresh_step = codec
            .advance_row(&mut fresh, 2, &[Some(5.0)], Clock::Observations, &mut res)
            .unwrap();
        assert_eq!(dst_step, fresh_step);
        assert_eq!(
            state_word_bits(&codec, &dst),
            state_word_bits(&codec, &fresh)
        );
    }

    // Case A2: Pipeline::copy_from returning `false` must not leave earlier stages partially mutated.
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::MassIndex { period: 10 },
            IndicatorOptions::default(),
        )
        .unwrap();

        let dst_high = Column::f64(vec![12.0, 14.0]);
        let dst_low = Column::f64(vec![10.0, 11.0]);
        let mut dst = codec
            .capture(&[&dst_high, &dst_low], 0, 0..2, &mut res)
            .unwrap();

        let src_high = Column::f64((0..30).map(|i| 200.0 + (i as f64) * 2.0 + 5.0).collect());
        let src_low = Column::f64((0..30).map(|i| 200.0 + (i as f64)).collect());
        let src = codec
            .capture(&[&src_high, &src_low], 0, 0..30, &mut res)
            .unwrap();

        let before_bits = state_word_bits(&codec, &dst);
        assert!(
            !dst.copy_from(&src),
            "Pipeline::copy_from must return false when a downstream window stage lacks capacity"
        );
        let after_bits = state_word_bits(&codec, &dst);
        assert_eq!(
            after_bits, before_bits,
            "Pipeline::copy_from must not partially mutate earlier stages on false"
        );
    }

    // Case B: Window::copy_from must not raise `extent` past funded capacity and bypass budgeting.
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction {
                period: 100,
                reduction: Reduction::Sum,
            },
            IndicatorOptions {
                window_clock: Clock::Observations,
                ..IndicatorOptions::default()
            },
        )
        .unwrap();

        let dst_col = Column::f64(vec![1.0, 2.0]);
        let mut dst = codec.capture(&[&dst_col], 0, 0..2, &mut res).unwrap();

        let mut src_vals = vec![0.0; 100];
        src_vals[0] = 1.0;
        let mut src_valid = vec![false; 100];
        src_valid[0] = true;
        let src_col =
            Column::f64_with(src_vals, Validity::from_valid_iter(100, src_valid).unwrap()).unwrap();
        let src = codec.capture(&[&src_col], 0, 0..100, &mut res).unwrap();

        let before_bits = state_word_bits(&codec, &dst);
        if dst.copy_from(&src) {
            let zero_budget = MemoryBudget::with_cap_and_quantum(0, 1);
            let mut zero_res = zero_budget.try_reserve(0, "p2_c1 zero cap").unwrap();
            let mut refused = false;
            for row in 100..150 {
                match codec.advance_row(
                    &mut dst,
                    row,
                    &[Some(row as f64)],
                    Clock::Observations,
                    &mut zero_res,
                ) {
                    Ok(_) => {}
                    Err(VolasError::Memory(_)) => {
                        refused = true;
                        break;
                    }
                    Err(other) => panic!("unexpected non-memory error on zero-cap growth: {other:?}"),
                }
            }
            assert!(
                refused,
                "Window::copy_from must not allow 50 unbudgeted rows of growth on a 0-cap budget"
            );
        } else {
            assert_eq!(state_word_bits(&codec, &dst), before_bits);
        }
    }
}

#[test]
fn p2_i1_window_plan_execute_on_validates_operands() {
    let budget = MemoryBudget::tracked();

    // Precision-loss check on i64 values > 2^53 with WindowMetric::Nunique.
    let big_ints = Column::i64(vec![1i64 << 53, (1i64 << 53) + 1]);
    let nunique_req = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(2)),
        min_periods: ObsCount(1),
        center: false,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };
    let res = WindowPlan::build(&nunique_req, &big_ints, None)
        .unwrap()
        .execute_on(&budget);
    assert!(
        matches!(res, Err(VolasError::PrecisionLoss(_))),
        "expected PrecisionLoss from WindowPlan::execute_on(Nunique), got {res:?}"
    );

    // NanPolicy::Raise check on valid NaN with WindowMetric::First and WindowMetric::Nunique.
    let with_nan = Column::f64(vec![1.0, f64::NAN]);
    let raise_opts = ReductionOptions {
        nan_policy: NanPolicy::Raise,
        ..ReductionOptions::default()
    };
    for metric in [WindowMetric::First, WindowMetric::Nunique] {
        let req = WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(2)),
            min_periods: ObsCount(1),
            center: false,
            metric,
            options: raise_opts,
        };
        let res = WindowPlan::build(&req, &with_nan, None)
            .unwrap()
            .execute_on(&budget);
        assert!(
            matches!(res, Err(VolasError::Value(_))),
            "expected Value error for NanPolicy::Raise on {metric:?}, got {res:?}"
        );
    }
}

#[test]
fn p2_i5_capture_and_kernel_points_error_refunds_reservation() {
    // Sub-case 1: KernelPoints::try_with_in partial allocation failure must refund `res`.
    {
        let budget = MemoryBudget::with_cap_and_quantum(128, 1);
        let mut res = budget.try_reserve(0, "p2_i5 kernel points").unwrap();
        assert!(
            KernelPoints::try_with_in(2, 1000, &mut res).is_err(),
            "expected budget refusal for 1000-word KernelPoints under 128B cap"
        );
        assert_eq!(
            res.logical_bytes(),
            0,
            "KernelPoints::try_with_in leaked logical bytes on error"
        );
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "KernelPoints::try_with_in leaked reserved bytes on error"
        );
    }

    // Sub-case 1b: small KernelPoints must fit inside a single 64 KiB quantum cap.
    {
        let budget = MemoryBudget::with_cap(65_536);
        let mut res = budget.try_reserve(0, "p2_i5 single quantum").unwrap();
        let points = KernelPoints::try_with_in(10, 100, &mut res)
            .expect("1 KiB KernelPoints must fit in single 64 KiB quantum cap");
        assert_eq!(budget.report().reserved_bytes, 65_536);
        drop((points, res));
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // Sub-case 2: TtmSqueeze capture failure under NanPolicy::Raise must refund `res`.
    {
        let valid = Validity::from_valid_iter(4, [false, true, true, true]).unwrap();
        let high = Column::f64_with(vec![0.0, 1.0, f64::INFINITY, 2.0], valid.clone()).unwrap();
        let low = Column::f64_with(vec![0.0, 1.0, f64::INFINITY, 2.0], valid.clone()).unwrap();
        let close = Column::f64_with(vec![0.0, 1.0, 1.0, 2.0], valid).unwrap();

        let codec = IndicatorCodec::new(
            IndicatorKernel::TtmSqueeze {
                period: 2,
                bb_mult: 2.0,
                kc_mult: 1.5,
                on: true,
            },
            IndicatorOptions {
                nan_policy: NanPolicy::Raise,
                ..IndicatorOptions::default()
            },
        )
        .unwrap();

        let cols = [&high, &low, &close];
        let plan = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput {
                    columns: &cols,
                    origin: PhysicalRow(0),
                },
                rows: PhysicalRow(0)..PhysicalRow(4),
                marks: &[],
                initial: None,
            })
            .unwrap();

        let budget = MemoryBudget::with_cap_and_quantum(1 << 20, 1);
        let mut res = budget.try_reserve(0, "p2_i5 ttm squeeze").unwrap();
        assert!(
            plan.capture(&mut res).is_err(),
            "expected NanPolicy::Raise error on TtmSqueeze with Inf - Inf"
        );
        assert_eq!(
            res.logical_bytes(),
            0,
            "CapturePlan::capture(TtmSqueeze) leaked logical bytes on error"
        );
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "CapturePlan::capture(TtmSqueeze) leaked reserved bytes on error"
        );
    }
}
