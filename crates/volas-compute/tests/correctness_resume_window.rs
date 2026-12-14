use volas_compute::indicators::{self, CdpLine};
use volas_compute::metadata::RecursivePpo;
use volas_compute::resume::MavpSource;
use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed};
use volas_compute::window::{EwmMetric, WindowMetric, WindowRequest};
use volas_compute::{IndicatorCodec, IndicatorKernel, write_ring_state};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, StateWorkspace};
use volas_core::{Column, DType, DataFrame, MemoryBudget, NanPolicy, ReductionOptions, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn budget() -> MemoryBudget {
    MemoryBudget::host_default()
}

fn ample_workspace() -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("resume window test", 1);
    let slot = plan.push_workspace(0, 0);
    let mut b = MemoryBudget::with_cap(Some(64 * 1024 * 1024));
    let mut scope = b.scope();
    let (admitted, ws) = plan.admit_with_conditional_workspace(&mut scope, slot).unwrap();
    admitted.finish();
    scope.commit();
    ws
}

#[test]
fn tillson_checkpoint_roundtrips_underflowing_cascade_state() {
    let b = budget();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Tillson { period: 5, vfactor: 0.7 },
        IndicatorOptions::default(),
    )
    .unwrap();
    let data = Column::f64(vec![f64::from_bits(1), 0.0, 0.0, 0.0, 0.0]);
    let ws = ample_workspace();
    let state = codec.capture(&[&data], 0, 0..5, &ws).unwrap();
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let decoded = codec.restore(&words, &b.workspace("indicator checkpoint"));
    assert!(decoded.is_ok(), "Tillson checkpoint must roundtrip: {:?}", decoded.err());
}

#[test]
fn smi_checkpoint_roundtrips_after_scale_switch() {
    let b = budget();
    let codec = IndicatorCodec::new(
        IndicatorKernel::StochasticMomentum { period: 1, smoothing: 3, signal: None },
        IndicatorOptions::default(),
    )
    .unwrap();
    let high = Column::f64(vec![5e-324, 1e308]);
    let low = Column::f64(vec![0.0, -1e308]);
    let close = Column::f64(vec![5e-324, 0.0]);
    let ws = ample_workspace();
    let state = codec.capture(&[&high, &low, &close], 0, 0..2, &ws).unwrap();
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let decoded = codec.restore(&words, &b.workspace("indicator checkpoint"));
    assert!(decoded.is_ok(), "SMI checkpoint must roundtrip: {:?}", decoded.err());
}

#[test]
fn mavp_covered_decode_state_admits_retained_prefix_memory() {
    let b = budget();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 2, matype: volas_compute::resume::MaKind::from_matype(1).unwrap() },
        IndicatorOptions::default(),
    )
    .unwrap();
    let n = 600;
    let prices = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let selectors = Column::f64(vec![2.0; n]);
    let source = MavpSource {
        prices: &prices,
        selectors: &selectors,
        coverage: 0..n,
        keep_from: 500,
    };
    let ws = ample_workspace();
    let pass = codec.capture_mavp_pass(&source, 0..n, &[], &ws).unwrap();
    let decoded = codec.restore(&pass.after, &b.workspace("indicator checkpoint"));
    assert!(
        decoded.is_ok(),
        "MAVP covered checkpoint must decode under host budget: {:?}",
        decoded.err()
    );
}

#[test]
fn window_run_frame_supports_first_and_last_on_utf8_columns() {
    let mut b = budget();
    let col = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let frame = DataFrame::new(vec!["s".into()], vec![col], None).unwrap();
    for metric in [WindowMetric::First, WindowMetric::Last] {
        let req = WindowRequest::Trailing {
            window: 2,
            min_periods: 1,
            center: false,
            metric,
            options: ReductionOptions::default(),
        };
        let out = req.run_frame(&frame, &mut b).unwrap();
        assert_eq!(out.height(), 3);
        assert_eq!(out.width(), 1);
    }
}

#[test]
fn window_peak_bytes_for_extent_does_not_overflow_on_huge_extent() {
    for metric in [WindowMetric::Median, WindowMetric::Dev] {
        let req = WindowRequest::Trailing {
            window: usize::MAX,
            min_periods: 1,
            center: false,
            metric,
            options: ReductionOptions::default(),
        };
        let peak = req.peak_bytes_for_extent(usize::MAX, DType::F64, None).unwrap();
        assert!(peak > 0);
    }
}

#[test]
fn advance_words_multi_stage_error_leaves_candidate_untouched_without_raise() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 7).unwrap()),
        IndicatorOptions { nan_policy: NanPolicy::Propagate, ..Default::default() },
    )
    .unwrap();
    let data = Column::f64(vec![1.0, 2.0, 3.0]);
    let ws = ample_workspace();
    let state = codec.capture(&[&data], 0, 0..2, &ws).unwrap();
    let width = state.word_len();
    let mut current = vec![0.0; width];
    codec.write_words(&state, &mut current).unwrap();
    // Corrupt the last word (stage 1) so stage 0 succeeds and stage 1 fails.
    current[width - 1] = f64::NAN;
    let sentinel = vec![42.5; width];
    let mut candidate = sentinel.clone();
    let res = codec.advance_scalar_words(&current, &mut candidate, 2, &[Some(3.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws);
    assert!(res.is_err());
    assert_eq!(candidate, sentinel, "candidate must remain untouched when multi-stage advance fails");
}

#[test]
fn window_run_frame_rejects_paired_metrics_on_empty_dataframe() {
    let mut b = budget();
    let empty = DataFrame::new(vec![], vec![], None).unwrap();
    for req in [
        WindowRequest::Trailing {
            window: 3, min_periods: 1, center: false, metric: WindowMetric::Corr,
            options: ReductionOptions::default(),
        },
        WindowRequest::Trailing {
            window: 3, min_periods: 1, center: false, metric: WindowMetric::Cov(1),
            options: ReductionOptions::default(),
        },
        WindowRequest::Ewm {
            alpha: 0.5, adjust: true, clock: Clock::Positions, min_periods: 1,
            metric: EwmMetric::Corr, nan_policy: NanPolicy::Propagate,
        },
        WindowRequest::Ewm {
            alpha: 0.5, adjust: true, clock: Clock::Positions, min_periods: 1,
            metric: EwmMetric::Cov { bias: false }, nan_policy: NanPolicy::Propagate,
        },
    ] {
        let err = req.run_frame(&empty, &mut b).unwrap_err();
        assert!(matches!(err, VolasError::Value(_)), "expected Value error, got {err:?}");
    }
}

#[test]
fn origin_overflow_returns_value_error_instead_of_panicking() {
    let mut b = budget();
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
    let data = Column::f64(vec![1.0, f64::NAN]);
    assert!(matches!(
        indicators::sum(&data, 2, usize::MAX, raise, &mut b),
        Err(VolasError::Value(_))
    ));
    let h = Column::f64(vec![2.0, 3.0]);
    let l = Column::f64(vec![1.0, 2.0]);
    let c = Column::f64(vec![1.5, 2.5]);
    assert!(matches!(
        indicators::cdp_from(&h, &l, &c, CdpLine::Cdp, usize::MAX, raise, &mut b),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn write_ring_state_rejects_malformed_scalar_window_with_zero_slots() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::Stochastic {
            period: 1,
            stages: [None, None],
            rsi_period: Some(2),
        },
        IndicatorOptions::default(),
    )
    .unwrap();
    let c = Column::f64(vec![9.0, 11.0]);
    let ws = ample_workspace();
    let state = codec.capture(&[&c], 0, 0..2, &ws).unwrap();
    let width = state.word_len();
    let mut words = vec![0.0; width];
    codec.write_words(&state, &mut words).unwrap();

    // Extract the valid 31-word header from node 0 of Stochastic (binding_arg(1) == 1, binding_arg(2) == 2 != 0).
    let header_len = 31;
    let layouts = [
        RingLayout { reach: 0, slots: 0, kernel_words: header_len },
        RingLayout { reach: 0, slots: 0, kernel_words: 0 },
    ];
    let seeds = [
        RingSeed { kernel: &words[..header_len], ..RingSeed::default() },
        RingSeed::default(),
    ];
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit_host("ring test", 0, required * 2).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();
    fn noop_encode(_: volas_compute::ring::RingSnapshot<'_>, _: &mut [f64]) -> volas_core::Result<()> { Ok(()) }
    let ring = RingBuffer::open(&layouts, &seeds, header_len, noop_encode, &mut reservation)
        .unwrap()
        .unwrap();
    let snap = ring.snapshot(RingRow::Last);
    let mut out = vec![0.0; header_len];
    let res = write_ring_state(snap, 0..2, &mut out);
    assert!(
        matches!(res, Err(VolasError::Value(_))),
        "malformed snapshot must return Err(Value), got {res:?}"
    );
}
