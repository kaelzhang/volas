use crate::{indicators as prod, raw::indicators as raw, IndicatorCodec, IndicatorKernel};
use crate::raw::indicators::test_support::{budget as host_budget, col, prop_options, values as col_values};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::{Reduction, VolasError};
use crate::{Clock, IndicatorOptions};

fn encode_words(codec: &IndicatorCodec, state: &crate::IndicatorState) -> Vec<f64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words
}

fn workspace(cap: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("kernel recovery", 1);
    let slot = plan.push_workspace(0, 0);
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let mut scope = budget.scope();
    let (admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, slot).unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

fn check_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(), "row {row}");
    }
}

#[test]
fn restoring_a_window_pass_reports_refusal_and_captures_points() {
    let prices = (0..72).map(|i| 2.0_f64.powi(-1020 + (i % 35) * 60)).collect::<Vec<_>>();
    let period = 36;
    let rows = prices.len();
    let result_bytes = rows as u128 * size_of::<f64>() as u128;
    let pc = col(&prices);
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum },
        prop_options(),
    ).unwrap();
    let expected = col_values(codec.column(&[&pc], 0, &mut host_budget()).unwrap());

    let tight = workspace(result_bytes as u64 + 512);
    assert!(matches!(codec.capture_pass(&[&pc], 0, 0..rows, &[period], &tight), Err(VolasError::Memory(_))));

    let ample = workspace(1 << 20);
    let capture = codec.capture_pass(&[&pc], 0, 0..rows, &[period], &ample).unwrap();
    check_bits(&col_values(capture.values), &expected);
    assert!(capture.points.iter().any(|(end, _)| end == period));
}

#[test]
fn cmf_step_reports_memory_separately_from_state_decline() {
    let high = [2.0; 4];
    let low = [0.0; 4];
    let close = [0.5, 1.25, 1.5, 0.5];
    let volume = [f64::MAX; 4];
    let period = 3;
    let row = 2;
    let cols = [col(&high), col(&low), col(&close), col(&volume)];
    let refs = [&cols[0], &cols[1], &cols[2], &cols[3]];
    let codec = IndicatorCodec::new(IndicatorKernel::ChaikinMoneyFlow { period }, prop_options()).unwrap();
    let ample = workspace(1 << 20);
    let mut state = codec.capture(&refs, 0, 0..row, &ample).unwrap();
    let short = workspace(512);
    let bar = [Some(high[row]), Some(low[row]), Some(close[row]), Some(volume[row])];
    assert!(matches!(codec.advance_row(&mut state, row, &bar, Clock::Observations, &short), Err(VolasError::Memory(_))));
    assert!(matches!(codec.restore(&[], &short), Err(VolasError::Value(_))));

    let actual = super::unwrap_step(
        codec.advance_row(&mut state, row, &bar, Clock::Observations, &ample).unwrap(),
    ).unwrap();
    let expected = col_values(prod::cmf(&cols[0], &cols[1], &cols[2], &cols[3], period, 0, prop_options(), &mut host_budget()).unwrap());
    assert_eq!(actual.to_bits(), expected[row].to_bits());
}

#[test]
fn ordinary_warmup_can_publish_missing_values_and_terminal_states() {
    let close = [1.0, 2.0, 1.0, 2.0];
    let volume = [1.0; 4];
    let cc = col(&close);
    let vc = col(&volume);
    let codec = IndicatorCodec::new(IndicatorKernel::VolumeRatio { period: 3 }, prop_options()).unwrap();
    let captured = codec.capture_pass(&[&cc, &vc], 0, 0..4, &[], &workspace(1 << 20)).unwrap();
    let vals = col_values(captured.values);
    assert!(vals[..3].iter().all(|value| value.is_nan()));
    assert!(vals[3].is_finite());
    let expected = col_values(prod::vr(&cc, &vc, 3, 0, prop_options(), &mut host_budget()).unwrap());
    check_bits(&vals, &expected);
    assert!(!captured.after.is_empty());
}

#[test]
fn cmf_partial_window_admits_the_money_flow_term_before_publishing() {
    let high = [f64::MAX; 2];
    let low = [-f64::MAX; 2];
    let close = [1.0; 2];
    let volume = [f64::MAX; 2];
    let period = 2;
    let cols = [col(&high), col(&low), col(&close), col(&volume)];
    let refs = [&cols[0], &cols[1], &cols[2], &cols[3]];
    let codec = IndicatorCodec::new(IndicatorKernel::ChaikinMoneyFlow { period }, prop_options()).unwrap();
    let ample = workspace(1 << 20);
    let mut state = codec.capture(&refs, 0, 0..0, &ample).unwrap();
    let bar0 = [Some(high[0]), Some(low[0]), Some(close[0]), Some(volume[0])];
    assert!(matches!(codec.advance_row(&mut state, 0, &bar0, Clock::Observations, &workspace(0)), Err(VolasError::Memory(_))));
    assert!(super::unwrap_step(codec.advance_row(&mut state, 0, &bar0, Clock::Observations, &ample).unwrap()).is_none());
    let reference = codec.capture(&refs, 0, 0..1, &ample).unwrap();
    check_bits(&encode_words(&codec, &state), &encode_words(&codec, &reference));

    // Three structural columns fit, and no full window reaches the ratio ring.
    let cap = 3 * high.len() as u64 * size_of::<f64>() as u64;
    let output = prod::cmf(&cols[0], &cols[1], &cols[2], &cols[3], period + 1, 0, prop_options(), &mut MemoryBudget::with_cap(Some(cap)));
    assert!(matches!(output, Err(VolasError::Memory(_))));
}

#[test]
fn vr_step_admits_its_sma_recovery_before_publishing() {
    let close = [0.0, 1.0, 0.0, 0.0, 1.0];
    let volume = [0.0, f64::MAX, f64::MAX / 4.0, f64::MAX / 4.0, f64::MAX];
    let period = 4;
    let row = 4;
    let cc = col(&close);
    let vc = col(&volume);
    let codec = IndicatorCodec::new(IndicatorKernel::VolumeRatio { period }, prop_options()).unwrap();
    let ample = workspace(1 << 20);
    let mut state = codec.capture(&[&cc, &vc], 0, 0..row, &ample).unwrap();
    let bar = [Some(close[row]), Some(volume[row])];
    assert!(matches!(codec.advance_row(&mut state, row, &bar, Clock::Observations, &workspace(0)), Err(VolasError::Memory(_))));
    let actual = super::unwrap_step(
        codec.advance_row(&mut state, row, &bar, Clock::Observations, &ample).unwrap(),
    ).unwrap();
    let expected = col_values(prod::vr(&cc, &vc, period, 0, prop_options(), &mut host_budget()).unwrap());
    assert!(expected[row].is_finite());
    assert_eq!(actual.to_bits(), expected[row].to_bits());
}

#[test]
fn window_admission_prices_scratch_before_learning_float_facts() {
    use crate::window::{WindowMetric, WindowRequest};
    use volas_core::{Column, NanPolicy, ReductionOptions};

    let request = |min_periods| WindowRequest::Trailing {
        window: 32,
        min_periods,
        center: false,
        metric: WindowMetric::Median,
        options: ReductionOptions { nan_policy: NanPolicy::Raise, ..Default::default() },
    };
    let quote = request(2).peak_bytes(&Column::f64(vec![1.0; 64]), None).unwrap();
    let source = Column::f64(vec![f64::NAN; 64]);
    assert!(source.known_input_fact().is_none());
    let mut budget = MemoryBudget::with_cap(Some(u64::try_from(quote - 1).unwrap()));
    assert!(matches!(request(33).run(&source, None, &mut budget), Err(VolasError::Value(_))));
    assert!(matches!(request(2).run(&source, None, &mut budget), Err(VolasError::Memory(_))));
    assert!(source.known_input_fact().is_none());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn promoted_sum_and_variance_boxes_stay_charged_until_drop() {
    use volas_numeric::{SpillBudget, SpillExhausted};
    use volas_numeric::wide::WideExpansion;
    use volas_numeric::window::{SlidingSumState, UnanchoredVariance};

    let values = [f64::from_bits(1), f64::MAX];
    let row = |i| values[i];
    let box_bytes = size_of::<WideExpansion<'_>>() as u128;
    let budget = SpillBudget::new(box_bytes - 1);
    let mut sum = SlidingSumState::with_budget(Some(&budget));
    assert_eq!(sum.try_step(1, 2, 2, &row), Err(SpillExhausted));
    assert_eq!(budget.live_bytes(), 0);
    budget.set_limit(box_bytes).unwrap();
    sum.try_step(1, 2, 2, &row).unwrap();
    assert_eq!(budget.live_bytes(), box_bytes);
    drop(sum);
    assert_eq!(budget.live_bytes(), 0);

    let mut variance = UnanchoredVariance::with_budget(Some(&budget));
    budget.set_limit(2 * box_bytes - 1).unwrap();
    assert_eq!(variance.try_advance(1, 2, 2, &row), Err(SpillExhausted));
    assert_eq!(budget.live_bytes(), 0);
    assert_eq!(variance.count(), 0);
    budget.set_limit(2 * box_bytes).unwrap();
    variance.try_advance(1, 2, 2, &row).unwrap();
    assert_eq!(budget.live_bytes(), 2 * box_bytes);
    drop(variance);
    assert_eq!(budget.live_bytes(), 0);
}

fn minimal_admitted_cap(
    mut run: impl FnMut(&mut MemoryBudget) -> volas_core::Result<volas_core::Column>,
) -> u64 {
    let (mut low, mut high) = (0u64, 64 * 1024);
    assert!(run(&mut MemoryBudget::with_cap(Some(high))).is_ok());
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if run(&mut MemoryBudget::with_cap(Some(mid))).is_ok() {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

#[test]
fn mavp_dense_wma_and_sma_recovery_respect_request_budget() {
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::Column;

    let base: Vec<f64> = (-1000..=1000)
        .step_by(71)
        .map(|exp| 2.0_f64.powi(exp))
        .chain([f64::MAX, f64::MAX])
        .collect();
    let period = base.len();
    let mut input = base;
    input.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);
    let ordinary = Column::f64(vec![1.0; input.len()]);
    let spanning = Column::f64(input.clone());
    let selectors = Column::f64(vec![period as f64; input.len()]);

    for matype in [2, 0] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Mavp { min_period: period - 1, max_period: period, matype: crate::raw::indicators::MaKind::from_matype(matype).unwrap() },
            IndicatorOptions::default(),
        )
        .unwrap();
        let cap = minimal_admitted_cap(|budget| codec.column(&[&ordinary, &selectors], 0, budget));
        let mut tight = MemoryBudget::with_cap(Some(cap));
        assert!(
            matches!(codec.column(&[&spanning, &selectors], 0, &mut tight), Err(VolasError::Memory(_))),
            "MAVP matype {matype} recovery must fail under tight budget {cap}"
        );
        assert_eq!(tight.committed(), 0);

        let output = codec
            .column(&[&spanning, &selectors], 0, &mut MemoryBudget::with_cap(Some(64 * 1024)))
            .unwrap();
        let expected = col_values(
            IndicatorCodec::new(
                IndicatorKernel::MovingAverage(raw::MaStage::new(period, matype).unwrap()),
                IndicatorOptions::default(),
            ).unwrap().column(&[&spanning], 0, &mut MemoryBudget::host_default()).unwrap(),
        );
        assert_eq!(output.null_count(), period - 1);
        check_bits(&output.as_f64().unwrap()[period - 1..], &expected[period - 1..]);
    }
}

#[test]
fn dense_sma_and_vr_recovery_respect_request_budget() {
    use crate::{indicators, kernels};
    use volas_core::Column;

    let base: Vec<f64> = (-1000..=1000)
        .step_by(71)
        .map(|exp| 2.0_f64.powi(exp))
        .chain([f64::MAX, f64::MAX])
        .collect();
    let period = base.len();
    let mut input = base.clone();
    input.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);

    let out_of_band_exact = Column::f64(vec![2.0_f64.powi(1000); input.len()]);
    let spanning = Column::f64(input.clone());
    let sma_cap = minimal_admitted_cap(|budget| {
        kernels::sma(&out_of_band_exact, period, 0, IndicatorOptions::default(), budget)
    });
    let mut tight = MemoryBudget::with_cap(Some(sma_cap));
    assert!(matches!(
        kernels::sma(&spanning, period, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    let sma_out = kernels::sma(
        &spanning, period, 0, IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(64 * 1024)),
    )
    .unwrap();
    let expected_sma = col_values(
        IndicatorCodec::new(
            IndicatorKernel::MovingAverage(raw::MaStage::new(period, 0).unwrap()),
            IndicatorOptions::default(),
        ).unwrap().column(&[&spanning], 0, &mut MemoryBudget::host_default()).unwrap(),
    );
    assert_eq!(sma_out.null_count(), period - 1);
    check_bits(&sma_out.as_f64().unwrap()[period - 1..], &expected_sma[period - 1..]);

    let close_vals: Vec<f64> = (1..=input.len()).map(|i| i as f64).collect();
    let close = Column::f64(close_vals.clone());
    let ordinary_vol = Column::f64(vec![1.0; input.len()]);
    let mut spanning_vol_vals = base;
    spanning_vol_vals.extend([1.0, 2.0, 3.0, 4.0]);
    let spanning_vol = Column::f64(spanning_vol_vals.clone());
    let vr_cap = minimal_admitted_cap(|budget| {
        indicators::vr(&close, &ordinary_vol, period, 0, IndicatorOptions::default(), budget)
    });
    let mut tight = MemoryBudget::with_cap(Some(vr_cap));
    assert!(matches!(
        indicators::vr(&close, &spanning_vol, period, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    let vr_out = indicators::vr(
        &close, &spanning_vol, period, 0, IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(64 * 1024)),
    )
    .unwrap();
    let expected_vr = col_values(
        IndicatorCodec::new(IndicatorKernel::VolumeRatio { period }, IndicatorOptions::default())
            .unwrap().column(&[&close, &spanning_vol], 0, &mut MemoryBudget::host_default()).unwrap(),
    );
    assert_eq!(vr_out.null_count(), period);
    check_bits(&vr_out.as_f64().unwrap()[period..], &expected_vr[period..]);
}

#[test]
fn batch_entries_cmf_and_cci_non_dense_recovery_respect_request_budget() {
    use crate::indicators;
    use volas_core::Column;

    let base: Vec<f64> = (-1000..=1000)
        .step_by(71)
        .map(|exp| 2.0_f64.powi(exp))
        .chain([f64::MAX, f64::MAX])
        .collect();
    let period = base.len();
    let len = period + 4;

    let high = Column::f64(vec![2.0; len]);
    let low = Column::f64(vec![1.0; len]);
    let close = Column::f64(vec![1.5; len]);
    let ordinary_vol = Column::f64(vec![1.0; len]);
    let mut spanning_vol_vals = base.clone();
    spanning_vol_vals.extend([1.0, 2.0, 3.0, 4.0]);
    let spanning_vol = Column::f64(spanning_vol_vals.clone());
    let cmf_cap = minimal_admitted_cap(|budget| {
        indicators::cmf(&high, &low, &close, &ordinary_vol, period, 0, IndicatorOptions::default(), budget)
    });
    let mut tight = MemoryBudget::with_cap(Some(cmf_cap));
    assert!(matches!(
        indicators::cmf(&high, &low, &close, &spanning_vol, period, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    let cmf_out = indicators::cmf(
        &high, &low, &close, &spanning_vol, period, 0, IndicatorOptions::default(),
        &mut MemoryBudget::with_cap(Some(64 * 1024)),
    )
    .unwrap();
    let expected_cmf = col_values(
        IndicatorCodec::new(IndicatorKernel::ChaikinMoneyFlow { period }, IndicatorOptions::default())
            .unwrap().column(&[&high, &low, &close, &spanning_vol], 0, &mut MemoryBudget::host_default()).unwrap(),
    );
    check_bits(&cmf_out.as_f64().unwrap()[period - 1..], &expected_cmf[period - 1..]);

    let mut ordinary_nan_vals = vec![f64::NAN];
    ordinary_nan_vals.extend(vec![1.0; len]);
    let ordinary_nan = Column::f64(ordinary_nan_vals);
    let mut spanning_nan_vals = vec![f64::NAN];
    spanning_nan_vals.extend(base);
    spanning_nan_vals.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);
    let spanning_nan = Column::f64(spanning_nan_vals);
    let cci_cap = minimal_admitted_cap(|budget| {
        indicators::cci(
            &ordinary_nan, &ordinary_nan, &ordinary_nan, period, 0, IndicatorOptions::default(), budget,
        )
    });
    let mut tight = MemoryBudget::with_cap(Some(cci_cap));
    assert!(matches!(
        indicators::cci(
            &spanning_nan, &spanning_nan, &spanning_nan, period, 0, IndicatorOptions::default(), &mut tight,
        ),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::cci(
        &spanning_nan, &spanning_nan, &spanning_nan, period, 0, IndicatorOptions::default(),
        &mut MemoryBudget::with_cap(Some(64 * 1024)),
    )
    .is_ok());
}

#[test]
fn moving_average_difference_dense_recovery_respects_request_budget() {
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::Column;

    // Wide exponent span exceeding Partials::INLINE (16 * 53 = 848 bits) so exact
    // recovery spills beyond inline stack storage and must respect the request budget.
    let base: Vec<f64> = (-1000..=1000)
        .step_by(71)
        .map(|exp| 2.0_f64.powi(exp))
        .chain([f64::MAX, f64::MAX])
        .collect();
    let slow_period = base.len();
    let fast_period = slow_period - 2;
    let mut input = base;
    input.extend([-f64::MAX, -f64::MAX, 0.0, 1.0]);
    let ordinary = Column::f64(vec![1.0; input.len()]);
    let spanning = Column::f64(input);

    for matype in [2usize, 5, 0] {
        // Pair a finite MA with a recursive EMA so the kernel stays MovingAverageDifference
        // (and runs contiguous_difference -> admitted_generic_ma) instead of folding into
        // FiniteComposition.
        let fast = raw::MaStage::new(fast_period, matype).unwrap();
        let slow = raw::MaStage::ema(slow_period);
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverageDifference { fast, slow, signal: None, histogram: false },
            IndicatorOptions::default(),
        )
        .unwrap();
        let cap = minimal_admitted_cap(|budget| codec.column(&[&ordinary], 0, budget));
        let mut under = MemoryBudget::with_cap(Some(cap - 1));
        assert!(
            matches!(codec.column(&[&ordinary], 0, &mut under), Err(VolasError::Memory(_))),
            "MovingAverageDifference matype {matype} dense path must fail below cap {cap}"
        );
        assert_eq!(under.committed(), 0);
        let mut tight = MemoryBudget::with_cap(Some(cap));
        assert!(
            matches!(codec.column(&[&spanning], 0, &mut tight), Err(VolasError::Memory(_))),
            "MovingAverageDifference matype {matype} recovery must fail under tight budget {cap}"
        );
        assert_eq!(tight.committed(), 0);

        let ample = codec
            .column(&[&spanning], 0, &mut MemoryBudget::with_cap(Some(128 * 1024)))
            .unwrap();
        assert_eq!(ample.len(), spanning.len());
    }
}

#[test]
fn mfi_dense_nonfinite_and_wide_recovery_respect_request_budget() {
    use crate::indicators;
    use volas_core::Column;

    let period = 20;
    let n = 28;
    let ord_h = Column::f64((0..n).map(|i| 102.0 + i as f64).collect());
    let ord_l = Column::f64((0..n).map(|i| 98.0 + i as f64).collect());
    let ord_c = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let ord_v = Column::f64(vec![10.0; n]);

    // First bar negative forces mfi_nonfinite; 20 distinct wide exponents force
    // SlidingWideSums to spill past Partials::INLINE (16 words = 512 B > 320 B ring).
    let mut span_h = vec![-1.0];
    let mut span_l = vec![-1.0];
    let mut span_c = vec![-1.0];
    for i in 1..n {
        let val = 2.0_f64.powi(-950 + ((i - 1) % 20) as i32 * 100);
        span_h.push(val);
        span_l.push(val);
        span_c.push(val);
    }
    let span_v = vec![1.0; n];
    let sh = Column::f64(span_h.clone());
    let sl = Column::f64(span_l.clone());
    let sc = Column::f64(span_c.clone());
    let sv = Column::f64(span_v.clone());

    let cap = minimal_admitted_cap(|budget| {
        indicators::mfi(&ord_h, &ord_l, &ord_c, &ord_v, period, 0, IndicatorOptions::default(), budget)
    });
    let mut under = MemoryBudget::with_cap(Some(cap - 1));
    assert!(matches!(
        indicators::mfi(&ord_h, &ord_l, &ord_c, &ord_v, period, 0, IndicatorOptions::default(), &mut under),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(under.committed(), 0);

    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(
        indicators::mfi(&sh, &sl, &sc, &sv, period, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    let ample = indicators::mfi(
        &sh, &sl, &sc, &sv, period, 0, IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(128 * 1024)),
    )
    .unwrap();
    let expected = col_values(
        IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period }, IndicatorOptions::default())
            .unwrap().column(&[&sh, &sl, &sc, &sv], 0, &mut MemoryBudget::host_default()).unwrap(),
    );
    assert!((0..period).all(|row| !ample.is_valid(row)));
    assert!((period..n).all(|row| ample.is_valid(row)));
    check_bits(&ample.as_f64().unwrap()[period..], &expected[period..]);
}

#[test]
fn ultosc_and_imi_wide_recovery_respect_request_budget() {
    use crate::indicators;
    use volas_core::Column;

    let n = 30;
    let ord_h = Column::f64(vec![102.0; n]);
    let ord_l = Column::f64(vec![98.0; n]);
    let ord_c = Column::f64(vec![100.0; n]);

    let span_vals: Vec<f64> = (0..n).map(|i| 2.0_f64.powi(-950 + (i % 22) as i32 * 90)).collect();
    let zero = Column::f64(vec![0.0; n]);
    let span = Column::f64(span_vals);

    let ultosc_cap = minimal_admitted_cap(|budget| {
        indicators::ultosc(&ord_h, &ord_l, &ord_c, 18, 20, 22, 0, IndicatorOptions::default(), budget)
    });
    let mut tight = MemoryBudget::with_cap(Some(ultosc_cap));
    assert!(matches!(
        indicators::ultosc(&span, &zero, &span, 18, 20, 22, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::ultosc(
        &span, &zero, &span, 18, 20, 22, 0, IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(128 * 1024)),
    )
    .is_ok());

    let imi_n = 24;
    let imi_ord_o = Column::f64(vec![100.0; imi_n]);
    let imi_ord_c = Column::f64(vec![101.0; imi_n]);
    let imi_zero = Column::f64(vec![0.0; imi_n]);
    let imi_span = Column::f64((0..imi_n).map(|i| 2.0_f64.powi(-950 + (i % 20) as i32 * 100)).collect());
    let imi_cap = minimal_admitted_cap(|budget| {
        indicators::imi(&imi_ord_o, &imi_ord_c, 20, 0, IndicatorOptions::default(), budget)
    });
    let mut tight = MemoryBudget::with_cap(Some(imi_cap));
    assert!(matches!(
        indicators::imi(&imi_zero, &imi_span, 20, 0, IndicatorOptions::default(), &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::imi(
        &imi_zero, &imi_span, 20, 0, IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(128 * 1024)),
    )
    .is_ok());
}

#[test]
fn group_wide_ring_recoveries_respect_request_budget() {
    use crate::indicators;
    use volas_core::Column;

    let n = 32;
    let period = 20;
    let ord_h = Column::f64(vec![102.0; n]);
    let ord_l = Column::f64(vec![98.0; n]);
    let ord_c = Column::f64(vec![100.0; n]);
    let ord_o = Column::f64(vec![99.0; n]);

    let hi_max = Column::f64(vec![1e308; n]);
    let lo_neg = Column::f64(vec![-1e308; n]);
    let opts = IndicatorOptions::default();

    // Vortex
    let cap = minimal_admitted_cap(|b| indicators::vortex(&ord_h, &ord_l, &ord_c, period, true, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(indicators::vortex(&hi_max, &lo_neg, &hi_max, period, true, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::vortex(&hi_max, &lo_neg, &hi_max, period, true, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());

    // BRAR AR & BR
    let cap = minimal_admitted_cap(|b| indicators::brar_ar(&ord_o, &ord_h, &ord_l, period, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(indicators::brar_ar(&lo_neg, &hi_max, &lo_neg, period, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::brar_ar(&lo_neg, &hi_max, &lo_neg, period, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());

    let cap = minimal_admitted_cap(|b| indicators::brar_br(&ord_h, &ord_l, &ord_c, period, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(indicators::brar_br(&hi_max, &lo_neg, &lo_neg, period, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::brar_br(&hi_max, &lo_neg, &lo_neg, period, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());

    // CHOP
    let cap = minimal_admitted_cap(|b| indicators::chop(&ord_h, &ord_l, &ord_c, period, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(indicators::chop(&hi_max, &lo_neg, &hi_max, period, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::chop(&hi_max, &lo_neg, &hi_max, period, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());

    // TTM Squeeze momentum & on (use period = 12 so lookback 2*12-2 = 22 < n = 32)
    let sq_period = 12;
    let cap = minimal_admitted_cap(|b| indicators::ttm_squeeze_momentum(&ord_h, &ord_l, &ord_c, sq_period, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    // A flat extreme window fits the same inline expansion as an ordinary one.
    // Isolated exponents keep more independent terms live in the exact fit.
    let spread = Column::f64((0..n).map(|i| 2.0_f64.powi(1020 - 64 * (i % 23) as i32)).collect());
    assert!(matches!(indicators::ttm_squeeze_momentum(&hi_max, &lo_neg, &spread, sq_period, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::ttm_squeeze_momentum(&hi_max, &lo_neg, &spread, sq_period, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());
    assert!(indicators::ttm_squeeze_momentum(&hi_max, &lo_neg, &hi_max, sq_period, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());

    let cap = minimal_admitted_cap(|b| indicators::ttm_squeeze_on(&ord_h, &ord_l, &ord_c, period, 2.0, 1.5, 0, opts, b));
    let mut tight = MemoryBudget::with_cap(Some(cap));
    assert!(matches!(indicators::ttm_squeeze_on(&hi_max, &lo_neg, &hi_max, period, 2.0, 1.5, 0, opts, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    assert!(indicators::ttm_squeeze_on(&hi_max, &lo_neg, &hi_max, period, 2.0, 1.5, 0, opts, &mut MemoryBudget::with_cap(Some(128 * 1024))).is_ok());
}

#[test]
fn pass_output_respects_workspace_cap() {
    let data: Vec<f64> = (1..=32).map(|i| 10.0 + i as f64).collect();
    let other: Vec<f64> = (1..=32).map(|i| 20.0 + (i * 3 % 11) as f64).collect();
    let tight = || workspace(16);

    assert!(matches!(
        raw::linreg_pass_with(&data, 4, raw::LinregLine::Value, false, &tight()),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::raw::kernels::rolling_population_deviation(&data, 4, &tight()),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::indicators::correl(
            &volas_core::Column::f64(data.clone()),
            &volas_core::Column::f64(other.clone()),
            4,
            0,
            crate::IndicatorOptions::default(),
            &mut volas_core::MemoryBudget::with_cap(Some(1)),
        ),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        raw::beta_pass(&data, &other, 4, 0, &tight()),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        raw::wma_pass(&data, 4, &tight()),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn squeeze_selected_residuals_respect_workspace_cap() {
    let len = 32usize;
    let period = 4usize;
    let high: Vec<f64> = (0..len).map(|i| 105.0 + i as f64).collect();
    let low: Vec<f64> = (0..len).map(|i| 95.0 + i as f64).collect();
    let close: Vec<f64> = (0..len).map(|i| 100.0 + i as f64).collect();
    let positions: Vec<usize> = (0..len).map(|i| i * 2).collect();
    let scatter = |source: &[f64]| {
        let mut values = vec![0.0; 2 * len];
        for (&row, &value) in positions.iter().zip(source) {
            values[row] = value;
        }
        let validity = volas_core::Validity::from_valid_iter(2 * len, (0..2 * len).map(|row| row % 2 == 0)).unwrap();
        volas_core::Column::f64_with(values, validity).unwrap()
    };
    let selected = [scatter(&high), scatter(&low), scatter(&close)];
    let gathered = selected.each_ref().map(|column| {
        positions.iter().map(|&row| {
            assert!(column.is_valid(row));
            column.get_f64(row)
        }).collect::<Vec<_>>()
    });
    let bars = gathered.each_ref().map(Vec::as_slice);
    let cap = (3 * len * size_of::<f64>() + 16) as u64;
    let budget = MemoryBudget::with_cap(Some(cap));
    let tight = budget.workspace("selected Squeeze residuals");
    // Both extrema fit under the same headroom before residual admission begins.
    let high_max = crate::raw::kernels::rolling_max_in(bars[0], period, &tight).unwrap();
    let low_min = crate::raw::kernels::rolling_min_in(bars[1], period,
        &tight.with_resident(high_max.capacity() as u128 * 8)).unwrap();
    let resident = (high_max.capacity() + low_min.capacity()) as u128 * 8;
    tight.check(len, resident + len as u128 * 8).unwrap();
    drop((high_max, low_min));
    let error = raw::ttm_squeeze_momentum_with_workspace(bars, period, &tight).unwrap_err();
    assert!(matches!(error, VolasError::Memory(message) if message == format!("cannot reserve {period} selected Squeeze residuals: exceeds the memory budget of {cap} bytes")));
    assert_eq!(budget.committed(), 0);

    let expected = raw::ttm_squeeze_momentum_with_workspace(bars, period, &workspace(1 << 20)).unwrap();
    assert!(expected[2 * (period - 1)..].iter().all(|value| value.is_finite()));
    let output = crate::indicators::ttm_squeeze_momentum(
        &selected[0], &selected[1], &selected[2], period, 0,
        crate::IndicatorOptions::default(), &mut MemoryBudget::with_cap(Some(1 << 20)),
    ).unwrap();
    for (observation, (&row, &value)) in positions.iter().zip(&expected).enumerate() {
        assert!(!output.is_valid(row + 1));
        if observation >= 2 * (period - 1) {
            assert!(output.is_valid(row));
            assert_eq!(output.get_f64(row).to_bits(), value.to_bits());
        }
    }
}

#[test]
fn van_herk_respects_workspace_cap() {
    let data: Vec<f64> = (0..64).map(|i| 10.0 + i as f64).collect();
    let period = 16usize;
    let out_only = (data.len() * size_of::<f64>()) as u64;
    let tight = workspace(out_only + 8);
    assert!(matches!(
        crate::raw::kernels::rolling_max_in(&data, period, &tight),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        crate::raw::kernels::rolling_min_in(&data, period, &tight),
        Err(VolasError::Memory(_))
    ));
    let sufficient = workspace(out_only + (period * size_of::<f64>()) as u64 + 64);
    assert!(crate::raw::kernels::rolling_max_in(&data, period, &sufficient).is_ok());
    assert!(crate::raw::kernels::rolling_min_in(&data, period, &sufficient).is_ok());
}

#[test]
fn squeeze_wide_recovery_respects_spill_budget() {
    use volas_numeric::wide::WideExpansion;
    use volas_numeric::window::SlidingWideSum;

    let len = 48usize;
    let period = 20usize;
    // 20 distinct exponent buckets 60 bits apart (> INLINE_WORDS=16), with top bucket
    // near 2^1020 so 4*n*close overflows f64 and triggers squeeze_momentum_wide.
    let close: Vec<f64> = (0..len)
        .map(|i| 2.0_f64.powi(1020 - 60 * ((i % period) as i32)))
        .collect();
    let high: Vec<f64> = close.to_vec();
    let low: Vec<f64> = close.iter().map(|&c| c * 0.5).collect();

    // Compute exact floor before WideExpansion heap spills:
    // hh + ll + delta + linreg out (4 * len * 8) + deque slots + close_sum compact ring + 64 bytes slack.
    let base_live = (4 * len * size_of::<f64>()) as u64;
    let deque_bytes = (period * size_of::<Option<WideExpansion<'static>>>()) as u64;
    let ring_bytes = SlidingWideSum::compact_storage(period).unwrap() as u64;
    let tight = workspace(base_live + deque_bytes + ring_bytes + 64);
    assert!(
        matches!(
            raw::ttm_squeeze_momentum_with_workspace([&high, &low, &close], period, &tight),
            Err(VolasError::Memory(_))
        ),
        "squeeze_momentum_wide must enforce SpillBudget on residual/total/ages heap spills"
    );

    let generous = workspace(1 << 20);
    let out =
        raw::ttm_squeeze_momentum_with_workspace([&high, &low, &close], period, &generous)
            .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}

#[test]
fn beta_recovery_respects_spill_budget() {
    let len = 48usize;
    let period = 20usize;
    let x: Vec<f64> = (0..len)
        .map(|i| if i % 2 == 0 { 1.0 } else { 1e308 })
        .collect();
    let y: Vec<f64> = (0..len).map(|i| 1.0 + i as f64 * 0.25).collect();

    let out_bytes = (len * size_of::<f64>()) as u64;
    let tight = workspace(out_bytes + 1024);
    assert!(
        matches!(
            raw::beta_pass(&x, &y, period, 0, &tight),
            Err(VolasError::Memory(_))
        ),
        "beta_pass recovery must enforce SpillBudget on SlidingBetaState"
    );

    let generous = workspace(1 << 20);
    let out = raw::beta_pass(&x, &y, period, 0, &generous)
        .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}

#[test]
fn linreg_nonfinite_recovery_respects_spill_budget() {
    let len = 48usize;
    let period = 20usize;
    let data: Vec<f64> = (0..len)
        .map(|i| 2.0_f64.powi(1020 - 60 * ((i % period) as i32)))
        .collect();

    let out_bytes = (len * size_of::<f64>()) as u64;
    let tight = workspace(out_bytes + 64);
    assert!(
        matches!(
            raw::linreg_pass_with(&data, period, raw::LinregLine::Value, false, &tight),
            Err(VolasError::Memory(_))
        ),
        "linreg_nonfinite must enforce SpillBudget on SlidingLinearState"
    );

    let generous = workspace(1 << 20);
    let out = raw::linreg_pass_with(&data, period, raw::LinregLine::Value, false, &generous)
        .expect("generous workspace must succeed");
    assert_eq!(out.len(), len);
    assert!(out[len - 1].is_finite());
}

#[test]
fn recursive_ppo_identity_stage_admits_value_pass_against_workspace() {
    let ppo = raw::RecursivePpo::new(1, 2, 1).unwrap();
    let ([fast, _slow], _) = ppo.stages();
    let prices: Vec<f64> = (1..=16).map(|i| i as f64 * 1.25).collect();
    let line_bytes = (prices.len() * size_of::<f64>()) as u64;

    assert!(
        matches!(
            fast.pass(&prices, &workspace(line_bytes - 1)),
            Err(VolasError::Memory(_))
        ),
        "identity stage in value-only pass must admit its copy against workspace"
    );
    let admitted = fast.pass(&prices, &workspace(line_bytes))
        .expect("exact workspace must admit identity stage")
        .unwrap();
    check_bits(&admitted, &prices);

    let expected = ppo.pass(&prices, 0, true, &workspace(1 << 20)).unwrap();
    let got = ppo.pass(&prices, 0, true, &workspace(2 * line_bytes))
        .expect("two-line workspace must admit RecursivePpo(1, 2, 1)");
    check_bits(&got, &expected);
}

#[test]
fn recursive_value_pass_admits_nan_rows_gather_and_scatter() {
    // Leading NaN prefix with a kernel that does not skip leading NaNs (KAMA):
    // compute_in allocates only the suffix (4 * 8 = 32 B), while scatter grows to full length (6 * 8 = 48 B).
    let leading = [f64::NAN, f64::NAN, 10.0, 12.0, 11.0, 14.0];
    let kama = raw::MaStage::new(2, 6).unwrap();
    let suffix_bytes = (4 * size_of::<f64>()) as u64;
    let full_bytes = (leading.len() * size_of::<f64>()) as u64;
    assert!(
        matches!(
            kama.pass(&leading, &workspace(suffix_bytes)),
            Err(VolasError::Memory(_))
        ),
        "value-only pass must admit try_scatter growth against workspace"
    );
    let expected_leading = kama.pass(&leading, &workspace(1 << 20)).unwrap().unwrap();
    let got_leading = kama.pass(&leading, &workspace(full_bytes))
        .expect("full-length workspace must admit leading-NaN scatter")
        .unwrap();
    check_bits(&got_leading, &expected_leading);

    // Interior NaN forces NaNRows::Kept (try_of + try_gather + try_scatter).
    let sparse = [10.0, f64::NAN, 12.0, 13.0, f64::NAN, 15.0, 16.0, 17.0];
    let ema = raw::MaStage::new(2, 1).unwrap();
    assert!(
        matches!(
            ema.pass(&sparse, &workspace(0)),
            Err(VolasError::Memory(_))
        ),
        "value-only pass must admit NaNRows::try_of against workspace"
    );
    let expected_sparse = ema.pass(&sparse, &workspace(1 << 20)).unwrap().unwrap();
    let got_sparse = ema.pass(&sparse, &workspace(4096))
        .expect("generous workspace must admit sparse value-only pass")
        .unwrap();
    check_bits(&got_sparse, &expected_sparse);
}

#[test]
fn ichimoku_senkou_admits_suffix_buffer_against_budget() {
    use volas_core::{Column, MemoryBudget};
    let n = 64;
    let high_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0 + 2.0).collect();
    let low_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0 - 2.0).collect();
    let close_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).sin() * 5.0).collect();
    let (high, low, close) = (
        Column::f64(high_v.clone()),
        Column::f64(low_v.clone()),
        Column::f64(close_v.clone()),
    );
    let opts = IndicatorOptions::default();

    // Measure exact budget consumed by SenkouB with small senkou_b (suffix = 32 B)
    // vs large senkou_b = w (suffix = w * 16 = 512 B) while keeping lookback < n.
    let w = 32;
    let mut probe = MemoryBudget::with_cap(Some(1 << 20));
    let _ = crate::indicators::ichimoku(&high, &low, &close, 8, 16, w, crate::indicators::IchimokuLine::SenkouB, 0, opts, &mut probe).unwrap();
    let base_output = probe.limit() - probe.remaining();

    // Budget that covers output + 1 * n * 8 + overhead (single-allocation `dense_output`),
    // but NOT the w * 16 = 512 B van Herk suffix buffer.
    let line = (n * size_of::<f64>()) as u64;
    let tight_b = base_output as u64 + line + 256;
    let mut budget_b = MemoryBudget::with_cap(Some(tight_b));
    assert!(
        matches!(
            crate::indicators::ichimoku(&high, &low, &close, 8, 16, w, crate::indicators::IchimokuLine::SenkouB, 0, opts, &mut budget_b),
            Err(VolasError::Memory(_))
        ),
        "ichimoku SenkouB must admit van Herk suffix buffer against budget"
    );

    // Same for SenkouA with kijun = w (3 scratch lines + output + w * 16 suffix).
    let tight_a = base_output as u64 + 3 * line + 256;
    let mut budget_a = MemoryBudget::with_cap(Some(tight_a));
    assert!(
        matches!(
            crate::indicators::ichimoku(&high, &low, &close, 8, w, w, crate::indicators::IchimokuLine::SenkouA, 0, opts, &mut budget_a),
            Err(VolasError::Memory(_))
        ),
        "ichimoku SenkouA must admit van Herk suffix buffer against budget"
    );

    // Generous budget must succeed and match raw::ichimoku_with_workspace bit-for-bit.
    for (line_kind, tenkan, kijun, sb) in [
        (crate::indicators::IchimokuLine::SenkouA, 8, 16, 32),
        (crate::indicators::IchimokuLine::SenkouB, 8, 16, 32),
    ] {
        let mut generous = MemoryBudget::with_cap(Some(1 << 20));
        let col = crate::indicators::ichimoku(&high, &low, &close, tenkan, kijun, sb, line_kind, 0, opts, &mut generous).unwrap();
        let got: Vec<f64> = (0..n).map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN }).collect();
        let expected = raw::ichimoku_with_workspace(&high_v, &low_v, &close_v, tenkan, kijun, sb, line_kind, false, &workspace(1 << 20)).unwrap();
        check_bits(&got, &expected);
    }
}

#[test]
fn brar_and_vortex_settle_admit_all_buffers_against_workspace() {
    let n = 32;
    let open: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
    let high: Vec<f64> = (0..n).map(|i| 105.0 + i as f64).collect();
    let low: Vec<f64> = (0..n).map(|i| 95.0 + i as f64).collect();
    let close: Vec<f64> = (0..n).map(|i| 101.0 + i as f64).collect();
    let line = (n * size_of::<f64>()) as u64;

    // BRAR holds inputs (2 lines) + means (2 lines) = 4 lines simultaneously.
    assert!(
        matches!(
            raw::brar_ar_with_workspace(&open, &high, &low, 4, &workspace(4 * line - 1)),
            Err(VolasError::Memory(_))
        ),
        "brar_ar must admit inputs + means against workspace"
    );
    assert!(
        matches!(
            raw::brar_br_with_workspace(&high, &low, &close, 4, &workspace(4 * line - 1)),
            Err(VolasError::Memory(_))
        ),
        "brar_br must admit inputs + means against workspace"
    );
    let brar_ar_ref = raw::brar_ar_with_workspace(&open, &high, &low, 4, &workspace(1 << 20)).unwrap();
    let brar_ar_got = raw::brar_ar_with_workspace(&open, &high, &low, 4, &workspace(4 * line)).unwrap();
    check_bits(&brar_ar_got, &brar_ar_ref);

    // Vortex settle path (triggered by an interior NaN) holds terms (2 lines) + means (2 lines) + out (1 line) = 5 lines.
    let mut vh = high.clone();
    vh[10] = f64::NAN;
    assert!(
        matches!(
            raw::vortex_with_workspace([&vh, &low, &close], 4, true, false, &workspace(5 * line - 1)),
            Err(VolasError::Memory(_))
        ),
        "vortex_settle must admit output buffer against workspace"
    );
    let vortex_ref = raw::vortex_with_workspace([&vh, &low, &close], 4, true, false, &workspace(1 << 20)).unwrap();
    let vortex_got = raw::vortex_with_workspace([&vh, &low, &close], 4, true, false, &workspace(8 * line)).unwrap();
    check_bits(&vortex_got, &vortex_ref);
}

#[test]
fn wma_pass_infinite_input_admits_output_against_workspace() {
    let data = [1.0, f64::INFINITY, 2.0, 3.0, 4.0, 5.0];
    let line = (data.len() * size_of::<f64>()) as u64;
    assert!(
        matches!(
            raw::wma_pass(&data, 2, &workspace(line - 1)),
            Err(VolasError::Memory(_))
        ),
        "wma_pass infinite-input path must admit output against workspace"
    );
    let expected = raw::wma_pass(&data, 2, &workspace(1 << 20)).unwrap();
    let got = raw::wma_pass(&data, 2, &workspace(line)).unwrap();
    check_bits(&got, &expected);
}

#[test]
fn wvad_pass_with_within_band_admits_against_workspace() {
    let n = 16;
    let open = vec![10.0; n];
    let high = vec![12.0; n];
    let low = vec![8.0; n];
    let close = vec![11.0; n];
    let volume = vec![100.0; n];
    let line = (n * size_of::<f64>()) as u64;
    let fact = Some(volas_core::missing::InputFact::WithinBand);
    assert!(
        matches!(
            raw::wvad_pass_with(&open, &high, &low, &close, &volume, 4, fact, &workspace(line - 1)),
            Err(VolasError::Memory(_))
        ),
        "wvad_pass_with(WithinBand) must admit flows buffer against workspace"
    );
    let expected = raw::wvad_pass_with(&open, &high, &low, &close, &volume, 4, fact, &workspace(1 << 20)).unwrap();
    let got = raw::wvad_pass_with(&open, &high, &low, &close, &volume, 4, fact, &workspace(2 * line)).unwrap();
    check_bits(&got, &expected);
}
