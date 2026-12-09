use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_compute::{pass::{KernelPass, States, ValueSink}, raw::indicators as raw};
use raw::cmf_step_in;
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::VolasError;

thread_local! {
    static USAGE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct MeasuringAllocator;

#[global_allocator]
static ALLOCATOR: MeasuringAllocator = MeasuringAllocator;

// SAFETY: every pointer and layout is forwarded to the same allocator.
unsafe impl GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = USAGE.try_with(|usage| {
                if let Some((live, peak)) = usage.get() {
                    let live = live + layout.size();
                    usage.set(Some((live, live.max(peak))));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = USAGE.try_with(|usage| {
            if let Some((live, peak)) = usage.get() {
                usage.set(Some((live - layout.size(), peak)));
            }
        });
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    assert!(USAGE.replace(Some((0, 0))).is_none());
    let result = work();
    let (_, peak) = USAGE.replace(None).unwrap();
    (result, peak as u128)
}

fn workspace(cap: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("kernel recovery", 1);
    let slot = plan.push_workspace(0, 0);
    let (admitted, workspace) = plan.admit_with_conditional_workspace(
        &mut MemoryBudget::with_cap(Some(cap)), slot,
    ).unwrap();
    admitted.finish();
    workspace
}

fn check_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(), "row {row}");
    }
}

#[test]
fn finite_mean_recovery_reports_the_request_memory_error() {
    let stage = raw::MaStage::new(3, 5).unwrap();
    let ring = [f64::INFINITY; 3];
    let wide = [2.0; 3];
    let resident = size_of_val(&ring) as u128 + size_of_val(&wide) as u128;
    let cap = (resident + raw::FiniteMeanRecovery::storage_bytes(stage).unwrap()) as u64;
    assert!(matches!(
        stage.wide_finite_mean_in(&ring, &wide, 1023, Some(workspace(cap - 1)), resident),
        Err(VolasError::Memory(_))
    ));
    let result = stage.wide_finite_mean_in(&ring, &wide, 1023, Some(workspace(cap)), resident)
        .unwrap().unwrap();
    assert_eq!(result.at(1023), 2.0);
}

#[test]
fn restoring_a_window_spends_the_request_workspace() {
    let prices = (0..72).map(|i| 2.0_f64.powi(-1020 + (i % 35) * 60)).collect::<Vec<_>>();
    let period = 36;
    let rows = prices.len();
    let result_bytes = rows as u128 * size_of::<f64>() as u128;
    let expected = raw::sum(&prices, period, 0);
    let attempt = |cap| -> volas_core::Result<(Vec<f64>, u128)> {
        let mut plan = MaterializationPlan::new("sum recovery", rows);
        let slot = plan.push_workspace(result_bytes, 0);
        let mut budget = MemoryBudget::with_cap(Some(cap));
        let mut scope = budget.scope();
        let (admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, slot)?;
        let (values, measured) = measure(|| {
            ValueSink::run(Some(workspace.clone()), |sink| Ok(raw::sum_pass(&prices, period, 0, sink)))
        });
        admitted.finish();
        if values.is_ok() {
            scope.commit();
        } else {
            drop(scope);
            assert_eq!(budget.committed(), 0);
        }
        assert!(measured <= u128::from(cap), "live allocations {measured} exceeded {cap}");
        values.map(|values| (values, measured))
    };

    let mut low = result_bytes as u64;
    let mut high = 1 << 20;
    assert!(attempt(high).is_ok());
    while low < high {
        let middle = low + (high - low) / 2;
        if attempt(middle).is_ok() {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    assert!(high > result_bytes as u64);
    assert!(matches!(attempt(high - 1), Err(VolasError::Memory(_))));
    let (actual, _) = attempt(high).unwrap();
    check_bits(&actual, &expected);

    let width = raw::sum_state(&prices[..2], period, 0).unwrap().unwrap().len();
    let mut refused = States::try_with_workspace(vec![period], width, Some(workspace(result_bytes as u64 + 512))).unwrap();
    let output = raw::sum_pass(&prices, period, 0, &mut refused);
    assert!(matches!(refused.take_error(), Err(VolasError::Memory(_))));
    assert!(output.is_empty());
    assert!(refused.before.is_none() && refused.after.is_none() && refused.points.is_empty());

    let capture = KernelPass::try_run_in(&[period], width, Some(workspace(1 << 20)), |sink| {
        volas_core::Column::f64(raw::sum_pass(&prices, period, 0, sink))
    }).unwrap().unwrap();
    check_bits(capture.values.as_f64().unwrap(), &expected);
    assert!(capture.points.at(period).is_some());
}

#[test]
fn cmf_step_reports_memory_separately_from_state_decline() {
    let high = [2.0; 4];
    let low = [0.0; 4];
    let close = [0.5, 1.25, 1.5, 0.5];
    let volume = [f64::MAX; 4];
    let period = 3;
    let row = 2;
    let state = raw::cmf_state(&high[..row], &low[..row], &close[..row], &volume[..row], period, 0).unwrap().unwrap();
    let short = workspace(1024);
    let mut next = [37.0; raw::CMF_STATE_WORDS];
    let before = next;
    assert!(matches!(cmf_step_in(
        &high, &low, &close, &volume, period, row, &state, &mut next, Some(&short), 8,
    ), Err(VolasError::Memory(_))));
    assert_eq!(next, before);
    assert_eq!(cmf_step_in(
        &high, &low, &close, &volume, period, row, &[], &mut next, Some(&short), 8,
    ).unwrap(), None);
    assert_eq!(next, before);

    let ample = workspace(1 << 20);
    let actual = cmf_step_in(&high, &low, &close, &volume, period, row, &state, &mut next, Some(&ample), 8)
        .unwrap().unwrap();
    let expected = raw::cmf(&high, &low, &close, &volume, period, 0);
    assert_eq!(actual.to_bits(), expected[row].to_bits());
}

#[test]
fn ordinary_warmup_can_publish_missing_values_and_terminal_states() {
    let close = [1.0, 2.0, 1.0, 2.0];
    let volume = [1.0; 4];
    let captured = KernelPass::run(|sink| volas_core::Column::f64(raw::vr_pass(&close, &volume, 3, 0, sink))).unwrap();
    let values = captured.values.as_f64().unwrap();
    assert!(values[..3].iter().all(|value| value.is_nan()));
    assert!(values[3].is_finite());
    check_bits(values, &raw::vr(&close, &volume, 3, 0));
    assert_eq!(captured.after.len(), raw::VR_STATE_WORDS);
}

#[test]
fn cmf_partial_window_admits_the_money_flow_term_before_publishing() {
    let high = [f64::MAX; 2];
    let low = [-f64::MAX; 2];
    let close = [1.0; 2];
    let volume = [f64::MAX; 2];
    let period = 2;
    let state = raw::cmf_state(&[], &[], &[], &[], period, 0).unwrap().unwrap();
    let run = |cap, next: &mut [f64]| {
        cmf_step_in(&high, &low, &close, &volume, period, 0, &state, next, Some(&workspace(cap)), 0)
    };
    let mut next = [37.0; raw::CMF_STATE_WORDS];
    let before = next;
    assert!(matches!(run(0, &mut next), Err(VolasError::Memory(_))));
    assert_eq!(next, before);
    assert!(run(1 << 20, &mut next).unwrap().unwrap().is_nan());
    let reference = raw::cmf_state(&high[..1], &low[..1], &close[..1], &volume[..1], period, 0).unwrap().unwrap();
    check_bits(&next, &reference);

    // Three structural columns fit, and no full window reaches the ratio ring.
    let cap = 3 * high.len() as u64 * size_of::<f64>() as u64;
    let output = ValueSink::run(Some(workspace(cap)), |sink| {
        Ok(raw::cmf_pass(&high, &low, &close, &volume, period + 1, 0, sink))
    });
    assert!(matches!(output, Err(VolasError::Memory(_))));
}

#[test]
fn vr_step_admits_its_sma_recovery_before_publishing() {
    let close = [0.0, 1.0, 0.0, 0.0, 1.0];
    let volume = [0.0, f64::MAX, f64::MAX / 4.0, f64::MAX / 4.0, f64::MAX];
    let period = 4;
    let row = 4;
    let state = raw::vr_state(&close[..row], &volume[..row], period, 0).unwrap().unwrap();
    let run = |cap, next: &mut [f64]| {
        volas_compute::raw::indicators::vr_step_in(&close, &volume, period, row, &state, next, Some(&workspace(cap)), 0)
    };
    let mut next = [37.0; raw::VR_STATE_WORDS];
    let before = next;
    assert!(matches!(run(0, &mut next), Err(VolasError::Memory(_))));
    assert_eq!(next, before);
    let actual = run(1 << 20, &mut next).unwrap().unwrap();
    let expected = raw::vr(&close, &volume, period, 0);
    assert!(expected[row].is_finite());
    assert_eq!(actual.to_bits(), expected[row].to_bits());
}

#[test]
fn window_admission_prices_scratch_before_learning_float_facts() {
    use volas_compute::window::{WindowMetric, WindowRequest};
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
fn small_window_plans_track_live_storage() {
    use volas_compute::window::{WindowMetric, WindowRequest};
    use volas_core::Column;

    for rows in [64, 256, 1024] {
        for extreme in [false, true] {
            let x: Vec<f64> = (0..rows).map(|i| {
                if extreme {
                    match i % 5 {
                        0 => f64::from_bits(1),
                        1 => f64::MAX,
                        2 => -f64::MAX,
                        3 => 2.0_f64.powi((i % 33) as i32 * 60 - 960),
                        _ => 1.0,
                    }
                } else {
                    (i % 19) as f64 - 9.0
                }
            }).collect();
            let y: Vec<_> = x.iter().rev().copied().collect();
            let source = Column::f64(x);
            let other = Column::f64(y);
            for window in [8, 64, rows.min(300)] {
                for (name, metric) in [("skew", WindowMetric::Skew), ("kurt", WindowMetric::Kurt),
                    ("cov", WindowMetric::Cov(1)), ("var", WindowMetric::Var(1))] {
                    let request = WindowRequest::Trailing { window, min_periods: 4, center: false, metric, options: Default::default() };
                    let right = matches!(metric, WindowMetric::Cov(_)).then_some(&other);
                    let quote = request.peak_bytes(&source, right).unwrap() as u64;
                    let mut low = quote;
                    let mut high = 1 << 20;
                    let run = |cap| {
                        let mut budget = MemoryBudget::with_cap(Some(cap));
                        let (output, peak) = measure(|| request.run(&source, right, &mut budget));
                        if output.is_err() {
                            assert_eq!(budget.committed(), 0);
                        }
                        (output, peak)
                    };
                    let (expected, _) = run(high);
                    let expected = expected.unwrap();
                    assert!(matches!(run(quote - 1).0, Err(VolasError::Memory(_))));
                    while low < high {
                        let mid = low + (high - low) / 2;
                        match run(mid).0 {
                            Ok(_) => high = mid,
                            Err(VolasError::Memory(_)) => low = mid + 1,
                            Err(error) => panic!("unexpected window refusal: {error}"),
                        }
                    }
                    assert!(matches!(run(high - 1).0, Err(VolasError::Memory(_))));
                    if extreme && matches!(metric, WindowMetric::Var(_)) {
                        assert!(high > quote, "extreme variance should need conditional recovery");
                    }
                    let (output, measured) = run(high);
                    let admitted = u128::from(high);
                    eprintln!("rows {rows}, window {window}, {name}, extreme {extreme}: quote {quote}, admitted {admitted}, measured {measured}");
                    assert!(measured * 100 <= admitted * 101 && admitted * 10 <= measured * 11,
                        "rows {rows}, window {window}, extreme {extreme}, quote {quote}, admitted {admitted}, measured {measured}");
                    check_bits(output.unwrap().as_f64().unwrap(), expected.as_f64().unwrap());
                }
            }
        }
    }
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

#[test]
fn trima_near_zero_projects_within_the_fused_workset() {
    let period = 2_048;
    let price = 2.0_f64.powi(1006);
    let mut data = vec![0.0; 8_192];
    data[..period].fill(price);
    data[period..2 * period].fill(-price);
    let work = raw::trima_workset(data.len(), period, Some(&data));
    let plan_bytes = (data.len() + period / 2 + 1) as u128 * size_of::<f64>() as u128;
    assert_eq!(work.peak_bytes, plan_bytes);
    let admitted = workspace(u64::try_from(plan_bytes).unwrap());
    let (values, peak) = measure(|| {
        ValueSink::run(Some(admitted.clone()), |sink| Ok(raw::trima_pass(&data, period, 0, sink)))
    });
    assert_eq!(peak, plan_bytes);
    let values = values.unwrap();
    assert_eq!(values.last().unwrap().to_bits(), 0);
    check_bits(&values, &raw::trima(&data, period, 0));
}
