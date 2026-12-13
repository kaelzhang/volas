use volas_compute::{
    IndicatorCodec, IndicatorKernel, indicators as prod, metadata::LinregLine,
};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget};
use volas_core::{Column, NanPolicy, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn col(values: &[f64]) -> Column {
    Column::f64(values.to_vec())
}

fn prop_options() -> IndicatorOptions {
    IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() }
}

fn workspace(cap: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("recovery budget test", 1);
    let slot = plan.push_workspace(0, 0);
    let mut budget = MemoryBudget::with_cap(Some(cap));
    let mut scope = budget.scope();
    let (admitted, workspace) = plan
        .admit_with_conditional_workspace(&mut scope, slot)
        .unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

fn wide_binade_prices(len: usize) -> Vec<f64> {
    (0..len).map(|i| 2.0_f64.powi(-1020 + (i % 35) as i32 * 60)).collect()
}

/// Find the smallest cap (in 64-byte increments) where `probe(cap)` succeeds.
fn min_working_cap(mut probe: impl FnMut(u64) -> bool) -> u64 {
    let mut hi = 64u64;
    while !probe(hi) {
        hi *= 2;
        assert!(hi <= (1 << 24), "probe never succeeded");
    }
    let mut lo = hi / 2;
    while lo + 64 < hi {
        let mid = ((lo + hi) / 2) & !63;
        if probe(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[test]
fn emv_resume_recovery_respects_tight_workspace() {
    let period = 3;
    let codec = IndicatorCodec::new(IndicatorKernel::EaseOfMovement { period }, prop_options()).unwrap();
    let ample = workspace(1 << 20);
    // Ordinary step determines the exact base workspace requirement without recovery.
    let ord_h = col(&[2.0, 3.0, 4.0, 5.0]);
    let ord_l = col(&[1.0, 2.0, 3.0, 4.0]);
    let ord_v = col(&[10.0; 4]);
    let cap = min_working_cap(|c| {
        let mut st = codec.capture(&[&ord_h, &ord_l, &ord_v], 0, 0..3, &ample).unwrap();
        codec.advance_row(&mut st, 3, &[Some(5.0), Some(4.0), Some(10.0)], Clock::Observations, &workspace(c)).is_ok()
    });
    // Recovery-triggering step: alternating extreme high with tiny volume makes emv_term_at overflow,
    // entering emv_window_wide_at with QuotientSum recovery.
    let high = col(&[f64::MAX, f64::MAX / 2.0, f64::MAX, f64::MAX / 2.0]);
    let low = col(&[0.0; 4]);
    let volume = col(&[f64::MIN_POSITIVE; 4]);
    let mut state = codec.capture(&[&high, &low, &volume], 0, 0..3, &ample).unwrap();
    let bar = [Some(f64::MAX / 2.0), Some(0.0), Some(f64::MIN_POSITIVE)];
    assert!(matches!(
        codec.advance_row(&mut state, 3, &bar, Clock::Observations, &workspace(cap)),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn beta_resume_recovery_respects_tight_workspace() {
    let period = 3;
    let codec = IndicatorCodec::new(IndicatorKernel::Beta { period }, prop_options()).unwrap();
    let ample = workspace(1 << 20);
    let ord_x = col(&[1.0, 2.0, 3.0, 4.0]);
    let ord_y = col(&[1.0, 3.0, 2.0, 5.0]);
    let cap = min_working_cap(|c| {
        let mut st = codec.capture(&[&ord_x, &ord_y], 0, 0..3, &ample).unwrap();
        codec.advance_row(&mut st, 3, &[Some(4.0), Some(5.0)], Clock::Observations, &workspace(c)).is_ok()
    });
    let x = col(&[1.0, 2.0, 1.0, 2.0]);
    let y = col(&[f64::MIN_POSITIVE, f64::MAX, f64::MIN_POSITIVE, f64::MAX]);
    let mut state = codec.capture(&[&x, &y], 0, 0..3, &ample).unwrap();
    let bar = [Some(2.0), Some(f64::MAX)];
    assert!(matches!(
        codec.advance_row(&mut state, 3, &bar, Clock::Observations, &workspace(cap)),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn wvad_resume_recovery_respects_tight_workspace() {
    let period = 2;
    let codec = IndicatorCodec::new(
        IndicatorKernel::WilliamsVariableAccumulationDistribution { period },
        prop_options(),
    ).unwrap();
    let ample = workspace(1 << 20);
    let ord = [col(&[1.0; 3]), col(&[2.0; 3]), col(&[0.5; 3]), col(&[1.5; 3]), col(&[10.0; 3])];
    let cap = min_working_cap(|c| {
        let mut st = codec.capture(&[&ord[0], &ord[1], &ord[2], &ord[3], &ord[4]], 0, 0..2, &ample).unwrap();
        codec.advance_row(&mut st, 2, &[Some(1.0), Some(2.0), Some(0.5), Some(1.5), Some(10.0)], Clock::Observations, &workspace(c)).is_ok()
    });
    let open = col(&[0.0; 3]);
    let high = col(&[f64::MAX; 3]);
    let low = col(&[-f64::MAX; 3]);
    let close = col(&[1.0; 3]);
    let volume = col(&[f64::MAX; 3]);
    let mut state = codec.capture(&[&open, &high, &low, &close, &volume], 0, 0..2, &ample).unwrap();
    let bar = [Some(0.0), Some(f64::MAX), Some(-f64::MAX), Some(1.0), Some(f64::MAX)];
    assert!(matches!(
        codec.advance_row(&mut state, 2, &bar, Clock::Observations, &workspace(cap)),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn rvi_batch_and_resume_recovery_respect_tight_budget() {
    let n = 40usize;
    let len = n + 8;
    let ord = col(&vec![1.0; len]);
    let ord_h = col(&vec![2.0; len]);
    let ord_c = col(&vec![1.5; len]);

    // Resume path (signal = true).
    let codec = IndicatorCodec::new(
        IndicatorKernel::RelativeVigor { period: n, signal: true },
        prop_options(),
    ).unwrap();
    let ample = workspace(1 << 20);
    let resume_cap = min_working_cap(|c| {
        let mut st = codec.capture(&[&ord, &ord_h, &ord, &ord_c], 0, 0..len - 1, &ample).unwrap();
        codec.advance_row(&mut st, len - 1, &[Some(1.0), Some(2.0), Some(1.0), Some(1.5)], Clock::Observations, &workspace(c)).is_ok()
    });
    // Multi-binade bars where close-open overflows f64 while high-low is tiny across distinct binades,
    // so rvi overflows to +inf and rvi_signal_wide spills beyond the base batch headroom.
    let open: Vec<f64> = (0..len).map(|i| if i % 4 == 0 { -f64::MAX } else { 0.0 }).collect();
    let close: Vec<f64> = (0..len).map(|i| if i % 4 == 0 { f64::MAX } else { 2.0_f64.powi(-1020 + (i % 35) as i32 * 60) }).collect();
    let low = vec![0.0; len];
    let high: Vec<f64> = (0..len).map(|i| 2.0_f64.powi(-1020 + ((i * 7) % 35) as i32 * 5)).collect();
    let (oc, hc, lc, cc) = (col(&open), col(&high), col(&low), col(&close));
    let mut state = codec.capture(&[&oc, &hc, &lc, &cc], 0, 0..len - 1, &ample).unwrap();
    let bar = [Some(open[len - 1]), Some(high[len - 1]), Some(low[len - 1]), Some(close[len - 1])];
    assert!(matches!(
        codec.advance_row(&mut state, len - 1, &bar, Clock::Observations, &workspace(resume_cap)),
        Err(VolasError::Memory(_))
    ));

    // Batch path (relative_vigor_signal): exact base cap for ordinary inputs, must refuse on wide spill.
    let batch_cap = min_working_cap(|c| {
        prod::relative_vigor_signal(&ord, &ord_h, &ord, &ord_c, n, 0, prop_options(), &mut MemoryBudget::with_cap(Some(c))).is_ok()
    });
    assert!(matches!(
        prod::relative_vigor_signal(&oc, &hc, &lc, &cc, n, 0, prop_options(), &mut MemoryBudget::with_cap(Some(batch_cap))),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn iii_batch_recovery_respects_tight_budget() {
    let ord = [col(&[2.0; 2]), col(&[1.0; 2]), col(&[1.5; 2]), col(&[10.0; 2])];
    let cap = min_working_cap(|c| {
        prod::iii(&ord[0], &ord[1], &ord[2], &ord[3], 0, prop_options(), &mut MemoryBudget::with_cap(Some(c))).is_ok()
    });
    let high = 2.0_f64.powi(400);
    let close = [2.0_f64.powi(-700), 3.0 * 2.0_f64.powi(-675)];
    let (hc, lc, cc, vc) = (col(&[high; 2]), col(&[-high; 2]), col(&close), col(&[high; 2]));
    assert!(matches!(
        prod::iii(&hc, &lc, &cc, &vc, 0, prop_options(), &mut MemoryBudget::with_cap(Some(cap))),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn wma_batch_careful_recovery_respects_tight_budget() {
    // HMA routes directly through MaStage::Wma -> wma_pass -> wma_nonfinite -> wma_careful.
    let ord = col(&vec![1.0; 96]);
    let cap = min_working_cap(|c| {
        prod::hma(&ord, 36, 0, prop_options(), &mut MemoryBudget::with_cap(Some(c))).is_ok()
    });
    let mut wide_vals = wide_binade_prices(96);
    wide_vals[1] = f64::NAN;
    let prices = col(&wide_vals);
    assert!(matches!(
        prod::hma(&prices, 36, 0, prop_options(), &mut MemoryBudget::with_cap(Some(cap))),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn linreg_resume_recovery_respects_tight_workspace() {
    let period = 36;
    let codec = IndicatorCodec::new(
        IndicatorKernel::LinearRegression { period, line: LinregLine::Value },
        prop_options(),
    ).unwrap();
    let ample = workspace(1 << 20);
    let ord = col(&vec![1.0; 72]);
    let cap = min_working_cap(|c| {
        let mut st = codec.capture(&[&ord], 0, 0..period - 1, &ample).unwrap();
        codec.advance_row(&mut st, period - 1, &[Some(1.0)], Clock::Observations, &workspace(c)).is_ok()
    });
    let prices = wide_binade_prices(72);
    let pc = col(&prices);
    let mut state = codec.capture(&[&pc], 0, 0..period - 1, &ample).unwrap();
    assert!(matches!(
        codec.advance_row(&mut state, period - 1, &[Some(prices[period - 1])], Clock::Observations, &workspace(cap)),
        Err(VolasError::Memory(_))
    ));
}
