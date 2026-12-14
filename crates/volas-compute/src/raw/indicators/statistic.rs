pub(crate) use beta::{beta_pass, beta_selected_pass};
use volas_numeric::exact::{Anchors, Csum};
use volas_numeric::wide::WideExpansion;

mod beta;
pub(crate) mod linreg_recovery;
pub use beta::beta_state_admits;
pub(crate) use beta::{beta_step_at, BETA_STATE};
// ---------------------------------------------------------------------------
// Statistic — rolling regression
// ---------------------------------------------------------------------------

/// Update the anchor recorded in a linear-regression checkpoint.
/// Re-anchors when the window restarted or `row` enters a new `period`-sized block.
///
/// The absolute row index (`origin + i`) is part of the input contract for block-anchored
/// kernels. Use the true `origin` to preserve the checkpoint's absolute block phase.
#[inline(always)]
pub(crate) fn block_anchor_step(
    period: usize,
    previous_observation: Option<usize>,
    row: usize,
    value: Option<f64>,
    restarted: bool,
    previous_anchor: f64,
) -> (f64, bool) {
    let first_in_block = previous_observation.is_none_or(|prev| prev / period != row / period);
    let reanchor = restarted || (value.is_some() && first_in_block);
    let k = if reanchor { value.unwrap_or(f64::NAN) } else { previous_anchor };
    (k, reanchor)
}

/// Shared cross-block anchor predicate for dense (`positions == None`) and
/// position-indexed (`positions == Some(...)`) sliding passes.
#[inline(always)]
pub(crate) fn block_anchor_at(
    origin: usize,
    period: usize,
    i: usize,
    positions: Option<&[usize]>,
    anchors: &mut Anchors,
) -> bool {
    match positions {
        Some(pos) => {
            if i == 0 {
                volas_numeric::exact::anchors_at(origin + pos[0], period)
            } else {
                (origin + pos[i - 1]) / period != (origin + pos[i]) / period
            }
        }
        None => anchors.step(),
    }
}

pub(crate) struct LinregRecovery {
    state: volas_numeric::window::SlidingLinearState<'static>,
    budget: std::sync::Arc<volas_numeric::SpillBudget>,
}

impl LinregRecovery {
    pub(crate) fn live_bytes(&self) -> u128 {
        self.budget.live_bytes()
    }
}

/// Single-owner linear regression recovery and projection state machine shared by
/// batch, streaming, and borrowed-checkpoint paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linreg_step_and_project(
    slot: &mut Option<LinregRecovery>,
    period: usize,
    line: LinregLine,
    seq: usize,
    window_has_period: bool,
    full_window: bool,
    has_nonfinite: bool,
    flat: Option<f64>,
    entering: f64,
    leaving: Option<f64>,
    sum_y: &mut Csum,
    sum_xy: &mut Csum,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    resident: u128,
    window: impl Fn(usize) -> f64,
) -> volas_core::Result<Option<f64>> {
    let memory = || {
        crate::admission::spill_error(
            workspace,
            "linear regression recovery",
        )
    };
    let mut stepped = false;
    let step_amort = |slot: &mut Option<LinregRecovery>| -> volas_core::Result<()> {
        let amort = if let Some(amort) = slot.as_mut() {
            amort.budget.set_limit(workspace.remaining_for(period, resident)?).map_err(|_| memory())?;
            amort
        } else {
            let budget = std::sync::Arc::new(crate::admission::admit_wide_spill(period, workspace, resident)?);
            let state = volas_numeric::window::SlidingLinearState::with_shared_budget(budget.clone());
            slot.insert(LinregRecovery { state, budget })
        };
        if amort.state.try_step_stream(seq, period, entering, leaving, &window).is_err() {
            *slot = None;
            return Err(memory());
        }
        Ok(())
    };
    if window_has_period {
        if slot.is_some() {
            step_amort(slot)?;
            stepped = true;
        } else if !(sum_y.is_exact() && sum_xy.is_exact()) {
            let budget = crate::admission::admit_wide_spill(period, workspace, resident)?;
            let (sy, sxy) = linreg_sums_iter(
                (0..period).map(|j| {
                    let v = window(j);
                    v.is_finite().then_some(v)
                }),
                period,
                Some(&budget),
            )
            .map_err(|_| memory())?;
            *sum_y = sy;
            *sum_xy = sxy;
            if !(sy.is_exact() && sxy.is_exact()) {
                step_amort(slot)?;
                stepped = true;
            }
        }
        if stepped {
            let amort = slot.as_ref().expect("stepped linreg recovery");
            let pair = amort.state.try_csum_states().map_err(|_| {
                *slot = None;
                memory()
            })?;
            *sum_y = pair.0;
            *sum_xy = pair.1;
        }
    }
    if !full_window {
        return Ok(None);
    }
    if has_nonfinite {
        return Ok(Some(f64::NAN));
    }
    if let Some(level) = flat {
        return Ok(Some(match line {
            LinregLine::Slope | LinregLine::Angle => 0.0,
            LinregLine::Intercept => level,
            LinregLine::Value | LinregLine::Forecast => 0.0 + level,
        }));
    }
    if !stepped {
        let budget = crate::admission::admit_wide_spill(period, workspace, resident)?;
        return linreg_project_narrow(period, line, *sum_y, *sum_xy, &budget)
            .map(Some)
            .map_err(|_| memory());
    }
    let amort = slot.as_ref().expect("stepped linreg recovery");
    linreg_recover_project(&amort.state, period, line, &amort.budget)
        .map(Some)
        .map_err(|_| memory())
}

fn linreg_fit_pass<const BOUNDED: bool>(
    data: &[f64],
    period: usize,
    origin: usize,
    selected: &[usize],
    workspace: &volas_core::materialization::AdmittedWorkspace,
    line: LinregLine,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    if period < 2 || period > n
        || origin.checked_add(n.max(selected.last().copied().unwrap_or(0))).is_none()
    {
        return Ok(out);
    }
    let live = out.capacity() as u128 * 8;
    let mut bad = 0usize;
    let mut flat_run = 0;
    let (mut sum_y, mut sum_xy) = (Csum::default(), Csum::default());
    let mut recovery = None;
    for (i, value) in out.iter_mut().enumerate() {
        let entering = data[i];
        let leaving = (i >= period).then(|| data[i - period]);
        let came_in = BOUNDED || entering.is_finite();
        let went_out = leaving.filter(|x| BOUNDED || x.is_finite());
        if came_in {
            flat_run = crate::raw::kernels::flat_run_length(data, i, flat_run, period);
        } else {
            flat_run = 0;
            bad += 1;
        }
        if leaving.is_some() && went_out.is_none() {
            bad -= 1;
        }
        if recovery.is_none() {
            linreg_slide_step(
                &mut sum_y,
                &mut sum_xy,
                came_in.then_some(entering),
                went_out.into_iter().map(|old| (period, old)),
                i > 0,
            );
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        let flat = (flat_run == period).then_some(entering);
        if let Some(projected) = linreg_step_and_project(
            &mut recovery, period, line, i, full, full, bad != 0, flat, entering, leaving,
            &mut sum_y, &mut sum_xy, workspace, live, |j| rows[j],
        )? {
            *value = projected;
        }
    }
    Ok(out)
}

volas_numeric::fma_dispatch! {
fn linreg_sums_iter(
    rows: impl Iterator<Item = Option<f64>> + Clone,
    period: usize,
    budget: Option<&volas_numeric::SpillBudget>,
) -> Result<(Csum, Csum), volas_numeric::SpillExhausted> {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(period);
    let terms = || rows.clone().enumerate().filter_map(move |(j, row)| {
        row.map(|value| ((period - 1 - j) as f64, value))
    });
    let (mut sum, mut weighted) = (Csum::default(), Csum::default());
    for (age, value) in terms() {
        sum.add(value);
        weighted.add_prod(age, value);
    }
    let [sum, weighted] = Csum::try_settle([sum, weighted], budget, |[sum, weighted]| {
        for (age, value) in terms() {
            sum.try_add(value)?;
            weighted.try_add_product(age, value)?;
        }
        Ok(())
    })?;
    Ok((sum, weighted))
}
}

/// Slide `(Σy, Σ age·y)` one step: every retained point ages by one (`Σ age·y` gains
/// the old `Σy`), leaving points drop `age·y`, then `Σy` takes the entering point and
/// drops the leaving ones. Shared by batch (`statistic.rs`) and resume (`resume/ring/update.rs`).
#[inline(always)]
pub(crate) fn linreg_slide_step(
    sum_y: &mut Csum,
    sum_xy: &mut Csum,
    entering: Option<f64>,
    leaving: impl Iterator<Item = (usize, f64)> + Clone,
    has_remaining: bool,
) {
    if has_remaining {
        sum_xy.add_sum(sum_y);
        for (age, value) in leaving.clone() {
            sum_xy.sub_prod(age as f64, value);
        }
    } else {
        *sum_y = Csum::default();
        *sum_xy = Csum::default();
    }
    if let Some(e) = entering {
        sum_y.add(e);
    }
    if has_remaining {
        for (_, l) in leaving {
            sum_y.sub(l);
        }
    }
}

/// Which value of the least-squares fit a linear-regression command emits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinregLine {
    /// `b + m·(period-1)` ([`linearreg`]).
    Value,
    /// `m` ([`linearreg_slope`]).
    Slope,
    /// `b` ([`linearreg_intercept`]).
    Intercept,
    /// `atan(m)` in degrees ([`linearreg_angle`]).
    Angle,
    /// `b + m·period` ([`tsf`]).
    Forecast,
}

/// Project exact two-word sums without constructing a sliding recovery state.
fn linreg_project_narrow(
    period: usize,
    line: LinregLine,
    sum_y: Csum,
    sum_xy: Csum,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    let expand = |sum: Csum| {
        let mut exact = WideExpansion::with_budget(Some(budget));
        let (high, low) = sum.words();
        exact.try_add_f64(high)?;
        exact.try_add_f64(low)?;
        Ok::<_, volas_numeric::SpillExhausted>(exact)
    };
    linreg_recovery::try_linreg_exact_with_unit(
        &expand(sum_y)?, &expand(sum_xy)?, period, line, 1.0, budget,
    )
}

/// Project wide sums with the same exact formula as the two-word sums.
fn linreg_recover_project(
    amort: &volas_numeric::window::SlidingLinearState<'_>,
    period: usize,
    line: LinregLine,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    amort.with_sums(|sy, sxy| {
        linreg_recovery::try_linreg_exact_with_unit(sy, sxy, period, line, 1.0, budget)
    })
}

/// Linear regression with prices known bounded when `bounded` is true.
///
/// `origin` is part of the input contract: it gives the absolute row index of `data[0]`
/// and aligns batch, resume, and bounded slices on the same rows for bitwise comparison.
pub fn linreg_pass_with(
    data: &[f64],
    period: usize,
    line: LinregLine,
    origin: usize,
    bounded: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if bounded {
        linreg_fit_pass::<true>(data, period, origin, &[], workspace, line)
    } else {
        linreg_fit_pass::<false>(data, period, origin, &[], workspace, line)
    }
}
