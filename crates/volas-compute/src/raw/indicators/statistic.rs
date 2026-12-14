use crate::guard::RowGuard;
pub(crate) use beta::{beta_pass, beta_selected_pass};
use volas_numeric::exact::shifted_terms;
use volas_numeric::exact::{deviation, spread, Accumulator, Anchors, Csum};
use volas_numeric::window::FlatRun;

mod beta;
pub(crate) mod linreg_recovery;
pub use beta::beta_state_admits;
pub(crate) use beta::{beta_step_at, BETA_STATE};
// ---------------------------------------------------------------------------
// Statistic — rolling regression & dispersion
// ---------------------------------------------------------------------------

fn linreg_fit_pass<const BOUNDED: bool, const SELECTED: bool>(
    data: &[f64],
    period: usize,
    rows: RegressionRows<'_>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    line: LinregLine,
) -> volas_core::Result<Vec<f64>> {
    let (out, finite) = linreg_fit_with::<BOUNDED, SELECTED>(data, period, rows, workspace, line)?;
    if finite {
        Ok(out)
    } else {
        drop(out);
        linreg_nonfinite::<SELECTED>(data, period, rows, workspace, line)
    }
}

#[derive(Clone, Copy)]
struct RegressionRows<'a> {
    origin: usize,
    selected: &'a [usize],
}

impl RegressionRows<'_> {
    #[inline(always)]
    fn position<const SELECTED: bool>(self, i: usize) -> usize {
        if SELECTED { self.origin + self.selected[i] } else { self.origin + i }
    }
}

/// Shared block-anchor update for LinearRegression (batch & resume).
/// Re-anchors when the window restarted or `row` enters a new `period`-sized block.
///
/// The absolute row index (`origin + i`) is part of the input contract for block-anchored
/// kernels (`beta`, `linearreg*`, `tsf`): passing the true `origin`
/// preserves bit-for-bit equality across batch, resume, and bounded slices, whereas
/// recomputing a slice from `origin = 0` shifts the anchor phase and can differ by up to
/// 1 ULP.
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
/// batch-anchored, streaming, and borrowed-checkpoint paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linreg_step_and_project(
    slot: &mut Option<LinregRecovery>,
    period: usize,
    line: LinregLine,
    seq: usize,
    k: f64,
    window_has_period: bool,
    full_window: bool,
    has_nonfinite: bool,
    flat: Option<f64>,
    entering: f64,
    leaving: Option<f64>,
    sum_y: &mut Csum,
    sum_xy: &mut Csum,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    mut limit: impl FnMut() -> volas_core::Result<u128>,
    window: impl Fn(usize) -> f64,
) -> volas_core::Result<Option<f64>> {
    let memory = || {
        crate::admission::spill_error(
            workspace,
            "linear regression recovery",
        )
    };
    let mut stepped = false;
    let step_amort = |slot: &mut Option<LinregRecovery>, cap: u128| -> volas_core::Result<()> {
        let amort = if let Some(amort) = slot.as_mut() {
            amort.budget.set_limit(cap).map_err(|_| memory())?;
            amort
        } else {
            let budget = std::sync::Arc::new(volas_numeric::SpillBudget::new(cap));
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
            let cap = limit()?;
            step_amort(slot, cap)?;
            stepped = true;
        } else if !(sum_y.is_exact() && sum_xy.is_exact()) {
            let cap = limit()?;
            let budget = volas_numeric::SpillBudget::new(cap);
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
                let cap = limit()?;
                step_amort(slot, cap)?;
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
        return Ok(Some(line.project::<false>(period, f64::NAN, f64::NAN)));
    }
    match linreg_try_fast_project::<false>(period, line, k, sum_y, sum_xy, flat) {
        Ok(value) => Ok(Some(value)),
        Err(fit_finite) => {
            if !stepped {
                let cap = limit()?;
                step_amort(slot, cap)?;
            }
            let amort = slot.as_ref().expect("stepped linreg recovery");
            let value = linreg_recover_project(&amort.state, period, line, k, fit_finite, &amort.budget)
                .map_err(|_| memory())?;
            Ok(Some(value))
        }
    }
}

fn linreg_nonfinite<const SELECTED: bool>(
    data: &[f64],
    period: usize,
    input_rows: RegressionRows<'_>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    line: LinregLine,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = out.capacity() as u128 * 8;
    let spill_limit = workspace.remaining_for(period, live)?;
    let mut k = data[0];
    let mut prev_pos = None;
    let mut bad = 0usize;
    let mut flat_run = 0;
    let (mut sum_d, mut sum_ad) = (Csum::default(), Csum::default());
    let mut recovery: Option<LinregRecovery> = None;
    for i in 0..n {
        flat_run = if data[i].is_finite() {
            crate::raw::kernels::flat_run_length(data, i, flat_run, period)
        } else {
            0
        };
        let pos = input_rows.position::<SELECTED>(i);
        (k, _) = block_anchor_step(period, prev_pos, pos, Some(data[i]), i == 0, k);
        prev_pos = Some(pos);
        let entering = data[i];
        let came_in = entering.is_finite();
        if !came_in {
            bad += 1;
        }
        let leaving = (i >= period).then(|| data[i - period]);
        let went_out = leaving.is_some_and(f64::is_finite);
        if leaving.is_some() && !went_out {
            bad -= 1;
        }
        if recovery.is_none() {
            linreg_slide_step(
                &mut sum_d,
                &mut sum_ad,
                came_in.then_some(entering),
                leaving.filter(|_| went_out).into_iter().map(|v| (period, v)),
                i > 0,
            );
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        let flat = (flat_run == period).then_some(entering);
        let projected = linreg_step_and_project(
            &mut recovery, period, line, i, k, full, full, bad != 0, flat, entering, leaving,
            &mut sum_d, &mut sum_ad, workspace, || Ok(spill_limit), |j| rows[j],
        )?;
        if let Some(value) = projected {
            out[i] = value;
        }
    }
    Ok(out)
}

volas_numeric::fma_dispatch! {
fn linreg_fit_with[const BOUNDED: bool, const SELECTED: bool]::[BOUNDED, SELECTED](data: &[f64], period: usize, input_rows: RegressionRows<'_>, workspace: &volas_core::materialization::AdmittedWorkspace, line: LinregLine) -> volas_core::Result<(Vec<f64>, bool)> {
    let n = data.len();
    if period < 2 || period > n || input_rows.origin.checked_add(n).is_none() {
        return Ok((crate::pass::alloc_filled(workspace, n, line.project::<BOUNDED>(period, f64::NAN, f64::NAN), 0)?, true));
    }
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let out_bytes = out.capacity() as u128 * 8;
    let spill = std::cell::OnceCell::new();
    let mut k = data[0];
    let mut prev_pos = None;
    let mut finite = true;
    let mut flat_run = 0;
    let (mut sum_d, mut sum_ad) = (Csum::default(), Csum::default());
    for i in 0..n {
        flat_run = crate::raw::kernels::flat_run_length(data, i, flat_run, period);
        let pos = input_rows.position::<SELECTED>(i);
        (k, _) = block_anchor_step(period, prev_pos, pos, Some(data[i]), i == 0, k);
        prev_pos = Some(pos);
        let entering = data[i];
        let leaving = (i >= period).then(|| data[i - period]);
        linreg_slide_step(&mut sum_d, &mut sum_ad, Some(entering), leaving.into_iter().map(|v| (period, v)), i > 0);
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
            if !BOUNDED { finite &= sum_d.value().is_finite() && sum_ad.value().is_finite(); }
            if finite {
                let budget = crate::admission::lazy_sum_recovery(&spill, period, workspace, out_bytes)?;
                (sum_d, sum_ad) = linreg_sums(rows, |_| true, Some(budget))
                    .map_err(|_| crate::admission::spill_error(workspace, "linear regression recovery"))?;
                if !BOUNDED { finite &= sum_d.is_exact() && sum_ad.is_exact(); }
            }
        }
        if !full {
            continue;
        }
        let flat = (flat_run == period).then_some(entering);
        let value = match linreg_try_fast_project::<BOUNDED>(period, line, k, &sum_d, &sum_ad, flat) {
            Ok(value) => value,
            Err(_) => {
                finite = false;
                f64::NAN
            }
        };
        out[i] = value;
    }
    let finite = finite && sum_d.value().is_finite() && sum_ad.value().is_finite();
    Ok((out, finite))
}
}

/// The fit sums `(Σy, Σ age·y)` of one window's `rows` (oldest first, the newest at age
/// 0), of the rows `admit` keeps — every re-sum, and a window holding a bad row (out of
/// the slide's loop).
#[cold]
#[inline(never)]
fn linreg_sums(
    rows: &[f64],
    admit: impl Fn(f64) -> bool,
    budget: Option<&volas_numeric::SpillBudget>,
) -> std::result::Result<(Csum, Csum), volas_numeric::SpillExhausted> {
    linreg_sums_by(rows, |y| admit(y).then_some(y), budget)
}

fn linreg_sums_by(
    rows: &[f64],
    term: impl Fn(f64) -> Option<f64>,
    budget: Option<&volas_numeric::SpillBudget>,
) -> std::result::Result<(Csum, Csum), volas_numeric::SpillExhausted> {
    linreg_sums_iter(rows.iter().copied().map(&term), rows.len(), budget)
}

pub(crate) fn linreg_sums_iter(
    rows: impl Iterator<Item = Option<f64>> + Clone,
    period: usize,
    budget: Option<&volas_numeric::SpillBudget>,
) -> std::result::Result<(Csum, Csum), volas_numeric::SpillExhausted> {
    let fast: [Csum; 2] = linreg_sums_in(rows.clone(), period);
    let [sum_y, sum_xy] = Csum::try_settle(fast, budget, |[sum_y, sum_xy]| {
        for (j, value) in rows.enumerate() {
            if let Some(v) = value {
                sum_y.try_add(v)?;
                sum_xy.try_add_product((period - 1 - j) as f64, v)?;
            }
        }
        Ok(())
    })?;
    Ok((sum_y, sum_xy))
}

volas_numeric::fma_dispatch! {
/// [`linreg_sums`] over an [`Accumulator`].
fn linreg_sums_in[A: Accumulator]::[A](rows: impl Iterator<Item = Option<f64>>, period: usize) -> [A; 2] {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(period);
    let (mut sum_y, mut sum_xy) = (A::default(), A::default());
    for (j, value) in rows.enumerate() {
        if let Some(v) = value {
            sum_y.add(v);
            sum_xy.add_prod((period - 1 - j) as f64, v);
        }
    }
    [sum_y, sum_xy]
}
}

/// The fit `(m, b)` of a window of `p` rows from its exact sums `Σy`, `Σ age·y`
/// (`sum_x`, `divisor` from [`linreg_x_sums`]), read on the data shifted by `k`, the
/// window's anchor-row value ([`deviation`]): `m = (p·Σ age·(y − k) − Σage·Σ(y − k)) /
/// divisor`, `b = k + (Σ(y − k) − m·Σage) / p` — within `90·2⁻⁵³·R/(p + 1) + 2⁻⁵³·|m|`
/// of the exact slope for a window of range `R`, exactly 0 for a flat window. A window
/// holding a non-finite value reads its IEEE value.
#[inline(always)]
fn linreg_fit_of<const BOUNDED: bool>(p: f64, sum_x: f64, divisor: f64, k: f64, sum_y: &Csum, sum_xy: &Csum) -> (f64, f64) {
    let total = sum_y.value();
    let total_xy = sum_xy.value();
    // Self-subtraction is zero exactly for finite sums; unlike is_finite this
    // needs no integer infinity threshold materialized on each full window.
    #[allow(clippy::eq_op)]
    let finite = total - total == 0.0;
    if !BOUNDED && !finite {
        return linreg_ieee_fit(p, sum_x, divisor, total, total_xy);
    }
    let dy = deviation(sum_y, p, k);
    let m = (p * deviation(sum_xy, sum_x, k) - sum_x * dy) / divisor;
    let m = if m == 0.0 { 0.0 } else { m };
    (m, k + (dy - m * sum_x) / p)
}

#[inline(always)]
fn fit_is_finite(fit: (f64, f64)) -> bool {
    // Self-subtraction is zero exactly for a finite value.
    #[allow(clippy::eq_op)]
    { (fit.0 - fit.0 == 0.0) & (fit.1 - fit.1 == 0.0) }
}

#[inline(always)]
fn linreg_projection_fits(
    fit: (f64, f64), value: f64, line: LinregLine, period: usize, k: f64,
    sum: &Csum, weighted: &Csum,
) -> bool {
    if !fit_is_finite(fit) || !value.is_finite() || !sum.is_exact() || !weighted.is_exact() {
        return false;
    }
    let (m, b) = fit;
    let n = period as f64;
    // Only a window of exact zeros is level zero: a tiny sum can underflow its
    // per-row level to zero although the fit it implies does not vanish.
    if k == 0.0 && sum.value() == 0.0 && weighted.value() == 0.0 {
        return true;
    }
    let level = k.abs().max(sum.value().abs() / n)
        .max(weighted.value().abs() / (n * n));
    if level <= volas_numeric::ieee::MOMENT_LOWEST {
        return false;
    }
    // A projection involving nearly opposite fit terms inherits their errors.
    let noise = level * (32.0 * f64::EPSILON);
    match line {
        LinregLine::Slope | LinregLine::Angle => m.abs() > noise / n,
        LinregLine::Intercept => b.abs() > noise,
        LinregLine::Value | LinregLine::Forecast => {
            let x = if matches!(line, LinregLine::Value) { (period - 1) as f64 } else { n };
            value.abs() > noise && 0.25 * b.abs() + 0.25 * (m * x).abs() <= value.abs()
        }
    }
}

#[cold]
#[inline(never)]
fn linreg_ieee_fit(p: f64, sum_x: f64, divisor: f64, total: f64, total_xy: f64) -> (f64, f64) {
    let m = (p * total_xy - sum_x * total) / divisor;
    (m, (total - m * sum_x) / p)
}

/// The fit's closed-form `x` sums over ages `0..period`: `(Σx, Σx·Σx − period·Σx²)`.
/// `Σx² = (period−1)·period·(2·period−1)/6` is formed in `u128` — exact for every
/// period a series can have (in `usize` it overflows from period 2,097,153) — and
/// rounded to `f64` once. Past 2⁴² the product leaves `u128` too: a period no series
/// meets, whose sums are formed in `f64` so the function stays total.
fn linreg_x_sums(period: usize) -> (f64, f64) {
    let p = period as f64;
    let sum_x = p * period.saturating_sub(1) as f64 * 0.5;
    let q = period as u128;
    let sum_x_sqr = q
        .checked_mul(q.saturating_sub(1))
        .and_then(|v| v.checked_mul((2 * q).saturating_sub(1)))
        .map_or_else(|| (p - 1.0) * p * (2.0 * p - 1.0) / 6.0, |v| (v / 6) as f64);
    (sum_x, sum_x * sum_x - p * sum_x_sqr)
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

/// Rolling population variance over `period`: `(Σd² − (Σd)²/p) / p` on the data shifted
/// by the window's anchor-row value (`d = x − K`, see [`volas_numeric::exact`]'s second moments),
/// O(n) via sliding exact sums of `x` and `d²` in TA-Lib's operation order (add the
/// current row, read, drop the trailing one) — within `(36p + 2)·2⁻⁵³` of the exact
/// variance however the window's level dwarfs its spread, never negative, exactly zero
/// for a flat window (TA-Lib's one-pass `Σx²/p − (Σx/p)²` instead cancels to rounding
/// noise, which can be negative). NaN during warm-up. Shared by `var` and
/// `stddev`. Window-local: a non-finite row affects only the windows holding it (a
/// window holding one is NaN — see [`crate::guard`]).
fn rolling_var(
    data: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    stddev: Option<f64>,
) -> volas_core::Result<Vec<f64>> {
    let (mut out, finite) = rolling_var_with(data, period, origin, workspace)?;
    if !finite {
        drop(out);
        return var_nonfinite(data, period, origin, workspace, stddev);
    }
    if stddev.is_some() {
        for v in &mut out {
            *v = var_read(*v, stddev);
        }
    }
    Ok(out)
}

/// Standard-deviation batch pass admitted under `workspace`.
pub fn stddev_pass(
    data: &[f64],
    period: usize,
    nbdev: f64,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    rolling_var(data, period, origin, workspace, Some(nbdev))
}

pub(crate) fn stddev_selected_pass(
    data: &[f64],
    period: usize,
    nbdev: f64,
    origin: usize,
    positions: &[usize],
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let reach = positions.last().copied().unwrap_or(0);
    if data.is_empty() || period == 0 || data.len() != positions.len() || origin.checked_add(reach).is_none() {
        return crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0);
    }
    var_nonfinite_with(data, period, origin, Some(positions), workspace, Some(nbdev))
}

#[cold]
#[inline(never)]
fn var_nonfinite(
    data: &[f64],
    period: usize,
    origin: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    stddev: Option<f64>,
) -> volas_core::Result<Vec<f64>> {
    var_nonfinite_with(data, period, origin, None, workspace, stddev)
}

#[cold]
#[inline(never)]
fn var_nonfinite_with(
    data: &[f64],
    period: usize,
    origin: usize,
    positions: Option<&[usize]>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    stddev: Option<f64>,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let p = period as f64;
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let live = out.capacity() as u128 * 8;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let memory = || {
        crate::admission::spill_error(workspace, "variance recovery")
    };
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<2>::with_budget(Some(&spill));
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut guard = crate::guard::NonFiniteRows::default();
    let mut run = FlatRun::default();
    let mut amort = volas_numeric::window::SlidingVariance::anchored(origin, Some(&spill));
    let row = |j: usize| data[j];
    for i in 0..n {
        let x = data[i];
        let anchor = block_anchor_at(origin, period, i, positions, &mut anchors);
        if anchor {
            k = x;
        }
        let entering = guard.enter(x.is_finite()).then(|| shifted_terms(x, k));
        let full = i + 1 >= period;
        let start = (i + 1).saturating_sub(period);
        let cur_sums = shifted
            .try_step(anchor, full, start..=i, None, entering, |j| {
                let v = data[j];
                (v.is_finite()).then(|| shifted_terms(v, k))
            })
            .map_err(|_| memory())?;
        if !full {
            continue;
        }
        if guard.clean() && amort.try_advance_passthrough(i, period, &row).is_err() {
            return Err(memory());
        }
        let mut recover_err = false;
        let mut recover = || match amort
            .try_step(i, period, &row)
            .and_then(|()| amort.try_read_var_stat(stddev))
        {
            Ok(v) => v,
            Err(_) => {
                recover_err = true;
                f64::NAN
            }
        };
        let value = if !guard.clean() {
            f64::NAN
        } else if let Some(sums) = cur_sums {
            var_of_sums(&sums, k, p, stddev, |c| {
                if c.is_finite() && volas_numeric::window::constant(k, || run.equal(i, period, k, row)) {
                    var_read(c / p, stddev)
                } else {
                    recover()
                }
            })
        } else {
            recover()
        };
        if recover_err {
            return Err(memory());
        }
        let old = data[i + 1 - period];
        if guard.leave(old.is_finite()) && shifted.try_retire(shifted_terms(old, k)).is_err() {
            return Err(memory());
        }
        // SAFETY: `i < n`, the buffer's length.
        out[i] = value;
    }
    Ok(out)
}

volas_numeric::fma_dispatch! {
fn rolling_var_with(data: &[f64], period: usize, origin: usize, workspace: &volas_core::materialization::AdmittedWorkspace) -> volas_core::Result<(Vec<f64>, bool)> {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return Ok((crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?, true));
    }
    let p = period as f64;
    let mut sums = [Csum::default(); 2];
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut finite = true;
    let mut level = true;
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let out_bytes = out.capacity() as u128 * 8;
    let spill = std::cell::OnceCell::new();
    for i in 0..n {
        let x = data[i];
        let anchor = anchors.step();
        if anchor {
            k = x;
        }
        for (s, t) in sums.iter_mut().zip(shifted_terms(x, k)) {
            s.add(t);
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if anchor || (full && !sums.iter().all(Csum::is_exact)) {
            level &= volas_numeric::ieee::level(k);
            finite &= sums.iter().all(|s| s.value().is_finite());
            if finite {
                let budget = crate::admission::lazy_sum_recovery(&spill, period, workspace, out_bytes)?;
                sums = Csum::try_of_rows(rows.iter().map(|&x| shifted_terms(x, k)), Some(budget))
                    .map_err(|_| crate::admission::spill_error(workspace, "variance recovery"))?;
                finite &= sums.iter().all(Csum::is_exact);
            }
        }
        if !full {
            continue;
        }
        let (_, c) = spread(p, &sums[0], k, &sums[1]);
        finite &= c.is_finite();
        let value = c / p;
        let old = data[i + 1 - period];
        for (s, t) in sums.iter_mut().zip(shifted_terms(old, k)) {
            s.sub(t);
        }
        out[i] = value;
    }
    let finite = finite && sums.iter().all(|s| s.value().is_finite());
    Ok((out, finite && (level || volas_numeric::ieee::slice_is_ordinary(data))))
}
}

/// The statistic a variance kernel emits for the population variance `variance`: the
/// variance itself, or with `Some(nbdev)` that many standard deviations (0 for a flat
/// window, whose variance is not positive).
#[inline(always)]
fn var_read(variance: f64, stddev: Option<f64>) -> f64 {
    match stddev {
        None => variance,
        Some(_) if variance.is_nan() => f64::NAN,
        Some(nbdev) if variance > 0.0 => variance.sqrt() * nbdev,
        Some(_) => 0.0,
    }
}

/// The variance statistic ([`var_read`]) of a window of `p` rows from its exact sums
/// `[Σx, Σ(x − k)²]` ([`shifted_terms`]): `(Σd² − (Σd)²/p) / p` where that centred sum
/// is in the trusted range ([`volas_numeric::window`]), else whatever `doubt` settles it as.
#[inline(always)]
fn var_of_sums([sum, sq]: &[Csum; 2], k: f64, p: f64, stddev: Option<f64>, doubt: impl FnOnce(f64) -> f64) -> f64 {
    let c = spread(p, sum, k, sq).1;
    if volas_numeric::ieee::trusted(c) { var_read(c / p, stddev) } else { doubt(c) }
}

// ---------------------------------------------------------------------------
// Statistic — two-series relationships
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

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

/// The fitted line `b + m·x` at age `x` (LINEARREG at `period − 1`, TSF at `period`), the
/// one owner for the batch pass and the step: a fit of finite `m`, `b` whose point
/// overflows on the way although it is a number is formed scaled into range.
#[inline(always)]
fn linreg_point(m: f64, b: f64, x: f64) -> f64 {
    let value = b + m * x;
    if value.is_finite() { value } else { linreg_point_wide(m, b, x) }
}

#[cold]
#[inline(never)]
fn linreg_point_wide(m: f64, b: f64, x: f64) -> f64 {
    volas_numeric::scale::widened([m, b], 1, |[m, b]| b + m * x)
}

impl LinregLine {
    /// Single projection rule for all 5 linear regression outputs, shared by batch and resume.
    #[inline(always)]
    pub(crate) fn project<const BOUNDED: bool>(self, period: usize, slope: f64, intercept: f64) -> f64 {
        let point = |x| if BOUNDED { intercept + slope * x } else { linreg_point(slope, intercept, x) };
        match self {
            Self::Value => point(period.saturating_sub(1) as f64),
            Self::Slope => slope,
            Self::Intercept => intercept,
            Self::Angle => slope.atan() * (180.0 / std::f64::consts::PI),
            Self::Forecast => point(period as f64),
        }
    }
}

/// Fast-path linear regression projection shared by batch and resume.
/// Returns `Ok(value)` when the fast fit is trusted, or `Err(fit_is_finite)` when recovery is needed.
#[inline(always)]
pub(crate) fn linreg_try_fast_project<const BOUNDED: bool>(
    period: usize,
    line: LinregLine,
    anchor: f64,
    sum_y: &Csum,
    sum_xy: &Csum,
    flat: Option<f64>,
) -> Result<f64, bool> {
    if let Some(level) = flat {
        return Ok(line.project::<BOUNDED>(period, 0.0, level));
    }
    let (sum_x, divisor) = linreg_x_sums(period);
    let fit = linreg_fit_of::<BOUNDED>(period as f64, sum_x, divisor, anchor, sum_y, sum_xy);
    let projected = line.project::<BOUNDED>(period, fit.0, fit.1);
    if linreg_projection_fits(fit, projected, line, period, anchor, sum_y, sum_xy) {
        Ok(projected)
    } else {
        Err(fit_is_finite(fit))
    }
}

/// Budgeted loss-of-precision recovery projection shared by batch and resume.
#[cold]
#[inline(never)]
pub(crate) fn linreg_recover_project(
    amort: &volas_numeric::window::SlidingLinearState<'_>,
    period: usize,
    line: LinregLine,
    anchor: f64,
    fit_finite: bool,
    budget: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if fit_finite {
        amort.with_sums(|sy, sxy| {
            linreg_recovery::try_linreg_exact_with_unit(sy, sxy, period, line, 1.0, budget)
        })
    } else {
        let (sum_x, divisor) = linreg_x_sums(period);
        linreg_recovery::read_sliding(
            amort,
            period,
            line,
            anchor,
            (sum_x, divisor),
            budget,
            |m, b| line.project::<false>(period, m, b),
        )
    }
}

/// Linear regression with prices known bounded when `bounded` is true.
///
/// `origin` is part of the input contract: it gives the absolute row index of `data[0]`
/// and determines the `period`-sized block-anchor shift used to center `y - k`. Passing
/// the true `origin` preserves bit-for-bit equality across batch, resume, and bounded
/// slices; recomputing a slice with `origin = 0` shifts the anchor phase and can differ
/// by up to 1 ULP.
pub fn linreg_pass_with(
    data: &[f64],
    period: usize,
    line: LinregLine,
    origin: usize,
    bounded: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let rows = RegressionRows { origin, selected: &[] };
    if bounded { linreg_fit_pass::<true, false>(data, period, rows, workspace, line) }
    else { linreg_fit_pass::<false, false>(data, period, rows, workspace, line) }
}

/// Fit selected residuals using their absolute bar positions for the anchor phase.
pub(super) fn linreg_residuals(
    data: &[f64],
    period: usize,
    origin: usize,
    selected: &[usize],
    bounded: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let rows = RegressionRows { origin, selected };
    if bounded {
        linreg_fit_pass::<true, true>(data, period, rows, workspace, LinregLine::Value)
    } else {
        linreg_fit_pass::<false, true>(data, period, rows, workspace, LinregLine::Value)
    }
}
