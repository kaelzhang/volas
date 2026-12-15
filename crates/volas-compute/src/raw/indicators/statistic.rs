pub(crate) use beta::{beta_pass, beta_selected_pass};
use crate::raw::exact_average::Numerator;

mod beta;
pub(crate) mod linreg_recovery;
pub(crate) use beta::{beta_checkpoint_matches, beta_checkpoint_peak, beta_step_at, BETA_STATE};
// ---------------------------------------------------------------------------
// Statistic — rolling regression
// ---------------------------------------------------------------------------

fn linreg_fit_pass<const BOUNDED: bool>(
    data: &[f64],
    period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    line: LinregLine,
) -> volas_core::Result<Vec<f64>> {
    let mut output = crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0)?;
    debug_assert!(period >= crate::LINEAR_REGRESSION_MIN_PERIOD);
    if period > data.len() {
        return Ok(output);
    }
    let live = output.capacity() as u128 * size_of::<f64>() as u128;
    let spill = crate::admission::admit_wide_spill(period, workspace, live)?;
    let (mut sum, mut weighted) = (Numerator::default(), Numerator::default());
    let mut nonfinite = 0usize;
    let mut flat = 0usize;
    for (row, slot) in output.iter_mut().enumerate() {
        weighted.add(sum);
        if row >= period {
            let old = data[row - period];
            if BOUNDED || old.is_finite() {
                sum.add_product(-old, 1);
                weighted.add_product(-old, period);
            } else {
                nonfinite -= 1;
            }
        }
        let value = data[row];
        if BOUNDED || value.is_finite() {
            sum.add_product(value, 1);
            flat = crate::raw::kernels::flat_run_length(data, row, flat, period);
        } else {
            nonfinite += 1;
            flat = 0;
        }
        if row + 1 >= period && nonfinite == 0 {
            *slot = project_regression(&sum, &weighted, period, line, (flat == period).then_some(value), &spill)
                .map_err(|_| crate::admission::spill_error(workspace, "linear regression recovery"))?;
        }
    }
    Ok(output)
}

pub(crate) fn project_regression(
    sum: &Numerator,
    weighted: &Numerator,
    period: usize,
    line: LinregLine,
    flat: Option<f64>,
    spill: &volas_numeric::SpillBudget,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if let Some(level) = flat {
        return Ok(match line {
            LinregLine::Slope | LinregLine::Angle => 0.0,
            LinregLine::Intercept => level,
            LinregLine::Value | LinregLine::Forecast => 0.0 + level,
        });
    }
    linreg_recovery::try_linreg_exact_with_unit(
        &sum.try_expansion(spill)?, &weighted.try_expansion(spill)?, period, line, 1, spill,
    )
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

/// Linear regression with prices known bounded when `bounded` is true.
pub fn linreg_pass_with(
    data: &[f64],
    period: usize,
    line: LinregLine,
    bounded: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if bounded {
        linreg_fit_pass::<true>(data, period, workspace, line)
    } else {
        linreg_fit_pass::<false>(data, period, workspace, line)
    }
}
