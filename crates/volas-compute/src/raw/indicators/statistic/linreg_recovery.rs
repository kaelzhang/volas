use super::{LinregLine, linreg_fit_of, linreg_sums};

/// Reuse ordinary rounding when scaling retains the inputs and the projection
/// resolves at the window's scale. Otherwise read a single exact linear form.
#[cold]
#[inline(never)]
pub(super) fn read(rows: &[f64], line: LinregLine, k: f64, sum_x: f64, divisor: f64, project: impl FnOnce(f64, f64) -> f64) -> f64 {
    let (fitted, scale) = crate::range::scaled(rows.iter().copied());
    if crate::range::scaling_preserves_rows(rows, &fitted, scale) {
        let (sum_y, sum_xy) = linreg_sums(&fitted, |_| true);
        let (m, b) = linreg_fit_of::<false>(rows.len() as f64, sum_x, divisor, k / scale, &sum_y, &sum_xy);
        // A projection below the input scale's precision can lose its small
        // terms when the slope and intercept round separately.
        if line == LinregLine::Angle {
            if m.abs() > f64::EPSILON { return project(m * scale, b * scale); }
        } else {
            let value = project(m, b);
            if value.abs() > f64::EPSILON { return value * scale; }
        }
    }
    exact_projection(rows, line)
}

fn exact_projection(rows: &[f64], line: LinregLine) -> f64 {
    let n = rows.len() as f64;
    let span = n - 1.0;
    let square = span * (n + 1.0);
    let position = match line {
        LinregLine::Value => span,
        LinregLine::Intercept => 0.0,
        LinregLine::Forecast => n,
        LinregLine::Slope | LinregLine::Angle => {
            let terms = rows.iter().enumerate().map(|(j, &value)| (6.0 * (2.0 * j as f64 - span), value));
            let denominator = n * square;
            let slope = crate::range::mean_of(terms.clone(), denominator);
            if line == LinregLine::Slope {
                return slope;
            }
            let degrees = 180.0 / std::f64::consts::PI;
            // At this magnitude atan(x) equals x to float64 precision.
            // Convert to degrees before a subnormal slope can round away.
            return if slope.abs() < f64::MIN_POSITIVE {
                crate::range::mean_of(terms, denominator / degrees)
            } else {
                slope.atan() * degrees
            };
        }
    };
    let terms = rows.iter().enumerate().map(|(j, &value)| {
        let weight = square + 3.0 * (2.0 * position - span) * (2.0 * j as f64 - span);
        (weight, value)
    });
    crate::range::mean_of(terms, n * square)
}
