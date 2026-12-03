use super::LinregLine;

/// Read the requested projection as a single linear form of the finite rows
/// when the ordinary fit leaves float64. Rounding the slope and intercept
/// separately would lose a small term that survives in the projection.
#[cold]
#[inline(never)]
pub(super) fn read(rows: &[f64], line: LinregLine) -> f64 {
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
