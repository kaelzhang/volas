use super::LinregLine;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

pub(crate) fn try_linreg_exact_with_unit(
    sum_y: &WideExpansion<'_>,
    sum_xy: &WideExpansion<'_>,
    period: usize,
    line: LinregLine,
    unit_divisor: u64,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let add_i128_scaled = |acc: &mut WideExpansion<'_>,
                           src: &WideExpansion<'_>,
                           coeff: i128|
     -> Result<(), SpillExhausted> {
        let hi = coeff as f64;
        let lo = (coeff - hi as i128) as f64;
        if hi != 0.0 {
            acc.try_add_scaled(src, hi)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
        }
        if lo != 0.0 {
            acc.try_add_scaled(src, lo)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
        }
        Ok(())
    };
    let q = period as i128;
    let sp = q - 1;
    let sq = sp * (q + 1);
    let factors = [q, sp, q + 1, i128::from(unit_divisor)];
    // The common short-period path has an exactly representable denominator.
    // Otherwise multiply the integer factors as expansions before dividing.
    let denominator = factors.into_iter().try_fold(1u128, |product, factor| {
        product.checked_mul(factor as u128)
    });
    let narrow = denominator.filter(|&denom| {
        denom != 0 && denom.ilog2() + 1 - denom.trailing_zeros() <= f64::MANTISSA_DIGITS
    });
    let mut exact = WideExpansion::with_budget(Some(budget));
    if narrow.is_none() {
        exact.try_add_f64(1.0)?;
        for factor in factors {
            let mut product = WideExpansion::with_budget(Some(budget));
            add_i128_scaled(&mut product, &exact, factor)?;
            exact = product;
        }
    }
    let divide = |numerator: &WideExpansion<'_>| {
        if let Some(denom) = narrow {
            numerator.try_divided_by_wide(Wide::of(denom as f64))
        } else {
            Ok(numerator.try_divided_by_exact_ref(&exact)?.unwrap_or(f64::NAN))
        }
    };
    match line {
        LinregLine::Slope | LinregLine::Angle => {
            // Σ 6·(2j - span)·y_j = 6·span·Σy - 12·Σ(age·y)
            let mut num = WideExpansion::with_budget(Some(budget));
            add_i128_scaled(&mut num, sum_y, 6 * sp)?;
            add_i128_scaled(&mut num, sum_xy, -12)?;
            let slope = divide(&num)?;
            if line == LinregLine::Slope {
                return Ok(slope);
            }
            let degrees = 180.0 / std::f64::consts::PI;
            if slope.abs() <= f64::MIN_POSITIVE {
                let mut scaled = WideExpansion::with_budget(Some(budget));
                scaled.try_add_scaled(&num, degrees)?;
                divide(&scaled)
            } else {
                Ok(slope.atan() * degrees)
            }
        }
        LinregLine::Value | LinregLine::Intercept | LinregLine::Forecast => {
            let two_pos_minus_span: i128 = if line == LinregLine::Value {
                sp
            } else if line == LinregLine::Intercept {
                -sp
            } else {
                q + 1
            };
            // weight(age) = square + 3·(2·pos - span)·(span - 2·age)
            //             = (square + 3·(2·pos - span)·span) - 6·(2·pos - span)·age
            let a = sq + 3 * two_pos_minus_span * sp;
            let b = -6 * two_pos_minus_span;
            let mut num = WideExpansion::with_budget(Some(budget));
            add_i128_scaled(&mut num, sum_y, a)?;
            add_i128_scaled(&mut num, sum_xy, b)?;
            divide(&num)
        }
    }
}
