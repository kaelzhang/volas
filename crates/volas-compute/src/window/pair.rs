//! Paired windows carry removable first and product sums, including the
//! product rounding errors and their exponents. Whole columns and windows
//! use the same covariance and correlation trust checks.

use super::{moments::DIRECT_ROWS, win_start};
use crate::missing::is_missing;
use volas_core::float::{shift, Wide, WideSum};
use volas_core::stats;

#[derive(Clone, Copy)]
pub(super) enum Statistic {
    Covariance(usize),
    Correlation,
}

impl Statistic {
    fn minimum(self, minimum: usize) -> usize {
        match self {
            Self::Covariance(ddof) => minimum.max(ddof.saturating_add(1)),
            Self::Correlation => minimum.max(2),
        }
    }
}

#[inline(always)]
fn present((x, y): (f64, f64)) -> bool {
    !is_missing(x) && !is_missing(y)
}

fn direct_at(
    x: &[f64],
    y: &[f64],
    start: usize,
    i: usize,
    minimum: usize,
    statistic: Statistic,
    present_rows: &mut Vec<(f64, f64)>,
) -> f64 {
    #[cfg(test)]
    super::tests::count_work(i + 1 - start);
    present_rows.clear();
    present_rows.extend(
        x[start..=i]
            .iter()
            .copied()
            .zip(y[start..=i].iter().copied())
            .filter(|&row| present(row)),
    );
    let n = present_rows.len();
    let rows = present_rows.iter().copied();
    if n < minimum {
        return f64::NAN;
    }
    match statistic {
        Statistic::Covariance(ddof) => {
            let sum = stats::deviation_products(rows.clone());
            stats::covariance_from(sum, n - ddof, false, || {
                stats::recover_covariance(rows, n, n - ddof)
            })
        }
        Statistic::Correlation => {
            let sums = stats::deviation_sums(rows.clone());
            stats::correlation_from(sums, false, || stats::recover_correlation(rows, n))
        }
    }
}

#[derive(Default)]
struct Pairs {
    n: usize,
    x: WideSum,
    y: WideSum,
    xx: WideSum,
    yy: WideSum,
    xy: WideSum,
}

impl Pairs {
    #[inline]
    fn update(&mut self, row: (f64, f64), enter: bool, correlation: bool) {
        #[cfg(test)]
        super::tests::count_work(1);
        if !present(row) {
            return;
        }
        let (x, y) = row;
        self.n = if enter { self.n + 1 } else { self.n - 1 };
        let signed_x = Wide::of(if enter { x } else { -x });
        let signed_y = Wide::of(if enter { y } else { -y });
        self.x.add(signed_x);
        self.y.add(signed_y);
        self.xy.add_float_product(signed_x, Wide::of(y));
        if correlation {
            self.xx.add_float_product(signed_x, Wide::of(x));
            self.yy.add_float_product(signed_y, Wide::of(y));
        }
    }

    fn centered(&self, a: &WideSum, b: &WideSum, product: &WideSum) -> Wide {
        let mut moment = product.scaled(self.n as f64);
        moment.add_product(a, b, -1.0);
        moment.mean(self.n)
    }

    fn read(&self, statistic: Statistic) -> f64 {
        let xy = self.centered(&self.x, &self.y, &self.xy);
        match statistic {
            Statistic::Covariance(ddof) => {
                let dof = self.n - ddof;
                stats::covariance_from(xy.value(), dof, xy.is_zero(), || {
                    xy.div(Wide::of(dof as f64)).value()
                })
            }
            Statistic::Correlation => {
                let xx = self.centered(&self.x, &self.x, &self.xx);
                let yy = self.centered(&self.y, &self.y, &self.yy);
                if xx.is_zero() || yy.is_zero() {
                    return f64::NAN;
                }
                // Use the same native formula at independent binary units
                // for x and y, before resorting to the retained exponents.
                let [x, x_exp] = xx.words();
                let [y, y_exp] = yy.words();
                let [c, c_exp] = xy.words();
                let x_exp = x_exp as i32;
                let y_exp = y_exp as i32;
                let c_exp = c_exp as i32 - x_exp.div_euclid(2) - y_exp.div_euclid(2);
                let sums = [
                    shift(x, x_exp.rem_euclid(2)),
                    shift(y, y_exp.rem_euclid(2)),
                    shift(c, c_exp),
                ];
                stats::correlation_from(sums, xy.is_zero(), || {
                    stats::correlation_wide([xx, yy, xy])
                })
            }
        }
    }
}

pub(super) fn slide(
    x: &[f64],
    y: &[f64],
    window: usize,
    minimum: usize,
    statistic: Statistic,
) -> Vec<f64> {
    let minimum = statistic.minimum(minimum);
    let mut present_rows = Vec::new();
    if window.min(x.len()) <= DIRECT_ROWS {
        return (0..x.len())
            .map(|i| {
                direct_at(
                    x,
                    y,
                    win_start(i, window),
                    i,
                    minimum,
                    statistic,
                    &mut present_rows,
                )
            })
            .collect();
    }
    let correlation = matches!(statistic, Statistic::Correlation);
    let mut state = Pairs::default();
    (0..x.len())
        .map(|i| {
            if i >= window {
                state.update((x[i - window], y[i - window]), false, correlation);
            }
            state.update((x[i], y[i]), true, correlation);
            if state.n < minimum {
                return f64::NAN;
            }
            if i - win_start(i, window) < DIRECT_ROWS {
                return direct_at(
                    x,
                    y,
                    win_start(i, window),
                    i,
                    minimum,
                    statistic,
                    &mut present_rows,
                );
            }
            state.read(statistic)
        })
        .collect()
}
