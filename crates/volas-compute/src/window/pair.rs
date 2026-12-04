//! Paired windows carry removable first and product sums, including the
//! product rounding errors and their exponents. Whole columns and windows
//! use the same covariance and correlation trust checks.

use super::{moments::DIRECT_ROWS, win_start};
use crate::missing::is_missing;
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::moments;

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

volas_numeric::fma_dispatch! {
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
            let sum = moments::deviation_products(rows.clone());
            moments::covariance_from(sum, n - ddof, false, || {
                moments::recover_covariance(rows, n, n - ddof)
            })
        }
        Statistic::Correlation => {
            let sums = moments::deviation_sums(rows.clone());
            moments::correlation_from(sums, false, || moments::recover_correlation(rows, n))
        }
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

    fn read(&self, statistic: Statistic) -> f64 {
        #[cfg(test)]
        super::tests::count_work(
            self.x.word_count() * self.y.word_count() * self.xy.word_count().max(1),
        );
        let xy = self.xy.comoment(&self.x, &self.y, self.n);
        match statistic {
            Statistic::Covariance(ddof) => {
                let dof = self.n - ddof;
                moments::covariance_from(xy.value(), dof, xy.is_zero(), || {
                    (xy / Wide::of(dof as f64)).value()
                })
            }
            Statistic::Correlation => {
                #[cfg(test)]
                super::tests::count_work(
                    self.x.word_count() * self.x.word_count() * self.xx.word_count().max(1)
                        + self.y.word_count() * self.y.word_count() * self.yy.word_count().max(1),
                );
                let xx = self.xx.comoment(&self.x, &self.x, self.n);
                let yy = self.yy.comoment(&self.y, &self.y, self.n);
                if xx.is_zero() || yy.is_zero() {
                    return f64::NAN;
                }
                // Use the same native formula at independent binary units
                // for x and y, before resorting to the retained exponents.
                let (x, x_exp) = xx.parts();
                let (y, y_exp) = yy.parts();
                let (x_scale, y_scale) = (x_exp.div_euclid(2), y_exp.div_euclid(2));
                let sums = [
                    if x_exp & 1 == 0 { x } else { x * 2.0 },
                    if y_exp & 1 == 0 { y } else { y * 2.0 },
                    xy.at(x_scale + y_scale),
                ];
                moments::correlation_from(sums, xy.is_zero(), || {
                    moments::correlation_wide([xx, yy, xy])
                })
            }
        }
    }

    #[inline(always)]
    fn can_slide(&self) -> bool {
        // Degree-2 centering forms x·y: with |x|, |y| <= 4, every product
        // expansion stays within 4·4 = 16 = INLINE_WORDS terms.
        const FIRST_WORD_LIMIT: usize = 4;
        self.x.word_count().max(self.y.word_count()) <= FIRST_WORD_LIMIT
            && self
                .xy
                .word_count()
                .max(self.xx.word_count())
                .max(self.yy.word_count())
                <= WideSum::INLINE_WORDS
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
            let start = win_start(i, window);
            if i - start < DIRECT_ROWS || !state.can_slide() {
                return direct_at(
                    x,
                    y,
                    start,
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
