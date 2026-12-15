//! Amortized segment recovery for rolling correlation and regression slopes.

mod beta;
pub use beta::SlidingBetaState;

use super::charge_statistic;
use crate::moments;
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::{SpillBudget, SpillExhausted};

#[derive(Clone, Copy)]
pub enum PairStatistic {
    Covariance(usize),
    Correlation,
}

/// Pair sums with request-owned spill storage.
pub struct SlidingPairState<'a> {
    n: usize,
    inf_count: usize,
    sx: WideExpansion<'a>,
    sy: WideExpansion<'a>,
    sxx: WideExpansion<'a>,
    syy: WideExpansion<'a>,
    sxy: WideExpansion<'a>,
}

impl<'a> SlidingPairState<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        let empty = || WideExpansion::with_budget(Some(budget));
        Self {
            n: 0,
            inf_count: 0,
            sx: empty(),
            sy: empty(),
            sxx: empty(),
            syy: empty(),
            sxy: empty(),
        }
    }

    #[inline]
    pub fn try_update(
        &mut self,
        row: (f64, f64),
        enter: bool,
        correlation: bool,
    ) -> Result<(), SpillExhausted> {
        charge_statistic(1);
        if row.0.is_nan() || row.1.is_nan() {
            return Ok(());
        }
        let next_count = if enter { self.n + 1 } else { self.n - 1 };
        if !row.0.is_finite() || !row.1.is_finite() {
            self.n = next_count;
            self.inf_count = if enter { self.inf_count + 1 } else { self.inf_count - 1 };
            return Ok(());
        }
        let (x, y) = row;
        let signed_x = Wide::of(if enter { x } else { -x });
        let signed_y = Wide::of(if enter { y } else { -y });
        let x = Some(Wide::of(x));
        let y = Some(Wide::of(y));
        let sx = self.sx.prepare_accumulation(signed_x, None)?;
        let sy = self.sy.prepare_accumulation(signed_y, None)?;
        let sxy = self.sxy.prepare_accumulation(signed_x, y)?;
        if correlation {
            let sxx = self.sxx.prepare_accumulation(signed_x, x)?;
            let syy = self.syy.prepare_accumulation(signed_y, y)?;
            self.sxx.commit_accumulation(sxx, signed_x, x);
            self.syy.commit_accumulation(syy, signed_y, y);
        }
        self.sx.commit_accumulation(sx, signed_x, None);
        self.sy.commit_accumulation(sy, signed_y, None);
        self.sxy.commit_accumulation(sxy, signed_x, y);
        self.n = next_count;
        Ok(())
    }

    pub fn try_read(&self, statistic: PairStatistic) -> Result<f64, SpillExhausted> {
        let enough = match statistic {
            PairStatistic::Covariance(ddof) => self.n > ddof,
            PairStatistic::Correlation => self.n >= 2,
        };
        if self.inf_count != 0 || !enough {
            return Ok(f64::NAN);
        }
        charge_statistic(
            self.sx.word_count() * self.sy.word_count() * self.sxy.word_count().max(1),
        );
        let xy = self.sxy.try_comoment(&self.sx, &self.sy, self.n)?;
        Ok(match statistic {
            PairStatistic::Covariance(ddof) => {
                let dof = self.n - ddof;
                moments::covariance_from(xy.value(), dof, xy.is_zero(), || {
                    (xy / Wide::of(dof as f64)).value()
                })
            }
            PairStatistic::Correlation => {
                charge_statistic(
                    self.sx.word_count() * self.sx.word_count() * self.sxx.word_count().max(1)
                        + self.sy.word_count()
                            * self.sy.word_count()
                            * self.syy.word_count().max(1),
                );
                let xx = self.sxx.try_comoment(&self.sx, &self.sx, self.n)?;
                let yy = self.syy.try_comoment(&self.sy, &self.sy, self.n)?;
                if xx.is_zero() || yy.is_zero() {
                    return Ok(f64::NAN);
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
        })
    }

    #[inline(always)]
    pub fn can_slide(&self) -> bool {
        // Degree-2 centering forms x·y: with |x|, |y| <= 4, every product
        // expansion stays within 4·4 = 16 = INLINE_WORDS terms.
        const FIRST_WORD_LIMIT: usize = 4;
        self.sx.word_count().max(self.sy.word_count()) <= FIRST_WORD_LIMIT
            && self
                .sxy
                .word_count()
                .max(self.sxx.word_count())
                .max(self.syy.word_count())
                <= WideSum::INLINE_WORDS
    }

    /// Number of finite pairs in the current window.
    pub fn count(&self) -> usize {
        self.n
    }
}

#[cfg(test)]
mod tests {
    use super::{PairStatistic, SlidingPairState};
    use crate::ieee::shift;
    use crate::wide::WideSum;
    use crate::SpillBudget;

    fn correlation(x: &[f64], y: &[f64]) -> f64 {
        let budget = SpillBudget::new(1 << 20);
        let mut pair = SlidingPairState::with_budget(&budget);
        for (&x, &y) in x.iter().zip(y) {
            pair.try_update((x, y), true, true).unwrap();
        }
        pair.try_read(PairStatistic::Correlation).unwrap()
    }

    #[test]
    fn sliding_correlation_propagates_infinite_rows_to_nan() {
        let rows = [1.0, f64::INFINITY, 2.0];
        assert!(correlation(&rows, &rows).is_nan());
    }

    #[test]
    fn sliding_correlation_reads_a_sum_that_needs_three_words() {
        let rows = [1.0, shift(1.0, -120), shift(1.0, -240)];
        assert_eq!(correlation(&rows, &rows), 1.0);
    }

    #[test]
    fn shifted_sum_reports_overflow_in_its_requested_units() {
        assert_eq!(WideSum::of(1.0).try_shifted_csum_words(-2048).unwrap(), (f64::INFINITY, 0.0));
    }

    #[test]
    fn correlation_excludes_missing_pairs_from_its_products() {
        let x = [f64::NAN, 1.0, 2.0];
        let y = [f64::NAN, -1.0, -2.0];
        assert_eq!(correlation(&x, &y), -1.0);
    }
}
