//! Dtype-preserving reductions, cumulative operations, selection and ranks for columns.

use std::cmp::Ordering;

use volas_numeric::{exact::SliceSum, product::ScaledProduct};

use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::{reserve_row_storage, MemoryBudget};
use crate::numeric::{overflow, Numeric};

/// Cumulative sum (pandas `cumsum`, skipna=True), dtype-preserving; an integer
/// overflow is an error.
pub fn cumsum<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    if T::DTYPE.is_float() {
        return float_cumsum(v, &MemoryBudget::host_default());
    }
    running(v, T::ZERO, T::checked_add, "cumsum")
}

/// Advance a checked integer accumulator for each value.
fn running<T: Numeric>(
    v: &[T],
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
) -> Result<Vec<T>> {
    let mut acc = seed;
    try_collect(v.len(), v.iter().map(|&x| {
        acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
        Ok(acc)
    }))
}

/// Collect `n` fallible values into an exactly sized buffer (a `Result` collect
/// cannot see the length, so it would grow its buffer by doubling).
pub(crate) fn try_collect<T>(n: usize, items: impl Iterator<Item = Result<T>>) -> Result<Vec<T>> {
    let mut out = crate::reserve_rows(n, "column values")?;
    for item in items {
        out.push(item?);
    }
    Ok(out)
}

/// Cumulative maximum (pandas `cummax`, skipna=True), dtype-preserving.
pub fn cummax<T: Numeric>(v: &[T]) -> Vec<T> {
    cum_extreme(v, true)
}

/// Cumulative minimum (pandas `cummin`, skipna=True), dtype-preserving.
pub fn cummin<T: Numeric>(v: &[T]) -> Vec<T> {
    cum_extreme(v, false)
}

/// Running extreme over dense values, retaining a participating NaN.
fn cum_extreme<T: Numeric>(v: &[T], want_max: bool) -> Vec<T> {
    let mut acc: Option<T> = None;
    v.iter()
        .map(|&x| {
            let next = match acc {
                Some(a) if a.is_nan_value() => a,
                Some(_a) if x.is_nan_value() => x,
                Some(a) if (want_max && x <= a) || (!want_max && x >= a) => a,
                _ => x,
            };
            acc = Some(next);
            next
        })
        .collect()
}

/// Dtype-preserving element-wise absolute value. A NaN keeps its payload.
/// The absolute value of the minimum integer overflows its dtype.
pub fn abs<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    try_collect(v.len(), v.iter().map(|&x| {
        if x.is_nan_value() {
            Ok(x)
        } else {
            x.checked_abs().ok_or_else(|| overflow(T::DTYPE, "abs"))
        }
    }))
}

/// Cumulative product (pandas `cumprod`, skipna=True), dtype-preserving; an
/// integer overflow is an error.
pub fn cumprod<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    if T::DTYPE.is_float() {
        return Ok(float_running(v, ScaledProduct::default(), ScaledProduct::multiply, product_value::<T>).collect());
    }
    running(v, T::ONE, T::checked_mul, "cumprod")
}

/// Sum a dense slice, using zero as the identity. Integer overflow is checked.
pub fn sum<T: Numeric>(v: &[T]) -> Result<T> {
    if T::DTYPE.is_float() {
        return float_sum(v, &MemoryBudget::host_default());
    }
    fold(v.iter().copied(), T::ZERO, T::checked_add, "sum")
}

/// One exact floating accumulator lives beside the output while the column runs.
pub(crate) fn sum_scratch_bytes(dtype: DType, rows: usize) -> u128 {
    if dtype.is_float() && rows != 0 { size_of::<SliceSum>() as u128 } else { 0 }
}

fn float_sum<T: Numeric>(v: &[T], budget: &MemoryBudget) -> Result<T> {
    if v.is_empty() {
        return Ok(T::ZERO);
    }
    budget.check_transient(v.len(), sum_scratch_bytes(T::DTYPE, v.len()), "floating sum bytes")?;
    Ok(float_fold(v, SliceSum::default(), SliceSum::add, sum_value::<T>))
}

fn float_cumsum<T: Numeric>(v: &[T], budget: &MemoryBudget) -> Result<Vec<T>> {
    let mut out = Vec::new();
    let rows = v.len();
    if rows == 0 {
        return Ok(out);
    }
    let bytes = (rows as u128).saturating_mul(size_of::<T>() as u128);
    budget.check_transient(rows, bytes.saturating_add(sum_scratch_bytes(T::DTYPE, rows)), "floating cumsum bytes")?;
    reserve_row_storage(rows, "floating cumsum rows", |n| out.try_reserve_exact(n))?;
    out.extend(float_running(v, SliceSum::default(), SliceSum::add, sum_value::<T>));
    Ok(out)
}

/// Multiply a dense slice, using one as the identity. Integer overflow is checked.
pub fn prod<T: Numeric>(v: &[T]) -> Result<T> {
    if T::DTYPE.is_float() {
        return Ok(float_fold(v, ScaledProduct::default(), ScaledProduct::multiply, product_value::<T>));
    }
    fold(v.iter().copied(), T::ONE, T::checked_mul, "prod")
}

fn float_fold<T: Numeric, A>(
    v: &[T],
    mut acc: A,
    advance: impl Fn(&mut A, f64),
    read: impl Fn(&A) -> f64,
) -> T {
    for &x in v {
        advance(&mut acc, x.to_f64());
    }
    T::try_from_f64(read(&acc)).expect("a floating result fits its own dtype")
}

fn float_running<'a, T: Numeric, A: 'a>(
    v: &'a [T],
    mut acc: A,
    advance: impl Fn(&mut A, f64) + 'a,
    read: impl Fn(&A) -> f64 + 'a,
) -> impl Iterator<Item = T> + 'a {
    v.iter().map(move |&x| {
        advance(&mut acc, x.to_f64());
        T::try_from_f64(read(&acc)).expect("a floating result fits its own dtype")
    })
}

fn sum_value<T: Numeric>(sum: &SliceSum) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(sum.total_f32()) } else { sum.total() }
}

fn product_value<T: Numeric>(product: &ScaledProduct) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(product.total_f32()) } else { product.total() }
}

/// The checked reduction behind `sum` and `prod` over participating values.
pub fn fold<T: Numeric>(
    xs: impl Iterator<Item = T>,
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
) -> Result<T> {
    let mut acc = seed;
    for x in xs {
        acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
    }
    Ok(acc)
}

/// Reduce the extreme of a dense slice, propagating NaN and returning `None` when empty.
pub fn extreme<T: Numeric>(v: &[T], want_max: bool) -> Option<T> {
    let mut it = v.iter().copied();
    let first = it.next()?;
    Some(it.fold(first, |a, x| {
        if a.is_nan_value() {
            a
        } else if x.is_nan_value() || (want_max && x > a) || (!want_max && x < a) {
            x
        } else {
            a
        }
    }))
}

/// How tied values share ranks (pandas `rank(method=)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankMethod {
    /// Mean of the tied positions (pandas default).
    Average,
    /// Lowest tied position.
    Min,
    /// Highest tied position.
    Max,
    /// Distinct, in order of appearance.
    First,
    /// Ties share one rank; the next group is +1 (no gaps).
    Dense,
}

/// Rank ordinary values and keep NaN positions. Percentage rank uses the number
/// of ordinary cells, or the maximum dense rank for `Dense`.
pub fn rank(v: &[f64], method: RankMethod, ascending: bool, pct: bool) -> Vec<f64> {
    rank_by(
        v.len(),
        |i| !v[i].is_nan(),
        |a, b| v[a].partial_cmp(&v[b]).unwrap(),
        method,
        ascending,
        pct,
    )
}

/// Order-based rank over `n` positions, driven by an `is_valid` predicate and a
/// total `cmp` over present positions — so the one rank algorithm (tie handling,
/// `pct`) serves every ordered dtype (numeric by value, `str` lexically,
/// `datetime` by raw `i64`), not just `f64`. Invalid positions rank `NaN`; `cmp`
/// is only ever called on positions that pass `is_valid`.
pub fn rank_by(
    n: usize,
    is_valid: impl Fn(usize) -> bool,
    cmp: impl Fn(usize, usize) -> Ordering,
    method: RankMethod,
    ascending: bool,
    pct: bool,
) -> Vec<f64> {
    let mut idx: Vec<usize> = Vec::with_capacity(n);
    idx.extend((0..n).filter(|&i| is_valid(i)));
    let cnt = idx.len();
    // Sort surviving positions by value (stable, so `First` keeps input order).
    idx.sort_unstable_by(|&a, &b| {
        let order = cmp(a, b);
        let order = if ascending { order } else { order.reverse() };
        order.then_with(|| a.cmp(&b))
    });

    let mut out = vec![f64::NAN; n];
    let mut dense_rank = 0.0;
    let mut i = 0;
    while i < idx.len() {
        // [i, j) is a run of tied values (equal regardless of sort direction).
        let mut j = i + 1;
        while j < idx.len() && cmp(idx[j], idx[i]) == Ordering::Equal {
            j += 1;
        }
        dense_rank += 1.0;
        for (k, &pos) in idx[i..j].iter().enumerate() {
            out[pos] = match method {
                RankMethod::Average => (i + j + 1) as f64 / 2.0, // mean of 1-based [i+1, j]
                RankMethod::Min => (i + 1) as f64,
                RankMethod::Max => j as f64,
                RankMethod::First => (i + k + 1) as f64,
                RankMethod::Dense => dense_rank,
            };
        }
        i = j;
    }

    if pct && cnt > 0 {
        let denom = if method == RankMethod::Dense {
            dense_rank
        } else {
            cnt as f64
        };
        for x in out.iter_mut() {
            if !x.is_nan() {
                *x /= denom;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nan() -> f64 {
        f64::NAN
    }

    fn eq(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(&x, &y)| (x == y) || (x.is_nan() && y.is_nan()))
    }

    #[test]
    fn dense_cumulatives_propagate_nan() {
        assert!(eq(&cumsum(&[1.0, nan(), 2.0, 3.0]).unwrap(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(&cummax(&[1.0, nan(), 2.0, 4.0]), &[1.0, nan(), nan(), nan()]));
        assert!(eq(&cummin(&[3.0, nan(), 1.0, 2.0]), &[3.0, nan(), nan(), nan()]));
        assert!(eq(&cumprod(&[1.0, nan(), 2.0, 4.0]).unwrap(), &[1.0, nan(), nan(), nan()]));
        // leading NaN: accumulator stays unset until the first finite value
        assert!(eq(&cummax(&[nan(), 5.0, 3.0]), &[nan(), nan(), nan()]));
        assert!(eq(&cumsum(&[]).unwrap(), &[]));
        // integer overflow is an error, never a wrap
        assert!(cumsum(&[i64::MAX, 1]).is_err());
        assert!(cumprod(&[i64::MAX, 2]).is_err());
        assert!(abs(&[i64::MIN]).is_err());
        assert_eq!(abs(&[-2_i64, 3]).unwrap(), vec![2, 3]);
        assert!(eq(&abs(&[-2.0, nan()]).unwrap(), &[2.0, nan()]));
    }

    #[test]
    fn floating_sum_and_cumsum_admit_the_co_resident_peak() {
        use crate::{Column, ColumnOp, ColumnOpPlan, UnaryOp, VolasError};

        let separated: Vec<_> = (0..17).map(|i| 2f64.powi(60 * i)).collect();
        let huge = 2f64.powi(1023);
        for (values, expected) in [(separated, 2f64.powi(960)), (vec![huge; 2], f64::INFINITY)] {
            let input = Column::f64(values.clone());
            let before = input.clone();
            let scratch = size_of::<SliceSum>() as u64;
            let output = (values.len() * size_of::<f64>()) as u64;
            let cap = |bytes| MemoryBudget::with_cap(Some(bytes));
            let plan = || ColumnOpPlan::for_columns(std::slice::from_ref(&input), ColumnOp::Unary(UnaryOp::CumSum), "cumsum");

            assert_eq!(float_sum(&values, &cap(scratch)), Ok(expected));
            assert!(matches!(float_sum(&values, &cap(scratch - 1)), Err(VolasError::Memory(_))));
            assert_eq!(plan().peak_bytes(), u128::from(scratch + output));
            let mut too_small = cap(scratch + output - 1);
            assert!(matches!(plan().admit(&mut too_small), Err(VolasError::Memory(_))));
            assert!(matches!(float_cumsum(&values, &too_small), Err(VolasError::Memory(_))));
            assert_eq!(too_small.committed(), 0);

            let mut exact = cap(scratch + output);
            let mut admitted = plan().admit(&mut exact).unwrap();
            let result = Column::f64(float_cumsum(&values, &cap(scratch + output)).unwrap());
            admitted.record_output(0, &input, &result);
            admitted.finish();
            assert_eq!(exact.committed(), u128::from(output));
            assert_eq!(result.get_f64(values.len() - 1), expected);
            assert_eq!(before.to_f64_vec(), input.to_f64_vec());
            assert_eq!(input.to_f64_vec().unwrap(), values);
        }
    }

    #[test]
    fn dense_reductions_propagate_nan_and_preserve_dtype() {
        // A participating NaN propagates. An empty slice gives the identity.
        assert!(prod(&[1.0, nan(), 2.0, 3.0]).unwrap().is_nan());
        assert!(prod(&[nan(), nan()]).unwrap().is_nan());
        assert_eq!(prod::<f64>(&[]), Ok(1.0));
        assert!(sum(&[1.0, nan(), 2.0, 3.0]).unwrap().is_nan());
        assert_eq!(sum::<f64>(&[]), Ok(0.0));
        // int: native i64, checked (an overflow is an error, never a wrap)
        assert_eq!(sum(&[1_i64, 2, 3]), Ok(6));
        assert_eq!(prod(&[2_i64, 3, 4]), Ok(24));
        assert!(sum(&[i64::MAX, 1]).is_err());
        assert!(prod(&[i64::MAX, 2]).is_err());
        // An extreme propagates NaN and returns None for an empty slice.
        assert!(extreme(&[3.0, nan(), 1.0, 2.0], false).unwrap().is_nan());
        assert!(extreme(&[3.0, nan(), 1.0, 2.0], true).unwrap().is_nan());
        assert_eq!(extreme(&[1_i64, 5, 2], true), Some(5));
        assert_eq!(extreme::<f64>(&[], false), None);
        assert!(extreme(&[nan(), nan()], true).unwrap().is_nan());
    }

    #[test]
    fn rank_methods_and_pct() {
        use RankMethod::*;
        let v = [3.0, 1.0, 1.0, 2.0, nan()];
        let r = |m, asc, pct| rank(&v, m, asc, pct);
        assert!(eq(&r(Average, true, false), &[4.0, 1.5, 1.5, 3.0, nan()]));
        assert!(eq(&r(Min, true, false), &[4.0, 1.0, 1.0, 3.0, nan()]));
        assert!(eq(&r(Max, true, false), &[4.0, 2.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(First, true, false), &[4.0, 1.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(Dense, true, false), &[3.0, 1.0, 1.0, 2.0, nan()]));
        // descending
        assert!(eq(&r(Min, false, false), &[1.0, 3.0, 3.0, 2.0, nan()]));
        // pct: average / count(=4); dense / max-dense(=3)
        assert!(eq(&r(Average, true, true), &[1.0, 0.375, 0.375, 0.75, nan()]));
        assert!(eq(&r(Dense, true, true), &[1.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, nan()]));
        // all-NaN: every rank is NaN, pct is a no-op
        assert!(eq(&rank(&[nan(), nan()], Average, true, true), &[nan(), nan()]));
    }


}
