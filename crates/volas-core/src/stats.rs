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

/// The running fold behind `cumsum` / `cumprod`: a missing element passes through,
/// a present one advances the checked accumulator.
fn running<T: Numeric>(
    v: &[T],
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
) -> Result<Vec<T>> {
    let mut acc = seed;
    try_collect(v.len(), v.iter().map(|&x| {
        if x.is_missing() {
            Ok(x)
        } else {
            acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
            Ok(acc)
        }
    }))
}

/// Collect `n` fallible values into an exactly sized buffer (a `Result` collect
/// cannot see the length, so it would grow its buffer by doubling).
pub(crate) fn try_collect<T>(n: usize, items: impl Iterator<Item = Result<T>>) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(n);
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

/// Shared running-extreme for `cummax` (`want_max`) / `cummin`. NaN is excluded
/// before any comparison, so the partial order is total over what we compare.
fn cum_extreme<T: Numeric>(v: &[T], want_max: bool) -> Vec<T> {
    let mut acc: Option<T> = None;
    v.iter()
        .map(|&x| {
            if x.is_missing() {
                return x;
            }
            let next = match acc {
                Some(a) if (x > a) != want_max => a,
                _ => x,
            };
            acc = Some(next);
            next
        })
        .collect()
}

/// Element-wise absolute value (pandas `abs`), dtype-preserving; a missing value
/// passes through. `abs(i64::MIN)` has no `i64` result, so it is an overflow error
/// (pandas / NumPy return `i64::MIN` itself).
pub fn abs<T: Numeric>(v: &[T]) -> Result<Vec<T>> {
    try_collect(v.len(), v.iter().map(|&x| {
        if x.is_missing() {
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

/// Missing-skipping sum (`0` when empty / all-missing, matching pandas),
/// dtype-preserving (i64 sums in i64); an integer overflow is an error.
pub fn sum<T: Numeric>(v: &[T]) -> Result<T> {
    if T::DTYPE.is_float() {
        return float_sum(v, &MemoryBudget::host_default());
    }
    fold(v.iter().copied().filter(|x| !x.is_missing()), T::ZERO, T::checked_add, "sum")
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

/// Missing-skipping product (`1` when empty / all-missing, matching pandas),
/// dtype-preserving; an integer overflow is an error.
pub fn prod<T: Numeric>(v: &[T]) -> Result<T> {
    if T::DTYPE.is_float() {
        return Ok(float_fold(v, ScaledProduct::default(), ScaledProduct::multiply, product_value::<T>));
    }
    fold(v.iter().copied().filter(|x| !x.is_missing()), T::ONE, T::checked_mul, "prod")
}

fn float_fold<T: Numeric, A>(
    v: &[T],
    mut acc: A,
    advance: impl Fn(&mut A, f64),
    read: impl Fn(&A) -> f64,
) -> T {
    for &x in v.iter().filter(|x| !x.is_missing()) {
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
        if x.is_missing() {
            x
        } else {
            advance(&mut acc, x.to_f64());
            T::try_from_f64(read(&acc)).expect("a floating result fits its own dtype")
        }
    })
}

fn sum_value<T: Numeric>(sum: &SliceSum) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(sum.total_f32()) } else { sum.total() }
}

fn product_value<T: Numeric>(product: &ScaledProduct) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(product.total_f32()) } else { product.total() }
}

/// The checked reduction behind `sum` / `prod`, over already-present values (the
/// caller filters missing ones, by `NaN` or by validity).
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

/// Missing-skipping minimum (`want_max = false`) / maximum, dtype-preserving;
/// `None` when empty / all-missing. The `want_max` branch is hoisted out of the
/// loop so each fold is a single tight comparison (as fast as a specialized
/// min/max, and no intermediate allocation).
pub fn extreme<T: Numeric>(v: &[T], want_max: bool) -> Option<T> {
    let mut it = v.iter().copied().filter(|x| !x.is_missing());
    let first = it.next()?;
    Some(if want_max {
        it.fold(first, |a, x| if x > a { x } else { a })
    } else {
        it.fold(first, |a, x| if x < a { x } else { a })
    })
}

/// Element-wise choose: `cond[i] ? a[i] : b[i]`. Backs `where` / `mask`. Generic
/// so it preserves dtype (picks i64 natively). `cond` / `a` / `b` are equal length.
pub fn select<T: Numeric>(cond: &[bool], a: &[T], b: &[T]) -> Vec<T> {
    cond.iter()
        .enumerate()
        .map(|(i, &c)| if c { a[i] } else { b[i] })
        .collect()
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

/// Rank the finite values (pandas `rank`, 1-based, `na_option='keep'` so NaN
/// stays NaN). `pct` divides by the count of finite values (max dense rank for
/// `Dense`).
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
    idx.sort_by(|&a, &b| {
        let o = cmp(a, b);
        if ascending {
            o
        } else {
            o.reverse()
        }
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
    fn cumulatives_skip_nan() {
        assert!(eq(&cumsum(&[1.0, nan(), 2.0, 3.0]).unwrap(), &[1.0, nan(), 3.0, 6.0]));
        assert!(eq(&cummax(&[1.0, nan(), 2.0, 4.0]), &[1.0, nan(), 2.0, 4.0]));
        assert!(eq(&cummin(&[3.0, nan(), 1.0, 2.0]), &[3.0, nan(), 1.0, 1.0]));
        assert!(eq(&cumprod(&[1.0, nan(), 2.0, 4.0]).unwrap(), &[1.0, nan(), 2.0, 8.0]));
        // leading NaN: accumulator stays unset until the first finite value
        assert!(eq(&cummax(&[nan(), 5.0, 3.0]), &[nan(), 5.0, 5.0]));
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
    fn reductions_skip_missing_and_preserve_dtype() {
        // float: skip NaN; empty/all-NaN -> identity
        assert_eq!(prod(&[1.0, nan(), 2.0, 3.0]), Ok(6.0));
        assert_eq!(prod(&[nan(), nan()]), Ok(1.0));
        assert_eq!(prod::<f64>(&[]), Ok(1.0));
        assert_eq!(sum(&[1.0, nan(), 2.0, 3.0]), Ok(6.0));
        assert_eq!(sum::<f64>(&[]), Ok(0.0));
        // int: native i64, checked (an overflow is an error, never a wrap)
        assert_eq!(sum(&[1_i64, 2, 3]), Ok(6));
        assert_eq!(prod(&[2_i64, 3, 4]), Ok(24));
        assert!(sum(&[i64::MAX, 1]).is_err());
        assert!(prod(&[i64::MAX, 2]).is_err());
        // extreme: skip NaN, None when empty/all-missing
        assert_eq!(extreme(&[3.0, nan(), 1.0, 2.0], false), Some(1.0));
        assert_eq!(extreme(&[3.0, nan(), 1.0, 2.0], true), Some(3.0));
        assert_eq!(extreme(&[1_i64, 5, 2], true), Some(5));
        assert_eq!(extreme::<f64>(&[], false), None);
        assert_eq!(extreme(&[nan(), nan()], true), None);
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

    #[test]
    fn select_picks_per_condition() {
        let cond = [true, false, true];
        let a = [1.0, 2.0, 3.0];
        let b = [10.0, 20.0, 30.0];
        assert_eq!(select(&cond, &a, &b), vec![1.0, 20.0, 3.0]);
        // backs `mask` by swapping the branches
        assert_eq!(select(&cond, &b, &a), vec![10.0, 2.0, 30.0]);
    }
}
