//! Dtype-preserving reductions, cumulative operations, selection and ranks for columns.

#[cfg(test)]
use std::cmp::Ordering;

#[cfg(test)]
use volas_numeric::{exact::SliceSum, product::ScaledProduct};

use crate::budget::{try_alloc_exact_vec, MemoryReservation};
#[cfg(test)]
use crate::dtype::DType;
use crate::error::Result;
#[cfg(test)]
use crate::numeric::{overflow, Numeric};
#[cfg(test)]
pub use crate::ops::RankMethod;

/// Cumulative sum over dense values (propagating present `NaN`); an integer
/// overflow is an error.
#[cfg(test)]
pub fn cumsum<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    if T::DTYPE.is_float() {
        return float_cumsum(v, res);
    }
    running(v, T::ZERO, T::checked_add, "cumsum", res)
}

/// Advance a checked integer accumulator for each value.
#[cfg(test)]
fn running<T: Numeric>(
    v: &[T],
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
    res: &mut MemoryReservation,
) -> Result<Vec<T>> {
    let mut acc = seed;
    try_collect(
        v.len(),
        v.iter().map(|&x| {
            acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
            Ok(acc)
        }),
        res,
    )
}

/// Collect `n` fallible values into an exactly sized funded buffer.
#[cfg(test)]
pub(crate) fn try_collect<T>(
    n: usize,
    items: impl Iterator<Item = Result<T>>,
    res: &mut MemoryReservation,
) -> Result<Vec<T>> {
    let mut out = try_alloc_exact_vec::<T>(n, res, "column values")?;
    for item in items {
        out.push(item?);
    }
    Ok(out)
}

/// Collect exact-size values into a fallibly reserved funded buffer.
pub(crate) fn collect_rows<T>(
    items: impl ExactSizeIterator<Item = T>,
    res: &mut MemoryReservation,
) -> Result<Vec<T>> {
    let mut out = try_alloc_exact_vec::<T>(items.len(), res, "column values")?;
    for item in items {
        out.push(item);
    }
    Ok(out)
}

/// Cumulative maximum over dense values (propagating present `NaN`), dtype-preserving.
#[cfg(test)]
pub fn cummax<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    cum_extreme(v, true, res)
}

/// Cumulative minimum over dense values (propagating present `NaN`), dtype-preserving.
#[cfg(test)]
pub fn cummin<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    cum_extreme(v, false, res)
}

/// Running extreme over dense values, retaining a participating NaN.
#[cfg(test)]
fn cum_extreme<T: Numeric>(
    v: &[T],
    want_max: bool,
    res: &mut MemoryReservation,
) -> Result<Vec<T>> {
    let mut acc: Option<T> = None;
    collect_rows(
        v.iter().map(|&x| {
            let next = match acc {
                Some(a) if a.is_nan_value() => a,
                Some(_a) if x.is_nan_value() => x,
                Some(a) if (want_max && x <= a) || (!want_max && x >= a) => a,
                _ => x,
            };
            acc = Some(next);
            next
        }),
        res,
    )
}

/// Dtype-preserving element-wise absolute value. A NaN keeps its payload.
/// The absolute value of the minimum integer overflows its dtype.
#[cfg(test)]
pub(crate) fn abs_funded<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    try_collect(
        v.len(),
        v.iter().map(|&x| {
            if x.is_nan_value() {
                Ok(x)
            } else {
                x.checked_abs().ok_or_else(|| overflow(T::DTYPE, "abs"))
            }
        }),
        res,
    )
}

/// Cumulative product over dense values (propagating present `NaN`); an
/// integer overflow is an error.
#[cfg(test)]
pub fn cumprod<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    if T::DTYPE.is_float() {
        return collect_rows(
            float_running(
                v,
                ScaledProduct::default(),
                ScaledProduct::multiply,
                product_value::<T>,
            ),
            res,
        );
    }
    running(v, T::ONE, T::checked_mul, "cumprod", res)
}

/// One exact floating accumulator lives beside the output while the column runs.
#[cfg(test)]
pub(crate) fn sum_scratch_bytes(dtype: DType, rows: usize) -> u128 {
    if dtype.is_float() && rows != 0 {
        size_of::<SliceSum>() as u128
    } else {
        0
    }
}

#[cfg(test)]
fn float_cumsum<T: Numeric>(v: &[T], res: &mut MemoryReservation) -> Result<Vec<T>> {
    let rows = v.len();
    if rows == 0 {
        return Ok(Vec::new());
    }
    let scratch = sum_scratch_bytes(T::DTYPE, rows);
    res.try_grow(scratch, "floating cumsum rows")?;
    let out = try_alloc_exact_vec::<T>(rows, res, "floating cumsum rows");
    let mut out = match out {
        Ok(v) => v,
        Err(err) => {
            res.shrink(scratch as u64);
            return Err(err);
        }
    };
    for item in float_running(v, SliceSum::default(), SliceSum::add, sum_value::<T>) {
        out.push(item);
    }
    res.shrink(scratch as u64);
    Ok(out)
}

#[cfg(test)]
fn float_running<'a, T: Numeric, A: 'a>(
    v: &'a [T],
    mut acc: A,
    advance: impl Fn(&mut A, f64) + 'a,
    read: impl Fn(&A) -> f64 + 'a,
) -> impl ExactSizeIterator<Item = T> + 'a {
    v.iter().map(move |&x| {
        advance(&mut acc, x.to_f64());
        T::try_from_f64(read(&acc)).expect("a floating result fits its own dtype")
    })
}

#[cfg(test)]
fn sum_value<T: Numeric>(sum: &SliceSum) -> f64 {
    if T::DTYPE == DType::F32 {
        f64::from(sum.total_f32())
    } else {
        sum.total()
    }
}

#[cfg(test)]
fn product_value<T: Numeric>(product: &ScaledProduct) -> f64 {
    if T::DTYPE == DType::F32 {
        f64::from(product.total_f32())
    } else {
        product.total()
    }
}

/// Order-based rank over `n` positions, driven by an `is_valid` predicate and a
/// total `cmp` over present positions.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_by_funded(
    n: usize,
    is_valid: impl Fn(usize) -> bool,
    cmp: impl Fn(usize, usize) -> Ordering,
    method: RankMethod,
    ascending: bool,
    pct: bool,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let mut idx = try_alloc_exact_vec::<usize>(n, res, "rank index")?;
    for i in (0..n).filter(|&i| is_valid(i)) {
        idx.push(i);
    }
    let cnt = idx.len();
    idx.sort_unstable_by(|&a, &b| {
        let order = cmp(a, b);
        let order = if ascending { order } else { order.reverse() };
        order.then_with(|| a.cmp(&b))
    });

    let mut out = try_alloc_exact_vec::<f64>(n, res, "rank values")?;
    out.resize(n, f64::NAN);
    let mut dense_rank = 0.0;
    let mut i = 0;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && cmp(idx[j], idx[i]) == Ordering::Equal {
            j += 1;
        }
        dense_rank += 1.0;
        for (k, &pos) in idx[i..j].iter().enumerate() {
            out[pos] = match method {
                RankMethod::Average => (i + j + 1) as f64 / 2.0,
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
    let idx_bytes = (idx.capacity() * size_of::<usize>()) as u64;
    drop(idx);
    res.shrink(idx_bytes);
    Ok(out)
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
        use crate::MemoryBudget;
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "stats test").unwrap();
        assert!(eq(&cumsum(&[1.0, nan(), 2.0, 3.0], &mut res).unwrap(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(&cummax(&[1.0, nan(), 2.0, 4.0], &mut res).unwrap(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(&cummin(&[3.0, nan(), 1.0, 2.0], &mut res).unwrap(), &[3.0, nan(), nan(), nan()]));
        assert!(eq(&cumprod(&[1.0, nan(), 2.0, 4.0], &mut res).unwrap(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(&cummax(&[nan(), 5.0, 3.0], &mut res).unwrap(), &[nan(), nan(), nan()]));
        assert!(eq(&cumsum(&[], &mut res).unwrap(), &[]));
        assert!(cumsum(&[i64::MAX, 1], &mut res).is_err());
        assert!(cumprod(&[i64::MAX, 2], &mut res).is_err());
        drop(res);

        let run_abs_i64 = |v: &[i64]| {
            let cap = std::mem::size_of_val(v) as u64;
            let b = MemoryBudget::with_cap_and_quantum(cap, 1);
            let mut r = b.try_reserve(0, "abs values").unwrap();
            let out = abs_funded(v, &mut r);
            (out, r, b)
        };
        let run_abs_f64 = |v: &[f64]| {
            let cap = std::mem::size_of_val(v) as u64;
            let b = MemoryBudget::with_cap_and_quantum(cap, 1);
            let mut r = b.try_reserve(0, "abs values").unwrap();
            let out = abs_funded(v, &mut r);
            (out, r, b)
        };
        let (err_i64, r_err, b_err) = run_abs_i64(&[i64::MIN]);
        assert!(err_i64.is_err());
        drop(r_err);
        assert_eq!(b_err.report().reserved_bytes, 0);
        let (ok_i64, r_i64, b_i64) = run_abs_i64(&[-2_i64, 3]);
        let ok_i64 = ok_i64.unwrap();
        assert_eq!(ok_i64.as_slice(), &[2, 3]);
        drop((ok_i64, r_i64));
        assert_eq!(b_i64.report().reserved_bytes, 0);
        let (ok_f64, r_f64, b_f64) = run_abs_f64(&[-2.0, nan()]);
        let ok_f64 = ok_f64.unwrap();
        assert!(eq(ok_f64.as_slice(), &[2.0, nan()]));
        drop((ok_f64, r_f64));
        assert_eq!(b_f64.report().reserved_bytes, 0);
    }

    #[test]
    fn floating_sum_and_cumsum_admit_the_co_resident_peak() {
        use crate::{Column, MemoryBudget, UnaryOp, VolasError};

        let separated: Vec<_> = (0..17).map(|i| 2f64.powi(60 * i)).collect();
        let huge = 2f64.powi(1023);
        for (values, expected) in [(separated, 2f64.powi(960)), (vec![huge; 2], f64::INFINITY)] {
            let input = Column::f64(values.clone());
            let before = input.clone();
            let scratch = size_of::<SliceSum>() as u64;
            let payload = (values.len() * size_of::<f64>()) as u64;

            let short_vec = MemoryBudget::with_cap_and_quantum(scratch + payload - 1, 1);
            {
                let mut r = short_vec.try_reserve(0, "floating cumsum rows").unwrap();
                assert!(matches!(float_cumsum(&values, &mut r), Err(VolasError::Memory(_))));
            }
            assert_eq!(short_vec.report().reserved_bytes, 0);
            let exact_vec = MemoryBudget::with_cap_and_quantum(scratch + payload, 1);
            {
                let mut r = exact_vec.try_reserve(0, "floating cumsum rows").unwrap();
                let out = float_cumsum(&values, &mut r).unwrap();
                assert_eq!(out[values.len() - 1], expected);
            }
            assert_eq!(exact_vec.report().reserved_bytes, 0);

            let too_small = MemoryBudget::with_cap_and_quantum(payload - 1, 1);
            assert!(matches!(
                input.unary_funded(UnaryOp::CumSum, &too_small),
                Err(VolasError::Memory(_))
            ));
            assert_eq!(too_small.report().reserved_bytes, 0);

            let exact = MemoryBudget::with_cap_and_quantum(payload, 1);
            let result = input.unary_funded(UnaryOp::CumSum, &exact).unwrap();
            assert_eq!(exact.report().reserved_bytes, payload);
            assert_eq!(result.get_f64(values.len() - 1), expected);
            assert_eq!(before.to_f64_vec(), input.to_f64_vec());
            assert_eq!(input.to_f64_vec().unwrap(), values);
        }
    }

    #[test]
    fn rank_methods_and_pct() {
        use crate::MemoryBudget;
        use RankMethod::*;
        let v = [3.0, 1.0, 1.0, 2.0, nan()];
        let cap = (v.len() * size_of::<usize>() + v.len() * size_of::<f64>()) as u64;
        let r = |m, asc, pct| {
            let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
            let mut res = budget.try_reserve(0, "rank values").unwrap();
            rank_by_funded(
                v.len(),
                |i| !v[i].is_nan(),
                |a, b| v[a].partial_cmp(&v[b]).unwrap(),
                m,
                asc,
                pct,
                &mut res,
            )
            .unwrap()
        };
        assert!(eq(&r(Average, true, false), &[4.0, 1.5, 1.5, 3.0, nan()]));
        assert!(eq(&r(Min, true, false), &[4.0, 1.0, 1.0, 3.0, nan()]));
        assert!(eq(&r(Max, true, false), &[4.0, 2.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(First, true, false), &[4.0, 1.0, 2.0, 3.0, nan()]));
        assert!(eq(&r(Dense, true, false), &[3.0, 1.0, 1.0, 2.0, nan()]));
        assert!(eq(&r(Min, false, false), &[1.0, 3.0, 3.0, 2.0, nan()]));
        assert!(eq(&r(Average, true, true), &[1.0, 0.375, 0.375, 0.75, nan()]));
        assert!(eq(&r(Dense, true, true), &[1.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, nan()]));
        let all_nan = [nan(), nan()];
        let all_nan_cap = (all_nan.len() * size_of::<usize>() + all_nan.len() * size_of::<f64>()) as u64;
        let budget = MemoryBudget::with_cap_and_quantum(all_nan_cap, 1);
        let mut res = budget.try_reserve(0, "rank values").unwrap();
        assert!(eq(
            &rank_by_funded(
                all_nan.len(),
                |i| !all_nan[i].is_nan(),
                |a, b| all_nan[a].partial_cmp(&all_nan[b]).unwrap(),
                Average,
                true,
                true,
                &mut res,
            )
            .unwrap(),
            &[nan(), nan()],
        ));
    }
}
