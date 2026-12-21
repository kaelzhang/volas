//! Dtype-preserving reductions, cumulative operations, selection and ranks for columns.

use std::cmp::Ordering;

use volas_numeric::{exact::SliceSum, product::ScaledProduct};

use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::{AdmittedVec, AllocSink};
use crate::numeric::{overflow, Numeric};
pub use crate::ops::RankMethod;

/// Cumulative sum over dense values (propagating present `NaN`); an integer
/// overflow is an error.
pub fn cumsum<T: Numeric>(v: &[T], sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
    if T::DTYPE.is_float() {
        return float_cumsum(v, sink);
    }
    running(v, T::ZERO, T::checked_add, "cumsum", sink)
}

/// Advance a checked integer accumulator for each value.
fn running<T: Numeric>(
    v: &[T],
    seed: T,
    op: fn(T, T) -> Option<T>,
    name: &str,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    let mut acc = seed;
    try_collect(v.len(), v.iter().map(|&x| {
        acc = op(acc, x).ok_or_else(|| overflow(T::DTYPE, name))?;
        Ok(acc)
    }), sink)
}

/// Collect `n` fallible values into an exactly sized admitted buffer (a `Result`
/// collect cannot see the length, so it would grow its buffer by doubling).
pub(crate) fn try_collect<T>(
    n: usize,
    items: impl Iterator<Item = Result<T>>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    let mut val_sink = sink.with_role("column values");
    let mut out = val_sink.vec::<T>(n)?;
    for item in items {
        out.try_push(item?, &mut val_sink)?;
    }
    drop(val_sink);
    Ok(out)
}

/// Collect exact-size values into a fallibly reserved admitted buffer.
pub(crate) fn collect_rows<T>(
    items: impl ExactSizeIterator<Item = T>,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    let mut val_sink = sink.with_role("column values");
    let mut out = val_sink.vec::<T>(items.len())?;
    for item in items {
        out.try_push(item, &mut val_sink)?;
    }
    drop(val_sink);
    Ok(out)
}

/// Cumulative maximum over dense values (propagating present `NaN`), dtype-preserving.
pub fn cummax<T: Numeric>(v: &[T], sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
    cum_extreme(v, true, sink)
}

/// Cumulative minimum over dense values (propagating present `NaN`), dtype-preserving.
pub fn cummin<T: Numeric>(v: &[T], sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
    cum_extreme(v, false, sink)
}

/// Running extreme over dense values, retaining a participating NaN.
fn cum_extreme<T: Numeric>(
    v: &[T],
    want_max: bool,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    let mut acc: Option<T> = None;
    collect_rows(v.iter().map(|&x| {
        let next = match acc {
            Some(a) if a.is_nan_value() => a,
            Some(_a) if x.is_nan_value() => x,
            Some(a) if (want_max && x <= a) || (!want_max && x >= a) => a,
            _ => x,
        };
        acc = Some(next);
        next
    }), sink)
}

/// Dtype-preserving element-wise absolute value. A NaN keeps its payload.
/// The absolute value of the minimum integer overflows its dtype.
pub(crate) fn abs_in<T: Numeric>(
    v: &[T],
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<T>> {
    try_collect(
        v.len(),
        v.iter().map(|&x| {
            if x.is_nan_value() {
                Ok(x)
            } else {
                x.checked_abs().ok_or_else(|| overflow(T::DTYPE, "abs"))
            }
        }),
        sink,
    )
}

/// Cumulative product over dense values (propagating present `NaN`); an
/// integer overflow is an error.
pub fn cumprod<T: Numeric>(v: &[T], sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
    if T::DTYPE.is_float() {
        return collect_rows(
            float_running(v, ScaledProduct::default(), ScaledProduct::multiply, product_value::<T>),
            sink,
        );
    }
    running(v, T::ONE, T::checked_mul, "cumprod", sink)
}

/// One exact floating accumulator lives beside the output while the column runs.
pub(crate) fn sum_scratch_bytes(dtype: DType, rows: usize) -> u128 {
    if dtype.is_float() && rows != 0 { size_of::<SliceSum>() as u128 } else { 0 }
}

/// Fill a pre-allocated buffer builder with dense cumulative sum (propagating NaN).
pub(crate) fn cumsum_into<T: Numeric + crate::buffer::Element>(
    v: &[T],
    out: &mut crate::materialization::AdmittedBufferBuilder<T>,
) -> Result<()> {
    if T::DTYPE.is_float() {
        for item in float_running(v, SliceSum::default(), SliceSum::add, sum_value::<T>) {
            out.push(item);
        }
        return Ok(());
    }
    let mut acc = T::ZERO;
    for &x in v {
        acc = acc.checked_add(x).ok_or_else(|| overflow(T::DTYPE, "cumsum"))?;
        out.push(acc);
    }
    Ok(())
}

fn float_cumsum<T: Numeric>(v: &[T], sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<T>> {
    let rows = v.len();
    let mut val_sink = sink.with_role("floating cumsum rows");
    if rows == 0 {
        let out = val_sink.vec::<T>(0)?;
        drop(val_sink);
        return Ok(out);
    }
    let _scratch = val_sink.reserve(1, sum_scratch_bytes(T::DTYPE, rows))?;
    let mut out = val_sink.vec::<T>(rows)?;
    for item in float_running(v, SliceSum::default(), SliceSum::add, sum_value::<T>) {
        out.try_push(item, &mut val_sink)?;
    }
    drop(_scratch);
    drop(val_sink);
    Ok(out)
}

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

fn sum_value<T: Numeric>(sum: &SliceSum) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(sum.total_f32()) } else { sum.total() }
}

fn product_value<T: Numeric>(product: &ScaledProduct) -> f64 {
    if T::DTYPE == DType::F32 { f64::from(product.total_f32()) } else { product.total() }
}

/// Order-based rank over `n` positions, driven by an `is_valid` predicate and a
/// total `cmp` over present positions — so the one rank algorithm (tie handling,
/// `pct`) serves every ordered dtype (numeric by value, `str` lexically,
/// `datetime` by raw `i64`), not just `f64`. Invalid positions rank `NaN`; `cmp`
/// is only ever called on positions that pass `is_valid`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_by_in(
    n: usize,
    is_valid: impl Fn(usize) -> bool,
    cmp: impl Fn(usize, usize) -> Ordering,
    method: RankMethod,
    ascending: bool,
    pct: bool,
    sink: &mut AllocSink<'_, '_>,
) -> Result<AdmittedVec<f64>> {
    let mut idx_sink = sink.with_role("rank index");
    let mut idx = idx_sink.vec::<usize>(n)?;
    for i in (0..n).filter(|&i| is_valid(i)) {
        idx.try_push(i, &mut idx_sink)?;
    }
    drop(idx_sink);
    let cnt = idx.len();
    // Sort surviving positions by value (stable, so `First` keeps input order).
    idx.as_mut_slice().sort_unstable_by(|&a, &b| {
        let order = cmp(a, b);
        let order = if ascending { order } else { order.reverse() };
        order.then_with(|| a.cmp(&b))
    });

    let mut out_sink = sink.with_role("rank values");
    let mut out = out_sink.vec::<f64>(n)?;
    for _ in 0..n {
        out.try_push(f64::NAN, &mut out_sink)?;
    }
    drop(out_sink);
    let idx_slice = idx.as_slice();
    let out_slice = out.as_mut_slice();
    let mut dense_rank = 0.0;
    let mut i = 0;
    while i < idx_slice.len() {
        // [i, j) is a run of tied values (equal regardless of sort direction).
        let mut j = i + 1;
        while j < idx_slice.len() && cmp(idx_slice[j], idx_slice[i]) == Ordering::Equal {
            j += 1;
        }
        dense_rank += 1.0;
        for (k, &pos) in idx_slice[i..j].iter().enumerate() {
            out_slice[pos] = match method {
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
        for x in out_slice.iter_mut() {
            if !x.is_nan() {
                *x /= denom;
            }
        }
    }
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
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let mut sink = scope.sink("stats test");
        assert!(eq(cumsum(&[1.0, nan(), 2.0, 3.0], &mut sink).unwrap().as_slice(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(cummax(&[1.0, nan(), 2.0, 4.0], &mut sink).unwrap().as_slice(), &[1.0, nan(), nan(), nan()]));
        assert!(eq(cummin(&[3.0, nan(), 1.0, 2.0], &mut sink).unwrap().as_slice(), &[3.0, nan(), nan(), nan()]));
        assert!(eq(cumprod(&[1.0, nan(), 2.0, 4.0], &mut sink).unwrap().as_slice(), &[1.0, nan(), nan(), nan()]));
        // leading NaN: accumulator stays unset until the first finite value
        assert!(eq(cummax(&[nan(), 5.0, 3.0], &mut sink).unwrap().as_slice(), &[nan(), nan(), nan()]));
        assert!(eq(cumsum(&[], &mut sink).unwrap().as_slice(), &[]));
        // integer overflow is an error, never a wrap
        assert!(cumsum(&[i64::MAX, 1], &mut sink).is_err());
        assert!(cumprod(&[i64::MAX, 2], &mut sink).is_err());
        drop(sink);
        scope.commit();

        use crate::materialization::{AllocLayout, VecLayout};
        let run_abs_i64 = |v: &[i64]| {
            let cap = VecLayout::<i64>::new(v.len()).exact_bytes().unwrap() as u64;
            let handle = crate::BudgetLedgerHandle::with_cap(cap);
            let mut b = handle.open_budget();
            let mut scope = b.scope();
            let res = {
                let mut sink = scope.sink("abs values");
                abs_in(v, &mut sink)
            };
            if res.is_ok() {
                scope.commit();
            }
            (res, handle)
        };
        let run_abs_f64 = |v: &[f64]| {
            let cap = VecLayout::<f64>::new(v.len()).exact_bytes().unwrap() as u64;
            let handle = crate::BudgetLedgerHandle::with_cap(cap);
            let mut b = handle.open_budget();
            let mut scope = b.scope();
            let res = {
                let mut sink = scope.sink("abs values");
                abs_in(v, &mut sink)
            };
            if res.is_ok() {
                scope.commit();
            }
            (res, handle)
        };
        let (err_i64, h_err) = run_abs_i64(&[i64::MIN]);
        assert!(err_i64.is_err());
        assert_eq!(h_err.committed(), 0);
        let (ok_i64, h_i64) = run_abs_i64(&[-2_i64, 3]);
        let ok_i64 = ok_i64.unwrap();
        assert_eq!(ok_i64.as_slice(), &[2, 3]);
        drop(ok_i64);
        assert_eq!(h_i64.committed(), 0);
        let (ok_f64, h_f64) = run_abs_f64(&[-2.0, nan()]);
        let ok_f64 = ok_f64.unwrap();
        assert!(eq(ok_f64.as_slice(), &[2.0, nan()]));
        drop(ok_f64);
        assert_eq!(h_f64.committed(), 0);
    }

    #[test]
    fn floating_sum_and_cumsum_admit_the_co_resident_peak() {
        use crate::materialization::{AllocLayout, BufferLayout, VecLayout};
        use crate::{BudgetLedgerHandle, Column, UnaryOp, VolasError};

        let separated: Vec<_> = (0..17).map(|i| 2f64.powi(60 * i)).collect();
        let huge = 2f64.powi(1023);
        for (values, expected) in [(separated, 2f64.powi(960)), (vec![huge; 2], f64::INFINITY)] {
            let input = Column::f64(values.clone());
            let before = input.clone();
            let scratch = size_of::<SliceSum>() as u64;
            let payload = VecLayout::<f64>::new(values.len()).exact_bytes().unwrap() as u64;
            let output = BufferLayout::<f64>::new(values.len()).exact_bytes().unwrap() as u64;

            let short_handle = BudgetLedgerHandle::with_cap(scratch + payload - 1);
            let mut short_vec = short_handle.open_budget();
            {
                let mut scope = short_vec.scope();
                let mut sink = scope.sink("floating cumsum rows");
                assert!(matches!(float_cumsum(&values, &mut sink), Err(VolasError::Memory(_))));
            }
            assert_eq!(short_handle.committed(), 0);
            let exact_vec_handle = BudgetLedgerHandle::with_cap(scratch + payload);
            let mut exact_vec = exact_vec_handle.open_budget();
            {
                let mut scope = exact_vec.scope();
                let mut sink = scope.sink("floating cumsum rows");
                let out = float_cumsum(&values, &mut sink).unwrap();
                assert_eq!(out.as_slice()[values.len() - 1], expected);
            }
            assert_eq!(exact_vec_handle.committed(), 0);

            let too_small_handle = BudgetLedgerHandle::with_cap(output - 1);
            let mut too_small = too_small_handle.open_budget();
            assert!(matches!(
                input.unary_in_budget(UnaryOp::CumSum, &mut too_small),
                Err(VolasError::Memory(_))
            ));
            assert_eq!(too_small_handle.committed(), 0);

            let exact_handle = BudgetLedgerHandle::with_cap(output);
            let mut exact = exact_handle.open_budget();
            let result = input.unary_in_budget(UnaryOp::CumSum, &mut exact).unwrap();
            assert_eq!(exact_handle.committed(), u128::from(output));
            assert_eq!(result.get_f64(values.len() - 1), expected);
            assert_eq!(before.to_f64_vec(), input.to_f64_vec());
            assert_eq!(input.to_f64_vec().unwrap(), values);
        }
    }

    #[test]
    fn rank_methods_and_pct() {
        use crate::materialization::{AllocLayout, VecLayout};
        use crate::MemoryBudget;
        use RankMethod::*;
        let v = [3.0, 1.0, 1.0, 2.0, nan()];
        let cap = (VecLayout::<usize>::new(v.len()).exact_bytes().unwrap()
            + VecLayout::<f64>::new(v.len()).exact_bytes().unwrap()) as u64;
        let r = |m, asc, pct| {
            let mut budget = MemoryBudget::with_cap(cap);
            let mut scope = budget.scope();
            let out = {
                let mut sink = scope.sink("rank values");
                rank_by_in(v.len(), |i| !v[i].is_nan(), |a, b| v[a].partial_cmp(&v[b]).unwrap(), m, asc, pct, &mut sink)
                    .unwrap()
                    .into_parts()
                    .0
            };
            scope.commit();
            out
        };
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
        let all_nan = [nan(), nan()];
        let all_nan_cap = (VecLayout::<usize>::new(all_nan.len()).exact_bytes().unwrap()
            + VecLayout::<f64>::new(all_nan.len()).exact_bytes().unwrap()) as u64;
        let mut budget = MemoryBudget::with_cap(all_nan_cap);
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("rank values");
            assert!(eq(
                rank_by_in(all_nan.len(), |i| !all_nan[i].is_nan(), |a, b| all_nan[a].partial_cmp(&all_nan[b]).unwrap(), Average, true, true, &mut sink)
                    .unwrap()
                    .as_slice(),
                &[nan(), nan()],
            ));
        }
        scope.commit();
    }


}
