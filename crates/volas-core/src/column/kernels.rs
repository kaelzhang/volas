use std::cmp::Ordering;

use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::{cmp_i64_f64, overflow, Numeric};
use crate::stats;
use crate::validity::Validity;

use super::{BinOp, BoolOp, CmpOp, Scalar};

/// A bool / i32 column widened to `i64` (for the i64-accumulator reductions).
pub(super) fn widen_i64<T: Copy + Into<i64>>(v: &[T]) -> Result<Vec<i64>> {
    stats::collect_rows(v.iter().map(|&x| x.into()))
}

/// The row a cell at `i` reads after a shift by `n` (`i - n`), when the column of `len`
/// rows holds it: every `n` is a shift, however large.
pub(crate) fn shift_source(i: usize, n: isize, len: usize) -> Option<usize> {
    let s = if n >= 0 { i.checked_sub(n.unsigned_abs())? } else { i.checked_add(n.unsigned_abs())? };
    (s < len).then_some(s)
}

/// Shift `v` by `n` (pandas `shift`), filling vacated cells with `fill`; the kept
/// region moves as a single `memcpy`.
pub(super) fn shift_fill<T: Copy>(v: &[T], n: isize, fill: T) -> Result<Vec<T>> {
    let len = v.len();
    let mut out = crate::repeat_rows(fill, len, "shifted values")?;
    if n >= 0 {
        let n = (n as usize).min(len);
        out[n..].copy_from_slice(&v[..len - n]);
    } else {
        let n = n.unsigned_abs().min(len);
        out[..len - n].copy_from_slice(&v[n..]);
    }
    Ok(out)
}

/// Extend `av` (validity of an `alen`-long column) with `bv` (a `blen`-long
/// column's validity) so it stays aligned after an `append`. Dense + dense is a
/// no-op (the result is still fully present).
pub(super) fn append_validity(av: &mut Validity, alen: usize, bv: &Validity, rows: std::ops::Range<usize>) {
    av.append_from(alen, bv, rows);
}

/// The present values of `v` under `val`, in order.
pub(super) fn present<'a, T: Copy>(v: &'a [T], val: &'a Validity) -> impl Iterator<Item = T> + 'a {
    v.iter().enumerate().filter(|(i, _)| val.is_valid(*i)).map(|(_, &x)| x)
}

/// Clamp each element to `[lo, hi]` (either optional); missing passes through.
/// Bounds have already been checked and converted to the column's output dtype.
pub(super) fn clip_vec<T: Numeric>(v: &[T], valid: &Validity, lo: Option<T>, hi: Option<T>) -> Result<Vec<T>> {
    if valid.has_nulls() {
        stats::collect_rows((0..v.len()).map(|i| {
            if valid.is_valid_in_bounds(i) { clip_value(v[i], lo, hi) } else { T::ZERO }
        }))
    } else {
        stats::collect_rows(v.iter().map(|&x| clip_value(x, lo, hi)))
    }
}

pub(super) fn clip_value<T: Numeric>(x: T, lo: Option<T>, hi: Option<T>) -> T {
    if let Some(lo) = lo.filter(|&lo| x < lo) {
        lo
    } else if let Some(hi) = hi.filter(|&hi| x > hi) {
        hi
    } else {
        x
    }
}

/// Integer floor division (toward negative infinity, unlike Rust's truncating
/// `/`). Returns `None` for the overflowing quotient `i64::MIN // -1`, which
/// NumPy wraps. Callers route a zero divisor through the float path.
pub(super) fn ifloordiv(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    let r = a % b; // cannot overflow: the only overflowing pair failed above
    // a remainder of the opposite sign means `q` was truncated up: q - 1 >= i64::MIN
    Some(if r != 0 && (r < 0) != (b < 0) { q - 1 } else { q })
}

/// Group `0..len` by `key(i)` (a `None` key is the single NA group), returning
/// `(first_index, count, is_na)` per distinct value in order of first appearance.
/// Admits hash table and group vector growth progressively against `budget`.
pub(super) fn group_by<K: Eq + std::hash::Hash>(
    len: usize,
    budget: &crate::MemoryBudget,
    key: impl Fn(usize) -> Option<K>,
) -> Result<Vec<(usize, usize, bool)>> {
    let mut order: Vec<(usize, usize, bool)> = Vec::new();
    let mut seen: crate::SeededHashMap<K, usize> = Default::default();
    let mut na: Option<usize> = None;
    for i in 0..len {
        match key(i) {
            None => match na {
                Some(g) => order[g].1 += 1,
                None => {
                    if order.len() == order.capacity() {
                        let map_bytes = crate::hashmap_table_bytes::<K, usize>(seen.capacity());
                        crate::grow_vec_with_base(budget, map_bytes, &mut order, len, "distinct group records")?;
                    }
                    na = Some(order.len());
                    order.push((i, 1, true));
                }
            },
            Some(k) => match seen.get(&k) {
                Some(&g) => order[g].1 += 1,
                None => {
                    if seen.len() == seen.capacity() {
                        let vec_bytes = (order.capacity() as u128)
                            .saturating_mul(std::mem::size_of::<(usize, usize, bool)>() as u128);
                        crate::materialization::grow_hashmap_with_base(budget, vec_bytes, &mut seen, len, "distinct value table")?;
                    }
                    if order.len() == order.capacity() {
                        let map_bytes = crate::hashmap_table_bytes::<K, usize>(seen.capacity());
                        crate::grow_vec_with_base(budget, map_bytes, &mut order, len, "distinct group records")?;
                    }
                    seen.insert(k, order.len());
                    order.push((i, 1, false));
                }
            },
        }
    }
    Ok(order)
}

/// Running OR (`or = true`, backs bool `cummax`) / running AND (`cummin`).
pub(super) fn bool_running(v: &[bool], or: bool) -> Result<Vec<bool>> {
    let mut acc = !or; // OR seeds false; AND seeds true
    stats::collect_rows(v.iter().map(|&b| {
        acc = if or { acc || b } else { acc && b };
        acc
    }))
}

/// Apply a typed operation to paired dense values.
pub(super) fn float_output<T: Copy, U>(a: &[T], b: &[T], f: impl Fn(T, T) -> U) -> Result<Vec<U>> {
    let mut out = crate::reserve_rows(a.len(), "column values")?;
    out.extend(a.iter().zip(b).map(|(&x, &y)| f(x, y)));
    Ok(out)
}

/// Element-wise `a ∘ b` for `Add` / `Sub` / `Mul` over the positions `valid`
/// marks present: checked, so an integer overflow at a present position is an
/// error; a missing position holds a `0` placeholder (masked by the
/// result validity) and is never computed, so its payload cannot raise.
pub(super) fn binary_kernel<T: Numeric>(
    n: usize,
    pair_at: impl Fn(usize) -> (T, T),
    op: BinOp,
    valid: &Validity,
) -> Result<Vec<T>> {
    type Op<T> = fn(T, T) -> Option<T>;
    let (f, name): (Op<T>, &str) = match op {
        BinOp::Add => (T::checked_add, "`+`"),
        BinOp::Sub => (T::checked_sub, "`-`"),
        BinOp::Mul => (T::checked_mul, "`*`"),
    };
    let dense = !valid.has_nulls();
    stats::try_collect(n, (0..n).map(|i| {
        if dense || valid.is_valid_in_bounds(i) {
            let (x, y) = pair_at(i);
            f(x, y).ok_or_else(|| overflow(T::DTYPE, name))
        } else {
            Ok(T::ZERO)
        }
    }))
}

pub fn compare_numeric(lhs: Scalar, rhs: Scalar, op: CmpOp) -> Result<Option<bool>> {
    use Scalar::{Bool, F32, F64, I32, I64, NA};
    if matches!(lhs, NA(DType::Utf8 | DType::Datetime)) || matches!(rhs, NA(DType::Utf8 | DType::Datetime)) {
        return Err(VolasError::DType("numeric comparison requires numeric operands".into()));
    }
    let widen = |value| match value {
        F32(x) => F64(f64::from(x)),
        I32(x) => I64(i64::from(x)),
        Bool(x) => I64(i64::from(x)),
        x => x,
    };
    let order = match (widen(lhs), widen(rhs)) {
        (NA(_), _) | (_, NA(_)) => return Ok(None),
        (I64(x), I64(y)) => Some(x.cmp(&y)),
        (F64(x), F64(y)) => x.partial_cmp(&y),
        (I64(x), F64(y)) => cmp_i64_f64(x, y),
        (F64(x), I64(y)) => cmp_i64_f64(y, x).map(Ordering::reverse),
        _ => unreachable!(),
    };
    Ok(Some(op.matches_optional(order)))
}

pub fn kleene(lhs: Option<bool>, rhs: Option<bool>, op: BoolOp) -> Option<bool> {
    match (op, lhs, rhs) {
        (BoolOp::And, Some(false), _) | (BoolOp::And, _, Some(false)) => Some(false),
        (BoolOp::Or, Some(true), _) | (BoolOp::Or, _, Some(true)) => Some(true),
        (BoolOp::And, Some(a), Some(b)) => Some(a && b),
        (BoolOp::Or, Some(a), Some(b)) => Some(a || b),
        (BoolOp::Xor, Some(a), Some(b)) => Some(a ^ b),
        _ => None,
    }
}
