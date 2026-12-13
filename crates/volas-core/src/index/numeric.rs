//! Exact integer-lattice bounds for numeric lookups and slices on integer indexes
//! (`Range`, `IntRange`, `Int64`). Never converts `i64` labels to `f64`.

use super::{increasing_bounds, Index, IndexKind, LabelRun};
use crate::{Result, VolasError};

/// `2^63` as `f64` — exact in IEEE-754 binary64. `-TWO_POW_63 == i64::MIN as f64`,
/// and every `f64` strictly below `TWO_POW_63` is at most `2^63 - 1024 < i64::MAX`.
const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;

/// Exact position of a finite or infinite real number relative to the `i64` lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntBound {
    /// Strictly below `i64::MIN` (`-inf`, `-2**64`, `float(-2**63 - 2048)`).
    BelowMin,
    /// Exactly equal to this `i64` integer (`20`, `20.0`, `-0.0`, `float(-2**63)`).
    Exact(i64),
    /// Strictly between `floor` and `floor + 1`, with `i64::MIN <= floor < i64::MAX`.
    Between(i64),
    /// Strictly above `i64::MAX` (`+inf`, `2**64`, `float(2**63)`).
    AboveMax,
}

/// Outcome of [`Index::numeric_label_slice`] on an integer index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericSlice {
    /// Inclusive slice resolved to half-open row positions `[start, end)`.
    Bounds(usize, usize),
    /// Non-monotonic integer index is missing the left (`right == false`) or right
    /// (`right == true`) bound; the caller formats the key error outside core.
    MissingBound { right: bool },
}

impl IntBound {
    /// Place a finite real number `x` whose exact integer floor is `floor`
    /// (`floor <= x < floor + 1`) and `exact = (x == floor)` onto the `i64` lattice.
    /// When `floor == i64::MAX` and `!exact`, `x > i64::MAX` so this returns
    /// `AboveMax` (preserving the `Between(floor)` invariant `floor < i64::MAX`).
    #[inline]
    pub const fn from_i64_floor(floor: i64, exact: bool) -> Self {
        if exact {
            Self::Exact(floor)
        } else if floor == i64::MAX {
            Self::AboveMax
        } else {
            Self::Between(floor)
        }
    }

    /// Classify a non-NaN `f64` against the `i64` lattice; returns `None` for `NaN`.
    #[inline]
    pub fn from_f64(value: f64) -> Option<Self> {
        if value.is_nan() {
            return None;
        }
        if value < -TWO_POW_63 {
            return Some(Self::BelowMin);
        }
        if value >= TWO_POW_63 {
            return Some(Self::AboveMax);
        }
        let floored = value.floor();
        // `-2^63 <= floored <= 2^63 - 1024 < i64::MAX`, so the cast is exact.
        Some(Self::from_i64_floor(floored as i64, floored == value))
    }

    /// Exact `i64` label when this value equals an `i64` integer; `None` otherwise.
    #[inline]
    pub const fn exact_i64(self) -> Option<i64> {
        match self {
            Self::Exact(v) => Some(v),
            Self::BelowMin | Self::Between(_) | Self::AboveMax => None,
        }
    }

    /// Reduce `label >= self` to an inclusive lower `i64` bound:
    /// `None` means empty; `Some(None)` means unbounded below; `Some(Some(x))` means `label >= x`.
    #[inline]
    const fn ceil_i64(self) -> Option<Option<i64>> {
        match self {
            Self::BelowMin => Some(None),
            Self::Exact(v) => Some(Some(v)),
            Self::Between(floor) => Some(Some(floor + 1)),
            Self::AboveMax => None,
        }
    }

    /// Reduce `label <= self` to an inclusive upper `i64` bound:
    /// `None` means empty; `Some(None)` means unbounded above; `Some(Some(x))` means `label <= x`.
    #[inline]
    const fn floor_i64(self) -> Option<Option<i64>> {
        match self {
            Self::BelowMin => None,
            Self::Exact(v) => Some(Some(v)),
            Self::Between(floor) => Some(Some(floor)),
            Self::AboveMax => Some(None),
        }
    }
}

/// Reduce numeric slice bounds for an ordered integer index (`increasing`: `lo <= x <= hi`,
/// decreasing: `lo >= x >= hi`). Returns `None` when either bound makes the slice empty.
fn ordered_bounds(
    increasing: bool,
    lo: Option<IntBound>,
    hi: Option<IntBound>,
) -> Option<(Option<i64>, Option<i64>)> {
    let lower = |b: IntBound| if increasing { b.ceil_i64() } else { b.floor_i64() };
    let upper = |b: IntBound| if increasing { b.floor_i64() } else { b.ceil_i64() };
    let lo = match lo {
        None => None,
        Some(b) => lower(b)?,
    };
    let hi = match hi {
        None => None,
        Some(b) => upper(b)?,
    };
    Some((lo, hi))
}

impl Index {
    /// Resolve the inclusive numeric slice `[lo, hi]` on an integer index (`Range`,
    /// `IntRange`, or `Int64`). Ordered indexes compare numerically against exact `i64`
    /// labels without converting labels to `f64`; unordered indexes require each
    /// present bound to equal an existing label and otherwise return
    /// [`NumericSlice::MissingBound`] so callers format error text outside core.
    #[doc(hidden)]
    pub fn numeric_label_slice(
        &self,
        lo: Option<IntBound>,
        hi: Option<IntBound>,
    ) -> Result<NumericSlice> {
        match &self.kind {
            IndexKind::Range { start: first, len } => {
                let Some((lo, hi)) = ordered_bounds(true, lo, hi) else {
                    return Ok(NumericSlice::Bounds(0, 0));
                };
                let clamp = |x: i128| (x - *first as i128).clamp(0, *len as i128) as usize;
                let start = lo.map_or(0, |l| clamp(l as i128));
                let end = hi.map_or(*len, |h| clamp(h as i128 + 1));
                Ok(NumericSlice::Bounds(start, end.max(start)))
            }
            IndexKind::IntRange(labels) => {
                let Some((lo, hi)) = ordered_bounds(self.order.increasing, lo, hi) else {
                    return Ok(NumericSlice::Bounds(0, 0));
                };
                let (start, end) = labels.bounds(lo, hi);
                Ok(NumericSlice::Bounds(start, end))
            }
            IndexKind::Int64(v) if self.order.increasing => {
                let Some((lo, hi)) = ordered_bounds(true, lo, hi) else {
                    return Ok(NumericSlice::Bounds(0, 0));
                };
                let (start, end) = increasing_bounds(v.as_slice(), lo.as_ref(), hi.as_ref());
                Ok(NumericSlice::Bounds(start, end))
            }
            IndexKind::Int64(v) if self.order.decreasing => {
                let Some((lo, hi)) = ordered_bounds(false, lo, hi) else {
                    return Ok(NumericSlice::Bounds(0, 0));
                };
                let slice = v.as_slice();
                let start = lo.map_or(0, |lo| slice.partition_point(|&x| x > lo));
                let end = hi.map_or(slice.len(), |hi| slice.partition_point(|&x| x >= hi));
                Ok(NumericSlice::Bounds(start, end.max(start)))
            }
            IndexKind::Int64(v) => {
                let start = match lo {
                    None => 0,
                    Some(b) => match b.exact_i64().and_then(|x| v.as_slice().position(&x)) {
                        Some(p) => p,
                        None => return Ok(NumericSlice::MissingBound { right: false }),
                    },
                };
                let end = match hi {
                    None => v.len(),
                    Some(b) => match b.exact_i64().and_then(|x| v.as_slice().position(&x)) {
                        Some(p) => p + 1,
                        None => return Ok(NumericSlice::MissingBound { right: true }),
                    },
                };
                Ok(NumericSlice::Bounds(start, end.max(start)))
            }
            IndexKind::Datetime(..) | IndexKind::Str(_) => Err(VolasError::DType(
                "numeric label slice requires an integer index".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tz;

    #[test]
    fn from_f64_classifies_exact_fractional_and_extreme_bounds() {
        assert_eq!(IntBound::from_f64(f64::NAN), None);
        assert_eq!(IntBound::from_f64(f64::NEG_INFINITY), Some(IntBound::BelowMin));
        assert_eq!(IntBound::from_f64(f64::INFINITY), Some(IntBound::AboveMax));
        assert_eq!(IntBound::from_f64(-0.0), Some(IntBound::Exact(0)));
        assert_eq!(IntBound::from_f64(20.0), Some(IntBound::Exact(20)));
        assert_eq!(IntBound::from_f64(10.5), Some(IntBound::Between(10)));
        assert_eq!(IntBound::from_f64(-0.5), Some(IntBound::Between(-1)));
        assert_eq!(IntBound::from_f64(f64::from_bits(1)), Some(IntBound::Between(0)));
        assert_eq!(IntBound::from_f64(-f64::from_bits(1)), Some(IntBound::Between(-1)));

        // 2^53 and int64 boundary values
        let two_53: i64 = 1 << 53;
        assert_eq!(IntBound::from_f64(two_53 as f64), Some(IntBound::Exact(two_53)));
        assert_eq!(IntBound::from_f64(i64::MIN as f64), Some(IntBound::Exact(i64::MIN)));
        assert_eq!(IntBound::from_f64(f64::from_bits((i64::MIN as f64).to_bits() + 1)), Some(IntBound::BelowMin));
        let max_exact_f64 = f64::from_bits(TWO_POW_63.to_bits() - 1);
        assert_eq!(IntBound::from_f64(max_exact_f64), Some(IntBound::Exact(i64::MAX - 1023)));
        assert_eq!(IntBound::from_f64(TWO_POW_63), Some(IntBound::AboveMax));

        assert_eq!(IntBound::Exact(7).exact_i64(), Some(7));
        assert_eq!(IntBound::Between(7).exact_i64(), None);
        assert_eq!(IntBound::BelowMin.exact_i64(), None);
        assert_eq!(IntBound::AboveMax.exact_i64(), None);
    }

    #[test]
    fn from_i64_floor_preserves_wide_precision_and_i64_boundaries() {
        let two_53: i64 = 1 << 53;
        let odd = two_53 + 1;

        // Wide float values beyond binary64 mantissa (52 bits) keep their exact label
        // and fractional placement instead of collapsing to the narrowed f64 value.
        assert_eq!(IntBound::from_i64_floor(odd, true), IntBound::Exact(odd));
        assert_eq!(IntBound::from_i64_floor(i64::MAX, true), IntBound::Exact(i64::MAX));
        assert_eq!(IntBound::from_i64_floor(i64::MAX, false), IntBound::AboveMax);
        assert_eq!(IntBound::from_i64_floor(two_53, false), IntBound::Between(two_53));
        assert_eq!(IntBound::from_i64_floor(two_53 - 1, false), IntBound::Between(two_53 - 1));
        assert_eq!(IntBound::from_i64_floor(i64::MIN, true), IntBound::Exact(i64::MIN));
        assert_eq!(IntBound::from_i64_floor(i64::MIN, false), IntBound::Between(i64::MIN));
        assert_eq!(IntBound::from_i64_floor(0, true), IntBound::Exact(0));
        assert_eq!(IntBound::from_i64_floor(0, false), IntBound::Between(0));
        assert_eq!(IntBound::from_i64_floor(-1, false), IntBound::Between(-1));

        // End-to-end exact lookup and slice resolution at 2^53+1 and i64::MAX.
        let idx_big = Index::new(None, IndexKind::Int64(vec![two_53, odd, two_53 + 2].into())).unwrap();
        assert_eq!(
            idx_big.numeric_label_slice(None, Some(IntBound::from_i64_floor(odd, true))).unwrap(),
            NumericSlice::Bounds(0, 2)
        );
        assert_eq!(
            idx_big.numeric_label_slice(Some(IntBound::from_i64_floor(odd, true)), None).unwrap(),
            NumericSlice::Bounds(1, 3)
        );
        // Non-integer just above 2^53 excludes 2^53 as lower bound, includes it as upper bound.
        let just_above = IntBound::from_i64_floor(two_53, false);
        assert_eq!(just_above.exact_i64(), None);
        assert_eq!(idx_big.numeric_label_slice(Some(just_above), None).unwrap(), NumericSlice::Bounds(1, 3));
        assert_eq!(idx_big.numeric_label_slice(None, Some(just_above)).unwrap(), NumericSlice::Bounds(0, 1));
        // Non-integer just below 2^53 includes 2^53 as lower bound, excludes it as upper bound.
        let just_below = IntBound::from_i64_floor(two_53 - 1, false);
        assert_eq!(just_below.exact_i64(), None);
        assert_eq!(idx_big.numeric_label_slice(Some(just_below), None).unwrap(), NumericSlice::Bounds(0, 3));
        assert_eq!(idx_big.numeric_label_slice(None, Some(just_below)).unwrap(), NumericSlice::Bounds(0, 0));

        // i64::MAX and a non-integer strictly above i64::MAX (floor == i64::MAX, exact == false).
        let idx_max = Index::new(None, IndexKind::Int64(vec![i64::MAX - 1, i64::MAX].into())).unwrap();
        let at_max = IntBound::from_i64_floor(i64::MAX, true);
        let past_max = IntBound::from_i64_floor(i64::MAX, false);
        assert_eq!(at_max.exact_i64(), Some(i64::MAX));
        assert_eq!(past_max.exact_i64(), None);
        assert_eq!(idx_max.numeric_label_slice(Some(at_max), None).unwrap(), NumericSlice::Bounds(1, 2));
        assert_eq!(idx_max.numeric_label_slice(Some(past_max), None).unwrap(), NumericSlice::Bounds(0, 0));
        assert_eq!(idx_max.numeric_label_slice(None, Some(past_max)).unwrap(), NumericSlice::Bounds(0, 2));
    }

    #[test]
    fn numeric_label_slice_covers_every_integer_index_kind_and_order() {
        let range = Index::positional(3).unwrap();
        assert_eq!(range.numeric_label_slice(IntBound::from_f64(0.5), IntBound::from_f64(1.5)).unwrap(), NumericSlice::Bounds(1, 2));
        assert_eq!(range.numeric_label_slice(Some(IntBound::AboveMax), None).unwrap(), NumericSlice::Bounds(0, 0));
        assert_eq!(range.numeric_label_slice(None, Some(IntBound::BelowMin)).unwrap(), NumericSlice::Bounds(0, 0));
        assert_eq!(range.numeric_label_slice(Some(IntBound::BelowMin), Some(IntBound::AboveMax)).unwrap(), NumericSlice::Bounds(0, 3));

        let ir_desc = Index::integer_range(None, 30, -10, 3).unwrap();
        assert_eq!(ir_desc.numeric_label_slice(IntBound::from_f64(29.5), IntBound::from_f64(10.5)).unwrap(), NumericSlice::Bounds(1, 2));
        assert_eq!(ir_desc.numeric_label_slice(Some(IntBound::BelowMin), None).unwrap(), NumericSlice::Bounds(0, 0));
        assert_eq!(ir_desc.numeric_label_slice(None, Some(IntBound::AboveMax)).unwrap(), NumericSlice::Bounds(0, 0));

        let asc = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
        assert_eq!(asc.numeric_label_slice(IntBound::from_f64(10.5), IntBound::from_f64(30.5)).unwrap(), NumericSlice::Bounds(1, 3));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::Exact(10)), Some(IntBound::Exact(20))).unwrap(), NumericSlice::Bounds(0, 2));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::Exact(20)), None).unwrap(), NumericSlice::Bounds(1, 3));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::AboveMax), None).unwrap(), NumericSlice::Bounds(0, 0));

        let desc = Index::new(None, IndexKind::Int64(vec![30, 20, 10].into())).unwrap();
        assert_eq!(desc.numeric_label_slice(IntBound::from_f64(30.5), IntBound::from_f64(10.5)).unwrap(), NumericSlice::Bounds(0, 2));
        assert_eq!(desc.numeric_label_slice(Some(IntBound::BelowMin), None).unwrap(), NumericSlice::Bounds(0, 0));

        let uns = Index::new(None, IndexKind::Int64(vec![20, 10, 30].into())).unwrap();
        assert_eq!(uns.numeric_label_slice(Some(IntBound::Exact(20)), Some(IntBound::Exact(30))).unwrap(), NumericSlice::Bounds(0, 3));
        assert_eq!(uns.numeric_label_slice(Some(IntBound::Exact(10)), None).unwrap(), NumericSlice::Bounds(1, 3));
        assert_eq!(
            uns.numeric_label_slice(IntBound::from_f64(20.5), None).unwrap(),
            NumericSlice::MissingBound { right: false }
        );
        assert_eq!(
            uns.numeric_label_slice(None, IntBound::from_f64(30.5)).unwrap(),
            NumericSlice::MissingBound { right: true }
        );

        let dt = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Naive)).unwrap();
        assert!(matches!(dt.numeric_label_slice(None, None), Err(VolasError::DType(_))));
        let strs = Index::new(None, IndexKind::Str(vec!["a".to_string()].into())).unwrap();
        assert!(matches!(strs.numeric_label_slice(None, None), Err(VolasError::DType(_))));
    }
}
