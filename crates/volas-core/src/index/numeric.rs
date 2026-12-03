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

impl IntBound {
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
        let integer = floored as i64;
        Some(if floored == value {
            Self::Exact(integer)
        } else {
            Self::Between(integer)
        })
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
    /// `[start, end)` positions of the inclusive numeric slice `[lo, hi]` on an integer
    /// index (`Range`, `IntRange`, or `Int64`). Ordered indexes compare numerically
    /// against exact `i64` labels without converting labels to `f64`; unordered indexes
    /// require each present bound to equal an existing label (`missing(false)` formats a
    /// missing left bound and `missing(true)` formats a missing right bound).
    pub fn numeric_label_slice(
        &self,
        lo: Option<IntBound>,
        hi: Option<IntBound>,
        missing: impl Fn(bool) -> String,
    ) -> Result<(usize, usize)> {
        match &self.kind {
            IndexKind::Range { start: first, len } => {
                let Some((lo, hi)) = ordered_bounds(true, lo, hi) else {
                    return Ok((0, 0));
                };
                let clamp = |x: i128| (x - *first as i128).clamp(0, *len as i128) as usize;
                let start = lo.map_or(0, |l| clamp(l as i128));
                let end = hi.map_or(*len, |h| clamp(h as i128 + 1));
                Ok((start, end.max(start)))
            }
            IndexKind::IntRange(labels) => {
                let Some((lo, hi)) = ordered_bounds(self.order.increasing, lo, hi) else {
                    return Ok((0, 0));
                };
                Ok(labels.bounds(lo, hi))
            }
            IndexKind::Int64(v) if self.order.increasing => {
                let Some((lo, hi)) = ordered_bounds(true, lo, hi) else {
                    return Ok((0, 0));
                };
                Ok(increasing_bounds(v.as_slice(), lo.as_ref(), hi.as_ref()))
            }
            IndexKind::Int64(v) if self.order.decreasing => {
                let Some((lo, hi)) = ordered_bounds(false, lo, hi) else {
                    return Ok((0, 0));
                };
                let slice = v.as_slice();
                let start = lo.map_or(0, |lo| slice.partition_point(|&x| x > lo));
                let end = hi.map_or(slice.len(), |hi| slice.partition_point(|&x| x >= hi));
                Ok((start, end.max(start)))
            }
            IndexKind::Int64(v) => {
                let exact = |bound: IntBound, right: bool| -> Result<usize> {
                    bound
                        .exact_i64()
                        .and_then(|x| v.as_slice().position(&x))
                        .ok_or_else(|| {
                            let side = if right { "right" } else { "left" };
                            let text = missing(right);
                            VolasError::Key(format!(
                                "Cannot get {side} slice bound for non-monotonic index with a \
                                 missing label {text}. Either sort the index or specify an existing label."
                            ))
                        })
                };
                let start = lo.map_or(Ok(0), |b| exact(b, false))?;
                let end = hi.map_or(Ok(v.len()), |b| exact(b, true).map(|p| p + 1))?;
                Ok((start, end.max(start)))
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
    fn numeric_label_slice_covers_every_integer_index_kind_and_order() {
        let unused = |_: bool| String::new();
        let range = Index::positional(3).unwrap();
        assert_eq!(range.numeric_label_slice(IntBound::from_f64(0.5), IntBound::from_f64(1.5), unused).unwrap(), (1, 2));
        assert_eq!(range.numeric_label_slice(Some(IntBound::AboveMax), None, unused).unwrap(), (0, 0));
        assert_eq!(range.numeric_label_slice(None, Some(IntBound::BelowMin), unused).unwrap(), (0, 0));
        assert_eq!(range.numeric_label_slice(Some(IntBound::BelowMin), Some(IntBound::AboveMax), unused).unwrap(), (0, 3));

        let ir_desc = Index::integer_range(None, 30, -10, 3).unwrap();
        assert_eq!(ir_desc.numeric_label_slice(IntBound::from_f64(29.5), IntBound::from_f64(10.5), unused).unwrap(), (1, 2));
        assert_eq!(ir_desc.numeric_label_slice(Some(IntBound::BelowMin), None, unused).unwrap(), (0, 0));
        assert_eq!(ir_desc.numeric_label_slice(None, Some(IntBound::AboveMax), unused).unwrap(), (0, 0));

        let asc = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
        assert_eq!(asc.numeric_label_slice(IntBound::from_f64(10.5), IntBound::from_f64(30.5), unused).unwrap(), (1, 3));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::Exact(10)), Some(IntBound::Exact(20)), unused).unwrap(), (0, 2));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::Exact(20)), None, unused).unwrap(), (1, 3));
        assert_eq!(asc.numeric_label_slice(Some(IntBound::AboveMax), None, unused).unwrap(), (0, 0));

        let desc = Index::new(None, IndexKind::Int64(vec![30, 20, 10].into())).unwrap();
        assert_eq!(desc.numeric_label_slice(IntBound::from_f64(30.5), IntBound::from_f64(10.5), unused).unwrap(), (0, 2));
        assert_eq!(desc.numeric_label_slice(Some(IntBound::BelowMin), None, unused).unwrap(), (0, 0));

        let uns = Index::new(None, IndexKind::Int64(vec![20, 10, 30].into())).unwrap();
        assert_eq!(uns.numeric_label_slice(Some(IntBound::Exact(20)), Some(IntBound::Exact(30)), unused).unwrap(), (0, 3));
        assert!(matches!(
            uns.numeric_label_slice(IntBound::from_f64(20.5), None, |r| if r { "r" } else { "20.5" }.into()),
            Err(VolasError::Key(msg)) if msg.contains("left") && msg.contains("20.5")
        ));
        assert!(matches!(
            uns.numeric_label_slice(None, IntBound::from_f64(30.5), |r| if r { "30.5" } else { "l" }.into()),
            Err(VolasError::Key(msg)) if msg.contains("right") && msg.contains("30.5")
        ));

        let dt = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Naive)).unwrap();
        assert!(matches!(dt.numeric_label_slice(None, None, unused), Err(VolasError::DType(_))));
        let strs = Index::new(None, IndexKind::Str(vec!["a".to_string()].into())).unwrap();
        assert!(matches!(strs.numeric_label_slice(None, None, unused), Err(VolasError::DType(_))));
    }
}
