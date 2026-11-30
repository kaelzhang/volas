//! The per-bar terms of the running volume trends (PVT, NVI / PVI): relative price
//! changes, formed in range where finite prices overflow their difference.

/// PVT's relative change `(close − prev)/prev` of a bar, the one owner for the full
/// computation and the resumes; finite prices whose difference overflows form it scaled
/// into range. Its volume enters the running [`crate::range::Total`] lowered
/// ([`crate::range::Total::add_times`]), so a bar's flow past the range is still added.
#[inline(always)]
pub(super) fn pvt_change(close: f64, prev: f64) -> f64 {
    let value = (close - prev) / prev;
    if value.is_finite() { value } else { pvt_change_wide(close, prev) }
}

#[cold]
#[inline(never)]
fn pvt_change_wide(close: f64, prev: f64) -> f64 {
    crate::range::widened([close, prev], 0, |[c, p]| (c - p) / p)
}

/// NVI / PVI's growth `1 + (close − prev)/prev` on a triggered bar, the one owner for
/// the full computation and the resumes; finite prices whose change overflows form it
/// scaled into range (the ratio does not see the scaling).
#[inline(always)]
pub(super) fn index_growth(close: f64, prev: f64) -> f64 {
    let value = 1.0 + (close - prev) / prev;
    if value.is_finite() { value } else { index_growth_wide(close, prev) }
}

#[cold]
#[inline(never)]
fn index_growth_wide(close: f64, prev: f64) -> f64 {
    crate::range::widened([close, prev], 0, |[c, p]| 1.0 + (c - p) / p)
}
