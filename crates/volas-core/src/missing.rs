//! Non-finite numeric inputs: the shared predicate and scan for storage and compute.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NanPolicy {
    Propagate,
    Omit,
    Raise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clock {
    Observations,
    Positions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndicatorOptions {
    pub nan_policy: NanPolicy,
    pub recursive_clock: Clock,
    pub window_clock: Clock,
}

impl Default for IndicatorOptions {
    fn default() -> Self {
        Self { nan_policy: NanPolicy::Propagate, recursive_clock: Clock::Observations, window_clock: Clock::Observations }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatNaNMode {
    Preserve,
    AsNA,
}

impl FloatNaNMode {
    /// Whether an otherwise valid floating-point input becomes NA during import.
    #[inline]
    pub fn is_na(self, value: impl Into<f64>) -> bool {
        self == Self::AsNA && value.into().is_nan()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFacts {
    pub has_nan: bool,
    pub has_infinity: bool,
}

/// Inclusive magnitude limit of an admitted column.
pub const INPUT_MAGNITUDE_LIMIT: f64 = volas_numeric::ieee::BAND_LIMIT;

/// Inclusive lower magnitude of nonzero cells in an admitted band.
pub const INPUT_MAGNITUDE_FLOOR: f64 = volas_numeric::ieee::BAND_FLOOR;

/// What is known about the f64 values read from a numeric column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum InputFact {
    /// Like `Bounded`, and every nonzero magnitude is at least
    /// [`INPUT_MAGNITUDE_FLOOR`].
    WithinBand = 1,
    /// All values are finite and within [`INPUT_MAGNITUDE_LIMIT`].
    Bounded,
    /// All values are finite, without an upper magnitude guarantee.
    Finite,
    /// At least one value is non-finite.
    NonFinite,
}

impl InputFact {
    #[inline]
    pub(crate) fn from_state(state: u8) -> Option<Self> {
        match state {
            1 => Some(Self::WithinBand),
            2 => Some(Self::Bounded),
            3 => Some(Self::Finite),
            4 => Some(Self::NonFinite),
            _ => None,
        }
    }

    /// Whether every cell is finite and inside the inclusive upper bound.
    #[inline]
    pub fn is_bounded(self) -> bool {
        self <= Self::Bounded
    }

    /// Test the lower bound when an upper bound is already known for `values`.
    /// The returned fact applies to these same values.
    pub fn with_floor(self, values: &[f64]) -> Self {
        if self != Self::Bounded { return self; }
        let in_band = |x: f64| (x == 0.0) | (x.abs() >= INPUT_MAGNITUDE_FLOOR);
        if values.chunks(16).all(|block| block.iter().fold(true, |all, &x| all & in_band(x))) {
            Self::WithinBand
        } else {
            self
        }
    }

    /// The guarantees that hold for every subrange of these values.
    #[inline]
    pub fn subrange(self) -> Option<Self> {
        (self != Self::NonFinite).then_some(self)
    }

    #[inline]
    pub(crate) fn of(value: f64) -> Self {
        if value.abs() <= INPUT_MAGNITUDE_LIMIT { Self::Bounded }
        else if value.is_finite() { Self::Finite }
        else { Self::NonFinite }
    }
}

/// Whether the input contains an IEEE NaN.
#[inline]
pub fn any_nan(x: &[f64]) -> bool {
    scan_nan(x)
}

/// Whether any value of `x` is NaN — branch-free over fixed chunks so the scan
/// vectorises.
pub(crate) fn scan_nan<T: crate::buffer::Float>(x: &[T]) -> bool {
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        if c.iter().fold(false, |acc, &v| acc | v.is_nan_value()) {
            return true;
        }
    }
    chunks.remainder().iter().any(|&v| v.is_nan_value())
}

/// Whether any input contains an IEEE NaN or infinity.
#[inline]
pub fn any_nonfinite(x: &[f64]) -> bool {
    first_outside_f64(x, f64::INFINITY).is_some()
}

/// Establish the bounded and finite facts together. When a block fails the stricter
/// comparison, the earlier blocks are already proven finite. Only that block and
/// the remaining rows need the non-finite comparison.
#[inline]
pub fn input_fact(x: &[f64]) -> InputFact {
    match first_outside_f64(x, INPUT_MAGNITUDE_LIMIT.next_up()) {
        Some(first) => outside_fact(x, first),
        None => InputFact::Bounded,
    }
}

#[cold]
#[inline(never)]
fn outside_fact(x: &[f64], first: &f64) -> InputFact {
    // SAFETY: the scan returns a reference to a value in x.
    let start = unsafe { std::ptr::from_ref(first).offset_from_unsigned(x.as_ptr()) };
    if any_nonfinite(&x[start..]) { InputFact::NonFinite } else { InputFact::Finite }
}

/// The first value of the earliest block containing a value that fails
/// `abs(value) < limit`. Compare 32 rows, then eight, then the scalar tail.
#[inline(never)]
#[allow(clippy::needless_return)] // mutually exclusive architecture implementations
fn first_outside_f64(x: &[f64], limit: f64) -> Option<&f64> {
    let mut chunks = x.chunks_exact(32);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory on aarch64. Each unaligned two-lane load is
    // inside its initialized 32-row chunk or eight-row remainder chunk.
    unsafe {
        use std::arch::aarch64::*;
        let inf = vdupq_n_f64(limit);
        for c in &mut chunks {
            let p = c.as_ptr();
            let m0 = vcaltq_f64(vld1q_f64(p), inf);
            let m1 = vcaltq_f64(vld1q_f64(p.add(2)), inf);
            let m2 = vcaltq_f64(vld1q_f64(p.add(4)), inf);
            let m3 = vcaltq_f64(vld1q_f64(p.add(6)), inf);
            let m4 = vcaltq_f64(vld1q_f64(p.add(8)), inf);
            let m5 = vcaltq_f64(vld1q_f64(p.add(10)), inf);
            let m6 = vcaltq_f64(vld1q_f64(p.add(12)), inf);
            let m7 = vcaltq_f64(vld1q_f64(p.add(14)), inf);
            let m8 = vcaltq_f64(vld1q_f64(p.add(16)), inf);
            let m9 = vcaltq_f64(vld1q_f64(p.add(18)), inf);
            let m10 = vcaltq_f64(vld1q_f64(p.add(20)), inf);
            let m11 = vcaltq_f64(vld1q_f64(p.add(22)), inf);
            let m12 = vcaltq_f64(vld1q_f64(p.add(24)), inf);
            let m13 = vcaltq_f64(vld1q_f64(p.add(26)), inf);
            let m14 = vcaltq_f64(vld1q_f64(p.add(28)), inf);
            let m15 = vcaltq_f64(vld1q_f64(p.add(30)), inf);
            let finite = vandq_u64(
                vandq_u64(
                    vandq_u64(vandq_u64(m0, m1), vandq_u64(m2, m3)),
                    vandq_u64(vandq_u64(m4, m5), vandq_u64(m6, m7)),
                ),
                vandq_u64(
                    vandq_u64(vandq_u64(m8, m9), vandq_u64(m10, m11)),
                    vandq_u64(vandq_u64(m12, m13), vandq_u64(m14, m15)),
                ),
            );
            if vminvq_u32(vreinterpretq_u32_u64(finite)) == 0 {
                return c.first();
            }
        }
        let mut remainder = chunks.remainder().chunks_exact(8);
        for c in &mut remainder {
            let p = c.as_ptr();
            let m0 = vcaltq_f64(vld1q_f64(p), inf);
            let m1 = vcaltq_f64(vld1q_f64(p.add(2)), inf);
            let m2 = vcaltq_f64(vld1q_f64(p.add(4)), inf);
            let m3 = vcaltq_f64(vld1q_f64(p.add(6)), inf);
            let finite = vandq_u64(vandq_u64(m0, m1), vandq_u64(m2, m3));
            if vminvq_u32(vreinterpretq_u32_u64(finite)) == 0 {
                return c.first();
            }
        }
        return outside_tail(remainder.remainder(), limit);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is mandatory on x86_64. Each unaligned two-lane load is
    // inside its initialized 32-row chunk or eight-row remainder chunk.
    unsafe {
        use std::arch::x86_64::*;
        let inf = _mm_set1_pd(limit);
        let sign = _mm_set1_pd(-0.0);
        for c in &mut chunks {
            let p = c.as_ptr();
            let m0 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p)), inf);
            let m1 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(2))), inf);
            let m2 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(4))), inf);
            let m3 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(6))), inf);
            let m4 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(8))), inf);
            let m5 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(10))), inf);
            let m6 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(12))), inf);
            let m7 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(14))), inf);
            let m8 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(16))), inf);
            let m9 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(18))), inf);
            let m10 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(20))), inf);
            let m11 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(22))), inf);
            let m12 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(24))), inf);
            let m13 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(26))), inf);
            let m14 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(28))), inf);
            let m15 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(30))), inf);
            let finite = _mm_and_pd(
                _mm_and_pd(
                    _mm_and_pd(_mm_and_pd(m0, m1), _mm_and_pd(m2, m3)),
                    _mm_and_pd(_mm_and_pd(m4, m5), _mm_and_pd(m6, m7)),
                ),
                _mm_and_pd(
                    _mm_and_pd(_mm_and_pd(m8, m9), _mm_and_pd(m10, m11)),
                    _mm_and_pd(_mm_and_pd(m12, m13), _mm_and_pd(m14, m15)),
                ),
            );
            if _mm_movemask_pd(finite) != 3 {
                return c.first();
            }
        }
        let mut remainder = chunks.remainder().chunks_exact(8);
        for c in &mut remainder {
            let p = c.as_ptr();
            let m0 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p)), inf);
            let m1 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(2))), inf);
            let m2 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(4))), inf);
            let m3 = _mm_cmplt_pd(_mm_andnot_pd(sign, _mm_loadu_pd(p.add(6))), inf);
            let finite = _mm_and_pd(_mm_and_pd(m0, m1), _mm_and_pd(m2, m3));
            if _mm_movemask_pd(finite) != 3 {
                return c.first();
            }
        }
        return outside_tail(remainder.remainder(), limit);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for c in &mut chunks {
            if c.iter().fold(false, |acc, &v| acc | (v.abs() >= limit || v.is_nan())) {
                return c.first();
            }
        }
        outside_tail(chunks.remainder(), limit)
    }
}


#[inline]
fn outside_tail(tail: &[f64], limit: f64) -> Option<&f64> {
    tail.iter().find(|&&value| value.abs() >= limit || value.is_nan())
}

/// Native f32 version of the shared non-finite input scan.
#[inline(never)]
#[allow(clippy::needless_return)] // mutually exclusive architecture implementations
pub fn any_nonfinite_f32(x: &[f32]) -> bool {
    let mut chunks = x.chunks_exact(32);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: SIMD is mandatory on this architecture; every unaligned four-lane
    // load stays inside its initialized 32-row or eight-row chunk.
    unsafe {
        use std::arch::aarch64::*;
        let inf = vdupq_n_f32(f32::INFINITY);
        for c in &mut chunks {
            let p = c.as_ptr();
            let m0 = vcaltq_f32(vld1q_f32(p), inf);
            let m1 = vcaltq_f32(vld1q_f32(p.add(4)), inf);
            let m2 = vcaltq_f32(vld1q_f32(p.add(8)), inf);
            let m3 = vcaltq_f32(vld1q_f32(p.add(12)), inf);
            let m4 = vcaltq_f32(vld1q_f32(p.add(16)), inf);
            let m5 = vcaltq_f32(vld1q_f32(p.add(20)), inf);
            let m6 = vcaltq_f32(vld1q_f32(p.add(24)), inf);
            let m7 = vcaltq_f32(vld1q_f32(p.add(28)), inf);
            let finite = vandq_u32(vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3)), vandq_u32(vandq_u32(m4, m5), vandq_u32(m6, m7)));
            if vminvq_u32(finite) == 0 {
                return true;
            }
        }
        let mut remainder = chunks.remainder().chunks_exact(8);
        for c in &mut remainder {
            let p = c.as_ptr();
            let m0 = vcaltq_f32(vld1q_f32(p), inf);
            let m1 = vcaltq_f32(vld1q_f32(p.add(4)), inf);
            let finite = vandq_u32(m0, m1);
            if vminvq_u32(finite) == 0 {
                return true;
            }
        }
        return remainder.remainder().iter().any(|&v| !v.is_finite());
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SIMD is mandatory on this architecture; every unaligned four-lane
    // load stays inside its initialized 32-row or eight-row chunk.
    unsafe {
        use std::arch::x86_64::*;
        let inf = _mm_set1_ps(f32::INFINITY);
        let sign = _mm_set1_ps(-0.0);
        for c in &mut chunks {
            let p = c.as_ptr();
            let m0 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p)), inf);
            let m1 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(4))), inf);
            let m2 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(8))), inf);
            let m3 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(12))), inf);
            let m4 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(16))), inf);
            let m5 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(20))), inf);
            let m6 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(24))), inf);
            let m7 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(28))), inf);
            let finite = _mm_and_ps(_mm_and_ps(_mm_and_ps(m0, m1), _mm_and_ps(m2, m3)), _mm_and_ps(_mm_and_ps(m4, m5), _mm_and_ps(m6, m7)));
            if _mm_movemask_ps(finite) != 15 {
                return true;
            }
        }
        let mut remainder = chunks.remainder().chunks_exact(8);
        for c in &mut remainder {
            let p = c.as_ptr();
            let m0 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p)), inf);
            let m1 = _mm_cmplt_ps(_mm_andnot_ps(sign, _mm_loadu_ps(p.add(4))), inf);
            let finite = _mm_and_ps(m0, m1);
            if _mm_movemask_ps(finite) != 15 {
                return true;
            }
        }
        return remainder.remainder().iter().any(|&v| !v.is_finite());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for c in &mut chunks {
            if c.iter().fold(false, |acc, &v| acc | !v.is_finite()) {
                return true;
            }
        }
        chunks.remainder().iter().any(|&v| !v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_scans_cover_every_lane_and_remainder() {
        for len in 0..=70 {
            let mut single = vec![f32::MAX; len];
            let mut double = vec![f64::MAX; len];
            assert!(!any_nonfinite_f32(&single));
            assert!(!any_nonfinite(&double));
            for lane in 0..len {
                for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    single[lane] = bad;
                    double[lane] = bad as f64;
                    assert!(any_nonfinite_f32(&single), "len={len}, lane={lane}, bad={bad}");
                    assert!(any_nonfinite(&double), "len={len}, lane={lane}, bad={bad}");
                }
                single[lane] = f32::MAX;
                double[lane] = f64::MAX;
            }
        }
        for finite in [0.0, -0.0, f32::MIN_POSITIVE, -f32::MAX] {
            assert!(!any_nonfinite_f32(&[finite; 70]));
        }
    }
}
