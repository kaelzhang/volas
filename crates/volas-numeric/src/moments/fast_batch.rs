//! 64-row chunked ILP drivers for contiguous-slice rolling dispersion and
//! Bollinger `(mean, std)` certification.
//!
//! Splitting each 64-row chunk into (1) a minimal loop-carried double-double
//! `(S1, S2)` update and (2) an independent, branch-light certification pass
//! breaks the ~230-cycle per-row serialization bottleneck while preserving
//! bit-for-bit agreement with [`FixedVariance`].

use crate::ieee::{two_diff, two_prod, two_sum, MOMENT_HIGH};

use super::dispersion::{CertifiedMoments, Dispersion};
use super::fast::{
    centered_m2_with_bound, certify_dispersion_from_m2, dispersion_denom, pos_next_down,
    resolve_exact_mean, BOUND_FUDGE, ERR_ACC_FACTOR, MAX_OPS, MIN_ERR, MIN_SUB, MIN_VAL,
    STERBENZ_MIN, SUB_FUDGE, U,
};
use super::fixed::FixedVariance;

const CHUNK: usize = 64;

#[derive(Clone, Copy)]
struct ChunkState {
    anchor: f64,
    anchor_lo: f64,
    anchor_hi: f64,
    s1_hi: f64,
    s1_lo: f64,
    s1_err: f64,
    s2_hi: f64,
    s2_lo: f64,
    s2_err: f64,
    ops: u64,
    valid: bool,
}

impl ChunkState {
    #[inline(always)]
    const fn invalid() -> Self {
        Self {
            anchor: 0.0,
            anchor_lo: f64::INFINITY,
            anchor_hi: f64::NEG_INFINITY,
            s1_hi: 0.0,
            s1_lo: 0.0,
            s1_err: 0.0,
            s2_hi: 0.0,
            s2_lo: 0.0,
            s2_err: 0.0,
            ops: 0,
            valid: false,
        }
    }

    /// Seed anchored double-double sums from a contiguous `window` slice.
    /// Succeeds whenever `window[0] >= STERBENZ_MIN && window[0] <= MOMENT_HIGH`
    /// and every element lies inside `[0.5 * anchor, min(2 * anchor, MOMENT_HIGH)]`.
    #[inline]
    fn seed(window: &[f64]) -> Self {
        let Some(&anchor) = window.first() else {
            return Self::invalid();
        };
        if !(STERBENZ_MIN..=MOMENT_HIGH).contains(&anchor) {
            return Self::invalid();
        }
        let anchor_lo = 0.5 * anchor;
        let anchor_hi = (2.0 * anchor).min(MOMENT_HIGH);
        let (mut s1_hi, mut s1_lo, mut s1_err) = (0.0, 0.0, 0.0);
        let (mut s2_hi, mut s2_lo, mut s2_err) = (0.0, 0.0, 0.0);
        let mut ops = 0u64;
        for &x in &window[1..] {
            if !(x >= anchor_lo && x <= anchor_hi) {
                return Self::invalid();
            }
            let d = x - anchor;
            if d == 0.0 {
                continue;
            }
            let (h, l) = two_prod(d, d);
            let (s1, e1) = two_sum(s1_hi, d);
            let c1 = s1_lo + e1;
            s1_hi = s1;
            s1_lo = c1;
            s1_err += c1.abs();

            let (s2, e2) = two_sum(s2_hi, h);
            let c2a = s2_lo + e2;
            let c2b = c2a + l;
            s2_hi = s2;
            s2_lo = c2b;
            s2_err += c2a.abs() + c2b.abs();
            ops += 1;
        }
        Self {
            anchor,
            anchor_lo,
            anchor_hi,
            s1_hi,
            s1_lo,
            s1_err,
            s2_hi,
            s2_lo,
            s2_err,
            ops,
            valid: true,
        }
    }

    #[inline(always)]
    fn chunk_in_band(&self, leave: &[f64], enter: &[f64]) -> bool {
        if !self.valid || self.ops.saturating_add(4 * CHUNK as u64) >= MAX_OPS {
            return false;
        }
        let lo = self.anchor_lo;
        let hi = self.anchor_hi;
        let mut ok = true;
        for (&l, &e) in leave.iter().zip(enter.iter()) {
            ok &= (l >= lo) & (l <= hi) & (e >= lo) & (e <= hi);
        }
        ok
    }
}

#[inline(always)]
fn certify_mean_words(
    anchor: f64,
    n: f64,
    inv_n: f64,
    s1_h: f64,
    s1_l: f64,
    eps1: f64,
) -> Option<f64> {
    let q_hi = s1_h * inv_n;
    if !q_hi.is_finite() {
        return None;
    }
    let r1 = (-q_hi).mul_add(n, s1_h);
    let rem = r1 + s1_l;
    let q_lo = rem * inv_n;
    if !q_lo.is_finite() {
        return None;
    }
    let eps_q = (eps1 * inv_n
        + (8.0 * U) * ((r1.abs() + rem.abs()) * inv_n + q_lo.abs())
        + MIN_ERR)
        * BOUND_FUDGE;
    let (a_hi, a_lo) = two_sum(anchor, q_hi);
    let tail_m = a_lo + q_lo;
    if !a_hi.is_finite() || !tail_m.is_finite() {
        return None;
    }
    let (m_est, m_rem) = two_sum(a_hi, tail_m);
    let abs_m = m_est.abs();
    if !abs_m.is_finite() || abs_m < MIN_VAL {
        return None;
    }
    let eps_m = (eps_q + (2.0 * U) * tail_m.abs()) * BOUND_FUDGE;
    let half_step = 0.5 * (abs_m - pos_next_down(abs_m));
    if eps_m.is_finite() && m_rem.abs() < (half_step - eps_m) * SUB_FUDGE {
        Some(m_est)
    } else {
        None
    }
}

#[cold]
#[inline(never)]
fn exact_window_dispersion(window: &[f64], ddof: usize, kind: Dispersion) -> f64 {
    let first = window[0];
    let mut flat = first.is_finite();
    let mut fv = FixedVariance::new();
    for &x in window {
        if !x.is_finite() {
            return f64::NAN;
        }
        flat &= x == first;
        fv.update(x, true);
    }
    if flat {
        return 0.0;
    }
    fv.readout(window.len())
        .and_then(|s| s.project(ddof, kind))
        .unwrap_or(f64::NAN)
}

#[cold]
#[inline(never)]
fn exact_window_mean_std(
    window: &[f64],
    ddof: usize,
    project_exact: &impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) -> f64 {
    let first = window[0];
    let mut flat = first.is_finite();
    let mut bad_sum = 0.0;
    let mut has_bad = false;
    for &x in window {
        if !x.is_finite() {
            has_bad = true;
            bad_sum += x;
            flat = false;
        } else {
            flat &= x == first;
        }
    }
    if has_bad {
        return project_exact(bad_sum, f64::NAN, false, None);
    }
    if flat {
        let mean = if first == 0.0 { 0.0 } else { first };
        return project_exact(mean, 0.0, true, None);
    }
    let mut fv = FixedVariance::new();
    for &x in window {
        fv.update(x, true);
    }
    let sample = fv.readout(window.len()).expect("complete finite window");
    let deviation = sample
        .project(ddof, Dispersion::StandardDeviation)
        .expect("positive period");
    project_exact(sample.mean_wide().value(), deviation, false, Some(&sample))
}

#[inline(always)]
fn advance_chunk(
    state: &mut ChunkState,
    leave: &[f64],
    enter: &[f64],
    s1h_buf: &mut [f64; CHUNK],
    s1l_buf: &mut [f64; CHUNK],
    s2h_buf: &mut [f64; CHUNK],
    s2l_buf: &mut [f64; CHUNK],
) -> (f64, f64) {
    let anchor = state.anchor;
    let (mut s1_hi, mut s1_lo, mut s1_err) = (state.s1_hi, state.s1_lo, state.s1_err);
    let (mut s2_hi, mut s2_lo, mut s2_err) = (state.s2_hi, state.s2_lo, state.s2_err);
    let len = leave.len();
    for k in 0..len {
        let d_in = enter[k] - anchor;
        let d_out = leave[k] - anchor;
        let (dd1_h, dd1_l) = two_diff(d_in, d_out);
        let (s1, e1) = two_sum(s1_hi, dd1_h);
        let c1a = s1_lo + e1;
        let c1b = c1a + dd1_l;
        s1_hi = s1;
        s1_lo = c1b;
        s1_err += c1a.abs() + c1b.abs();

        let (h_in, l_in) = two_prod(d_in, d_in);
        let (h_out, l_out) = two_prod(d_out, d_out);
        let (dh, eh) = two_diff(h_in, h_out);
        let dl_diff = l_in - l_out;
        let dl = dl_diff + eh;
        let (s2, e2) = two_sum(s2_hi, dh);
        let c2a = s2_lo + e2;
        let c2b = c2a + dl;
        s2_hi = s2;
        s2_lo = c2b;
        s2_err += dl_diff.abs() + dl.abs() + c2a.abs() + c2b.abs();

        s1h_buf[k] = s1_hi;
        s1l_buf[k] = s1_lo;
        s2h_buf[k] = s2_hi;
        s2l_buf[k] = s2_lo;
    }
    state.s1_hi = s1_hi;
    state.s1_lo = s1_lo;
    state.s1_err = s1_err;
    state.s2_hi = s2_hi;
    state.s2_lo = s2_lo;
    state.s2_err = s2_err;
    state.ops += 2 * len as u64;
    let ops_f = state.ops as f64;
    let eps1 = ERR_ACC_FACTOR * s1_err + (2.0 * ops_f) * MIN_SUB;
    let eps2 = ERR_ACC_FACTOR * s2_err + (4.0 * ops_f) * MIN_SUB;
    (eps1, eps2)
}

#[inline(always)]
fn run_dispersion_chunked<const KIND: u8>(
    data: &[f64],
    period: usize,
    ddof: usize,
    dst: &mut [f64],
) {
    let kind = match KIND {
        0 => Dispersion::Variance,
        1 => Dispersion::StandardDeviation,
        _ => Dispersion::StandardError,
    };
    let Some(denom_u64) = dispersion_denom(period, ddof, kind) else {
        for row in (period - 1)..data.len() {
            dst[row] = exact_window_dispersion(&data[row + 1 - period..=row], ddof, kind);
        }
        return;
    };
    let n = period as f64;
    let d = denom_u64 as f64;
    let inv_d = 1.0 / d;

    let mut state = ChunkState::seed(&data[..period]);
    dst[period - 1] = if state.valid {
        let ops_f = state.ops as f64;
        let eps1 = ERR_ACC_FACTOR * state.s1_err + (2.0 * ops_f) * MIN_SUB;
        let eps2 = ERR_ACC_FACTOR * state.s2_err + (4.0 * ops_f) * MIN_SUB;
        let (s1_h, s1_l) = two_sum(state.s1_hi, state.s1_lo);
        let (s2_h, s2_l) = two_sum(state.s2_hi, state.s2_lo);
        centered_m2_with_bound(n, s1_h, s1_l, eps1, s2_h, s2_l, eps2)
            .and_then(|(m2_h, m2_l, e)| certify_dispersion_from_m2(m2_h, m2_l, e, d, inv_d, kind))
            .unwrap_or_else(|| exact_window_dispersion(&data[..period], ddof, kind))
    } else {
        exact_window_dispersion(&data[..period], ddof, kind)
    };

    let mut s1h_buf = [0.0f64; CHUNK];
    let mut s1l_buf = [0.0f64; CHUNK];
    let mut s2h_buf = [0.0f64; CHUNK];
    let mut s2l_buf = [0.0f64; CHUNK];
    let mut start = period;
    while start < data.len() {
        let len = CHUNK.min(data.len() - start);
        let leave = &data[start - period..start - period + len];
        let enter = &data[start..start + len];
        if !state.chunk_in_band(leave, enter) {
            state = ChunkState::seed(&data[start - period..start]);
        }
        if state.chunk_in_band(leave, enter) {
            let (eps1, eps2) = advance_chunk(
                &mut state,
                leave,
                enter,
                &mut s1h_buf,
                &mut s1l_buf,
                &mut s2h_buf,
                &mut s2l_buf,
            );
            let out = &mut dst[start..start + len];
            let mut misses = 0u64;
            for k in 0..len {
                let (s1_h, s1_l) = two_sum(s1h_buf[k], s1l_buf[k]);
                let (s2_h, s2_l) = two_sum(s2h_buf[k], s2l_buf[k]);
                if let Some(val) = centered_m2_with_bound(n, s1_h, s1_l, eps1, s2_h, s2_l, eps2)
                    .and_then(|(m2_h, m2_l, e)| {
                        certify_dispersion_from_m2(m2_h, m2_l, e, d, inv_d, kind)
                    })
                {
                    out[k] = val;
                } else {
                    misses |= 1u64 << k;
                }
            }
            if misses != 0 {
                let miss_count = misses.count_ones();
                let mut m = misses;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let row = start + k;
                    out[k] = exact_window_dispersion(&data[row + 1 - period..=row], ddof, kind);
                }
                if miss_count >= 4 {
                    state = ChunkState::seed(&data[start + len - period..start + len]);
                }
            }
        } else {
            for k in 0..len {
                let row = start + k;
                dst[row] = exact_window_dispersion(&data[row + 1 - period..=row], ddof, kind);
            }
            state.valid = false;
        }
        start += len;
    }
}

crate::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_dispersion_var(data: &[f64], period: usize, ddof: usize, dst: &mut [f64]) {
    run_dispersion_chunked::<0>(data, period, ddof, dst);
}
}
crate::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_dispersion_std(data: &[f64], period: usize, ddof: usize, dst: &mut [f64]) {
    run_dispersion_chunked::<1>(data, period, ddof, dst);
}
}
crate::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_dispersion_sem(data: &[f64], period: usize, ddof: usize, dst: &mut [f64]) {
    run_dispersion_chunked::<2>(data, period, ddof, dst);
}
}

/// Chunked, 0.5-ULP-certified rolling dispersion for complete fixed windows of
/// `period` rows on a contiguous `&[f64]` slice. Writes `dst[period - 1..data.len()]`.
///
/// Only valid when `period >= 2`, `period <= data.len()`, `period > ddof`, and
/// every complete window requires all `period` finite observations (no skip-NaN).
pub fn rolling_dispersion_slice(
    data: &[f64],
    period: usize,
    ddof: usize,
    kind: Dispersion,
    dst: &mut [f64],
) {
    if period == 0 || period > data.len() || period <= ddof {
        return;
    }
    if period == 1 {
        for (row, &x) in data.iter().enumerate() {
            dst[row] = if x.is_finite() { 0.0 } else { f64::NAN };
        }
        return;
    }
    match kind {
        Dispersion::Variance => run_dispersion_var(data, period, ddof, dst),
        Dispersion::StandardDeviation => run_dispersion_std(data, period, ddof, dst),
        Dispersion::StandardError => run_dispersion_sem(data, period, ddof, dst),
    }
}

crate::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn run_mean_std_chunked(
    data: &[f64],
    period: usize,
    ddof: usize,
    dst: &mut [f64],
    try_fast: impl Fn(f64, f64) -> Option<f64>,
    project_exact: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) {
    let Some(denom_u64) = dispersion_denom(period, ddof, Dispersion::StandardDeviation) else {
        for row in (period - 1)..data.len() {
            dst[row] = exact_window_mean_std(&data[row + 1 - period..=row], ddof, &project_exact);
        }
        return;
    };
    let n = period as f64;
    let inv_n = 1.0 / n;
    let d = denom_u64 as f64;
    let inv_d = 1.0 / d;

    let mut state = ChunkState::seed(&data[..period]);
    dst[period - 1] = exact_window_mean_std(&data[..period], ddof, &project_exact);

    let mut s1h_buf = [0.0f64; CHUNK];
    let mut s1l_buf = [0.0f64; CHUNK];
    let mut s2h_buf = [0.0f64; CHUNK];
    let mut s2l_buf = [0.0f64; CHUNK];
    let mut std_buf = [0.0f64; CHUNK];
    let mut start = period;
    while start < data.len() {
        let len = CHUNK.min(data.len() - start);
        let leave = &data[start - period..start - period + len];
        let enter = &data[start..start + len];
        if !state.chunk_in_band(leave, enter) {
            state = ChunkState::seed(&data[start - period..start]);
        }
        if state.chunk_in_band(leave, enter) {
            let (eps1, eps2) = advance_chunk(
                &mut state,
                leave,
                enter,
                &mut s1h_buf,
                &mut s1l_buf,
                &mut s2h_buf,
                &mut s2l_buf,
            );
            let anchor = state.anchor;
            let s1_exact = state.s1_err == 0.0;
            let out = &mut dst[start..start + len];
            let mut std_misses = 0u64;
            let mut mean_misses = 0u64;
            for k in 0..len {
                let (s1_h, s1_l) = two_sum(s1h_buf[k], s1l_buf[k]);
                let (s2_h, s2_l) = two_sum(s2h_buf[k], s2l_buf[k]);
                let Some(sd) = centered_m2_with_bound(n, s1_h, s1_l, eps1, s2_h, s2_l, eps2)
                    .and_then(|(m2_h, m2_l, e)| {
                        certify_dispersion_from_m2(
                            m2_h,
                            m2_l,
                            e,
                            d,
                            inv_d,
                            Dispersion::StandardDeviation,
                        )
                    })
                else {
                    std_misses |= 1u64 << k;
                    continue;
                };
                std_buf[k] = sd;
                if let Some(projected) = certify_mean_words(anchor, n, inv_n, s1_h, s1_l, eps1)
                    .and_then(|m| try_fast(m, sd))
                {
                    out[k] = projected;
                } else {
                    mean_misses |= 1u64 << k;
                }
            }
            if mean_misses != 0 {
                let mut unresolved = 0u32;
                let mut m = mean_misses;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let resolved = if s1_exact && s1l_buf[k] == 0.0 {
                        let s1_h = s1h_buf[k];
                        let q_hi = s1_h * inv_n;
                        let r1 = (-q_hi).mul_add(n, s1_h);
                        let (a_hi, a_lo) = two_sum(anchor, q_hi);
                        let (m_est, _) = two_sum(a_hi, a_lo + r1 * inv_n);
                        resolve_exact_mean(anchor, s1_h, n, m_est)
                            .and_then(|mean| try_fast(mean, std_buf[k]))
                    } else {
                        None
                    };
                    if let Some(projected) = resolved {
                        out[k] = projected;
                    } else {
                        unresolved += 1;
                        let row = start + k;
                        out[k] =
                            exact_window_mean_std(&data[row + 1 - period..=row], ddof, &project_exact);
                    }
                }
                if unresolved >= 2 {
                    state = ChunkState::seed(&data[start + len - period..start + len]);
                }
            }
            if std_misses != 0 {
                let miss_count = std_misses.count_ones();
                let mut m = std_misses;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let row = start + k;
                    out[k] =
                        exact_window_mean_std(&data[row + 1 - period..=row], ddof, &project_exact);
                }
                if miss_count >= 4 {
                    state = ChunkState::seed(&data[start + len - period..start + len]);
                }
            }
        } else {
            for k in 0..len {
                let row = start + k;
                dst[row] = exact_window_mean_std(&data[row + 1 - period..=row], ddof, &project_exact);
            }
            state.valid = false;
        }
        start += len;
    }
}
}

/// Chunked, 0.5-ULP-certified rolling `(mean, std)` projection for Bollinger-style
/// kernels on a contiguous `&[f64]` slice. Writes `dst[period - 1..data.len()]`.
pub fn rolling_mean_std_slice(
    data: &[f64],
    period: usize,
    ddof: usize,
    dst: &mut [f64],
    try_fast: impl Fn(f64, f64) -> Option<f64>,
    project_exact: impl Fn(f64, f64, bool, Option<&CertifiedMoments>) -> f64,
) {
    if period == 0 || period > data.len() || period <= ddof {
        return;
    }
    if period == 1 {
        for (row, &x) in data.iter().enumerate() {
            dst[row] = if x.is_finite() {
                let mean = if x == 0.0 { 0.0 } else { x };
                project_exact(mean, 0.0, true, None)
            } else {
                project_exact(x, f64::NAN, false, None)
            };
        }
        return;
    }
    run_mean_std_chunked(data, period, ddof, dst, try_fast, project_exact);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle(window: &[f64], ddof: usize, kind: Dispersion) -> f64 {
        exact_window_dispersion(window, ddof, kind)
    }

    #[test]
    fn chunked_dispersion_and_mean_std_match_fixed_variance_bit_for_bit() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64) * f64::from_bits((1023 - 53) << 52) - 0.5
        };
        let mut data = Vec::with_capacity(420);
        let mut base = 1000.0;
        for i in 0..420 {
            base += next() * 2.0;
            let v = match i {
                120..=145 => 1000.0,            // flat run
                160..=185 => if i % 2 == 0 { -0.0 } else { 0.0 }, // signed-zero flat run
                210 => f64::NAN,                // non-finite in chunk
                260 => 1e120,                   // out-of-band jump
                310..=360 => if i % 2 == 0 { 1000.0 } else { 1001.0 }, // exact 1/4 & 5/19 ties
                _ => base,
            };
            data.push(v);
        }
        for period in [1usize, 2, 20] {
            for ddof in [0usize, 1] {
                for kind in [
                    Dispersion::Variance,
                    Dispersion::StandardDeviation,
                    Dispersion::StandardError,
                ] {
                    let mut out = vec![f64::NAN; data.len()];
                    rolling_dispersion_slice(&data, period, ddof, kind, &mut out);
                    for row in 0..data.len() {
                        let want = if row + 1 < period || period <= ddof {
                            f64::NAN
                        } else {
                            oracle(&data[row + 1 - period..=row], ddof, kind)
                        };
                        if want.is_nan() {
                            assert!(out[row].is_nan(), "p={period} ddof={ddof} {kind:?} row={row}");
                        } else {
                            assert_eq!(
                                out[row].to_bits(),
                                want.to_bits(),
                                "p={period} ddof={ddof} {kind:?} row={row}"
                            );
                        }
                    }
                }
            }
            let mut out = vec![f64::NAN; data.len()];
            rolling_mean_std_slice(
                &data,
                period,
                0,
                &mut out,
                |m, sd| Some(m + 2.0 * sd),
                |m, sd, flat, _| if flat { m } else { m + 2.0 * sd },
            );
            for row in 0..data.len() {
                let want = if row + 1 < period {
                    f64::NAN
                } else {
                    exact_window_mean_std(&data[row + 1 - period..=row], 0, &|m, sd, flat, _| {
                        if flat { m } else { m + 2.0 * sd }
                    })
                };
                if want.is_nan() {
                    assert!(out[row].is_nan(), "mean_std p={period} row={row}");
                } else {
                    assert_eq!(out[row].to_bits(), want.to_bits(), "mean_std p={period} row={row}");
                }
            }
        }
    }
}
