//! Admission folded into a pointwise arithmetic pass, with no preliminary scan.
use super::any_of;

/// Exact finite-input classification, packed into four SIMD lanes per register.
/// The signless upper word of every NaN or infinity is at least infinity's word;
/// every finite value's word is smaller, including subnormals and signed zero.
#[derive(Clone, Copy, Default)]
pub(crate) struct Finiteness {
    largest: u32,
}

impl Finiteness {
    #[inline(always)]
    pub(crate) fn record(&mut self, value: f64) {
        let word = ((value.to_bits() >> 32) as u32) & 0x7fff_ffff;
        self.largest = self.largest.max(word);
    }

    #[inline(always)]
    pub(crate) fn all_finite(&self) -> bool {
        self.largest < (f64::INFINITY.to_bits() >> 32) as u32
    }
}

/// Compute terms in IEEE order with workspace admission. An unknown input's finite check
/// is an OR reduction alongside the value writes, so it needs neither an extra pass nor
/// per-row result masks. Only a pass with a non-finite witness checks its terms afterwards.
#[inline(always)]
pub(crate) fn map_terms_in<const K: usize>(
    len: usize,
    warmup: usize,
    complete: bool,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    reads: impl Fn(usize) -> [f64; K],
    value: impl Fn(usize, [f64; K]) -> f64,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    let mut out = workspace.vec(len)?;
    if warmup >= len {
        for _ in 0..len {
            out.try_push(f64::NAN, workspace)?;
        }
        return Ok(out);
    }
    for _ in 0..warmup {
        out.try_push(f64::NAN, workspace)?;
    }
    let mut missing = false;
    if complete {
        for i in warmup..len {
            out.try_push(value(i, reads(i)), workspace)?;
        }
    } else {
        for i in warmup..len {
            let inputs = reads(i);
            let witness = inputs.into_iter().reduce(|a, b| a + b).unwrap_or(0.0);
            missing |= !witness.is_finite();
            out.try_push(value(i, inputs), workspace)?;
        }
    }
    if missing {
        repair_terms(out.as_mut_slice(), warmup, reads);
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn repair_terms<const K: usize>(
    out: &mut [f64],
    start: usize,
    reads: impl Fn(usize) -> [f64; K],
) {
    repair_slots(out.len(), start, reads, |i, value| out[i] = value);
}

/// Repair written slots before an output buffer publishes or checks its values.
#[cold]
#[inline(never)]
pub(crate) fn repair_slots<const K: usize>(
    len: usize,
    start: usize,
    reads: impl Fn(usize) -> [f64; K],
    mut write: impl FnMut(usize, f64),
) {
    for i in start..len {
        if any_of(&reads(i)) {
            write(i, f64::NAN);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Finiteness;

    #[test]
    fn packed_finiteness_tracks_the_ieee_exponent() {
        for sign in [0, 1_u64 << 63] {
            for exponent in 0..=0x7ff_u64 {
                for mantissa in [0, 1, (1_u64 << 52) - 1] {
                    let value = f64::from_bits(sign | (exponent << 52) | mantissa);
                    let mut fact = Finiteness::default();
                    assert!(fact.all_finite());
                    fact.record(value);
                    assert_eq!(!fact.all_finite(), !value.is_finite());
                    fact.record(1.0);
                    assert_eq!(!fact.all_finite(), !value.is_finite());
                }
            }
        }
    }
}
