use std::cmp::Ordering;

use crate::wide::Wide;
use crate::{SpillBudget, SpillExhausted};

use super::super::Dyadic;
use super::{bits, cmp, cmp_shifted, copy, div_rem, exact_div, mul, shl, storage, Buffer, LimbRatio};

/// Sorted multiset of odd denominator factors shared by rolling rational totals.
#[derive(Debug, Default)]
pub(crate) struct FactorTable {
    entries: Vec<(Vec<u64>, usize)>,
    key_bytes: u128,
}

pub(crate) struct FactorPlan<'b> {
    old_index: Option<usize>,
    drop_factor: bool,
    add_needed: bool,
    add_factor: bool,
    staged_key: Option<Buffer<'b, u64>>,
    staged_entries: Option<Buffer<'b, (Vec<u64>, usize)>>,
}

impl FactorPlan<'_> {
    pub(crate) fn drop_factor(&self) -> bool {
        self.drop_factor
    }

    pub(crate) fn add_factor(&self) -> bool {
        self.add_factor
    }
}

impl FactorTable {
    pub(crate) fn bytes(&self) -> u128 {
        self.key_bytes + storage::<(Vec<u64>, usize)>(self.entries.capacity())
    }

    fn lookup(&self, words: &[u64]) -> Result<usize, usize> {
        self.entries.binary_search_by(|(k, _)| cmp(k, words))
    }

    pub(crate) fn plan_replace<'b>(
        &self,
        budget: &'b SpillBudget,
        remove: Option<&[u64]>,
        add: Option<&[u64]>,
    ) -> Result<FactorPlan<'b>, SpillExhausted> {
        let same = remove == add;
        let old_index = remove.filter(|_| !same).and_then(|w| self.lookup(w).ok());
        let drop_factor = old_index.is_some_and(|idx| self.entries[idx].1 == 1);
        let add_words = add.filter(|_| !same);
        let add_needed = add_words.is_some();
        let add_factor = add_words.is_some_and(|w| self.lookup(w).is_err());
        let staged_key = if add_factor {
            Some(copy(budget, add_words.unwrap())?)
        } else {
            None
        };
        let staged_entries = if add_factor && !drop_factor && self.entries.len() == self.entries.capacity() {
            let next_cap = self.entries.capacity().checked_mul(2).ok_or(SpillExhausted)?.max(4);
            Some(Buffer::<(Vec<u64>, usize)>::new(budget, next_cap)?)
        } else {
            None
        };
        Ok(FactorPlan { old_index, drop_factor, add_needed, add_factor, staged_key, staged_entries })
    }

    pub(crate) fn commit(
        &mut self,
        plan: FactorPlan<'_>,
        add_words: Option<&[u64]>,
        keep_charged: bool,
    ) -> (u128, u128) {
        let mut added = 0u128;
        let mut released = 0u128;
        if let Some(mut table) = plan.staged_entries {
            let old_cap = self.entries.capacity();
            for entry in self.entries.drain(..) {
                table.push(entry);
            }
            let (vec, bytes) = take_buffer(table, keep_charged);
            self.entries = vec;
            released += storage::<(Vec<u64>, usize)>(old_cap);
            added += bytes;
        }
        if let Some(idx) = plan.old_index {
            if plan.drop_factor {
                let (old_key, _) = self.entries.remove(idx);
                let key_bytes = storage::<u64>(old_key.capacity());
                self.key_bytes -= key_bytes;
                released += key_bytes;
                drop(old_key);
            } else {
                self.entries[idx].1 -= 1;
            }
        }
        if plan.add_needed {
            let words = add_words.expect("planned factor words");
            match self.lookup(words) {
                Ok(idx) => self.entries[idx].1 += 1,
                Err(idx) => {
                    let (key_vec, key_bytes) = take_buffer(plan.staged_key.expect("staged factor key"), keep_charged);
                    self.key_bytes += storage::<u64>(key_vec.capacity());
                    added += key_bytes;
                    self.entries.insert(idx, (key_vec, 1));
                }
            }
        }
        (added, released)
    }
}

fn take_buffer<T>(buf: Buffer<'_, T>, keep_charged: bool) -> (Vec<T>, u128) {
    if keep_charged {
        buf.into_vec_charged()
    } else {
        (buf.into_vec(), 0)
    }
}

/// Exact removable totals with one shared denominator, backed by `SpillBudget`-controlled limbs.
#[derive(Debug)]
pub(crate) struct RollingLimbRationals<'a, const K: usize> {
    budget: &'a SpillBudget,
    charged: u128,
    numerators: [(Vec<u64>, bool, i64); K],
    denominator: Vec<u64>,
    factors: FactorTable,
}

impl<const K: usize> Drop for RollingLimbRationals<'_, K> {
    fn drop(&mut self) {
        self.numerators = std::array::from_fn(|_| (Vec::new(), false, 0));
        self.denominator = Vec::new();
        self.factors = FactorTable::default();
        self.budget.release(self.charged);
    }
}

impl<'a, const K: usize> RollingLimbRationals<'a, K> {
    pub(crate) fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            charged: 0,
            numerators: std::array::from_fn(|_| (Vec::new(), false, 0)),
            denominator: Vec::new(),
            factors: FactorTable::default(),
        }
    }

    pub(crate) fn try_clone(&self) -> Result<Self, SpillExhausted> {
        let mut cloned = Self::with_budget(self.budget);
        let (denominator, bytes) = copy(self.budget, &self.denominator)?.into_vec_charged();
        cloned.denominator = denominator;
        cloned.charged += bytes;
        for (target, (words, negative, exponent)) in cloned.numerators.iter_mut().zip(&self.numerators) {
            let (words, bytes) = copy(self.budget, words)?.into_vec_charged();
            *target = (words, *negative, *exponent);
            cloned.charged += bytes;
        }
        let mut entries = Buffer::new(self.budget, self.factors.entries.len())?;
        for (key, count) in &self.factors.entries {
            let (key, bytes) = copy(self.budget, key)?.into_vec_charged();
            cloned.charged += bytes;
            cloned.factors.key_bytes += bytes;
            entries.push((key, *count));
        }
        let (entries, bytes) = entries.into_vec_charged();
        cloned.factors.entries = entries;
        cloned.charged += bytes;
        debug_assert_eq!(cloned.charged, cloned.resident_bytes());
        Ok(cloned)
    }

    fn resident_bytes(&self) -> u128 {
        let num_cap: usize = self.numerators.iter().map(|(w, _, _)| w.capacity()).sum();
        storage::<u64>(self.denominator.capacity() + num_cap) + self.factors.bytes()
    }

    fn denominator(&self) -> &[u64] {
        if self.denominator.is_empty() {
            &[1]
        } else {
            &self.denominator
        }
    }

    pub(crate) fn try_add(
        &mut self,
        term: &LimbRatio<'_>,
        weights: [i64; K],
    ) -> Result<(), SpillExhausted> {
        if term.is_zero() {
            return Ok(());
        }
        let budget = self.budget;
        let den = term.denominator();
        let plan = self.factors.plan_replace(budget, None, Some(den))?;

        // Stage all fallible allocations before mutating any field of `self`.
        let staged_den = if plan.add_factor() {
            Some(mul(budget, self.denominator(), den)?)
        } else {
            None
        };
        let target_den: &[u64] = staged_den.as_deref().unwrap_or_else(|| self.denominator());
        let scaled = term.scaled_to(target_den, budget)?;
        let mut staged_nums: [Option<Dyadic<'_>>; K] = std::array::from_fn(|_| None);
        for (c, ((words, neg, exp), weight)) in self.numerators.iter().zip(weights).enumerate() {
            let mut cur = Dyadic::from_parts(budget, words, *neg, *exp)?;
            if plan.add_factor() {
                cur = cur.mul_mag(den, budget)?;
            }
            let delta = scaled.mul(&Dyadic::from_i64(budget, weight)?, budget)?;
            staged_nums[c] = Some(cur.add(&delta, budget)?);
        }

        // Infallible commit.
        let mut released = 0u128;
        let mut added = 0u128;
        if let Some(new_den) = staged_den {
            let old_cap = self.denominator.capacity();
            let (vec, bytes) = new_den.into_vec_charged();
            self.denominator = vec;
            released += storage::<u64>(old_cap);
            added += bytes;
        }
        for (dst, src) in self.numerators.iter_mut().zip(staged_nums) {
            let next = src.unwrap();
            let old_cap = dst.0.capacity();
            let (vec, bytes) = next.magnitude.into_vec_charged();
            *dst = (vec, next.negative, next.exponent);
            released += storage::<u64>(old_cap);
            added += bytes;
        }
        let (f_add, f_rel) = self.factors.commit(plan, Some(den), true);
        added += f_add;
        released += f_rel;
        self.charged = self.charged + added - released;
        budget.release(released);
        debug_assert_eq!(self.charged, self.resident_bytes());
        Ok(())
    }

    pub(crate) fn try_remove(
        &mut self,
        term: &LimbRatio<'_>,
        weights: [i64; K],
    ) -> Result<(), SpillExhausted> {
        if term.is_zero() {
            return Ok(());
        }
        let budget = self.budget;
        let den = term.denominator();
        let plan = self.factors.plan_replace(budget, Some(den), None)?;

        // Stage all fallible allocations before mutating any field of `self`.
        let scaled = term.scaled_to(self.denominator(), budget)?;
        let staged_den = if plan.drop_factor() {
            Some(exact_div(budget, self.denominator(), den)?)
        } else {
            None
        };
        let mut staged_nums: [Option<Dyadic<'_>>; K] = std::array::from_fn(|_| None);
        for (c, ((words, neg, exp), weight)) in self.numerators.iter().zip(weights).enumerate() {
            let cur = Dyadic::from_parts(budget, words, *neg, *exp)?;
            let delta = scaled.mul(&Dyadic::from_i64(budget, -weight)?, budget)?;
            let mut next = cur.add(&delta, budget)?;
            if plan.drop_factor() {
                next = next.div_mag(den, budget)?;
            }
            staged_nums[c] = Some(next);
        }

        // Infallible commit.
        let mut released = 0u128;
        let mut added = 0u128;
        if let Some(new_den) = staged_den {
            let old_cap = self.denominator.capacity();
            let (vec, bytes) = new_den.into_vec_charged();
            self.denominator = vec;
            released += storage::<u64>(old_cap);
            added += bytes;
        }
        for (dst, src) in self.numerators.iter_mut().zip(staged_nums) {
            let next = src.unwrap();
            let old_cap = dst.0.capacity();
            let (vec, bytes) = next.magnitude.into_vec_charged();
            *dst = (vec, next.negative, next.exponent);
            released += storage::<u64>(old_cap);
            added += bytes;
        }
        let (f_add, f_rel) = self.factors.commit(plan, None, true);
        added += f_add;
        released += f_rel;
        self.charged = self.charged + added - released;
        budget.release(released);
        debug_assert_eq!(self.charged, self.resident_bytes());
        Ok(())
    }

    pub(crate) fn try_value<'b>(
        &self,
        channel: usize,
        budget: &'b SpillBudget,
    ) -> Result<LimbRatio<'b>, SpillExhausted> {
        let (words, negative, exponent) = &self.numerators[channel];
        Ok(LimbRatio {
            numerator: Dyadic::from_parts(budget, words, *negative, *exponent)?,
            denominator: copy(budget, self.denominator())?,
        })
    }
}

/// Fill `out` (`gap - 1` interior slots between `a` and `b`, where
/// `gap = out.len() + 1`) with the exact linear interpolation
/// `((gap - t) * a + t * b) / gap` rounded once to IEEE-754 `f64`
/// (round-to-nearest-even), bounded by `budget`. Non-finite endpoints
/// follow pandas/IEEE endpoint blending (`a + b`).
pub fn interpolate_linear_gap(
    a: f64,
    b: f64,
    out: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    if out.is_empty() {
        return Ok(());
    }
    if !a.is_finite() || !b.is_finite() {
        out.fill(a + b);
        return Ok(());
    }
    if a == b {
        out.fill(a + 0.0);
        return Ok(());
    }
    let gap = (out.len() + 1) as u64;
    let tz = gap.trailing_zeros();
    let odd_gap = [gap >> tz];
    let da = Dyadic::wide(budget, Wide::of(a))?;
    let db = Dyadic::wide(budget, Wide::of(b))?;
    let gap_dyadic = Dyadic::from_u64(budget, gap)?;
    let mut num = da.mul(&gap_dyadic, budget)?;
    let neg_da = da.copy(budget)?.negate();
    let delta = db.add(&neg_da, budget)?;
    for slot in out.iter_mut() {
        num = num.add(&delta, budget)?;
        *slot = round_limbs(
            &num.magnitude,
            &odd_gap,
            num.exponent - i64::from(tz),
            num.negative,
            budget,
        )?;
    }
    Ok(())
}

pub(super) fn round_limbs(
    num: &[u64],
    den: &[u64],
    exp: i64,
    negative: bool,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let sign = u64::from(negative) << 63;
    if num.is_empty() {
        return Ok(f64::from_bits(sign));
    }
    let diff = bits(num) as i64 - bits(den) as i64;
    let lower = if diff >= 0 {
        cmp_shifted(num, den, diff as usize) == Ordering::Less
    } else {
        cmp_shifted(den, num, (-diff) as usize) == Ordering::Greater
    };
    let mut exponent = exp + diff - i64::from(lower);
    if exponent > 1023 {
        return Ok(f64::from_bits(sign | f64::INFINITY.to_bits()));
    }
    if exponent < -1075 {
        return Ok(f64::from_bits(sign));
    }
    let shift = exp - (exponent - 52).max(-1074);
    let scaled_num = shl(budget, num, shift.max(0) as usize)?;
    let scaled_den = shl(budget, den, (-shift).max(0) as usize)?;
    let (quotient, remainder) = div_rem(budget, &scaled_num, &scaled_den)?;
    let mut q = quotient.first().copied().unwrap_or(0);
    debug_assert!(quotient.len() <= 1);
    match cmp_shifted(&scaled_den, &remainder, 1) {
        Ordering::Less => q += 1,
        Ordering::Equal => q += q & 1,
        Ordering::Greater => {}
    }
    if exponent < -1022 {
        return Ok(f64::from_bits(sign | q));
    }
    if q == (1u64 << 53) {
        q >>= 1;
        exponent += 1;
    }
    if exponent > 1023 {
        return Ok(f64::from_bits(sign | f64::INFINITY.to_bits()));
    }
    Ok(f64::from_bits(
        sign | ((exponent + 1023) as u64) << 52 | (q & ((1u64 << 52) - 1)),
    ))
}
