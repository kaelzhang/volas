//! RAII accounting for resident data and transactional growth.

use crate::Result;

use super::budget::CapSource;
use super::state::{Capacity, StateShare};
use super::MemoryBudget;

/// RAII byte reservation tying a live object's resident footprint to a
/// [`MemoryBudget`]'s shared ledger.
///
/// Growing checks `committed + delta <= limit` before committing; shrinking
/// infallibly refunds the released bytes; dropping refunds the entire
/// reserved amount automatically.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct MemoryReservation {
    debit: Option<ReservationDebit>,
}

#[derive(Debug)]
struct ReservationDebit {
    capacity: StateShare<Capacity>,
    bytes: u64,
}

impl Drop for ReservationDebit {
    fn drop(&mut self) {
        self.capacity.get().refund_reservation(self.bytes);
    }
}

/// Additional capacity admitted for one mutation. Dropping an abandoned stage
/// refunds its charge on the destination budget, including across ledgers.
#[doc(hidden)]
#[must_use]
pub struct ReservationStage {
    extra: MemoryReservation,
    peak_bytes: u128,
    previous_bytes: u64,
    previous_ledger: Option<StateShare<Capacity>>,
    same_budget: bool,
    cap_source: CapSource,
}

/// Settlement checked against an exclusively borrowed reservation.
#[doc(hidden)]
pub struct ReservationCommit<'a> {
    reservation: &'a mut MemoryReservation,
    stage: ReservationStage,
    final_bytes: u128,
}

impl ReservationCommit<'_> {
    /// Publish the settled credit after all fallible work has succeeded.
    pub fn publish(mut self) {
        if self.stage.same_budget {
            let extra = self.stage.extra.debit.as_mut().expect("stages hold a ledger debit");
            let current = self.reservation.debit.as_mut().expect("same-ledger reservation");
            current.bytes += std::mem::take(&mut extra.bytes);
        } else {
            std::mem::swap(self.reservation, &mut self.stage.extra);
        }
        self.reservation.shrink_to(self.final_bytes);
    }
}

impl ReservationStage {
    /// An operation-local ledger for buffer plans covered by this stage.
    /// The parent already holds the staged capacity, so charging those plans
    /// directly to the parent would count the same allocation twice.
    #[doc(hidden)]
    pub fn mutation_budget(&self, budget: &MemoryBudget, resident: u128) -> MemoryBudget {
        debug_assert!(self.extra.is_tracked_by(budget));
        MemoryBudget::from_derived(budget.limit(), self.peak_bytes.saturating_sub(resident), budget.cap_source())
    }
}

impl MemoryReservation {
    /// Empty untracked reservation (zero heap allocation, zero budget charges).
    #[inline]
    pub const fn untracked() -> Self { Self { debit: None } }

    /// Bytes currently reserved by this handle.
    #[inline]
    pub fn bytes(&self) -> u128 {
        self.debit.as_ref().map_or(0, |debit| u128::from(debit.bytes))
    }

    fn ledger(&self) -> Option<&StateShare<Capacity>> {
        self.debit.as_ref().map(|debit| &debit.capacity)
    }

    /// Take over the credit for a newly published state after settling the
    /// reservation. Its same-ledger credit must already be excluded from this
    /// reservation, while a credit from another ledger must already be covered.
    #[doc(hidden)]
    pub fn settle_state_credit<T>(&mut self, state: &mut StateShare<T>) {
        if let Some(debit) = &mut self.debit {
            debit.bytes += state.settle_budget_credit(&debit.capacity);
        }
    }

    /// Whether this reservation is attached to `budget`'s shared ledger.
    #[inline]
    pub fn is_tracked_by(&self, budget: &MemoryBudget) -> bool {
        matches!((self.ledger(), &budget.state_capacity), (Some(a), Some(b)) if a.identity() == b.identity())
    }

    /// Funded bytes available to an operation on this same ledger.
    #[inline]
    pub fn covered_bytes(&self, budget: &MemoryBudget) -> u128 {
        if self.is_tracked_by(budget) { self.bytes() } else { 0 }
    }

    /// Use the sole holder's existing ledger for a fresh equivalent budget.
    /// A ledger shared with another holder or a surviving budget stays put.
    #[doc(hidden)]
    pub fn adopt_sole_ledger(&mut self, budget: &mut MemoryBudget) -> bool {
        if budget.state_capacity.is_some() || budget.cold_state.is_some()
            || budget.inline_plan_committed != 0
        {
            return false;
        }
        let Some(debit) = &mut self.debit else { return false; };
        let bytes = debit.bytes;
        if !debit.capacity.get_mut().is_some_and(|ledger| ledger.can_adopt_reservation(budget, bytes)) {
            return false;
        }
        budget.state_capacity = Some(debit.capacity.clone());
        true
    }

    /// Undo adoption of this ledger by an otherwise fresh caller after an
    /// operation declines or rolls back. The holder keeps its reservation.
    #[doc(hidden)]
    pub fn detach_adopted_ledger(&self, budget: &mut MemoryBudget) {
        debug_assert!(self.is_tracked_by(budget));
        budget.state_capacity = None;
    }

    /// Reserve `bytes` on `budget`'s shared ledger, returning an RAII handle
    /// that refunds those bytes on drop.
    pub fn try_reserve(
        budget: &mut MemoryBudget,
        count: usize,
        bytes: u128,
        role: &'static str,
    ) -> Result<Self> {
        budget.check_transient(count, bytes, role)?;
        let capacity = budget.state_capacity(role)?;
        if bytes > 0 {
            capacity
                .get()
                .reserve_reservation(bytes as u64)
                .map_err(|used| budget.over_limit(count, role, u128::from(used).saturating_add(bytes)))?;
        }
        Ok(Self {
            debit: Some(ReservationDebit { capacity, bytes: bytes as u64 }),
        })
    }

    /// Resize this reservation to `new_bytes` on `budget`.
    ///
    /// - If already attached to `budget`: growing checks `committed + delta <= limit`
    ///   atomically; shrinking refunds the excess infallibly.
    /// - If untracked or attached to a different budget: reserves `new_bytes` on
    ///   `budget` first; on error leaves `self` unchanged; on success releases the
    ///   previous reservation automatically.
    pub fn try_resize(
        &mut self,
        budget: &mut MemoryBudget,
        count: usize,
        new_bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        let stage = self.stage_growth(budget, count, new_bytes, role)?;
        self.commit_stage(stage, new_bytes, count, role)
    }

    /// Admit `peak_bytes` (old and new buffers coexisting) before mutation.
    /// The token holds only the additional charge, leaving this reservation
    /// attached to its original ledger until commit.
    #[doc(hidden)]
    pub fn stage_growth(
        &mut self,
        budget: &mut MemoryBudget,
        count: usize,
        peak_bytes: u128,
        role: &'static str,
    ) -> Result<ReservationStage> {
        let same_budget = self.is_tracked_by(budget);
        let already_reserved = self.covered_bytes(budget);
        let extra = Self::try_reserve(budget, count, peak_bytes.saturating_sub(already_reserved), role)?;
        Ok(ReservationStage {
            extra,
            peak_bytes,
            previous_bytes: self.bytes() as u64,
            previous_ledger: self.ledger().cloned(),
            same_budget,
            cap_source: budget.cap_source(),
        })
    }

    /// Attach the staged reservation and release capacity beyond `final_bytes`.
    #[doc(hidden)]
    pub fn commit_stage(
        &mut self,
        stage: ReservationStage,
        final_bytes: u128,
        count: usize,
        role: &'static str,
    ) -> Result<()> {
        self.preflight_stage(stage, final_bytes, count, role)?.publish();
        Ok(())
    }

    /// Check the settlement before invoking a caller's publication boundary.
    #[doc(hidden)]
    pub fn preflight_stage(
        &mut self,
        stage: ReservationStage,
        final_bytes: u128,
        count: usize,
        role: &'static str,
    ) -> Result<ReservationCommit<'_>> {
        if final_bytes > stage.peak_bytes {
            return Err(stage.cap_source.workspace_exhausted(count, role));
        }
        if self.bytes() != u128::from(stage.previous_bytes)
            || self.ledger().map(StateShare::identity)
                != stage.previous_ledger.as_ref().map(StateShare::identity)
        {
            return Err(crate::VolasError::Value("reservation changed before stage commit".into()));
        }
        Ok(ReservationCommit { reservation: self, stage, final_bytes })
    }

    pub(crate) fn active_plan_bytes(budget: &MemoryBudget) -> u128 {
        budget.state_capacity.as_ref().map_or(budget.inline_plan_committed, |capacity| {
            u128::from(capacity.get().plan_committed())
        })
    }

    /// Keep already-admitted temporary storage charged after its plan scope
    /// ends. Total resident bytes stay charged throughout the transfer.
    #[doc(hidden)]
    pub fn hold_plan_bytes(
        budget: &mut MemoryBudget, bytes: u128, role: &'static str,
    ) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self::default());
        }
        let capacity = budget.state_capacity(role)?;
        let bytes = u64::try_from(bytes).map_err(|_| super::capacity_overflow(role))?;
        if bytes > capacity.get().plan_committed() {
            return Err(super::state::state_protocol_error(role, "temporary plan charge is unavailable"));
        }
        capacity.get().plan_to_reservation(bytes);
        Ok(Self { debit: Some(ReservationDebit { capacity, bytes }) })
    }

    /// Keep an admitted allocation charged to the enclosing plan on publication.
    pub(crate) fn commit_to_plan(mut self) {
        if let Some(debit) = &mut self.debit {
            debit.capacity.get().reservation_to_plan(std::mem::take(&mut debit.bytes));
        }
    }

    /// Infallibly shrink this reservation to `new_bytes` if smaller than current.
    #[inline]
    pub fn shrink_to(&mut self, new_bytes: u128) {
        if let Some(debit) = &mut self.debit {
            let old = u128::from(debit.bytes);
            if new_bytes < old {
                debit.capacity.get().refund_reservation((old - new_bytes) as u64);
                debit.bytes = new_bytes as u64;
            }
        }
    }

    /// Infallibly refund all reserved bytes and detach from the ledger.
    #[inline]
    pub fn release(&mut self) {
        self.debit = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materialization::state::{share_bytes, StateWorkspace};
    use crate::VolasError;

    #[test]
    fn covered_credit_requires_a_debit_on_the_callers_ledger() {
        let mut first = MemoryBudget::with_cap(Some(128));
        let mut other = MemoryBudget::with_cap(Some(128));
        let empty = MemoryReservation::default();
        let zero = MemoryReservation::try_reserve(&mut first, 1, 0, "empty frame").unwrap();
        let funded = MemoryReservation::try_reserve(&mut first, 1, 24, "frame").unwrap();
        let foreign = MemoryReservation::try_reserve(&mut other, 1, 24, "frame").unwrap();
        assert_eq!(first.committed(), 24);
        assert_eq!(other.committed(), 24);
        assert!(!empty.is_tracked_by(&first));
        assert!(zero.is_tracked_by(&first));
        assert_eq!(empty.covered_bytes(&first), 0);
        assert_eq!(zero.covered_bytes(&first), 0);
        assert_eq!(funded.covered_bytes(&first), 24);
        assert_eq!(foreign.covered_bytes(&first), 0);
        drop(funded);
        assert_eq!(first.committed(), 0);
        assert_eq!(other.committed(), 24);
    }

    #[test]
    fn memory_reservation_grows_shrinks_rebinds_and_refunds_on_drop() {
        let mut budget = MemoryBudget::with_cap(Some(1024));
        let mut r1 = MemoryReservation::try_reserve(&mut budget, 1, 200, "live").unwrap();
        assert_eq!(r1.bytes(), 200);
        assert_eq!(budget.committed(), 200);

        // Grow and shrink on the same budget.
        r1.try_resize(&mut budget, 1, 350, "live").unwrap();
        assert_eq!(budget.committed(), 350);
        r1.try_resize(&mut budget, 1, 120, "live").unwrap();
        assert_eq!(budget.committed(), 120);
        r1.shrink_to(100);
        assert_eq!(budget.committed(), 100);

        // Second live object shares the same budget independently.
        let r2 = MemoryReservation::try_reserve(&mut budget, 1, 300, "live2").unwrap();
        assert_eq!(budget.committed(), 400);

        // Over-limit grow fails atomically and leaves both reservations intact.
        let err = r1.try_resize(&mut budget, 1, 800, "live").unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(r1.bytes(), 100);
        assert_eq!(budget.committed(), 400);

        // Coexistence with RAII StateShare.
        let share_cost = share_bytes::<u64>() as u128;
        let held = {
            let mut ws = StateWorkspace::admit("state", 0, share_cost, &mut budget).unwrap();
            ws.claim(1, share_cost).unwrap().share(99u64).unwrap()
        };
        assert_eq!(budget.state_committed(), share_cost);
        assert_eq!(budget.committed(), 400 + share_cost);
        drop(held);
        assert_eq!(budget.state_committed(), 0);
        assert_eq!(budget.committed(), 400);

        // Rebinding to another budget reserves on target first and refunds source.
        let mut other = MemoryBudget::with_cap(Some(256));
        assert!(matches!(r1.try_resize(&mut other, 1, 300, "live"), Err(VolasError::Memory(_))));
        assert_eq!(budget.committed(), 400);
        assert_eq!(other.committed(), 0);
        r1.try_resize(&mut other, 1, 150, "live").unwrap();
        assert_eq!(budget.committed(), 300);
        assert_eq!(other.committed(), 150);

        drop(r1);
        drop(r2);
        assert_eq!(budget.committed(), 0);
        assert_eq!(other.committed(), 0);
    }

    #[test]
    fn staged_reservation_refunds_failed_abandoned_and_oversized_mutations() {
        let mut budget = MemoryBudget::with_cap(Some(100));
        let mut reservation = MemoryReservation::try_reserve(&mut budget, 1, 40, "data").unwrap();
        assert!(reservation.stage_growth(&mut budget, 1, 101, "data").is_err());
        assert_eq!(budget.committed(), 40);
        assert_eq!(reservation.bytes(), 40);

        let stage = reservation.stage_growth(&mut budget, 1, 80, "data").unwrap();
        assert_eq!(budget.committed(), 80);
        assert_eq!(reservation.bytes(), 40);
        drop(stage);
        assert_eq!(budget.committed(), 40);

        let stage = reservation.stage_growth(&mut budget, 1, 80, "data").unwrap();
        assert!(reservation.commit_stage(stage, 81, 1, "data").is_err());
        assert_eq!(budget.committed(), 40);
        assert_eq!(reservation.bytes(), 40);

        let stage = reservation.stage_growth(&mut budget, 1, 80, "data").unwrap();
        drop(stage);
        assert_eq!(budget.committed(), 40);
        assert_eq!(reservation.bytes(), 40);
    }

    #[test]
    fn cross_budget_stage_keeps_old_charge_until_commit() {
        let mut first = MemoryBudget::with_cap(Some(100));
        let mut second = MemoryBudget::with_cap(Some(100));
        let mut reservation = MemoryReservation::try_reserve(&mut first, 1, 40, "data").unwrap();
        let stage = reservation.stage_growth(&mut second, 1, 80, "data").unwrap();
        assert_eq!((first.committed(), second.committed()), (40, 80));
        drop(stage);
        assert_eq!((first.committed(), second.committed()), (40, 0));

        let stage = reservation.stage_growth(&mut second, 1, 80, "data").unwrap();
        reservation.commit_stage(stage, 65, 1, "data").unwrap();
        assert_eq!((first.committed(), second.committed()), (0, 65));
        assert_eq!(reservation.bytes(), 65);
        drop(reservation);
        assert_eq!(second.committed(), 0);
    }

    #[test]
    fn zero_growth_stage_succeeds_at_the_cap() {
        let mut budget = MemoryBudget::with_cap(Some(64));
        let mut reservation = MemoryReservation::try_reserve(&mut budget, 1, 64, "data").unwrap();
        let stage = reservation.stage_growth(&mut budget, 1, 64, "data").unwrap();
        let mutation = stage.mutation_budget(&budget, 64);
        assert_eq!(mutation.committed(), 0);
        assert_eq!(mutation.remaining(), 0);
        reservation.commit_stage(stage, 64, 1, "data").unwrap();
        assert_eq!(budget.committed(), 64);
    }

}
