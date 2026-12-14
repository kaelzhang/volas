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
    capacity: Option<StateShare<Capacity>>,
    bytes: u64,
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
            self.reservation.bytes += std::mem::take(&mut self.stage.extra.bytes);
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
    pub const fn untracked() -> Self { Self { capacity: None, bytes: 0 } }

    /// Bytes currently reserved by this handle.
    #[inline]
    pub fn bytes(&self) -> u128 { u128::from(self.bytes) }

    /// Take over the credit for a newly published state after settling the
    /// reservation. Its same-ledger credit must already be excluded from this
    /// reservation, while a credit from another ledger must already be covered.
    #[doc(hidden)]
    pub fn settle_state_credit<T>(&mut self, state: &mut StateShare<T>) {
        if let Some(capacity) = &self.capacity {
            self.bytes += state.settle_budget_credit(capacity);
        }
    }

    /// Whether this reservation is attached to `budget`'s shared ledger.
    #[inline]
    pub fn is_tracked_by(&self, budget: &MemoryBudget) -> bool {
        matches!((&self.capacity, &budget.state_capacity), (Some(a), Some(b)) if a.identity() == b.identity())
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
        let Some(capacity) = &mut self.capacity else { return false; };
        if !capacity.get_mut().is_some_and(|ledger| ledger.can_adopt_reservation(budget, self.bytes)) {
            return false;
        }
        budget.state_capacity = Some(capacity.clone());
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
        if bytes > budget.ceiling() {
            return Err(budget.over_limit(count, role, budget.committed().saturating_add(bytes)));
        }
        let capacity = budget.state_capacity(role)?;
        if bytes > 0 {
            capacity
                .get()
                .reserve_reservation(bytes as u64)
                .map_err(|used| budget.over_limit(count, role, u128::from(used).saturating_add(bytes)))?;
        }
        Ok(Self {
            capacity: Some(capacity),
            bytes: bytes as u64,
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
        let already_reserved = if same_budget { self.bytes() } else { 0 };
        let extra = Self::try_reserve(budget, count, peak_bytes.saturating_sub(already_reserved), role)?;
        Ok(ReservationStage {
            extra,
            peak_bytes,
            previous_bytes: self.bytes,
            previous_ledger: self.capacity.clone(),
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
        if self.bytes != stage.previous_bytes
            || self.capacity.as_ref().map(StateShare::identity)
                != stage.previous_ledger.as_ref().map(StateShare::identity)
        {
            return Err(crate::VolasError::Value("reservation changed before stage commit".into()));
        }
        Ok(ReservationCommit { reservation: self, stage, final_bytes })
    }

    /// Keep an admitted allocation charged to the enclosing plan on publication.
    pub(crate) fn commit_to_plan(mut self) {
        if let Some(capacity) = &self.capacity {
            capacity.get().reservation_to_plan(std::mem::take(&mut self.bytes));
        }
    }

    /// Release the staged charge after a failed mutation.
    #[doc(hidden)]
    pub fn rollback_stage(&mut self, stage: ReservationStage) {
        drop(stage);
    }

    /// Infallibly shrink this reservation to `new_bytes` if smaller than current.
    #[inline]
    pub fn shrink_to(&mut self, new_bytes: u128) {
        let old = u128::from(self.bytes);
        if new_bytes < old {
            if let Some(cap) = &self.capacity {
                cap.get().refund_reservation((old - new_bytes) as u64);
            }
            self.bytes = new_bytes as u64;
        }
    }

    /// Infallibly refund all reserved bytes and detach from the ledger.
    #[inline]
    pub fn release(&mut self) {
        if self.bytes > 0 {
            if let Some(cap) = &self.capacity {
                cap.get().refund_reservation(self.bytes);
            }
            self.bytes = 0;
        }
        self.capacity = None;
    }
}

impl Drop for MemoryReservation {
    #[inline]
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materialization::state::{share_bytes, StateWorkspace};
    use crate::VolasError;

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
        reservation.rollback_stage(stage);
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
        reservation.rollback_stage(stage);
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
