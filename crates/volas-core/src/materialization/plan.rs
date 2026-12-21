//! Composable peak/retained allocation plans (`AllocPlan`), pre-funded
//! execution capabilities (`FundedPlan`), and scoped scratch reclamation
//! (`ScratchGuard`) (`M17`, `V-05`, `V-06`).

use std::fmt;
use std::ops::{Deref, DerefMut};

use crate::Result;

use super::alloc::{AllocSink, ReservedCredit};
use super::budget::BudgetScope;
use super::layout::AllocLayout;
use super::ownership::{Debit, MemoryReservation};
use super::state::state_protocol_error;
use super::capacity_overflow;

/// Token binding an exact [`AllocLayout`] recorded in an [`AllocPlan`] to a
/// [`FundedPlan::alloc`] or [`FundedPlan::alloc_scratch`] call.
pub struct LayoutToken<L: AllocLayout> {
    layout: L,
    bytes: u128,
    scratch: bool,
}

impl<L: AllocLayout + Clone> Clone for LayoutToken<L> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            bytes: self.bytes,
            scratch: self.scratch,
        }
    }
}

impl<L: AllocLayout + Copy> Copy for LayoutToken<L> {}

impl<L: AllocLayout + fmt::Debug> fmt::Debug for LayoutToken<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LayoutToken")
            .field("layout", &self.layout)
            .field("bytes", &self.bytes)
            .field("scratch", &self.scratch)
            .finish()
    }
}

/// Composable peak-and-retained allocation plan (`M17`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocPlan {
    retained_bytes: u128,
    peak_bytes: u128,
    live_scratch: u128,
}

impl AllocPlan {
    /// Empty zero-byte plan (e.g. `M14` zero-copy routes).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            retained_bytes: 0,
            peak_bytes: 0,
            live_scratch: 0,
        }
    }

    /// Record a persistent output allocation and return its bound [`LayoutToken`].
    pub fn output<L: AllocLayout>(&mut self, layout: L) -> Result<LayoutToken<L>> {
        let bytes = layout.exact_bytes()?;
        self.retained_bytes = self
            .retained_bytes
            .checked_add(bytes)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        let live = self
            .retained_bytes
            .checked_add(self.live_scratch)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        self.peak_bytes = self.peak_bytes.max(live);
        Ok(LayoutToken {
            layout,
            bytes,
            scratch: false,
        })
    }

    /// Record a transient scratch allocation and return its bound [`LayoutToken`].
    pub fn scratch<L: AllocLayout>(&mut self, layout: L) -> Result<LayoutToken<L>> {
        let bytes = layout.exact_bytes()?;
        self.live_scratch = self
            .live_scratch
            .checked_add(bytes)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        let live = self
            .retained_bytes
            .checked_add(self.live_scratch)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        self.peak_bytes = self.peak_bytes.max(live);
        Ok(LayoutToken {
            layout,
            bytes,
            scratch: true,
        })
    }

    /// Mark a previously recorded scratch allocation as released before subsequent
    /// allocations in the same plan.
    #[inline]
    pub fn release_scratch<L: AllocLayout>(&mut self, token: &LayoutToken<L>) {
        debug_assert!(token.scratch, "release_scratch called on a non-scratch token");
        if token.scratch {
            self.live_scratch = self.live_scratch.saturating_sub(token.bytes);
        }
    }

    /// Compose a sub-operation plan into `self`, preserving exact combined peak
    /// and retained byte totals.
    pub fn include(&mut self, child: &AllocPlan) -> Result<()> {
        let current_live = self
            .retained_bytes
            .checked_add(self.live_scratch)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        let child_peak = current_live
            .checked_add(child.peak_bytes)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        self.retained_bytes = self
            .retained_bytes
            .checked_add(child.retained_bytes)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        self.live_scratch = self
            .live_scratch
            .checked_add(child.live_scratch)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        let post_live = self
            .retained_bytes
            .checked_add(self.live_scratch)
            .ok_or_else(|| capacity_overflow("allocation plan"))?;
        self.peak_bytes = self.peak_bytes.max(child_peak).max(post_live);
        Ok(())
    }

    /// Peak simultaneous bytes required to execute this plan.
    #[inline]
    pub const fn peak_bytes(&self) -> u128 {
        self.peak_bytes
    }

    /// Net persistent bytes retained after this plan completes and scratch drops.
    #[inline]
    pub const fn retained_bytes(&self) -> u128 {
        self.retained_bytes
    }

    /// Atomically fund `self.peak_bytes()` on `scope`'s ledger, returning a live
    /// [`FundedPlan`] capability. Unused and scratch bytes are refunded on drop.
    pub fn fund<'s, 'b>(
        &self,
        scope: &'s mut BudgetScope<'b>,
        role: &'static str,
        count: usize,
    ) -> Result<FundedPlan<'s, 'b>> {
        self.fund_with_holds(scope, role, count, std::iter::empty())
    }

    /// Atomically transfer the debits of `holds` (all on `scope`'s ledger) into a
    /// live [`FundedPlan`] capability covering `self.peak_bytes()`, reserving only
    /// `self.peak_bytes() - held` additional bytes or refunding any excess when
    /// `held > self.peak_bytes()`.
    ///
    /// A hold from a different ledger (or a scratch reservation without its own
    /// ledger debit) is refused with an error rather than silently dropped.
    pub fn fund_with_holds<'s, 'b>(
        &self,
        scope: &'s mut BudgetScope<'b>,
        role: &'static str,
        count: usize,
        holds: impl IntoIterator<Item = MemoryReservation>,
    ) -> Result<FundedPlan<'s, 'b>> {
        let mut held_debit = Debit::empty(scope.capacity_share().clone());
        for mut hold in holds {
            let Some(mut debit) = hold.debit.take() else {
                return Err(state_protocol_error(
                    role,
                    "cannot fund plan from a scratch reservation",
                ));
            };
            if !scope.matches_ledger(debit.capacity()) {
                return Err(state_protocol_error(
                    role,
                    "memory reservation belongs to a different ledger",
                ));
            }
            held_debit.absorb(&mut debit);
        }
        let peak = self.peak_bytes;
        let held = u128::from(held_debit.bytes);
        if peak > held {
            let additional = peak - held;
            let mut extra = Debit::reserve(scope.capacity_share(), count, additional, role)?;
            held_debit.absorb(&mut extra);
        } else if peak < held {
            let peak_u64 = u64::try_from(peak).expect("peak < held fits in u64");
            held_debit.refund_unused(peak_u64);
        }
        Ok(FundedPlan {
            scope,
            role,
            credit: PlanCredit::Owned(ReservedCredit::new(held_debit, peak)),
        })
    }
}

#[derive(Debug)]
enum PlanCredit<'s> {
    Owned(ReservedCredit),
    Borrowed(&'s ReservedCredit),
}

/// Live pre-funded capability holding the exact `Debit` reserved by
/// [`AllocPlan::fund`]. Cannot extend credit; under-quoted allocations fail
/// with [`crate::VolasError::PlanExhausted`].
#[must_use = "spend a FundedPlan; never drop as a dry-run preflight"]
#[derive(Debug)]
pub struct FundedPlan<'s, 'b> {
    scope: &'s BudgetScope<'b>,
    role: &'static str,
    credit: PlanCredit<'s>,
}

impl<'s, 'b> FundedPlan<'s, 'b> {
    #[inline]
    fn credit_ref(&self) -> &ReservedCredit {
        match &self.credit {
            PlanCredit::Owned(credit) => credit,
            PlanCredit::Borrowed(credit) => credit,
        }
    }

    /// Role label reported on plan exhaustion errors.
    #[inline]
    pub fn role(&self) -> &'static str {
        self.role
    }

    /// Allocate a planned output directly from this plan's pre-funded credit.
    pub fn alloc<L: AllocLayout>(&self, token: LayoutToken<L>) -> Result<L::Output> {
        let mut sink = AllocSink::funded(
            self.credit_ref(),
            self.scope.capacity_share(),
            self.scope.cap_source(),
            self.role,
            false,
        );
        token.layout.allocate(&mut sink)
    }

    /// Allocate a planned scratch value wrapped in a [`ScratchGuard`] whose
    /// `Drop` frees the value and returns its bytes directly into this
    /// [`FundedPlan`]'s credit without dipping ledger usage.
    pub fn alloc_scratch<L: AllocLayout>(
        &self,
        token: LayoutToken<L>,
    ) -> Result<ScratchGuard<'_, L::Output>> {
        let credit = self.credit_ref();
        let (before_rem, before_debit) =
            credit.with_inner(|inner| (inner.remaining, u128::from(inner.debit.bytes)));
        let mut sink = AllocSink::funded(
            credit,
            self.scope.capacity_share(),
            self.scope.cap_source(),
            self.role,
            true,
        );
        let value = token.layout.allocate(&mut sink)?;
        let (after_rem, after_debit) =
            credit.with_inner(|inner| (inner.remaining, u128::from(inner.debit.bytes)));
        let rem_delta = before_rem.saturating_sub(after_rem);
        let debit_delta = before_debit.saturating_sub(after_debit);
        let consumed = rem_delta.saturating_sub(debit_delta);
        Ok(ScratchGuard {
            value: Some(value),
            credit,
            bytes: consumed,
        })
    }

    /// Reborrow this plan under a different refusal `role`, sharing the same
    /// pre-funded credit.
    #[inline]
    pub fn with_role<'r>(&'r self, role: &'static str) -> FundedPlan<'r, 'b> {
        FundedPlan {
            scope: self.scope,
            role,
            credit: PlanCredit::Borrowed(self.credit_ref()),
        }
    }

    /// Open a direct streaming [`AllocSink`] on the same ledger for incremental
    /// growth after a metadata floor has been funded (`M16(b)`).
    #[inline]
    pub fn growth_sink(&self) -> AllocSink<'_, 'b> {
        AllocSink::direct_ref(
            self.scope.capacity_share(),
            self.scope.cap_source(),
            self.role,
        )
    }
}

impl Drop for FundedPlan<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        if let PlanCredit::Owned(credit) = &self.credit {
            credit.refund_on_drop();
        }
    }
}

/// Scoped guard for a scratch allocation carved from a [`FundedPlan`].
///
/// Dropping the guard frees `T` first and returns its bytes directly to the
/// enclosing [`FundedPlan`]'s remaining credit.
#[derive(Debug)]
pub struct ScratchGuard<'f, T> {
    value: Option<T>,
    credit: &'f ReservedCredit,
    bytes: u128,
}

impl<T> Deref for ScratchGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.value
            .as_ref()
            .expect("ScratchGuard value is live until Drop")
    }
}

impl<T> DerefMut for ScratchGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value
            .as_mut()
            .expect("ScratchGuard value is live until Drop")
    }
}

impl<T> Drop for ScratchGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Free physical storage before returning credit to the FundedPlan.
        drop(self.value.take());
        self.credit.return_scratch(self.bytes);
    }
}

#[cfg(test)]
impl FundedPlan<'_, '_> {
    pub(super) fn remaining_credit(&self) -> u128 {
        self.credit_ref().remaining()
    }
}
