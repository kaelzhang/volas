//! Private bridge connecting `volas_numeric::SpillBudget` to AR7 quantized
//! [`MemoryBudget`] / [`MemoryReservation`] with two explicit modes (AR7 §6.4):
//!
//! 1. **Dynamic spill (`MemoryBudget::try_spill_budget`)**: grows a dedicated
//!    `MemoryReservation` on the shared ledger before every limb allocation.
//! 2. **Reusable lent credit (`MemoryReservation::try_lend_spill`)**: carves a
//!    fixed slice from an operator reservation that stays reserved across
//!    repeated `try_acquire`/`release` cycles without double-charging.

use std::sync::{Mutex, PoisonError};

use volas_numeric::{SpillAccount, SpillAccountHandle, SpillBudget, SpillExhausted};

use super::refcount::StateShare;
use crate::{Result, VolasError};

use super::ledger::{MemoryBudget, MemoryReservation};

struct DynamicSpillAccount {
    res: Mutex<MemoryReservation>,
    role: &'static str,
}

impl SpillAccount for DynamicSpillAccount {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted> {
        let Ok(bytes_u64) = u64::try_from(bytes) else {
            return Err(SpillExhausted);
        };
        let mut res = self.res.lock().unwrap_or_else(PoisonError::into_inner);
        res.try_grow(u128::from(bytes_u64), self.role)
            .map_err(|_| SpillExhausted)
    }

    fn release(&self, bytes: u128) {
        let Ok(bytes_u64) = u64::try_from(bytes) else {
            return;
        };
        let mut res = self.res.lock().unwrap_or_else(PoisonError::into_inner);
        res.shrink(bytes_u64);
    }
}

pub(super) fn try_dynamic_spill_budget(
    budget: &MemoryBudget,
    role: &'static str,
) -> Result<SpillBudget> {
    let res = budget.try_reserve(0, role)?;
    let handle = SpillAccountHandle::try_new(DynamicSpillAccount {
        res: Mutex::new(res),
        role,
    })
    .map_err(|_| VolasError::allocator_failure(1, role))?;
    Ok(SpillBudget::with_account_handle(handle))
}

struct LentSpillState {
    _loan: MemoryReservation,
    lent_bytes: u64,
    in_use: u64,
}

struct LentSpillAccount {
    state: StateShare<Mutex<LentSpillState>>,
}

impl SpillAccount for LentSpillAccount {
    fn try_acquire(&self, bytes: u128) -> std::result::Result<(), SpillExhausted> {
        let Ok(bytes_u64) = u64::try_from(bytes) else {
            return Err(SpillExhausted);
        };
        let mut guard = self.state.get().lock().unwrap_or_else(PoisonError::into_inner);
        let next = guard
            .in_use
            .checked_add(bytes_u64)
            .filter(|&v| v <= guard.lent_bytes)
            .ok_or(SpillExhausted)?;
        guard.in_use = next;
        Ok(())
    }

    fn release(&self, bytes: u128) {
        let Ok(bytes_u64) = u64::try_from(bytes) else {
            return;
        };
        let mut guard = self.state.get().lock().unwrap_or_else(PoisonError::into_inner);
        debug_assert!(
            guard.in_use >= bytes_u64,
            "lent spill underflow: in_use={} < release={}",
            guard.in_use,
            bytes_u64
        );
        guard.in_use = guard.in_use.saturating_sub(bytes_u64);
    }
}

/// Reusable lent spill allowance carved from a parent [`MemoryReservation`].
///
/// The carved reservation stays held on the ledger across repeated
/// `try_acquire`/`release` cycles and refunds when both this guard and all
/// [`SpillBudget`] clones drop.
pub struct LentSpill {
    budget: SpillBudget,
    state: StateShare<Mutex<LentSpillState>>,
}

impl LentSpill {
    #[inline]
    pub fn spill_budget(&self) -> &SpillBudget {
        &self.budget
    }

    #[inline]
    pub fn lent_bytes(&self) -> u64 {
        self.state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lent_bytes
    }

    #[inline]
    pub fn in_use_bytes(&self) -> u64 {
        self.state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .in_use
    }
}

pub(super) fn try_lent_spill(
    parent: &mut MemoryReservation,
    bytes: u64,
    role: &'static str,
) -> Result<LentSpill> {
    if bytes > parent.logical_bytes() {
        return Err(VolasError::Value(format!(
            "{role}: cannot carve {bytes} bytes from reservation with {} logical bytes",
            parent.logical_bytes()
        )));
    }
    let state = StateShare::try_new(
        Mutex::new(LentSpillState {
            _loan: MemoryReservation::empty(),
            lent_bytes: bytes,
            in_use: 0,
        }),
        role,
    )?;
    let handle = SpillAccountHandle::try_new(LentSpillAccount {
        state: StateShare::clone(&state),
    })
    .map_err(|_| VolasError::allocator_failure(1, role))?;
    let loan = parent.carve_retained(bytes, role)?;
    state
        .get()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        ._loan = loan;
    Ok(LentSpill {
        budget: SpillBudget::with_account_handle(handle),
        state,
    })
}
