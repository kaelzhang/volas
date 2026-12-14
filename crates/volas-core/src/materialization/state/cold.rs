//! A first state share can carry its own budget credit in the same allocation.
//!
//! A cold budget keeps only a ticket. Its live share registers a non-owning
//! link until the share dies or the budget needs an independent shared ledger.
//! Promotion moves the credit under the registry lock before removing the
//! link. Neither an idle budget nor another state pins the first share.

use std::cell::UnsafeCell;
use std::ptr::NonNull;
use super::super::StateLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Capacity, Credit, StateShare};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Ticket(usize);

impl Ticket {
    pub(super) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        if next == 0 {
            std::process::abort(); // All ticket identities have been consumed.
        }
        Self(next)
    }

    pub(in super::super) fn bytes(self) -> u64 {
        let mut registry = REGISTRY.lock();
        registry.link(self).map_or(0, |link| {
            // SAFETY: A linked node remains alive under the registry lock.
            unsafe { link.unwrap().as_ref().bytes }
        })
    }

    pub(in super::super) fn detach(self) {
        let mut registry = REGISTRY.lock();
        if let Some(link) = registry.link(self) {
            // SAFETY: A linked node remains alive and its links are locked.
            *link = unsafe { *link.unwrap().as_ref().next.get() };
        }
    }

    pub(in super::super) fn promote(self, capacity: &StateShare<Capacity>) {
        let mut registry = REGISTRY.lock();
        if let Some(link) = registry.link(self) {
            // SAFETY: The lock serializes unlinking, promotion and final release.
            let node = unsafe { link.unwrap().as_ref() };
            capacity.get().reserve(node.bytes, node.bytes)
                .expect("live cold credit fits the same budget");
            unsafe {
                *node.promoted.get() = Some(Credit { capacity: capacity.clone(), bytes: node.bytes });
                *link = *node.next.get();
            }
        }
    }
}

pub(super) struct ColdCredit {
    ticket: Ticket,
    bytes: u64,
    next: UnsafeCell<Option<NonNull<Self>>>,
    promoted: UnsafeCell<Option<Credit>>,
}

impl ColdCredit {
    pub(super) fn new(ticket: Ticket, bytes: u64) -> Self {
        Self { ticket, bytes, next: UnsafeCell::new(None), promoted: UnsafeCell::new(None) }
    }

    /// The owner must unlink this node before moving or deallocating it.
    pub(super) unsafe fn register(node: NonNull<Self>) {
        let mut registry = REGISTRY.lock();
        // SAFETY: The caller keeps this node at a stable address until unlinked.
        let credit = unsafe { node.as_ref() };
        let head = &mut registry.heads[credit.ticket.0 % BUCKETS];
        unsafe { *credit.next.get() = head.replace(node) };
    }

    pub(super) fn ticket(&self) -> Ticket {
        self.ticket
    }

    pub(super) fn charged_bytes_on(&self, capacity: &StateShare<Capacity>) -> u64 {
        let _registry = REGISTRY.lock();
        // SAFETY: The owner keeps self alive and only promotion writes this field.
        unsafe { &*self.promoted.get() }.as_ref()
            .filter(|credit| credit.capacity.identity() == capacity.identity())
            .map_or(0, |credit| credit.bytes)
    }

    pub(super) fn has_budget_credit(&self) -> bool {
        let mut registry = REGISTRY.lock();
        // SAFETY: Promotion writes the credit under this same lock.
        registry.link(self.ticket).is_some()
            || unsafe { &*self.promoted.get() }.as_ref().is_some_and(|credit| credit.bytes != 0)
    }

    pub(super) fn take(&self) -> Option<Credit> {
        let mut registry = REGISTRY.lock();
        if let Some(link) = registry.link(self.ticket) {
            // SAFETY: The owner keeps this node alive and the registry lock
            // serializes removing its credit with ticket reads and promotion.
            *link = unsafe { *self.next.get() };
        }
        // SAFETY: Every access to the promoted credit takes the registry lock.
        unsafe { &mut *self.promoted.get() }.take()
    }
}

const BUCKETS: usize = 64;

struct Registry {
    heads: [Option<NonNull<ColdCredit>>; BUCKETS],
}

// SAFETY: Owners unlink nodes before freeing them. Access to all links and
// promoted credits is serialized by REGISTRY, including cross-thread drop.
unsafe impl Send for Registry {}

static REGISTRY: StateLock<Registry> = StateLock::new(Registry { heads: [None; BUCKETS] });

impl Registry {
    fn link(&mut self, ticket: Ticket) -> Option<&mut Option<NonNull<ColdCredit>>> {
        let mut link = &mut self.heads[ticket.0 % BUCKETS];
        while let Some(pointer) = *link {
            // SAFETY: The caller holds the registry lock. Linked nodes cannot be
            // moved or freed and each link belongs to exactly one bucket.
            let node = unsafe { pointer.as_ref() };
            if node.ticket == ticket {
                return Some(link);
            }
            link = unsafe { &mut *node.next.get() };
        }
        None
    }
}
