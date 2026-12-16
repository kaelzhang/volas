//! Structured materialization plans uniting admission billing with execution slots.

use std::collections::HashSet;

use crate::buffer::Buffer;
use crate::column::ColumnIdentity;
use crate::dtype::DType;
use crate::error::Result;
use crate::validity::{self, Bitmap};

use super::alloc::{AdmittedPlan, AdmittedWorkspace, WorkspaceSlot};
#[cfg(debug_assertions)]
use super::alloc::{DebugSlotAudit, SmallSlots};
use super::budget::{BudgetScope, MemoryBudget};

/// Deduplication key for [`SharingMode::Shared`]: within one plan, the first
/// slot carrying a given key is billed and allocated, while subsequent slots
/// sharing that key cost 0 bytes and clone the same underlying buffer/Arc.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShareKey {
    Column(ColumnIdentity),
    ExternalPtr { tag: u8, ptr: usize, len: usize },
}

/// Ownership and sharing behavior of a planned buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharingMode {
    /// Always allocates an independent buffer even if inputs share an `Arc`.
    Owned,
    /// Reuses one allocated buffer per distinct [`ShareKey`] within this plan.
    Shared(ShareKey),
    /// Zero-copy borrow or `Arc` clone; bills exactly 0 bytes.
    ZeroCopy,
}

/// Residency lifetime of a planned buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// Retained by the operation's output: contributes to both peak and
    /// `budget.committed`.
    Persistent,
    /// Resident only during execution stage `stage` (0..4): contributes to peak
    /// (`persistent + max(stage_transient)`), not to `budget.committed`.
    Transient { stage: u8 },
}

/// Validity bitmap allocation specification for nullable columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValiditySpec {
    /// No validity bitmap is allocated or grown.
    None,
    /// A known missing prefix stored inline with a unique F64 result.
    MissingPrefix,
    /// A new bitmap covering `rows` cells (word-aligned `rows.div_ceil(64) * 8`).
    Bitmap { rows: usize },
    /// Existing bitmap growth or copy-on-write to `target_words` 64-bit words.
    Growth { target_words: usize },
}

impl ValiditySpec {
    /// Exact byte size of the validity bitmap allocation.
    #[inline]
    pub const fn bytes(self) -> u128 {
        match self {
            ValiditySpec::None | ValiditySpec::MissingPrefix => 0,
            ValiditySpec::Bitmap { rows } => validity::words_for(rows) as u128 * size_of::<u64>() as u128,
            ValiditySpec::Growth { target_words } => (target_words as u128).saturating_mul(8),
        }
    }
}

/// Typed description of every buffer materialized under a [`MaterializationPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    /// Fixed-width value and validity arrays. For a column built from owned Vecs,
    /// also plan the heap headers via [`Self::vec_column_owner_bytes`].
    FixedColumn {
        dtype: DType,
        rows: usize,
        spare: usize,
        validity: ValiditySpec,
    },
    /// String column offsets (`(rows + spare_rows + 1) * 8`) + UTF-8 payload + optional validity.
    StrColumn {
        rows: usize,
        spare_rows: usize,
        payload_bytes: u128,
        spare_bytes: u128,
        validity: ValiditySpec,
    },
    /// Index label storage: `(rows + spare_rows) * elem_bytes + str_payload + str_spare`.
    /// For string indexes, `rows` is the offset count (`len + 1`) with `elem_bytes = 8`;
    /// for `Int64`/`Datetime`, `rows` is the label count with `elem_bytes = 8`;
    /// for `Range`, all fields are `0`.
    IndexStorage {
        rows: usize,
        spare_rows: usize,
        elem_bytes: usize,
        str_payload: u128,
        str_spare: u128,
    },
    /// Contiguous fixed-width element array (`count * elem_bytes`).
    RawWords { count: usize, elem_bytes: usize },
    /// Hashbrown hash table (`next_power_of_two(ceil(entries * 8 / 7)) * (slot_bytes + 1)`).
    HashTable { entries: usize, slot_bytes: usize },
    /// Arrow value and/or null bitmaps (64-byte aligned buffer per active bitmap).
    ArrowBitmaps {
        len: usize,
        value_bitmap: bool,
        null_bitmap: bool,
    },
    /// Formatted text output plus optional intermediate `Vec<String>` cell slots.
    TextBuffer { text_bytes: u128, cell_slots: usize },
    /// Fixed per-batch or container metadata overhead.
    Overhead { bytes: u128 },
}

/// Conservative byte footprint of a hashbrown table holding `entries` slots of
/// `slot_bytes` each (plus one control byte per bucket and the 16-byte
/// mirrored SwissTable control tail).
#[inline]
pub const fn hashtable_bytes(entries: usize, slot_bytes: usize) -> u128 {
    if entries == 0 {
        return 0;
    }
    let min_buckets = (entries as u128).saturating_mul(8).div_ceil(7);
    let min_buckets = if min_buckets < 4 { 4 } else { min_buckets };
    // A usize holds at most 64 bits, so rounding ceil(entries * 8 / 7) uses at most 2^65.
    let buckets = min_buckets.next_power_of_two();
    buckets
        .saturating_mul((slot_bytes as u128).saturating_add(1))
        .saturating_add(16)
}

#[inline]
pub(crate) const fn fixed_elem_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::Datetime => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bool => 1,
        DType::Utf8 => 0,
    }
}

impl BufferKind {
    /// A fresh F64 result with its Vec ownership and missing prefix held inline.
    /// Realize it with [`crate::Column::from_admitted_f64_with_missing_prefix`].
    pub const fn f64_with_missing_prefix(rows: usize) -> Self {
        Self::FixedColumn { dtype: DType::F64, rows, spare: 0, validity: ValiditySpec::MissingPrefix }
    }

    /// Ownership bytes when these arrays are realized as a fixed-width column
    /// from a Vec of values and, for a nonempty `Bitmap`, a Vec of mask words.
    /// Add these to [`Self::bytes`] while the completed column is live. Mask
    /// builders that finish dense can use the nullable cost as an upper bound.
    /// Returns `None` for layouts other than a fresh Vec-backed fixed column.
    #[doc(hidden)]
    pub const fn vec_column_owner_bytes(self) -> Option<u128> {
        let Self::FixedColumn { dtype, validity, .. } = self else {
            return None;
        };
        if matches!(dtype, DType::Utf8) {
            return None;
        }
        let owner = Buffer::<u64>::VEC_OWNER_BYTES as u128;
        let bitmap = match validity {
            ValiditySpec::None | ValiditySpec::Bitmap { rows: 0 } => 0,
            ValiditySpec::MissingPrefix => return if matches!(dtype, DType::F64) { Some(0) } else { None },
            // Bitmap::from_words keeps the Vec allocation after popping its last word.
            ValiditySpec::Bitmap { .. } => owner + Bitmap::SHARED_BYTES as u128,
            ValiditySpec::Growth { .. } => return None,
        };
        Some(owner + bitmap)
    }

    fn layout_fits(self) -> bool {
        let limit = isize::MAX as u128;
        match self {
            Self::FixedColumn { dtype, rows, spare, validity } => {
                (rows as u128 + spare as u128) * fixed_elem_bytes(dtype) as u128 <= limit
                    && validity.bytes() <= limit
            }
            Self::StrColumn { rows, spare_rows, payload_bytes, spare_bytes, validity } => {
                (rows as u128 + spare_rows as u128 + 1) * size_of::<i64>() as u128 <= limit
                    && payload_bytes.saturating_add(spare_bytes) <= limit
                    && validity.bytes() <= limit
            }
            Self::IndexStorage { rows, spare_rows, elem_bytes, str_payload, str_spare } => {
                (rows as u128 + spare_rows as u128).saturating_mul(elem_bytes as u128) <= limit
                    && str_payload.saturating_add(str_spare) <= limit
            }
            Self::TextBuffer { text_bytes, cell_slots } => {
                text_bytes <= limit && cell_slots as u128 * size_of::<String>() as u128 <= limit
            }
            Self::Overhead { .. } => true, // May describe several allocations.
            kind => kind.bytes() <= limit,
        }
    }

    /// Validate addressable buffer dimensions before applying an operation's cap.
    #[doc(hidden)]
    pub fn check_layout(self, role: &str) -> Result<()> {
        if self.layout_fits() { Ok(()) } else { Err(super::capacity_overflow(role)) }
    }

    /// Exact byte cost of this buffer specification.
    #[inline]
    pub const fn bytes(self) -> u128 {
        match self {
            BufferKind::FixedColumn {
                dtype,
                rows,
                spare,
                validity,
            } => {
                let elem = fixed_elem_bytes(dtype) as u128;
                (rows as u128)
                    .saturating_add(spare as u128)
                    .saturating_mul(elem)
                    .saturating_add(validity.bytes())
            }
            BufferKind::StrColumn {
                rows,
                spare_rows,
                payload_bytes,
                spare_bytes,
                validity,
            } => {
                let offsets = (rows as u128)
                    .saturating_add(spare_rows as u128)
                    .saturating_add(1)
                    .saturating_mul(8);
                offsets
                    .saturating_add(payload_bytes)
                    .saturating_add(spare_bytes)
                    .saturating_add(validity.bytes())
            }
            BufferKind::IndexStorage {
                rows,
                spare_rows,
                elem_bytes,
                str_payload,
                str_spare,
            } => (rows as u128)
                .saturating_add(spare_rows as u128)
                .saturating_mul(elem_bytes as u128)
                .saturating_add(str_payload)
                .saturating_add(str_spare),
            BufferKind::RawWords { count, elem_bytes } => {
                (count as u128).saturating_mul(elem_bytes as u128)
            }
            BufferKind::HashTable { entries, slot_bytes } => hashtable_bytes(entries, slot_bytes),
            BufferKind::ArrowBitmaps {
                len,
                value_bitmap,
                null_bitmap,
            } => {
                if len == 0 {
                    0
                } else {
                    let one = (len as u128).div_ceil(512).saturating_mul(64);
                    let count = (value_bitmap as u128) + (null_bitmap as u128);
                    one.saturating_mul(count)
                }
            }
            BufferKind::TextBuffer {
                text_bytes,
                cell_slots,
            } => text_bytes.saturating_add(
                (cell_slots as u128).saturating_mul(std::mem::size_of::<String>() as u128),
            ),
            BufferKind::Overhead { bytes } => bytes,
        }
    }
}

/// Handle issued by [`MaterializationPlan::push`] and redeemed through
/// [`AdmittedPlan`] to allocate the exact buffer that was planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanSlot(pub(super) u32);

impl PlanSlot {
    /// Return the slot handle `delta` positions after `self` for contiguous batches.
    #[inline]
    pub const fn offset(self, delta: usize) -> Self {
        Self(self.0 + delta as u32)
    }
}

/// Small inline set of deduplicated [`ShareKey`] values (4 stack slots before
/// spilling to a hash set).
struct SharedKeySet {
    inline: [Option<ShareKey>; 4],
    inline_len: u8,
    overflow: Option<HashSet<ShareKey>>,
}

impl SharedKeySet {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [None; 4],
            inline_len: 0,
            overflow: None,
        }
    }

    /// Returns `None` if the sharing index cannot reserve space for a new key.
    #[inline]
    fn insert(&mut self, key: ShareKey) -> Option<bool> {
        let n = self.inline_len as usize;
        for slot in &self.inline[..n] {
            if *slot == Some(key) {
                return Some(false);
            }
        }
        if n < self.inline.len() {
            self.inline[n] = Some(key);
            self.inline_len += 1;
            return Some(true);
        }
        self.insert_overflow(key)
    }

    #[cold]
    fn insert_overflow(&mut self, key: ShareKey) -> Option<bool> {
        let set = self.overflow.get_or_insert_with(HashSet::new);
        if set.len() == set.capacity() {
            if set.contains(&key) {
                return Some(false);
            }
            set.try_reserve(1).ok()?;
        }
        Some(set.insert(key))
    }
}

/// Planned set of buffers to be admitted as one unit against a [`MemoryBudget`]
/// and then allocated through the resulting [`AdmittedPlan`].
pub struct MaterializationPlan {
    role: &'static str,
    row_count: usize,
    slot_count: u32,
    #[cfg(debug_assertions)]
    slots: SmallSlots<8>,
    allocation_failed: bool,
    layout_overflow: bool,
    shared: SharedKeySet,
    persistent_bytes: u128,
    stage_transient: [u128; 4],
}

impl MaterializationPlan {
    /// Start an empty plan naming what the caller is about to materialize.
    #[inline]
    pub fn new(role: &'static str, row_count: usize) -> Self {
        Self {
            role,
            row_count,
            slot_count: 0,
            #[cfg(debug_assertions)]
            slots: SmallSlots::new(),
            allocation_failed: false,
            layout_overflow: false,
            shared: SharedKeySet::new(),
            persistent_bytes: 0,
            stage_transient: [0; 4],
        }
    }

    /// Slot handle that the next [`push`](Self::push) call will return.
    #[inline]
    pub const fn next_slot(&self) -> PlanSlot {
        PlanSlot(self.slot_count)
    }

    /// Convenience constructor for a single-slot persistent owned plan.
    #[inline]
    pub fn single(role: &'static str, row_count: usize, kind: BufferKind) -> (Self, PlanSlot) {
        let mut plan = Self::new(role, row_count);
        let slot = plan.push(kind, SharingMode::Owned, Lifetime::Persistent);
        (plan, slot)
    }

    /// Register a planned buffer and receive its [`PlanSlot`] handle.
    /// `ZeroCopy` and repeated `Shared(key)` slots bill 0 bytes.
    #[inline]
    pub fn push(
        &mut self,
        kind: BufferKind,
        sharing: SharingMode,
        lifetime: Lifetime,
    ) -> PlanSlot {
        let (bytes, zero_copy) = match sharing {
            SharingMode::ZeroCopy => (0u128, true),
            SharingMode::Shared(key) => match self.shared.insert(key) {
                Some(true) => (kind.bytes(), false),
                Some(false) => (0, true),
                None => {
                    self.allocation_failed = true;
                    (0, true)
                }
            },
            SharingMode::Owned => (kind.bytes(), false),
        };
        if bytes > 0 {
            self.layout_overflow |= !kind.layout_fits();
            match lifetime {
                Lifetime::Persistent => {
                    self.persistent_bytes = self.persistent_bytes.saturating_add(bytes);
                }
                Lifetime::Transient { stage } => {
                    debug_assert!(stage < 4, "transient stage {stage} exceeds max stage 3");
                    let idx = (stage as usize).min(3);
                    self.stage_transient[idx] = self.stage_transient[idx].saturating_add(bytes);
                }
            }
        }
        let slot = PlanSlot(self.slot_count);
        self.slot_count += 1;
        #[cfg(debug_assertions)]
        if !self.allocation_failed
            && !self.slots.push(DebugSlotAudit {
                admitted_bytes: bytes,
                used_bytes: 0,
                consumed: false,
                zero_copy,
            })
        {
            self.allocation_failed = true;
        }
        let _ = zero_copy;
        slot
    }

    /// Persistent bytes retained after execution completes.
    #[inline]
    pub fn persistent_bytes(&self) -> u128 {
        self.persistent_bytes
    }

    /// Peak bytes required (`persistent + max(stage_transient)`).
    #[inline]
    pub fn peak_bytes(&self) -> u128 {
        let transient = self.stage_transient.into_iter().max().unwrap_or(0);
        self.persistent_bytes.saturating_add(transient)
    }

    /// Whether every slot in this plan bills 0 bytes.
    #[inline]
    pub fn is_zero_cost(&self) -> bool {
        self.peak_bytes() == 0
    }

    /// Register one reusable workspace with retained output and transient scratch.
    pub fn push_workspace(&mut self, persistent: u128, transient: u128) -> super::WorkspaceSlot {
        let output = self.push(BufferKind::Overhead { bytes: persistent }, SharingMode::Owned, Lifetime::Persistent);
        let scratch = self.push(BufferKind::Overhead { bytes: transient }, SharingMode::Owned, Lifetime::Transient { stage: 0 });
        super::WorkspaceSlot::new((output, persistent), (scratch, transient))
    }

    /// Admit this plan against `scope`, checking `scope.committed() + self.peak_bytes() <= scope.limit()`
    /// and charging persistent bytes to the enclosing [`BudgetScope`].
    ///
    /// Rollback lives in `scope`: dropping the scope without committing refunds
    /// all plan charges made within it with zero heap allocation.
    #[inline]
    pub fn admit(self, scope: &mut BudgetScope<'_>) -> Result<AdmittedPlan> {
        if self.layout_overflow {
            return Err(super::capacity_overflow(self.role));
        }
        if self.allocation_failed {
            return Err(super::reservation_error(self.row_count, self.role));
        }
        let peak = self.peak_bytes();
        let persistent = self.persistent_bytes;
        if persistent > 0 {
            scope.admit_peak_and_commit(self.row_count, peak, persistent, self.role)?;
        } else if peak > 0 {
            scope.check_transient(self.row_count, peak, self.role)?;
        }
        Ok(self.into_admitted(scope.limit(), scope.cap_source()))
    }

    /// Admit a single-shot host-bounded plan whose temporary budget does not outlive
    /// the call.
    #[inline]
    pub(super) fn admit_host_ephemeral(self) -> Result<AdmittedPlan> {
        if self.layout_overflow {
            return Err(super::capacity_overflow(self.role));
        }
        if self.allocation_failed {
            return Err(super::reservation_error(self.row_count, self.role));
        }
        let budget = MemoryBudget::host_default();
        let peak = self.peak_bytes();
        if peak > 0 {
            budget.check_transient(self.row_count, peak, self.role)?;
        }
        Ok(self.into_admitted(budget.limit(), budget.cap_source()))
    }

    /// Admit the structural peak and let the workspace use unused request capacity
    /// for conditional allocations. Sibling phases must account for overlapping buffers.
    #[doc(hidden)]
    pub fn admit_with_conditional_workspace(
        self, scope: &mut BudgetScope<'_>, slot: WorkspaceSlot,
    ) -> Result<(AdmittedPlan, AdmittedWorkspace)> {
        let headroom = scope.remaining().saturating_sub(self.peak_bytes());
        let mut inner = scope.scope();
        let mut admitted = self.admit(&mut inner)?;
        let workspace = admitted.conditional_workspace(slot, headroom)?;
        inner.commit();
        Ok((admitted, workspace))
    }

    /// Redeem the complete peak of a child plan from a previously admitted workspace.
    pub fn admit_in_workspace(self, workspace: &super::AdmittedWorkspace, live_bytes: u128) -> Result<AdmittedPlan> {
        if self.layout_overflow {
            return Err(super::capacity_overflow(self.role));
        }
        if self.allocation_failed {
            return Err(super::reservation_error(self.row_count, self.role));
        }
        workspace.check(self.row_count, live_bytes.saturating_add(self.peak_bytes()))?;
        Ok(self.into_admitted(workspace.parent_limit(), workspace.cap_source()))
    }

    fn into_admitted(self, parent_limit: u128, cap_source: super::budget::CapSource) -> AdmittedPlan {
        AdmittedPlan::new(
            self.role,
            parent_limit,
            cap_source,
            #[cfg(debug_assertions)]
            self.slots,
        )
    }
}

#[cfg(test)]
#[test]
fn a_child_plan_with_failed_metadata_cannot_redeem_the_workspace() {
    let mut parent = MaterializationPlan::new("parent", 1);
    let slot = parent.push_workspace(0, 8);
    let mut budget = MemoryBudget::with_cap(Some(8));
    let mut scope = budget.scope();
    let mut admitted = parent.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();

    let mut child = MaterializationPlan::new("child plan", 1);
    // A failed sharing-table or audit-slot reservation invalidates the plan
    // even when the sum of its successfully registered slots is zero.
    child.allocation_failed = true;
    assert!(matches!(child.admit_in_workspace(&workspace, 0),
        Err(crate::VolasError::Memory(message)) if message == "cannot reserve 1 child plan"));
}

#[cfg(test)]
#[test]
fn admit_with_conditional_workspace_rolls_back_on_downstream_failure() {
    let mut budget = MemoryBudget::with_cap(Some(1024));
    let mut plan = MaterializationPlan::new("conditional output", 8);
    let slot = plan.push_workspace(128, 64);
    let res: Result<()> = (|| {
        let mut scope = budget.scope();
        let (admitted, _ws) = plan.admit_with_conditional_workspace(&mut scope, slot)?;
        assert_eq!(scope.committed(), 128);
        admitted.finish();
        Err(crate::VolasError::Value("downstream failure".into()))
    })();
    assert!(res.is_err());
    assert_eq!(budget.committed(), 0, "dropping uncommitted scope must roll back persistent bytes");

    // transient() passes &mut BudgetScope<'_> directly into admit_with_conditional_workspace.
    let mut tplan = MaterializationPlan::new("transient conditional", 8);
    let tslot = tplan.push_workspace(64, 32);
    budget.transient(|scope| {
        let (admitted, _ws) = tplan.admit_with_conditional_workspace(scope, tslot).unwrap();
        assert_eq!(scope.committed(), 64);
        admitted.finish();
    });
    assert_eq!(budget.committed(), 0);
}
