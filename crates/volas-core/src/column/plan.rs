//! Unified column-operation materialization plans ([`ColumnOpPlan`]).
//!
//! Computes exact output dtypes, zero-copy fast paths, validity bitmaps, exact
//! formatted UTF-8 payload widths, and sequential per-column transient scratch
//! once, then binds admission and execution to the same [`AdmittedPlan`].

use std::fmt::Write as _;

use crate::column::{Column, ColumnData, ColumnIdentity};
use crate::datetime;
use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::{
    AdmittedPlan, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
    ValiditySpec,
};
use super::ClipBound;

/// Output storage class for a frame-level window aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowOutputKind {
    /// Floating-point (`f64`) output (e.g. `sum`, `mean`, `std`, `var`, `ewm`).
    F64,
    /// Nullable 64-bit integer output (e.g. `count`, `nunique`).
    I64,
    /// Preserves the input column's dtype (e.g. `min`, `max`, `first`, `last`).
    SameDType,
}

/// Column-wise operation whose output footprint and zero-copy eligibility are
/// planned once for both admission and execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColumnOp {
    Abs,
    Round { decimals: i32 },
    CumSum,
    CumProd,
    CumMax,
    CumMin,
    Clip { lower: Option<ClipBound>, upper: Option<ClipBound> },
    Diff { n: isize },
    Shift { n: isize },
    FillDir { forward: bool },
    Astype(DType),
    Interpolate,
    Rank,
    IsNa,
    Compare,
    IsIn,
    WindowAgg(WindowOutputKind),
}

/// Planned storage action for one column under a [`ColumnOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnOpAction {
    /// Column is reused zero-copy (`Column::clone`, 0 B) or will fail dtype
    /// validation before allocating.
    ZeroCopy,
    /// Column allocates `persistent` output storage plus optional per-column
    /// `transient` scratch reclaimed before the next column runs.
    Materialize {
        persistent: BufferKind,
        transient: u128,
    },
}

impl ColumnOpAction {
    /// Persistent bytes billed for this column action (`0` for [`Self::ZeroCopy`]).
    #[inline]
    pub const fn persistent_bytes(self) -> u128 {
        match self {
            Self::ZeroCopy => 0,
            Self::Materialize { persistent, .. } => persistent.bytes(),
        }
    }

    /// Transient per-column scratch bytes (`0` for [`Self::ZeroCopy`]).
    #[inline]
    pub const fn transient_bytes(self) -> u128 {
        match self {
            Self::ZeroCopy => 0,
            Self::Materialize { transient, .. } => transient,
        }
    }
}

struct LenCounter(u128);

impl std::fmt::Write for LenCounter {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 = self.0.saturating_add(s.len() as u128);
        Ok(())
    }
}

#[inline]
fn i64_decimal_len(x: i64) -> u128 {
    let neg = u128::from(x < 0);
    let mut v = x.unsigned_abs();
    let mut digits = 1u128;
    while v >= 10 {
        v /= 10;
        digits += 1;
    }
    neg + digits
}

/// Exact UTF-8 payload byte count produced by casting `col` to `DType::Utf8`.
/// Missing cells write `""` (0 payload bytes); present cells match
/// [`Column::cast`] formatting byte-for-byte with zero heap allocation for
/// numeric and boolean columns.
pub fn astype_str_payload_bytes(col: &Column) -> u128 {
    match &col.data {
        ColumnData::F64(v) => {
            let mut counter = LenCounter(0);
            for &x in v.iter() {
                if !x.is_nan() {
                    let _ = write!(counter, "{x}");
                }
            }
            counter.0
        }
        ColumnData::F32(v) => {
            let mut counter = LenCounter(0);
            for &x in v.iter() {
                if !x.is_nan() {
                    let _ = write!(counter, "{x}");
                }
            }
            counter.0
        }
        ColumnData::I64(v, val) => {
            let mut total = 0u128;
            if val.has_nulls() {
                for (i, &x) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        total = total.saturating_add(i64_decimal_len(x));
                    }
                }
            } else {
                for &x in v.iter() {
                    total = total.saturating_add(i64_decimal_len(x));
                }
            }
            total
        }
        ColumnData::I32(v, val) => {
            let mut total = 0u128;
            if val.has_nulls() {
                for (i, &x) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        total = total.saturating_add(i64_decimal_len(i64::from(x)));
                    }
                }
            } else {
                for &x in v.iter() {
                    total = total.saturating_add(i64_decimal_len(i64::from(x)));
                }
            }
            total
        }
        ColumnData::Bool(v, val) => {
            let mut total = 0u128;
            if val.has_nulls() {
                for (i, &b) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        total = total.saturating_add(if b { 4 } else { 5 });
                    }
                }
            } else {
                for &b in v.iter() {
                    total = total.saturating_add(if b { 4 } else { 5 });
                }
            }
            total
        }
        ColumnData::Datetime(v) => {
            let mut total = 0u128;
            for &ns in v.iter() {
                if ns != datetime::NAT {
                    total = total.saturating_add(datetime::format_ns(ns).len() as u128);
                }
            }
            total
        }
        ColumnData::Str(b, _) => b.buffers().1.len() as u128,
    }
}

#[inline]
fn fixed_dense(dtype: DType, rows: usize) -> BufferKind {
    BufferKind::FixedColumn {
        dtype,
        rows,
        spare: 0,
        validity: ValiditySpec::None,
    }
}

#[inline]
fn fixed_maybe_masked(dtype: DType, rows: usize, masked: bool) -> BufferKind {
    BufferKind::FixedColumn {
        dtype,
        rows,
        spare: 0,
        validity: if masked && rows > 0 {
            ValiditySpec::Bitmap { rows }
        } else {
            ValiditySpec::None
        },
    }
}

/// Plan the exact persistent and per-column transient storage for applying `op` to `col`.
pub fn plan_column_op(col: &Column, op: ColumnOp) -> ColumnOpAction {
    let n = col.len();
    let dtype = col.dtype();
    match op {
        ColumnOp::Abs => match dtype {
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_dense(dtype, n),
                transient: 0,
            },
            // `abs(bool)` returns `self.clone()` zero-copy; `Utf8`/`Datetime` raise DType.
            DType::Bool | DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        ColumnOp::Round { .. } => match dtype {
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_dense(dtype, n),
                transient: 0,
            },
            DType::Bool | DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        ColumnOp::CumSum | ColumnOp::CumProd => match dtype {
            DType::Bool => ColumnOpAction::Materialize {
                persistent: fixed_dense(DType::I64, n),
                transient: (n as u128).saturating_mul(std::mem::size_of::<i64>() as u128),
            },
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_dense(dtype, n),
                transient: if op == ColumnOp::CumSum { crate::stats::sum_scratch_bytes(dtype, n) } else { 0 },
            },
            DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        ColumnOp::CumMax => plan_cum_extreme(col, true),
        ColumnOp::CumMin => plan_cum_extreme(col, false),
        ColumnOp::Clip { lower, upper } => match ClipBound::output_dtype(dtype, lower, upper) {
            None => ColumnOpAction::ZeroCopy,
            Some(out_dtype) => {
                let transient = if out_dtype == DType::F64 && dtype != DType::F64 {
                    (n as u128).saturating_mul(std::mem::size_of::<f64>() as u128)
                } else {
                    0
                };
                ColumnOpAction::Materialize {
                    persistent: fixed_dense(out_dtype, n),
                    transient,
                }
            }
        },
        ColumnOp::Diff { n: step } => match dtype {
            DType::F64 | DType::F32 => ColumnOpAction::Materialize {
                persistent: fixed_dense(dtype, n),
                transient: 0,
            },
            DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(dtype, n, step != 0 || col.has_missing()),
                transient: col.shift_buffer_kind(step).bytes(),
            },
            DType::Bool | DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        ColumnOp::Shift { n: step } => ColumnOpAction::Materialize {
            persistent: col.shift_buffer_kind(step),
            transient: 0,
        },
        ColumnOp::FillDir { forward } => {
            if !col.has_missing() {
                ColumnOpAction::ZeroCopy
            } else {
                ColumnOpAction::Materialize {
                    persistent: col.fill_dir_buffer_kind(forward),
                    transient: (n as u128).saturating_mul(std::mem::size_of::<Option<usize>>() as u128),
                }
            }
        }
        ColumnOp::Astype(target) => plan_astype(col, target),
        ColumnOp::Interpolate => {
            if col.require_numeric().is_ok() {
                ColumnOpAction::Materialize {
                    persistent: fixed_dense(DType::F64, n),
                    transient: 0,
                }
            } else {
                ColumnOpAction::ZeroCopy
            }
        }
        ColumnOp::Rank => ColumnOpAction::Materialize {
            persistent: fixed_dense(DType::F64, n),
            transient: (n as u128).saturating_mul(std::mem::size_of::<usize>() as u128),
        },
        ColumnOp::IsNa | ColumnOp::Compare | ColumnOp::IsIn => ColumnOpAction::Materialize {
            persistent: fixed_dense(DType::Bool, n),
            transient: 0,
        },
        ColumnOp::WindowAgg(kind) => match kind {
            WindowOutputKind::F64 => ColumnOpAction::Materialize {
                persistent: fixed_dense(DType::F64, n),
                transient: 0,
            },
            WindowOutputKind::I64 => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(DType::I64, n, true),
                transient: 0,
            },
            WindowOutputKind::SameDType => {
                let nullable = matches!(dtype, DType::I64 | DType::I32 | DType::Bool);
                ColumnOpAction::Materialize {
                    persistent: fixed_maybe_masked(dtype, n, nullable),
                    transient: 0,
                }
            }
        },
    }
}

fn plan_cum_extreme(col: &Column, want_max: bool) -> ColumnOpAction {
    let n = col.len();
    match col.dtype() {
        DType::Utf8 | DType::Datetime => ColumnOpAction::Materialize {
            persistent: col.cum_extreme_buffer_kind(want_max),
            transient: (n as u128).saturating_mul(std::mem::size_of::<usize>() as u128),
        },
        dtype => ColumnOpAction::Materialize {
            persistent: fixed_dense(dtype, n),
            transient: 0,
        },
    }
}

fn plan_astype(col: &Column, target: DType) -> ColumnOpAction {
    astype_action(col.dtype(), col.len(), target, col.has_missing(), || astype_str_payload_bytes(col))
}

/// The storage casting a column of `rows` rows of `dtype` to `target` needs — the one
/// rule of an `astype`'s cost, for a built column ([`plan_astype`]) and an unbuilt one
/// ([`plan_astype_unbuilt`]) alike: `missing` whether a cell may be missing, `payload`
/// the UTF-8 bytes its cells format to (asked only of a cast to [`DType::Utf8`]).
fn astype_action(dtype: DType, rows: usize, target: DType, missing: bool, payload: impl FnOnce() -> u128) -> ColumnOpAction {
    let n = rows;
    if dtype == target {
        return ColumnOpAction::ZeroCopy;
    }
    match (target, dtype) {
        (DType::Utf8, _) => ColumnOpAction::Materialize {
            persistent: BufferKind::StrColumn {
                rows: n,
                spare_rows: 0,
                payload_bytes: payload(),
                spare_bytes: 0,
                validity: if missing {
                    ValiditySpec::Bitmap { rows: n }
                } else {
                    ValiditySpec::None
                },
            },
            transient: 0,
        },
        (DType::F32 | DType::F64, DType::Datetime) => ColumnOpAction::ZeroCopy,
        (DType::F32 | DType::F64, _) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: 0,
        },
        (DType::I64, DType::Datetime) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(DType::I64, n, missing),
            transient: 0,
        },
        (DType::I64 | DType::I32, DType::F32 | DType::F64) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: (n as u128).saturating_mul(std::mem::size_of::<f64>() as u128),
        },
        (DType::I64 | DType::I32, DType::Utf8) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(target, n, true),
            transient: 0,
        },
        (DType::I64 | DType::I32 | DType::Bool, DType::I64 | DType::I32 | DType::Bool)
        | (DType::Datetime, DType::Utf8 | DType::I64 | DType::F64) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: 0,
        },
        (DType::Bool, DType::F32 | DType::F64) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(DType::Bool, n, missing),
            transient: 0,
        },
        _ => ColumnOpAction::ZeroCopy,
    }
}

/// The most UTF-8 bytes casting one cell of `dtype` to [`DType::Utf8`] writes (the
/// formatting [`astype_str_payload_bytes`] counts): a float's shortest round-trip digits
/// written without an exponent — a sign, `0.` and at most 324 (`f64`) or 45 (`f32`)
/// fractional digits, the last one no finer than the type's least subnormal, or at most
/// 309 / 39 integer digits — an integer's sign and digits, `False`, a datetime's
/// `YYYY-MM-DD HH:MM:SS.fffffffff` (years 1677–2262), and a string's own bytes (no cast).
pub const fn astype_str_cell_max(dtype: DType) -> u128 {
    match dtype {
        DType::F64 => 1 + 2 + 324,
        DType::F32 => 1 + 2 + 45,
        DType::I64 => 20,
        DType::I32 => 11,
        DType::Bool => 5,
        DType::Datetime => 29,
        DType::Utf8 => 0,
    }
}

/// The most storage casting a column not yet built to `target` needs, by the rule a
/// built column's cast is planned by ([`astype_action`]), from what is known before its
/// cells exist: its `rows`, and its dtype when known — with none known, the most any
/// dtype's cast keeps and the most any needs meanwhile. Any cell may be missing, and each
/// formats to the most text its dtype writes ([`astype_str_cell_max`]), so the cast of
/// the column once built never needs more of either.
pub fn plan_astype_unbuilt(dtype: Option<DType>, rows: usize, target: DType) -> ColumnOpAction {
    let unbuilt = |dtype: DType| {
        let payload = (rows as u128).saturating_mul(astype_str_cell_max(dtype));
        astype_action(dtype, rows, target, true, || payload)
    };
    if let Some(dtype) = dtype {
        return unbuilt(dtype);
    }
    let (persistent, transient) = DType::ALL.into_iter().map(unbuilt).fold((0u128, 0u128), |(p, t), action| {
        (p.max(action.persistent_bytes()), t.max(action.transient_bytes()))
    });
    ColumnOpAction::Materialize { persistent: BufferKind::Overhead { bytes: persistent }, transient }
}

/// Multi-column materialization plan for a frame-level column operation.
///
/// Deduplicates repeated `Arc`-shared columns during planning via a 4-slot
/// stack cache (while still billing every materialized output column, because
/// execution produces an owned output column per slot) and charges sequential
/// per-column transient scratch once at its maximum across columns.
pub struct ColumnOpPlan {
    plan: MaterializationPlan,
    first_col_slot: PlanSlot,
    base_bytes: u128,
    max_col_transient: u128,
}

/// Admitted token produced by [`ColumnOpPlan::admit`]; verifies in debug builds
/// that each produced output column stays within its planned byte slot.
pub struct AdmittedColumnOps {
    inner: AdmittedPlan,
    first_col_slot: PlanSlot,
    base_slot: Option<(PlanSlot, u128)>,
    transient_slot: Option<(PlanSlot, u128)>,
}

impl ColumnOpPlan {
    /// Plan a fixed-width operation that creates one column from row values.
    pub fn for_fixed_output(dtype: DType, rows: usize, nullable: bool, role: &'static str) -> Self {
        let (plan, first_col_slot) = MaterializationPlan::single(role, rows, fixed_maybe_masked(dtype, rows, nullable));
        Self { plan, first_col_slot, base_bytes: 0, max_col_transient: 0 }
    }

    /// Plan applying one uniform [`ColumnOp`] across every column in `cols`.
    pub fn for_columns(cols: &[Column], op: ColumnOp, role: &'static str) -> Self {
        let rows = cols.first().map_or(0, Column::len);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut cache: [Option<(ColumnIdentity, ColumnOpAction)>; 4] = [None; 4];
        let mut next_cache = 0usize;
        let mut max_col_transient = 0u128;
        for col in cols {
            let id = col.storage_identity();
            let action = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == id) {
                *cached
            } else {
                let computed = plan_column_op(col, op);
                cache[next_cache] = Some((id, computed));
                next_cache = (next_cache + 1) & 3;
                computed
            };
            push_action(&mut plan, action, &mut max_col_transient);
        }
        Self {
            plan,
            first_col_slot,
            base_bytes: 0,
            max_col_transient,
        }
    }

    /// Plan casting columns not yet built, each `(dtype, rows)` of `columns` (its dtype
    /// when known), to `target` — at the most their cast needs once they are built
    /// ([`plan_astype_unbuilt`]) — while `base_bytes` stay live: what admitting their
    /// cast before any of them is built is admitted at.
    pub fn for_astype_unbuilt(
        columns: &[(Option<DType>, usize)],
        target: DType,
        base_bytes: u128,
        role: &'static str,
    ) -> Self {
        let rows = columns.iter().map(|&(_, rows)| rows).max().unwrap_or(0);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut max_col_transient = 0u128;
        for &(dtype, rows) in columns {
            push_action(&mut plan, plan_astype_unbuilt(dtype, rows, target), &mut max_col_transient);
        }
        Self { plan, first_col_slot, base_bytes, max_col_transient }
    }

    /// Plan casting the columns named by `(pos, target)` in `cols`.
    pub fn for_astype(
        cols: &[Column],
        targets: &[(usize, DType)],
        base_bytes: u128,
        role: &'static str,
    ) -> Self {
        let rows = cols.first().map_or(0, Column::len);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut cache: [Option<((ColumnIdentity, DType), ColumnOpAction)>; 4] = [None; 4];
        let mut next_cache = 0usize;
        let mut max_col_transient = 0u128;
        for &(pos, target) in targets {
            let col = &cols[pos];
            let key = (col.storage_identity(), target);
            let action = if let Some((_, cached)) = cache.iter().flatten().find(|&&(k, _)| k == key) {
                *cached
            } else {
                let computed = plan_column_op(col, ColumnOp::Astype(target));
                cache[next_cache] = Some((key, computed));
                next_cache = (next_cache + 1) & 3;
                computed
            };
            push_action(&mut plan, action, &mut max_col_transient);
        }
        Self {
            plan,
            first_col_slot,
            base_bytes,
            max_col_transient,
        }
    }

    /// Persistent output bytes billed across all planned columns (excluding base/transient).
    #[inline]
    pub fn persistent_bytes(&self) -> u128 {
        self.plan.persistent_bytes()
    }

    /// Peak bytes required (`base_bytes + persistent_bytes + max_col_transient`).
    #[inline]
    pub fn peak_bytes(&self) -> u128 {
        self.base_bytes
            .saturating_add(self.plan.persistent_bytes())
            .saturating_add(self.max_col_transient)
    }

    /// Admit this plan against `budget`, returning an [`AdmittedColumnOps`] token.
    pub fn admit(self, budget: &mut MemoryBudget) -> Result<AdmittedColumnOps> {
        self.admit_with(|plan| plan.admit(budget))
    }

    /// Execute a column operation using storage admitted by its enclosing operation.
    pub fn admit_in_workspace(self, workspace: AdmittedWorkspace, live_bytes: u128) -> Result<AdmittedColumnOps> {
        self.admit_with(|plan| plan.admit_in_workspace(workspace, live_bytes))
    }

    fn admit_with(mut self, admit: impl FnOnce(MaterializationPlan) -> Result<AdmittedPlan>) -> Result<AdmittedColumnOps> {
        let base_slot = if self.base_bytes > 0 {
            let slot = self.plan.push(
                BufferKind::Overhead {
                    bytes: self.base_bytes,
                },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            Some((slot, self.base_bytes))
        } else {
            None
        };
        let transient_slot = if self.max_col_transient > 0 {
            let slot = self.plan.push(
                BufferKind::Overhead {
                    bytes: self.max_col_transient,
                },
                SharingMode::Owned,
                Lifetime::Transient { stage: 0 },
            );
            Some((slot, self.max_col_transient))
        } else {
            None
        };
        let inner = admit(self.plan)?;
        Ok(AdmittedColumnOps {
            inner,
            first_col_slot: self.first_col_slot,
            base_slot,
            transient_slot,
        })
    }
}

#[inline]
fn push_action(plan: &mut MaterializationPlan, action: ColumnOpAction, max_transient: &mut u128) {
    match action {
        ColumnOpAction::ZeroCopy => {
            plan.push(
                BufferKind::Overhead { bytes: 0 },
                SharingMode::ZeroCopy,
                Lifetime::Persistent,
            );
        }
        ColumnOpAction::Materialize {
            persistent,
            transient,
        } => {
            plan.push(persistent, SharingMode::Owned, Lifetime::Persistent);
            *max_transient = (*max_transient).max(transient);
        }
    }
}

impl AdmittedColumnOps {
    /// Audit one produced output column against its planned slot (`pos` is the
    /// index into the planned column slice or target slice).
    #[inline]
    pub fn record_output(&mut self, pos: usize, input: &Column, output: &Column) {
        let bytes = input.newly_allocated_bytes(output);
        if bytes > 0 {
            self.inner.claim_external(self.first_col_slot.offset(pos), bytes);
        }
    }

    /// Underlying [`AdmittedPlan`] and [`PlanSlot`] for direct slot redemption.
    #[inline]
    pub fn slot(&self, pos: usize) -> PlanSlot {
        self.first_col_slot.offset(pos)
    }

    /// Mutable access to the underlying [`AdmittedPlan`] for direct allocation.
    #[inline]
    pub fn plan_mut(&mut self) -> &mut AdmittedPlan {
        &mut self.inner
    }

    /// Complete the operation and verify every planned slot stayed within budget.
    #[inline]
    pub fn finish(mut self) {
        if let Some((slot, bytes)) = self.base_slot {
            self.inner.claim_external(slot, bytes);
        }
        if let Some((slot, bytes)) = self.transient_slot {
            self.inner.claim_external(slot, bytes);
        }
        self.inner.finish();
    }
}
