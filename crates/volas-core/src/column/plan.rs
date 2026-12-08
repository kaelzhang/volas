//! Unified column-operation materialization plans ([`ColumnOpPlan`]).
//!
//! Computes exact output dtypes, zero-copy fast paths, validity bitmaps, exact
//! formatted UTF-8 payload widths, and sequential per-column transient scratch
//! once, then binds admission and execution to the same [`AdmittedPlan`].

use crate::column::{CastTarget, Column, ColumnIdentity, TextCastPrice};
use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::{
    AdmittedPlan, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
    ValiditySpec,
};
use super::{BinOp, ClipBound};
use crate::stats::RankMethod;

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

/// A self-contained element-wise or running operation a column applies to
/// itself; [`Column::unary_in_budget`] admits its plan before running it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnaryOp {
    Abs,
    Neg,
    Not,
    Round { decimals: i32 },
    CumSum,
    CumProd,
    CumMax,
    CumMin,
    Clip { lower: Option<ClipBound>, upper: Option<ClipBound> },
    Diff { n: isize },
    Shift { n: isize },
    FillDir { forward: bool },
    FillNa { value: f64 },
    Rank { method: RankMethod, ascending: bool, pct: bool, na_top: Option<bool> },
    /// The boolean mask of present (`present = true`) or missing cells.
    NaMask { present: bool },
}

/// Element-wise arithmetic of a column with its right operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    /// A dtype-preserving `+ - *` ([`Column::binary`]).
    Bin(BinOp),
    /// True division ([`Column::div`]).
    Div,
    /// Floor division ([`Column::floordiv`]).
    FloorDiv,
}

/// The storage facts of an arithmetic right operand that decide the output
/// dtype and the conversions the operation makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandShape {
    /// The operand's dtype.
    pub dtype: DType,
    /// Whether the operand carries a validity mask with a missing cell.
    pub masked: bool,
    /// Whether the operand is one cell applied to every row (no row-sized copy).
    pub cell: bool,
    /// Whether integer floor division meets a present zero divisor of a present
    /// dividend, promoting the result to float64.
    pub zero_divisor: bool,
}

/// Column-wise operation whose output footprint and zero-copy eligibility are
/// planned once for both admission and execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColumnOp {
    Unary(UnaryOp),
    Arith { op: ArithOp, rhs: OperandShape },
    Compare,
    /// Element-wise logic (`& | ^`) with a right operand of dtype `rhs` (`None`: an
    /// untyped missing cell); its output dtype is the bitwise dtype rule's.
    Logical { rhs: Option<DType> },
    Astype(DType),
    /// Linear interpolation of the missing float64 rows.
    Interpolate,
    IsIn,
    WindowAgg(WindowOutputKind),
    /// A scalar replacement ([`Column::plan_replace`]) of `matched` rows, writing
    /// a missing cell when `missing`; a text column's rewritten payload is `payload`.
    Replace { matched: usize, payload: u128, missing: bool },
}

impl ColumnOp {
    /// What the operation's storage is called in an admission error.
    pub fn role(self) -> &'static str {
        match self {
            Self::Unary(UnaryOp::Abs) => "absolute values",
            Self::Unary(UnaryOp::Neg) => "negated values",
            Self::Unary(UnaryOp::Not) | Self::Logical { .. } => "logical values",
            Self::Unary(UnaryOp::Round { .. }) => "rounded values",
            Self::Unary(UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin) => "cumulative values",
            Self::Unary(UnaryOp::Clip { .. }) => "clipped values",
            Self::Unary(UnaryOp::Diff { .. }) => "differenced values",
            Self::Unary(UnaryOp::Shift { .. }) => "shifted values",
            Self::Unary(UnaryOp::FillDir { .. } | UnaryOp::FillNa { .. }) => "filled values",
            Self::Unary(UnaryOp::Rank { .. }) => "ranked values",
            Self::Unary(UnaryOp::NaMask { .. }) => "missing-mask values",
            Self::Arith { .. } => "arithmetic values",
            Self::Compare => "compared values",
            Self::Astype(_) => "cast values",
            Self::Interpolate => "interpolated values",
            Self::IsIn => "membership values",
            Self::WindowAgg(_) => "windowed values",
            Self::Replace { .. } => "replaced values",
        }
    }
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

/// Exact UTF-8 payload byte count produced by casting `col` to `DType::Utf8`:
/// missing cells write `""` (0 payload bytes); present cells are counted by the one
/// formatter the cast writes them with ([`TextCastPrice`]), holding none of the text.
pub fn astype_str_payload_bytes(col: &Column) -> u128 {
    col.text_cast_price().payload_bytes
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

/// The storage casting `rows` values of `dtype` (`None`: known only once built) to
/// `target` writes, after the cast's own dtype rule ([`CastTarget::check`]) accepted
/// the dtype — the one checked layout of a cast planned before its input exists, a
/// `pandas.to_datetime` ingestion ([`CastTarget::Ingest`]) included. A dtype the cast
/// does not take is the cast's own error; nothing here decides which dtypes it takes.
pub fn plan_ingest_datetime(target: CastTarget<'_>, dtype: Option<DType>, rows: usize) -> Result<ColumnOpAction> {
    if let Some(dtype) = dtype {
        target.check(dtype)?;
    }
    if dtype.is_none() && target.dtype() == DType::Datetime {
        // A text input writes the full fixed-width layout, as do numeric epochs.
        return Ok(cast_layout(target, DType::Utf8, rows).mandatory());
    }
    Ok(unbuilt_cast_layout(target, dtype, rows, None))
}

/// Plan the exact persistent and per-column transient storage for applying `op` to `col`.
pub fn plan_column_op(col: &Column, op: ColumnOp) -> ColumnOpAction {
    let n = col.len();
    let dtype = col.dtype();
    match op {
        ColumnOp::Unary(op) => plan_unary(col, op),
        ColumnOp::Arith { op, rhs } => plan_arith(col, op, rhs),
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
        ColumnOp::Compare | ColumnOp::IsIn => ColumnOpAction::Materialize {
            persistent: fixed_dense(DType::Bool, n),
            transient: 0,
        },
        // Price values and validity in the admitted dtype, with one scratch
        // presence flag per row. Refused pairs have no result to price.
        ColumnOp::Logical { rhs } => logical_output(dtype, rhs, n),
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
        ColumnOp::Replace { matched, payload, missing } => plan_replace(col, matched, payload, missing),
    }
}

/// A replacement copies the column once (copy-on-write of the shared values) and
/// writes the matched rows, listed in one exactly sized position buffer; text is
/// rebuilt from one borrowed cell per row.
fn plan_replace(col: &Column, matched: usize, payload: u128, missing: bool) -> ColumnOpAction {
    let n = col.len();
    if matched == 0 {
        return ColumnOpAction::ZeroCopy;
    }
    let positions = rows_of::<usize>(matched);
    let masked = col.has_missing() || missing;
    match col.dtype() {
        DType::Utf8 => ColumnOpAction::Materialize {
            persistent: BufferKind::StrColumn {
                rows: n,
                spare_rows: 0,
                payload_bytes: payload,
                spare_bytes: 0,
                validity: if masked { ValiditySpec::Bitmap { rows: n } } else { ValiditySpec::None },
            },
            transient: positions.saturating_add(rows_of::<&str>(n)),
        },
        dtype => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(dtype, n, masked && matches!(dtype, DType::I64 | DType::I32 | DType::Bool)),
            transient: positions,
        },
    }
}

/// The output of a bitwise operation of a `dtype` column with an operand of dtype
/// `rhs`: the bitwise dtype rule's dtype, nullable, beside one presence flag per row.
fn logical_output(dtype: DType, rhs: Option<DType>, n: usize) -> ColumnOpAction {
    match dtype.bitwise_output(rhs) {
        Ok(out) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(out, n, true),
            transient: n as u128,
        },
        Err(_) => ColumnOpAction::ZeroCopy,
    }
}

#[inline]
fn rows_of<T>(n: usize) -> u128 {
    (n as u128).saturating_mul(std::mem::size_of::<T>() as u128)
}

fn plan_unary(col: &Column, op: UnaryOp) -> ColumnOpAction {
    let n = col.len();
    let dtype = col.dtype();
    let numeric = matches!(dtype, DType::F64 | DType::F32 | DType::I64 | DType::I32);
    let same = || ColumnOpAction::Materialize { persistent: fixed_dense(dtype, n), transient: 0 };
    match op {
        // A bool is its own absolute value and rounding; text and datetime raise.
        UnaryOp::Abs | UnaryOp::Neg | UnaryOp::Round { .. } if numeric => same(),
        UnaryOp::Abs | UnaryOp::Neg | UnaryOp::Round { .. } => ColumnOpAction::ZeroCopy,
        // A complement keeps its operand's dtype under the same rule as `& | ^`.
        UnaryOp::Not => logical_output(dtype, Some(dtype), n),
        UnaryOp::CumSum | UnaryOp::CumProd => match dtype {
            DType::Bool => ColumnOpAction::Materialize {
                persistent: fixed_dense(DType::I64, n),
                transient: rows_of::<i64>(n),
            },
            // A floating cumsum runs one exact accumulator beside its output.
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_dense(dtype, n),
                transient: if op == UnaryOp::CumSum { crate::stats::sum_scratch_bytes(dtype, n) } else { 0 },
            },
            DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        UnaryOp::CumMax => plan_cum_extreme(col, true),
        UnaryOp::CumMin => plan_cum_extreme(col, false),
        UnaryOp::Clip { lower, upper } => match ClipBound::output_dtype(dtype, lower, upper) {
            None => ColumnOpAction::ZeroCopy,
            Some(out_dtype) => {
                let transient = if out_dtype == DType::F64 && dtype != DType::F64 { rows_of::<f64>(n) } else { 0 };
                ColumnOpAction::Materialize {
                    persistent: fixed_dense(out_dtype, n),
                    transient,
                }
            }
        },
        UnaryOp::Diff { n: step } => match dtype {
            DType::F64 | DType::F32 => same(),
            DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(dtype, n, step != 0 || col.has_missing()),
                transient: col.shift_buffer_kind(step).bytes(),
            },
            DType::Bool | DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        UnaryOp::Shift { n: step } => ColumnOpAction::Materialize {
            persistent: col.shift_buffer_kind(step),
            transient: 0,
        },
        UnaryOp::FillDir { forward } => {
            if !col.has_missing() {
                ColumnOpAction::ZeroCopy
            } else {
                ColumnOpAction::Materialize {
                    persistent: col.fill_dir_buffer_kind(forward),
                    transient: rows_of::<Option<usize>>(n),
                }
            }
        }
        UnaryOp::FillNa { value } => plan_fillna(col, value),
        // Ranks are float64. The present positions are sorted with a stable sort
        // whose merge scratch (at most one position per row) is released before
        // the ranks are written, so the peak is the positions beside the larger of
        // the two.
        UnaryOp::Rank { .. } => ColumnOpAction::Materialize {
            persistent: fixed_dense(DType::F64, n),
            transient: rows_of::<usize>(n),
        },
        UnaryOp::NaMask { .. } => ColumnOpAction::Materialize {
            persistent: fixed_dense(DType::Bool, n),
            transient: 0,
        },
    }
}

fn plan_fillna(col: &Column, value: f64) -> ColumnOpAction {
    let n = col.len();
    if !col.has_missing() {
        return ColumnOpAction::ZeroCopy;
    }
    let float = |transient| ColumnOpAction::Materialize { persistent: fixed_dense(DType::F64, n), transient };
    match col.dtype() {
        DType::F64 | DType::F32 => ColumnOpAction::Materialize { persistent: fixed_dense(col.dtype(), n), transient: 0 },
        DType::I64 if <i64 as crate::numeric::Numeric>::try_from_f64(value).is_some() => {
            ColumnOpAction::Materialize { persistent: fixed_dense(DType::I64, n), transient: 0 }
        }
        // A fractional fill first converts the column to float64.
        DType::I64 => float(rows_of::<f64>(n)),
        DType::I32 if <i32 as crate::numeric::Numeric>::try_from_f64(value).is_some() => {
            ColumnOpAction::Materialize { persistent: fixed_dense(DType::I32, n), transient: 0 }
        }
        DType::I32 => float(0),
        DType::Bool if value == 0.0 || value == 1.0 => {
            ColumnOpAction::Materialize { persistent: fixed_dense(DType::Bool, n), transient: 0 }
        }
        DType::Bool => float(rows_of::<f64>(n)),
        DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
    }
}

/// Arithmetic writes one output row per input row. An operand whose dtype is not the
/// computation dtype is converted into one row-sized buffer first (a cell converts
/// alone); a native operand is read in place.
fn plan_arith(col: &Column, op: ArithOp, rhs: OperandShape) -> ColumnOpAction {
    let n = col.len();
    let lhs = col.dtype();
    let numeric = |d: DType| d.is_numeric() || d == DType::Bool;
    if !numeric(lhs) || !numeric(rhs.dtype) {
        return ColumnOpAction::ZeroCopy;
    }
    let lhs_masked = !lhs.is_float() && col.has_missing();
    let masked = lhs_masked || rhs.masked;
    // `+ - *` share the one operand mask there is ([`Validity::and`](crate::Validity::and) with a dense
    // side); a new mask is built only to combine two column masks, or to mark
    // every row of a missing cell operand.
    let fresh = rhs.masked && (rhs.cell || lhs_masked);
    let converted = |target: DType| -> u128 {
        let bytes = fixed_dense(target, n).bytes();
        let lhs_bytes = if lhs == target { 0 } else { bytes };
        let rhs_bytes = if rhs.cell || rhs.dtype == target { 0 } else { bytes };
        lhs_bytes.saturating_add(rhs_bytes)
    };
    let both_bool = lhs == DType::Bool && rhs.dtype == DType::Bool;
    let same_float = lhs == rhs.dtype && matches!(lhs, DType::F64 | DType::F32);
    let output = |dtype: DType, masked: bool, transient: u128| ColumnOpAction::Materialize {
        persistent: fixed_maybe_masked(dtype, n, masked),
        transient,
    };
    match op {
        ArithOp::Bin(BinOp::Sub) if both_bool => ColumnOpAction::ZeroCopy,
        ArithOp::Div | ArithOp::FloorDiv if both_bool => ColumnOpAction::ZeroCopy,
        ArithOp::Bin(_) if same_float => output(lhs, false, 0),
        ArithOp::Bin(_) if both_bool => output(DType::Bool, fresh, 0),
        ArithOp::Bin(_) => match crate::numeric::binary_supertype(lhs, rhs.dtype) {
            st @ (DType::I64 | DType::I32) => output(st, fresh, converted(st)),
            _ => output(DType::F64, false, converted(DType::F64)),
        },
        ArithOp::Div if same_float => output(DType::F64, false, 0),
        ArithOp::Div => output(DType::F64, false, converted(DType::F64)),
        ArithOp::FloorDiv if lhs == DType::F64 && rhs.dtype == DType::F64 => output(DType::F64, false, 0),
        ArithOp::FloorDiv => match crate::numeric::binary_supertype(lhs, rhs.dtype) {
            // Exact integer division reads both operands as int64 values; a present
            // zero divisor instead promotes the whole result to float64.
            st @ (DType::I64 | DType::I32) if !rhs.zero_divisor => output(st, masked, converted(DType::I64)),
            _ => output(DType::F64, false, converted(DType::F64)),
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
    cast_layout(CastTarget::DType(target), col.dtype(), col.len()).for_column(col)
}

/// The destination layout known from the input declaration, including where
/// evidence about the input cells can refine its price.
#[derive(Clone, Copy)]
pub(super) enum CastLayout {
    Known(ColumnOpAction),
    Nullable { dtype: DType, rows: usize, check_before_read: bool },
    Text { rows: usize },
}

impl CastLayout {
    fn action(
        self,
        missing: impl FnOnce() -> bool,
        text: impl FnOnce() -> TextCastPrice,
    ) -> ColumnOpAction {
        match self {
            Self::Known(action) => action,
            Self::Nullable { dtype, rows, .. } => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(dtype, rows, missing()),
                transient: 0,
            },
            Self::Text { rows } => {
                let price = text();
                ColumnOpAction::Materialize {
                    persistent: BufferKind::StrColumn {
                        rows,
                        spare_rows: 0,
                        payload_bytes: price.payload_bytes,
                        spare_bytes: 0,
                        validity: if price.has_missing {
                            ValiditySpec::Bitmap { rows }
                        } else {
                            ValiditySpec::None
                        },
                    },
                    transient: 0,
                }
            }
        }
    }

    fn mandatory(self) -> ColumnOpAction {
        self.action(|| false, TextCastPrice::default)
    }

    /// The epoch-to-integer cast checks its destination before scanning for NaT.
    pub(super) fn pre_read_bytes(self) -> u128 {
        match self {
            Self::Nullable { check_before_read: true, .. } => self.mandatory().persistent_bytes(),
            _ => 0,
        }
    }

    /// Price the conditional bitmap or text payload only when the layout needs it.
    pub(super) fn for_column(self, col: &Column) -> ColumnOpAction {
        self.action(|| col.has_missing(), || col.text_cast_price())
    }
}

/// The common layout rule for built and unbuilt casts. The fallible entry points
/// check the declared dtype before refining this layout with values.
pub(super) fn cast_layout(target: CastTarget<'_>, dtype: DType, n: usize) -> CastLayout {
    let target = target.dtype();
    if dtype == target {
        return CastLayout::Known(ColumnOpAction::ZeroCopy);
    }
    let action = match (target, dtype) {
        (DType::Utf8, _) => return CastLayout::Text { rows: n },
        (DType::Datetime, _) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: 0,
        },
        (DType::F32 | DType::F64, DType::Datetime) => ColumnOpAction::ZeroCopy,
        // Text parses beside one flag per row marking the cells to parse.
        (DType::F32 | DType::F64, DType::Utf8) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: n as u128,
        },
        (DType::F32 | DType::F64, _) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: 0,
        },
        (DType::I64, DType::Datetime) => return CastLayout::Nullable { dtype: target, rows: n, check_before_read: true },
        // A float64 column truncates in place; a float32 one is widened once first.
        (DType::I64 | DType::I32, DType::F32 | DType::F64) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: if dtype == DType::F32 { rows_of::<f64>(n) } else { 0 },
        },
        // Integers parse as int64 values (narrowed after for int32) beside the flags.
        (DType::I64 | DType::I32, DType::Utf8) => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(target, n, true),
            transient: (n as u128).saturating_add(if target == DType::I32 { rows_of::<i64>(n) } else { 0 }),
        },
        (DType::I64 | DType::I32 | DType::Bool, DType::I64 | DType::I32 | DType::Bool) => ColumnOpAction::Materialize {
            persistent: fixed_dense(target, n),
            transient: 0,
        },
        (DType::Bool, DType::F32 | DType::F64) => {
            return CastLayout::Nullable { dtype: target, rows: n, check_before_read: false };
        }
        _ => ColumnOpAction::ZeroCopy,
    };
    CastLayout::Known(action)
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
/// built column's cast is planned by ([`cast_layout`]), from what is known before its
/// cells exist: its `rows`, its dtype when known — with none known, the most any
/// dtype's cast keeps and the most any needs meanwhile — and, for a cast to text, the
/// exact `text` its readable values format to ([`TextCastPrice`]). Without it any cell
/// may be missing, and each formats to the most text its dtype writes
/// ([`astype_str_cell_max`]), so the cast of the column once built never needs more.
pub fn plan_astype_unbuilt(dtype: Option<DType>, rows: usize, target: DType, text: Option<TextCastPrice>) -> ColumnOpAction {
    unbuilt_cast_layout(CastTarget::DType(target), dtype, rows, text)
}

fn unbuilt_cast_layout(
    target: CastTarget<'_>, dtype: Option<DType>, rows: usize, text: Option<TextCastPrice>,
) -> ColumnOpAction {
    let unbuilt = |dtype: DType| {
        cast_layout(target, dtype, rows).action(
            || text.is_none_or(|price| price.has_missing),
            || text.unwrap_or_else(|| TextCastPrice {
                payload_bytes: (rows as u128).saturating_mul(astype_str_cell_max(dtype)),
                has_missing: true,
            }),
        )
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
        Self::for_targets(cols, cols.iter().enumerate().map(|(pos, _)| (pos, op)), 0, role)
    }

    /// Plan applying `ops[pos]` to `cols[pos]`, one operation per column.
    pub fn for_ops(cols: &[Column], ops: &[ColumnOp], role: &'static str) -> Self {
        Self::for_targets(cols, ops.iter().copied().enumerate(), 0, role)
    }

    /// Plan one column operation of `rows` rows whose storage `action` the caller
    /// derived (a cast's checked action, [`CastTarget::action`]).
    pub(super) fn for_action(rows: usize, action: ColumnOpAction, role: &'static str) -> Self {
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut max_col_transient = 0u128;
        push_action(&mut plan, action, &mut max_col_transient);
        Self { plan, first_col_slot, base_bytes: 0, max_col_transient }
    }

    /// Plan casting columns not yet built, each `(dtype, rows, text)` of `columns` (its
    /// dtype when known, the exact text its readable values format to when read), to
    /// `target` — at the most their cast needs once they are built
    /// ([`plan_astype_unbuilt`]) — while `base_bytes` stay live: what admitting their
    /// cast before any of them is built is admitted at.
    pub fn for_astype_unbuilt(
        columns: &[(Option<DType>, usize, Option<TextCastPrice>)],
        target: DType,
        base_bytes: u128,
        role: &'static str,
    ) -> Self {
        let rows = columns.iter().map(|&(_, rows, _)| rows).max().unwrap_or(0);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut max_col_transient = 0u128;
        for &(dtype, rows, text) in columns {
            push_action(&mut plan, plan_astype_unbuilt(dtype, rows, target, text), &mut max_col_transient);
        }
        Self { plan, first_col_slot, base_bytes, max_col_transient }
    }

    /// Plan casting the columns named by `(pos, target)` in `cols`, each at the layout
    /// its checked action has ([`cast_layout`]): the caller checks every target first
    /// ([`CastTarget::check`]), as the frame cast does before admitting any column. A
    /// 4-slot stack cache prices an `Arc`-shared column under the same target once.
    pub fn for_astype(
        cols: &[Column],
        targets: &[(usize, CastTarget<'_>)],
        base_bytes: u128,
        role: &'static str,
    ) -> Self {
        let rows = cols.first().map_or(0, Column::len);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut cache: [Option<(ColumnIdentity, CastTarget<'_>, ColumnOpAction)>; 4] = [None; 4];
        let mut next_cache = 0usize;
        let mut max_col_transient = 0u128;
        for &(pos, target) in targets {
            let col = &cols[pos];
            let id = col.storage_identity();
            let action = match cache.iter().flatten().find(|(k, t, _)| *k == id && *t == target) {
                Some(&(_, _, cached)) => cached,
                None => {
                    let computed = cast_layout(target, col.dtype(), col.len()).for_column(col);
                    cache[next_cache] = Some((id, target, computed));
                    next_cache = (next_cache + 1) & 3;
                    computed
                }
            };
            push_action(&mut plan, action, &mut max_col_transient);
        }
        Self { plan, first_col_slot, base_bytes, max_col_transient }
    }

    /// One output slot per `(pos, op)` target, in order, beside `base_bytes` the
    /// caller holds. A 4-slot stack cache plans an `Arc`-shared column under the
    /// same operation once (every output is still billed).
    fn for_targets(
        cols: &[Column],
        targets: impl Iterator<Item = (usize, ColumnOp)>,
        base_bytes: u128,
        role: &'static str,
    ) -> Self {
        let rows = cols.first().map_or(0, Column::len);
        let mut plan = MaterializationPlan::new(role, rows);
        let first_col_slot = plan.next_slot();
        let mut cache: [Option<(ColumnIdentity, ColumnOp, ColumnOpAction)>; 4] = [None; 4];
        let mut next_cache = 0usize;
        let mut max_col_transient = 0u128;
        for (pos, op) in targets {
            let col = &cols[pos];
            let id = col.storage_identity();
            let action = if let Some((_, _, cached)) = cache.iter().flatten().find(|(k, o, _)| *k == id && *o == op) {
                *cached
            } else {
                let computed = plan_column_op(col, op);
                cache[next_cache] = Some((id, op, computed));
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
        self.record_output_beside(pos, input, None, output);
    }

    /// [`record_output`](Self::record_output) of a binary operation whose output
    /// may pass `operand`'s validity mask through instead of allocating one.
    pub(crate) fn record_output_beside(&mut self, pos: usize, input: &Column, operand: Option<&Column>, output: &Column) {
        let bytes = input.newly_allocated_bytes(operand, output);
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
