//! Unified column-operation materialization plans ([`ColumnOpPlan`]).

use crate::column::{CastTarget, Column, ColumnValues};
use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::{AdmittedWorkspace, MemoryBudget, MemoryReservation};
use super::{BinOp, ClipBound};
use crate::stats::RankMethod;
use crate::ReductionOptions;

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
    Rank { method: RankMethod, ascending: bool, pct: bool },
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
    /// Linear interpolation of the missing float64 rows.
    Interpolate,
    IsIn,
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
            Self::Unary(UnaryOp::FillDir { .. }) => "filled values",
            Self::Unary(UnaryOp::Rank { .. }) => "ranked values",
            Self::Unary(UnaryOp::NaMask { .. }) => "missing-mask values",
            Self::Arith { .. } => "arithmetic values",
            Self::Compare => "compared values",
            Self::Interpolate => "interpolated values",
            Self::IsIn => "membership values",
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
        persistent: u128,
        transient: u128,
    },
}

impl ColumnOpAction {
    /// Persistent bytes billed for this column action (`0` for [`Self::ZeroCopy`]).
    #[inline]
    pub const fn persistent_bytes(self) -> u128 {
        match self {
            Self::ZeroCopy => 0,
            Self::Materialize { persistent, .. } => persistent,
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

#[inline]
fn fixed_dense(dtype: DType, rows: usize) -> u128 {
    super::selection::storage_bytes(dtype, rows, false, 0)
}

#[inline]
pub(super) fn fixed_maybe_masked(dtype: DType, rows: usize, masked: bool) -> u128 {
    super::selection::storage_bytes(dtype, rows, masked && rows > 0, 0)
}

/// The storage casting `rows` values of `dtype` (`None`: known only once built) to
/// `target` writes, after the cast's own dtype rule ([`CastTarget::check`]) accepted
/// the dtype — the one checked layout of a cast planned before its input exists, a
/// `pandas.to_datetime` ingestion ([`CastTarget::Ingest`]) included. The price includes
/// a new validity bitmap when ingestion can turn a source value into NA.
pub fn plan_cast_unbuilt(target: CastTarget<'_>, dtype: Option<DType>, rows: usize) -> Result<ColumnOpAction> {
    if let Some(dtype) = dtype {
        target.check(dtype)?;
    } else if target.dtype() == DType::Datetime {
        target.check(DType::Utf8)?;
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
        ColumnOp::Interpolate => {
            if col.require_numeric().is_ok() {
                ColumnOpAction::Materialize {
                    persistent: fixed_maybe_masked(DType::F64, n, col.has_missing()),
                    transient: 0,
                }
            } else {
                ColumnOpAction::ZeroCopy
            }
        }
        ColumnOp::Compare | ColumnOp::IsIn => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(DType::Bool, n, op == ColumnOp::Compare),
            transient: 0,
        },
        // Price values and validity in the admitted dtype, with one scratch
        // presence flag per row. Refused pairs have no result to price.
        ColumnOp::Logical { rhs } => logical_output(dtype, rhs, n),
        ColumnOp::Replace { matched, payload, missing } => plan_replace(col, matched, payload, missing),
    }
}

// These layouts scan cells to refine their price. Use the same fixed storage
// and temporary buffers to reject an impossible operation before refinement.
pub(crate) fn scan_lower_bound(col: &Column, op: ColumnOp) -> Option<ColumnOpAction> {
    let dtype = col.dtype();
    let rows = col.len();
    match op {
        ColumnOp::Unary(UnaryOp::CumMin | UnaryOp::CumMax) => {
            Some(ColumnOpAction::Materialize {
                persistent: col.cumulative_extreme_lower_bytes(ReductionOptions::default()),
                transient: 0,
            })
        }
        ColumnOp::Unary(UnaryOp::FillDir { .. }) if dtype == DType::Utf8 && col.has_missing() => {
            Some(ColumnOpAction::Materialize {
                persistent: super::selection::storage_bytes(dtype, rows, false, 0),
                transient: rows_of::<Option<usize>>(rows),
            })
        }
        ColumnOp::Unary(UnaryOp::Shift { n }) if dtype == DType::Utf8 => {
            Some(ColumnOpAction::Materialize {
                persistent: super::selection::storage_bytes(dtype, rows, n != 0 || col.has_missing(), 0),
                transient: 0,
            })
        }
        _ => None,
    }
}


/// A replacement copies the column once (copy-on-write of the shared values) and
/// writes the matched rows, listed in one exactly sized position buffer; text is
/// rebuilt from one borrowed cell per row.
pub(super) fn plan_replace(col: &Column, matched: usize, payload: u128, missing: bool) -> ColumnOpAction {
    let n = col.len();
    if matched == 0 {
        return ColumnOpAction::ZeroCopy;
    }
    let positions = rows_of::<usize>(matched);
    let masked = col.has_missing() || missing;
    match col.dtype() {
        DType::Utf8 => ColumnOpAction::Materialize {
            persistent: super::selection::storage_bytes(DType::Utf8, n, masked, payload),
            transient: positions.saturating_add(rows_of::<(&str, bool)>(n)),
        },
        dtype => ColumnOpAction::Materialize {
            persistent: fixed_maybe_masked(dtype, n, masked),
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
                persistent: fixed_maybe_masked(DType::I64, n, col.has_missing()),
                transient: if col.has_missing() { 0 } else { rows_of::<i64>(n) },
            },
            // A floating cumsum runs one exact accumulator beside its output.
            DType::F64 | DType::F32 | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(dtype, n, col.has_missing()),
                transient: if op == UnaryOp::CumSum { crate::stats::sum_scratch_bytes(dtype, n) } else { 0 },
            },
            DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        UnaryOp::CumMax => plan_cum_extreme(col, true, ReductionOptions::default()),
        UnaryOp::CumMin => plan_cum_extreme(col, false, ReductionOptions::default()),
        UnaryOp::Clip { lower, upper } => match ClipBound::output_dtype(dtype, lower, upper) {
            None => ColumnOpAction::ZeroCopy,
            Some(out_dtype) => {
                ColumnOpAction::Materialize {
                    persistent: fixed_dense(out_dtype, n),
                    transient: 0,
                }
            }
        },
        UnaryOp::Diff { n: step } => match dtype {
            DType::F64 | DType::F32 | DType::Bool | DType::I64 | DType::I32 => ColumnOpAction::Materialize {
                persistent: fixed_maybe_masked(dtype, n, step != 0 || col.has_missing()),
                transient: if matches!(dtype, DType::I32 | DType::I64) { shift_bytes(col, step) } else { 0 },
            },
            DType::Utf8 | DType::Datetime => ColumnOpAction::ZeroCopy,
        },
        UnaryOp::Shift { n: step } => ColumnOpAction::Materialize {
            persistent: shift_bytes(col, step),
            transient: 0,
        },
        UnaryOp::FillDir { forward } => {
            if !col.has_missing() {
                ColumnOpAction::ZeroCopy
            } else {
                ColumnOpAction::Materialize {
                    persistent: fill_dir_bytes(col, forward),
                    transient: rows_of::<Option<usize>>(n),
                }
            }
        }
        // Position breaks ties during the in-place sort.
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

pub(super) enum ArithmeticMode {
    Column { zero_divisor: bool },
    Float64,
}

pub(super) fn arithmetic_dtype(lhs: DType, rhs: DType, op: ArithOp, mode: ArithmeticMode) -> Option<DType> {
    let numeric = |d: DType| d.is_numeric() || d == DType::Bool;
    if !numeric(lhs) || !numeric(rhs) {
        return None;
    }
    let zero_divisor = match mode {
        ArithmeticMode::Column { zero_divisor } => zero_divisor,
        ArithmeticMode::Float64 => return Some(DType::F64),
    };
    if lhs == DType::Bool && rhs == DType::Bool {
        return match op {
            ArithOp::Bin(BinOp::Add | BinOp::Mul) => Some(DType::Bool),
            _ => None,
        };
    }
    let common = crate::numeric::binary_supertype(lhs, rhs);
    Some(match op {
        ArithOp::Bin(_) => common,
        ArithOp::FloorDiv if !zero_divisor && matches!(common, DType::I32 | DType::I64) => common,
        _ => DType::F64,
    })
}

/// Budget one output row per input row and one conversion per non-native operand.
fn plan_arith(col: &Column, op: ArithOp, rhs: OperandShape) -> ColumnOpAction {
    let n = col.len();
    let lhs = col.dtype();
    let mode = ArithmeticMode::Column { zero_divisor: rhs.zero_divisor };
    let Some(dtype) = arithmetic_dtype(lhs, rhs.dtype, op, mode) else {
        return ColumnOpAction::ZeroCopy;
    };
    if rhs.masked && rhs.cell {
        return ColumnOpAction::Materialize {
            persistent: super::capacity::na_storage_bytes(dtype, n),
            transient: 0,
        };
    }
    let fresh_mask = col.has_missing() && rhs.masked;
    let input_dtype = match (op, dtype) {
        (ArithOp::FloorDiv, DType::I32 | DType::I64) => DType::I64,
        (ArithOp::Div, DType::F64) if lhs == DType::F32 && rhs.dtype == DType::F32 => DType::F32,
        _ => dtype,
    };
    let bytes = fixed_dense(input_dtype, n);
    let lhs_conversion = if lhs == input_dtype { 0 } else { bytes };
    let rhs_conversion = if rhs.cell || rhs.dtype == input_dtype { 0 } else { bytes };
    ColumnOpAction::Materialize {
        persistent: fixed_maybe_masked(dtype, n, fresh_mask),
        transient: lhs_conversion.saturating_add(rhs_conversion),
    }
}

fn plan_cum_extreme(col: &Column, want_max: bool, options: ReductionOptions) -> ColumnOpAction {
    ColumnOpAction::Materialize {
        persistent: col.cum_extreme_bytes(want_max, options),
        transient: 0,
    }
}

fn shift_bytes(col: &Column, n: isize) -> u128 {
    let len = col.len();
    let masked = n != 0 || col.has_missing();
    match &col.data {
        ColumnValues::Str(b) => {
            let (off, _) = b.buffers();
            let off = off.as_slice();
            let data = if n >= 0 {
                let k = (n as usize).min(len);
                (off[len - k] - off[0]) as u128
            } else {
                let k = n.unsigned_abs().min(len);
                (off[len] - off[k]) as u128
            };
            super::selection::storage_bytes(DType::Utf8, len, masked, data)
        }
        _ => super::selection::storage_bytes(col.dtype(), len, masked, 0),
    }
}

fn fill_dir_bytes(col: &Column, forward: bool) -> u128 {
    if !col.has_missing() {
        return 0;
    }
    let len = col.len();
    match &col.data {
        ColumnValues::Str(b) => {
            let v = col.validity();
            let mut last_len = 0u128;
            let mut data = 0u128;
            for k in 0..len {
                let i = if forward { k } else { len - 1 - k };
                if v.is_valid(i) {
                    last_len = b.get(i).len() as u128;
                }
                data = data.saturating_add(last_len);
            }
            let has_out_nulls = len > 0 && !v.is_valid(if forward { 0 } else { len - 1 });
            super::selection::storage_bytes(DType::Utf8, len, has_out_nulls, data)
        }
        _ => super::selection::storage_bytes(col.dtype(), len, true, 0),
    }
}

mod layout;
pub use layout::plan_astype_unbuilt;
pub(super) use layout::cast_layout;
pub(super) use layout::astype_str_cell_max;
use layout::unbuilt_cast_layout;

/// Multi-column materialization plan for a frame-level column operation.
pub struct ColumnOpPlan {
    role: &'static str,
    rows: usize,
    persistent: u128,
    max_col_transient: u128,
}

/// Admitted token produced by [`ColumnOpPlan::admit`]; holds the preflight
/// reservation until the operation completes or rolls back.
pub struct AdmittedColumnOps {
    _reservation: Option<MemoryReservation>,
}

impl ColumnOpPlan {
    /// Plan a fixed-width operation that creates one column from row values.
    pub fn for_fixed_output(dtype: DType, rows: usize, nullable: bool, role: &'static str) -> Self {
        Self {
            role,
            rows,
            persistent: fixed_maybe_masked(dtype, rows, nullable),
            max_col_transient: 0,
        }
    }

    /// Plan applying one uniform [`ColumnOp`] across every column in `cols`.
    pub fn for_columns(cols: &[Column], op: ColumnOp, role: &'static str) -> Self {
        Self::for_targets(cols, cols.iter().enumerate().map(|(pos, _)| (pos, op)), plan_column_op, role)
    }

    /// Plan applying `ops[pos]` to `cols[pos]`, one operation per column.
    pub fn for_ops(cols: &[Column], ops: &[ColumnOp], role: &'static str) -> Self {
        Self::for_targets(cols, ops.iter().copied().enumerate(), plan_column_op, role)
    }

    /// Quote cumulative min/max across columns under the supplied participation rules.
    /// Check the mandatory output of all columns before inspecting any payload.
    pub fn for_cumulative_extremes(
        cols: &[Column], want_max: bool, options: ReductionOptions, budget: &MemoryBudget, role: &'static str,
    ) -> Result<Self> {
        let rows = cols.first().map_or(0, Column::len);
        let lower = cols.iter().fold(0u128, |bytes, col| {
            bytes.saturating_add(col.cumulative_extreme_lower_bytes(options))
        });
        budget.check_transient(rows, lower, role)?;
        let targets = cols.iter().enumerate().map(|(pos, _)| (pos, want_max));
        Ok(Self::for_targets(cols, targets, |col, want_max| plan_cum_extreme(col, want_max, options), role))
    }

    fn for_targets<O: Copy + PartialEq>(
        cols: &[Column],
        targets: impl Iterator<Item = (usize, O)>,
        quote: impl Fn(&Column, O) -> ColumnOpAction,
        role: &'static str,
    ) -> Self {
        let rows = cols.first().map_or(0, Column::len);
        let mut cache = super::capacity::IdentityCache::new();
        let mut persistent = 0u128;
        let mut max_col_transient = 0u128;
        for (pos, op) in targets {
            let col = &cols[pos];
            let action = cache.get_or_insert((col.storage_identity(), op), || quote(col, op));
            persistent = persistent.saturating_add(action.persistent_bytes());
            max_col_transient = max_col_transient.max(action.transient_bytes());
        }
        Self { role, rows, persistent, max_col_transient }
    }

    /// Persistent output bytes billed across all planned columns.
    #[inline]
    pub fn persistent_bytes(&self) -> u128 {
        self.persistent
    }

    /// Peak bytes required (`persistent_bytes + max_col_transient`).
    #[inline]
    pub fn peak_bytes(&self) -> u128 {
        self.persistent.saturating_add(self.max_col_transient)
    }

    /// Admit this plan against `scope`, returning an [`AdmittedColumnOps`] token.
    pub fn admit(self, scope: &mut crate::BudgetScope<'_>) -> Result<AdmittedColumnOps> {
        let peak = self.peak_bytes();
        if peak == 0 {
            return Ok(AdmittedColumnOps { _reservation: None });
        }
        if scope.is_ephemeral() {
            scope.check_transient(self.rows, peak, self.role)?;
            return Ok(AdmittedColumnOps { _reservation: None });
        }
        let reservation = scope.workspace(self.role).reserve(self.rows, peak)?;
        Ok(AdmittedColumnOps { _reservation: Some(reservation) })
    }

    /// Execute a column operation using storage admitted by its enclosing operation.
    pub fn admit_in_workspace(self, workspace: &AdmittedWorkspace, _live_bytes: u128) -> Result<AdmittedColumnOps> {
        let peak = self.peak_bytes();
        if peak == 0 {
            return Ok(AdmittedColumnOps { _reservation: None });
        }
        let reservation = workspace.with_role(self.role).reserve(self.rows, peak)?;
        Ok(AdmittedColumnOps { _reservation: Some(reservation) })
    }
}

impl AdmittedColumnOps {
    /// Record one produced output column.
    #[inline]
    pub fn record_output(&mut self, _pos: usize, _input: &Column, _output: &Column) {}

    pub(crate) fn record_output_beside(
        &mut self, _pos: usize, _input: &Column, _operand: Option<&Column>, _output: &Column,
    ) {}

    /// Complete the operation and release the preflight reservation.
    #[inline]
    pub fn finish(self) {}
}

#[cfg(test)]
mod tests {
    use super::layout::astype_str_cell_max;
    use crate::{Column, DType};

    fn patterns(count: usize) -> impl Iterator<Item = u64> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        std::iter::repeat_with(move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        })
        .take(count)
    }

    fn text(col: Column) -> u128 {
        col.text_cast_price().payload_bytes
    }

    #[test]
    fn a_cell_formats_to_at_most_the_widest_text_of_its_dtype() {
        assert_eq!(text(Column::f64(vec![-5e-324])), astype_str_cell_max(DType::F64));
        assert_eq!(text(Column::f64(vec![-2.225_073_858_507_201_4e-308])), astype_str_cell_max(DType::F64));
        assert_eq!(text(Column::f32(vec![-1e-45])), astype_str_cell_max(DType::F32));
        assert_eq!(text(Column::i64(vec![i64::MIN])), astype_str_cell_max(DType::I64));
        assert_eq!(text(Column::i32(vec![i32::MIN])), astype_str_cell_max(DType::I32));
        assert_eq!(text(Column::bool(vec![false])), astype_str_cell_max(DType::Bool));
        assert_eq!(text(Column::datetime(vec![i64::MAX]).unwrap()), astype_str_cell_max(DType::Datetime));
        assert_eq!(astype_str_cell_max(DType::Utf8), 0);
        for extreme in [f64::MAX, f64::MIN, f64::MIN_POSITIVE, -f64::MIN_POSITIVE, f64::EPSILON] {
            assert!(text(Column::f64(vec![extreme])) <= astype_str_cell_max(DType::F64), "{extreme}");
        }
        for extreme in [f32::MAX, f32::MIN, f32::MIN_POSITIVE, -f32::MIN_POSITIVE] {
            assert!(text(Column::f32(vec![extreme])) <= astype_str_cell_max(DType::F32), "{extreme}");
        }
        for bits in patterns(100_000) {
            let wide = f64::from_bits(bits);
            assert!(text(Column::f64(vec![wide])) <= astype_str_cell_max(DType::F64), "{wide:e}");
            let narrow = f32::from_bits(bits as u32);
            assert!(text(Column::f32(vec![narrow])) <= astype_str_cell_max(DType::F32), "{narrow:e}");
            let instant = bits as i64;
            assert!(text(Column::datetime(vec![instant]).unwrap()) <= astype_str_cell_max(DType::Datetime), "{instant}");
        }
    }
}
