//! Column: a single typed, contiguous buffer.
//!
//! Each variant holds its buffer as a view of a shared allocation, so a `Column` —
//! and the `DataFrame` / `Series` that contain it — is cheap to clone: cloning
//! shares the buffer (an O(1) refcount bump, not an O(n) copy) and keeps the rows of
//! its moment. `append` grows the buffer in place past every other view, and a write
//! copies first only when another view (a `Series`, a zero-copy export) can read the
//! written rows (see [`crate::buffer`]). Each dtype carries its validity alongside
//! its values.

use std::cmp::Ordering;

use crate::buffer::Buffer;
use crate::strbuf::StrBuffer;
use crate::datetime;
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::missing::{FloatFacts, InputFact};
use crate::numeric::{
    binary_supertype, cmp_i64_f64, f64_to_f32_in_range, fits, i64_to_f32_exact, i64_to_f64_exact,
    in_f64_domain, outside_f64_domain, overflow, Numeric,
};
use crate::stats;
use crate::validity::Validity;
use crate::MemoryBudget;

/// Run a numeric kernel over a column's element type, monomorphised per dtype
/// (`F64` / `I64`) with no f64 round-trip. `$slice` is bound to the typed slice;
/// `$body` must produce a `Column` (via [`Numeric::into_column`]). `Bool` is
/// handled per-op by the caller (pandas treats it inconsistently — `cumsum -> int`
/// but `abs/cummax -> bool`); a `Bool` / `Str` / `Datetime` column here is an error.
macro_rules! numeric_dispatch {
    ($col:expr, $slice:ident => $body:expr) => {
        match $col {
            Column { data: ColumnData::F64(buf, _) } => {
                let $slice: &[f64] = buf.as_slice();
                Ok($body)
            }
            Column { data: ColumnData::F32(buf, _) } => {
                let $slice: &[f32] = buf.as_slice();
                Ok($body)
            }
            Column { data: ColumnData::I64(buf, _) } => {
                let $slice: &[i64] = buf.as_slice();
                Ok($body)
            }
            Column { data: ColumnData::I32(buf, _) } => {
                let $slice: &[i32] = buf.as_slice();
                Ok($body)
            }
            other => Err(VolasError::DType(format!(
                "expected a numeric column, got {}",
                other.dtype()
            ))),
        }
    };
}

/// A typed, contiguous column of values. The value buffer is a [`Buffer`] —
/// owned (`Arc`-shared, cheap clone, copy-on-write mutation) or a zero-copy borrow
/// of foreign (Arrow / NumPy) memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub(crate) data: ColumnData,
}

/// Representable row extent inherited from physical Rust column storage.
/// Only Column constructs this fact; arbitrary nominal heights remain checked.
#[derive(Clone, Copy)]
pub(crate) struct ColumnExtent { len: usize }
impl ColumnExtent {
    pub(crate) fn len(self) -> usize { self.len }
}

pub(crate) struct WholeColumn<'a>(&'a Column);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ColumnData {
    /// 64-bit floats and their validity.
    F64(Buffer<f64>, Validity),
    /// 32-bit floats (narrow storage) and their validity.
    F32(Buffer<f32>, Validity),
    /// Booleans (comparison / signal results); `Validity` marks missing cells.
    Bool(Buffer<bool>, Validity),
    /// 64-bit signed integers; `Validity` marks missing cells.
    I64(Buffer<i64>, Validity),
    /// 32-bit signed integers (narrow storage); `Validity` marks missing cells.
    I32(Buffer<i32>, Validity),
    /// UTF-8 strings; `Validity` marks missing cells.
    Str(StrBuffer, Validity),
    /// Epoch nanoseconds (UTC-naive) and their validity.
    Datetime(Buffer<i64>, Validity),
}

/// The result of a dtype-preserving scalar reduction ([`Column::sum`] etc.),
/// carrying the value in its pandas result dtype so the binding can box it as the
/// matching numpy scalar (`np.int64` / `np.float64` / `np.bool_`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    /// A float64 result (`mean`, an f64 column's `sum`/`min`/`max`, …).
    F64(f64),
    /// A float32 result (an f32 column's `sum`/`min`/`max`).
    F32(f32),
    /// An int64 result (an i64/bool column's `sum`/`prod`, an i64 `min`/`max`).
    I64(i64),
    /// An int32 result (an i32 column's `sum`/`prod`/`min`/`max`).
    I32(i32),
    /// A boolean result (a bool column's `min`/`max`).
    Bool(bool),
    /// A missing result with its dtype.
    NA(DType),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellKey<'a> {
    Int(i64),
    Float(u64),
    Bool(bool),
    Str(&'a str),
    Datetime(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement {
    First,
    Last,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SortOptions {
    pub ascending: bool,
    pub na_position: Placement,
    pub nan_position: Placement,
}

impl Default for SortOptions {
    fn default() -> Self {
        Self { ascending: true, na_position: Placement::Last, nan_position: Placement::Last }
    }
}

fn float_key(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

/// A dtype-preserving binary arithmetic op for [`Column::binary`] (pandas
/// `+ - *`). True division is always float, so it is [`Column::div`], not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
}

/// A three-valued logical op for [`Column::logical`] (pandas `&` / `|` / `^` on
/// bool columns, Kleene semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    /// Logical AND (a present `false` short-circuits to `false`).
    And,
    /// Logical OR (a present `true` short-circuits to `true`).
    Or,
    /// Logical XOR (missing if either operand is missing).
    Xor,
}

/// An element-wise comparison op for [`Column::compare`] (pandas `== != < <= > >=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// IEEE comparison of valid inputs. Only `!=` holds when their order is undefined.
    #[inline]
    fn matches_optional(self, o: Option<Ordering>) -> bool {
        o.map_or(self == CmpOp::Ne, |o| self.matches(o))
    }

    /// Whether `ordering` (the result of comparing two **present** values)
    /// satisfies this op.
    pub fn matches(self, o: Ordering) -> bool {
        match self {
            CmpOp::Eq => o == Ordering::Equal,
            CmpOp::Ne => o != Ordering::Equal,
            CmpOp::Lt => o == Ordering::Less,
            CmpOp::Le => o != Ordering::Greater,
            CmpOp::Gt => o == Ordering::Greater,
            CmpOp::Ge => o != Ordering::Less,
        }
    }
}

mod view;
pub use view::ColumnView;
mod build;
mod cast;
pub use cast::{CastTarget, DatetimeParseErrors, LosslessCast};
mod text_price;
pub use text_price::{text_cast_price, TextCastCell, TextCastPrice};
pub(crate) mod fold;
pub use fold::CombineOp;
mod groups;
pub use groups::{FoldPlan, RowGroups};
mod export;
pub use export::{ColumnBorrowExport, ColumnExport, F64Export};
mod write;
pub use write::{FoldCell, Reduction, ReductionRows};
mod ops;
pub use ops::arith_f64;
mod gather;
pub(crate) mod join;
mod order;
pub(crate) mod reduce;
pub mod selection;
mod transform;
pub use transform::{neg_numeric, ClipBound};
mod admitted;
pub use admitted::Operand;
mod replace;
pub use replace::CellReplacement;
mod pair;
use pair::{CellSide, Pair};

impl Column {
    pub fn f64_with(values: Vec<f64>, validity: Validity) -> Result<Self> {
        Self::from_f64_buffer(Buffer::from_vec(values), validity)
    }

    pub fn f32_with(values: Vec<f32>, validity: Validity) -> Result<Self> {
        Self::from_f32_buffer(Buffer::from_vec(values), validity)
    }

    pub fn datetime_with(values: Vec<i64>, validity: Validity) -> Result<Self> {
        Self::from_datetime_buffer(Buffer::from_vec(values), validity)
    }

    pub fn numeric_scalar_at(&self, row: usize) -> Result<Scalar> {
        if row >= self.len() {
            return Err(VolasError::Index(format!("row {row} out of bounds for length {}", self.len())));
        }
        if !self.dtype().is_numeric() && self.dtype() != DType::Bool {
            return Err(VolasError::DType(format!("expected a numeric column, got {}", self.dtype())));
        }
        if !self.is_valid_in_bounds(row) {
            return Ok(Scalar::NA(self.dtype()));
        }
        Ok(match &self.data {
            ColumnData::F64(v, _) => Scalar::F64(v[row]),
            ColumnData::F32(v, _) => Scalar::F32(v[row]),
            ColumnData::I64(v, _) => Scalar::I64(v[row]),
            ColumnData::I32(v, _) => Scalar::I32(v[row]),
            ColumnData::Bool(v, _) => Scalar::Bool(v[row]),
            _ => unreachable!(),
        })
    }

    pub fn valid_float_facts(&self) -> FloatFacts {
        match &self.data {
            ColumnData::F64(v, valid) => v.valid_float_facts(valid).float_facts(),
            ColumnData::F32(v, valid) => v.valid_float_facts(valid).float_facts(),
            _ => FloatFacts { has_nan: false, has_infinity: false },
        }
    }

    pub fn cell_key(&self, row: usize) -> Option<CellKey<'_>> {
        if !self.is_valid(row) {
            return None;
        }
        Some(match &self.data {
            ColumnData::F64(v, _) => CellKey::Float(float_key(v[row])),
            ColumnData::F32(v, _) => CellKey::Float(float_key(f64::from(v[row]))),
            ColumnData::I64(v, _) => CellKey::Int(v[row]),
            ColumnData::I32(v, _) => CellKey::Int(i64::from(v[row])),
            ColumnData::Bool(v, _) => CellKey::Bool(v[row]),
            ColumnData::Str(v, _) => CellKey::Str(v.get(row)),
            ColumnData::Datetime(v, _) => CellKey::Datetime(v[row]),
        })
    }

    /// The key for membership tests, sharing exact integer keys across numeric widths and Bool.
    pub fn membership_key(&self, row: usize) -> Option<CellKey<'_>> {
        Some(match self.cell_key(row)? {
            CellKey::Bool(value) => CellKey::Int(i64::from(value)),
            key @ CellKey::Float(bits) => i64::try_from_f64(f64::from_bits(bits)).map_or(key, CellKey::Int),
            key => key,
        })
    }

    pub fn true_positions(&self, budget: &mut MemoryBudget) -> Result<Vec<usize>> {
        if self.dtype() != DType::Bool {
            return Err(VolasError::DType("filter requires a Boolean column".into()));
        }
        let count = (0..self.len()).filter(|&row| self.truth_at(row) == Some(true)).count();
        let (plan, slot) = crate::MaterializationPlan::single(
            "true positions", count, crate::BufferKind::RawWords { count, elem_bytes: size_of::<usize>() },
        );
        let mut admitted = plan.admit(budget)?;
        let mut out = admitted.alloc_vec(slot, count)?;
        out.extend((0..self.len()).filter(|&row| self.truth_at(row) == Some(true)));
        admitted.finish();
        Ok(out)
    }

    pub fn isnan_in_budget(&self, budget: &mut MemoryBudget) -> Result<Column> {
        self.admitted(ColumnOp::IsIn, budget, |col| {
            Ok(Column::bool((0..col.len()).map(|row| col.valid_float_at(row).is_some_and(f64::is_nan)).collect()))
        })
    }

    pub fn isfinite_in_budget(&self, budget: &mut MemoryBudget) -> Result<Column> {
        self.admitted(ColumnOp::IsIn, budget, |col| {
            Ok(Column::bool((0..col.len()).map(|row| {
                col.is_valid_in_bounds(row) && col.valid_float_at(row).is_none_or(f64::is_finite)
            }).collect()))
        })
    }

    pub fn drop_nans_in_budget(&self, budget: &mut MemoryBudget) -> Result<Column> {
        if !self.dtype().is_float() || !self.has_nan() {
            return Ok(self.clone());
        }
        let is_kept = |row| !self.valid_float_at(row).is_some_and(f64::is_nan);
        let rows = (0..self.len()).filter(|&row| is_kept(row)).count();
        let positions = crate::BufferKind::RawWords { count: rows, elem_bytes: size_of::<usize>() };
        let kind = crate::BufferKind::FixedColumn {
            dtype: self.dtype(), rows, spare: 0,
            validity: if self.has_missing() { crate::ValiditySpec::Bitmap { rows } } else { crate::ValiditySpec::None },
        };
        let mut plan = crate::MaterializationPlan::new("drop NaN values", rows);
        let out = plan.push(kind, crate::SharingMode::Owned, crate::Lifetime::Persistent);
        let indices = plan.push(positions, crate::SharingMode::Owned, crate::Lifetime::Transient { stage: 0 });
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut kept = admitted.alloc_vec(indices, rows)?;
        kept.extend((0..self.len()).filter(|&row| is_kept(row)));
        let result = self.gather_admitted(kept.iter().copied(), 0, 0, &mut admitted, out)?;
        admitted.finish();
        scope.commit();
        Ok(result)
    }

    pub fn na_count(&self) -> usize {
        self.null_count()
    }

    pub fn nan_count(&self) -> usize {
        if !self.dtype().is_float() {
            return 0;
        }
        (0..self.len()).filter(|&row| self.valid_float_at(row).is_some_and(f64::is_nan)).count()
    }

    pub(crate) fn extent(&self) -> ColumnExtent { ColumnExtent { len: self.len() } }

    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Column { data: ColumnData::F64(v, _) } => v.len(),
            Column { data: ColumnData::F32(v, _) } => v.len(),
            Column { data: ColumnData::Bool(v, _) } => v.len(),
            Column { data: ColumnData::I64(v, _) } => v.len(),
            Column { data: ColumnData::I32(v, _) } => v.len(),
            Column { data: ColumnData::Str(v, _) } => v.len(),
            Column { data: ColumnData::Datetime(v, _) } => v.len(),
        }
    }

    /// Whether the column has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The logical dtype of the column.
    pub fn dtype(&self) -> DType {
        match self {
            Column { data: ColumnData::F64(_, _) } => DType::F64,
            Column { data: ColumnData::F32(_, _) } => DType::F32,
            Column { data: ColumnData::Bool(_, _) } => DType::Bool,
            Column { data: ColumnData::I64(_, _) } => DType::I64,
            Column { data: ColumnData::I32(_, _) } => DType::I32,
            Column { data: ColumnData::Str(_, _) } => DType::Utf8,
            Column { data: ColumnData::Datetime(_, _) } => DType::Datetime,
        }
    }

    /// Whether the value at `row` is present.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.len()`.
    pub fn is_valid(&self, row: usize) -> bool {
        assert!(row < self.len(), "column row index {row} out of bounds for length {}", self.len());
        self.is_valid_in_bounds(row)
    }

    #[inline]
    pub(crate) fn is_valid_in_bounds(&self, i: usize) -> bool {
        self.validity().is_valid_in_bounds(i)
    }

    /// A dense mask that marks each present cell when `present` is true, or
    /// each missing cell otherwise. Dispatch on the storage once for the column.
    pub fn validity_mask(&self, present: bool) -> Vec<bool> {
        let validity = self.validity();
        (0..self.len()).map(|i| validity.is_valid_in_bounds(i) == present).collect()
    }

    /// Read cell `i` of an integer-like column (int / bool / datetime) as its exact
    /// `i64`, ignoring validity (callers check presence first). A float has no
    /// exact integer reading — it converts through
    /// [`convert_lossless`](Self::convert_lossless) — and a str none at all, so
    /// callers only reach this for integer-like columns.
    pub(crate) fn get_i64(&self, i: usize) -> i64 {
        match self {
            Column { data: ColumnData::I64(v, _) } => v[i],
            Column { data: ColumnData::I32(v, _) } => v[i] as i64,
            Column { data: ColumnData::Datetime(v, _) } => v[i],
            Column { data: ColumnData::Bool(v, _) } => v[i] as i64,
            Column { data: ColumnData::F64(_, _) } | Column { data: ColumnData::F32(_, _) } | Column { data: ColumnData::Str(..) } => {
                unreachable!("an integer reading of a {} cell", self.dtype()) // LCOV_EXCL_LINE
            }
        }
    }

    /// Debug-build layout check of a nullable column's validity against its values
    /// (compiled out of release builds; see [`Validity::debug_check`]).
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check(&self, name: &str) {
        self.validity().debug_check(self.len(), name);
    }

    /// Count of missing (`volas.NA`) values.
    pub fn null_count(&self) -> usize {
        self.validity().null_count()
    }

    /// Whether the column has any missing cells.
    pub fn has_missing(&self) -> bool {
        self.validity().has_nulls()
    }

    fn with_validity(self, validity: Validity) -> Column {
        let data = match self.data {
            ColumnData::F64(v, _) => ColumnData::F64(v, validity),
            ColumnData::F32(v, _) => ColumnData::F32(v, validity),
            ColumnData::I64(v, _) => ColumnData::I64(v, validity),
            ColumnData::I32(v, _) => ColumnData::I32(v, validity),
            ColumnData::Bool(v, _) => ColumnData::Bool(v, validity),
            ColumnData::Str(v, _) => ColumnData::Str(v, validity),
            ColumnData::Datetime(v, _) => ColumnData::Datetime(v, validity),
        };
        Column { data }
    }

    /// The validity of the column's rows.
    pub fn validity(&self) -> &Validity {
        match &self.data {
            ColumnData::F64(_, val) | ColumnData::F32(_, val) | ColumnData::Datetime(_, val)
            | ColumnData::Bool(_, val) | ColumnData::I64(_, val) | ColumnData::I32(_, val)
            | ColumnData::Str(_, val) => val,
        }
    }

    /// Borrow the underlying `f64` slice, if this is an `F64` column.
    pub fn as_f64(&self) -> Option<&[f64]> {
        if let Column { data: ColumnData::F64(v, _) } = self {
            Some(v.as_slice())
        } else {
            None
        }
    }

    /// Borrow the underlying `bool` slice, if this is a `Bool` column.
    pub fn as_bool(&self) -> Option<&[bool]> {
        if let Column { data: ColumnData::Bool(v, _) } = self {
            Some(v.as_slice())
        } else {
            None
        }
    }

    /// Borrow the underlying `i64` slice, if this is an `I64` column.
    pub fn as_i64(&self) -> Option<&[i64]> {
        if let Column { data: ColumnData::I64(v, _) } = self {
            Some(v.as_slice())
        } else {
            None
        }
    }

    /// The `i`-th string of a `Str` column as `&str`, if this is a `Str` column.
    pub fn str_at(&self, i: usize) -> Option<&str> {
        if let Column { data: ColumnData::Str(v, _) } = self {
            Some(v.get(i))
        } else {
            None
        }
    }

    /// Borrow the underlying epoch-ns slice, if this is a `Datetime` column.
    pub fn as_datetime(&self) -> Option<&[i64]> {
        if let Column { data: ColumnData::Datetime(v, _) } = self {
            Some(v.as_slice())
        } else {
            None
        }
    }

    /// Whether any valid float cell contains an IEEE NaN.
    pub fn has_nan(&self) -> bool {
        match &self.data {
            ColumnData::F64(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnData::F32(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnData::F64(v, _) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            ColumnData::F32(v, _) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            _ => false,
        }
    }

    /// The NaN fact when already known for the valid cells.
    pub fn known_has_nan(&self) -> Option<bool> {
        match &self.data {
            ColumnData::F64(v, valid) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.has_nan()).or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnData::F32(v, valid) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.has_nan()).or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnData::F64(v, valid) => v.known_has_nan()
                .or_else(|| v.known_valid_float_facts(valid).map(|facts| facts.has_nan())),
            ColumnData::F32(v, valid) => v.known_has_nan()
                .or_else(|| v.known_valid_float_facts(valid).map(|facts| facts.has_nan())),
            _ => Some(false),
        }
    }

    pub(super) fn valid_float_at(&self, row: usize) -> Option<f64> {
        if !self.is_valid_in_bounds(row) {
            return None;
        }
        match &self.data {
            ColumnData::F64(v, _) => Some(v[row]),
            ColumnData::F32(v, _) => Some(f64::from(v[row])),
            _ => None,
        }
    }

    /// An input column's numeric fact, learning it on the first query.
    pub fn input_fact(&self) -> InputFact {
        match &self.data {
            ColumnData::F64(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnData::F32(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnData::F64(v, _) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            ColumnData::F32(v, _) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            _ => InputFact::Bounded,
        }
    }

    /// Also establish a lower bound on nonzero values, remembering it on demand.
    pub fn input_fact_with_floor(&self) -> InputFact {
        match &self.data {
            ColumnData::F64(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).input_fact_with_floor(),
            ColumnData::F32(v, valid) if valid.has_nulls() => v.valid_float_facts(valid).input_fact_with_floor(),
            ColumnData::F64(v, valid) => v.known_valid_float_facts(valid)
                .map_or_else(|| v.input_fact_with_floor(), |facts| facts.input_fact_with_floor()),
            _ => match self.input_fact() {
                InputFact::Bounded => InputFact::WithinBand,
                fact => fact,
            },
        }
    }

    /// The numeric input fact already known for a column, without a scan.
    pub fn known_input_fact(&self) -> Option<InputFact> {
        match &self.data {
            ColumnData::F64(v, valid) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.input_fact()),
            ColumnData::F32(v, valid) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.input_fact()),
            ColumnData::F64(v, valid) => v.known_input_fact()
                .or_else(|| v.known_valid_float_facts(valid).map(|facts| facts.input_fact())),
            ColumnData::F32(v, valid) => v.known_input_fact()
                .or_else(|| v.known_valid_float_facts(valid).map(|facts| facts.input_fact())),
            _ => Some(InputFact::Bounded),
        }
    }

    /// Whether an input column has a valid NaN or infinity.
    pub fn has_nonfinite(&self) -> bool {
        self.input_fact() == crate::missing::InputFact::NonFinite
    }

    /// Whether any input is non-finite, when already known without scanning.
    pub fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact().map(|fact| fact == crate::missing::InputFact::NonFinite)
    }

    /// Materialize the default float64 export. An int64 outside the float64
    /// domain raises. See [`export_f64`](Self::export_f64) for the projection rules.
    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        self.admit_f64_copy()?;
        self.export_f64(0..self.len(), None, export::CollectF64)
    }

    /// Admit a row-sized float64 copy of this column against the host.
    fn admit_f64_copy(&self) -> Result<()> {
        crate::admit_bytes(self.len(), (self.len() as u128).saturating_mul(8), "float64 values")
    }

    fn project_f64_vec(&self) -> Vec<f64> {
        match &self.data {
            ColumnData::F64(v, val) if !val.has_nulls() => v.to_vec(),
            _ => self.project_f64(0..self.len(), export::CollectF64),
        }
    }

    /// The values as `f64` for an operation computed in float64 (`op` names it in
    /// the error): mean / var / std / quantiles / moments / corr / cov / the math
    /// transforms / true division / the window aggregations. A present int64 with
    /// `|x| > 2^53` raises ([`outside_f64_domain`]) — its float64
    /// image is not the value, so the result would not be a function of the input.
    /// int32 / bool / float inputs always fit; missing cells read as `NaN`.
    pub fn to_f64_domain(&self, op: &str) -> Result<Vec<f64>> {
        self.check_f64_domain(op)?;
        self.admit_f64_copy()?;
        Ok(self.project_f64_vec())
    }

    /// The check of [`to_f64_domain`](Self::to_f64_domain) alone, for a reader that
    /// converts later (or never, for an `F64` column it borrows).
    pub fn check_f64_domain(&self, op: &str) -> Result<()> {
        if let Column { data: ColumnData::I64(v, val) } = self {
            if let Some(x) = present(v, val).find(|&x| !in_f64_domain(x)) {
                return Err(outside_f64_domain(x, op));
            }
        }
        Ok(())
    }

    /// Value at position `i` coerced to `f64`, **ignoring validity** (a missing
    /// cell reads its raw placeholder); callers check validity first (e.g.
    /// [`truth_at`](Self::truth_at)). Bulk float64 exports use [`export_f64`](Self::export_f64).
    pub fn get_f64(&self, i: usize) -> f64 {
        match self {
            Column { data: ColumnData::F64(v, _) } => v[i],
            Column { data: ColumnData::F32(v, _) } => v[i] as f64,
            Column { data: ColumnData::Bool(v, _) } => {
                if v[i] {
                    1.0
                } else {
                    0.0
                }
            }
            Column { data: ColumnData::I64(v, _) } => v[i] as f64,
            Column { data: ColumnData::I32(v, _) } => v[i] as f64,
            Column { data: ColumnData::Str(_, _) } => f64::NAN,
            Column { data: ColumnData::Datetime(v, _) } => v[i] as f64,
        }
    }

    /// The column as `bool` values (a `Bool` column directly; else an error).
    fn as_bool_vec(&self) -> Result<Vec<bool>> {
        match self {
            Column { data: ColumnData::Bool(v, _) } => Ok(v.to_vec()),
            other => Err(VolasError::DType(format!(
                "expected a bool column, got {}",
                other.dtype()
            ))),
        }
    }

    /// The column as `i64` values: an `I64` column directly (exact), otherwise via
    /// lossless narrowing (errors if any value is non-integral / out of range).
    /// Used by the int paths of `select` / `binary`, where the caller has already
    /// established the values fit.
    fn as_i64_vec(&self) -> Result<Vec<i64>> {
        match self {
            Column { data: ColumnData::I64(v, _) } => Ok(v.to_vec()),
            _ => self
                .project_f64_vec()
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if self.is_valid(i) {
                        i64::try_from_f64(x).ok_or_else(|| {
                            VolasError::DType(format!("value {x} does not fit int64"))
                        })
                    } else {
                        Ok(0) // placeholder for a missing value (masked by the result validity)
                    }
                })
                .collect(),
        }
    }



    /// The column as `i32` values: an `I32` column directly, a `Bool` as 0/1,
    /// otherwise via lossless narrowing (errors if out of range / non-integral).
    fn as_i32_vec(&self) -> Result<Vec<i32>> {
        match self {
            Column { data: ColumnData::I32(v, _) } => Ok(v.to_vec()),
            Column { data: ColumnData::Bool(v, _) } => Ok(v.iter().map(|&b| b as i32).collect()),
            _ => self
                .project_f64_vec()
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if self.is_valid(i) {
                        i32::try_from_f64(x).ok_or_else(|| {
                            VolasError::DType(format!("value {x} does not fit int32"))
                        })
                    } else {
                        Ok(0) // placeholder for a missing value (masked by the result validity)
                    }
                })
                .collect(),
        }
    }

    /// The column as `f32` values (an `F32` column directly; else converted).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Column { data: ColumnData::F32(v, valid) } if !valid.has_nulls() => v.to_vec(),
            Column { data: ColumnData::F32(v, valid) } => {
                (0..v.len()).map(|i| if valid.is_valid_in_bounds(i) { v[i] } else { f32::NAN }).collect()
            }
            _ => self.project_f64_vec().iter().map(|&x| x as f32).collect(),
        }
    }

    /// Render each value as a `String` (test helper).
    #[cfg(test)]
    fn to_string_vec(&self) -> Vec<String> {
        match self {
            Column { data: ColumnData::Str(v, _) } => v.to_vec(),
            Column { data: ColumnData::F64(v, _) } => v.iter().map(|x| x.to_string()).collect(),
            Column { data: ColumnData::F32(v, _) } => v.iter().map(|x| x.to_string()).collect(),
            Column { data: ColumnData::I64(v, _) } => v.iter().map(|x| x.to_string()).collect(),
            Column { data: ColumnData::I32(v, _) } => v.iter().map(|x| x.to_string()).collect(),
            Column { data: ColumnData::Bool(v, _) } => v
                .iter()
                .map(|&b| if b { "True" } else { "False" }.to_string())
                .collect(),
            Column { data: ColumnData::Datetime(v, _) } => v.iter().map(|&ns| datetime::format_ns(ns)).collect(),
        }
    }
}

/// A bool / i32 column widened to `i64` (for the i64-accumulator reductions).
fn widen_i64<T: Copy + Into<i64>>(v: &[T]) -> Vec<i64> {
    v.iter().map(|&x| x.into()).collect()
}

/// The row a cell at `i` reads after a shift by `n` (`i - n`), when the column of `len`
/// rows holds it: every `n` is a shift, however large.
pub(crate) fn shift_source(i: usize, n: isize, len: usize) -> Option<usize> {
    let s = if n >= 0 { i.checked_sub(n.unsigned_abs())? } else { i.checked_add(n.unsigned_abs())? };
    (s < len).then_some(s)
}

/// Shift `v` by `n` (pandas `shift`), filling vacated cells with `fill`; the kept
/// region moves as a single `memcpy`.
fn shift_fill<T: Copy>(v: &[T], n: isize, fill: T) -> Vec<T> {
    let len = v.len();
    let mut out = vec![fill; len];
    if n >= 0 {
        let n = (n as usize).min(len);
        out[n..].copy_from_slice(&v[..len - n]);
    } else {
        let n = n.unsigned_abs().min(len);
        out[..len - n].copy_from_slice(&v[n..]);
    }
    out
}

/// Extend `av` (validity of an `alen`-long column) with `bv` (a `blen`-long
/// column's validity) so it stays aligned after an `append`. Dense + dense is a
/// no-op (the result is still fully present).
fn append_validity(av: &mut Validity, alen: usize, bv: &Validity, rows: std::ops::Range<usize>) {
    av.append_from(alen, bv, rows);
}

/// The present values of `v` under `val`, in order.
fn present<'a, T: Copy>(v: &'a [T], val: &'a Validity) -> impl Iterator<Item = T> + 'a {
    v.iter().enumerate().filter(|(i, _)| val.is_valid(*i)).map(|(_, &x)| x)
}

/// Clamp each element to `[lo, hi]` (either optional); missing passes through.
/// Bounds have already been checked and converted to the column's output dtype.
fn clip_vec<T: Numeric>(v: &[T], valid: &Validity, lo: Option<T>, hi: Option<T>) -> Vec<T> {
    if valid.has_nulls() {
        (0..v.len()).map(|i| {
            if valid.is_valid_in_bounds(i) { clip_value(v[i], lo, hi) } else { T::ZERO }
        }).collect()
    } else {
        v.iter().map(|&x| clip_value(x, lo, hi)).collect()
    }
}

fn clip_value<T: Numeric>(x: T, lo: Option<T>, hi: Option<T>) -> T {
    if let Some(lo) = lo.filter(|&lo| x < lo) {
        lo
    } else if let Some(hi) = hi.filter(|&hi| x > hi) {
        hi
    } else {
        x
    }
}

/// Integer floor division (toward negative infinity, unlike Rust's truncating
/// `/`). Returns `None` for the overflowing quotient `i64::MIN // -1`, which
/// NumPy wraps. Callers route a zero divisor through the float path.
fn ifloordiv(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    let r = a % b; // cannot overflow: the only overflowing pair failed above
    // a remainder of the opposite sign means `q` was truncated up: q - 1 >= i64::MIN
    Some(if r != 0 && (r < 0) != (b < 0) { q - 1 } else { q })
}

/// `-0.0` is canonicalized to `+0.0` so the two zeros count as one value.


/// Group `0..len` by `key(i)` (a `None` key is the single NA group), returning
/// `(first_index, count, is_na)` per distinct value in order of first appearance.
/// Admits hash table and group vector growth progressively against `budget`.
fn group_by<K: Eq + std::hash::Hash>(
    len: usize,
    budget: &crate::MemoryBudget,
    key: impl Fn(usize) -> Option<K>,
) -> Result<Vec<(usize, usize, bool)>> {
    let mut order: Vec<(usize, usize, bool)> = Vec::new();
    let mut seen: crate::SeededHashMap<K, usize> = Default::default();
    let mut na: Option<usize> = None;
    for i in 0..len {
        match key(i) {
            None => match na {
                Some(g) => order[g].1 += 1,
                None => {
                    if order.len() == order.capacity() {
                        let map_bytes = crate::hashmap_table_bytes::<K, usize>(seen.len());
                        crate::grow_vec_with_base(budget, map_bytes, &mut order, len, "distinct group records")?;
                    }
                    na = Some(order.len());
                    order.push((i, 1, true));
                }
            },
            Some(k) => match seen.get(&k) {
                Some(&g) => order[g].1 += 1,
                None => {
                    if seen.len() == seen.capacity() {
                        let vec_bytes = (order.capacity() as u128)
                            .saturating_mul(std::mem::size_of::<(usize, usize, bool)>() as u128);
                        crate::grow_hashmap_with_base(budget, vec_bytes, &mut seen, len, "distinct value table")?;
                    }
                    if order.len() == order.capacity() {
                        let map_bytes = crate::hashmap_table_bytes::<K, usize>(seen.len());
                        crate::grow_vec_with_base(budget, map_bytes, &mut order, len, "distinct group records")?;
                    }
                    seen.insert(k, order.len());
                    order.push((i, 1, false));
                }
            },
        }
    }
    Ok(order)
}

/// Running OR (`or = true`, backs bool `cummax`) / running AND (`cummin`).
fn bool_running(v: &[bool], or: bool) -> Vec<bool> {
    let mut acc = !or; // OR seeds false; AND seeds true
    v.iter()
        .map(|&b| {
            acc = if or { acc || b } else { acc && b };
            acc
        })
        .collect()
}

/// Apply a typed operation to paired dense values.
fn float_output<T: Copy, U>(a: &[T], b: &[T], f: impl Fn(T, T) -> U) -> Vec<U> {
    let mut out = Vec::with_capacity(a.len());
    out.extend(a.iter().zip(b).map(|(&x, &y)| f(x, y)));
    out
}

/// Element-wise `a ∘ b` for `Add` / `Sub` / `Mul` over the positions `valid`
/// marks present: checked, so an integer overflow at a present position is an
/// error; a missing position holds a `0` placeholder (masked by the
/// result validity) and is never computed, so its payload cannot raise.
fn binary_kernel<T: Numeric>(
    n: usize,
    pair_at: impl Fn(usize) -> (T, T),
    op: BinOp,
    valid: &Validity,
) -> Result<Vec<T>> {
    type Op<T> = fn(T, T) -> Option<T>;
    let (f, name): (Op<T>, &str) = match op {
        BinOp::Add => (T::checked_add, "`+`"),
        BinOp::Sub => (T::checked_sub, "`-`"),
        BinOp::Mul => (T::checked_mul, "`*`"),
    };
    let dense = !valid.has_nulls();
    stats::try_collect(n, (0..n).map(|i| {
        if dense || valid.is_valid_in_bounds(i) {
            let (x, y) = pair_at(i);
            f(x, y).ok_or_else(|| overflow(T::DTYPE, name))
        } else {
            Ok(T::ZERO)
        }
    }))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_na;
#[cfg(test)]
mod tests_overflow;
#[cfg(test)]
mod tests_convert;
#[cfg(test)]
mod tests_exact;
#[cfg(test)]
mod tests_fold;
#[cfg(test)]
mod tests_layout;
#[cfg(test)]
mod tests_arithmetic_bits;
#[cfg(test)]
mod tests_dtype_rules;

pub(crate) mod capacity;
pub use capacity::{admit_column_bytes, na_storage_bytes, sum_column_bytes, ColumnIdentity};

pub mod plan;
pub use plan::{
    astype_str_cell_max, astype_str_payload_bytes, plan_astype_unbuilt, plan_column_op, plan_cast_unbuilt,
    AdmittedColumnOps, ArithOp, ColumnOp, ColumnOpAction, ColumnOpPlan, OperandShape, UnaryOp, WindowOutputKind,
};

pub fn compare_numeric(lhs: Scalar, rhs: Scalar, op: CmpOp) -> Result<Option<bool>> {
    use Scalar::{Bool, F32, F64, I32, I64, NA};
    if matches!(lhs, NA(DType::Utf8 | DType::Datetime)) || matches!(rhs, NA(DType::Utf8 | DType::Datetime)) {
        return Err(VolasError::DType("numeric comparison requires numeric operands".into()));
    }
    let widen = |value| match value {
        F32(x) => F64(f64::from(x)),
        I32(x) => I64(i64::from(x)),
        Bool(x) => I64(i64::from(x)),
        x => x,
    };
    let order = match (widen(lhs), widen(rhs)) {
        (NA(_), _) | (_, NA(_)) => return Ok(None),
        (I64(x), I64(y)) => Some(x.cmp(&y)),
        (F64(x), F64(y)) => x.partial_cmp(&y),
        (I64(x), F64(y)) => cmp_i64_f64(x, y),
        (F64(x), I64(y)) => cmp_i64_f64(y, x).map(Ordering::reverse),
        _ => unreachable!(),
    };
    Ok(Some(op.matches_optional(order)))
}

pub fn kleene(lhs: Option<bool>, rhs: Option<bool>, op: BoolOp) -> Option<bool> {
    match (op, lhs, rhs) {
        (BoolOp::And, Some(false), _) | (BoolOp::And, _, Some(false)) => Some(false),
        (BoolOp::Or, Some(true), _) | (BoolOp::Or, _, Some(true)) => Some(true),
        (BoolOp::And, Some(a), Some(b)) => Some(a && b),
        (BoolOp::Or, Some(a), Some(b)) => Some(a || b),
        (BoolOp::Xor, Some(a), Some(b)) => Some(a ^ b),
        _ => None,
    }
}
