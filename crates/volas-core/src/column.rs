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
use crate::datetime;
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::missing::{FloatFacts, InputFact};
use crate::numeric::{
    binary_supertype, cmp_i64_f64, exact_into, fits, i64_to_f64_exact, in_f64_domain,
    outside_f64_domain, overflow, ExactConverted, ExactTarget, ExactValue, Numeric,
};
use crate::stats;
use crate::strbuf::StrBuffer;
use crate::validity::Validity;
use crate::MemoryBudget;

/// Run a numeric kernel over a column's element type, monomorphised per dtype
/// (`F64` / `I64`) with no f64 round-trip. `$slice` is bound to the typed slice;
/// `$body` must produce a `Column` (via [`Numeric::into_column`]). `Bool` is
/// handled per-op by the caller (pandas treats it inconsistently — `cumsum -> int`
/// but `abs/cummax -> bool`); a `Bool` / `Str` / `Datetime` column here is an error.
macro_rules! numeric_dispatch {
    ($col:expr, $slice:ident => $body:expr) => {
        match &$col.data {
            ColumnValues::F64(buf) => { let $slice: &[f64] = buf.as_slice(); Ok($body) }
            ColumnValues::F32(buf) => { let $slice: &[f32] = buf.as_slice(); Ok($body) }
            ColumnValues::I64(buf) => { let $slice: &[i64] = buf.as_slice(); Ok($body) }
            ColumnValues::I32(buf) => { let $slice: &[i32] = buf.as_slice(); Ok($body) }
            _ => Err(VolasError::DType(format!("expected a numeric column, got {}", $col.dtype()))),
        }
    };
}

/// Dispatch uniformly across the six fixed-width [`Buffer`] variants of [`ColumnValues`],
/// with an explicit arm for [`ColumnValues::Str`].
macro_rules! dispatch_fixed_buffer {
    ($values:expr, $buf:ident => $fixed:expr, Str($s:ident) => $str_arm:expr) => {
        match $values {
            ColumnValues::F64($buf) => $fixed,
            ColumnValues::F32($buf) => $fixed,
            ColumnValues::Bool($buf) => $fixed,
            ColumnValues::I64($buf) => $fixed,
            ColumnValues::I32($buf) => $fixed,
            ColumnValues::Datetime($buf) => $fixed,
            ColumnValues::Str($s) => $str_arm,
        }
    };
}

/// A typed, contiguous column of values. The value buffer is a [`Buffer`] —
/// owned (`Arc`-shared, cheap clone, copy-on-write mutation) or a zero-copy borrow
/// of foreign (Arrow / NumPy) memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Column { pub(in crate::column) data: ColumnValues, pub(in crate::column) validity: Validity }

/// Representable row extent inherited from physical Rust column storage.
/// Only Column constructs this fact; arbitrary nominal heights remain checked.
#[derive(Clone, Copy)]
pub(crate) struct ColumnExtent { len: usize }
impl ColumnExtent { pub(crate) fn len(self) -> usize { self.len } }

pub(crate) struct WholeColumn<'a>(&'a Column);

#[derive(Clone, Debug, PartialEq)]
pub(in crate::column) enum ColumnValues {
    /// 64-bit floats.
    F64(Buffer<f64>),
    /// 32-bit floats (narrow storage).
    F32(Buffer<f32>),
    /// Booleans (comparison / signal results).
    Bool(Buffer<bool>),
    /// 64-bit signed integers.
    I64(Buffer<i64>),
    /// 32-bit signed integers (narrow storage).
    I32(Buffer<i32>),
    /// UTF-8 strings.
    Str(StrBuffer),
    /// Epoch nanoseconds (UTC-naive).
    Datetime(Buffer<i64>),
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

#[inline]
pub(in crate::column) fn truth_of_f64(x: f64) -> bool { x != 0.0 }

#[inline]
pub(in crate::column) fn truth_of_f32(x: f32) -> bool { x != 0.0 }

#[inline]
pub(in crate::column) fn truth_of_i64(x: i64) -> bool { x != 0 }

impl Scalar {
    /// Single scalar truthiness mapping shared with [`Column::truth_at`]:
    /// `Bool(b) => Some(b)`, numbers `x != 0` (`NaN != 0.0` is `true`), `NA(_) => None`.
    #[doc(hidden)]
    #[inline]
    pub fn truth(&self) -> Option<bool> {
        match *self {
            Scalar::Bool(b) => Some(b),
            Scalar::F64(x) => Some(truth_of_f64(x)),
            Scalar::F32(x) => Some(truth_of_f32(x)),
            Scalar::I64(x) => Some(truth_of_i64(x)),
            Scalar::I32(x) => Some(truth_of_i64(i64::from(x))),
            Scalar::NA(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CellKey<'a> { Int(i64), Float(u64), Bool(bool), Str(&'a str), Datetime(i64), }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement { First, Last }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SortOptions { pub ascending: bool, pub na_position: Placement, pub nan_position: Placement }

impl Default for SortOptions {
    fn default() -> Self { Self { ascending: true, na_position: Placement::Last, nan_position: Placement::Last, } }
}

use crate::missing::float_key;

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
pub enum CmpOp { Eq, Ne, Lt, Le, Gt, Ge }

impl CmpOp {
    /// IEEE comparison of valid inputs. Only `!=` holds when their order is undefined.
    #[inline]
    fn matches_optional(self, o: Option<Ordering>) -> bool { o.map_or(self == CmpOp::Ne, |o| self.matches(o)) }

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
pub use cast::{explicit_infinity, CastTarget, DatetimeParseErrors, LosslessCast};
mod text_price;
pub use text_price::{text_cast_price, TextCastCell, TextCastPrice};
#[doc(hidden)]
pub mod fold;
pub use fold::CombineOp;
mod groups;
pub use groups::{FoldPlan, RowGroups};
mod export;
pub use export::ColumnExport;
pub(crate) use export::F64Export;
mod ops;
pub use ops::{arith_f64, bitwise_dtype_error};
mod gather;
#[doc(hidden)]
pub mod join;
mod mutate;
mod order;
pub use order::DuplicateKeep;
pub(crate) mod reduce;
pub mod selection;
mod transform;
pub use transform::{neg_numeric, ClipBound};
mod admitted;
pub use admitted::Operand;
mod replace;
pub use replace::CellReplacement;
#[doc(hidden)]
pub mod pair;
use pair::{CellSide, Pair};

impl Column {
    /// Build an `F64` column with an explicit [`Validity`] mask.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `values.len()`.
    pub fn f64_with(values: Vec<f64>, validity: Validity) -> Result<Self> {
        let values = if validity.has_inline_missing_prefix() { Buffer::from_unique_vec(values) } else { Buffer::from_vec(values) };
        Self::from_f64_buffer(values, validity)
    }

    /// Build an `F32` column with an explicit [`Validity`] mask.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `values.len()`.
    pub fn f32_with(values: Vec<f32>, validity: Validity) -> Result<Self> {
        Self::from_f32_buffer(Buffer::from_vec(values), validity)
    }

    /// Build a `Datetime` column (UTC epoch nanoseconds) with an explicit [`Validity`] mask.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `values.len()`, or
    /// [`VolasError::Overflow`] if any valid timestamp falls outside the supported datetime range.
    pub fn datetime_with(values: Vec<i64>, validity: Validity) -> Result<Self> {
        Self::from_datetime_buffer(Buffer::from_vec(values), validity)
    }

    #[doc(hidden)]
    pub fn numeric_scalar_at(&self, row: usize) -> Result<Scalar> {
        crate::bounds::check_pos(row, self.len(), "row")?;
        if !self.dtype().is_numeric() && self.dtype() != DType::Bool {
            return Err(VolasError::DType(format!("expected a numeric column, got {}", self.dtype())));
        }
        if !self.is_valid_in_bounds(row) { return Ok(Scalar::NA(self.dtype())); }
        Ok(match &self.data {
            ColumnValues::F64(v) => Scalar::F64(v[row]),
            ColumnValues::F32(v) => Scalar::F32(v[row]),
            ColumnValues::I64(v) => Scalar::I64(v[row]),
            ColumnValues::I32(v) => Scalar::I32(v[row]),
            ColumnValues::Bool(v) => Scalar::Bool(v[row]),
            _ => unreachable!(),
        })
    }

    #[doc(hidden)]
    pub fn valid_float_facts(&self) -> FloatFacts {
        match &self.data {
            ColumnValues::F64(v) => v.valid_float_facts(&self.validity).float_facts(),
            ColumnValues::F32(v) => v.valid_float_facts(&self.validity).float_facts(),
            _ => FloatFacts { has_nan: false, has_infinity: false },
        }
    }

    /// Observe each row during an existing capture pass. The observer memoizes
    /// the facts of valid cells after a complete, ordered pass on owned storage.
    #[doc(hidden)]
    pub fn capture_nan_fact(&self, rows: std::ops::Range<usize>) -> Option<impl FnMut(usize) + '_> {
        if rows != (0..self.len()) || rows.is_empty() || self.known_has_nan().is_some() { return None; }
        let owned = match &self.data {
            ColumnValues::F64(buffer) => !buffer.is_borrowed(),
            ColumnValues::F32(buffer) => !buffer.is_borrowed(),
            _ => false,
        };
        let mut next = 0;
        let mut facts = crate::buffer::ValidFloatFacts::EMPTY;
        owned.then_some(move |row| {
            if row != next || next >= rows.end {
                next = rows.end;
                return;
            }
            if let Some(value) = self.valid_float_at(row) { facts.observe(value); }
            next += 1;
            if next == rows.end {
                match &self.data {
                    ColumnValues::F64(buffer) => { buffer.remember_valid_float_facts(&self.validity, facts) }
                    ColumnValues::F32(buffer) => { buffer.remember_valid_float_facts(&self.validity, facts) }
                    _ => unreachable!("only owned floats observe NaN facts"),
                }
            }
        })
    }

    /// Write a single scalar into an already-admitted row (caller must have
    /// staged growth/validity via [`Self::stage_scatter_admitted`]).
    pub(crate) fn write_admitted_scalar(&mut self, row: usize, value: Scalar) -> Result<()> {
        let len = self.len();
        match (&mut self.data, value) {
            (ColumnValues::F64(buf), Scalar::F64(v)) => {
                buf.set(row, v);
                self.validity.set_in_bounds(row, len, true);
            }
            (ColumnValues::F32(buf), Scalar::F32(v)) => {
                buf.set(row, v);
                self.validity.set_in_bounds(row, len, true);
            }
            (ColumnValues::I64(buf), Scalar::I64(v)) => {
                buf.put(row, v);
                self.validity.set_in_bounds(row, len, true);
            }
            (ColumnValues::I32(buf), Scalar::I32(v)) => {
                buf.put(row, v);
                self.validity.set_in_bounds(row, len, true);
            }
            (ColumnValues::Bool(buf), Scalar::Bool(v)) => {
                buf.put(row, v);
                self.validity.set_in_bounds(row, len, true);
            }
            (
                ColumnValues::F64(_)
                | ColumnValues::F32(_)
                | ColumnValues::I64(_)
                | ColumnValues::I32(_)
                | ColumnValues::Bool(_),
                Scalar::NA(_),
            ) => { self.validity.set_in_bounds(row, len, false); }
            _ => {
                return Err(VolasError::DType(format!(
                    "cannot write a {} scalar into a {} column",
                    value.dtype(),
                    self.dtype()
                )));
            }
        }
        Ok(())
    }

    /// Convert a validated non-null label column into an [`crate::IndexKind`] without copying.
    pub(crate) fn to_index_kind(&self, tz: crate::Tz) -> Result<crate::IndexKind> {
        Ok(match &self.data {
            ColumnValues::Datetime(v) => crate::IndexKind::Datetime(v.clone(), tz),
            ColumnValues::I64(v) => crate::IndexKind::Int64(v.clone()),
            ColumnValues::I32(v) => {
                let mut labels = crate::reserve_rows::<i64>(v.len(), "integer index labels")?;
                labels.extend(v.iter().copied().map(i64::from));
                crate::IndexKind::Int64(labels.into())
            }
            ColumnValues::Str(v) => crate::IndexKind::Str(v.clone()),
            _ => unreachable!("refused by DType::check_label"), // LCOV_EXCL_LINE
        })
    }

    /// Publish `f64` values already allocated under `slot` with a leading
    /// `missing` warm-up prefix, without another allocation. The first clone or
    /// export can share the values in place.
    #[doc(hidden)]
    pub fn from_admitted_f64_with_missing_prefix(
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
        values: Vec<f64>,
        missing: usize,
    ) -> Result<Self> {
        let validity = admitted.alloc_validity_with_missing_prefix(slot, values.len(), missing)?;
        Self::from_f64_buffer(Buffer::from_unique_vec(values), validity)
    }

    pub(crate) fn from_dense_i64_buffer(values: Buffer<i64>) -> Self {
        Self { data: ColumnValues::I64(values), validity: Validity::dense() }
    }

    pub(crate) fn from_dense_datetime_buffer(values: Buffer<i64>) -> Self {
        Self { data: ColumnValues::Datetime(values), validity: Validity::dense() }
    }

    pub(crate) fn from_dense_str_buffer(values: StrBuffer) -> Self {
        Self { data: ColumnValues::Str(values), validity: Validity::dense() }
    }

    #[doc(hidden)]
    pub fn cell_key(&self, row: usize) -> Option<CellKey<'_>> {
        if !self.is_valid(row) { return None; }
        Some(match &self.data {
            ColumnValues::F64(v) => CellKey::Float(float_key(v[row])),
            ColumnValues::F32(v) => CellKey::Float(float_key(f64::from(v[row]))),
            ColumnValues::I64(v) => CellKey::Int(v[row]),
            ColumnValues::I32(v) => CellKey::Int(i64::from(v[row])),
            ColumnValues::Bool(v) => CellKey::Bool(v[row]),
            ColumnValues::Str(v) => CellKey::Str(v.get(row)),
            ColumnValues::Datetime(v) => CellKey::Datetime(v[row]),
        })
    }

    /// The key for membership tests, sharing exact integer keys across numeric widths and Bool.
    #[doc(hidden)]
    pub fn membership_key(&self, row: usize) -> Option<CellKey<'_>> {
        Some(match self.cell_key(row)? {
            CellKey::Bool(value) => CellKey::Int(i64::from(value)),
            key @ CellKey::Float(bits) => { i64::try_from_f64(f64::from_bits(bits)).map_or(key, CellKey::Int) }
            key => key,
        })
    }

    #[doc(hidden)]
    pub fn true_positions(&self, budget: &mut MemoryBudget) -> Result<Vec<usize>> {
        if self.dtype() != DType::Bool { return Err(VolasError::DType("filter requires a Boolean column".into())); }
        let count = (0..self.len()).filter(|&row| self.truth_at(row) == Some(true)).count();
        let (plan, slot) = crate::MaterializationPlan::single(
            "true positions",
            count,
            crate::BufferKind::RawWords { count, elem_bytes: size_of::<usize>() },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut out = admitted.alloc_vec(slot, count)?;
        out.extend((0..self.len()).filter(|&row| self.truth_at(row) == Some(true)));
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn isnan_in_budget(&self, budget: &mut MemoryBudget) -> Result<Column> {
        self.admitted(ColumnOp::IsIn, budget, |col| {
            Ok(Column::bool(stats::collect_rows(
                (0..col.len()).map(|row| col.valid_float_at(row).is_some_and(f64::is_nan)),
            )?))
        })
    }

    #[doc(hidden)]
    pub fn isfinite_in_budget(&self, budget: &mut MemoryBudget) -> Result<Column> {
        self.admitted(ColumnOp::IsIn, budget, |col| {
            Ok(Column::bool(stats::collect_rows(
                (0..col.len())
                    .map(|row| col.is_valid_in_bounds(row) && col.valid_float_at(row).is_none_or(f64::is_finite)),
            )?))
        })
    }

    #[doc(hidden)]
    pub fn na_count(&self) -> usize { self.null_count() }

    #[doc(hidden)]
    pub fn nan_count(&self) -> usize {
        if !self.dtype().is_float() { return 0; }
        (0..self.len()).filter(|&row| self.valid_float_at(row).is_some_and(f64::is_nan)).count()
    }

    pub(crate) fn extent(&self) -> ColumnExtent { ColumnExtent { len: self.len() } }

    /// Number of elements.
    pub fn len(&self) -> usize { dispatch_fixed_buffer!(&self.data, v => v.len(), Str(v) => v.len()) }

    /// Whether the column has no elements.
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// The logical dtype of the column.
    pub fn dtype(&self) -> DType {
        match &self.data {
            ColumnValues::F64(_) => DType::F64,
            ColumnValues::F32(_) => DType::F32,
            ColumnValues::Bool(_) => DType::Bool,
            ColumnValues::I64(_) => DType::I64,
            ColumnValues::I32(_) => DType::I32,
            ColumnValues::Str(_) => DType::Utf8,
            ColumnValues::Datetime(_) => DType::Datetime,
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
    pub(crate) fn is_valid_in_bounds(&self, i: usize) -> bool { self.validity.is_valid_in_bounds(i) }

    /// Whether cell `row` is a present (non-NA) IEEE floating-point `NaN`.
    #[doc(hidden)]
    #[inline]
    pub fn is_nan_at(&self, row: usize) -> bool {
        if !self.is_valid(row) { return false; }
        match &self.data {
            ColumnValues::F64(v) => v[row].is_nan(),
            ColumnValues::F32(v) => v[row].is_nan(),
            _ => false,
        }
    }

    /// A dense mask that marks each present cell when `present` is true, or
    /// each missing cell otherwise. Dispatch on the storage once for the column.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if the mask cannot be admitted or reserved.
    pub fn validity_mask(&self, present: bool) -> Result<Vec<bool>> {
        let validity = &self.validity;
        let mut out = crate::reserve_rows(self.len(), "column validity mask")?;
        out.extend((0..self.len()).map(|i| validity.is_valid_in_bounds(i) == present));
        Ok(out)
    }

    /// Read cell `i` of an integer-like column (int / bool / datetime) as its exact
    /// `i64`, ignoring validity (callers check presence first). A float has no
    /// exact integer reading — it converts through
    /// [`convert_lossless`](Self::convert_lossless) — and a str none at all, so
    /// callers only reach this for integer-like columns.
    pub(crate) fn get_i64(&self, i: usize) -> i64 {
        match &self.data {
            ColumnValues::I64(v) => v[i],
            ColumnValues::I32(v) => v[i] as i64,
            ColumnValues::Datetime(v) => v[i],
            ColumnValues::Bool(v) => v[i] as i64,
            ColumnValues::F64(_) | ColumnValues::F32(_) | ColumnValues::Str(_) => {
                unreachable!("an integer reading of a {} cell", self.dtype()) // LCOV_EXCL_LINE
            }
        }
    }

    /// Debug-build layout check of a nullable column's validity against its values
    /// (compiled out of release builds; see [`Validity::debug_check`]).
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check(&self, name: &str) { self.validity.debug_check(self.len(), name); }

    /// Count of missing (`volas.NA`) values.
    pub fn null_count(&self) -> usize { self.validity.null_count() }

    /// Whether the column has any missing cells.
    #[doc(hidden)]
    pub fn has_missing(&self) -> bool { self.validity.has_nulls() }

    fn with_validity(mut self, validity: Validity) -> Column { self.validity = validity; self }

    /// The validity of the column's rows.
    #[doc(hidden)]
    #[inline]
    pub fn validity(&self) -> &Validity { &self.validity }

    /// Borrow the underlying `f64` slice, if this is an `F64` column.
    pub fn as_f64(&self) -> Option<&[f64]> {
        if let ColumnValues::F64(v) = &self.data { Some(v.as_slice()) } else { None }
    }

    /// Borrow the underlying `bool` slice, if this is a `Bool` column.
    pub fn as_bool(&self) -> Option<&[bool]> {
        if let ColumnValues::Bool(v) = &self.data { Some(v.as_slice()) } else { None }
    }

    /// Borrow the underlying `i64` slice, if this is an `I64` column.
    pub fn as_i64(&self) -> Option<&[i64]> {
        if let ColumnValues::I64(v) = &self.data { Some(v.as_slice()) } else { None }
    }

    /// The `i`-th string of a `Str` column as `&str`, if this is a `Str` column.
    pub fn str_at(&self, i: usize) -> Option<&str> {
        if let ColumnValues::Str(v) = &self.data { Some(v.get(i)) } else { None }
    }

    /// Borrow the underlying epoch-ns slice, if this is a `Datetime` column.
    pub fn as_datetime(&self) -> Option<&[i64]> {
        if let ColumnValues::Datetime(v) = &self.data { Some(v.as_slice()) } else { None }
    }

    /// Whether any valid float cell contains an IEEE NaN.
    #[doc(hidden)]
    pub fn has_nan(&self) -> bool {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnValues::F32(v) if valid.has_nulls() => v.valid_float_facts(valid).has_nan(),
            ColumnValues::F64(v) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            ColumnValues::F32(v) => self.known_has_nan().unwrap_or_else(|| v.has_nan()),
            _ => false,
        }
    }

    /// The NaN fact when already known for the valid cells.
    #[doc(hidden)]
    pub fn known_has_nan(&self) -> Option<bool> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
                .or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnValues::F32(v) if valid.has_nulls() => v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
                .or_else(|| v.known_has_nan().filter(|has_nan| !has_nan)),
            ColumnValues::F64(v) => v.known_has_nan().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
            }),
            ColumnValues::F32(v) => v.known_has_nan().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.has_nan())
            }),
            _ => Some(false),
        }
    }

    pub(super) fn valid_float_at(&self, row: usize) -> Option<f64> {
        if !self.is_valid_in_bounds(row) { return None; }
        match &self.data {
            ColumnValues::F64(v) => Some(v[row]),
            ColumnValues::F32(v) => Some(f64::from(v[row])),
            _ => None,
        }
    }

    /// An input column's numeric fact, learning it on the first query.
    #[doc(hidden)]
    pub fn input_fact(&self) -> InputFact {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnValues::F32(v) if valid.has_nulls() => v.valid_float_facts(valid).input_fact(),
            ColumnValues::F64(v) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            ColumnValues::F32(v) => self.known_input_fact().unwrap_or_else(|| v.input_fact()),
            _ => InputFact::Bounded,
        }
    }

    /// Also establish a lower bound on nonzero values, remembering it on demand.
    #[doc(hidden)]
    pub fn input_fact_with_floor(&self) -> InputFact {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => { v.valid_float_facts(valid).input_fact_with_floor() }
            ColumnValues::F32(v) if valid.has_nulls() => { v.valid_float_facts(valid).input_fact_with_floor() }
            ColumnValues::F64(v) => v.known_valid_float_facts(valid).map_or_else( || v.input_fact_with_floor(),
                |facts| facts.input_fact_with_floor(),
            ),
            _ => match self.input_fact() { InputFact::Bounded => InputFact::WithinBand, fact => fact, },
        }
    }

    /// The numeric input fact already known for a column, without a scan.
    #[doc(hidden)]
    pub fn known_input_fact(&self) -> Option<InputFact> {
        let valid = &self.validity;
        match &self.data {
            ColumnValues::F64(v) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.input_fact()),
            ColumnValues::F32(v) if valid.has_nulls() => v.known_valid_float_facts(valid)
                .map(|facts| facts.input_fact()),
            ColumnValues::F64(v) => v.known_input_fact().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.input_fact())
            }),
            ColumnValues::F32(v) => v.known_input_fact().or_else(|| {
                v.known_valid_float_facts(valid).map(|facts| facts.input_fact())
            }),
            _ => Some(InputFact::Bounded),
        }
    }

    /// Whether an input column has a valid NaN or infinity.
    #[doc(hidden)]
    pub fn has_nonfinite(&self) -> bool { self.input_fact() == crate::missing::InputFact::NonFinite }

    /// Whether any input is non-finite, when already known without scanning.
    #[doc(hidden)]
    pub fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact().map(|fact| fact == crate::missing::InputFact::NonFinite)
    }

    /// Materialize the default float64 export. A present int64 or datetime epoch
    /// nanosecond count that float64 cannot hold exactly raises [`VolasError::PrecisionLoss`].
    /// Bool becomes 0/1, and null / NaT or string values become NaN.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::PrecisionLoss`] if a valid integer or datetime value cannot be
    /// represented exactly in `f64`, or [`VolasError::Memory`] if allocation fails.
    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        self.admit_f64_copy()?;
        self.export_f64(0..self.len(), None, export::CollectF64)?
    }

    /// Admit a row-sized float64 copy of this column against the host.
    fn admit_f64_copy(&self) -> Result<()> {
        crate::admit_bytes(self.len(), (self.len() as u128).saturating_mul(8), "float64 values")
    }

    fn project_f64_vec(&self) -> Result<Vec<f64>> {
        match &self.data {
            ColumnValues::F64(v) if !self.validity.has_nulls() => {
                let mut out = crate::reserve_rows(v.len(), "float64 values")?;
                out.extend_from_slice(v);
                Ok(out)
            }
            _ => self.project_f64(0..self.len(), export::CollectF64),
        }
    }

    /// The values as `f64` for an operation computed in float64 (`op` names it in
    /// the error): mean / var / std / quantiles / moments / corr / cov / the math
    /// transforms / true division / the window aggregations. A present int64 with
    /// `|x| > 2^53` raises ([`outside_f64_domain`]) — its float64
    /// image is not the value, so the result would not be a function of the input.
    /// int32 / bool / float inputs always fit; missing cells read as `NaN`.
    #[doc(hidden)]
    pub fn to_f64_domain(&self, op: &str) -> Result<Vec<f64>> {
        self.admit_f64_copy()?;
        self.check_f64_domain(op)?;
        self.project_f64_vec()
    }

    /// The check of [`to_f64_domain`](Self::to_f64_domain) alone, for a reader that
    /// converts later (or never, for an `F64` column it borrows).
    #[doc(hidden)]
    pub fn check_f64_domain(&self, op: &str) -> Result<()> {
        if let ColumnValues::I64(v) = &self.data {
            if let Some(x) = present(v, &self.validity).find(|&x| !in_f64_domain(x)) {
                return Err(outside_f64_domain(x, op));
            }
        }
        Ok(())
    }

    /// Value at position `i` coerced to `f64`, **ignoring validity** (a missing
    /// cell reads its raw placeholder); callers check validity first (e.g.
    /// [`truth_at`](Self::truth_at)). Bulk float64 exports use [`to_f64_vec`](Self::to_f64_vec).
    pub fn get_f64(&self, i: usize) -> f64 {
        match &self.data {
            ColumnValues::F64(v) => v[i],
            ColumnValues::F32(v) => v[i] as f64,
            ColumnValues::Bool(v) => { if v[i] { 1.0 } else { 0.0 } }
            ColumnValues::I64(v) => v[i] as f64,
            ColumnValues::I32(v) => v[i] as f64,
            ColumnValues::Str(_) => f64::NAN,
            ColumnValues::Datetime(v) => v[i] as f64,
        }
    }

    /// The column as `bool` values (a `Bool` column directly; else an error).
    #[cfg(test)]
    fn as_bool_vec(&self) -> Result<Vec<bool>> {
        match &self.data {
            ColumnValues::Bool(v) => Ok(v.to_vec()),
            _ => Err(VolasError::DType(format!("expected a bool column, got {}", self.dtype()))),
        }
    }

    /// The column as `i64` values: an `I64` column directly (exact), otherwise via
    /// lossless narrowing (errors if any value is non-integral / out of range).
    /// Used by the int paths of `select` / `binary`, where the caller has already
    /// established the values fit.
    fn as_i64_vec(&self) -> Result<Vec<i64>> {
        match &self.data {
            ColumnValues::I64(v) => {
                let mut out = crate::reserve_rows(v.len(), "column values")?;
                out.extend_from_slice(v);
                Ok(out)
            }
            _ => {
                let floats = self.project_f64_vec()?;
                stats::try_collect(floats.len(), floats.iter().enumerate().map(|(i, &x)| {
                    if self.is_valid(i) {
                        exact_into(ExactValue::Float(x), ExactTarget::I64).map(ExactConverted::as_i64)
                    } else {
                        Ok(0) // placeholder for a missing value (masked by the result validity)
                    }
                }))
            }
        }
    }

    /// The column as `i32` values: an `I32` column directly, a `Bool` as 0/1,
    /// otherwise via lossless narrowing (errors if out of range / non-integral).
    fn as_i32_vec(&self) -> Result<Vec<i32>> {
        match &self.data {
            ColumnValues::I32(v) => {
                let mut out = crate::reserve_rows(v.len(), "column values")?;
                out.extend_from_slice(v);
                Ok(out)
            }
            ColumnValues::Bool(v) => stats::collect_rows(v.iter().map(|&b| b as i32)),
            _ => {
                let floats = self.project_f64_vec()?;
                stats::try_collect(floats.len(), floats.iter().enumerate().map(|(i, &x)| {
                    if self.is_valid(i) {
                        exact_into(ExactValue::Float(x), ExactTarget::I32).map(ExactConverted::as_i32)
                    } else {
                        Ok(0) // placeholder for a missing value (masked by the result validity)
                    }
                }))
            }
        }
    }

    /// Render each value as a `String` (test helper).
    #[cfg(test)]
    fn to_string_vec(&self) -> Vec<String> {
        match &self.data {
            ColumnValues::Str(v) => v.to_vec(),
            ColumnValues::F64(v) => v.iter().map(|x| x.to_string()).collect(),
            ColumnValues::F32(v) => v.iter().map(|x| x.to_string()).collect(),
            ColumnValues::I64(v) => v.iter().map(|x| x.to_string()).collect(),
            ColumnValues::I32(v) => v.iter().map(|x| x.to_string()).collect(),
            ColumnValues::Bool(v) => v.iter().map(|&b| if b { "True" } else { "False" }.to_string()).collect(),
            ColumnValues::Datetime(v) => v.iter().map(|&ns| datetime::format_ns(ns)).collect(),
        }
    }
}

mod kernels;
pub(crate) use kernels::shift_source;
use kernels::{
    append_validity, binary_kernel, bool_running, clip_value, clip_vec, float_output, group_by,
    ifloordiv, present, shift_fill, widen_i64,
};
pub use kernels::{compare_numeric, kleene};

#[cfg(test)]
pub(crate) fn nullable_f64(values: impl IntoIterator<Item = Option<f64>>) -> Column {
    let (data, valid): (Vec<_>, Vec<_>) = values.into_iter().map(|value| (value.unwrap_or_default(), value.is_some()))
        .unzip();
    Column::f64_with(data, Validity::from_valid_iter(valid.len(), valid).unwrap()).unwrap()
}

#[cfg(test)]
fn nullable_f32(values: impl IntoIterator<Item = Option<f32>>) -> Column {
    let (data, valid): (Vec<_>, Vec<_>) = values.into_iter().map(|value| (value.unwrap_or_default(), value.is_some()))
        .unzip();
    Column::f32_with(data, Validity::from_valid_iter(valid.len(), valid).unwrap()).unwrap()
}

#[cfg(test)]
fn select_aligned(source: &Column, condition: &[bool], other: &Column) -> Result<Column> {
    use selection::{Keep, Replacement, Selection};
    let values = Column::bool(condition.to_vec());
    Selection::new(source, Keep::Condition { values: &values, keep_on_true: true, }, Replacement::Aligned(other))?
    .execute(&mut crate::MemoryBudget::host_default())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_arithmetic_bits;
#[cfg(test)]
mod tests_convert;
#[cfg(test)]
mod tests_datetime;
#[cfg(test)]
mod tests_dtype_rules;
#[cfg(test)]
mod tests_exact;
#[cfg(test)]
mod tests_fold;
#[cfg(test)]
mod tests_layout;
#[cfg(test)]
mod tests_na;
#[cfg(test)]
mod tests_overflow;

pub(crate) mod calendar;
pub use calendar::{DatetimeField, DatetimeName, DatetimePredicate};
pub(crate) mod capacity;
pub use capacity::{admit_column_bytes, distinct_column_bytes, na_storage_bytes, sum_column_bytes, ColumnIdentity};

pub mod plan;
pub use plan::{
    plan_astype_unbuilt, plan_cast_unbuilt, plan_column_op, AdmittedColumnOps, ArithOp, ColumnOp,
    ColumnOpAction, ColumnOpPlan, OperandShape, UnaryOp,
};
