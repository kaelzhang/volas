//! Arrow imports borrow immutable matching buffers or convert into owned storage. Every
//! import is planned first: what each column materializes — and the live slices of any
//! buffer Rust cannot read where it lies, copied before the column is read — is counted
//! and admitted against the import's shared memory budget before any of it is allocated.

use std::borrow::Cow;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_data::ArrayData;
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{AdmittedWorkspace, WorkspaceSlot};
use volas_core::{
    AdmittedPlan, BufferKind, Column, FloatNaNMode, Lifetime, MaterializationPlan, MemoryBudget,
    PlanSlot, Result, SharingMode, TextCastPrice, Validity, ValiditySpec, VolasError,
};

use crate::align;
use crate::chunks::{self, Owned, Writer};
use crate::ffi::validate_imported;
use crate::borrow_primitive;

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows matching numeric and nanosecond datetime buffers.
    /// `true` takes an owned snapshot. Layout conversion allocates new buffers.
    pub copy: bool,
    /// The materialization peak includes final column storage, any masks built for
    /// borrowed columns, and the largest batch's alignment copies. Stream imports
    /// also include their owned batch and column directories. `None` sets the
    /// budget to the host's physical memory, which a larger value does not raise.
    pub max_bytes: Option<u64>,
    /// Whether to mark present floating-point NaNs as missing.
    pub nan_to_na: FloatNaNMode,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            copy: crate::DEFAULT_IMPORT_COPY,
            max_bytes: None,
            nan_to_na: FloatNaNMode::Preserve,
        }
    }
}

impl ImportOptions {
    pub(crate) fn data_options(self) -> BudgetImportOptions {
        BudgetImportOptions {
            copy: self.copy,
            nan_to_na: self.nan_to_na,
        }
    }
}

/// Data options for an Arrow import charged to a caller's memory budget.
#[derive(Clone, Copy, Debug)]
pub struct BudgetImportOptions {
    /// Whether to take an owned snapshot of buffers that could otherwise be borrowed.
    pub copy: bool,
    /// Whether to mark present floating-point NaNs as missing.
    pub nan_to_na: FloatNaNMode,
}

pub(crate) enum ImportBudget<'a> {
    Standalone(Option<u64>),
    Caller(&'a mut MemoryBudget),
}

impl ImportBudget<'_> {
    pub(crate) fn run<T>(
        self,
        run: impl FnOnce(&mut MemoryBudget, bool) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Standalone(max_bytes) => run(&mut MemoryBudget::with_cap(max_bytes), true),
            Self::Caller(budget) => run(budget, false),
        }
    }
}

/// Admit one peak using the public standalone error or the caller ledger's error.
pub(crate) fn check_import_peak(
    budget: &MemoryBudget, standalone: bool, rows: usize, peak: u128, role: &'static str,
) -> Result<()> {
    if standalone {
        if let Some(message) = budget.over_budget_message(peak, "the Arrow import", "max_bytes") {
            return Err(VolasError::Value(message));
        }
    }
    budget.check_transient(rows, peak, role)
}

/// Import immutable Arrow data, borrowing matching buffers by default.
/// The producer and every alias must never write borrowed memory while columns or views survive.
#[cfg(test)]
pub(crate) fn column_from_arrow(src: &ArrayRef) -> Result<Column> {
    column_from_arrow_with(src, ImportOptions::default())
}

/// Import with explicit options. With `copy=false`, the producer and every alias must
/// never write borrowed memory again while imported columns or views survive. Layouts
/// needing conversion still copy. An import that would materialize more than its
/// budget (`max_bytes`, at most the host's physical memory) is refused before it
/// allocates.
#[cfg(test)]
pub(crate) fn column_from_arrow_with(src: &ArrayRef, options: ImportOptions) -> Result<Column> {
    materialize_column(
        Imported::Readable(src.clone()),
        options.data_options(),
        ImportBudget::Standalone(options.max_bytes),
    )
}

/// One column of Arrow data an import reads.
#[repr(C)]
pub(crate) enum Imported {
    /// Validated, with every buffer where Rust borrows it.
    Readable(ArrayRef),
    /// Valid Arrow whose layout puts a buffer where Rust cannot borrow it (a string
    /// view or a decimal on Arrow's 8-byte alignment, not Rust's 16): read through
    /// checked byte views until the admitted import copies the `copies` bytes of its
    /// live slices, then validated and read as a copy.
    Unaligned { data: ArrayData, copies: u128 },
}

impl Imported {
    /// A column a foreign producer handed over (a C-Data array, or a stream batch's
    /// column) as arrow-rs built it, unchecked: its buffers held to Arrow's alignment,
    /// and validated now unless one lies where Rust cannot borrow it.
    pub(crate) fn foreign(data: ArrayData) -> Result<Self> {
        Ok(match align::unborrowable(&data)? {
            None => Self::Readable(make_array(validate_imported(data)?)),
            Some(copies) => Self::Unaligned { data, copies },
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Readable(src) => src.len(),
            Self::Unaligned { data, .. } => data.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn null_count(&self) -> usize {
        match self {
            Self::Readable(src) => src.null_count(),
            Self::Unaligned { data, .. } => data.null_count(),
        }
    }

    pub(crate) fn data_type(&self) -> &DataType {
        match self {
            Self::Readable(src) => src.data_type(),
            Self::Unaligned { data, .. } => data.data_type(),
        }
    }

    pub(crate) fn array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Readable(src) => Some(src),
            Self::Unaligned { .. } => None,
        }
    }

    pub(crate) fn needs_validity(&self, mode: FloatNaNMode) -> Result<bool> {
        chunks::needs_validity(self, mode)
    }

    pub(crate) fn data(&self) -> Cow<'_, ArrayData> {
        match self {
            Self::Readable(src) => Cow::Owned(src.to_data()),
            Self::Unaligned { data, .. } => Cow::Borrowed(data),
        }
    }

    /// The column as an array read in place: an unaligned one first copied within
    /// `scratch` (`live` bytes of which are held) and validated.
    fn readable(&self, scratch: &AdmittedWorkspace, live: &mut u128) -> Result<ArrayRef> {
        match self {
            Self::Readable(src) => Ok(src.clone()),
            Self::Unaligned { data, .. } => {
                Ok(make_array(validate_imported(align::realigned(data, scratch, live)?)?))
            }
        }
    }
}

/// Import one column. A dense float borrow has a zero-byte peak and requires no
/// materialization plan.
pub(crate) fn materialize_column(
    column: Imported,
    options: BudgetImportOptions,
    budget: ImportBudget<'_>,
) -> Result<Column> {
    if let Some(borrowed) = dense_float_borrow(&column, options) {
        return borrowed;
    }
    let rows = column.len();
    budget.run(|budget, standalone| {
        materialize_batches([[column]], rows, options, budget, standalone, "Arrow import", 0)
            .map(|mut cols| cols.swap_remove(0))
    })
}

fn dense_float_borrow(column: &Imported, options: BudgetImportOptions) -> Option<Result<Column>> {
    let (src, layout) = borrowable(column, true, options)?;
    (options.nan_to_na == FloatNaNMode::Preserve
        && src.null_count() == 0 && matches!(layout, Shared::F64 | Shared::F32))
        .then(|| borrow_values(src, layout, Validity::dense()))
}

/// Exact `(peak, retained)` bytes for one column, including all chunks and
/// the largest chunk's alignment workspace.
pub fn column_import_budget(
    inputs: &[crate::ArrowInput],
    options: BudgetImportOptions,
) -> Result<(u128, u128)> {
    if inputs.is_empty() {
        return Ok((0, 0));
    }
    let rows = check_column_chunks(inputs)?;
    let chunks = || inputs.iter().map(crate::ArrowInput::imported);
    let (_, kind, sharing) = plan_column_storage(inputs[0].imported(), inputs.len() == 1, rows, options, chunks)?;
    let mut buffers = MaterializationPlan::new("Arrow import", rows);
    buffers.push(kind, sharing, Lifetime::Persistent);
    if let Some(bytes) = alignment_bytes(inputs.iter().map(AsRef::as_ref)) {
        buffers.push_workspace(0, bytes);
    }
    Ok((buffers.peak_bytes(), buffers.persistent_bytes()))
}

/// Import the already validated chunks used by the caller's column quote.
pub fn column_from_inputs_in_budget(
    inputs: Vec<crate::ArrowInput>,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    role: &'static str,
) -> Result<Column> {
    import_column_inputs(inputs, options, budget, role)
}

pub(crate) fn import_column_inputs(
    inputs: impl AsRef<[crate::ArrowInput]> + IntoIterator<Item = crate::ArrowInput>,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    role: &'static str,
) -> Result<Column> {
    let rows = check_column_chunks(inputs.as_ref())?;
    if let [input] = inputs.as_ref() {
        if let Some(borrowed) = dense_float_borrow(input.imported(), options) {
            return borrowed;
        }
    }
    materialize_batches(inputs, rows, options, budget, false, role, 0)
        .map(|mut cols| cols.swap_remove(0))
}

fn check_column_chunks(inputs: &[crate::ArrowInput]) -> Result<usize> {
    let Some(first) = inputs.first() else { return Ok(0) };
    inputs.iter().try_fold(0usize, |rows, input| {
        if first.schema() != input.schema() || first.imported().data_type() != input.imported().data_type() {
            return Err(VolasError::DType("Arrow chunks must share a column schema".into()));
        }
        rows.checked_add(input.rows())
            .ok_or_else(|| volas_core::materialization::capacity_overflow("Arrow chunk row count"))
    })
}

impl AsRef<[Imported]> for crate::ArrowInput {
    fn as_ref(&self) -> &[Imported] {
        std::slice::from_ref(self.imported())
    }
}

/// Plan the import and admit it while its input directory is still funded.
pub(crate) fn materialize_batches<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    standalone: bool,
    role: &'static str,
    directory_bytes: u128,
) -> Result<Vec<Column>> {
    if directory_bytes != 0 {
        check_import_peak(budget, standalone, rows, directory_bytes, "Arrow import entries")?;
    }
    let planned = plan_import(batches.as_ref().iter().map(AsRef::as_ref), rows, options, role)?;
    // Caller refusals use MaterializationPlan's original row-count diagnostic.
    if standalone {
        check_import_peak(budget, true, rows, planned.buffers.peak_bytes().saturating_add(directory_bytes), role)?;
    }
    let mut scope = budget.scope();
    if directory_bytes != 0 {
        scope.charge_persistent(rows, directory_bytes, "Arrow import entries")?;
        scope.mark_transient();
    }
    let cols = admit_and_materialize(batches, planned, options.nan_to_na, &mut scope)?;
    scope.commit();
    Ok(cols)
}

/// Admit final storage and the largest batch's alignment copies, then write and
/// release one producer batch at a time.
fn admit_and_materialize<B: AsRef<[Imported]>>(
    batches: impl IntoIterator<Item = B>,
    planned: Planned,
    mode: FloatNaNMode,
    budget: &mut MemoryBudget,
) -> Result<Vec<Column>> {
    let Planned { buffers, columns, copies } = planned;
    let fallback_workspace = budget.workspace("arrow import alignment");
    let mut scope = budget.scope();
    let mut admitted = buffers.admit(&mut scope)?;
    let scratch = match copies {
        Some(slot) => admitted.workspace(slot)?,
        None => fallback_workspace,
    };
    let mut builds = reserve_entries(columns.len(), "Arrow import entries")?;
    for (storage, slot) in columns {
        builds.push(match storage {
            Storage::Borrow { src, layout, mask } => {
                Build::Borrowed(borrow(&src, layout, slot, &mut admitted, mask, mode)?)
            },
            Storage::Own(owned) => Build::Writing(owned.allocate(slot, &mut admitted)?),
        });
    }
    for batch in batches {
        // Scratch and producer references fall out of scope before the next batch.
        let mut live = 0;
        let batch = batch.as_ref();
        let mut readable = reserve_entries(batch.len(), "Arrow import entries")?;
        for column in batch {
            readable.push(column.readable(&scratch, &mut live)?);
        }
        for (build, src) in builds.iter_mut().zip(&readable) {
            if let Build::Writing(writer) = build {
                writer.copy(src)?;
            }
        }
    }
    let mut output = reserve_entries(builds.len(), "Arrow import entries")?;
    for build in builds {
        output.push(match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer.finish()?,
        });
    }
    admitted.finish();
    scope.commit();
    Ok(output)
}

/// Admit a directory replacement beside its old capacity and the allocations
/// that will coexist with the new directory.
#[doc(hidden)]
pub fn grow_import_directory<T>(
    entries: &mut Vec<T>, max: usize, rows: usize, (new_entry_bytes, lower): (u128, u128),
    standalone: bool, budget: &mut MemoryBudget, role: &'static str,
) -> Result<()> {
    let count = entries.len().checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
    let old = entries.capacity();
    let new = old.max(volas_core::materialization::growth_capacity(old, count).min(max));
    let step = size_of::<T>() as u128;
    let resize = if new > old { new as u128 * step } else { 0 };
    let extra = (new - old) as u128 * step + new_entry_bytes;
    std::alloc::Layout::array::<T>(new)
        .map_err(|_| volas_core::materialization::capacity_overflow(role))?;
    check_import_peak(budget, standalone, rows, resize.max(extra.saturating_add(lower)), role)?;
    if new > old {
        volas_core::reserve_row_storage(count, role, |_| entries.try_reserve_exact(new - entries.len()))?;
    }
    let actual = (entries.capacity() - old) as u128 * step + new_entry_bytes;
    let mut charge = budget.scope();
    charge.charge_persistent(rows, actual, role)?;
    charge.commit();
    Ok(())
}

/// At most one of the planning, active batch, and final output directories is
/// live beside the builders. Each is reserved exactly to the schema width.
pub(crate) fn stream_materialization_directory(width: usize) -> u128 {
    let beside_builds = size_of::<(Storage, PlanSlot)>()
        .max(size_of::<ArrayRef>())
        .max(size_of::<Column>());
    width as u128 * (size_of::<Build>() + beside_builds) as u128
}

pub(crate) fn reserve_entries<T>(len: usize, role: &'static str) -> Result<Vec<T>> {
    std::alloc::Layout::array::<T>(len)
        .map_err(|_| volas_core::materialization::capacity_overflow(role))?;
    let mut values = Vec::new();
    volas_core::reserve_row_storage(len, role, |n| values.try_reserve_exact(n))?;
    Ok(values)
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
#[repr(C)]
enum Build {
    Borrowed(Column),
    Writing(Writer),
}

/// An import's plan: each column's storage with its slot, and the workspace the
/// copies of its unaligned columns take (all held together until their batch is
/// written).
struct Planned {
    buffers: MaterializationPlan,
    columns: Vec<(Storage, PlanSlot)>,
    copies: Option<WorkspaceSlot>,
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan_import<'a>(
    batches: impl ExactSizeIterator<Item = &'a [Imported]> + Clone,
    rows: usize,
    options: BudgetImportOptions,
    role: &'static str,
) -> Result<Planned> {
    let first = batches.clone().next().ok_or_else(|| {
        VolasError::Value("expected at least one Arrow batch".into())
    })?;
    let single = batches.len() == 1;
    let mut buffers = MaterializationPlan::new(role, rows);
    let mut columns = reserve_entries(first.len(), "Arrow import entries")?;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.clone().map(move |batch| &batch[i]);
        let (storage, kind, sharing) = plan_column_storage(column, single, rows, options, chunks)?;
        let slot = buffers.push(kind, sharing, Lifetime::Persistent);
        columns.push((storage, slot));
    }
    let copies = alignment_bytes(batches).map(|bytes| buffers.push_workspace(0, bytes));
    Ok(Planned { buffers, columns, copies })
}

fn plan_column_storage<'a, I: Iterator<Item = &'a Imported>>(
    column: &'a Imported, single: bool, rows: usize, options: BudgetImportOptions,
    chunks: impl FnOnce() -> I,
) -> Result<(Storage, BufferKind, SharingMode)> {
    let mode = options.nan_to_na;
    if let Some((src, layout)) = borrowable(column, single, options) {
        let mask = column.needs_validity(mode)?;
        let (kind, sharing) = borrowed_storage(src.len(), mask);
        Ok((Storage::Borrow { src: src.clone(), layout, mask }, kind, sharing))
    } else {
        let owned = Owned::plan(column.data_type(), rows, chunks(), mode)?;
        let kind = owned.storage();
        Ok((Storage::Own(owned), kind, SharingMode::Owned))
    }
}

fn alignment_bytes<'a>(batches: impl Iterator<Item = &'a [Imported]>) -> Option<u128> {
    batches.filter_map(|batch| {
        batch.iter().filter_map(|column| match column {
            Imported::Readable(_) => None,
            Imported::Unaligned { copies, .. } => Some(*copies),
        }).reduce(u128::saturating_add)
    }).max()
}

/// What borrowing `src` builds: its missing-value mask, if it has missing values.
fn borrowed_storage(rows: usize, mask: bool) -> (BufferKind, SharingMode) {
    let (validity, sharing) = if mask {
        (ValiditySpec::Bitmap { rows }, SharingMode::Owned)
    } else {
        (ValiditySpec::None, SharingMode::ZeroCopy)
    };
    (BufferKind::Overhead { bytes: validity.bytes() }, sharing)
}

#[derive(Clone, Copy)]
enum Shared {
    F64,
    F32,
    I64,
    I32,
    Instant,
}

fn borrowable(
    column: &Imported,
    single: bool,
    options: BudgetImportOptions,
) -> Option<(&ArrayRef, Shared)> {
    column.array().filter(|_| single && !options.copy)
        .and_then(|src| shared(src.data_type()).map(|layout| (src, layout)))
}

/// Matching values can be borrowed while validity is rebuilt independently.
pub(crate) fn can_borrow_type(dtype: &DataType) -> bool {
    shared(dtype).is_some()
}

fn shared(dtype: &DataType) -> Option<Shared> {
    match dtype {
        DataType::Float64 => Some(Shared::F64),
        DataType::Float32 => Some(Shared::F32),
        DataType::Int64 => Some(Shared::I64),
        DataType::Int32 => Some(Shared::I32),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Some(Shared::Instant),
        _ => None,
    }
}

/// A column over `src`'s buffers in the layout [`shared`] found.
fn borrow(
    src: &ArrayRef, layout: Shared, slot: PlanSlot, admitted: &mut AdmittedPlan, mask: bool, mode: FloatNaNMode,
) -> Result<Column> {
    let validity = if mask {
        admitted.alloc_validity_from_iter(slot, src.len(), (0..src.len()).map(|i| {
            chunks::present(src, i, mode)
        }))?
    } else {
        Validity::dense()
    };
    borrow_values(src, layout, validity)
}

fn borrow_values(src: &ArrayRef, layout: Shared, validity: Validity) -> Result<Column> {
    match layout {
        Shared::F64 => Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values()), validity),
        Shared::F32 => Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values()), validity),
        Shared::I64 => Column::from_i64_buffer(borrow_primitive(src.as_primitive::<Int64Type>().values()), validity),
        Shared::I32 => Column::from_i32_buffer(borrow_primitive(src.as_primitive::<Int32Type>().values()), validity),
        Shared::Instant => Column::from_datetime_buffer(
            borrow_primitive(src.as_primitive::<TimestampNanosecondType>().values()), validity,
        ),
    }
}

/// The price of casting the decoded Arrow cells to text, before materialization.
pub(crate) fn text_cast_price(column: &Imported, mode: FloatNaNMode) -> Result<Option<TextCastPrice>> {
    chunks::text_cast_price(&column.data(), mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_the_host_memory_unless_max_bytes_tightens_it() {
        let host = volas_core::host_memory();
        let host_peak = u128::from(host);
        let limit = |max_bytes| ImportOptions { max_bytes, ..ImportOptions::default() };
        let guard = |cap, peak| {
            ImportBudget::Standalone(cap).run(|budget, standalone| {
                check_import_peak(budget, standalone, 0, peak, "Arrow import")?;
                Ok(budget.limit())
            })
        };
        assert_eq!(guard(None, host_peak).unwrap(), host_peak);
        let error = guard(None, host_peak + 1).unwrap_err();
        let expected = format!("would materialize {} bytes, over the host's physical memory of {host} bytes", host_peak + 1);
        assert!(matches!(&error, VolasError::Value(msg) if msg.contains(&expected)), "{error}");
        let error = guard(Some(u64::MAX), host_peak + 1).unwrap_err();
        assert!(matches!(&error, VolasError::Value(msg) if msg.contains("physical memory")), "{error}");
        assert_eq!(guard(Some(10), 10).unwrap(), 10);
        let error = guard(Some(10), 11).unwrap_err();
        assert!(matches!(&error, VolasError::Value(msg) if msg.contains("would materialize 11 bytes, over max_bytes=10")), "{error}");
        assert_eq!(ImportOptions::default(), limit(None));
    }

    #[test]
    fn a_float_remask_charges_only_validity_and_preserves_the_borrow() {
        use arrow_array::Float32Array;

        let array = Float32Array::from(vec![1.0, f32::from_bits(0x7fc0_1234)]);
        let pointer = array.values().as_ptr();
        let src: ArrayRef = std::sync::Arc::new(array);
        let dense = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(0), ..Default::default() }).unwrap();
        let volas_core::ColumnView::F32(values, validity) = dense.view() else { panic!("expected float32") };
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values[1].to_bits(), 0x7fc0_1234);
        assert!(!validity.has_nulls());

        let options = ImportOptions { max_bytes: Some(8), nan_to_na: FloatNaNMode::AsNA, ..Default::default() };
        let masked = column_from_arrow_with(&src, options).unwrap();
        let volas_core::ColumnView::F32(values, validity) = masked.view() else { panic!("expected float32") };
        assert_eq!(values.as_ptr(), pointer);
        assert!(validity.is_valid(0) && !validity.is_valid(1));
        let error = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(7), ..options }).unwrap_err();
        assert!(error.to_string().contains("would materialize 8 bytes"));
    }

    #[test]
    fn a_mask_holds_one_bit_per_cell_in_whole_words() {
        assert_eq!([0, 1, 64, 65, 1 << 20].map(|rows| ValiditySpec::Bitmap { rows }.bytes()), [0, 8, 8, 16, 1 << 17]);
    }

    #[test]
    fn unaligned_needs_validity_matches_readable_for_null_and_nan_as_na() {
        use std::sync::Arc;
        use arrow_array::types::Int8Type;
        use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

        let f64_array = Float64Array::from(vec![1.0_f64, f64::NAN]);
        let f64_unaligned = Imported::Unaligned { data: f64_array.to_data(), copies: 0 };
        let f64_readable = Imported::Readable(Arc::new(f64_array));
        assert!(f64_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!f64_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
        assert_eq!(
            f64_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap(),
            f64_readable.needs_validity(FloatNaNMode::AsNA).unwrap(),
        );
        assert_eq!(
            f64_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap(),
            f64_readable.needs_validity(FloatNaNMode::Preserve).unwrap(),
        );

        let f32_unaligned = Imported::Unaligned {
            data: Float32Array::from(vec![1.0_f32, f32::NAN]).to_data(),
            copies: 0,
        };
        assert!(f32_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!f32_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());

        let null_unaligned = Imported::Unaligned { data: NullArray::new(2).to_data(), copies: 0 };
        assert!(null_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
        assert!(null_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());

        let empty_null = Imported::Unaligned { data: NullArray::new(0).to_data(), copies: 0 };
        assert!(!empty_null.needs_validity(FloatNaNMode::Preserve).unwrap());

        let dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
        let dict = DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_values).unwrap();
        let dict_unaligned = Imported::Unaligned { data: dict.to_data(), copies: 0 };
        assert!(dict_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!dict_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());

        let null_values: ArrayRef = Arc::new(NullArray::new(1));
        let null_dict = DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8]), null_values).unwrap();
        let null_dict_unaligned = Imported::Unaligned { data: null_dict.to_data(), copies: 0 };
        assert!(null_dict_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
    }

    #[test]
    fn planning_writing_and_borrowing_agree_on_presence_for_dict_null_and_nan_as_na() {
        use std::sync::Arc;
        use arrow_array::types::Int8Type;
        use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

        let check = |src: &ArrayRef, mode: FloatNaNMode, expected: &[bool]| {
            let expected_mask = expected.iter().any(|&v| !v);
            let readable = Imported::Readable(src.clone());
            let unaligned = Imported::Unaligned { data: src.to_data(), copies: 0 };
            assert_eq!(readable.needs_validity(mode).unwrap(), expected_mask);
            assert_eq!(unaligned.needs_validity(mode).unwrap(), expected_mask);

            let row_present: Vec<bool> = (0..src.len()).map(|i| chunks::present(src, i, mode)).collect();
            assert_eq!(row_present, expected);

            for copy in [false, true] {
                let col = column_from_arrow_with(
                    src,
                    ImportOptions { copy, max_bytes: None, nan_to_na: mode },
                )
                .unwrap();
                assert_eq!(col.len(), expected.len());
                assert_eq!(col.validity().has_nulls(), expected_mask);
                let actual: Vec<bool> = (0..col.len()).map(|i| col.is_valid(i)).collect();
                assert_eq!(actual, expected);
            }
        };

        // Float64 with NaN, including sliced window excluding the NaN.
        let f64_full: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN, 3.0]));
        check(&f64_full, FloatNaNMode::AsNA, &[true, false, true]);
        check(&f64_full, FloatNaNMode::Preserve, &[true, true, true]);
        let f64_tail = f64_full.slice(2, 1);
        check(&f64_tail, FloatNaNMode::AsNA, &[true]);
        let f64_finite: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, 2.0]));
        check(&f64_finite, FloatNaNMode::AsNA, &[true, true]);

        // Float32 with NaN and all-finite.
        let f32_nan: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
        check(&f32_nan, FloatNaNMode::AsNA, &[true, false]);
        check(&f32_nan, FloatNaNMode::Preserve, &[true, true]);
        let f32_finite: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, 2.0]));
        check(&f32_finite, FloatNaNMode::AsNA, &[true, true]);

        // Null-typed arrays (non-empty and empty).
        let null_two: ArrayRef = Arc::new(NullArray::new(2));
        check(&null_two, FloatNaNMode::Preserve, &[false, false]);
        check(&null_two, FloatNaNMode::AsNA, &[false, false]);
        let null_empty: ArrayRef = Arc::new(NullArray::new(0));
        check(&null_empty, FloatNaNMode::Preserve, &[]);
        check(&null_empty, FloatNaNMode::AsNA, &[]);

        // Dictionary over Float64 with referenced vs unreferenced NaN.
        let f64_dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
        let f64_dict_ref_nan: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), f64_dict_values.clone()).unwrap(),
        );
        check(&f64_dict_ref_nan, FloatNaNMode::AsNA, &[true, false]);
        check(&f64_dict_ref_nan, FloatNaNMode::Preserve, &[true, true]);
        let f64_dict_unref_nan: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), f64_dict_values).unwrap(),
        );
        check(&f64_dict_unref_nan, FloatNaNMode::AsNA, &[true, true]);

        // Dictionary over Float32 with referenced NaN.
        let f32_dict_values: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
        let f32_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), f32_dict_values).unwrap(),
        );
        check(&f32_dict, FloatNaNMode::AsNA, &[true, false]);
        check(&f32_dict, FloatNaNMode::Preserve, &[true, true]);

        // Dictionary over NullArray.
        let null_dict_values: ArrayRef = Arc::new(NullArray::new(1));
        let null_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), null_dict_values).unwrap(),
        );
        check(&null_dict, FloatNaNMode::Preserve, &[false, false]);
        check(&null_dict, FloatNaNMode::AsNA, &[false, false]);

        // Dictionary with null key, null leaf value, and nested dictionary with null inner key.
        let valid_leaf: ArrayRef = Arc::new(Float64Array::from(vec![10.0_f64, 20.0]));
        let dict_null_key: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![Some(0i8), None]), valid_leaf).unwrap(),
        );
        check(&dict_null_key, FloatNaNMode::AsNA, &[true, false]);

        let nullable_leaf: ArrayRef = Arc::new(Float64Array::from(vec![Some(10.0_f64), None]));
        let dict_null_leaf: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), nullable_leaf).unwrap(),
        );
        check(&dict_null_leaf, FloatNaNMode::Preserve, &[true, false]);

        let nested_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_null_key).unwrap(),
        );
        check(&nested_dict, FloatNaNMode::Preserve, &[true, false]);
    }
}
