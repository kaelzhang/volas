//! Arrow imports borrow immutable matching buffers or convert into owned storage. Every
//! import is planned first: what each column materializes — and the live slices of any
//! buffer Rust cannot read where it lies, copied before the column is read — is counted
//! and admitted against the import's shared memory budget before any of it is allocated.

use std::borrow::Cow;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{
    capacity_overflow, AdmittedVec, AdmittedWorkspace, BudgetScope,
};
use volas_core::{
    Buffer, Column, DType, FloatNaNMode, MemoryBudget, MembershipInput, MembershipValue, Result,
    Scalar, TextCastPrice, Validity, VolasError,
};

use crate::align;
use crate::chunks::{self, FundedValidity, Owned, Writer};
use crate::ffi::validate_imported;
use crate::ffi::ArrowInput;

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows matching numeric and nanosecond datetime buffers.
    /// `true` takes an owned snapshot. Layout conversion allocates new buffers.
    pub copy: bool,
    /// The materialization peak includes final column storage, retained foreign
    /// values, rebuilt masks and alignment copies. Stream imports also include
    /// their owned batch and column directories. `None` sets the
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

/// Map an explicit standalone `max_bytes` refusal to `VolasError::Value`,
/// preserving host physical-memory and allocator refusals as `VolasError::Memory`.
pub(crate) fn map_standalone_cap(
    budget: &MemoryBudget,
    standalone: bool,
    err: VolasError,
) -> VolasError {
    if standalone && budget.is_explicit_cap_refusal(&err) {
        if let VolasError::Memory(message) = err {
            return VolasError::Value(format!(
                "the Arrow import exceeds max_bytes={}: {message}",
                budget.limit()
            ));
        }
    }
    err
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
        options,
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

    /// Read in place, or realign the checked window on the serving ledger before validating it.
    fn readable(&self, scope: &mut BudgetScope<'_>) -> Result<ArrayRef> {
        match self {
            Self::Readable(src) => Ok(src.clone()),
            Self::Unaligned { data, .. } => {
                Ok(make_array(validate_imported(align::realigned(data, scope)?)?))
            }
        }
    }
}

/// A checked, budgeted directory of consumed chunks. Chunks stay owned by
/// the import until they have been read or their backing storage is transferred.
pub struct ArrowColumnImport {
    options: BudgetImportOptions,
    workspace: AdmittedWorkspace,
    inputs: Option<AdmittedVec<ArrowInput>>,
    rows: usize,
}

impl ArrowColumnImport {
    pub fn new(options: BudgetImportOptions, scope: &BudgetScope<'_>) -> Self {
        Self::new_in(options, scope)
    }

    pub fn new_in(options: BudgetImportOptions, budget: &MemoryBudget) -> Self {
        Self { options, workspace: budget.workspace("Arrow import chunks"), inputs: None, rows: 0 }
    }

    pub fn push(&mut self, input: ArrowInput) -> Result<()> {
        if let Some(first) = self.inputs.as_ref().and_then(|inputs| inputs.as_slice().first()) {
            if first.imported().data_type() != input.imported().data_type() {
                return Err(VolasError::DType("Arrow chunks must share a column schema".into()));
            }
        }
        let rows = self.rows.checked_add(input.rows())
            .ok_or_else(|| capacity_overflow("Arrow chunk row count"))?;
        volas_core::admit_rows(rows)?;
        if let Some(inputs) = &mut self.inputs {
            inputs.try_push(input, &self.workspace)?;
        } else {
            let mut inputs = self.workspace.vec(1)?;
            inputs.try_push(input, &self.workspace)?;
            self.inputs = Some(inputs);
        }
        self.rows = rows;
        Ok(())
    }

    pub fn push_standalone(&mut self, input: ArrowInput, budget: &MemoryBudget) -> Result<()> {
        let next_len = self.inputs.as_ref().map_or(1, |inputs| inputs.len() + 1);
        let cur_cap = self.inputs.as_ref().map_or(0, AdmittedVec::capacity);
        if next_len > cur_cap {
            let new_cap = if cur_cap == 0 {
                1
            } else {
                let max = (budget.remaining().min(isize::MAX as u128) as usize)
                    / size_of::<ArrowInput>();
                next_len.max(cur_cap.saturating_mul(2).min(max))
            };
            let bytes = std::alloc::Layout::array::<ArrowInput>(new_cap)
                .map_err(|_| capacity_overflow("Arrow import chunks"))?
                .size();
            check_import_peak(budget, true, next_len, bytes as u128, "Arrow import chunks")?;
        }
        self.push(input).map_err(|err| map_standalone_cap(budget, true, err))
    }

    pub fn planned_bytes(&self) -> Result<(u128, u128)> {
        let Some(inputs) = &self.inputs else {
            return Ok((0, 0));
        };
        let slice = inputs.as_slice();
        if slice.is_empty() {
            return Ok((0, 0));
        }
        let first = slice[0].imported();
        let single = slice.len() == 1;
        let (_storage, owned_bytes) = plan_column_storage(
            first,
            single,
            self.rows,
            self.options,
            || slice.iter().map(ArrowInput::imported),
        )?;
        let alignment_bytes = alignment_bytes(slice.iter().map(AsRef::as_ref));
        let descriptor_bytes = (slice.len() as u128)
            .checked_mul(size_of::<ArrowInput>() as u128)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        let peak = owned_bytes
            .checked_add(alignment_bytes)
            .and_then(|bytes| bytes.checked_add(descriptor_bytes))
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        Ok((peak, owned_bytes))
    }

    /// Planned `(peak, retained)` excluding the chunk directory already charged
    /// to this import's workspace.
    pub fn payload_bytes(&self) -> Result<(u128, u128)> {
        let Some(inputs) = &self.inputs else {
            return Ok((0, 0));
        };
        let slice = inputs.as_slice();
        if slice.is_empty() {
            return Ok((0, 0));
        }
        let first = slice[0].imported();
        let single = slice.len() == 1;
        let (_storage, owned_bytes) = plan_column_storage(
            first,
            single,
            self.rows,
            self.options,
            || slice.iter().map(ArrowInput::imported),
        )?;
        let alignment_bytes = alignment_bytes(slice.iter().map(AsRef::as_ref));
        let peak = owned_bytes
            .checked_add(alignment_bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        Ok((peak, owned_bytes))
    }

    pub fn finish(self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        self.finish_with_role(scope, false, "Arrow import")
    }

    pub fn finish_standalone(self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        self.finish_with_role(scope, true, "Arrow import")
    }

    pub fn finish_on(self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let (inputs, _directory) = self.inputs
            .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?
            .into_parts();
        materialize_batches_with_role(inputs, self.rows, self.options, scope, false, "Arrow import")
            .map(|columns| columns.into_parts().0.swap_remove(0))
    }

    fn finish_with_role(
        self, scope: &mut BudgetScope<'_>, standalone: bool, role: &'static str,
    ) -> Result<Column> {
        self.check_scope(scope)?;
        let (inputs, _directory) = self.inputs
            .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?
            .into_parts();
        materialize_batches_with_role(inputs, self.rows, self.options, scope, standalone, role)
            .map(|columns| columns.into_parts().0.swap_remove(0))
    }

    pub fn with_membership<R>(
        self,
        scope: &mut BudgetScope<'_>,
        use_input: impl FnOnce(&[MembershipInput<'_>], &mut MemoryBudget) -> Result<R>,
    ) -> Result<R> {
        self.check_scope(scope)?;
        let mut scope = scope.scope();
        let is_empty = self.inputs.as_ref().is_none_or(|inputs| inputs.as_slice().is_empty());
        let is_null = self
            .inputs
            .as_ref()
            .and_then(|inputs| inputs.as_slice().first())
            .is_some_and(|first| first.schema().is_untyped_null());
        let is_uint64 = self
            .inputs
            .as_ref()
            .and_then(|inputs| inputs.as_slice().first())
            .is_some_and(|first| first.schema().is_uint64());
        let result = if is_empty || (is_null && self.rows == 0) {
            drop(self.inputs);
            use_input(&[], &mut scope)?
        } else if is_null {
            drop(self.inputs);
            let missing = [MembershipValue::Scalar(Scalar::NA(DType::F64))];
            use_input(&[MembershipInput::Values(&missing)], &mut scope)?
        } else if is_uint64 {
            let probe_ws = scope.workspace("isin values");
            let mut values = probe_ws.vec::<u64>(self.rows)?;
            let mut has_na = false;
            let (inputs, _directory) = self.inputs.expect("a first chunk exists").into_parts();
            for input in inputs {
                for value in input.uint64_probes() {
                    match value? {
                        Some(value) => values.try_push(value, &probe_ws)?,
                        None => has_na = true,
                    }
                }
            }
            use_input(&[MembershipInput::U64s { values: values.as_slice(), has_na }], &mut scope)?
        } else {
            let column = self.finish_with_role(&mut scope, false, "isin values")?;
            use_input(&[MembershipInput::Column(&column)], &mut scope)?
        };
        scope.commit();
        Ok(result)
    }

    fn check_scope(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let _same_ledger = self.workspace.reserve(0, 0)?.publish_from_scope(scope, 0)?;
        Ok(())
    }
}

pub(crate) fn materialize_column(column: Imported, options: ImportOptions) -> Result<Column> {
    let rows = column.len();
    let data_options = options.data_options();
    let mut budget = MemoryBudget::with_cap(options.max_bytes);
    let (storage, bytes) =
        plan_column_storage(&column, true, rows, data_options, || std::iter::once(&column))?;
    let align = match &column {
        Imported::Readable(_) => 0,
        Imported::Unaligned { copies, .. } => *copies,
    };
    let peak = bytes.checked_add(align).ok_or_else(|| capacity_overflow("Arrow import"))?;
    check_import_peak(&budget, true, rows, peak, "Arrow import")?;
    let mut scope = budget.scope();
    let data_ws = scope.workspace("Arrow import");
    let result = match storage {
        Storage::Borrow { src, layout, mask } => borrow_with_standalone(&src, layout, mask, data_options.nan_to_na, &data_ws, true)
            .map_err(|err| map_standalone_cap(&scope, true, err))?,
        Storage::Own(owned) => {
            let mut writer = owned.allocate(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            let readable = column.readable(&mut scope)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            writer.copy(&readable, &data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            writer.finish(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?
        }
    };
    scope.commit();
    Ok(result)
}

impl ArrowInput {
    pub fn planned_bytes(&self, options: BudgetImportOptions) -> Result<(u128, u128)> {
        let imported = self.imported();
        let (_storage, owned_bytes) = plan_column_storage(
            imported,
            true,
            self.rows(),
            options,
            || std::iter::once(imported),
        )?;
        let alignment = match imported {
            Imported::Readable(_) => 0,
            Imported::Unaligned { copies, .. } => *copies,
        };
        let peak = owned_bytes
            .checked_add(alignment)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        Ok((peak, owned_bytes))
    }
}

impl AsRef<[Imported]> for crate::ArrowInput {
    fn as_ref(&self) -> &[Imported] {
        std::slice::from_ref(self.imported())
    }
}

/// Plan and materialize while the consumed batches' directories are funded.
pub(crate) fn materialize_batches<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    standalone: bool,
) -> Result<AdmittedVec<Column>> {
    materialize_batches_with_role(batches, rows, options, budget, standalone, "Arrow import")
}

fn materialize_batches_with_role<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    standalone: bool,
    role: &'static str,
) -> Result<AdmittedVec<Column>> {
    let first = batches.as_ref().first()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let width = first.as_ref().len();
    check_import_peak(
        budget, standalone, rows, width as u128 * size_of::<Storage>() as u128,
        "Arrow column planning",
    )?;
    let mut scope = budget.scope();
    let workspace = scope.workspace("Arrow import directories");
    let planned = plan_import(batches.as_ref().iter().map(AsRef::as_ref), rows, options, &workspace)
        .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    let mut builds = import_vec(&scope, &workspace, width, standalone, "Arrow import builders")?;
    let mut output = import_vec(&scope, &workspace, width, standalone, "Arrow import output")?;
    let peak = planned.owned_bytes
        .checked_add(planned.alignment_bytes)
        .ok_or_else(|| capacity_overflow(role))?;
    check_import_peak(&scope, standalone, rows, peak, role)?;
    let Planned { columns, .. } = planned;
    let (columns, _plan_directory) = columns.into_parts();
    let data_ws = scope.workspace(role);
    for storage in columns {
        let build = match storage {
            Storage::Borrow { src, layout, mask } => {
                Build::Borrowed(
                    borrow(&src, layout, mask, options.nan_to_na, &data_ws)
                        .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
                )
            }
            Storage::Own(owned) => {
                Build::Writing(
                    owned.allocate(&data_ws)
                        .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
                )
            }
        };
        builds.try_push(build, &workspace)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    }
    for batch in batches {
        for (build, column) in builds.as_mut_slice().iter_mut().zip(batch.as_ref()) {
            if let Build::Writing(writer) = build {
                let readable = column.readable(&mut scope)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
                writer.copy(&readable, &data_ws)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
            }
        }
    }
    let (builds, _build_directory) = builds.into_parts();
    for build in builds {
        let column = match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer.finish(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
        };
        column.admit_storage_in(&mut scope)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
        output.try_push(column, &workspace)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    }
    scope.commit();
    Ok(output)
}

pub(crate) fn import_vec<T>(
    budget: &MemoryBudget, workspace: &AdmittedWorkspace, capacity: usize,
    standalone: bool, role: &'static str,
) -> Result<AdmittedVec<T>> {
    let bytes = std::alloc::Layout::array::<T>(capacity).map_err(|_| capacity_overflow(role))?.size();
    check_import_peak(budget, standalone, capacity, bytes as u128, role)?;
    workspace.with_role(role).vec(capacity)
}

pub(crate) fn reserve_entries<T>(len: usize, role: &'static str) -> Result<Vec<T>> {
    std::alloc::Layout::array::<T>(len)
        .map_err(|_| capacity_overflow(role))?;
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

/// The column layouts and the peak of the alignment copies held while writing
/// one column of a batch.
struct Planned {
    columns: AdmittedVec<Storage>,
    owned_bytes: u128,
    alignment_bytes: u128,
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan_import<'a>(
    batches: impl ExactSizeIterator<Item = &'a [Imported]> + Clone,
    rows: usize,
    options: BudgetImportOptions,
    workspace: &AdmittedWorkspace,
) -> Result<Planned> {
    let first = batches.clone().next().ok_or_else(|| {
        VolasError::Value("expected at least one Arrow batch".into())
    })?;
    let single = batches.len() == 1;
    let mut columns = workspace.vec(first.len())?;
    let mut owned_bytes = 0u128;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.clone().map(move |batch| &batch[i]);
        let (storage, bytes) = plan_column_storage(column, single, rows, options, chunks)?;
        owned_bytes = owned_bytes
            .checked_add(bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        columns.try_push(storage, workspace)?;
    }
    let alignment_bytes = alignment_bytes(batches);
    Ok(Planned { columns, owned_bytes, alignment_bytes })
}

fn plan_column_storage<'a, I: Iterator<Item = &'a Imported>>(
    column: &'a Imported, single: bool, rows: usize, options: BudgetImportOptions,
    chunks: impl FnOnce() -> I,
) -> Result<(Storage, u128)> {
    let mode = options.nan_to_na;
    if let Some((src, layout)) = borrowable(column, single, options) {
        let mask = column.needs_validity(mode)?;
        let mask_bytes = if mask {
            (src.len().div_ceil(64) as u128) * size_of::<u64>() as u128
        } else {
            0
        };
        Ok((Storage::Borrow { src: src.clone(), layout, mask }, mask_bytes))
    } else {
        let owned = Owned::plan(column.data_type(), rows, chunks(), mode)?;
        let bytes = owned.storage_bytes()?;
        Ok((Storage::Own(owned), bytes))
    }
}

fn alignment_bytes<'a>(batches: impl Iterator<Item = &'a [Imported]>) -> u128 {
    batches.flatten().filter_map(|column| match column {
        Imported::Readable(_) => None,
        Imported::Unaligned { copies, .. } => Some(*copies),
    }).max().unwrap_or(0)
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
    src: &ArrayRef,
    layout: Shared,
    mask: bool,
    mode: FloatNaNMode,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    borrow_with_standalone(src, layout, mask, mode, workspace, false)
}

fn borrow_with_standalone(
    src: &ArrayRef,
    layout: Shared,
    mask: bool,
    mode: FloatNaNMode,
    workspace: &AdmittedWorkspace,
    standalone: bool,
) -> Result<Column> {
    let host_budget;
    let validity_ws = if standalone {
        host_budget = MemoryBudget::host_default();
        host_budget.workspace("Arrow borrowed validity")
    } else {
        workspace.clone()
    };
    let validity = if mask {
        let mut builder = FundedValidity::new(src.len(), &validity_ws)?;
        builder.extend((0..src.len()).map(|i| chunks::present(src, i, mode)));
        builder.finish(&validity_ws)?
    } else {
        Validity::dense()
    };
    match layout {
        Shared::F64 => Column::from_f64_buffer(
            borrow_primitive(src.as_primitive::<Float64Type>().values()),
            validity,
        ),
        Shared::F32 => Column::from_f32_buffer(
            borrow_primitive(src.as_primitive::<Float32Type>().values()),
            validity,
        ),
        Shared::I64 => Column::from_i64_buffer(
            borrow_primitive(src.as_primitive::<Int64Type>().values()),
            validity,
        ),
        Shared::I32 => Column::from_i32_buffer(
            borrow_primitive(src.as_primitive::<Int32Type>().values()),
            validity,
        ),
        Shared::Instant => Column::from_datetime_buffer(
            borrow_primitive(src.as_primitive::<TimestampNanosecondType>().values()),
            validity,
        ),
    }
}

fn borrow_primitive<T: volas_core::Element + ArrowNativeType>(
    values: &ScalarBuffer<T>,
) -> Buffer<T> {
    let pointer = NonNull::new(values.as_ptr() as *mut T).unwrap_or(NonNull::dangling());
    let keepalive: Arc<dyn std::any::Any + Send + Sync> = Arc::new(values.inner().clone());
    // SAFETY: the cloned Arrow allocation keeps the typed window initialized
    // and alive. Import requires the producer to keep it immutable.
    unsafe { Buffer::from_foreign(pointer, values.len(), keepalive) }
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
            let budget = MemoryBudget::with_cap(cap);
            check_import_peak(&budget, true, 0, peak, "Arrow import")?;
            Ok(budget.limit())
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
    fn a_float_remask_preserves_the_borrow_and_nan_payload() {
        use arrow_array::Float32Array;

        let array = Float32Array::from(vec![1.0, f32::from_bits(0x7fc0_1234)]);
        let src: ArrayRef = std::sync::Arc::new(array);
        let dense = column_from_arrow_with(&src, ImportOptions::default()).unwrap();
        let volas_core::ColumnView::F32(values, validity) = dense.view() else { panic!("expected float32") };
        assert!(values.is_borrowed());
        assert_eq!(values[1].to_bits(), 0x7fc0_1234);
        assert!(!validity.has_nulls());

        let options = ImportOptions { nan_to_na: FloatNaNMode::AsNA, ..Default::default() };
        let masked = column_from_arrow_with(&src, options).unwrap();
        let volas_core::ColumnView::F32(values, validity) = masked.view() else { panic!("expected float32") };
        assert!(values.is_borrowed());
        assert!(validity.is_valid(0) && !validity.is_valid(1));
        let error = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(7), ..options }).unwrap_err();
        assert!(error.to_string().contains("max_bytes=7"));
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
