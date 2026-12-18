//! Arrow imports borrow immutable matching buffers or convert into owned storage.
//! All owned allocations, rebuilt validity masks, and alignment copies are funded
//! directly through [`AdmittedWorkspace`] on the caller's or standalone budget.

use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{Array, ArrayRef};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{
    capacity_overflow, vec_bytes, AdmittedVec, AdmittedWorkspace, BudgetScope,
};
use volas_core::{
    AdmittedValidityBuilder, Buffer, Column, DType, FloatNaNMode, MemoryBudget, MembershipInput,
    MembershipValue, Result, Scalar, Validity, VolasError,
};

use crate::arrow_error;
use crate::c_abi::{aligned_struct, check_array, released, validate_imported, Imported};
use crate::chunks::{self, Owned, Writer};
use crate::schema::ColumnSchema;

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows matching numeric and nanosecond datetime buffers.
    /// `true` takes an owned snapshot. Layout conversion allocates new buffers.
    pub copy: bool,
    /// Upper bound on materialized bytes (final column storage, rebuilt masks,
    /// alignment copies, and stream directories). `None` uses host physical memory.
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

/// Map a standalone Arrow budget refusal (explicit `max_bytes` or host physical
/// memory limit) to `VolasError::Value` using the public message contract,
/// preserving caller-budget and OS allocator refusals as `VolasError::Memory`.
pub(crate) fn map_standalone_cap(
    budget: &MemoryBudget,
    standalone: bool,
    err: VolasError,
) -> VolasError {
    if !standalone {
        return err;
    }
    if let VolasError::Memory(ref failure) = err {
        if budget.is_explicit_cap_refusal(&err) {
            if failure.requested_bytes > 0 {
                return VolasError::Value(format!(
                    "the Arrow import would materialize {} bytes, over max_bytes={}",
                    failure.requested_bytes,
                    budget.limit(),
                ));
            }
            return VolasError::Value(format!(
                "the Arrow import exceeds max_bytes={}: {}",
                budget.limit(),
                failure.message,
            ));
        }
        if !failure.explicit_cap && failure.requested_bytes > 0 && failure.limit_bytes > 0 {
            return VolasError::Value(format!(
                "the Arrow import would materialize {} bytes, over the host's physical memory of {} bytes",
                failure.requested_bytes,
                failure.limit_bytes,
            ));
        }
    }
    err
}

/// Import immutable Arrow data, borrowing matching buffers by default.
#[cfg(test)]
pub(crate) fn column_from_arrow(src: &ArrayRef) -> Result<Column> {
    column_from_arrow_with(src, ImportOptions::default())
}

/// Import with explicit options.
#[cfg(test)]
pub(crate) fn column_from_arrow_with(src: &ArrayRef, options: ImportOptions) -> Result<Column> {
    materialize_column(Imported::from_readable(src.clone()), options)
}

/// An Arrow array taken out of the two PyCapsule payload pointers of the
/// `__arrow_c_array__` protocol and admitted, nothing of it materialized yet.
pub struct ArrowInput {
    imported: Imported,
    schema: ColumnSchema,
}

impl ArrowInput {
    /// Move the array out of its capsule — leaving an empty (already-released) struct
    /// so the capsule's own destructor becomes a no-op — reading the schema, which its
    /// capsule still owns, and admit it.
    ///
    /// # Safety
    /// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
    /// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. For `copy=false`,
    /// all producer aliases must remain immutable for the borrow lifetime.
    pub unsafe fn from_c_capsules(
        array: *mut std::ffi::c_void,
        schema: *const std::ffi::c_void,
    ) -> Result<Self> {
        let (array, schema) = (
            array.cast::<FFI_ArrowArray>(),
            schema.cast::<FFI_ArrowSchema>(),
        );
        aligned_struct(array, "array")?;
        if array.is_null() || (*array).is_released() {
            return Err(released("array"));
        }
        let classification = ColumnSchema::from_c_schema(schema)?;
        let (at, to) = (array as usize, schema as usize);
        if at < to.saturating_add(size_of::<FFI_ArrowSchema>())
            && to < at.saturating_add(size_of::<FFI_ArrowArray>())
        {
            return Err(VolasError::Value(
                "the Arrow array and schema structs overlap".into(),
            ));
        }
        let _consumed = Consumed(array);
        let array = std::ptr::read(array);
        check_array(&array, &*schema)?;
        Ok(Self {
            imported: validate_imported(from_ffi(array, &*schema).map_err(arrow_error)?)?,
            schema: classification,
        })
    }

    /// The array's rows.
    pub fn rows(&self) -> usize {
        self.imported.len()
    }

    /// The validated import schema of this column.
    pub fn schema(&self) -> ColumnSchema {
        self.schema
    }

    /// Read unsigned comparison probes without applying the signed storage bound.
    pub(crate) fn uint64_probes(&self) -> impl Iterator<Item = Result<Option<u64>>> + '_ {
        let data = self.imported.data();
        (0..data.len()).map(move |row| {
            if !self.schema.is_uint64() {
                return Err(VolasError::Value("expected an Arrow UInt64 probe".into()));
            }
            chunks::uint64_probe_at(&data, row)
        })
    }

    pub(crate) fn imported(&self) -> &Imported {
        &self.imported
    }

    /// Import the array, under the crate's ownership contract for `options.copy`.
    pub fn into_column(self, options: ImportOptions) -> Result<Column> {
        materialize_column(self.imported, options)
    }

    /// Planned `(peak, retained)` bytes for importing this single array.
    pub fn planned_bytes(&self, options: BudgetImportOptions) -> Result<(u128, u128)> {
        let imported = self.imported();
        let (_storage, owned_bytes) = plan_column_storage(
            imported,
            true,
            self.rows(),
            options,
            || std::iter::once(imported),
        )?;
        let alignment = imported.alignment_bytes()?;
        let peak = owned_bytes
            .checked_add(alignment)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        Ok((peak, owned_bytes))
    }
}

/// Marks an array capsule consumed when dropped.
struct Consumed(*mut FFI_ArrowArray);

impl Drop for Consumed {
    fn drop(&mut self) {
        // SAFETY: the capsule's live, aligned array struct, whose contents were moved
        // into the import.
        unsafe { self.0.write(FFI_ArrowArray::empty()) }
    }
}

impl AsRef<[Imported]> for ArrowInput {
    fn as_ref(&self) -> &[Imported] {
        std::slice::from_ref(self.imported())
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
        Self {
            options,
            workspace: budget.workspace("Arrow import chunks"),
            inputs: None,
            rows: 0,
        }
    }

    pub fn push(&mut self, input: ArrowInput) -> Result<()> {
        if let Some(first) = self.inputs.as_ref().and_then(|inputs| inputs.as_slice().first()) {
            if first.imported().data_type() != input.imported().data_type() {
                return Err(VolasError::DType("Arrow chunks must share a column schema".into()));
            }
        }
        let rows = self
            .rows
            .checked_add(input.rows())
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
        self.push(input)
            .map_err(|err| map_standalone_cap(budget, true, err))
    }

    /// Planned `(peak, retained)` including the chunk directory.
    pub fn planned_bytes(&self) -> Result<(u128, u128)> {
        let Some(inputs) = &self.inputs else {
            return Ok((0, 0));
        };
        let slice = inputs.as_slice();
        if slice.is_empty() {
            return Ok((0, 0));
        }
        let (payload_peak, owned_bytes) = self.payload_bytes()?;
        let descriptor_bytes = (slice.len() as u128)
            .checked_mul(size_of::<ArrowInput>() as u128)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        let peak = payload_peak
            .checked_add(descriptor_bytes)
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
        let mut alignment_bytes = 0u128;
        for input in slice {
            alignment_bytes = alignment_bytes.max(input.imported().alignment_bytes()?);
        }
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
        let (inputs, _directory) = self
            .inputs
            .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?
            .into_parts();
        materialize_batches_with_role(inputs, self.rows, self.options, scope, false, "Arrow import")
            .map(|columns| columns.into_parts().0.swap_remove(0))
    }

    fn finish_with_role(
        self,
        scope: &mut BudgetScope<'_>,
        standalone: bool,
        role: &'static str,
    ) -> Result<Column> {
        self.check_scope(scope)?;
        let (inputs, _directory) = self
            .inputs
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
        let is_empty = self
            .inputs
            .as_ref()
            .is_none_or(|inputs| inputs.as_slice().is_empty());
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
            use_input(
                &[MembershipInput::U64s {
                    values: values.as_slice(),
                    has_na,
                }],
                &mut scope,
            )?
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
    let align = column.alignment_bytes()?;
    let peak = bytes
        .checked_add(align)
        .ok_or_else(|| capacity_overflow("Arrow import"))?;
    drop(
        budget
            .workspace("Arrow import")
            .reserve(rows, peak)
            .map_err(|err| map_standalone_cap(&budget, true, err))?,
    );
    let mut scope = budget.scope();
    let data_ws = scope.workspace("Arrow import");
    let result = match storage {
        Storage::Borrow { src, layout, mask } => {
            borrow_with_standalone(&src, layout, mask, data_options.nan_to_na, &data_ws, true)
                .map_err(|err| map_standalone_cap(&scope, true, err))?
        }
        Storage::Own(owned) => {
            let mut writer = owned
                .allocate(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            let readable = column
                .readable(&mut scope)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            writer
                .copy(&readable, &data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?;
            writer
                .finish(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, true, err))?
        }
    };
    scope.commit();
    Ok(result)
}

/// Materialize batches while their consumed directories remain funded on `budget`.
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
    let first = batches
        .as_ref()
        .first()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let width = first.as_ref().len();
    let mut scope = budget.scope();
    let workspace = scope.workspace("Arrow import directories");
    let planned = plan_import(batches.as_ref().iter().map(AsRef::as_ref), rows, options, &workspace)
        .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    let data_ws = scope.workspace(role);
    let mut builds = import_vec::<Build<'_>>(&scope, &workspace, width, standalone, "Arrow import builders")?;
    let mut output = import_vec(&scope, &workspace, width, standalone, "Arrow import output")?;
    let (columns, _plan_directory) = planned.into_parts();
    for storage in columns {
        let build = match storage {
            Storage::Borrow { src, layout, mask } => Build::Borrowed(
                borrow(&src, layout, mask, options.nan_to_na, &data_ws)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
            ),
            Storage::Own(owned) => Build::Writing(
                owned
                    .allocate(&data_ws)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
            ),
        };
        builds
            .try_push(build, &workspace)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    }
    for batch in batches {
        for (build, column) in builds.as_mut_slice().iter_mut().zip(batch.as_ref()) {
            if let Build::Writing(writer) = build {
                let readable = column
                    .readable(&mut scope)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
                writer
                    .copy(&readable, &data_ws)
                    .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
            }
        }
    }
    let (builds, _build_directory) = builds.into_parts();
    for build in builds {
        let column = match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer
                .finish(&data_ws)
                .map_err(|err| map_standalone_cap(&scope, standalone, err))?,
        };
        column
            .admit_storage_in(&mut scope)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
        output
            .try_push(column, &workspace)
            .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    }
    scope.commit();
    Ok(output)
}

pub(crate) fn import_vec<T>(
    budget: &MemoryBudget,
    workspace: &AdmittedWorkspace,
    capacity: usize,
    standalone: bool,
    role: &'static str,
) -> Result<AdmittedVec<T>> {
    workspace
        .with_role(role)
        .vec(capacity)
        .map_err(|err| map_standalone_cap(budget, standalone, err))
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
enum Build<'a> {
    Borrowed(Column),
    Writing(Writer<'a>),
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan_import<'a>(
    batches: impl ExactSizeIterator<Item = &'a [Imported]> + Clone,
    rows: usize,
    options: BudgetImportOptions,
    workspace: &AdmittedWorkspace,
) -> Result<AdmittedVec<Storage>> {
    let first = batches
        .clone()
        .next()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let single = batches.len() == 1;
    let plan_ws = workspace.with_role("Arrow column planning");
    let mut columns = plan_ws.vec(first.len())?;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.clone().map(move |batch| &batch[i]);
        let (storage, _) = plan_column_storage(column, single, rows, options, chunks)?;
        columns.try_push(storage, &plan_ws)?;
    }
    Ok(columns)
}

fn plan_column_storage<'a, I: Iterator<Item = &'a Imported>>(
    column: &'a Imported,
    single: bool,
    rows: usize,
    options: BudgetImportOptions,
    chunks: impl FnOnce() -> I,
) -> Result<(Storage, u128)> {
    let mode = options.nan_to_na;
    if let Some((src, layout)) = borrowable(column, single, options) {
        let mask = chunks::needs_validity(column, mode)?;
        let mask_bytes = if mask {
            vec_bytes::<u64>(src.len().div_ceil(64))
        } else {
            0
        };
        Ok((
            Storage::Borrow {
                src: src.clone(),
                layout,
                mask,
            },
            mask_bytes,
        ))
    } else {
        let owned = Owned::plan(column.data_type(), rows, chunks(), mode)?;
        let bytes = owned.storage_bytes();
        Ok((Storage::Own(owned), bytes))
    }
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
    column
        .array()
        .filter(|_| single && !options.copy)
        .and_then(|src| shared(src.data_type()).map(|layout| (src, layout)))
}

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
/// Always funds rebuilt validity masks against the caller's `workspace`.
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
        workspace.with_role("Arrow borrowed validity")
    };
    let validity = if mask {
        let mut builder = AdmittedValidityBuilder::new(src.len(), &validity_ws)?;
        builder.extend((0..src.len()).map(|i| chunks::present(src, i, mode)))?;
        builder.finish()?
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_float_remask_preserves_the_borrow_and_nan_payload() {
        use arrow_array::Float32Array;

        let array = Float32Array::from(vec![1.0, f32::from_bits(0x7fc0_1234)]);
        let src: ArrayRef = std::sync::Arc::new(array);
        let dense = column_from_arrow_with(&src, ImportOptions::default()).unwrap();
        let volas_core::ColumnView::F32(values, validity) = dense.view() else {
            panic!("expected float32");
        };
        assert!(values.is_borrowed());
        assert_eq!(values[1].to_bits(), 0x7fc0_1234);
        assert!(!validity.has_nulls());

        let options = ImportOptions {
            nan_to_na: FloatNaNMode::AsNA,
            ..Default::default()
        };
        let masked = column_from_arrow_with(&src, options).unwrap();
        let volas_core::ColumnView::F32(values, validity) = masked.view() else {
            panic!("expected float32");
        };
        assert!(values.is_borrowed());
        assert!(validity.is_valid(0) && !validity.is_valid(1));
        let error = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(7), ..options })
            .unwrap_err();
        assert!(error.to_string().contains("max_bytes=7"), "{error}");
    }

    #[test]
    fn unaligned_needs_validity_matches_readable_for_null_and_nan_as_na() {
        use std::sync::Arc;
        use arrow_array::types::Int8Type;
        use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

        let f64_array = Float64Array::from(vec![1.0_f64, f64::NAN]);
        let f64_unaligned = Imported::from_unaligned(f64_array.to_data());
        let f64_readable = Imported::from_readable(Arc::new(f64_array));
        assert!(chunks::needs_validity(&f64_unaligned, FloatNaNMode::AsNA).unwrap());
        assert!(!chunks::needs_validity(&f64_unaligned, FloatNaNMode::Preserve).unwrap());
        assert_eq!(
            chunks::needs_validity(&f64_unaligned, FloatNaNMode::AsNA).unwrap(),
            chunks::needs_validity(&f64_readable, FloatNaNMode::AsNA).unwrap(),
        );
        assert_eq!(
            chunks::needs_validity(&f64_unaligned, FloatNaNMode::Preserve).unwrap(),
            chunks::needs_validity(&f64_readable, FloatNaNMode::Preserve).unwrap(),
        );

        let f32_unaligned =
            Imported::from_unaligned(Float32Array::from(vec![1.0_f32, f32::NAN]).to_data());
        assert!(chunks::needs_validity(&f32_unaligned, FloatNaNMode::AsNA).unwrap());
        assert!(!chunks::needs_validity(&f32_unaligned, FloatNaNMode::Preserve).unwrap());

        let null_unaligned = Imported::from_unaligned(NullArray::new(2).to_data());
        assert!(chunks::needs_validity(&null_unaligned, FloatNaNMode::Preserve).unwrap());
        assert!(chunks::needs_validity(&null_unaligned, FloatNaNMode::AsNA).unwrap());

        let empty_null = Imported::from_unaligned(NullArray::new(0).to_data());
        assert!(!chunks::needs_validity(&empty_null, FloatNaNMode::Preserve).unwrap());

        let dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
        let dict =
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_values)
                .unwrap();
        let dict_unaligned = Imported::from_unaligned(dict.to_data());
        assert!(chunks::needs_validity(&dict_unaligned, FloatNaNMode::AsNA).unwrap());
        assert!(!chunks::needs_validity(&dict_unaligned, FloatNaNMode::Preserve).unwrap());

        let null_values: ArrayRef = Arc::new(NullArray::new(1));
        let null_dict =
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8]), null_values).unwrap();
        let null_dict_unaligned = Imported::from_unaligned(null_dict.to_data());
        assert!(chunks::needs_validity(&null_dict_unaligned, FloatNaNMode::Preserve).unwrap());
    }

    #[test]
    fn planning_writing_and_borrowing_agree_on_presence_for_dict_null_and_nan_as_na() {
        use std::sync::Arc;
        use arrow_array::types::Int8Type;
        use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

        let check = |src: &ArrayRef, mode: FloatNaNMode, expected: &[bool]| {
            let expected_mask = expected.iter().any(|&v| !v);
            let readable = Imported::from_readable(src.clone());
            let unaligned = Imported::from_unaligned(src.to_data());
            assert_eq!(chunks::needs_validity(&readable, mode).unwrap(), expected_mask);
            assert_eq!(chunks::needs_validity(&unaligned, mode).unwrap(), expected_mask);

            let row_present: Vec<bool> =
                (0..src.len()).map(|i| chunks::present(src, i, mode)).collect();
            assert_eq!(row_present, expected);

            for copy in [false, true] {
                let col = column_from_arrow_with(
                    src,
                    ImportOptions {
                        copy,
                        max_bytes: None,
                        nan_to_na: mode,
                    },
                )
                .unwrap();
                assert_eq!(col.len(), expected.len());
                assert_eq!(col.validity().has_nulls(), expected_mask);
                let actual: Vec<bool> = (0..col.len()).map(|i| col.is_valid(i)).collect();
                assert_eq!(actual, expected);
            }
        };

        let f64_full: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN, 3.0]));
        check(&f64_full, FloatNaNMode::AsNA, &[true, false, true]);
        check(&f64_full, FloatNaNMode::Preserve, &[true, true, true]);
        let f64_tail = f64_full.slice(2, 1);
        check(&f64_tail, FloatNaNMode::AsNA, &[true]);
        let f64_finite: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, 2.0]));
        check(&f64_finite, FloatNaNMode::AsNA, &[true, true]);

        let f32_nan: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
        check(&f32_nan, FloatNaNMode::AsNA, &[true, false]);
        check(&f32_nan, FloatNaNMode::Preserve, &[true, true]);
        let f32_finite: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, 2.0]));
        check(&f32_finite, FloatNaNMode::AsNA, &[true, true]);

        let null_two: ArrayRef = Arc::new(NullArray::new(2));
        check(&null_two, FloatNaNMode::Preserve, &[false, false]);
        check(&null_two, FloatNaNMode::AsNA, &[false, false]);
        let null_empty: ArrayRef = Arc::new(NullArray::new(0));
        check(&null_empty, FloatNaNMode::Preserve, &[]);
        check(&null_empty, FloatNaNMode::AsNA, &[]);

        let f64_dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
        let f64_dict_ref_nan: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![0i8, 1]),
                f64_dict_values.clone(),
            )
            .unwrap(),
        );
        check(&f64_dict_ref_nan, FloatNaNMode::AsNA, &[true, false]);
        check(&f64_dict_ref_nan, FloatNaNMode::Preserve, &[true, true]);
        let f64_dict_unref_nan: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), f64_dict_values)
                .unwrap(),
        );
        check(&f64_dict_unref_nan, FloatNaNMode::AsNA, &[true, true]);

        let f32_dict_values: ArrayRef = Arc::new(Float32Array::from(vec![1.0_f32, f32::NAN]));
        let f32_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), f32_dict_values)
                .unwrap(),
        );
        check(&f32_dict, FloatNaNMode::AsNA, &[true, false]);
        check(&f32_dict, FloatNaNMode::Preserve, &[true, true]);

        let null_dict_values: ArrayRef = Arc::new(NullArray::new(1));
        let null_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 0]), null_dict_values)
                .unwrap(),
        );
        check(&null_dict, FloatNaNMode::Preserve, &[false, false]);
        check(&null_dict, FloatNaNMode::AsNA, &[false, false]);

        let valid_leaf: ArrayRef = Arc::new(Float64Array::from(vec![10.0_f64, 20.0]));
        let dict_null_key: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![Some(0i8), None]),
                valid_leaf,
            )
            .unwrap(),
        );
        check(&dict_null_key, FloatNaNMode::AsNA, &[true, false]);

        let nullable_leaf: ArrayRef = Arc::new(Float64Array::from(vec![Some(10.0_f64), None]));
        let dict_null_leaf: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), nullable_leaf)
                .unwrap(),
        );
        check(&dict_null_leaf, FloatNaNMode::Preserve, &[true, false]);

        let nested_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_null_key)
                .unwrap(),
        );
        check(&nested_dict, FloatNaNMode::Preserve, &[true, false]);
    }
}
