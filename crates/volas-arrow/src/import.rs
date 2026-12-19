//! Arrow imports borrow immutable matching buffers or convert into owned storage.
//! All owned allocations, rebuilt validity masks, and alignment copies are funded
//! directly through [`volas_core::materialization::AllocSink`] on the caller's or
//! standalone budget.

use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{Array, ArrayRef};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{
    capacity_overflow, validity_bytes, AdmittedVec, AllocSink, BudgetLedgerHandle,
    BudgetScope,
};
use volas_core::{
    Buffer, Column, DType, FloatNaNMode, MemoryBudget, MembershipInput, MembershipValue, Result,
    Scalar, Validity, VolasError,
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

pub(crate) fn budget_for_standalone(max_bytes: Option<u64>) -> MemoryBudget {
    match max_bytes {
        Some(cap) => MemoryBudget::with_cap(cap),
        None => MemoryBudget::tracked(),
    }
}

/// Map a standalone Arrow budget refusal (explicit `max_bytes` or host physical
/// memory limit) to `VolasError::Value` using the public message contract,
/// preserving caller-budget and OS allocator refusals as `VolasError::Memory`.
pub(crate) fn map_standalone_cap(standalone: bool, err: VolasError) -> VolasError {
    if !standalone {
        return err;
    }
    if let VolasError::Memory(ref failure) = err {
        if failure.explicit_cap {
            if failure.requested_bytes > 0 {
                return VolasError::Value(format!(
                    "the Arrow import would materialize {} bytes, over max_bytes={}",
                    failure.requested_bytes,
                    failure.limit_bytes,
                ));
            }
            return VolasError::Value(format!(
                "the Arrow import exceeds max_bytes={}: {}",
                failure.limit_bytes,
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
    ledger: Option<BudgetLedgerHandle>,
    inputs: Option<AdmittedVec<ArrowInput>>,
    rows: usize,
}

impl ArrowColumnImport {
    pub fn new_in(options: BudgetImportOptions, budget: &MemoryBudget) -> Self {
        Self {
            options,
            ledger: budget.shared_handle(),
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
        let mut budget = match &self.ledger {
            Some(handle) => handle.open_budget(),
            None => MemoryBudget::unbounded(),
        };
        let mut scope = budget.scope();
        let mut sink = scope.sink("Arrow import chunks");
        if let Some(inputs) = &mut self.inputs {
            inputs.try_push(input, &mut sink)?;
        } else {
            let mut inputs = sink.vec(1)?;
            inputs.try_push(input, &mut sink)?;
            self.inputs = Some(inputs);
        }
        drop(sink);
        scope.commit();
        self.rows = rows;
        Ok(())
    }

    pub fn push_standalone(&mut self, input: ArrowInput, _budget: &MemoryBudget) -> Result<()> {
        self.push(input)
            .map_err(|err| map_standalone_cap(true, err))
    }

    /// Planned `(peak, retained)` including the chunk directory capacity.
    pub fn planned_bytes(&self) -> Result<(u128, u128)> {
        let Some(inputs) = &self.inputs else {
            return Ok((0, 0));
        };
        let slice = inputs.as_slice();
        if slice.is_empty() {
            return Ok((0, 0));
        }
        let (payload_peak, owned_bytes) = self.payload_bytes()?;
        let descriptor_bytes = (inputs.capacity() as u128)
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
        self.check_scope(scope)?;
        let (inputs, directory) = self
            .inputs
            .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?
            .into_parts();
        let column = materialize_batches_with_role(
            inputs,
            self.rows,
            self.options,
            scope,
            false,
            "Arrow import",
        )
        .map(|columns| columns.into_parts().0.swap_remove(0));
        drop(directory);
        column
    }

    fn finish_with_role(
        self,
        scope: &mut BudgetScope<'_>,
        standalone: bool,
        role: &'static str,
    ) -> Result<Column> {
        self.check_scope(scope)?;
        let (inputs, directory) = self
            .inputs
            .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?
            .into_parts();
        let column =
            materialize_batches_with_role(inputs, self.rows, self.options, scope, standalone, role)
                .map(|columns| columns.into_parts().0.swap_remove(0));
        drop(directory);
        column
    }

    pub fn with_membership<R>(
        self,
        budget: &mut MemoryBudget,
        use_input: impl FnOnce(&[MembershipInput<'_>], &mut MemoryBudget) -> Result<R>,
    ) -> Result<R> {
        {
            let mut scope = budget.scope();
            self.check_scope(&mut scope)?;
            scope.commit();
        }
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
        if is_empty || (is_null && self.rows == 0) {
            drop(self.inputs);
            use_input(&[], budget)
        } else if is_null {
            drop(self.inputs);
            let missing = [MembershipValue::Scalar(Scalar::NA(DType::F64))];
            use_input(&[MembershipInput::Values(&missing)], budget)
        } else if is_uint64 {
            let (values, has_na) = {
                let mut scope = budget.scope();
                let mut sink = scope.sink("isin values");
                let mut values = sink.vec::<u64>(self.rows)?;
                let mut has_na = false;
                let (inputs, directory) = self.inputs.expect("a first chunk exists").into_parts();
                for input in inputs {
                    for value in input.uint64_probes() {
                        match value? {
                            Some(value) => values.try_push(value, &mut sink)?,
                            None => has_na = true,
                        }
                    }
                }
                drop(directory);
                drop(sink);
                scope.commit();
                (values, has_na)
            };
            use_input(
                &[MembershipInput::U64s {
                    values: values.as_slice(),
                    has_na,
                }],
                budget,
            )
        } else {
            let column = {
                let mut scope = budget.scope();
                let column = self.finish_with_role(&mut scope, false, "isin values")?;
                scope.commit();
                column
            };
            use_input(&[MembershipInput::Column(&column)], budget)
        }
    }

    fn check_scope(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        if let Some(handle) = &self.ledger {
            let mut budget = handle.open_budget();
            let mut inner = budget.scope();
            let mut sink = inner.sink("Arrow import chunks");
            let _same_ledger = sink.reserve(0, 0)?.publish_from_scope(scope, 0)?;
            drop(sink);
            inner.commit();
        }
        Ok(())
    }
}

pub(crate) fn materialize_column(column: Imported, options: ImportOptions) -> Result<Column> {
    let rows = column.len();
    let data_options = options.data_options();
    let mut budget = budget_for_standalone(options.max_bytes);
    let (storage, bytes) =
        plan_column_storage(&column, true, rows, data_options, || std::iter::once(&column))?;
    let mut scope = budget.scope();
    let result = match storage {
        Storage::Borrow { src, layout, mask } => {
            let mut sink = scope
                .pre_reserve("Arrow import", rows, bytes)
                .map_err(|err| map_standalone_cap(true, err))?;
            borrow_in(&src, layout, mask, data_options.nan_to_na, &mut sink)
                .map_err(|err| map_standalone_cap(true, err))?
        }
        Storage::Own(owned) => {
            let mut writer = {
                let mut sink = scope
                    .pre_reserve("Arrow import", rows, bytes)
                    .map_err(|err| map_standalone_cap(true, err))?;
                owned
                    .allocate(&mut sink)
                    .map_err(|err| map_standalone_cap(true, err))?
            };
            let readable = column
                .readable(&mut scope)
                .map_err(|err| map_standalone_cap(true, err))?;
            let mut sink = scope.sink("Arrow import");
            writer
                .copy(&readable, &mut sink)
                .map_err(|err| map_standalone_cap(true, err))?;
            writer
                .finish(&mut sink)
                .map_err(|err| map_standalone_cap(true, err))?
        }
    };
    scope.commit();
    Ok(result)
}

/// Materialize batches while their consumed directories remain funded on `scope`.
pub(crate) fn materialize_batches<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    scope: &mut BudgetScope<'_>,
    standalone: bool,
) -> Result<AdmittedVec<Column>> {
    materialize_batches_with_role(batches, rows, options, scope, standalone, "Arrow import")
}

fn materialize_batches_with_role<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    scope: &mut BudgetScope<'_>,
    standalone: bool,
    role: &'static str,
) -> Result<AdmittedVec<Column>> {
    let first = batches
        .as_ref()
        .first()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let width = first.as_ref().len();
    let mut inner = scope.nested_scope();
    let (planned, total_bytes) = plan_import(
        batches.as_ref().iter().map(AsRef::as_ref),
        rows,
        options,
        &mut inner,
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    let mut builds = import_vec::<Build>(&mut inner, width, standalone, "Arrow import builders")?;
    let mut output = import_vec(&mut inner, width, standalone, "Arrow import output")?;
    let (columns, plan_directory) = planned.into_parts();
    {
        let mut alloc_sink = inner
            .pre_reserve(role, rows, total_bytes)
            .map_err(|err| map_standalone_cap(standalone, err))?;
        for storage in columns {
            let build = match storage {
                Storage::Borrow { src, layout, mask } => Build::Borrowed(
                    borrow_in(&src, layout, mask, options.nan_to_na, &mut alloc_sink)
                        .map_err(|err| map_standalone_cap(standalone, err))?,
                ),
                Storage::Own(owned) => {
                    let writer = owned
                        .allocate(&mut alloc_sink)
                        .map_err(|err| map_standalone_cap(standalone, err))?;
                    Build::Writing(writer)
                }
            };
            builds
                .try_push(build, &mut alloc_sink.with_role("Arrow import directories"))
                .map_err(|err| map_standalone_cap(standalone, err))?;
        }
    }
    drop(plan_directory);
    for batch in batches {
        for (build, column) in builds.as_mut_slice().iter_mut().zip(batch.as_ref()) {
            if let Build::Writing(writer) = build {
                let readable = column
                    .readable(&mut inner)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
                let mut sink = inner.sink(role);
                writer
                    .copy(&readable, &mut sink)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
            }
        }
    }
    let (builds, build_directory) = builds.into_parts();
    for build in builds {
        let column = match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => {
                let mut sink = inner.sink(role);
                writer
                    .finish(&mut sink)
                    .map_err(|err| map_standalone_cap(standalone, err))?
            }
        };
        column
            .admit_storage_in(&mut inner)
            .map_err(|err| map_standalone_cap(standalone, err))?;
        push_import(&mut output, column, &mut inner, standalone, "Arrow import directories")?;
    }
    drop(build_directory);
    inner.commit();
    Ok(output)
}

pub(crate) fn push_import<T>(
    vec: &mut AdmittedVec<T>,
    value: T,
    scope: &mut BudgetScope<'_>,
    standalone: bool,
    role: &'static str,
) -> Result<()> {
    let mut sink = scope.sink(role);
    vec.try_push(value, &mut sink)
        .map_err(|err| map_standalone_cap(standalone, err))
}

pub(crate) fn import_vec<T>(
    scope: &mut BudgetScope<'_>,
    capacity: usize,
    standalone: bool,
    role: &'static str,
) -> Result<AdmittedVec<T>> {
    let mut sink = scope.sink(role);
    sink.vec(capacity)
        .map_err(|err| map_standalone_cap(standalone, err))
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
enum Build {
    Borrowed(Column),
    Writing(Writer),
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan_import<'a>(
    batches: impl ExactSizeIterator<Item = &'a [Imported]> + Clone,
    rows: usize,
    options: BudgetImportOptions,
    scope: &mut BudgetScope<'_>,
) -> Result<(AdmittedVec<Storage>, u128)> {
    let first = batches
        .clone()
        .next()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let single = batches.len() == 1;
    let mut plan_sink = scope.sink("Arrow column planning");
    let mut columns = plan_sink.vec(first.len())?;
    let mut total_bytes = 0u128;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.clone().map(move |batch| &batch[i]);
        let (storage, bytes) = plan_column_storage(column, single, rows, options, chunks)?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        columns.try_push(storage, &mut plan_sink)?;
    }
    drop(plan_sink);
    Ok((columns, total_bytes))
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
            validity_bytes(src.len())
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
/// Always funds rebuilt validity masks against the caller's `sink` (respecting
/// M10: borrowed producer buffers stay outside the cap while rebuilt masks are
/// charged to the active budget).
fn borrow_in(
    src: &ArrayRef,
    layout: Shared,
    mask: bool,
    mode: FloatNaNMode,
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    let validity = if mask {
        let mut mask_sink = sink.with_role("Arrow borrowed validity");
        let mut builder = mask_sink.validity(src.len())?;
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
mod tests;
