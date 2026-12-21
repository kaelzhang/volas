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
    capacity_overflow, AdmittedVec, AllocLayout, AllocPlan, AllocationOwner, ArcLayout,
    BudgetLedgerHandle, BudgetScope, ExternalLayout, FundedPlan, LayoutToken, MemoryReservation,
    Utf8BufferLayout, ValidityLayout, VecLayout,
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
        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let imported = validate_imported(from_ffi(array, &*schema).map_err(arrow_error)?, &mut scope)?;
        scope.commit();
        Ok(Self {
            imported,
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
    ledger: BudgetLedgerHandle,
    inputs: Option<AdmittedVec<ArrowInput>>,
    rows: usize,
}

impl ArrowColumnImport {
    pub fn new_in(options: BudgetImportOptions, budget: &MemoryBudget) -> Self {
        Self {
            options,
            ledger: budget.ledger(),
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
        let mut budget = self.ledger.open_budget();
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
        let descriptor_bytes = VecLayout::<ArrowInput>::new(inputs.capacity()).exact_bytes()?;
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
        let empty_holds = import_vec(scope, 0, standalone, "Arrow import")?;
        let column = materialize_batches_with_role(
            inputs,
            self.rows,
            self.options,
            scope,
            standalone,
            role,
            empty_holds,
        )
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
        if self.ledger.ledger_id() != scope.ledger().ledger_id() {
            return Err(VolasError::Value(
                "Arrow import scope does not match the chunk directory's memory budget ledger"
                    .into(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn materialize_column(column: Imported, options: ImportOptions) -> Result<Column> {
    let rows = column.len();
    let data_options = options.data_options();
    let mut budget = budget_for_standalone(options.max_bytes);
    let mut scope = budget.scope();
    let result = if let Some((src, layout)) = borrowable(&column, true, data_options) {
        let mask = chunks::needs_validity(&column, data_options.nan_to_na)?;
        let mut plan = AllocPlan::empty();
        let keepalive_tok = plan.output(ExternalLayout::new(1, borrow_keepalive_bytes()?))?;
        let mask_tok = if mask {
            Some(plan.output(ValidityLayout::new(src.len()))?)
        } else {
            None
        };
        let funded = plan
            .fund(&mut scope, "Arrow import", rows)
            .map_err(|err| map_standalone_cap(true, err))?;
        borrow_funded(
            src,
            layout,
            mask_tok,
            keepalive_tok,
            data_options.nan_to_na,
            &funded,
        )
        .map_err(|err| map_standalone_cap(true, err))?
    } else {
        // M16(a) / V-15: for fixed-layout columns, fund the metadata-decidable value buffer
        // BEFORE scanning values (e.g. Float AsNA) for nulls/NaNs.
        let mut floor_plan = AllocPlan::empty();
        let fixed_floor = match chunks::plan_fixed_floor(
            column.data_type(),
            rows,
            column.null_count(),
            data_options.nan_to_na,
            &mut floor_plan,
        ) {
            Ok(tokens) => tokens,
            Err(VolasError::Overflow(_)) => {
                if let Some(bytes) =
                    chunks::fixed_floor_bytes_u128(column.data_type(), rows, column.null_count())?
                {
                    let mut oversized = AllocPlan::empty();
                    oversized.output(ExternalLayout::new(1, bytes))?;
                    let _ = oversized
                        .fund(&mut scope, "Arrow import", rows)
                        .map_err(|err| map_standalone_cap(true, err))?;
                }
                return Err(capacity_overflow("Arrow import"));
            }
            Err(err) => return Err(err),
        };
        let mut writer = if let Some(fixed_tokens) = fixed_floor {
            let mut funded = floor_plan
                .fund(&mut scope, "Arrow import", rows)
                .map_err(|err| map_standalone_cap(true, err))?;
            fixed_tokens
                .allocate_from_funded(&mut funded, &column)
                .map_err(|err| map_standalone_cap(true, err))?
        } else {
            // M16(b): check UTF-8 offsets floor from metadata before scanning string offsets/views.
            let mut utf8_floor = AllocPlan::empty();
            utf8_floor.output(Utf8BufferLayout::new(rows, 0))?;
            let _floor_check = utf8_floor
                .fund(&mut scope, "Arrow import", rows)
                .map_err(|err| map_standalone_cap(true, err))?;
            drop(_floor_check);
            let owned = Owned::plan(
                column.data_type(),
                rows,
                std::iter::once(&column),
                data_options.nan_to_na,
            )?;
            let mut plan = AllocPlan::empty();
            let tokens = owned.record_plan(&mut plan)?;
            let funded = plan
                .fund(&mut scope, "Arrow import", rows)
                .map_err(|err| map_standalone_cap(true, err))?;
            tokens
                .allocate(&funded)
                .map_err(|err| map_standalone_cap(true, err))?
        };
        let readable = column
            .readable(&mut scope)
            .map_err(|err| map_standalone_cap(true, err))?;
        writer
            .copy(&readable)
            .map_err(|err| map_standalone_cap(true, err))?;
        writer
            .finish()
            .map_err(|err| map_standalone_cap(true, err))?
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
    lower_holds: AdmittedVec<MemoryReservation>,
) -> Result<AdmittedVec<Column>> {
    materialize_batches_with_role(
        batches,
        rows,
        options,
        scope,
        standalone,
        "Arrow import",
        lower_holds,
    )
}

enum PlannedTokens {
    Borrow {
        src: ArrayRef,
        layout: Shared,
        mask_tok: Option<LayoutToken<ValidityLayout>>,
        keepalive_tok: LayoutToken<ExternalLayout>,
    },
    Own(chunks::OwnedTokens),
}

fn materialize_batches_with_role<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    rows: usize,
    options: BudgetImportOptions,
    scope: &mut BudgetScope<'_>,
    standalone: bool,
    role: &'static str,
    lower_holds: AdmittedVec<MemoryReservation>,
) -> Result<AdmittedVec<Column>> {
    let first = batches
        .as_ref()
        .first()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let width = first.as_ref().len();
    let mut inner = scope.nested_scope();
    let (planned, _total_bytes) = plan_import(
        batches.as_ref().iter().map(AsRef::as_ref),
        rows,
        options,
        &mut inner,
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    let mut builds = import_vec::<Build>(&mut inner, width, standalone, "Arrow import builders")?;
    let mut output = import_vec(&mut inner, width, standalone, "Arrow import output")?;
    let mut alloc_plan = AllocPlan::empty();
    let mut planned_tokens = import_vec::<PlannedTokens>(
        &mut inner,
        width,
        standalone,
        "Arrow import plan tokens",
    )?;
    let (columns, plan_directory) = planned.into_parts();
    for storage in columns {
        let token = match storage {
            Storage::Borrow { src, layout, mask } => {
                let keepalive_tok = alloc_plan
                    .output(ExternalLayout::new(1, borrow_keepalive_bytes()?))
                    .map_err(|err| map_standalone_cap(standalone, err))?;
                let mask_tok = if mask {
                    Some(
                        alloc_plan
                            .output(ValidityLayout::new(src.len()))
                            .map_err(|err| map_standalone_cap(standalone, err))?,
                    )
                } else {
                    None
                };
                PlannedTokens::Borrow {
                    src,
                    layout,
                    mask_tok,
                    keepalive_tok,
                }
            }
            Storage::Own(owned) => PlannedTokens::Own(
                owned
                    .record_plan(&mut alloc_plan)
                    .map_err(|err| map_standalone_cap(standalone, err))?,
            ),
        };
        push_import(
            &mut planned_tokens,
            token,
            &mut inner,
            standalone,
            "Arrow import plan tokens",
        )?;
    }
    drop(plan_directory);
    // The lower-bound holds transfer into the funded plan without being released first,
    // so no concurrent transaction on a shared ledger can take their headroom (V-10).
    let (holds, holds_owner) = lower_holds.into_parts();
    let (tokens_vec, tokens_dir) = planned_tokens.into_parts();
    {
        let funded = alloc_plan
            .fund_with_holds(&mut inner, role, rows, holds)
            .map_err(|err| map_standalone_cap(standalone, err))?;
        for token in tokens_vec {
            let build = match token {
                PlannedTokens::Borrow {
                    src,
                    layout,
                    mask_tok,
                    keepalive_tok,
                } => Build::Borrowed(
                    borrow_funded(
                        &src,
                        layout,
                        mask_tok,
                        keepalive_tok,
                        options.nan_to_na,
                        &funded,
                    )
                    .map_err(|err| map_standalone_cap(standalone, err))?,
                ),
                PlannedTokens::Own(owned_tokens) => Build::Writing(
                    owned_tokens
                        .allocate(&funded)
                        .map_err(|err| map_standalone_cap(standalone, err))?,
                ),
            };
            builds.push_reserved(build);
        }
    }
    drop(tokens_dir);
    drop(holds_owner);
    for batch in batches {
        for (build, column) in builds.as_mut_slice().iter_mut().zip(batch.as_ref()) {
            if let Build::Writing(writer) = build {
                let readable = column
                    .readable(&mut inner)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
                writer
                    .copy(&readable)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
            }
        }
    }
    let (builds, build_directory) = builds.into_parts();
    for build in builds {
        let column = match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer
                .finish()
                .map_err(|err| map_standalone_cap(standalone, err))?,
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

/// Exact working-set directory bytes allocated by [`materialize_batches_with_role`]
/// for a frame of `width` columns and `holds_cap` lower-bound reservation slots,
/// derived directly from each container's [`VecLayout`] (`M17`).
pub(crate) fn materialize_dir_bytes(width: usize, holds_cap: usize) -> u128 {
    let storage = VecLayout::<Storage>::new(width)
        .exact_bytes()
        .unwrap_or(u128::MAX);
    let builds = VecLayout::<Build>::new(width)
        .exact_bytes()
        .unwrap_or(u128::MAX);
    let tokens = VecLayout::<PlannedTokens>::new(width)
        .exact_bytes()
        .unwrap_or(u128::MAX);
    let output = VecLayout::<Column>::new(width)
        .exact_bytes()
        .unwrap_or(u128::MAX);
    let holds = VecLayout::<MemoryReservation>::new(holds_cap)
        .exact_bytes()
        .unwrap_or(u128::MAX);
    storage
        .saturating_add(builds)
        .saturating_add(tokens)
        .saturating_add(output)
        .saturating_add(holds)
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
///
/// `Writer` is kept inline rather than `Box`ed because `Build` lives inside an
/// `AdmittedVec<Build>` accounted via `VecLayout::<Build>`; boxing would hide
/// writer storage outside the memory budget.
#[allow(clippy::large_enum_variant)]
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
        let mut plan = AllocPlan::empty();
        plan.output(ExternalLayout::new(1, borrow_keepalive_bytes()?))?;
        if mask {
            plan.output(ValidityLayout::new(src.len()))?;
        }
        Ok((
            Storage::Borrow {
                src: src.clone(),
                layout,
                mask,
            },
            plan.peak_bytes(),
        ))
    } else {
        let owned = Owned::plan(column.data_type(), rows, chunks(), mode)?;
        let bytes = owned.storage_bytes()?;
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

/// Volas-owned keepalive `Arc` metadata bytes for a borrowed Arrow buffer (`V-09`, `M10`).
pub(crate) fn borrow_keepalive_bytes() -> Result<u128> {
    ArcLayout::<arrow_buffer::Buffer>::new().exact_bytes()
}

struct BorrowedKeepAlive {
    _inner: arrow_buffer::Buffer,
    _owner: AllocationOwner,
}

/// A column over `src`'s buffers in the layout [`shared`] found.
/// Always funds Volas-owned keepalive `Arc` metadata and rebuilt validity masks
/// against the caller's `FundedPlan` (respecting M10: borrowed producer payload
/// stays outside the cap while Volas-owned metadata and rebuilt masks are charged).
fn borrow_funded(
    src: &ArrayRef,
    layout: Shared,
    mask_tok: Option<LayoutToken<ValidityLayout>>,
    keepalive_tok: LayoutToken<ExternalLayout>,
    mode: FloatNaNMode,
    funded: &FundedPlan<'_, '_>,
) -> Result<Column> {
    let validity = if let Some(tok) = mask_tok {
        let mut builder = funded
            .with_role("Arrow borrowed validity")
            .alloc(tok)?;
        builder.extend((0..src.len()).map(|i| chunks::present(src, i, mode)));
        builder.finish()?
    } else {
        Validity::dense()
    };
    let keepalive_res = funded
        .with_role("Arrow borrowed keepalive")
        .alloc(keepalive_tok)?;
    match layout {
        Shared::F64 => Column::from_f64_buffer(
            borrow_primitive(src.as_primitive::<Float64Type>().values(), keepalive_res)?,
            validity,
        ),
        Shared::F32 => Column::from_f32_buffer(
            borrow_primitive(src.as_primitive::<Float32Type>().values(), keepalive_res)?,
            validity,
        ),
        Shared::I64 => Column::from_i64_buffer(
            borrow_primitive(src.as_primitive::<Int64Type>().values(), keepalive_res)?,
            validity,
        ),
        Shared::I32 => Column::from_i32_buffer(
            borrow_primitive(src.as_primitive::<Int32Type>().values(), keepalive_res)?,
            validity,
        ),
        Shared::Instant => Column::from_datetime_buffer(
            borrow_primitive(
                src.as_primitive::<TimestampNanosecondType>().values(),
                keepalive_res,
            )?,
            validity,
        ),
    }
}

fn borrow_primitive<T: volas_core::Element + ArrowNativeType>(
    values: &ScalarBuffer<T>,
    keepalive_res: MemoryReservation,
) -> Result<Buffer<T>> {
    let pointer = NonNull::new(values.as_ptr() as *mut T).unwrap_or(NonNull::dangling());
    let bytes = borrow_keepalive_bytes()?;
    let owner = keepalive_res.into_owner(bytes)?;
    let keepalive: Arc<dyn std::any::Any + Send + Sync> = Arc::new(BorrowedKeepAlive {
        _inner: values.inner().clone(),
        _owner: owner,
    });
    // SAFETY: the cloned Arrow allocation keeps the typed window initialized
    // and alive. Import requires the producer to keep it immutable.
    Ok(unsafe { Buffer::from_foreign(pointer, values.len(), keepalive) })
}

#[cfg(test)]
mod tests;
