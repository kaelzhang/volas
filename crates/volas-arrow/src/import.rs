//! Arrow imports borrow immutable matching buffers (`OwnerChargeClass::ExcludedProducer`,
//! 0 payload bytes under M10) or convert into owned storage funded directly through
//! AR7 quantized [`volas_core::budget::MemoryBudget`] reservations.

use std::ptr::NonNull;

use arrow_array::cast::AsArray;
use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{Array, ArrayRef};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_schema::{DataType, TimeUnit};
use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, try_grow_exact_vec, vec_cap_bytes, KeepAlive,
    LeaseBag, MemoryBudget, MemoryHold, MemoryReservation,
};
use volas_core::{
    Buffer, Column, DType, FloatNaNMode, MembershipInput, MembershipValue, MemoryRefusalOrigin,
    Result, Scalar, Validity, VolasError,
};

use crate::arrow_error;
use crate::c_abi::{aligned_struct, check_array, released, validate_imported, Imported};
use crate::chunks::{self, Owned, OwnedValidity, Writer};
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

pub(crate) fn budget_for_standalone(max_bytes: Option<u64>) -> Result<MemoryBudget> {
    match max_bytes {
        Some(cap) => MemoryBudget::try_with_cap(cap),
        None => MemoryBudget::try_tracked(),
    }
}

/// Map a standalone Arrow budget refusal (`ExplicitCap` or `HostCap`) to
/// `VolasError::Value` per AR7 §6.6, keeping `Allocator` OOM and non-standalone
/// caller-budget refusals as `VolasError::Memory`.
pub(crate) fn map_standalone_cap(standalone: bool, err: VolasError) -> VolasError {
    if !standalone {
        return err;
    }
    if let VolasError::Memory(ref failure) = err {
        match failure.origin {
            MemoryRefusalOrigin::ExplicitCap => {
                if failure.requested_bytes > failure.limit_bytes {
                    return VolasError::Value(format!(
                        "the Arrow import would materialize {} bytes, over max_bytes={}",
                        failure.requested_bytes, failure.limit_bytes,
                    ));
                }
                return VolasError::Value(format!(
                    "the Arrow import requested {} bytes (requiring {} additional reserved bytes, only {} available under max_bytes={})",
                    failure.requested_bytes,
                    failure.additional_debit_bytes,
                    failure.available_bytes,
                    failure.limit_bytes,
                ));
            }
            MemoryRefusalOrigin::HostCap => {
                if failure.requested_bytes > failure.limit_bytes {
                    return VolasError::Value(format!(
                        "the Arrow import would materialize {} bytes, over the host's physical memory of {} bytes",
                        failure.requested_bytes, failure.limit_bytes,
                    ));
                }
                return VolasError::Value(format!(
                    "the Arrow import requested {} bytes (requiring {} additional reserved bytes, only {} available under the host's physical memory of {} bytes)",
                    failure.requested_bytes,
                    failure.additional_debit_bytes,
                    failure.available_bytes,
                    failure.limit_bytes,
                ));
            }
            MemoryRefusalOrigin::Allocator => return err,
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
    /// capsule still owns, and admit it using `budget` for validation allocations.
    ///
    /// # Safety
    /// `array` / `schema` must be the live capsule payloads of a valid C-Data pair
    /// (named `"arrow_array"` / `"arrow_schema"`), not yet consumed. For `copy=false`,
    /// all producer aliases must remain immutable for the borrow lifetime.
    pub unsafe fn from_c_capsules_in(
        array: *mut std::ffi::c_void,
        schema: *const std::ffi::c_void,
        budget: &MemoryBudget,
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
        let mut res = budget.try_reserve(0, "Arrow capsule validation")?;
        let imported =
            validate_imported(from_ffi(array, &*schema).map_err(arrow_error)?, &mut res)?;
        drop(res);
        Ok(Self {
            imported,
            schema: classification,
        })
    }

    /// Standalone counterpart to [`Self::from_c_capsules_in`] that maps explicit
    /// and host cap refusals to `VolasError::Value`.
    ///
    /// # Safety
    /// Same safety contract as [`Self::from_c_capsules_in`].
    pub unsafe fn from_c_capsules_standalone_in(
        array: *mut std::ffi::c_void,
        schema: *const std::ffi::c_void,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        Self::from_c_capsules_in(array, schema, budget)
            .map_err(|err| map_standalone_cap(true, err))
    }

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
        let budget = MemoryBudget::try_tracked()?;
        Self::from_c_capsules_in(array, schema, &budget)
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

    /// Import the array onto `budget` with standalone `ValueError` cap mapping,
    /// sharing `budget` with any validation hold retained by this input.
    pub fn into_column_standalone_in(
        self,
        options: BudgetImportOptions,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        materialize_column_in(self.imported, options, budget, true)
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
    budget: MemoryBudget,
    // Field order is load-bearing (AR7 §5.2): `inputs` drops strictly BEFORE `dir_res` refunds.
    inputs: Vec<ArrowInput>,
    dir_res: MemoryReservation,
    rows: usize,
}

impl ArrowColumnImport {
    /// Create a staged column import bound directly to an AR7 [`MemoryBudget`].
    pub fn new_funded(options: BudgetImportOptions, budget: &MemoryBudget) -> Self {
        let dir_res = budget
            .try_reserve(0, "Arrow import chunks")
            .expect("0-byte reservation cannot fail");
        Self {
            options,
            budget: budget.clone(),
            inputs: Vec::new(),
            dir_res,
            rows: 0,
        }
    }

    /// Create a staged column import bound directly to an AR7 [`MemoryBudget`],
    /// pre-allocating exact capacity for `chunk_count` chunks to avoid geometric
    /// reallocation peaks when the chunk count is known upfront.
    pub fn with_capacity_funded(
        options: BudgetImportOptions,
        chunk_count: usize,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let mut dir_res = budget.try_reserve(0, "Arrow chunk directory")?;
        let inputs =
            try_alloc_exact_vec::<ArrowInput>(chunk_count, &mut dir_res, "Arrow chunk directory")?;
        Ok(Self {
            options,
            budget: budget.clone(),
            inputs,
            dir_res,
            rows: 0,
        })
    }

    /// Standalone counterpart to [`Self::with_capacity_funded`] that maps explicit
    /// and host cap refusals to `VolasError::Value`.
    pub fn with_capacity_standalone_funded(
        options: BudgetImportOptions,
        chunk_count: usize,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        Self::with_capacity_funded(options, chunk_count, budget)
            .map_err(|err| map_standalone_cap(true, err))
    }

    pub fn push(&mut self, input: ArrowInput) -> Result<()> {
        if let Some(first) = self.inputs.first() {
            if first.imported().data_type() != input.imported().data_type() {
                return Err(VolasError::DType(
                    "Arrow chunks must share a column schema".into(),
                ));
            }
        }
        let rows = self
            .rows
            .checked_add(input.rows())
            .ok_or_else(|| capacity_overflow("Arrow chunk row count"))?;
        volas_core::admit_rows(rows)?;
        if self.inputs.len() == self.inputs.capacity() {
            let next_cap = if self.inputs.capacity() == 0 {
                1
            } else {
                self.inputs
                    .capacity()
                    .checked_mul(2)
                    .ok_or_else(|| capacity_overflow("Arrow import chunks"))?
            };
            try_grow_exact_vec(
                &mut self.inputs,
                next_cap,
                &mut self.dir_res,
                "Arrow import chunks",
            )?;
        }
        self.inputs.push(input);
        self.rows = rows;
        Ok(())
    }

    pub fn push_standalone(&mut self, input: ArrowInput) -> Result<()> {
        self.push(input)
            .map_err(|err| map_standalone_cap(true, err))
    }

    /// Planned `(peak, retained)` including the chunk directory capacity.
    pub fn planned_bytes(&self) -> Result<(u128, u128)> {
        if self.inputs.is_empty() {
            return Ok((0, 0));
        }
        let (payload_peak, owned_bytes) = self.payload_bytes()?;
        let descriptor_bytes = (self.inputs.capacity() as u128)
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
        if self.inputs.is_empty() {
            return Ok((0, 0));
        }
        let first = self.inputs[0].imported();
        let single = self.inputs.len() == 1;
        let (_storage, owned_bytes) = plan_column_storage(
            first,
            single,
            self.rows,
            self.options,
            || self.inputs.iter().map(ArrowInput::imported),
        )?;
        let mut alignment_bytes = 0u128;
        for input in &self.inputs {
            alignment_bytes = alignment_bytes.max(input.imported().alignment_bytes()?);
        }
        let peak = owned_bytes
            .checked_add(alignment_bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        Ok((peak, owned_bytes))
    }

    /// Materialize the accumulated chunks onto `budget` (caller-budget semantics).
    pub fn finish_funded(self, budget: &MemoryBudget) -> Result<Column> {
        self.check_budget(budget)?;
        self.finish_with_role(false, "Arrow import")
    }

    /// Materialize the accumulated chunks onto `budget` (standalone `ValueError` cap mapping).
    pub fn finish_standalone_funded(self, budget: &MemoryBudget) -> Result<Column> {
        self.check_budget(budget)?;
        self.finish_with_role(true, "Arrow import")
    }

    fn finish_with_role(self, standalone: bool, role: &'static str) -> Result<Column> {
        let Self {
            options,
            budget: _,
            mut dir_res,
            inputs,
            rows,
        } = self;
        if inputs.is_empty() {
            return Err(VolasError::Value("expected at least one Arrow batch".into()));
        }
        let dir_bytes = vec_cap_bytes(&inputs);
        let mut cols = materialize_batches_with_role(
            inputs,
            dir_bytes,
            rows,
            options,
            &mut dir_res,
            standalone,
            role,
            0,
        )?;
        let column = cols.swap_remove(0);
        drop(cols);
        drop(dir_res);
        Ok(column)
    }

    pub fn with_membership<R>(
        self,
        budget: &mut MemoryBudget,
        use_input: impl FnOnce(&[MembershipInput<'_>], &mut MemoryBudget) -> Result<R>,
    ) -> Result<R> {
        self.check_budget(budget)?;
        let is_empty = self.inputs.is_empty();
        let is_null = self
            .inputs
            .first()
            .is_some_and(|first| first.schema().is_untyped_null());
        let is_uint64 = self
            .inputs
            .first()
            .is_some_and(|first| first.schema().is_uint64());
        if is_empty || (is_null && self.rows == 0) {
            drop(self);
            use_input(&[], budget)
        } else if is_null {
            drop(self);
            let missing = [MembershipValue::Scalar(Scalar::NA(DType::F64))];
            use_input(&[MembershipInput::Values(&missing)], budget)
        } else if is_uint64 {
            let Self {
                mut dir_res,
                inputs,
                rows,
                ..
            } = self;
            let mut values = try_alloc_exact_vec::<u64>(rows, &mut dir_res, "isin values")?;
            let mut has_na = false;
            for input in &inputs {
                for value in input.uint64_probes() {
                    match value? {
                        Some(value) => values.push(value),
                        None => has_na = true,
                    }
                }
            }
            let values_bytes = vec_cap_bytes(&values);
            // Carve exact `values_bytes` while `inputs`' directory is still on `dir_res`
            // (zero quantum slack on `values_hold`), then drop `inputs` and `dir_res`
            // strictly before `use_input` allocates the membership result.
            let values_hold = dir_res
                .carve_retained(values_bytes, "isin values")?
                .into_hold()?;
            // Rebind `values` after `values_hold` so even on unwind `values` drops first.
            let values = values;
            drop(inputs);
            drop(dir_res);
            let result = use_input(
                &[MembershipInput::U64s {
                    values: values.as_slice(),
                    has_na,
                }],
                budget,
            );
            drop(values);
            drop(values_hold);
            result
        } else {
            let column = self.finish_with_role(false, "isin values")?;
            use_input(&[MembershipInput::Column(&column)], budget)
        }
    }

    fn check_budget(&self, budget: &MemoryBudget) -> Result<()> {
        if self.budget.ledger_id() != budget.ledger_id() {
            return Err(VolasError::Value(
                "Arrow import budget does not match the chunk directory's memory budget ledger"
                    .into(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn materialize_column(column: Imported, options: ImportOptions) -> Result<Column> {
    let budget = budget_for_standalone(options.max_bytes)?;
    materialize_column_in(column, options.data_options(), &budget, true)
}

fn materialize_column_in(
    column: Imported,
    data_options: BudgetImportOptions,
    budget: &MemoryBudget,
    standalone: bool,
) -> Result<Column> {
    let rows = column.len();
    if let Some((src, layout)) = borrowable(&column, true, data_options) {
        let mask = chunks::needs_validity(&column, data_options.nan_to_na)?;
        let mut res = if mask {
            budget
                .try_reserve(chunks::validity_bytes(src.len()), "Arrow import")
                .map_err(|err| map_standalone_cap(standalone, err))?
        } else {
            budget.try_reserve(0, "Arrow import")?
        };
        let col = borrow_funded(src, layout, mask, data_options.nan_to_na, &mut res)
            .map_err(|err| map_standalone_cap(standalone, err))?;
        drop(res);
        return Ok(col);
    }

    // M16(a): for fixed-layout columns, admit the metadata-decidable floor
    // BEFORE scanning values (e.g. Float AsNA) for nulls/NaNs, then fund any
    // extra AsNA mask and alignment copy on ONE reservation before carving.
    let (res, readable, mut writer) =
        if let Some((floor_bytes, known_mask)) =
            chunks::fixed_floor_bytes(column.data_type(), rows, column.null_count())?
        {
            let floor_check = budget
                .try_reserve(floor_bytes, "Arrow import")
                .map_err(|err| map_standalone_cap(standalone, err))?;
            let extra_mask =
                !known_mask && chunks::needs_validity(&column, data_options.nan_to_na)?;
            let mask_bytes = if extra_mask {
                chunks::validity_bytes(rows)
            } else {
                0
            };
            let align_bytes = column.alignment_bytes()?;
            let storage_bytes = floor_bytes
                .checked_add(mask_bytes)
                .ok_or_else(|| capacity_overflow("Arrow import"))?;
            let total_bytes = storage_bytes
                .checked_add(align_bytes)
                .ok_or_else(|| capacity_overflow("Arrow import"))?;
            let mut res = if total_bytes > floor_bytes {
                drop(floor_check);
                budget
                    .try_reserve(total_bytes, "Arrow import")
                    .map_err(|err| map_standalone_cap(standalone, err))?
            } else {
                floor_check
            };
            if align_bytes > 0 {
                // `align_bytes` was pre-checked in `total_bytes` so over-cap refusals report
                // the combined total; shrink it before `column.readable(&mut res)` reserves
                // the actual aligned copy and directory on the same `res`.
                res.shrink(align_bytes.min(u64::MAX as u128) as u64);
            }
            let readable = column
                .readable(&mut res)
                .map_err(|err| map_standalone_cap(standalone, err))?;
            let writer = chunks::allocate_fixed_pre_funded(
                column.data_type(),
                rows,
                known_mask || extra_mask,
                data_options.nan_to_na,
                &mut res,
            )
            .map_err(|err| map_standalone_cap(standalone, err))?;
            (res, readable, writer)
        } else {
            // M16(b): admit UTF-8 offsets floor from metadata before scanning string offsets/views.
            let offsets_floor = chunks::utf8_offsets_floor_bytes(rows)?;
            let floor_check = budget
                .try_reserve(offsets_floor, "Arrow import")
                .map_err(|err| map_standalone_cap(standalone, err))?;
            drop(floor_check);
            let owned = Owned::plan(
                column.data_type(),
                rows,
                std::iter::once(&column),
                data_options.nan_to_na,
            )?;
            let align_bytes = column.alignment_bytes()?;
            let total_bytes = owned
                .storage_bytes()?
                .checked_add(align_bytes)
                .ok_or_else(|| capacity_overflow("Arrow import"))?;
            let mut res = budget
                .try_reserve(total_bytes, "Arrow import")
                .map_err(|err| map_standalone_cap(standalone, err))?;
            if align_bytes > 0 {
                res.shrink(align_bytes.min(u64::MAX as u128) as u64);
            }
            let readable = column
                .readable(&mut res)
                .map_err(|err| map_standalone_cap(standalone, err))?;
            let writer = owned
                .allocate_pre_funded(&mut res)
                .map_err(|err| map_standalone_cap(standalone, err))?;
            (res, readable, writer)
        };
    writer
        .copy(&readable)
        .map_err(|err| map_standalone_cap(standalone, err))?;
    drop(readable);
    let col = writer
        .finish()
        .map_err(|err| map_standalone_cap(standalone, err))?;
    drop(res);
    Ok(col)
}

/// Materialize batches while their consumed directories remain funded on `res`.
///
/// `batches_dir_bytes` is the total directory capacity of `batches` (including
/// inner per-batch `Vec<Imported>` allocations) currently tracked on `res`,
/// which is shrunk once `batches` drops after copying. `pre_funded_floor` is
/// the cumulative output lower-bound already admitted on `res`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn materialize_batches<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    batches_dir_bytes: u64,
    rows: usize,
    options: BudgetImportOptions,
    res: &mut MemoryReservation,
    standalone: bool,
    pre_funded_floor: u64,
) -> Result<Vec<Column>> {
    materialize_batches_with_role(
        batches,
        batches_dir_bytes,
        rows,
        options,
        res,
        standalone,
        "Arrow import",
        pre_funded_floor,
    )
}

#[allow(clippy::too_many_arguments)]
fn materialize_batches_with_role<B: AsRef<[Imported]>>(
    batches: impl AsRef<[B]> + IntoIterator<Item = B>,
    batches_dir_bytes: u64,
    rows: usize,
    options: BudgetImportOptions,
    res: &mut MemoryReservation,
    standalone: bool,
    role: &'static str,
    pre_funded_floor: u64,
) -> Result<Vec<Column>> {
    let first = batches
        .as_ref()
        .first()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let width = first.as_ref().len();
    let (planned, needed_output) = plan_import(
        batches.as_ref().iter().map(AsRef::as_ref),
        rows,
        options,
        res,
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    let plan_bytes = vec_cap_bytes(&planned);
    let pre_funded = u128::from(pre_funded_floor);
    if needed_output > pre_funded {
        res.try_grow(needed_output - pre_funded, role)
            .map_err(|err| map_standalone_cap(standalone, err))?;
    } else if needed_output < pre_funded {
        res.shrink((pre_funded - needed_output) as u64);
    }
    let mut builds = try_alloc_exact_vec::<Build>(width, res, "Arrow import builders")
        .map_err(|err| map_standalone_cap(standalone, err))?;
    let builds_bytes = vec_cap_bytes(&builds);
    for storage in planned {
        let build = match storage {
            Storage::Borrow { src, layout, mask } => Build::Borrowed(
                borrow_funded(&src, layout, mask, options.nan_to_na, res)
                    .map_err(|err| map_standalone_cap(standalone, err))?,
            ),
            Storage::Own(owned) => Build::Writing(
                owned
                    .allocate_pre_funded(res)
                    .map_err(|err| map_standalone_cap(standalone, err))?,
            ),
        };
        builds.push(build);
    }
    // `planned` was consumed by the loop above; shrink its directory bytes.
    res.shrink(plan_bytes);
    for batch in batches {
        for (build, column) in builds.iter_mut().zip(batch.as_ref()) {
            if let Build::Writing(writer) = build {
                let readable = column
                    .readable(res)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
                writer
                    .copy(&readable)
                    .map_err(|err| map_standalone_cap(standalone, err))?;
            }
        }
    }
    // All batches have been dropped; shrink their directory bytes.
    res.shrink(batches_dir_bytes);
    let mut output = try_alloc_exact_vec::<Column>(width, res, "Arrow import output")
        .map_err(|err| map_standalone_cap(standalone, err))?;
    for build in builds {
        let column = match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer
                .finish()
                .map_err(|err| map_standalone_cap(standalone, err))?,
        };
        output.push(column);
    }
    res.shrink(builds_bytes);
    Ok(output)
}

/// Working-set directory bytes allocated by [`materialize_batches_with_role`]
/// for a frame of `width` columns.
pub(crate) fn materialize_dir_bytes(width: usize) -> u128 {
    let storage = (width as u128).saturating_mul(size_of::<Storage>() as u128);
    let builds = (width as u128).saturating_mul(size_of::<Build>() as u128);
    let output = (width as u128).saturating_mul(size_of::<Column>() as u128);
    storage.saturating_add(builds).saturating_add(output)
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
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
    res: &mut MemoryReservation,
) -> Result<(Vec<Storage>, u128)> {
    let first = batches
        .clone()
        .next()
        .ok_or_else(|| VolasError::Value("expected at least one Arrow batch".into()))?;
    let single = batches.len() == 1;
    let mut columns = try_alloc_exact_vec::<Storage>(first.len(), res, "Arrow column planning")?;
    let mut total_bytes = 0u128;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.clone().map(move |batch| &batch[i]);
        let (storage, bytes) = plan_column_storage(column, single, rows, options, chunks)?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        columns.push(storage);
    }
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
        let bytes = if mask {
            chunks::validity_bytes(src.len())
        } else {
            0
        };
        Ok((
            Storage::Borrow {
                src: src.clone(),
                layout,
                mask,
            },
            bytes,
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

/// A column over `src`'s buffers in the layout [`shared`] found.
/// Borrowed producer payloads are classified as `OwnerChargeClass::ExcludedProducer`
/// (0 bytes under M10) with a fallible AR7 [`KeepAlive`], while any rebuilt validity
/// mask is pre-funded on `res`.
fn borrow_funded(
    src: &ArrayRef,
    layout: Shared,
    mask: bool,
    mode: FloatNaNMode,
    res: &mut MemoryReservation,
) -> Result<Column> {
    let validity = if mask {
        let mut builder = OwnedValidity::alloc_pre_funded(src.len(), res)?;
        for i in 0..src.len() {
            builder.push(chunks::present(src, i, mode));
        }
        builder.finish()?
    } else {
        Validity::dense()
    };
    match layout {
        Shared::F64 => Column::from_f64_buffer(
            borrow_primitive(src.as_primitive::<Float64Type>().values())?,
            validity,
        ),
        Shared::F32 => Column::from_f32_buffer(
            borrow_primitive(src.as_primitive::<Float32Type>().values())?,
            validity,
        ),
        Shared::I64 => Column::from_i64_buffer(
            borrow_primitive(src.as_primitive::<Int64Type>().values())?,
            validity,
        ),
        Shared::I32 => Column::from_i32_buffer(
            borrow_primitive(src.as_primitive::<Int32Type>().values())?,
            validity,
        ),
        Shared::Instant => Column::from_datetime_buffer(
            borrow_primitive(src.as_primitive::<TimestampNanosecondType>().values())?,
            validity,
        ),
    }
}

fn borrow_primitive<T: volas_core::Element + ArrowNativeType>(
    values: &ScalarBuffer<T>,
) -> Result<Buffer<T>> {
    let pointer = NonNull::new(values.as_ptr() as *mut T).unwrap_or(NonNull::dangling());
    let keepalive = KeepAlive::try_new(
        values.inner().clone(),
        MemoryHold::empty(),
        LeaseBag::empty(),
        "Arrow borrowed keepalive",
    )?;
    // SAFETY: `keepalive` retains the immutable Arrow allocation until dropped.
    unsafe { Buffer::try_from_foreign_excluded(pointer, values.len(), keepalive) }
}

#[cfg(test)]
mod tests;
