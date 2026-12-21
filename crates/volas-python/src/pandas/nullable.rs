use super::*;

pub(super) fn gather_slots(rows: usize) -> u128 {
    (rows as u128).saturating_mul(size_of::<Option<usize>>() as u128)
}

pub(super) fn gather(
    categories: Column, positions: &[Option<usize>], slots: u128, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let _positions = crate::frame_budget::reserve_in_budget(budget, positions.len(), slots, "gather positions")?;
    {
        let mut scope = budget.scope();
        categories.admit_storage_in(&mut scope).map_err(pyerr)?;
        scope.commit();
    }
    let out = crate::series_support::optional_gather_column_in(
        &categories, positions.iter().copied(), "column values", budget,
    ).map_err(pyerr)?;
    drop(_positions);
    drop(categories);
    Ok(out)
}

pub(super) fn category_positions(codes: &Bound<'_, PyAny>, categories: usize) -> PyResult<Vec<Option<usize>>> {
    use crate::numpy_input::numpy_input;
    let read = |code: i64| {
        if code == -1 {
            Ok(None)
        } else {
            usize::try_from(code).ok().filter(|&i| i < categories).map(Some)
                .ok_or_else(|| crate::errors::val_err("categorical code is outside the categories"))
        }
    };
    if let Some(codes) = numpy_input::<i8>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i16>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i32>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i64>(codes)? {
        codes.try_map("categorical positions", read)
    } else {
        Err(crate::errors::type_err("categorical codes must be a 1-D signed integer array"))
    }
}

/// Admit the public conversion's full peak before it calls back into Python. Its
/// list and missing flags remain live during conversion, as does the wide column
/// when a narrow dtype is read through it.
pub(super) fn public_nullable_column(
    obj: &Bound<'_, PyAny>, dtype: DType, contract: PlannedSource<'_>, public_mask: bool, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    let scratch = public_list_scratch(dtype, rows, public_mask);
    let peak = contract.budget().retained.saturating_add(scratch);
    let col = {
        use volas_core::materialization::{AllocPlan, ExternalLayout};
        let mut plan = AllocPlan::empty();
        let scratch_tok = plan
            .scratch(ExternalLayout::new(rows, public_list_slots(rows, public_mask)))
            .map_err(pyerr)?;
        let out_extra = peak.saturating_sub(public_list_slots(rows, public_mask));
        let _out_tok = plan
            .output(ExternalLayout::new(rows, out_extra))
            .map_err(pyerr)?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "column values", rows).map_err(pyerr)?;
        // The scalar list and flags remain live during admission of the typed output.
        let _scratch = funded.alloc_scratch(scratch_tok).map_err(pyerr)?;
        let mask = if public_mask { Some(read_public_mask(obj, &contract)?) } else { None };
        let raw = obj.call_method0("tolist")?;
        let list = expect_list(&raw, "pandas column tolist()")?;
        contract.check_rows(list.len())?;
        let read_as = match dtype {
            DType::I32 => DType::I64,
            DType::F32 => DType::F64,
            DType::I64 | DType::F64 | DType::Bool | DType::Utf8 | DType::Datetime => dtype,
        };
        let sentinel = if dtype == DType::Utf8 {
            crate::array_like::NaSentinel::from_attr(&obj.getattr("dtype")?, "na_value")?
        } else {
            crate::array_like::NaSentinel::new(None)
        };
        let (mut cells, _snap_guard) =
            SequenceSnapshot::from_list_in(list, contract.source(), &contract.open_budget())?
                .into_parts();
        for (i, cell) in cells.iter_mut().enumerate() {
            if mask.as_deref().is_some_and(|mask| mask[i]) || sentinel.matches(cell) {
                *cell = obj.py().None().into_bound(obj.py());
            }
        }
        let col = crate::sequence::declared_column(&cells, read_as, Some(&contract))?;
        drop(_snap_guard);
        drop(_scratch);
        drop(funded);
        scope.commit();
        (col, read_as)
    };
    let (col, read_as) = col;
    if read_as == dtype {
        Ok(col)
    } else {
        let _wide = crate::frame_budget::reserve_in_budget(budget, col.len(), col.storage_bytes(), "nullable wide values")?;
        let out = col.convert_lossless(dtype, budget).map_err(pyerr)?;
        Ok(out)
    }
}

pub(super) fn read_public_mask(obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>) -> PyResult<Vec<bool>> {
    let raw = obj.call_method0("isna")?;
    let flags = if raw.is_instance_of::<PyUntypedArray>() { raw } else { raw.call_method0("to_numpy")? };
    let mask_budget = contract.open_budget();
    let _flags_guard = if flags.is_instance_of::<PyUntypedArray>() {
        Some(admit_cells(declared_cells(&flags)?, 1, "missing-value flags", &mask_budget)?)
    } else {
        None
    };
    let mask = match crate::numpy_input::numpy_bools(&flags)? {
        Some(mask) => mask,
        None => crate::sequence::sequence_items(&flags, "missing-value flags")?,
    };
    if let Some(pd) = crate::array_like::loaded_module(obj.py(), "pandas")? {
        if obj.is_instance(&pd.getattr("Series")?)? {
            contract.check_rows(mask.len())?;
        }
    }
    Column::check_missing_mask(contract.rows(), &mask).map_err(pyerr)?;
    Ok(mask)
}

/// Whether materializing sparse values with `layout` may allocate an intermediate Python list.
pub(super) fn sparse_values_need_list(out: Materializes, layout: (NumpyKind, usize)) -> bool {
    out.dtype().is_none()
        || layout.0.is_text()
        || (layout.0 == NumpyKind::Float && !matches!(layout.1, 4 | 8))
}

pub(super) fn backing_array<'py>(ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let ty = obj.get_type();
    if ty.is(&ctx.series_cls) || ty.is(&ctx.index_cls) { pandas_array(obj) } else { Ok(obj.clone()) }
}

pub(super) fn read_masked(
    arr: &Bound<'_, PyAny>, obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>,
    dtype: DType, layout: (NumpyKind, usize), budget: &MemoryBudget,
) -> PyResult<Column> {
    let backing = |name: &str| -> PyResult<Bound<'_, PyUntypedArray>> {
        let missing = || crate::errors::val_err(format!("{PANDAS_MASKED} is missing its {name} buffer"));
        Ok(arr.getattr_opt(name)?.ok_or_else(missing)?.cast_into::<PyUntypedArray>()?)
    };
    let (data, mask) = (backing("_data")?, backing("_mask")?);
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data.clone(), mask, None)?;
    let descr = data.dtype();
    if pair.output_dtype() != dtype || (NumpyKind::of_dtype(&descr), descr.itemsize()) != layout {
        return Err(crate::errors::val_err(format!("{PANDAS_MASKED} values changed dtype after admission")));
    }
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    pair.check_declared_rows(rows)?;
    pair.read(contract.mode(), budget)
}

pub(super) fn string_cells<'py>(arr: &Bound<'py, PyAny>, rows: usize) -> PyResult<Bound<'py, PyUntypedArray>> {
    let cells = arr.getattr_opt("_ndarray")?
        .ok_or_else(|| crate::errors::val_err("pandas StringArray is missing its _ndarray buffer"))?;
    let invalid = || crate::errors::val_err("pandas StringArray backing must be a 1-D object array of the admitted length");
    let cells = cells.cast_into::<PyUntypedArray>().map_err(|_| invalid())?;
    if cells.ndim() != 1 || NumpyKind::of_dtype(&cells.dtype()) != NumpyKind::Object || cells.len() != rows {
        return Err(invalid());
    }
    Ok(cells)
}

