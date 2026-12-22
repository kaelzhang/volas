use super::*;
use volas_core::numeric::{exact_into, ExactConverted, ExactTarget, ExactValue};

pub(super) fn gather_slots(rows: usize) -> u128 {
    (rows as u128).saturating_mul(size_of::<Option<usize>>() as u128)
}

pub(super) fn gather(
    mut categories: Column,
    positions: &[Option<usize>],
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> PyResult<Column> {
    categories
        .admit_on(budget, "gather positions")
        .map_err(pyerr)?;
    let out = categories
        .optional_gather_funded(positions, res)
        .map_err(pyerr)?;
    drop(categories);
    Ok(out)
}

/// Replace missing cells of a sparse column with IEEE NaN directly on `budget`.
pub(super) fn fill_missing_with_nan_funded(
    col: &Column,
    budget: &MemoryBudget,
) -> PyResult<Column> {
    let n = col.len();
    let mut res = budget
        .try_reserve(0, "selected column bytes")
        .map_err(pyerr)?;
    match col.view() {
        ColumnView::F64(vals, val) => {
            let mut out =
                try_alloc_exact_vec::<f64>(n, &mut res, "selected column bytes").map_err(pyerr)?;
            for (i, &x) in vals.iter().enumerate() {
                out.push(if val.is_valid(i) { x } else { f64::NAN });
            }
            let bytes = (out.capacity() as u128).saturating_mul(8);
            let carved = res
                .carve_retained(bytes.min(u64::MAX as u128) as u64, "selected column bytes")
                .map_err(pyerr)?;
            let buf = Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)?;
            Column::from_f64_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        ColumnView::F32(vals, val) => {
            let mut out =
                try_alloc_exact_vec::<f32>(n, &mut res, "selected column bytes").map_err(pyerr)?;
            for (i, &x) in vals.iter().enumerate() {
                out.push(if val.is_valid(i) { x } else { f32::NAN });
            }
            let bytes = (out.capacity() as u128).saturating_mul(4);
            let carved = res
                .carve_retained(bytes.min(u64::MAX as u128) as u64, "selected column bytes")
                .map_err(pyerr)?;
            let buf = Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)?;
            Column::from_f32_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        ColumnView::I64(vals, val) => {
            let mut out =
                try_alloc_exact_vec::<f64>(n, &mut res, "selected column bytes").map_err(pyerr)?;
            for (i, &x) in vals.iter().enumerate() {
                if val.is_valid(i) {
                    let f = exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64)
                        .map(ExactConverted::as_f64)
                        .map_err(pyerr)?;
                    out.push(f);
                } else {
                    out.push(f64::NAN);
                }
            }
            let bytes = (out.capacity() as u128).saturating_mul(8);
            let carved = res
                .carve_retained(bytes.min(u64::MAX as u128) as u64, "selected column bytes")
                .map_err(pyerr)?;
            let buf = Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)?;
            Column::from_f64_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        ColumnView::I32(vals, val) => {
            let mut out =
                try_alloc_exact_vec::<f64>(n, &mut res, "selected column bytes").map_err(pyerr)?;
            for (i, &x) in vals.iter().enumerate() {
                out.push(if val.is_valid(i) {
                    f64::from(x)
                } else {
                    f64::NAN
                });
            }
            let bytes = (out.capacity() as u128).saturating_mul(8);
            let carved = res
                .carve_retained(bytes.min(u64::MAX as u128) as u64, "selected column bytes")
                .map_err(pyerr)?;
            let buf = Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)?;
            Column::from_f64_buffer(buf, Validity::dense()).map_err(pyerr)
        }
        ColumnView::Bool(..) | ColumnView::Str(..) | ColumnView::Datetime(..) => {
            Err(pyerr(volas_core::VolasError::DType(format!(
                "cannot replace a {} column with float64 values",
                col.dtype()
            ))))
        }
    }
}

pub(super) fn category_positions(
    codes: &Bound<'_, PyAny>,
    categories: usize,
) -> PyResult<Vec<Option<usize>>> {
    use crate::numpy_input::numpy_input;
    let read = |code: i64| {
        if code == -1 {
            Ok(None)
        } else {
            usize::try_from(code)
                .ok()
                .filter(|&i| i < categories)
                .map(Some)
                .ok_or_else(|| {
                    crate::errors::val_err("categorical code is outside the categories")
                })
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
        Err(crate::errors::type_err(
            "categorical codes must be a 1-D signed integer array",
        ))
    }
}

/// Admit the public conversion's full peak before it calls back into Python. Its
/// list and missing flags remain live during conversion, as does the wide column
/// when a narrow dtype is read through it.
pub(super) fn public_nullable_column(
    obj: &Bound<'_, PyAny>,
    dtype: DType,
    contract: PlannedSource<'_>,
    public_mask: bool,
    envelope: &mut MemoryReservation,
    budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    let scratch = public_list_scratch(dtype, rows, public_mask);
    let peak = contract.budget().retained.saturating_add(scratch);
    let list_and_mask = (rows as u128).saturating_mul((LIST_SLOT + if public_mask { 2 } else { 0 }) as u128);
    // Prove the full conversion peak fits before calling back into Python.
    envelope.try_grow(peak, "column values").map_err(pyerr)?;
    let extra = peak.saturating_sub(list_and_mask);
    if extra > 0 {
        envelope.shrink(extra.min(u64::MAX as u128) as u64);
    }
    let build: PyResult<(Column, DType)> = (|| {
        let mask = if public_mask {
            Some(read_public_mask(obj, &contract)?)
        } else {
            None
        };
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
        let (mut cells, snap_guard) =
            SequenceSnapshot::from_list_carved(list, contract.source(), envelope)?.into_parts();
        for (i, cell) in cells.iter_mut().enumerate() {
            if mask.as_deref().is_some_and(|mask| mask[i]) || sentinel.matches(cell) {
                *cell = obj.py().None().into_bound(obj.py());
            }
        }
        let col = crate::sequence::declared_column_in(&cells, read_as, Some(&contract), envelope);
        // Drop snapshot cells strictly BEFORE refunding `snap_guard` (AR7 §5.2).
        drop(cells);
        drop(snap_guard);
        drop(mask);
        Ok((col?, read_as))
    })();
    if list_and_mask > 0 {
        envelope.shrink(list_and_mask.min(u64::MAX as u128) as u64);
    }
    let (col, read_as) = build?;
    if read_as == dtype {
        Ok(col)
    } else {
        col.convert_lossless_funded(dtype, budget).map_err(pyerr)
    }
}

pub(super) fn read_public_mask(
    obj: &Bound<'_, PyAny>,
    contract: &PlannedSource<'_>,
) -> PyResult<Vec<bool>> {
    let raw = obj.call_method0("isna")?;
    let flags = if raw.is_instance_of::<PyUntypedArray>() {
        raw
    } else {
        raw.call_method0("to_numpy")?
    };
    let mask_budget = contract.open_budget()?;
    let _flags_guard = if flags.is_instance_of::<PyUntypedArray>() {
        Some(admit_cells(
            declared_cells(&flags)?,
            1,
            "missing-value flags",
            &mask_budget,
        )?)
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

pub(super) fn backing_array<'py>(
    ctx: &PandasInspectCtx<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ty = obj.get_type();
    if ty.is(&ctx.series_cls) || ty.is(&ctx.index_cls) {
        pandas_array(obj)
    } else {
        Ok(obj.clone())
    }
}

pub(super) fn read_masked(
    arr: &Bound<'_, PyAny>,
    obj: &Bound<'_, PyAny>,
    contract: &PlannedSource<'_>,
    dtype: DType,
    layout: (NumpyKind, usize),
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let backing = |name: &str| -> PyResult<Bound<'_, PyUntypedArray>> {
        let missing =
            || crate::errors::val_err(format!("{PANDAS_MASKED} is missing its {name} buffer"));
        Ok(arr
            .getattr_opt(name)?
            .ok_or_else(missing)?
            .cast_into::<PyUntypedArray>()?)
    };
    let (data, mask) = (backing("_data")?, backing("_mask")?);
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data.clone(), mask, None)?;
    let descr = data.dtype();
    if pair.output_dtype() != dtype || (NumpyKind::of_dtype(&descr), descr.itemsize()) != layout {
        return Err(crate::errors::val_err(format!(
            "{PANDAS_MASKED} values changed dtype after admission"
        )));
    }
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    pair.check_declared_rows(rows)?;
    pair.read_on(contract.mode(), res)
}

pub(super) fn string_cells<'py>(
    arr: &Bound<'py, PyAny>,
    rows: usize,
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let cells = arr
        .getattr_opt("_ndarray")?
        .ok_or_else(|| crate::errors::val_err("pandas StringArray is missing its _ndarray buffer"))?;
    let invalid = || {
        crate::errors::val_err(
            "pandas StringArray backing must be a 1-D object array of the admitted length",
        )
    };
    let cells = cells.cast_into::<PyUntypedArray>().map_err(|_| invalid())?;
    if cells.ndim() != 1
        || NumpyKind::of_dtype(&cells.dtype()) != NumpyKind::Object
        || cells.len() != rows
    {
        return Err(invalid());
    }
    Ok(cells)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialize_sparse_missing(
    obj: &Bound<'_, PyAny>,
    values: Bound<'_, PyUntypedArray>,
    count: usize,
    materializes: Materializes,
    fill_nan: bool,
    contract: &PlannedSource<'_>,
    envelope: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> PyResult<Column> {
    let rows = contract.rows();
    let array = pandas_array(obj)?;
    if !array.getattr("sp_values")?.is(values.as_any()) {
        return Err(contract.changed_dtype());
    }
    let indices = array
        .getattr("sp_index")?
        .call_method0("to_int_index")?
        .getattr("indices")?;
    let indices = crate::numpy_input::numpy_input::<i32>(&indices)?
        .ok_or_else(|| crate::errors::type_err("sparse indices must be a 1-D int32 array"))?;
    if values.ndim() != 1 || values.len() != count || indices.len() != count {
        return Err(crate::errors::val_err(
            "sparse values and indices have different lengths",
        ));
    }
    let mut positions =
        try_alloc_exact_vec::<Option<usize>>(rows, envelope, "sparse positions").map_err(pyerr)?;
    let pos_bytes =
        (positions.capacity() as u128).saturating_mul(size_of::<Option<usize>>() as u128);
    positions.resize(rows, None);
    let fill_pos: PyResult<()> = (|| {
        let mut place = |at: usize, row: i32| -> PyResult<()> {
            let row = usize::try_from(row)
                .ok()
                .and_then(|row| positions.get_mut(row))
                .ok_or_else(|| crate::errors::val_err("sparse index is outside the column"))?;
            if row.replace(at).is_some() {
                return Err(crate::errors::val_err("sparse indices must be unique"));
            }
            Ok(())
        };
        match indices.values() {
            crate::numpy_input::NumpyValues::Regular(values) => values
                .iter()
                .copied()
                .enumerate()
                .try_for_each(|(i, row)| place(i, row))?,
            crate::numpy_input::NumpyValues::Strided(values) => values
                .enumerate()
                .try_for_each(|(i, row)| place(i, row))?,
        }
        Ok(())
    })();
    drop(indices);
    if let Err(err) = fill_pos {
        drop(positions);
        envelope.shrink(pos_bytes.min(u64::MAX as u128) as u64);
        return Err(err);
    }
    let layout = (NumpyKind::of_dtype(&values.dtype()), values.dtype().itemsize());
    if let Err(err) = contract.check_layout(Some(layout)) {
        drop(positions);
        envelope.shrink(pos_bytes.min(u64::MAX as u128) as u64);
        return Err(err);
    }
    let retained = converted_bytes(layout, count);
    let values_budget = ColumnBudget::owned(count, retained, retained, materializes);
    let scratch = if sparse_values_need_list(materializes, layout) {
        count as u128 * LIST_SLOT as u128
    } else {
        0
    };
    if scratch > 0 {
        if let Err(err) = envelope.try_grow(scratch, "sparse values") {
            drop(positions);
            envelope.shrink(pos_bytes.min(u64::MAX as u128) as u64);
            return Err(pyerr(err));
        }
    }
    let source = PlannedSource::of_array("sparse values", &values, values_budget)
        .with_mode(contract.mode())
        .within(budget);
    let values_col = plain_ndarray_to_column_in(
        &values,
        CoerceDepth::ROOT.descend()?,
        Some(&source),
        envelope,
    );
    if scratch > 0 {
        envelope.shrink(scratch.min(u64::MAX as u128) as u64);
    }
    let values_col = match values_col {
        Ok(c) => c,
        Err(err) => {
            drop(positions);
            envelope.shrink(pos_bytes.min(u64::MAX as u128) as u64);
            return Err(err);
        }
    };
    let gathered = gather(values_col, &positions, envelope, budget);
    drop(positions);
    envelope.shrink(pos_bytes.min(u64::MAX as u128) as u64);
    let col = gathered?;
    if !fill_nan || !col.has_missing() {
        return Ok(col);
    }
    fill_missing_with_nan_funded(&col, budget)
}
