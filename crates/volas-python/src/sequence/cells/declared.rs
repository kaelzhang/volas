use super::*;

/// Classify every cell once: an exact builtin in place, any other normalized into the
/// hold, admitted against `budget` as it grows.
pub(super) fn classify<'py>(
    cells: &[Bound<'py, PyAny>],
    mode: FloatNaNMode,
    budget: &MemoryBudget,
) -> PyResult<(Seen, u128, Vec<HeldCell<'py>>, MemoryReservation)> {
    let mut builder = CellLayoutAccumulator::new_in(mode, budget)?;
    for item in cells {
        builder.push(item)?;
    }
    Ok((builder.seen, builder.text_bytes, builder.held, builder.res))
}

/// The snapshotted `cells` read as values of the declared `dtype` directly on `res`.
pub(crate) fn declared_column_in<'py>(
    cells: &[Bound<'py, PyAny>],
    dtype: DType,
    planned: Planned,
    res: &mut MemoryReservation,
) -> PyResult<Column> {
    let rows = cells.len();
    let mode = planned.map_or(FloatNaNMode::Preserve, |source| source.mode());
    let budget = match res.budget() {
        Some(budget) => budget,
        None => match planned {
            Some(planned) => planned.open_budget()?,
            None => crate::try_tracked()?,
        },
    };
    let (seen, text_bytes, held, held_res) = classify(cells, mode, &budget)?;
    let refuse = |found: &str| {
        let err =
            volas_core::VolasError::DType(format!("declared {dtype} values cannot hold {found}"))
                .with_optional_column(planned.and_then(|source| source.column_name()));
        pyerr(err)
    };
    let found = if seen.texts {
        Some("text")
    } else if seen.instants || seen.nat {
        Some("a datetime")
    } else {
        None
    };
    let layout = CellLayout {
        rows,
        dtype,
        masked: seen.missing || seen.nat,
        mode,
        text_bytes,
        held,
        _held_res: held_res,
    };
    if let Some(planned) = planned {
        planned.check_text_price(rows, layout.column_bytes())?;
    }
    match dtype {
        DType::Utf8
            if seen.bools
                || seen.ints
                || seen.floats
                || seen.nan
                || seen.wide
                || seen.instants
                || seen.nat =>
        {
            Err(refuse(if seen.instants || seen.nat {
                "a datetime"
            } else if seen.bools {
                "a bool"
            } else {
                "a number"
            }))
        }
        DType::Utf8 => layout
            .build_text(cells, planned, res)?
            .ok_or_else(crate::coerce::column_value_error),
        DType::I64 | DType::F64 | DType::Bool => match found {
            Some(found) => Err(refuse(found)),
            None if dtype == DType::Bool && (seen.ints || seen.floats || seen.nan || seen.wide) => {
                Err(refuse("a number"))
            }
            None => layout.build_declared_numbers(cells, res),
        },
        DType::I32 | DType::F32 | DType::Datetime => {
            unreachable!("a declared item read is int64, float64, bool or str")
        } // LCOV_EXCL_LINE
    }
}

impl<'py> CellLayout<'py> {
    /// The declared numeric or bool column, each present cell converted by the lossless
    /// rule, each missing one missing — funded directly on `res`.
    fn build_declared_numbers(
        &self,
        cells: &[Bound<'py, PyAny>],
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        let n = self.rows;
        if cells.len() != n {
            return Err(row_count_changed(n, cells.len()));
        }
        let before = res.logical_bytes();
        let mut words = alloc_validity_words(n, self.masked, res)?;
        let mark_valid = |words: &mut Option<Vec<u64>>, at: usize| {
            if let Some(w) = words.as_mut() {
                w[at / 64] |= 1u64 << (at % 64);
            }
        };
        let mut held = self.held.iter().peekable();
        match self.dtype {
            DType::F64 => {
                let mut out = match try_alloc_exact_vec::<f64>(n, res, "float64 values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    let val = (|| -> PyResult<f64> {
                        match class_of(cell, item)? {
                            class if self.is_missing(class) => Ok(0.0),
                            Class::Float(x) => {
                                mark_valid(&mut words, at);
                                Ok(x)
                            }
                            Class::Bool(b) => {
                                mark_valid(&mut words, at);
                                Ok(f64::from(u8::from(b)))
                            }
                            Class::Int(x) => {
                                let v =
                                    exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64)
                                        .map(ExactConverted::as_f64)
                                        .map_err(pyerr)?;
                                mark_valid(&mut words, at);
                                Ok(v)
                            }
                            Class::Wide => {
                                let v = crate::cell_scalar::wide_integer_as_float(
                                    &held_wide(cell, item)?,
                                    DType::F64,
                                )?;
                                mark_valid(&mut words, at);
                                Ok(v)
                            }
                            Class::Text
                            | Class::Instant(_)
                            | Class::Missing
                            | Class::MissingInstant => Err(crate::coerce::column_value_error()),
                        }
                    })();
                    match val {
                        Ok(v) => out.push(v),
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    }
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "float64 values")?;
                Column::from_f64_buffer(buf, validity).map_err(pyerr)
            }
            DType::I64 => {
                let mut out = match try_alloc_exact_vec::<i64>(n, res, "int64 values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    let val = (|| -> PyResult<i64> {
                        match class_of(cell, item)? {
                            class if self.is_missing(class) => Ok(0),
                            Class::Int(x) => {
                                mark_valid(&mut words, at);
                                Ok(x)
                            }
                            Class::Bool(b) => {
                                mark_valid(&mut words, at);
                                Ok(i64::from(b))
                            }
                            Class::Float(x) => {
                                let v = exact_into(ExactValue::Float(x), ExactTarget::I64)
                                    .map(ExactConverted::as_i64)
                                    .map_err(pyerr)?;
                                mark_valid(&mut words, at);
                                Ok(v)
                            }
                            Class::Wide => {
                                let wide = held_wide(cell, item)?;
                                Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
                                    ExactTarget::I64,
                                    &wide,
                                )))
                            }
                            Class::Text
                            | Class::Instant(_)
                            | Class::Missing
                            | Class::MissingInstant => Err(crate::coerce::column_value_error()),
                        }
                    })();
                    match val {
                        Ok(v) => out.push(v),
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    }
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "int64 values")?;
                Column::from_i64_buffer(buf, validity).map_err(pyerr)
            }
            DType::Bool | DType::F32 | DType::I32 | DType::Utf8 | DType::Datetime => {
                let mut out = match try_alloc_exact_vec::<bool>(n, res, "bool values") {
                    Ok(v) => v,
                    Err(err) => {
                        drop(words);
                        shrink_back(res, before);
                        return Err(pyerr(err));
                    }
                };
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    let val = (|| -> PyResult<bool> {
                        match class_of(cell, item)? {
                            class if self.is_missing(class) => Ok(false),
                            Class::Bool(b) => {
                                mark_valid(&mut words, at);
                                Ok(b)
                            }
                            _ => Err(crate::coerce::column_value_error()),
                        }
                    })();
                    match val {
                        Ok(v) => out.push(v),
                        Err(err) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(err);
                        }
                    }
                }
                let validity = finish_validity_words(words, n, res)?;
                let buf = finish_vec_carved(out, res, "bool values")?;
                Column::from_bool_buffer(buf, validity).map_err(pyerr)
            }
        }
    }
}

/// The class of the cell `item` at a row: what it was normalized to when it is held,
/// else the exact builtin it is.
pub(super) fn class_of<'py>(
    cell: Option<&HeldCell<'py>>,
    item: &Bound<'py, PyAny>,
) -> PyResult<Class> {
    match cell {
        Some(cell) if !cell.item.is(item) => Err(crate::coerce::column_value_error()),
        Some(cell) => Ok(cell.class()),
        None => Class::exact(item, &mut Utf8Counter::default(), &mut 0)?
            .ok_or_else(crate::coerce::column_value_error),
    }
}

/// The integer past int64 a held cell (or the exact `int` `item`) holds.
pub(super) fn held_wide<'py>(
    cell: Option<&HeldCell<'py>>,
    item: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyInt>> {
    match cell {
        Some(HeldCell {
            held: Held::Wide(wide),
            ..
        }) => Ok(wide.clone()),
        _ => Ok(item.cast::<PyInt>()?.clone()),
    }
}
