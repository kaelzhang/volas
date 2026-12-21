use super::*;

/// Classify every cell once: an exact builtin in place, any other normalized into the
/// hold, admitted against the host's memory as it grows.
pub(super) fn classify<'py>(
    cells: &[Bound<'py, PyAny>],
    mode: FloatNaNMode,
) -> PyResult<(Seen, u128, Vec<HeldCell<'py>>)> {
    let mut builder = CellLayoutAccumulator::new(mode);
    for item in cells {
        builder.push(item)?;
    }
    Ok((builder.seen, builder.text_bytes, builder.held))
}

/// The snapshotted `cells` read as values of the declared `dtype` (int64, float64, bool or
/// str), each by the scalar intake's rules. A string column is admitted against the
/// `planned` source's bytes.
pub(crate) fn declared_column<'py>(
    cells: &[Bound<'py, PyAny>],
    dtype: DType,
    planned: Planned,
) -> PyResult<Column> {
    let rows = cells.len();
    let mode = planned.map_or(FloatNaNMode::Preserve, |source| source.mode());
    let (seen, text_bytes, held) = classify(cells, mode)?;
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
    };
    let _admitted = planned
        .map(|planned| {
            planned.admit_cells(
                rows,
                layout.column_bytes(),
                layout.held_bytes(),
                dtype == DType::Utf8,
            )
        })
        .transpose()?;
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
            .build_text(cells, planned)?
            .ok_or_else(crate::coerce::column_value_error),
        DType::I64 | DType::F64 | DType::Bool => match found {
            Some(found) => Err(refuse(found)),
            None if dtype == DType::Bool && (seen.ints || seen.floats || seen.nan || seen.wide) => {
                Err(refuse("a number"))
            }
            None => layout.build_declared_numbers(cells),
        },
        DType::I32 | DType::F32 | DType::Datetime => {
            unreachable!("a declared item read is int64, float64, bool or str")
        } // LCOV_EXCL_LINE
    }
}

/// The values of a declared numeric or bool column, before its validity is known.
pub(super) enum Declared {
    Floats(Vec<f64>),
    Ints(volas_core::Buffer<i64>),
    Flags(volas_core::Buffer<bool>),
}

impl Declared {
    fn into_column(self, validity: Validity) -> PyResult<Column> {
        match self {
            Self::Floats(values) => Column::f64_with(values, validity),
            Self::Ints(values) => Column::from_i64_buffer(values, validity),
            Self::Flags(values) => Column::from_bool_buffer(values, validity),
        }
        .map_err(pyerr)
    }
}

impl<'py> CellLayout<'py> {
    /// The declared numeric or bool column, each present cell converted by the lossless
    /// rule, each missing one missing.
    fn build_declared_numbers(
        &self,
        cells: &[Bound<'py, PyAny>],
    ) -> PyResult<Column> {
        let n = self.rows;
        if cells.len() != n {
            return Err(row_count_changed(n, cells.len()));
        }
        let mut held = self.held.iter().peekable();
        let values = match self.dtype {
            DType::F64 => {
                let mut out = Vec::<f64>::new();
                crate::errors::reserve_exact_vec(&mut out, n, "float64 values")?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => 0.0,
                        Class::Float(x) => x,
                        Class::Bool(b) => f64::from(u8::from(b)),
                        Class::Int(x) => {
                            exact_into(ExactValue::Int(i128::from(x)), ExactTarget::F64)
                                .map(ExactConverted::as_f64)
                                .map_err(pyerr)?
                        }
                        Class::Wide => crate::cell_scalar::wide_integer_as_float(
                            &held_wide(cell, item)?,
                            DType::F64,
                        )?,
                        Class::Text
                        | Class::Instant(_)
                        | Class::Missing
                        | Class::MissingInstant => {
                            return Err(crate::coerce::column_value_error());
                        }
                    });
                }
                Declared::Floats(out)
            }
            DType::I64 => {
                let mut out = Vec::<i64>::new();
                crate::errors::reserve_exact_vec(&mut out, n, "int64 values")?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => 0,
                        Class::Int(x) => x,
                        Class::Bool(b) => i64::from(b),
                        Class::Float(x) => exact_into(ExactValue::Float(x), ExactTarget::I64)
                            .map(ExactConverted::as_i64)
                            .map_err(pyerr)?,
                        Class::Wide => {
                            let wide = held_wide(cell, item)?;
                            return Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
                                ExactTarget::I64,
                                &wide,
                            )));
                        }
                        Class::Text
                        | Class::Instant(_)
                        | Class::Missing
                        | Class::MissingInstant => {
                            return Err(crate::coerce::column_value_error());
                        }
                    });
                }
                Declared::Ints(volas_core::Buffer::from_vec(out))
            }
            DType::Bool | DType::F32 | DType::I32 | DType::Utf8 | DType::Datetime => {
                let mut out = Vec::<bool>::new();
                crate::errors::reserve_exact_vec(&mut out, n, "bool values")?;
                for (at, item) in cells.iter().enumerate() {
                    let cell = held.next_if(|cell| cell.at == at);
                    out.push(match class_of(cell, item)? {
                        class if self.is_missing(class) => false,
                        Class::Bool(b) => b,
                        _ => return Err(crate::coerce::column_value_error()),
                    });
                }
                Declared::Flags(volas_core::Buffer::from_vec(out))
            }
        };
        if !self.masked {
            return values.into_column(Validity::dense());
        }
        // the missing rows, read again where they are: no row-sized flags beside the values
        let mut held = self.held.iter().peekable();
        let mut error = None;
        let validity = Validity::from_valid_iter(
            n,
            cells.iter().enumerate().map(|(at, item)| {
                match class_of(held.next_if(|cell| cell.at == at), item) {
                    Ok(class) => !self.is_missing(class),
                    Err(e) => {
                        error.get_or_insert(e);
                        false
                    }
                }
            }),
        )
        .map_err(pyerr)?;
        match error {
            Some(error) => Err(error),
            None => values.into_column(validity),
        }
    }
}

/// The class of the cell `item` at a row: what it was normalized to when it is held,
/// else the exact builtin it is.
pub(super) fn class_of<'py>(cell: Option<&HeldCell<'py>>, item: &Bound<'py, PyAny>) -> PyResult<Class> {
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
