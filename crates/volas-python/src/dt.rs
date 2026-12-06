//! ``Series.dt`` — the datetime accessor (pandas-aligned, Series-only by owner
//! ruling 2026-06-12: no ``DataFrame.dt``).
//!
//! Component reads and rounding share their kernels with the scalar API. A ``NaT``
//! cell stays missing in the result (int64/bool/str validity, datetime ``NaT``), matching pandas-nullable semantics.
//!
//! pandas members deliberately NOT exposed (contract waivers):
//! ``date`` / ``time`` / ``timetz`` / ``to_pydatetime`` (return Python objects),
//! ``to_period`` / ``freq`` (period dtype out-of-scope), and
//! ``tz_localize`` / ``tz_convert`` (a tz lives on the index or a scalar,
//! never on a value column).

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::prelude::*;

use volas_core::datetime::{Civil, Rounding};
use volas_core::{datetime, Column, DataFrame, Series, StrBufferBuilder, Tz, Validity};

use crate::frame::PyDataFrame;
use crate::scalar::{day_name, month_name};
use crate::series::PySeries;
use crate::pyerr;

/// The object returned by ``Series.dt``; the getter guarantees the column is
/// ``datetime64[ns]``.
#[pyclass(name = "DatetimeAccessor", module = "volas_rs")]
pub struct PyDt {
    pub(crate) parent: Py<PySeries>,
}

impl PyDt {
    fn column<'py>(&'py self, py: Python<'py>) -> PyResult<pyo3::PyRef<'py, PySeries>> {
        Ok(self.parent.try_borrow(py)?)
    }
}

struct DatetimeColumn<'a>(&'a Series);

impl DatetimeColumn<'_> {
    fn ns(&self) -> &[i64] {
        match self.0.data().view() {
            ColumnView::Datetime(v) => v,
            _ => unreachable!("the .dt getter guards the dtype"), // LCOV_EXCL_LINE
        }
    }

    fn wrap(&self, data: Column) -> PyResult<PySeries> {
        Ok(PySeries {
            inner: Series::new(self.0.name().map(str::to_owned), data, Arc::clone(self.0.index())).map_err(pyerr)?,
        })
    }

    /// An int64 calendar-component column, admitted before allocating without an
    /// intermediate `Vec<Option<i64>>`.
    fn map_i64(&self, f: impl Fn(&Civil) -> i64) -> PyResult<PySeries> {
        self.map_i64_ns(|ns| f(&Tz::DATETIME_COLUMN.civil(ns)))
    }

    fn map_i64_ns(&self, f: impl Fn(i64) -> i64) -> PyResult<PySeries> {
        let ns = self.ns();
        let n = ns.len();
        let has_nulls = ns.contains(&datetime::NAT);
        let kind = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::I64,
            rows: n,
            spare: 0,
            validity: if has_nulls {
                volas_core::ValiditySpec::Bitmap { rows: n }
            } else {
                volas_core::ValiditySpec::None
            },
        };
        let mut budget = volas_core::MemoryBudget::host_default();
        let (plan, slot) = volas_core::MaterializationPlan::single("datetime component bytes", n, kind);
        let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
        let mut out = admitted.alloc_vec::<i64>(slot, n).map_err(pyerr)?;
        for &x in ns {
            out.push(if x == datetime::NAT { 0 } else { f(x) });
        }
        let validity = if has_nulls {
            admitted
                .alloc_validity_from_iter(slot, n, ns.iter().map(|&x| x != datetime::NAT))
                .map_err(pyerr)?
        } else {
            Validity::dense()
        };
        admitted.finish();
        self.wrap(Column::i64_with(out, validity).map_err(pyerr)?)
    }

    /// A bool calendar-predicate column, admitted before allocating without an
    /// intermediate `Vec<Option<bool>>`.
    fn map_bool(&self, f: impl Fn(&Civil) -> bool) -> PyResult<PySeries> {
        let ns = self.ns();
        let n = ns.len();
        let has_nulls = ns.contains(&datetime::NAT);
        let kind = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::Bool,
            rows: n,
            spare: 0,
            validity: if has_nulls {
                volas_core::ValiditySpec::Bitmap { rows: n }
            } else {
                volas_core::ValiditySpec::None
            },
        };
        let mut budget = volas_core::MemoryBudget::host_default();
        let (plan, slot) = volas_core::MaterializationPlan::single("datetime predicate bytes", n, kind);
        let mut admitted = plan.admit(&mut budget).map_err(pyerr)?;
        let mut out = admitted.alloc_vec::<bool>(slot, n).map_err(pyerr)?;
        for &x in ns {
            out.push(x != datetime::NAT && f(&Tz::DATETIME_COLUMN.civil(x)));
        }
        let validity = if has_nulls {
            admitted
                .alloc_validity_from_iter(slot, n, ns.iter().map(|&x| x != datetime::NAT))
                .map_err(pyerr)?
        } else {
            Validity::dense()
        };
        admitted.finish();
        self.wrap(Column::bool_with(out, validity).map_err(pyerr)?)
    }

    /// A str calendar-name column.
    fn map_str(&self, f: impl Fn(&Civil) -> &'static str) -> PyResult<PySeries> {
        let ns = self.ns();
        let buf = volas_core::StrBuffer::try_from_slices(ns.iter().map(|&x| {
            if x == datetime::NAT { "" } else { f(&Tz::DATETIME_COLUMN.civil(x)) }
        }))
        .map_err(pyerr)?;
        let validity = Validity::from_valid_iter(ns.len(), ns.iter().map(|&x| x != datetime::NAT)).map_err(pyerr)?;
        let col = Column::from_str_buffer(buf, validity).map_err(pyerr)?;
        self.wrap(col)
    }

    /// An int64 sub-second component column, read from the instant itself.
    fn sub_second(&self, f: impl Fn(i64) -> i64) -> PyResult<PySeries> {
        self.map_i64_ns(f)
    }

    /// Round a datetime column on the UTC grid. NaT stays NaT.
    fn rounded(&self, unit_ns: i64, mode: Rounding) -> PyResult<PySeries> {
        let ns = self.ns();
        let n = ns.len();
        let mut out = volas_core::reserve_rows(n, "rounded datetime values").map_err(pyerr)?;
        for &x in ns {
            let rounded = if x == datetime::NAT {
                x
            } else {
                datetime::round_wall(x, &Tz::DATETIME_COLUMN, unit_ns, mode).map_err(pyerr)?
            };
            out.push(rounded);
        }
        self.wrap(Column::datetime(out))
    }
}

#[pymethods]
impl PyDt {
    /// Calendar year per element (pandas ``.dt.year``); int64, NaT -> NA.
    #[getter]
    fn year(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::year)
    }
    /// Calendar month, 1..=12 (pandas ``.dt.month``).
    #[getter]
    fn month(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::month)
    }
    /// Day of month, 1..=31 (pandas ``.dt.day``).
    #[getter]
    fn day(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::day)
    }
    /// Hour, 0..=23 (pandas ``.dt.hour``).
    #[getter]
    fn hour(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::hour)
    }
    /// Minute, 0..=59 (pandas ``.dt.minute``).
    #[getter]
    fn minute(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::minute)
    }
    /// Second, 0..=59 (pandas ``.dt.second``).
    #[getter]
    fn second(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::second)
    }
    /// Microsecond component, 0..=999_999 (pandas ``.dt.microsecond``).
    #[getter]
    fn microsecond(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).sub_second(|ns| ns.rem_euclid(1_000_000_000) / 1_000)
    }
    /// Nanosecond component, 0..=999 (pandas ``.dt.nanosecond``).
    #[getter]
    fn nanosecond(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).sub_second(|ns| ns.rem_euclid(1_000))
    }
    /// Day of week, Monday=0 .. Sunday=6 (pandas ``.dt.dayofweek``).
    #[getter]
    fn dayofweek(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::weekday)
    }
    /// Alias of ``dayofweek`` (pandas keeps both spellings).
    #[getter]
    fn day_of_week(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::weekday)
    }
    /// Alias of ``dayofweek`` (a property here, like pandas ``.dt.weekday``).
    #[getter]
    fn weekday(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::weekday)
    }
    /// Ordinal day of the year, 1..=366 (pandas ``.dt.dayofyear``).
    #[getter]
    fn dayofyear(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::day_of_year)
    }
    /// Alias of ``dayofyear``.
    #[getter]
    fn day_of_year(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::day_of_year)
    }
    /// Quarter of the year, 1..=4 (pandas ``.dt.quarter``).
    #[getter]
    fn quarter(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::quarter)
    }
    /// Days in the element's month, 28..=31 (pandas ``.dt.days_in_month``).
    #[getter]
    fn days_in_month(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::days_in_month)
    }
    /// Alias of ``days_in_month``.
    #[getter]
    fn daysinmonth(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_i64(Civil::days_in_month)
    }

    /// Whether the element is the first day of its month (pandas
    /// ``.dt.is_month_start``); bool, NaT -> NA.
    #[getter]
    fn is_month_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_month_start)
    }
    /// Whether the element is the last day of its month.
    #[getter]
    fn is_month_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_month_end)
    }
    /// Whether the element is the first day of its quarter.
    #[getter]
    fn is_quarter_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_quarter_start)
    }
    /// Whether the element is the last day of its quarter.
    #[getter]
    fn is_quarter_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_quarter_end)
    }
    /// Whether the element is January 1st.
    #[getter]
    fn is_year_start(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_year_start)
    }
    /// Whether the element is December 31st.
    #[getter]
    fn is_year_end(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_year_end)
    }
    /// Whether the element's year is a leap year.
    #[getter]
    fn is_leap_year(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_bool(Civil::is_leap_year)
    }

    /// The English day name per element, e.g. ``"Monday"`` (pandas
    /// ``.dt.day_name()``); str, NaT -> NA.
    fn day_name(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_str(day_name)
    }
    /// The English month name per element, e.g. ``"June"``.
    fn month_name(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).map_str(month_name)
    }
    /// Format each element with a ``strftime`` pattern (pandas
    /// ``.dt.strftime``); str, NaT -> NA.
    fn strftime(&self, py: Python<'_>, fmt: &str) -> PyResult<PySeries> {
        let formatter = datetime::Strftime::new(fmt);
        let series = self.column(py)?;
        let column = DatetimeColumn(&series.inner);
        let ns = column.ns();
        let n = ns.len();
        let present = ns.iter().filter(|&&x| x != datetime::NAT).count();
        let total_bytes = if present == 0 {
            0
        } else if formatter.is_fixed_width() {
            let sample = ns.iter().copied().find(|&x| x != datetime::NAT).unwrap();
            let per_row = formatter
                .output_bytes(sample, &Tz::DATETIME_COLUMN)
                .map_err(pyerr)?;
            (present as u128).saturating_mul(per_row)
        } else {
            let mut sum = 0u128;
            for &instant in ns {
                if instant != datetime::NAT {
                    let each = formatter
                        .output_bytes(instant, &Tz::DATETIME_COLUMN)
                        .map_err(pyerr)?;
                    sum = sum.saturating_add(each);
                }
            }
            sum
        };
        let mut builder = StrBufferBuilder::try_with_total(n, total_bytes).map_err(pyerr)?;
        let mut scratch = String::new();
        for &instant in ns {
            if instant == datetime::NAT {
                builder.push("");
            } else {
                formatter
                    .format_into(instant, &Tz::DATETIME_COLUMN, &mut scratch)
                    .map_err(pyerr)?;
                builder.push(&scratch);
            }
        }
        let validity = Validity::from_valid_iter(n, ns.iter().map(|&x| x != datetime::NAT)).map_err(pyerr)?;
        let col = Column::from_str_buffer(builder.finish(), validity).map_err(pyerr)?;
        column.wrap(col)
    }

    /// Midnight of each element's day (pandas ``.dt.normalize()``); datetime,
    /// NaT stays NaT.
    fn normalize(&self, py: Python<'_>) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).rounded(86_400_000_000_000, Rounding::Floor)
    }
    /// Floor each element to a frequency boundary (``'D' 'h' '15min' …``,
    /// pandas ``.dt.floor``).
    fn floor(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).rounded(crate::scalar::parse_freq_ns(freq)?, Rounding::Floor)
    }
    /// Ceil each element to a frequency boundary (see ``floor``).
    fn ceil(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).rounded(crate::scalar::parse_freq_ns(freq)?, Rounding::Ceil)
    }
    /// Round each element to the nearest frequency boundary, ties to even
    /// (pandas ``.dt.round``).
    fn round(&self, py: Python<'_>, freq: &str) -> PyResult<PySeries> {
        DatetimeColumn(&self.column(py)?.inner).rounded(crate::scalar::parse_freq_ns(freq)?, Rounding::HalfEven)
    }

    /// The ISO calendar as a DataFrame with ``year`` / ``week`` / ``day``
    /// columns (pandas ``.dt.isocalendar()``); int64 columns, a NaT row is NA
    /// across all three.
    fn isocalendar(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        let series = self.column(py)?;
        let column = DatetimeColumn(&series.inner);
        let ns = column.ns();
        let n = ns.len();
        let has_nulls = ns.contains(&datetime::NAT);
        let mut mat = volas_core::MaterializationPlan::new("isocalendar frame bytes", n);
        let col_kind = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::I64,
            rows: n,
            spare: 0,
            validity: volas_core::ValiditySpec::None,
        };
        let year_slot = mat.push(col_kind, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
        let week_slot = mat.push(col_kind, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
        let day_slot = mat.push(col_kind, volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
        let valid_slot = has_nulls.then(|| {
            mat.push(
                volas_core::BufferKind::Overhead {
                    bytes: volas_core::ValiditySpec::Bitmap { rows: n }.bytes(),
                },
                volas_core::SharingMode::Owned,
                volas_core::Lifetime::Persistent,
            )
        });
        let mut budget = volas_core::MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget).map_err(pyerr)?;
        let mut years = admitted.alloc_vec::<i64>(year_slot, n).map_err(pyerr)?;
        let mut weeks = admitted.alloc_vec::<i64>(week_slot, n).map_err(pyerr)?;
        let mut days = admitted.alloc_vec::<i64>(day_slot, n).map_err(pyerr)?;
        // One civil decomposition per element directly into the three output columns.
        for &x in ns {
            if x == datetime::NAT {
                years.push(0);
                weeks.push(0);
                days.push(0);
            } else {
                let (y, w, d) = Tz::DATETIME_COLUMN.civil(x).iso_calendar();
                years.push(y);
                weeks.push(w);
                days.push(d);
            }
        }
        let validity = match valid_slot {
            Some(slot) => admitted
                .alloc_validity_from_iter(slot, n, ns.iter().map(|&x| x != datetime::NAT))
                .map_err(pyerr)?,
            None => Validity::dense(),
        };
        admitted.finish();
        let cols = vec![
            Column::i64_with(years, validity.clone()).map_err(pyerr)?,
            Column::i64_with(weeks, validity.clone()).map_err(pyerr)?,
            Column::i64_with(days, validity).map_err(pyerr)?,
        ];
        let names = vec!["year".to_string(), "week".to_string(), "day".to_string()];
        let df = DataFrame::new(names, cols, Some(series.inner.index().as_ref().clone()))
            .map_err(pyerr)?;
        PyDataFrame::plain(df)
    }

    /// The column-level timezone — always ``'UTC'``: a datetime column holds UTC
    /// instants and stores no zone of its own (a display zone lives on the index).
    #[getter]
    fn tz(&self) -> String {
        Tz::DATETIME_COLUMN.name()
    }
    /// The storage unit — always ``'ns'`` (like pandas ``.dt.unit``).
    #[getter]
    fn unit(&self) -> &'static str {
        "ns"
    }
}
