use crate::index::SharedIndex;

use crate::column::{Column, DatetimeField, DatetimeName, DatetimePredicate};
use crate::datetime::{self, Rounding};
use crate::dtype::DType;
use crate::error::VolasError;
use crate::index::{Index, IndexKind};
use crate::materialization::MemoryBudget;
use crate::series::Series;
use crate::tz::Tz;
use crate::validity::Validity;

fn dt_col(items: &[Option<&str>]) -> Column {
    let mut values = Vec::with_capacity(items.len());
    let mut valid = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Some(text) => {
                values.push(datetime::parse_ns_in_tz(text, &Tz::DATETIME_COLUMN).unwrap());
                valid.push(true);
            }
            None => {
                values.push(0);
                valid.push(false);
            }
        }
    }
    let validity = if valid.iter().all(|&v| v) {
        Validity::dense()
    } else {
        Validity::from_valid_iter(valid.len(), valid).unwrap()
    };
    Column::datetime_with(values, validity).unwrap()
}

fn i64_opt(col: &Column) -> Vec<Option<i64>> {
    let vals = col.as_i64().unwrap();
    (0..col.len()).map(|i| col.is_valid(i).then(|| vals[i])).collect()
}

fn bool_opt(col: &Column) -> Vec<Option<bool>> {
    let vals = col.as_bool().unwrap();
    (0..col.len()).map(|i| col.is_valid(i).then(|| vals[i])).collect()
}

fn dt_at(col: &Column, i: usize) -> Option<i64> {
    col.is_valid(i).then(|| col.as_datetime().unwrap()[i])
}

fn str_opt(col: &Column) -> Vec<Option<&str>> {
    (0..col.len()).map(|i| col.is_valid(i).then(|| col.str_at(i).unwrap())).collect()
}

fn sample_col() -> Column {
    dt_col(&[
        Some("2021-01-04 09:31:30"),
        None,
        Some("2024-02-29 23:59:59.123456789"),
        Some("2021-12-31 00:00:00"),
        Some("2020-04-01 12:00:00"),
    ])
}

#[test]
fn dt_fields_match_expected_and_preserve_nat() {
    let col = sample_col();
    let cases: &[(DatetimeField, [Option<i64>; 5])] = &[
        (DatetimeField::Year, [Some(2021), None, Some(2024), Some(2021), Some(2020)]),
        (DatetimeField::Month, [Some(1), None, Some(2), Some(12), Some(4)]),
        (DatetimeField::Day, [Some(4), None, Some(29), Some(31), Some(1)]),
        (DatetimeField::Hour, [Some(9), None, Some(23), Some(0), Some(12)]),
        (DatetimeField::Minute, [Some(31), None, Some(59), Some(0), Some(0)]),
        (DatetimeField::Second, [Some(30), None, Some(59), Some(0), Some(0)]),
        (DatetimeField::Microsecond, [Some(0), None, Some(123_456), Some(0), Some(0)]),
        (DatetimeField::Nanosecond, [Some(0), None, Some(789), Some(0), Some(0)]),
        (DatetimeField::Weekday, [Some(0), None, Some(3), Some(4), Some(2)]),
        (DatetimeField::DayOfYear, [Some(4), None, Some(60), Some(365), Some(92)]),
        (DatetimeField::Quarter, [Some(1), None, Some(1), Some(4), Some(2)]),
        (DatetimeField::DaysInMonth, [Some(31), None, Some(29), Some(31), Some(30)]),
    ];
    for &(field, expected) in cases {
        let mut budget = MemoryBudget::tracked();
        let out = col.dt_field(field, &mut budget).unwrap();
        assert_eq!(out.dtype(), DType::I64, "{field:?}");
        assert_eq!(i64_opt(&out), expected, "{field:?}");
    }
}

#[test]
fn dt_predicates_match_expected_and_preserve_nat() {
    let col = sample_col();
    let cases: &[(DatetimePredicate, [Option<bool>; 5])] = &[
        (DatetimePredicate::IsMonthStart, [Some(false), None, Some(false), Some(false), Some(true)]),
        (DatetimePredicate::IsMonthEnd, [Some(false), None, Some(true), Some(true), Some(false)]),
        (DatetimePredicate::IsQuarterStart, [Some(false), None, Some(false), Some(false), Some(true)]),
        (DatetimePredicate::IsQuarterEnd, [Some(false), None, Some(false), Some(true), Some(false)]),
        (DatetimePredicate::IsYearStart, [Some(false), None, Some(false), Some(false), Some(false)]),
        (DatetimePredicate::IsYearEnd, [Some(false), None, Some(false), Some(true), Some(false)]),
        (DatetimePredicate::IsLeapYear, [Some(false), None, Some(true), Some(false), Some(true)]),
    ];
    for &(pred, expected) in cases {
        let mut budget = MemoryBudget::tracked();
        let out = col.dt_predicate(pred, &mut budget).unwrap();
        assert_eq!(out.dtype(), DType::Bool, "{pred:?}");
        assert_eq!(bool_opt(&out), expected, "{pred:?}");
    }
}

#[test]
fn dt_names_and_strftime_cover_fixed_variable_empty_and_all_nat() {
    let col = sample_col();
    let mut budget = MemoryBudget::tracked();

    let days = col.dt_name(DatetimeName::Day, &mut budget).unwrap();
    assert_eq!(days.dtype(), DType::Utf8);
    assert_eq!(
        str_opt(&days),
        vec![Some("Monday"), None, Some("Thursday"), Some("Friday"), Some("Wednesday")]
    );

    let months = col.dt_name(DatetimeName::Month, &mut budget).unwrap();
    assert_eq!(
        str_opt(&months),
        vec![Some("January"), None, Some("February"), Some("December"), Some("April")]
    );

    let fixed = col.dt_strftime("%Y/%m/%d %H:%M:%S", &mut budget).unwrap();
    assert_eq!(fixed.dtype(), DType::Utf8);
    assert_eq!(
        str_opt(&fixed),
        vec![
            Some("2021/01/04 09:31:30"),
            None,
            Some("2024/02/29 23:59:59"),
            Some("2021/12/31 00:00:00"),
            Some("2020/04/01 12:00:00"),
        ]
    );

    let variable = col.dt_strftime("%B %d", &mut budget).unwrap();
    assert_eq!(
        str_opt(&variable),
        vec![Some("January 04"), None, Some("February 29"), Some("December 31"), Some("April 01")]
    );

    let err = col.dt_strftime("%Q", &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "unexpected error: {err:?}");

    let empty = dt_col(&[]);
    let out_empty = empty.dt_strftime("%Y", &mut budget).unwrap();
    assert_eq!(out_empty.len(), 0);
    assert_eq!(out_empty.dtype(), DType::Utf8);

    let all_nat = dt_col(&[None, None]);
    let out_nat = all_nat.dt_strftime("%Y-%m-%d", &mut budget).unwrap();
    assert_eq!(out_nat.len(), 2);
    assert_eq!(out_nat.null_count(), 2);
}

#[test]
fn dt_round_and_round_freq_handle_modes_nat_and_errors() {
    let col = sample_col();
    let mut budget = MemoryBudget::tracked();

    let norm = col.dt_round(datetime::NS_PER_DAY, Rounding::Floor, &mut budget).unwrap();
    assert_eq!(norm.dtype(), DType::Datetime);
    assert!(!norm.is_valid(1));
    assert_eq!(
        dt_at(&norm, 0),
        Some(datetime::parse_ns_in_tz("2021-01-04 00:00:00", &Tz::DATETIME_COLUMN).unwrap())
    );
    assert_eq!(
        dt_at(&norm, 2),
        Some(datetime::parse_ns_in_tz("2024-02-29 00:00:00", &Tz::DATETIME_COLUMN).unwrap())
    );

    let floored = col.dt_round_freq("15min", Rounding::Floor, &mut budget).unwrap();
    assert_eq!(
        dt_at(&floored, 0),
        Some(datetime::parse_ns_in_tz("2021-01-04 09:30:00", &Tz::DATETIME_COLUMN).unwrap())
    );
    let ceiled = col.dt_round_freq("h", Rounding::Ceil, &mut budget).unwrap();
    assert_eq!(
        dt_at(&ceiled, 0),
        Some(datetime::parse_ns_in_tz("2021-01-04 10:00:00", &Tz::DATETIME_COLUMN).unwrap())
    );
    let rounded = col.dt_round_freq("min", Rounding::HalfEven, &mut budget).unwrap();
    assert_eq!(
        dt_at(&rounded, 0),
        Some(datetime::parse_ns_in_tz("2021-01-04 09:32:00", &Tz::DATETIME_COLUMN).unwrap())
    );

    let err = col.dt_round_freq("2 weeks", Rounding::Floor, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "unexpected error: {err:?}");

    // Rounding overflow rolls back caller budget cleanly.
    let max_col = Column::datetime(vec![i64::MAX]).unwrap();
    let mut ov_budget = MemoryBudget::tracked();
    let err = max_col.dt_round(datetime::NS_PER_DAY, Rounding::Ceil, &mut ov_budget).unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)), "unexpected error: {err:?}");
    assert_eq!(ov_budget.shared_handle().unwrap().committed(), 0);
}

#[test]
fn dt_isocalendar_handles_iso_boundaries_nat_empty_and_preserves_index() {
    let col = dt_col(&[
        Some("2021-01-01 00:00:00"),
        None,
        Some("2021-01-04 09:31:30"),
        Some("2024-02-29 23:59:59.123456789"),
    ]);
    let idx = Index::new(None, IndexKind::Int64(vec![10, 20, 30, 40].into())).unwrap();
    let series = Series::new(Some("t".into()), col, SharedIndex::try_new(idx).unwrap()).unwrap();
    let mut budget = MemoryBudget::tracked();

    let df = series.dt_isocalendar(&mut budget).unwrap();
    assert_eq!(df.names(), &["year", "week", "day"]);
    assert_eq!(df.index().to_i64_labels().unwrap(), vec![10, 20, 30, 40]);
    assert_eq!(i64_opt(df.column("year").unwrap()), vec![Some(2020), None, Some(2021), Some(2024)]);
    assert_eq!(i64_opt(df.column("week").unwrap()), vec![Some(53), None, Some(1), Some(9)]);
    assert_eq!(i64_opt(df.column("day").unwrap()), vec![Some(5), None, Some(1), Some(4)]);

    let empty = Series::from_column(None, dt_col(&[])).unwrap();
    let empty_iso = empty.dt_isocalendar(&mut budget).unwrap();
    assert_eq!(empty_iso.height(), 0);
    assert_eq!(empty_iso.names(), &["year", "week", "day"]);
}

#[test]
fn dt_primitives_reject_non_datetime_and_enforce_budget() {
    let mut budget = MemoryBudget::tracked();
    let ints = Column::i64(vec![1, 2, 3]);
    assert!(matches!(ints.dt_field(DatetimeField::Year, &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_predicate(DatetimePredicate::IsLeapYear, &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_name(DatetimeName::Day, &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_round(datetime::NS_PER_DAY, Rounding::Floor, &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_round_freq("D", Rounding::Floor, &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_strftime("%Y", &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(ints.dt_isocalendar(&mut budget), Err(VolasError::DType(_))));

    let col = sample_col();
    let mut tight = MemoryBudget::with_cap(8);
    assert!(matches!(col.dt_field(DatetimeField::Year, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
    assert!(matches!(col.dt_name(DatetimeName::Day, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
    assert!(matches!(col.dt_strftime("%Y-%m-%d", &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
    assert!(matches!(col.dt_isocalendar(&mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.shared_handle().unwrap().committed(), 0);
}
