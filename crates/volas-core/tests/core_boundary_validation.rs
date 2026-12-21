use volas_core::datetime::{Strftime, Strptime, NAT};
use volas_core::tz::{read_zone_file, ZoneReadError};
use volas_core::{
    Column, DataFrame, DatetimeParseErrors, DuplicateKeep, Index, IndexKind, MemoryBudget,
    MemoryRefusalOrigin, NanPolicy, RangeLabels, RankMethod, Tz, VolasError,
};

#[test]
fn strftime_two_tier_validation_eager_scalar_deferred_empty_or_all_na_column() {
    let budget = MemoryBudget::tracked();

    // Tier 1 (scalar/compiler APIs): invalid format strings must fail eagerly at construction
    // and in `datetime::strftime`, before any instant (including NAT) is formatted.
    for bad in ["%", "%Q", "%#z", "%Y-%"] {
        let mut res = budget.try_reserve(0, "strftime boundary").unwrap();
        let err = match Strftime::new_funded(bad, &mut res) {
            Err(e) => e,
            Ok(_) => panic!("expected Value error for {bad:?}"),
        };
        drop(res);
        assert!(matches!(err, VolasError::Value(_)), "expected Value error for {bad:?}, got {err:?}");
        let err = volas_core::datetime::strftime(NAT, &Tz::Utc, bad).unwrap_err();
        assert!(matches!(err, VolasError::Value(_)), "expected Value error in datetime::strftime for {bad:?}, got {err:?}");
    }

    // Tier 2 (batch column API): empty and all-NA datetime columns return empty/all-NA Utf8
    // without compiling the format; a column with >= 1 present value rejects invalid formats.
    let empty_dt = Column::datetime(vec![]).unwrap();
    let col_budget = MemoryBudget::tracked();
    let empty_out = empty_dt
        .dt_strftime_funded("%Q", &Tz::DATETIME_COLUMN, &col_budget)
        .unwrap();
    assert_eq!(empty_out.dtype(), volas_core::DType::Utf8);
    assert!(empty_out.is_empty());

    let all_na = Column::datetime_with(
        vec![NAT, NAT],
        volas_core::Validity::from_valid_iter(2, [false, false]).unwrap(),
    ).unwrap();
    let all_na_out = all_na
        .dt_strftime_funded("%Q", &Tz::DATETIME_COLUMN, &col_budget)
        .unwrap();
    assert_eq!(all_na_out.dtype(), volas_core::DType::Utf8);
    assert_eq!(all_na_out.len(), 2);
    assert_eq!(all_na_out.null_count(), 2);

    let with_present = Column::datetime_with(
        vec![NAT, 0],
        volas_core::Validity::from_valid_iter(2, [false, true]).unwrap(),
    ).unwrap();
    let reject_budget = MemoryBudget::tracked_with_quantum(1);
    let err = with_present
        .dt_strftime_funded("%Q", &Tz::DATETIME_COLUMN, &reject_budget)
        .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value error on column with present value, got {err:?}");
    assert_eq!(reject_budget.report().reserved_bytes, 0);

    // Valid format formats NAT as "NaT" into funded String.
    let mut res = budget.try_reserve(0, "strftime boundary").unwrap();
    let valid = Strftime::new_funded("%Y-%m-%d", &mut res).unwrap();
    let mut out = String::new();
    valid.format_into_funded(NAT, &Tz::Utc, &mut out, &mut res).unwrap();
    assert_eq!(out.as_str(), "NaT");
}

#[test]
fn strptime_coerce_rejects_invalid_format_and_zone_name_at_construction() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "strptime boundary").unwrap();

    // %Z and malformed format strings must fail at construction regardless of Coerce.
    for bad in ["%Y-%m-%d %Z", "%Q", "%Y-%"] {
        let err = match Strptime::new_funded(bad, &mut res) {
            Err(e) => e,
            Ok(_) => panic!("expected Value error for {bad:?}"),
        };
        assert!(matches!(err, VolasError::Value(_)), "expected Value error for {bad:?}, got {err:?}");
    }

    // Coerce tolerates non-matching input text when the format itself is valid.
    let parser = Strptime::new_funded("%Y-%m-%d", &mut res).unwrap();
    let coerced = parser
        .parse_funded("not-a-date", &Tz::Utc, DatetimeParseErrors::Coerce, &mut res)
        .unwrap();
    assert_eq!(coerced, None);
}

#[test]
fn read_zone_file_distinguishes_not_found_from_other_io_errors() {
    let tmp = std::env::temp_dir().join(format!(
        "volas_core_zone_read_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Missing file returns Ok(None).
    assert!(matches!(read_zone_file(&tmp, "Etc/DoesNotExist"), Ok(None)));

    // Invalid key returns Err(ZoneReadError::InvalidKey(_)).
    assert!(matches!(read_zone_file(&tmp, "../UTC"), Err(ZoneReadError::InvalidKey(_))));

    // Passing a regular file as the zoneinfo root triggers a non-NotFound OS I/O error (NotADirectory).
    let file_as_root = tmp.join("not_a_dir");
    std::fs::write(&file_as_root, b"x").unwrap();
    let err = match read_zone_file(&file_as_root, "UTC") {
        Err(e) => e,
        Ok(_) => panic!("expected ZoneReadError::Io for non-NotFound I/O error"),
    };
    assert!(
        matches!(err, ZoneReadError::Io { .. }),
        "expected ZoneReadError::Io for non-NotFound I/O error, got {err:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn range_labels_checked_rejects_zero_step() {
    let err = RangeLabels::checked(0, 0, 5).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value error for step == 0, got {err:?}");
    let err_empty = RangeLabels::checked(0, 0, 0).unwrap_err();
    assert!(matches!(err_empty, VolasError::Value(_)), "expected Value error for empty step == 0, got {err_empty:?}");

    let ok = RangeLabels::checked(10, -2, 3).unwrap();
    assert_eq!(ok.parts(), (10, -2, 3));
}

#[test]
fn dataframe_mode_in_budget_and_zero_column_drop_duplicates() {
    let budget = MemoryBudget::with_cap_and_quantum(1024 * 1024, 1);

    // DataFrame::mode_funded chooses smallest tied mode per column.
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::i64(vec![3, 1, 3, 1, 2]),
            Column::f64_with(
                vec![0.0; 5],
                volas_core::Validity::from_valid_iter(5, [false; 5]).unwrap(),
            ).unwrap(),
        ],
        None,
    )
    .unwrap();
    let mode_df = df.mode_funded(true, &budget).unwrap();
    assert_eq!(mode_df.height(), 1);
    assert_eq!(mode_df.column("a").unwrap().as_i64(), Some(&[1][..]));
    assert_eq!(mode_df.column("b").unwrap().null_count(), 1);
    drop(mode_df);
    assert_eq!(budget.report().reserved_bytes, 0);

    // Zero-column DataFrame drop_duplicates_funded for First / Last / None.
    let idx = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
    let empty_cols = DataFrame::new(vec![], vec![], Some(idx)).unwrap();

    let first = empty_cols
        .drop_duplicates_funded(None, DuplicateKeep::First, &budget)
        .unwrap();
    assert_eq!(first.height(), 1);
    {
        let mut res = budget.try_reserve(0, "test").unwrap();
        assert_eq!(first.index().to_i64_labels_funded(&mut res).unwrap().as_slice(), &[10]);
    }

    let last = empty_cols
        .drop_duplicates_funded(None, DuplicateKeep::Last, &budget)
        .unwrap();
    assert_eq!(last.height(), 1);
    {
        let mut res = budget.try_reserve(0, "test").unwrap();
        assert_eq!(last.index().to_i64_labels_funded(&mut res).unwrap().as_slice(), &[30]);
    }

    let none = empty_cols
        .drop_duplicates_funded(None, DuplicateKeep::None, &budget)
        .unwrap();
    assert_eq!(none.height(), 0);

    drop((first, last, none));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn explicit_cap_refusal_uses_structured_boolean_not_message_parsing() {
    let cap = 64u64;
    let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let real_err = budget.try_reserve(8192, "structured refusal test").unwrap_err();
    assert!(budget.is_explicit_cap_refusal(&real_err));
    assert!(matches!(
        &real_err,
        VolasError::Memory(f) if f.origin == MemoryRefusalOrigin::ExplicitCap && f.limit_bytes == u128::from(cap)
    ));

    // A spoofed message with HostCap origin must NOT be treated as an explicit cap refusal.
    let spoofed = VolasError::quantized_memory_failure(
        format!("cannot reserve 1 test: 128 bytes exceed the memory budget of {cap} bytes"),
        MemoryRefusalOrigin::HostCap,
        128,
        128,
        0,
        u128::from(cap),
    );
    assert!(!budget.is_explicit_cap_refusal(&spoofed));

    // A refusal from a different cap must NOT match this budget.
    let other_budget = MemoryBudget::with_cap_and_quantum(cap * 2, 1);
    assert!(!other_budget.is_explicit_cap_refusal(&real_err));
    assert!(!budget.is_explicit_cap_refusal(&VolasError::Value("not memory".into())));
}

#[test]
fn slice_validators_canonical_tz_and_enum_parsers() {
    let budget = MemoryBudget::tracked();

    assert!(Index::validate_i64_slice_funded(&[1, 3, 2], &budget).is_ok());
    assert!(Index::validate_i64_slice_funded(&[1, 2, 1], &budget).is_err());

    assert!(Index::validate_str_slice_funded(&["a", "c", "b"], &budget).is_ok());
    assert!(Index::validate_str_slice_funded(&["a", "b", "a"], &budget).is_err());

    assert!(Index::validate_datetime_slice_funded(&[10, 20, 30], &budget).is_ok());
    assert!(Index::validate_datetime_slice_funded(&[10, NAT, 30], &budget).is_err());
    assert!(Index::validate_datetime_slice_funded(&[10, 30, 20], &budget).is_err());

    assert_eq!(Tz::canonicalize("utc").unwrap(), "UTC");
    assert_eq!(Tz::canonicalize("Z").unwrap(), "UTC");
    assert_eq!(Tz::canonicalize("+0800").unwrap(), "+08:00");
    assert!(Tz::canonicalize("../UTC").is_err());

    assert_eq!(DuplicateKeep::from_name("first").unwrap(), DuplicateKeep::First);
    assert_eq!(DuplicateKeep::from_name("last").unwrap(), DuplicateKeep::Last);
    assert_eq!(DuplicateKeep::from_name("none").unwrap(), DuplicateKeep::None);
    assert!(DuplicateKeep::from_name("all").is_err());

    assert_eq!(RankMethod::from_name("average").unwrap(), RankMethod::Average);
    assert_eq!(RankMethod::from_name("dense").unwrap(), RankMethod::Dense);
    assert!(RankMethod::from_name("unknown").is_err());

    assert_eq!(NanPolicy::from_name("propagate").unwrap(), NanPolicy::Propagate);
    assert_eq!(NanPolicy::from_name("omit").unwrap(), NanPolicy::Omit);
    assert_eq!(NanPolicy::from_name("raise").unwrap(), NanPolicy::Raise);
    assert!(NanPolicy::from_name("ignore").is_err());

    let dup = VolasError::DuplicateIndexLabel { label: "42".into(), position: 1 };
    assert!(!dup.detail().starts_with("value error:"));
}
