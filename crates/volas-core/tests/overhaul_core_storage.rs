//! Regression tests for core storage contracts: exact float-to-integer casting,
//! string builder peak admission, Kleene boolean reductions, quantile validation,
//! scalar truthiness, value_counts/mode/isin, row_duplicated, f16 decoding,
//! Series timezone localization/conversion, nullable f64 domain ownership,
//! hash table control-tail pricing, and DataFrame slice modes.

use std::sync::Arc;

use volas_core::{
    f16_bits_to_f64, frame_shell_bytes, hashtable_bytes, index_storage_bytes, reduce_scalars,
    validate_quantile, CastTarget, Column, DType, DataFrame, DuplicateKeep, Index, IndexKind,
    MemoryBudget, Reduction, ReductionOptions, Scalar, Series, SliceMode, StrBufferBuilder, Tz,
    Validity, VolasError, BUFFER_OWNER_BYTES, VALIDITY_OWNER_BYTES,
};

#[test]
fn cast_float_to_i64_rejects_fractional_values_with_precision_loss() {
    let frac_f64 = Column::f64(vec![1.5]);
    assert!(matches!(
        frac_f64.astype(CastTarget::DType(DType::I64)),
        Err(VolasError::PrecisionLoss(_))
    ));

    let frac_f32 = Column::f32(vec![-2.25]);
    assert!(matches!(
        frac_f32.astype(CastTarget::DType(DType::I64)),
        Err(VolasError::PrecisionLoss(_))
    ));

    let exact_f64 = Column::f64(vec![2.0, -3.0, 0.0]);
    let cast = exact_f64.astype(CastTarget::DType(DType::I64)).unwrap();
    assert_eq!(cast.as_i64(), Some(&[2, -3, 0][..]));
}

#[test]
fn strbuf_try_push_admits_doubling_reallocation_peak() {
    let mut builder = StrBufferBuilder::with_capacity(0);
    // A tight budget large enough for the first small push, too small for a huge
    // doubling reallocation peak.
    let tight = MemoryBudget::with_cap(Some(64));
    assert!(builder.try_push_in_budget("ab", &tight, builder.capacity_bytes()).is_ok());
    let huge = "x".repeat(128);
    let err = builder.try_push_in_budget(&huge, &tight, builder.capacity_bytes());
    assert!(matches!(err, Err(VolasError::Memory(_))));
}

#[test]
fn reduction_any_and_all_follow_kleene_three_valued_logic() {
    let mut budget = MemoryBudget::host_default();
    let skip = ReductionOptions { skipna: true, ..ReductionOptions::default() };
    let keep = ReductionOptions { skipna: false, ..ReductionOptions::default() };

    let tf_na = Column::bool_with(
        vec![true, false, false],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let f_na = Column::bool_with(
        vec![false, false],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let t_na = Column::bool_with(
        vec![true, false],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();

    // Kleene OR: true | NA == true even when skipna=false; false | NA == NA when skipna=false
    assert_eq!(tf_na.reduce(Reduction::Any, None, keep, &mut budget).unwrap(), Scalar::Bool(true));
    assert_eq!(f_na.reduce(Reduction::Any, None, keep, &mut budget).unwrap(), Scalar::NA(DType::Bool));
    assert_eq!(f_na.reduce(Reduction::Any, None, skip, &mut budget).unwrap(), Scalar::Bool(false));

    // Kleene AND: false & NA == false even when skipna=false; true & NA == NA when skipna=false
    assert_eq!(tf_na.reduce(Reduction::All, None, keep, &mut budget).unwrap(), Scalar::Bool(false));
    assert_eq!(t_na.reduce(Reduction::All, None, keep, &mut budget).unwrap(), Scalar::NA(DType::Bool));
    assert_eq!(t_na.reduce(Reduction::All, None, skip, &mut budget).unwrap(), Scalar::Bool(true));

    // Non-bool dtypes follow Scalar::truth
    let ints = Column::i64(vec![0, 5, 0]);
    assert_eq!(ints.reduce(Reduction::Any, None, skip, &mut budget).unwrap(), Scalar::Bool(true));
    assert_eq!(ints.reduce(Reduction::All, None, skip, &mut budget).unwrap(), Scalar::Bool(false));

    // Scalar slice reduction matches Column reduction
    assert_eq!(
        reduce_scalars(&[Scalar::Bool(false), Scalar::NA(DType::Bool)], Reduction::Any, keep, &mut budget).unwrap(),
        Scalar::NA(DType::Bool)
    );
    assert_eq!(
        reduce_scalars(&[Scalar::Bool(true), Scalar::NA(DType::Bool)], Reduction::Any, keep, &mut budget).unwrap(),
        Scalar::Bool(true)
    );
    assert_eq!(
        reduce_scalars(&[Scalar::Bool(false), Scalar::NA(DType::Bool)], Reduction::All, keep, &mut budget).unwrap(),
        Scalar::Bool(false)
    );
    assert_eq!(
        reduce_scalars(&[Scalar::Bool(true), Scalar::NA(DType::Bool)], Reduction::All, keep, &mut budget).unwrap(),
        Scalar::NA(DType::Bool)
    );
}

#[test]
fn validate_quantile_checks_unit_interval() {
    assert!(validate_quantile(0.0).is_ok());
    assert!(validate_quantile(0.5).is_ok());
    assert!(validate_quantile(1.0).is_ok());
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(validate_quantile(bad), Err(VolasError::Value(_))));
    }
}

#[test]
fn scalar_truth_matches_pandas_truthiness() {
    assert_eq!(Scalar::NA(DType::F64).truth(), None);
    assert_eq!(Scalar::Bool(true).truth(), Some(true));
    assert_eq!(Scalar::Bool(false).truth(), Some(false));
    assert_eq!(Scalar::I64(0).truth(), Some(false));
    assert_eq!(Scalar::I64(-1).truth(), Some(true));
    assert_eq!(Scalar::I32(0).truth(), Some(false));
    assert_eq!(Scalar::I32(2).truth(), Some(true));
    assert_eq!(Scalar::F64(0.0).truth(), Some(false));
    assert_eq!(Scalar::F64(-0.0).truth(), Some(false));
    assert_eq!(Scalar::F64(f64::NAN).truth(), Some(true));
    assert_eq!(Scalar::F32(0.0).truth(), Some(false));
    assert_eq!(Scalar::F32(1.5).truth(), Some(true));
}

#[test]
fn column_value_counts_mode_and_isin() {
    let mut budget = MemoryBudget::host_default();
    let col = Column::i64_with(
        vec![2, 1, 2, 0, 1, 3],
        Validity::from_valid_iter(6, [true, true, true, false, true, true]).unwrap(),
    )
    .unwrap();

    let (vals, counts) = col.value_counts(true, false, true, &mut budget).unwrap();
    assert_eq!(vals.as_i64(), Some(&[2, 1, 3][..]));
    assert_eq!(counts.as_i64(), Some(&[2, 2, 1][..]));

    let (vals_na, counts_na) = col.value_counts(false, false, false, &mut budget).unwrap();
    assert_eq!(vals_na.len(), 4);
    assert_eq!(counts_na.as_i64(), Some(&[2, 2, 1, 1][..]));

    // Mode returns ties sorted ascending
    let modes = col.mode(true, &mut budget).unwrap();
    assert_eq!(modes.as_i64(), Some(&[1, 2][..]));

    // Membership shares exact integer keys across numeric widths and tracks NA
    let probe = Column::f64_with(
        vec![1.0, 0.0],
        Validity::from_valid_iter(2, [true, false]).unwrap(),
    )
    .unwrap();
    let mask = col.isin(&probe, &mut budget).unwrap();
    assert_eq!(mask.as_bool(), Some(&[false, true, false, true, true, false][..]));
}

#[test]
fn dataframe_row_duplicated_honors_keep_and_subset() {
    let mut budget = MemoryBudget::host_default();
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::i64(vec![1, 1, 2, 1]),
            Column::str(vec!["x".into(), "y".into(), "x".into(), "x".into()]),
        ],
        None,
    )
    .unwrap();

    let first = df.row_duplicated(None, DuplicateKeep::First, &mut budget).unwrap();
    assert_eq!(first.as_bool(), Some(&[false, false, false, true][..]));

    let last = df.row_duplicated(None, DuplicateKeep::Last, &mut budget).unwrap();
    assert_eq!(last.as_bool(), Some(&[true, false, false, false][..]));

    let none = df.row_duplicated(None, DuplicateKeep::None, &mut budget).unwrap();
    assert_eq!(none.as_bool(), Some(&[true, false, false, true][..]));

    let sub = df.row_duplicated(Some(&[0]), DuplicateKeep::First, &mut budget).unwrap();
    assert_eq!(sub.as_bool(), Some(&[false, true, false, true][..]));

    assert!(matches!(
        df.row_duplicated(Some(&[9]), DuplicateKeep::First, &mut budget),
        Err(VolasError::Shape(_))
    ));
}

#[test]
fn f16_bits_to_f64_decodes_specials_subnormals_and_normals() {
    assert_eq!(f16_bits_to_f64(0x0000).to_bits(), 0.0f64.to_bits());
    assert_eq!(f16_bits_to_f64(0x8000).to_bits(), (-0.0f64).to_bits());
    assert_eq!(f16_bits_to_f64(0x3c00), 1.0);
    assert_eq!(f16_bits_to_f64(0xc000), -2.0);
    assert_eq!(f16_bits_to_f64(0x0001), 2.0f64.powi(-24));
    assert_eq!(f16_bits_to_f64(0x7c00), f64::INFINITY);
    assert_eq!(f16_bits_to_f64(0xfc00), f64::NEG_INFINITY);
    assert!(f16_bits_to_f64(0x7e00).is_nan());
}

#[test]
fn series_tz_localize_and_tz_convert() {
    let mut budget = MemoryBudget::host_default();
    let ns = volas_core::datetime::parse_ns("2021-01-01 12:00:00").unwrap();
    let naive_idx = Arc::new(
        Index::new(None, IndexKind::Datetime(vec![ns].into(), Tz::Naive)).unwrap(),
    );
    let s = Series::new(Some("px".into()), Column::f64(vec![100.0]), naive_idx).unwrap();

    // Naive cannot tz_convert
    assert!(matches!(s.tz_convert(Tz::Utc), Err(VolasError::DType(_))));

    // Localize naive -> NY shifts wall clock +5h to UTC instant
    let ny = Tz::parse("America/New_York").unwrap();
    let localized = s.tz_localize(Some(ny.clone()), &mut budget).unwrap();
    assert_eq!(localized.index().tz(), ny);
    assert!(matches!(localized.tz_localize(Some(Tz::Utc), &mut budget), Err(VolasError::DType(_))));

    // Convert aware -> UTC preserves instant
    let utc = localized.tz_convert(Tz::Utc).unwrap();
    assert_eq!(utc.index().tz(), Tz::Utc);

    // Localize(None) strips timezone back to naive wall clock
    let stripped = localized.tz_localize(None, &mut budget).unwrap();
    assert_eq!(stripped.index().tz(), Tz::Naive);

    // Non-datetime index errors
    let plain = Series::from_f64(Some("p".into()), vec![1.0]).unwrap();
    assert!(matches!(plain.tz_localize(Some(Tz::Utc), &mut budget), Err(VolasError::DType(_))));
    assert!(matches!(plain.tz_convert(Tz::Utc), Err(VolasError::DType(_))));
}

#[test]
fn hashtable_bytes_and_owner_pricing_constants() {
    assert_eq!(hashtable_bytes(0, 16), 0);
    // 1 entry -> minimum 4 buckets (1B ctrl + 16B slot each = 68B) + 16B SwissTable control tail = 84B
    assert_eq!(hashtable_bytes(1, 16), 4 * (16 + 1) + 16);
    const {
        assert!(BUFFER_OWNER_BYTES > 0);
        assert!(VALIDITY_OWNER_BYTES > 0);
    }

    let idx = Index::new(None, IndexKind::Int64(vec![1, 2, 3].into())).unwrap();
    assert!(index_storage_bytes(&idx) >= 24);
    assert!(frame_shell_bytes(3, 12) >= 12);
}

#[test]
fn dataframe_slice_rows_supports_read_only_and_live_append_modes() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::f64(vec![10.0, 20.0, 30.0, 40.0])],
        None,
    )
    .unwrap();

    let ro = df.slice_rows(1, 3, SliceMode::ReadOnly).unwrap();
    assert_eq!(ro.height(), 2);
    assert_eq!(ro.column("a").unwrap().as_f64(), Some(&[2.0, 3.0][..]));
    assert_eq!(ro.column("b").unwrap().as_f64(), Some(&[20.0, 30.0][..]));

    let mut live = df.slice_rows(1, 3, SliceMode::LiveAppend).unwrap();
    assert_eq!(live.height(), 2);
    let extra = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![5.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Int64(vec![3].into())).unwrap()),
    )
    .unwrap();
    live.append(&extra).unwrap();
    assert_eq!(live.height(), 3);
    assert_eq!(live.column("a").unwrap().as_f64(), Some(&[2.0, 3.0, 5.0][..]));
}
