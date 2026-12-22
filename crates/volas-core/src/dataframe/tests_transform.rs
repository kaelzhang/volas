//! Pure-Rust unit tests for AR-13 core column & table transforms, paired reductions,
//! normalized value_counts, multi-input isin, and upfront cast preflight.

use super::*;
use crate::budget::MemoryBudget;
use crate::column::nullable_f64;
use crate::column::selection::Replacement;
use crate::ops::{ClipBound, RankMethod, UnaryFloatOp, UnaryOp};
use crate::{
    CastTarget, CellKey, Column, DType, MembershipInput, MembershipValue, NanPolicy, Reduction,
    ReductionOptions, Scalar, Validity, VolasError,
};

// ── Paired corr / cov on Column ──────────────────────────────────────────────

#[test]
fn column_corr_and_cov_funded_cover_exact_stats_na_nan_and_i64_domain() {
    let budget = MemoryBudget::tracked();
    let x = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
    let y = Column::f64(vec![2.0, 4.0, 6.0, 8.0]);
    let opts = ReductionOptions::default();

    let r = x.corr_funded(&y, opts, &budget).unwrap();
    let Scalar::F64(rv) = r else { panic!("expected f64 corr, got {r:?}") };
    assert!((rv - 1.0).abs() < 1e-12);

    let cov1 = x.cov_funded(&y, 1, opts, &budget).unwrap();
    let Scalar::F64(c1) = cov1 else { panic!("expected f64 cov, got {cov1:?}") };
    assert!((c1 - (10.0 / 3.0)).abs() < 1e-12);

    let cov0 = x.cov_funded(&y, 0, opts, &budget).unwrap();
    let Scalar::F64(c0) = cov0 else { panic!("expected f64 cov, got {cov0:?}") };
    assert!((c0 - 2.5).abs() < 1e-12);

    // Length mismatch & non-numeric rejection.
    let short = Column::f64(vec![1.0, 2.0]);
    assert!(matches!(x.corr_funded(&short, opts, &budget), Err(VolasError::Shape(_))));
    let text = Column::str(vec!["a".into(), "b".into(), "c".into(), "d".into()]);
    assert!(matches!(x.corr_funded(&text, opts, &budget), Err(VolasError::DType(_))));

    // NA on right excludes I64 > 2^53 on left (no spurious PrecisionLoss) and excludes NaN under Raise.
    let big = (1i64 << 53) + 1;
    let left_i64 = Column::i64(vec![1, big, 3, 4]);
    let right_na = nullable_f64([Some(2.0), None, Some(6.0), Some(8.0)]);
    let Scalar::F64(r_ok) = left_i64.corr_funded(&right_na, opts, &budget).unwrap() else {
        panic!("expected f64 corr");
    };
    assert!((r_ok - 1.0).abs() < 1e-12);

    let left_nan = Column::f64(vec![1.0, f64::NAN, 3.0, 4.0]);
    let raise_opts = ReductionOptions {
        nan_policy: NanPolicy::Raise,
        ..opts
    };
    // NaN at row 1 is paired with NA in `right_na` -> NA dominates, does NOT raise.
    let Scalar::F64(r_dom) = left_nan.corr_funded(&right_na, raise_opts, &budget).unwrap() else {
        panic!("expected f64 corr");
    };
    assert!((r_dom - 1.0).abs() < 1e-12);

    // Paired NaN with Raise -> error; with Omit -> skipped.
    assert!(matches!(
        left_nan.corr_funded(&y, raise_opts, &budget),
        Err(VolasError::Value(_))
    ));
    let omit_opts = ReductionOptions {
        nan_policy: NanPolicy::Omit,
        ..opts
    };
    let Scalar::F64(r_omit) = left_nan.corr_funded(&y, omit_opts, &budget).unwrap() else {
        panic!("expected f64 corr");
    };
    assert!((r_omit - 1.0).abs() < 1e-12);

    // skipna = false propagates NA; min_count enforces threshold.
    let no_skip = ReductionOptions { skipna: false, ..opts };
    assert_eq!(left_i64.corr_funded(&right_na, no_skip, &budget).unwrap(), Scalar::NA(DType::F64));
    let high_min = ReductionOptions { min_count: 5, ..opts };
    assert_eq!(x.corr_funded(&y, high_min, &budget).unwrap(), Scalar::NA(DType::F64));
}

// ── Normalized value_counts & multi-input isin ───────────────────────────────

#[test]
fn value_counts_normalized_funded_computes_frequencies_and_respects_budget() {
    let budget = MemoryBudget::tracked();
    let col = Column::i64_with(
        vec![10, 20, 10, 0],
        Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
    )
    .unwrap();

    // Raw counts (normalize = false) matches existing value_counts_funded.
    let (v_raw, c_raw) = col.value_counts_funded(true, true, false, &budget).unwrap();
    assert_eq!(v_raw.as_i64().unwrap(), &[10, 20]);
    assert_eq!(c_raw.as_i64().unwrap(), &[2, 1]);

    // Normalized dropna = true divides by present count (3).
    let (v_norm, c_norm) = col
        .value_counts_normalized_funded(true, true, false, true, &budget)
        .unwrap();
    assert_eq!(v_norm.as_i64().unwrap(), &[10, 20]);
    assert_eq!(c_norm.dtype(), DType::F64);
    let probs = c_norm.as_f64().unwrap();
    assert!((probs[0] - 2.0 / 3.0).abs() < 1e-12);
    assert!((probs[1] - 1.0 / 3.0).abs() < 1e-12);

    // Normalized dropna = false divides by total length (4).
    let (_v_all, c_all) = col
        .value_counts_normalized_funded(false, true, false, true, &budget)
        .unwrap();
    let sum: f64 = c_all.as_f64().unwrap().iter().sum();
    assert!((sum - 1.0).abs() < 1e-12);

    // Empty column produces empty F64 without NaN.
    let empty = Column::i64(Vec::new());
    let (ve, ce) = empty
        .value_counts_normalized_funded(true, true, false, true, &budget)
        .unwrap();
    assert_eq!(ve.len(), 0);
    assert_eq!(ce.len(), 0);
    assert_eq!(ce.dtype(), DType::F64);
}

#[test]
fn isin_inputs_funded_handles_empty_single_and_multi_batches() {
    let budget = MemoryBudget::tracked();
    let col = Column::i64(vec![1, 2, 3, 4]);

    let empty = col.isin_inputs_funded(&[], &budget).unwrap();
    assert_eq!(empty.as_bool().unwrap(), &[false, false, false, false]);

    let vals_a = [MembershipValue::Scalar(Scalar::I64(2))];
    let vals_b = [MembershipValue::Scalar(Scalar::I64(4))];
    let one = col
        .isin_inputs_funded(&[MembershipInput::Values(&vals_a)], &budget)
        .unwrap();
    assert_eq!(one.as_bool().unwrap(), &[false, true, false, false]);

    let both = col
        .isin_inputs_funded(
            &[
                MembershipInput::Values(&vals_a),
                MembershipInput::Values(&vals_b),
            ],
            &budget,
        )
        .unwrap();
    assert_eq!(both.as_bool().unwrap(), &[false, true, false, true]);
}

// ── replacement_key / needs_replacement ──────────────────────────────────────

#[test]
fn replacement_key_and_needs_replacement_match_core_rules() {
    let fcol = nullable_f64([Some(3.0), Some(3.5), Some(f64::NAN), None]);
    assert_eq!(fcol.replacement_key(0), Some(CellKey::Int(3)));
    assert!(matches!(fcol.replacement_key(1), Some(CellKey::Float(_))));
    assert!(matches!(fcol.replacement_key(2), Some(CellKey::Float(_))));
    assert_eq!(fcol.replacement_key(3), None);

    let bcol = Column::bool(vec![true, false]);
    assert_eq!(bcol.replacement_key(0), Some(CellKey::Bool(true)));
    assert!(bcol.needs_replacement(true));
    assert!(bcol.needs_replacement(false));
    let all_true = Column::bool(vec![true, true]);
    assert!(!all_true.needs_replacement(true));
    assert!(all_true.needs_replacement(false));
}

// ── DataFrame unified preflight transforms ───────────────────────────────────

#[test]
fn dataframe_unary_map_float_cumulative_and_classify_funded() {
    let budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::f64(vec![-1.5, 4.0, f64::NAN]),
            Column::i64(vec![-2, 3, -5]),
        ],
        None,
    )
    .unwrap();

    // abs
    let abs_df = df.unary_funded(UnaryOp::Abs, &budget).unwrap();
    assert_eq!(abs_df.columns()[0].as_f64().unwrap()[0], 1.5);
    assert!(abs_df.columns()[0].as_f64().unwrap()[2].is_nan());
    assert_eq!(abs_df.columns()[1].as_i64().unwrap(), &[2, 3, 5]);

    // clip (with float bound promoting I64 -> F64)
    let clipped = df
        .unary_funded(
            UnaryOp::Clip {
                lower: Some(ClipBound::Float(-1.0)),
                upper: Some(ClipBound::Float(2.5)),
            },
            &budget,
        )
        .unwrap();
    assert_eq!(clipped.columns()[1].dtype(), DType::F64);
    assert_eq!(clipped.columns()[1].as_f64().unwrap(), &[-1.0, 2.5, -1.0]);

    // round leaves non-numeric untouched
    let mixed = DataFrame::new(
        vec!["x".into(), "s".into(), "flag".into()],
        vec![
            Column::f64(vec![1.26, 2.74]),
            Column::str(vec!["hi".into(), "ok".into()]),
            Column::bool(vec![true, false]),
        ],
        None,
    )
    .unwrap();
    let rounded = mixed
        .unary_funded(UnaryOp::Round { decimals: 1 }, &budget)
        .unwrap();
    assert_eq!(rounded.columns()[0].as_f64().unwrap(), &[1.3, 2.7]);
    assert_eq!(rounded.columns()[1].str_at(0), Some("hi"));
    assert_eq!(rounded.columns()[2].as_bool().unwrap(), &[true, false]);

    // map_float_funded
    let pos = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![Column::f64(vec![1.0, 4.0]), Column::i32(vec![9, 16])],
        None,
    )
    .unwrap();
    let roots = pos.map_float_funded(UnaryFloatOp::Sqrt, &budget).unwrap();
    assert_eq!(roots.columns()[0].as_f64().unwrap(), &[1.0, 2.0]);
    assert_eq!(roots.columns()[1].as_f64().unwrap(), &[3.0, 4.0]);

    // isnan / isfinite
    let nan_mask = df.isnan_funded(&budget).unwrap();
    assert_eq!(nan_mask.columns()[0].as_bool().unwrap(), &[false, false, true]);
    assert_eq!(nan_mask.columns()[1].as_bool().unwrap(), &[false, false, false]);
    let fin_mask = df.isfinite_funded(&budget).unwrap();
    assert_eq!(fin_mask.columns()[0].as_bool().unwrap(), &[true, true, false]);

    // shift with Utf8 + rank + NaMask + FillDir
    let shifted = mixed.unary_funded(UnaryOp::Shift { n: 1 }, &budget).unwrap();
    assert!(!shifted.columns()[1].is_valid(0));
    assert_eq!(shifted.columns()[1].str_at(1), Some("hi"));
    let filled_dir = shifted.fill_dir_funded(false, &budget).unwrap();
    assert!(filled_dir.columns()[1].is_valid(0));
    assert_eq!(filled_dir.columns()[1].str_at(0), Some("hi"));

    let ranked = pos
        .unary_funded(
            UnaryOp::Rank {
                method: RankMethod::Average,
                ascending: true,
                pct: false,
            },
            &budget,
        )
        .unwrap();
    assert_eq!(ranked.columns()[0].as_f64().unwrap(), &[1.0, 2.0]);

    // cumulatively_reduce_funded (Bool -> I64 for Sum; Utf8 for Min)
    let cum_df = DataFrame::new(
        vec!["b".into(), "i".into()],
        vec![Column::bool(vec![true, false, true]), Column::i64(vec![1, 2, 3])],
        None,
    )
    .unwrap();
    let csum = cum_df
        .cumulatively_reduce_funded(Reduction::Sum, ReductionOptions::default(), &budget)
        .unwrap();
    assert_eq!(csum.columns()[0].dtype(), DType::I64);
    assert_eq!(csum.columns()[0].as_i64().unwrap(), &[1, 1, 2]);
    assert_eq!(csum.columns()[1].as_i64().unwrap(), &[1, 3, 6]);

    let str_df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec!["c".into(), "a".into(), "b".into()])],
        None,
    )
    .unwrap();
    let cmin = str_df
        .cumulatively_reduce_funded(Reduction::Min, ReductionOptions::default(), &budget)
        .unwrap();
    assert_eq!(cmin.columns()[0].str_at(0), Some("c"));
    assert_eq!(cmin.columns()[0].str_at(1), Some("a"));
    assert_eq!(cmin.columns()[0].str_at(2), Some("a"));
}

#[test]
fn dataframe_fillna_fill_nan_where_mask_and_replace_cells_funded() {
    let budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["a".into(), "s".into()],
        vec![
            nullable_f64([Some(1.0), None, Some(f64::NAN)]),
            Column::str_with(
                vec!["x".into(), String::new(), "z".into()],
                Validity::from_valid_iter(3, [true, false, true]).unwrap(),
            )
            .unwrap(),
        ],
        None,
    )
    .unwrap();

    // fillna
    let f_cell = Column::f64(vec![9.0]);
    let filled = df
        .fillna_funded(
            None,
            |dtype| match dtype {
                DType::F64 => Replacement::Cell(&f_cell),
                DType::Utf8 => Replacement::Text("miss"),
                _ => Replacement::Missing,
            },
            &budget,
        )
        .unwrap();
    assert_eq!(filled.columns()[0].as_f64().unwrap()[1], 9.0);
    assert!(filled.columns()[0].as_f64().unwrap()[2].is_nan());
    assert_eq!(filled.columns()[1].str_at(1), Some("miss"));

    // fill_nan
    let zero_cell = Column::f64(vec![0.0]);
    let no_nan = df
        .fill_nan_funded(|_| Replacement::Cell(&zero_cell), &budget)
        .unwrap();
    assert_eq!(no_nan.columns()[0].as_f64().unwrap()[0], 1.0);
    assert!(!no_nan.columns()[0].is_valid(1));
    assert_eq!(no_nan.columns()[0].as_f64().unwrap()[2], 0.0);

    // where_needed_dtypes + where_mask_funded
    let cond = DataFrame::new(
        vec!["a".into(), "s".into()],
        vec![
            Column::bool(vec![true, false, true]),
            Column::bool(vec![true, true, true]),
        ],
        None,
    )
    .unwrap();
    let (needed, nlen) = df.where_needed_dtypes(&cond, true).unwrap();
    assert_eq!(&needed[..nlen], &[DType::F64]);
    let masked = df
        .where_mask_funded(&cond, true, |_| Replacement::Cell(&f_cell), &budget)
        .unwrap();
    assert_eq!(masked.columns()[0].as_f64().unwrap()[1], 9.0);
    assert_eq!(masked.columns()[1].str_at(0), Some("x"));

    // replacement_matched_dtypes + replace_cells_funded
    let old_int = Column::i64(vec![1]);
    let old_str = Column::str(vec!["x".into()]);
    let olds = vec![Some(old_int), Some(old_str)];
    let (matched, mlen) = df.replacement_matched_dtypes(&olds).unwrap();
    assert_eq!(&matched[..mlen], &[DType::F64, DType::Utf8]);
    let mut written: [Option<Column>; DType::ALL.len()] = std::array::from_fn(|_| None);
    written[DType::F64 as usize] = Some(Column::f64(vec![42.0]));
    written[DType::Utf8 as usize] = Some(Column::str(vec!["ok".into()]));
    let replaced = df.replace_cells_funded(&olds, &written, &budget).unwrap();
    assert_eq!(replaced.columns()[0].as_f64().unwrap()[0], 42.0);
    assert_eq!(replaced.columns()[1].str_at(0), Some("ok"));
}

#[test]
fn preflight_cast_columns_and_frame_transforms_refuse_upfront_without_leaking() {
    // Multi-column upfront floor refusal on unary_funded.
    let df = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![
            Column::f64(vec![1.0; 16]),
            Column::f64(vec![2.0; 16]),
            Column::f64(vec![3.0; 16]),
            Column::f64(vec![4.0; 16]),
        ],
        None,
    )
    .unwrap();
    // 4 columns * 16 * 8 = 512 bytes needed; cap at 256 refuses upfront.
    let tight = MemoryBudget::with_cap_and_quantum(256, 1);
    assert!(matches!(
        df.unary_funded(UnaryOp::Abs, &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(matches!(
        df.map_float_funded(UnaryFloatOp::Exp, &tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);

    // preflight_cast_columns_funded refuses subsecond Datetime -> Utf8 upfront and zero-copy skips Datetime -> I64.
    let subsecond_ns = 1_704_067_200_123_456_789i64;
    let dt_df = DataFrame::new(
        vec!["ts".into()],
        vec![Column::datetime(vec![subsecond_ns; 64]).unwrap()],
        None,
    )
    .unwrap();
    // Zero-copy Datetime -> I64 passes even under tiny cap.
    let zero_cap = MemoryBudget::with_cap_and_quantum(1, 1);
    dt_df
        .preflight_cast_columns_funded(
            std::iter::once((0, CastTarget::DType(DType::I64))),
            "cast frame bytes",
            &zero_cap,
        )
        .unwrap();
    assert_eq!(zero_cap.report().reserved_bytes, 0);

    // Datetime -> Utf8 needs (64 + 1) * 8 + 64 * 29 = 520 + 1856 = 2376 bytes; cap at 1000 refuses.
    let dt_cap = MemoryBudget::with_cap_and_quantum(1000, 1);
    assert!(matches!(
        dt_df.preflight_cast_columns_funded(
            std::iter::once((0, CastTarget::DType(DType::Utf8))),
            "cast frame bytes",
            &dt_cap,
        ),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(dt_cap.report().reserved_bytes, 0);
}
