use volas_core::index::SharedIndex;
use super::*;
use pyo3::exceptions::PyMemoryError;
use pyo3::Python;

#[test]
fn render_frame_rejects_tight_budget_without_leaking_reservation() {
    crate::entry_budget::initialize();
    let df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.25, 2.5])],
        None,
    )
    .unwrap();
    let opts = DisplayOpts {
        header: true,
        index: true,
        na_rep: NA_REPR,
        float_format: None,
        dimensions: Dimensions::Never,
        truncate: None,
    };
    let budget = MemoryBudget::with_cap(16);
    let err = render_frame_in(&df, &[0], &opts, &budget)
        .expect_err("tight budget must refuse frame rendering");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().refusal_count, 1);
    Python::attach(|py| {
        assert!(
            err.is_instance_of::<PyMemoryError>(py),
            "expected MemoryError, got {err}"
        );
    });
}

#[test]
fn render_series_and_truncated_frame_release_all_reservations() {
    let df = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![
            Column::i64(vec![10, 20, 30, 40]),
            Column::i64(vec![1, 2, 3, 4]),
        ],
        None,
    )
    .unwrap();
    let opts = DisplayOpts {
        header: true,
        index: true,
        na_rep: NA_REPR,
        float_format: None,
        dimensions: Dimensions::OnTruncate,
        truncate: row_truncation(df.height(), Some(2), None),
    };
    let budget = MemoryBudget::tracked();
    let rendered_frame = render_frame_in(&df, &[0], &opts, &budget).unwrap();
    assert_eq!(
        rendered_frame,
        "     x\n0   10\n..  ..\n3   40\n\n[4 rows x 1 columns]"
    );
    assert_eq!(budget.report().reserved_bytes, 0);

    let series = Series::from_column(Some("x".into()), Column::i64(vec![10, 20, 30, 40])).unwrap();
    let rendered_series =
        render_series_in(&series, NA_REPR, None, Some((1, 1)), true, &budget).unwrap();
    assert_eq!(
        rendered_series,
        "0    10\n     ..\n3    40\nName: x, Length: 4, dtype: int64"
    );
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn render_frame_and_series_admit_exact_rendered_bytes_including_index() {
    crate::entry_budget::initialize();
    let idx = Index::new(
        None,
        IndexKind::Str(vec!["long_index_label_0".into(), "long_index_label_1".into()].into()),
    )
    .unwrap();
    let df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.25, 2.5])],
        Some(idx.clone()),
    )
    .unwrap();
    let opts = DisplayOpts {
        header: true,
        index: true,
        na_rep: NA_REPR,
        float_format: None,
        dimensions: Dimensions::Never,
        truncate: None,
    };
    let tracked = MemoryBudget::tracked_with_quantum(1);
    let rendered = render_frame_in(&df, &[0], &opts, &tracked).unwrap();
    let expected = "                       x\nlong_index_label_0  1.25\nlong_index_label_1  2.50";
    assert_eq!(rendered, expected);
    assert_eq!(tracked.report().reserved_bytes, 0);
    let exact = tracked.report().peak_reserved_bytes;
    assert!(render_frame_in(&df, &[0], &opts, &MemoryBudget::with_cap_and_quantum(exact, 1)).is_ok());
    let tight = MemoryBudget::with_cap_and_quantum(exact - 1, 1);
    let err = render_frame_in(&df, &[0], &opts, &tight)
        .expect_err("budget below exact rendered bytes must fail before materialising");
    assert_eq!(tight.report().reserved_bytes, 0);
    Python::attach(|py| {
        assert!(err.is_instance_of::<PyMemoryError>(py), "expected MemoryError, got {err}");
    });

    let series = Series::new(Some("x".into()), Column::f64(vec![1.25, 2.5]), SharedIndex::try_new(idx).unwrap()).unwrap();
    let s_tracked = MemoryBudget::tracked_with_quantum(1);
    let s_rendered = render_series_in(&series, NA_REPR, None, None, true, &s_tracked).unwrap();
    assert_eq!(s_tracked.report().reserved_bytes, 0);
    let s_exact = s_tracked.report().peak_reserved_bytes;
    assert_eq!(s_exact, s_rendered.len() as u64);
    assert!(render_series_in(&series, NA_REPR, None, None, true, &MemoryBudget::with_cap_and_quantum(s_exact, 1)).is_ok());
    let s_tight = MemoryBudget::with_cap_and_quantum(s_exact - 1, 1);
    let s_err = render_series_in(&series, NA_REPR, None, None, true, &s_tight)
        .expect_err("series budget below exact rendered bytes must fail");
    assert_eq!(s_tight.report().reserved_bytes, 0);
    Python::attach(|py| {
        assert!(s_err.is_instance_of::<PyMemoryError>(py), "expected MemoryError, got {s_err}");
    });
}

#[test]
fn datetime_index_uses_consistent_fractional_precision_per_column() {
    let base = 1_577_836_800_000_000_000i64; // 2020-01-01 00:00:00
    let half = base + 500_000_000; // 2020-01-01 00:00:00.500
    let naive_idx = Index::new(None, IndexKind::Datetime(vec![base, half].into(), Tz::Naive)).unwrap();
    let df_naive = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], Some(naive_idx)).unwrap();
    let opts = DisplayOpts {
        header: true,
        index: true,
        na_rep: NA_REPR,
        float_format: None,
        dimensions: Dimensions::Never,
        truncate: None,
    };
    let out = render_frame_in(&df_naive, &[0], &opts, &MemoryBudget::tracked()).unwrap();
    assert!(out.contains("2020-01-01 00:00:00.000"), "{out}");
    assert!(out.contains("2020-01-01 00:00:00.500"), "{out}");

    let aware_idx = Index::new(None, IndexKind::Datetime(vec![base, half].into(), Tz::Offset(8 * 3600))).unwrap();
    let df_aware = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], Some(aware_idx)).unwrap();
    let out_aware = render_frame_in(&df_aware, &[0], &opts, &MemoryBudget::tracked()).unwrap();
    assert!(out_aware.contains("2020-01-01 08:00:00.000+08:00"), "{out_aware}");
    assert!(out_aware.contains("2020-01-01 08:00:00.500+08:00"), "{out_aware}");
}

#[test]
fn tiny_nonzero_and_huge_floats_use_scientific_notation() {
    let df_tiny = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1e-8, -1e-8, 0.0])], None).unwrap();
    let opts = DisplayOpts {
        header: true,
        index: true,
        na_rep: NA_REPR,
        float_format: None,
        dimensions: Dimensions::Never,
        truncate: None,
    };
    let out_tiny = render_frame_in(&df_tiny, &[0], &opts, &MemoryBudget::tracked()).unwrap();
    assert!(out_tiny.contains("1.000000e-08"), "{out_tiny}");
    assert!(out_tiny.contains("-1.000000e-08"), "{out_tiny}");
    assert!(!out_tiny.contains(" 0.0\n"), "{out_tiny}");

    let df_huge = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1e300])], None).unwrap();
    let out_huge = render_frame_in(&df_huge, &[0], &opts, &MemoryBudget::tracked()).unwrap();
    assert!(out_huge.contains("1.000000e+300"), "{out_huge}");
    assert!(out_huge.len() < 100, "huge float must not expand to 300+ chars: {out_huge}");
}
