use volas_core::index::SharedIndex;
use super::*;
use pyo3::exceptions::PyMemoryError;
use pyo3::Python;

fn reserve_text_in(out: &mut String, bytes: usize, role: &'static str, budget: &MemoryBudget) -> PyResult<()> {
    let capacity = out.capacity();
    if bytes <= capacity - out.len() {
        return Ok(());
    }
    let old_cap = capacity as u128;
    let needed = (out.len() as u128).saturating_add(bytes as u128);
    let report = budget.ledger().report();
    let remaining = report
        .limit_bytes
        .saturating_sub(report.committed_bytes)
        .min(isize::MAX as u128);
    let max_grown = remaining.saturating_sub(old_cap);
    let grown = old_cap.saturating_mul(2).min(max_grown).max(needed);
    let peak = old_cap.saturating_add(grown);
    let _guard = crate::frame_budget::reserve_shared(budget, bytes, peak, role)?;
    let additional = grown
        .saturating_sub(out.len() as u128)
        .min(usize::MAX as u128) as usize;
    crate::errors::reserve_exact_string(out, additional, role)
}

#[test]
fn reserve_text_rejects_reallocation_peak_over_budget() {
    let handle = volas_core::BudgetLedgerHandle::with_cap(100);
    let budget = handle.open_budget();
    let mut out = String::new();
    out.try_reserve_exact(60).unwrap();
    out.push_str(&"a".repeat(60));
    let err = reserve_text_in(&mut out, 1, "index text bytes", &budget)
        .expect_err("expected reallocation peak to exceed budget");
    assert_eq!(handle.committed(), 0);
    assert_eq!(handle.report().refusal_count, 1);
    crate::entry_budget::initialize();
    Python::attach(|py| {
        assert!(
            err.is_instance_of::<PyMemoryError>(py),
            "expected MemoryError, got {err}"
        );
    });
}

#[test]
fn reserve_text_clamps_doubling_growth_to_transient_peak_budget() {
    let handle = volas_core::BudgetLedgerHandle::with_cap(160);
    let budget = handle.open_budget();
    let mut out = String::new();
    out.try_reserve_exact(64).unwrap();
    out.push_str(&"a".repeat(64));
    reserve_text_in(&mut out, 16, "index text bytes", &budget)
        .expect("clamped growth should fit within transient peak budget");
    assert_eq!(handle.committed(), 0);
    assert_eq!(handle.report().peak_committed_bytes, 160);
    assert!(out.capacity() >= 80);
    assert!(out.capacity() <= 96, "capacity {} exceeded clamped peak budget", out.capacity());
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
    let rendered = render_frame_in(&df, &[0], &opts, &MemoryBudget::tracked()).unwrap();
    let expected = "                       x\nlong_index_label_0  1.25\nlong_index_label_1  2.50";
    assert_eq!(rendered, expected);
    let exact = (expected.len() + 64 + size_of::<(ColFmt, usize, usize)>()) as u64;
    assert!(render_frame_in(&df, &[0], &opts, &MemoryBudget::with_cap(exact)).is_ok());
    let err = render_frame_in(&df, &[0], &opts, &MemoryBudget::with_cap(exact - 1))
        .expect_err("budget below exact rendered bytes must fail before materialising");
    Python::attach(|py| {
        assert!(err.is_instance_of::<PyMemoryError>(py), "expected MemoryError, got {err}");
    });

    let series = Series::new(Some("x".into()), Column::f64(vec![1.25, 2.5]), SharedIndex::try_new(idx).unwrap()).unwrap();
    let s_rendered = render_series_in(&series, NA_REPR, None, None, true, &MemoryBudget::tracked()).unwrap();
    let s_exact = s_rendered.len() as u64;
    assert!(render_series_in(&series, NA_REPR, None, None, true, &MemoryBudget::with_cap(s_exact)).is_ok());
    let s_err = render_series_in(&series, NA_REPR, None, None, true, &MemoryBudget::with_cap(s_exact - 1))
        .expect_err("series budget below exact rendered bytes must fail");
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
