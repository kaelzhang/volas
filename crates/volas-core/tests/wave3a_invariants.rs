//! Wave 3A reproducing regression invariants for AR-05, AR-06, AR-07, and AR-08.

use volas_core::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, LeaseBag, MemoryBudget,
};
use volas_core::index::SharedIndex;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, assert_ar7_reclaimed, measure, measure_layout, measure_peak,
    refuse_nth_allocation, CountingAllocator,
};
use volas_core::{
    Buffer, CastTarget, ClipBound, Column, DType, DataFrame, Index, IndexKind,
    MemoryRefusalOrigin, Series, Tz, UnaryOp, Validity, VolasError,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn funded_f64_col(vals: &[f64], valid: Option<&[bool]>, budget: &MemoryBudget) -> Column {
    let mut res = budget.try_reserve(0, "f64 col").unwrap();
    let mut v = try_alloc_exact_vec::<f64>(vals.len(), &mut res, "f64 col").unwrap();
    v.extend_from_slice(vals);
    let bytes = (v.capacity() * std::mem::size_of::<f64>()) as u64;
    let carved = res.carve_retained(bytes, "f64 col").unwrap();
    let buf = Buffer::try_from_vec_with_reservation(v, carved).unwrap();
    let validity = match valid {
        Some(flags) => Validity::try_from_flags_funded(flags.iter().copied(), &mut res).unwrap(),
        None => Validity::dense(),
    };
    Column::from_f64_buffer(buf, validity).unwrap()
}

fn funded_i64_col(vals: &[i64], valid: Option<&[bool]>, budget: &MemoryBudget) -> Column {
    let mut res = budget.try_reserve(0, "i64 col").unwrap();
    let mut v = try_alloc_exact_vec::<i64>(vals.len(), &mut res, "i64 col").unwrap();
    v.extend_from_slice(vals);
    let bytes = (v.capacity() * std::mem::size_of::<i64>()) as u64;
    let carved = res.carve_retained(bytes, "i64 col").unwrap();
    let buf = Buffer::try_from_vec_with_reservation(v, carved).unwrap();
    let validity = match valid {
        Some(flags) => Validity::try_from_flags_funded(flags.iter().copied(), &mut res).unwrap(),
        None => Validity::dense(),
    };
    Column::from_i64_buffer(buf, validity).unwrap()
}

fn funded_bool_col(vals: &[bool], valid: Option<&[bool]>, budget: &MemoryBudget) -> Column {
    let mut res = budget.try_reserve(0, "bool col").unwrap();
    let mut v = try_alloc_exact_vec::<bool>(vals.len(), &mut res, "bool col").unwrap();
    v.extend_from_slice(vals);
    let bytes = v.capacity() as u64;
    let carved = res.carve_retained(bytes, "bool col").unwrap();
    let buf = Buffer::try_from_vec_with_reservation(v, carved).unwrap();
    let validity = match valid {
        Some(flags) => Validity::try_from_flags_funded(flags.iter().copied(), &mut res).unwrap(),
        None => Validity::dense(),
    };
    Column::from_bool_buffer(buf, validity).unwrap()
}

fn funded_dt_col(vals: &[i64], valid: Option<&[bool]>, budget: &MemoryBudget) -> Column {
    let mut res = budget.try_reserve(0, "dt col").unwrap();
    let mut v = try_alloc_exact_vec::<i64>(vals.len(), &mut res, "dt col").unwrap();
    v.extend_from_slice(vals);
    let bytes = (v.capacity() * std::mem::size_of::<i64>()) as u64;
    let carved = res.carve_retained(bytes, "dt col").unwrap();
    let buf = Buffer::try_from_vec_with_reservation(v, carved).unwrap();
    let validity = match valid {
        Some(flags) => Validity::try_from_flags_funded(flags.iter().copied(), &mut res).unwrap(),
        None => Validity::dense(),
    };
    Column::from_datetime_buffer(buf, validity).unwrap()
}

#[test]
fn ar05_set_column_funded_immediately_refunds_replaced_column_serving_lease() {
    let budget_a = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let budget_b = ar7_capped_budget_with_quantum(64 * 1024, 64);

    let x_old = funded_f64_col(&[1.0; 256], None, &budget_a); // 2048 B
    let y_col = funded_i64_col(&[7; 256], None, &budget_a); // 2048 B
    let mut df = DataFrame::try_new_funded(
        vec!["x".into(), "y".into()],
        vec![x_old, y_col],
        None,
        None,
        &budget_a,
    )
    .unwrap();

    df.admit_on(&budget_b, "frame_b").unwrap();
    assert!(
        df.leases().len() <= 2,
        "DataFrame.leases must hold ONLY frame-own leases, got {}",
        df.leases().len()
    );
    let reserved_b_before = budget_b.report().reserved_bytes;
    assert!(reserved_b_before >= 4096);

    // Create replacement column directly on budget_b (+2048 B origin hold on B).
    let x_new = funded_f64_col(&[2.0; 256], None, &budget_b);
    assert_eq!(budget_b.report().reserved_bytes, reserved_b_before + 2048);

    // Replacing "x" drops x_old and must immediately refund x_old's 2048 B serving lease on B.
    df.set_column_funded("x", x_new, &budget_b).unwrap();
    assert_eq!(
        budget_b.report().reserved_bytes,
        reserved_b_before,
        "old column serving lease on ledger B must refund immediately upon replacement"
    );

    df.replace_leases_for_ledger(budget_b.ledger_id(), LeaseBag::empty())
        .unwrap();
    assert!(df.leases().is_empty());
    assert_eq!(budget_b.report().reserved_bytes, 2048);

    drop(df);
    assert_ar7_reclaimed(&budget_b, 4096);
    assert_ar7_reclaimed(&budget_a, 4096);
}

#[test]
fn ar06_cross_ledger_admit_on_enforced_across_column_fast_and_validity_paths() {
    let origin = ar7_capped_budget_with_quantum(256 * 1024, 64);
    let n = 128;
    let flags: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();

    let bool_col = funded_bool_col(&vec![true; n], Some(&flags), &origin);
    let f64_null = funded_f64_col(&vec![-1.5; n], Some(&flags), &origin);
    let f64_dense = funded_f64_col(&vec![2.5; n], None, &origin);
    let i64_null = funded_i64_col(&vec![-42; n], Some(&flags), &origin);
    let dt_null = funded_dt_col(&vec![1_000_000_000; n], Some(&flags), &origin);

    let check = |label: &str, f: &dyn Fn(&MemoryBudget) -> volas_core::Result<Column>| {
        let serving = ar7_capped_budget_with_quantum(64 * 1024, 1);
        let out = f(&serving).unwrap_or_else(|e| panic!("{label} failed: {e}"));
        assert!(out.is_admitted_on(&serving), "{label}: result must be admitted on serving");
        assert!(
            serving.report().reserved_bytes > 0,
            "{label}: cross-ledger op must debit serving ledger"
        );
        let peak = serving.report().peak_reserved_bytes;
        drop(out);
        assert_ar7_reclaimed(&serving, peak);

        // Zero-byte cap on serving must fail closed without leaking bytes.
        let zero = ar7_capped_budget_with_quantum(0, 1);
        assert!(
            matches!(f(&zero), Err(VolasError::Memory(_))),
            "{label}: 0-byte serving cap must refuse cross-ledger admission"
        );
        assert_eq!(zero.report().reserved_bytes, 0);
    };

    check("abs_bool_fast", &|b| bool_col.unary_funded(UnaryOp::Abs, b));
    check("abs_f64_null", &|b| f64_null.unary_funded(UnaryOp::Abs, b));
    check("neg_i64_null", &|b| i64_null.unary_funded(UnaryOp::Neg, b));
    check("not_bool_null", &|b| bool_col.unary_funded(UnaryOp::Not, b));
    check("round_bool_fast", &|b| bool_col.unary_funded(UnaryOp::Round { decimals: 1 }, b));
    check("round_f64_null", &|b| f64_null.unary_funded(UnaryOp::Round { decimals: 1 }, b));
    check("fill_dir_dense_fast", &|b| f64_dense.unary_funded(UnaryOp::FillDir { forward: true }, b));
    check("na_mask_present", &|b| f64_dense.unary_funded(UnaryOp::NaMask { present: true }, b));
    check("clip_f64_null", &|b| {
        f64_null.clip_funded(Some(ClipBound::Float(-1.0)), Some(ClipBound::Float(1.0)), b)
    });
    check("clip_i64_null", &|b| {
        i64_null.clip_funded(Some(ClipBound::Integer(-10)), Some(ClipBound::Integer(10)), b)
    });
    check("astype_same_dtype", &|b| i64_null.astype_funded(CastTarget::DType(DType::I64), b));
    check("astype_dt_to_i64", &|b| dt_null.astype_funded(CastTarget::DType(DType::I64), b));
    check("astype_res_dt_to_i64", &|b| {
        let mut res = b.try_reserve(0, "cast").unwrap();
        dt_null.astype_on_reservation(CastTarget::DType(DType::I64), &mut res)
    });
    check("convert_lossless_same", &|b| i64_null.convert_lossless_funded(DType::I64, b));

    // Values-only cap (1024 B) fits newly allocated f64/i64 data but NOT the cloned 16 B validity lease.
    let vals_only = ar7_capped_budget_with_quantum(1024, 1);
    assert!(matches!(f64_null.unary_funded(UnaryOp::Abs, &vals_only), Err(VolasError::Memory(_))));
    assert_eq!(vals_only.report().reserved_bytes, 0);
    assert!(matches!(i64_null.unary_funded(UnaryOp::Neg, &vals_only), Err(VolasError::Memory(_))));
    assert_eq!(vals_only.report().reserved_bytes, 0);
    assert!(matches!(
        f64_null.clip_funded(Some(ClipBound::Float(-1.0)), Some(ClipBound::Float(1.0)), &vals_only),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(vals_only.report().reserved_bytes, 0);

    drop((bool_col, f64_null, f64_dense, i64_null, dt_null));
    assert_ar7_reclaimed(&origin, 1024);
}

#[test]
fn ar07_zero_alloc_unstable_sort_preserves_deterministic_tie_order() {
    let budget = ar7_capped_budget_with_quantum(256 * 1024, 1);

    // 1. Index::argsort_funded allocates ONLY the exact output Vec (0 sort scratch).
    let n = 128usize;
    let labels: Vec<i64> = (0..n as i64).map(|i| (i * 37) % n as i64).collect();
    let idx = Index::new(None, IndexKind::Int64(labels.clone().into())).unwrap();
    let mut res = budget.try_reserve(0, "argsort").unwrap();
    let (order, calls, bytes) = measure(|| idx.argsort_funded(true, &mut res).unwrap());
    assert_eq!(calls, 1, "argsort_funded must do 0 scratch allocations");
    assert_eq!(bytes, n * std::mem::size_of::<usize>());
    let sorted: Vec<i64> = order.iter().map(|&i| labels[i]).collect();
    assert_eq!(sorted, (0..n as i64).collect::<Vec<_>>());
    drop(order);
    drop(res);

    let str_labels: Vec<String> = (0..n).map(|i| format!("k{:03}", (i * 53) % n)).collect();
    let str_idx = Index::new(None, IndexKind::Str(str_labels.clone().into())).unwrap();
    let mut res_s = budget.try_reserve(0, "argsort str").unwrap();
    let (order_s, calls_s, bytes_s) = measure(|| str_idx.argsort_funded(false, &mut res_s).unwrap());
    assert_eq!(calls_s, 1, "str argsort_funded must do 0 scratch allocations");
    assert_eq!(bytes_s, n * std::mem::size_of::<usize>());
    let mut expected_s = str_labels.clone();
    expected_s.sort_by(|a, b| b.cmp(a));
    let got_s: Vec<String> = order_s.iter().map(|&i| str_labels[i].clone()).collect();
    assert_eq!(got_s, expected_s);
    drop(order_s);
    drop(res_s);

    // 2. Tied value_counts_funded preserves first-appearance tie order with 0 merge-sort scratch.
    budget.reset_peak();
    let mut tied = Vec::with_capacity(n * 2);
    for _ in 0..2 {
        for i in 0..n as i64 {
            tied.push((n as i64 - 1 - i) * 10);
        }
    }
    let col = Column::i64(tied);
    let rec_size = n * std::mem::size_of::<(usize, usize, bool)>();
    let rec_align = std::mem::align_of::<(usize, usize, bool)>();
    let (((vals, counts), live_peak), layout_calls, _) = measure_layout(rec_size, rec_align, || {
        measure_peak(|| col.value_counts_funded(true, true, false, &budget).unwrap())
    });
    assert_eq!(layout_calls, 1, "sort_unstable_by must not allocate merge-sort scratch");
    assert!(
        live_peak as u64 <= budget.report().peak_reserved_bytes + 512,
        "live peak ({live_peak}) exceeded budgeted peak ({})",
        budget.report().peak_reserved_bytes
    );
    let expected_first_appearance: Vec<i64> = (0..n as i64).map(|i| (n as i64 - 1 - i) * 10).collect();
    assert_eq!(vals.as_i64().unwrap(), expected_first_appearance.as_slice());
    assert!(counts.as_i64().unwrap().iter().all(|&c| c == 2));
    drop((vals, counts));

    // 3. Tied mode_funded preserves deterministic ascending order with 0 merge-sort scratch.
    let (modes, mode_layout_calls, _) =
        measure_layout(rec_size, rec_align, || col.mode_funded(true, &budget).unwrap());
    assert_eq!(mode_layout_calls, 1, "mode_funded sort_unstable_by must not allocate scratch");
    let expected_modes: Vec<i64> = (0..n as i64).map(|i| i * 10).collect();
    assert_eq!(modes.as_i64().unwrap(), expected_modes.as_slice());
    drop(modes);
    assert_ar7_reclaimed(&budget, 1024);
}

#[test]
fn ar08_try_new_funded_oom_sweep_drops_before_refund_and_leaks_zero_bytes() {
    // Initialize foldhash's one-time process-global ASLR seed outside the OOM
    // sweep so test scheduling order cannot make `ord = 1` refuse `Box::new(0u8)`.
    let _ = volas_core::SeededHashBuilder::default();
    let mut fired_count = 0usize;
    for ord in 1..=25 {
        let budget = ar7_capped_budget_with_quantum(1024 * 1024, 64);
        let names = vec![
            "alpha".to_string(),
            "beta".to_string(),
            "gamma".to_string(),
            "delta".to_string(),
        ];
        let cols = vec![
            Column::i64(vec![1, 2, 3, 4]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
            Column::bool(vec![true, false, true, false]),
            Column::str(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
        ];
        let (res, fired) = refuse_nth_allocation(ord, || {
            DataFrame::try_new_funded(names, cols, None, None, &budget)
        });
        if fired {
            fired_count += 1;
            assert!(
                matches!(
                    res,
                    Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator
                ),
                "ord={ord}: expected allocator memory error, got {res:?}"
            );
            assert_eq!(
                budget.report().reserved_bytes,
                0,
                "ord={ord}: try_new_funded OOM leaked reserved bytes"
            );
        } else {
            let df = res.unwrap_or_else(|e| panic!("ord={ord}: unexpected failure: {e}"));
            drop(df);
            assert_eq!(budget.report().reserved_bytes, 0);
        }
    }
    assert!(fired_count >= 5, "expected at least 5 OOM points hit, saw {fired_count}");
}

fn assert_tz_named_admitted<T>(
    label: &str,
    rules_bytes: u64,
    op: impl Fn(&MemoryBudget) -> volas_core::Result<T>,
) {
    let tight = ar7_capped_budget_with_quantum(1024, 1);
    assert!(
        matches!(op(&tight), Err(VolasError::Memory(_))),
        "{label}: must refuse under 1024 B cap"
    );
    assert_eq!(tight.report().reserved_bytes, 0, "{label}: refusal must reclaim to 0");

    let ok = ar7_capped_budget_with_quantum(rules_bytes + 64 * 1024, 1);
    let out = op(&ok).unwrap_or_else(|e| panic!("{label}: failed under adequate budget: {e}"));
    assert!(
        ok.report().reserved_bytes >= rules_bytes,
        "{label}: must charge at least rules.storage_bytes() ({rules_bytes}), got {}",
        ok.report().reserved_bytes
    );
    drop(out);
    assert_ar7_reclaimed(&ok, rules_bytes);
}

#[test]
fn r2_03_tz_named_admission_across_index_and_series_funded_entry_points() {
    let ny = Tz::parse("America/New_York").unwrap();
    let empty_ny = Index::new(None, IndexKind::Datetime(Vec::new().into(), ny.clone())).unwrap();
    let mut owners = Vec::new();
    empty_ny.collect_owners(&mut owners).unwrap();
    let rules_bytes: u64 = owners
        .iter()
        .filter(|d| !d.excluded)
        .map(|d| d.chargeable_bytes)
        .sum();
    assert!(
        rules_bytes > 1024,
        "America/New_York ZoneRules ({rules_bytes} B) must exceed 1024 B cap"
    );

    let ts = volas_core::datetime::parse_ns("2024-01-02 09:30:00").unwrap();
    let ts2 = ts + 3_600_000_000_000;
    let naive_idx = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Naive)).unwrap();
    let ny_idx = Index::new(None, IndexKind::Datetime(vec![ts, ts2].into(), ny.clone())).unwrap();
    let dt_col = Column::datetime(vec![ts]).unwrap();
    let naive_series = Series::new(
        Some("v".into()),
        Column::f64(vec![1.0]),
        SharedIndex::try_new(naive_idx.clone()).unwrap(),
    )
    .unwrap();
    let ny_series_with_na = Series::new(
        Some("v".into()),
        Column::f64_with(
            vec![1.0, 2.0],
            Validity::from_valid_iter(2, [true, false]).unwrap(),
        )
        .unwrap(),
        SharedIndex::try_new(ny_idx.clone()).unwrap(),
    )
    .unwrap();
    let ny_series_dense = Series::new(
        Some("v".into()),
        Column::f64(vec![1.0, 2.0]),
        SharedIndex::try_new(ny_idx.clone()).unwrap(),
    )
    .unwrap();

    assert_tz_named_admitted("Index::tz_localize_funded", rules_bytes, |b| {
        naive_idx.tz_localize_funded(Some(ny.clone()), b)
    });
    assert_tz_named_admitted("Index::from_column_tz_funded", rules_bytes, |b| {
        Index::from_column_tz_funded(&dt_col, ny.clone(), b)
    });
    assert_tz_named_admitted("Index::slice_funded", rules_bytes, |b| {
        ny_idx.slice_funded(0, 1, b)
    });
    assert_tz_named_admitted("Index::take_funded", rules_bytes, |b| {
        ny_idx.take_funded(&[0], b)
    });
    assert_tz_named_admitted("Series::drop_missing_funded(drop)", rules_bytes, |b| {
        ny_series_with_na.drop_missing_funded(b)
    });
    assert_tz_named_admitted("Series::drop_missing_funded(dense)", rules_bytes, |b| {
        ny_series_dense.drop_missing_funded(b)
    });
    assert_tz_named_admitted("Series::tz_localize_funded", rules_bytes, |b| {
        naive_series.tz_localize_funded(Some(ny.clone()), b)
    });

    // Already-admitted named TZ index must deduplicate ZoneRules on the same ledger.
    let shared_budget = ar7_capped_budget_with_quantum(rules_bytes + 64 * 1024, 1);
    let mut admitted_idx = ny_idx.clone();
    admitted_idx.admit_on(&shared_budget, "pre-admit").unwrap();
    let before = shared_budget.report().reserved_bytes;
    let sliced = admitted_idx.slice_funded(0, 1, &shared_budget).unwrap();
    let taken = admitted_idx.take_funded(&[0], &shared_budget).unwrap();
    let delta = shared_budget.report().reserved_bytes - before;
    assert!(
        delta < rules_bytes,
        "slice/take on same ledger must deduplicate ZoneRules lease (delta={delta}, rules={rules_bytes})"
    );
    drop((sliced, taken, admitted_idx));
    assert_ar7_reclaimed(&shared_budget, rules_bytes);
}

#[test]
fn r2_04_dataframe_funded_constructors_drop_columns_before_hold_refund() {
    let budget = ar7_capped_budget_with_quantum(256 * 1024, 1);

    // 1. try_from_funded_parts early error (mismatched names/columns)
    {
        let mut res = budget.try_reserve(0, "parts").unwrap();
        let mut cols = try_alloc_exact_vec::<Column>(2, &mut res, "parts").unwrap();
        cols.push(funded_i64_col(&[1, 2], None, &budget));
        cols.push(funded_i64_col(&[3, 4], None, &budget));
        let cols_bytes = (cols.capacity() * std::mem::size_of::<Column>()) as u64;
        let hold = res.carve_retained(cols_bytes, "parts").unwrap().into_hold().unwrap();
        let idx = SharedIndex::try_new_funded(Index::positional(2).unwrap()).unwrap();
        let err = DataFrame::try_from_funded_parts(
            vec!["only_one".into()],
            cols,
            hold,
            idx,
            Some(2),
            &mut res,
            &budget,
        )
        .unwrap_err();
        assert!(matches!(err, VolasError::Shape(_)));
    }
    assert_eq!(budget.report().reserved_bytes, 0);

    // 2. try_from_funded_parts_with_funded_names early error (index len mismatch)
    {
        let mut res = budget.try_reserve(0, "parts_names").unwrap();
        let mut names = try_alloc_exact_vec::<String>(1, &mut res, "parts_names").unwrap();
        let mut s = try_alloc_exact_string(5, &mut res, "parts_names").unwrap();
        s.push_str("alpha");
        names.push(s);
        let mut cols = try_alloc_exact_vec::<Column>(1, &mut res, "parts_names").unwrap();
        cols.push(funded_i64_col(&[1, 2], None, &budget));
        let cols_bytes = (cols.capacity() * std::mem::size_of::<Column>()) as u64;
        let hold = res.carve_retained(cols_bytes, "parts_names").unwrap().into_hold().unwrap();
        let bad_idx = SharedIndex::try_new_funded(Index::positional(3).unwrap()).unwrap();
        let err = DataFrame::try_from_funded_parts_with_funded_names(
            names,
            cols,
            hold,
            bad_idx,
            None,
            &mut res,
            &budget,
        )
        .unwrap_err();
        assert!(matches!(err, VolasError::Shape(_)));
    }
    assert_eq!(budget.report().reserved_bytes, 0);

    // 3. same_schema_funded early error (column length mismatch)
    {
        let base = DataFrame::try_new_funded(
            vec!["a".into()],
            vec![funded_i64_col(&[1, 2], None, &budget)],
            None,
            None,
            &budget,
        )
        .unwrap();
        let mut res = budget.try_reserve(0, "same_schema").unwrap();
        let mut cols = try_alloc_exact_vec::<Column>(1, &mut res, "same_schema").unwrap();
        cols.push(funded_i64_col(&[1, 2, 3], None, &budget));
        let cols_bytes = (cols.capacity() * std::mem::size_of::<Column>()) as u64;
        let hold = res.carve_retained(cols_bytes, "same_schema").unwrap().into_hold().unwrap();
        let idx = SharedIndex::try_new_funded(Index::positional(2).unwrap()).unwrap();
        let err = base.same_schema_funded(cols, hold, idx, &budget).unwrap_err();
        assert!(matches!(err, VolasError::Shape(_)));
        drop(res);
        drop(base);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}
