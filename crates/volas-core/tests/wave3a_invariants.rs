//! Wave 3A reproducing regression invariants for AR-05, AR-06, AR-07, and AR-08.

use volas_core::budget::{try_alloc_exact_vec, LeaseBag, MemoryBudget};
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, assert_ar7_reclaimed, measure, measure_layout, measure_peak,
    refuse_nth_allocation, CountingAllocator,
};
use volas_core::{
    Buffer, CastTarget, ClipBound, Column, DType, DataFrame, Index, IndexKind,
    MemoryRefusalOrigin, UnaryOp, Validity, VolasError,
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
        df.ar7_leases().len() <= 2,
        "DataFrame.ar7_leases must hold ONLY frame-own leases, got {}",
        df.ar7_leases().len()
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
    assert!(df.ar7_leases().is_empty());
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
    let mask_false = funded_bool_col(&vec![false; n], None, &origin);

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
    check("mask_na_all_kept_fast", &|b| f64_dense.mask_na_funded(&mask_false, b));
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

    drop((bool_col, f64_null, f64_dense, i64_null, dt_null, mask_false));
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
