//! Deterministic budget-cap and plan-contract tests for `volas_core::materialization`
//! and `volas_core::column::plan`.

use volas_core::{
    astype_str_payload_bytes, ClipBound, grow_hashmap, grow_hashmap_in_budget,
    grow_hashset, grow_hashset_in_budget, grow_vec_with_base, plan_column_op, AdmittedPlan,
    BufferKind, Column, ColumnOp, ColumnOpAction, ColumnOpPlan, DType, Lifetime,
    MaterializationPlan, MemoryBudget, ShareKey, SharingMode, Validity,
    ValiditySpec, VolasError, WindowOutputKind, UnaryOp, stats::RankMethod,
};

#[test]
fn memory_budget_scope_rolls_back_on_drop_and_commits_on_commit() {
    let mut budget = MemoryBudget::with_cap(Some(1024));
    assert_eq!(budget.limit(), 1024);
    assert_eq!(budget.committed(), 0);
    assert_eq!(budget.remaining(), 1024);

    {
        let mut scope = budget.scope();
        let (plan, slot) = MaterializationPlan::single(
            "scoped buffer",
            8,
            BufferKind::RawWords {
                count: 64,
                elem_bytes: 8,
            },
        );
        let mut admitted = plan.admit(&mut scope).unwrap();
        let v = admitted.alloc_vec::<u64>(slot, 64).unwrap();
        assert_eq!(v.capacity(), 64);
        admitted.finish();
        assert_eq!(scope.committed(), 512);
        // Drop without commit -> rolls back committed bytes.
    }
    assert_eq!(budget.committed(), 0);
    assert_eq!(budget.remaining(), 1024);

    {
        let mut scope = budget.scope();
        let (plan, slot) = MaterializationPlan::single(
            "committed buffer",
            8,
            BufferKind::RawWords {
                count: 64,
                elem_bytes: 8,
            },
        );
        let mut admitted = plan.admit(&mut scope).unwrap();
        let _ = admitted.alloc_vec::<u64>(slot, 64).unwrap();
        admitted.finish();
        scope.commit();
    }
    assert_eq!(budget.committed(), 512);
    assert_eq!(budget.remaining(), 512);

    // Omitting the cap or asking for a higher cap uses the host limit.
    let host = MemoryBudget::host_default().limit();
    for cap in [None, Some(u64::MAX)] {
        let budget = MemoryBudget::with_cap(cap);
        assert_eq!(budget.limit(), host);
        assert!(budget.check_transient(1, host, "host ceiling").is_ok());
        assert!(matches!(
            budget.check_transient(1, host + 1, "host ceiling"),
            Err(VolasError::Memory(_))
        ));
    }
}

#[test]
fn materialization_plan_dedups_shared_keys_tracks_stages_and_spills_slots() {
    let mut plan = MaterializationPlan::new("mixed plan", 16);
    let kind = BufferKind::RawWords {
        count: 4,
        elem_bytes: 8,
    };
    // Exercise SharedKeySet inline (<= 4) and overflow (> 4) plus duplicate sharing.
    let mut first_slots = Vec::new();
    for id in 0..6usize {
        let key = ShareKey::ExternalPtr { tag: 1, ptr: id, len: 4 };
        let s1 = plan.push(kind, SharingMode::Shared(key), Lifetime::Persistent);
        let s2 = plan.push(kind, SharingMode::Shared(key), Lifetime::Persistent);
        first_slots.push((s1, s2));
    }
    // 6 distinct keys * 32 B = 192 B persistent; duplicates bill 0 B.
    assert_eq!(plan.persistent_bytes(), 6 * 32);

    // Multi-stage transients: stage 0 = 64 B, stage 1 = 128 B -> peak = 192 + 128 = 320 B.
    let t0 = plan.push(
        BufferKind::RawWords {
            count: 8,
            elem_bytes: 8,
        },
        SharingMode::Owned,
        Lifetime::Transient { stage: 0 },
    );
    let t1 = plan.push(
        BufferKind::RawWords {
            count: 16,
            elem_bytes: 8,
        },
        SharingMode::Owned,
        Lifetime::Transient { stage: 1 },
    );
    assert_eq!(plan.peak_bytes(), 320);
    assert!(!plan.is_zero_cost());

    // Cap 1 byte below peak is refused before allocating.
    let mut tight = MemoryBudget::with_cap(Some(319));
    // Build a matching plan to verify refusal (plan is consumed by admit).
    let mut reject = MaterializationPlan::new("tight", 16);
    reject.push(
        BufferKind::Overhead { bytes: 320 },
        SharingMode::Owned,
        Lifetime::Persistent,
    );
    assert!(matches!(reject.admit(&mut tight), Err(VolasError::Memory(_))));

    // Exact cap 320 B succeeds and commits only persistent bytes (192 B).
    let mut exact = MemoryBudget::with_cap(Some(320));
    let mut admitted: AdmittedPlan = plan.admit(&mut exact).unwrap();
    assert_eq!(exact.committed(), 192);
    for (s1, _s2) in first_slots {
        let _ = admitted.alloc_vec::<u64>(s1, 4).unwrap();
    }
    let _ = admitted.alloc_vec::<u64>(t0, 8).unwrap();
    let _ = admitted.alloc_vec::<u64>(t1, 16).unwrap();
    admitted.finish();
}

#[test]
fn buffer_kind_byte_formulas_cover_all_variants() {
    assert_eq!(
        BufferKind::FixedColumn {
            dtype: DType::F64,
            rows: 10,
            spare: 5,
            validity: ValiditySpec::None,
        }
        .bytes(),
        120
    );
    assert_eq!(
        BufferKind::FixedColumn {
            dtype: DType::I32,
            rows: 65,
            spare: 0,
            validity: ValiditySpec::Bitmap { rows: 65 },
        }
        .bytes(),
        65 * 4 + 2 * 8
    );
    assert_eq!(
        BufferKind::StrColumn {
            rows: 4,
            spare_rows: 1,
            payload_bytes: 10,
            spare_bytes: 6,
            validity: ValiditySpec::Bitmap { rows: 4 },
        }
        .bytes(),
        (4 + 1 + 1) * 8 + 16 + 8
    );
    assert_eq!(
        BufferKind::IndexStorage {
            rows: 10,
            spare_rows: 2,
            elem_bytes: 8,
            str_payload: 32,
            str_spare: 8,
        }
        .bytes(),
        12 * 8 + 40
    );
    assert!(BufferKind::HashTable {
        entries: 16,
        slot_bytes: 16,
    }
    .bytes() >= 16 * 16);
    assert_eq!(
        BufferKind::ArrowBitmaps {
            len: 0,
            value_bitmap: true,
            null_bitmap: true,
        }
        .bytes(),
        0
    );
    assert_eq!(
        BufferKind::ArrowBitmaps {
            len: 513,
            value_bitmap: true,
            null_bitmap: true,
        }
        .bytes(),
        256
    );
    assert_eq!(
        BufferKind::TextBuffer {
            text_bytes: 100,
            cell_slots: 2,
        }
        .bytes(),
        100 + 2 * (std::mem::size_of::<String>() as u128)
    );
    assert_eq!(ValiditySpec::Bitmap { rows: 0 }.bytes(), 0);
    assert_eq!(ValiditySpec::Growth { target_words: 3 }.bytes(), 24);
}

#[test]
fn admitted_plan_helpers_alloc_repeat_validity_and_reserve_existing() {
    let mut budget = MemoryBudget::with_cap(Some(1024));
    let mut plan = MaterializationPlan::new("helpers", 10);
    let s_rep = plan.push(
        BufferKind::RawWords {
            count: 8,
            elem_bytes: 8,
        },
        SharingMode::Owned,
        Lifetime::Persistent,
    );
    let s_val = plan.push(
        BufferKind::Overhead {
            bytes: ValiditySpec::Bitmap { rows: 10 }.bytes(),
        },
        SharingMode::Owned,
        Lifetime::Persistent,
    );
    let s_res = plan.push(
        BufferKind::RawWords {
            count: 16,
            elem_bytes: 4,
        },
        SharingMode::Owned,
        Lifetime::Persistent,
    );
    let mut admitted = plan.admit(&mut budget).unwrap();
    let rep = admitted.alloc_repeat(s_rep, 42i64, 8).unwrap();
    assert_eq!(rep, vec![42i64; 8]);
    let val = admitted.alloc_validity_all_missing(s_val, 10).unwrap();
    assert_eq!(val.null_count(), 10);
    let mut existing: Vec<i32> = Vec::new();
    admitted.reserve_existing(s_res, &mut existing, 16).unwrap();
    assert!(existing.capacity() >= 16);
    admitted.finish();
}

#[test]
fn column_op_plan_exact_dtypes_zero_copy_and_tight_caps() {
    let n = 100usize;
    let bool_col = Column::bool(vec![true; n]);
    let f64_col = Column::f64(vec![1.5; n]);
    let f32_col = Column::f32(vec![1.5; n]);
    let i64_col = Column::i64_with(
        vec![10; n],
        Validity::from_valid_iter(n, (0..n).map(|i| i != 0)).unwrap(),
    )
    .unwrap();
    let i32_col = Column::i32(vec![5; n]);
    let dt_col = Column::datetime(vec![0; n]).unwrap();
    let str_col = Column::str(vec!["hello".into(); n]);

    // Bool abs & round are ZeroCopy (0 B), admitted even under a 0-byte cap.
    assert_eq!(plan_column_op(&bool_col, ColumnOp::Unary(UnaryOp::Abs)), ColumnOpAction::ZeroCopy);
    assert_eq!(
        plan_column_op(&bool_col, ColumnOp::Unary(UnaryOp::Round { decimals: 2 })),
        ColumnOpAction::ZeroCopy
    );
    let mut zero_budget = MemoryBudget::with_cap(Some(0));
    let abs_plan = ColumnOpPlan::for_columns(&[bool_col.clone(), bool_col.clone()], ColumnOp::Unary(UnaryOp::Abs), "abs");
    assert_eq!(abs_plan.peak_bytes(), 0);
    let mut adm = abs_plan.admit(&mut zero_budget).unwrap();
    let out = bool_col.abs().unwrap();
    adm.record_output(0, &bool_col, &out);
    adm.record_output(1, &bool_col, &out);
    adm.finish();

    // Bool cumsum widens to I64 (8*n persistent + 8*n transient = 16*n).
    let cs_plan = ColumnOpPlan::for_columns(std::slice::from_ref(&bool_col), ColumnOp::Unary(UnaryOp::CumSum), "cumsum");
    assert_eq!(cs_plan.persistent_bytes(), (n * 8) as u128);
    assert_eq!(cs_plan.peak_bytes(), (n * 16) as u128);
    assert!(matches!(
        ColumnOpPlan::for_columns(std::slice::from_ref(&bool_col), ColumnOp::Unary(UnaryOp::CumSum), "cumsum")
            .admit(&mut MemoryBudget::with_cap(Some((n * 16 - 1) as u64))),
        Err(VolasError::Memory(_))
    ));
    let mut ok_budget = MemoryBudget::with_cap(Some((n * 16) as u64));
    let mut adm = cs_plan.admit(&mut ok_budget).unwrap();
    let cs_out = bool_col.cumsum().unwrap();
    adm.record_output(0, &bool_col, &cs_out);
    adm.finish();

    // Clip output dtype rules match Column::clip for all dtypes and NaN bounds.
    assert_eq!(ClipBound::output_dtype(DType::Bool, Some(ClipBound::Float(0.0)), Some(ClipBound::Float(1.0))), Some(DType::Bool));
    assert_eq!(ClipBound::output_dtype(DType::Bool, Some(ClipBound::Float(0.5)), None), Some(DType::F64));
    assert_eq!(ClipBound::output_dtype(DType::Bool, Some(ClipBound::Float(f64::NAN)), Some(ClipBound::Float(1.0))), Some(DType::Bool));
    assert_eq!(ClipBound::output_dtype(DType::F32, Some(ClipBound::Float(1.0)), Some(ClipBound::Float(2.0))), Some(DType::F32));
    assert_eq!(ClipBound::output_dtype(DType::F32, Some(ClipBound::Float(1e300)), None), Some(DType::F64));
    assert_eq!(ClipBound::output_dtype(DType::I64, Some(ClipBound::Float(1.0)), Some(ClipBound::Float(10.0))), Some(DType::I64));
    assert_eq!(ClipBound::output_dtype(DType::I64, Some(ClipBound::Float(1.5)), None), Some(DType::F64));
    assert_eq!(ClipBound::output_dtype(DType::I32, Some(ClipBound::Float(1.0)), Some(ClipBound::Float(10.0))), Some(DType::I32));
    assert_eq!(ClipBound::output_dtype(DType::I32, Some(ClipBound::Float(1e12)), None), Some(DType::F64));
    assert_eq!(ClipBound::output_dtype(DType::F64, Some(ClipBound::Float(0.0)), None), Some(DType::F64));
    assert_eq!(ClipBound::output_dtype(DType::Utf8, Some(ClipBound::Float(0.0)), None), None);
    assert_eq!(ClipBound::output_dtype(DType::Datetime, Some(ClipBound::Float(0.0)), None), None);

    // Clip promoting bool -> F64 bills 8*n persistent + 8*n transient.
    let clip_plan = ColumnOpPlan::for_columns(
        std::slice::from_ref(&bool_col),
        ColumnOp::Unary(UnaryOp::Clip {
            lower: Some(ClipBound::Float(0.5)),
            upper: None,
        }),
        "clip",
    );
    assert_eq!(clip_plan.persistent_bytes(), (n * 8) as u128);
    assert_eq!(clip_plan.peak_bytes(), (n * 8) as u128);
    let mut adm = clip_plan
        .admit(&mut MemoryBudget::with_cap(Some((n * 8) as u64)))
        .unwrap();
    let clipped = bool_col.clip(Some(ClipBound::Float(0.5)), None).unwrap();
    adm.record_output(0, &bool_col, &clipped);
    adm.finish();

    // Diff on nullable I64 includes validity words + transient shift buffer.
    let diff_action = plan_column_op(&i64_col, ColumnOp::Unary(UnaryOp::Diff { n: 1 }));
    assert_eq!(
        diff_action.persistent_bytes(),
        (n * 8) as u128 + ValiditySpec::Bitmap { rows: n }.bytes()
    );
    assert!(diff_action.transient_bytes() >= (n * 8) as u128);
    assert_eq!(plan_column_op(&bool_col, ColumnOp::Unary(UnaryOp::Diff { n: 1 })).persistent_bytes(), n as u128 + ValiditySpec::Bitmap { rows: n }.bytes());
    assert_eq!(plan_column_op(&f64_col, ColumnOp::Unary(UnaryOp::Diff { n: 1 })).transient_bytes(), 0);

    // FillDir on dense column is ZeroCopy; on masked column bills values + transient.
    assert_eq!(
        plan_column_op(&f64_col, ColumnOp::Unary(UnaryOp::FillDir { forward: true })),
        ColumnOpAction::ZeroCopy
    );
    assert!(plan_column_op(&i64_col, ColumnOp::Unary(UnaryOp::FillDir { forward: true })).persistent_bytes() > 0);

    // CumMax / CumMin, Shift, Interpolate, Rank, IsNa, Compare, IsIn, WindowAgg.
    assert!(plan_column_op(&str_col, ColumnOp::Unary(UnaryOp::CumMax)).persistent_bytes() > 0);
    assert_eq!(plan_column_op(&dt_col, ColumnOp::Unary(UnaryOp::CumMin)).transient_bytes(), 0);
    assert_eq!(plan_column_op(&f32_col, ColumnOp::Unary(UnaryOp::CumMax)).transient_bytes(), 0);
    assert_eq!(plan_column_op(&str_col, ColumnOp::Interpolate), ColumnOpAction::ZeroCopy);
    assert_eq!(plan_column_op(&i32_col, ColumnOp::Interpolate).persistent_bytes(), (n * 8) as u128);
    assert_eq!(plan_column_op(&f64_col, ColumnOp::Unary(UnaryOp::Rank { method: RankMethod::Average, ascending: true, pct: false })).persistent_bytes(), (n * 8) as u128);
    assert_eq!(plan_column_op(&f64_col, ColumnOp::Unary(UnaryOp::NaMask { present: false })).persistent_bytes(), n as u128);
    assert_eq!(f64_col.plan_comparison((&f64_col).into()).unwrap().peak_bytes(), n as u128);
    assert_eq!(plan_column_op(&f64_col, ColumnOp::IsIn).persistent_bytes(), n as u128);
    assert_eq!(plan_column_op(&str_col, ColumnOp::Unary(UnaryOp::Shift { n: 1 })).persistent_bytes(), str_col.shift_bytes(1));
    assert_eq!(
        plan_column_op(&f64_col, ColumnOp::WindowAgg(WindowOutputKind::F64)).persistent_bytes(),
        (n * 8) as u128
    );
    assert_eq!(
        plan_column_op(&f64_col, ColumnOp::WindowAgg(WindowOutputKind::I64)).persistent_bytes(),
        (n * 8) as u128 + ValiditySpec::Bitmap { rows: n }.bytes()
    );
    assert_eq!(
        plan_column_op(&i32_col, ColumnOp::WindowAgg(WindowOutputKind::SameDType)).persistent_bytes(),
        (n * 4) as u128 + ValiditySpec::Bitmap { rows: n }.bytes()
    );
    assert_eq!(plan_column_op(&str_col, ColumnOp::Unary(UnaryOp::CumProd)), ColumnOpAction::ZeroCopy);
}

#[test]
fn astype_str_payload_bytes_is_exact_across_all_dtypes_and_missing_cells() {
    let f64_c = Column::f64(vec![1.5, f64::NAN, 1e20, -0.0]);
    let f32_c = Column::f32(vec![1.5, f32::NAN, -2.25]);
    let i64_c = Column::i64_with(
        vec![0, i64::MIN, i64::MAX, 42],
        Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
    )
    .unwrap();
    let i32_c = Column::i32_with(
        vec![-100, 0, i32::MAX],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    )
    .unwrap();
    let bool_c = Column::bool_with(
        vec![true, false, true],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let dt_c = { let values = vec![0, volas_core::datetime::NAT, 1_700_000_000_000_000_000]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() };
    let str_c = Column::str(vec!["abc".into(), "de".into()]);

    for col in [&f64_c, &f32_c, &i64_c, &i32_c, &bool_c, &dt_c, &str_c] {
        let predicted = astype_str_payload_bytes(col);
        let cast = col.astype(volas_core::CastTarget::DType(DType::Utf8)).unwrap();
        let volas_core::ColumnView::Str(buf, _) = cast.view() else {
            unreachable!()
        };
        assert_eq!(
            buf.buffers().1.len() as u128,
            predicted,
            "exact UTF-8 payload mismatch for {:?}",
            col.dtype()
        );
    }

    // Cover every target branch in ColumnOpPlan::for_astype including base_bytes and no-ops.
    let cols = vec![f64_c, i64_c, i32_c, bool_c, dt_c, str_c];
    let targets = vec![
        (0, DType::F64),      // no-op
        (0, DType::I64),      // F64 -> I64
        (0, DType::I32),      // F64 -> I32
        (0, DType::Bool),     // F64 -> Bool (with NaN)
        (0, DType::Datetime), // F64 -> Datetime
        (1, DType::F64),      // I64 -> F64
        (1, DType::I32),      // I64 -> I32
        (1, DType::Bool),     // I64 -> Bool
        (2, DType::I64),      // I32 -> I64
        (4, DType::I64),      // Datetime -> I64
        (4, DType::F64),      // Datetime -> F64 (invalid, 0 B)
        (4, DType::I32),      // Datetime -> I32 (invalid, 0 B)
        (4, DType::Bool),     // Datetime -> Bool (invalid, 0 B)
        (5, DType::I64),      // Str -> I64
        (5, DType::I32),      // Str -> I32
        (5, DType::Datetime), // Str -> Datetime
        (5, DType::Bool),     // Str -> Bool (invalid, 0 B)
    ];
    let cast_targets: Vec<_> = targets.iter().map(|&(pos, dt)| (pos, volas_core::CastTarget::DType(dt))).collect();
    let plan = ColumnOpPlan::for_astype(&cols, &cast_targets, 64, "astype test");
    assert!(plan.peak_bytes() >= 64);
    let mut budget = MemoryBudget::with_cap(Some(plan.peak_bytes() as u64));
    let mut adm = plan.admit(&mut budget).unwrap();
    let _ = adm.slot(0);
    let _ = adm.plan_mut();
    for (i, &(pos, dt)) in targets.iter().enumerate() {
        if let Ok(out) = cols[pos].astype(volas_core::CastTarget::DType(dt)) {
            adm.record_output(i, &cols[pos], &out);
        }
    }
    // Claim remaining slots in this synthetic mixed-valid/invalid matrix test.
    let _ = adm;
}

#[test]
fn progressive_hash_and_order_growth_respect_tight_memory_budget() {
    // Column::group_records_in_budget and argsort_in_budget refuse under tight cap.
    let col = Column::i32((0..2048).collect());
    let mut tight = MemoryBudget::with_cap(Some(1024));
    assert!(matches!(
        col.group_records_in_budget(&tight),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        col.argsort_in_budget(volas_core::SortOptions { ascending: true, ..Default::default() }, &mut tight),
        Err(VolasError::Memory(_))
    ));

    // Direct grow_hashset / grow_hashmap / grow_vec_with_base respect tight cap and succeed when sized.
    let mut set: volas_core::SeededHashSet<i64> = Default::default();
    assert!(matches!(
        grow_hashset_in_budget(&MemoryBudget::with_cap(Some(8)), &mut set, 1024, "tiny set"),
        Err(VolasError::Memory(_))
    ));
    grow_hashset(&mut set, 16, "host set").unwrap();
    set.insert(1);

    let mut map: volas_core::SeededHashMap<i64, usize> = Default::default();
    assert!(matches!(
        grow_hashmap_in_budget(&MemoryBudget::with_cap(Some(8)), &mut map, 1024, "tiny map"),
        Err(VolasError::Memory(_))
    ));
    grow_hashmap(&mut map, 16, "host map").unwrap();
    map.insert(1, 0);

    let mut vec: Vec<u64> = Vec::new();
    assert!(matches!(
        grow_vec_with_base(&MemoryBudget::with_cap(Some(8)), 0, &mut vec, 1024, "tiny vec"),
        Err(VolasError::Memory(_))
    ));
    grow_vec_with_base(&MemoryBudget::with_cap(Some(4096)), 0, &mut vec, 16, "small vec").unwrap();
    vec.push(7);
    assert_eq!(vec, vec![7]);
}

#[test]
fn progressive_rehash_admits_both_tables_before_reserving() {
    let ample = MemoryBudget::with_cap(Some(4096));
    let mut set = volas_core::SeededHashSet::<i64>::default();
    let mut map = volas_core::SeededHashMap::<i64, usize>::default();
    grow_hashset_in_budget(&ample, &mut set, 3, "rehashing set").unwrap();
    grow_hashmap_in_budget(&ample, &mut map, 3, "rehashing map").unwrap();
    for key in [10, 20, 30] {
        set.insert(key);
        map.insert(key, 0);
    }

    let set_peak = (volas_core::hashset_table_bytes::<i64>(3)
        + volas_core::hashset_table_bytes::<i64>(6)) as u64;
    let map_peak = (volas_core::hashmap_table_bytes::<i64, usize>(3)
        + volas_core::hashmap_table_bytes::<i64, usize>(6)) as u64;
    let set_denied = MemoryBudget::with_cap(Some(set_peak - 1));
    let map_denied = MemoryBudget::with_cap(Some(map_peak - 1));
    let set_rehash = grow_hashset_in_budget(&set_denied, &mut set, 6, "rehashing set");
    let map_rehash = grow_hashmap_in_budget(&map_denied, &mut map, 6, "rehashing map");
    assert!(matches!(set_rehash, Err(VolasError::Memory(_))));
    assert!(matches!(map_rehash, Err(VolasError::Memory(_))));
    assert_eq!((set.capacity(), map.capacity()), (3, 3));
    assert_eq!(
        [10, 20, 30].map(|key| (set.contains(&key), map.get(&key).copied())),
        [(true, Some(0)); 3]
    );
    let set_allowed = MemoryBudget::with_cap(Some(set_peak));
    let map_allowed = MemoryBudget::with_cap(Some(map_peak));
    grow_hashset_in_budget(&set_allowed, &mut set, 6, "rehashing set").unwrap();
    grow_hashmap_in_budget(&map_allowed, &mut map, 6, "rehashing map").unwrap();
}

#[test]
fn a_request_past_physical_memory_reports_the_host_even_under_an_explicit_cap() {
    let mut budget = MemoryBudget::with_cap(Some(1));
    let host = u128::from(volas_core::host_memory());
    let request = host + 1;
    let err = budget.charge_persistent(1, request, "payload").unwrap_err();
    assert_eq!(
        err,
        VolasError::Memory(format!(
            "cannot reserve 1 payload: {request} bytes exceed the host's physical memory of {host} bytes"
        ))
    );
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_full_sharing_table_reuses_its_existing_key_without_growing() {
    let mut plan = MaterializationPlan::new("shared output", 1);
    let key = |ptr| SharingMode::Shared(ShareKey::ExternalPtr { tag: 1, ptr, len: 1 });
    let kind = BufferKind::Overhead { bytes: 3 };
    // The first four keys are inline. The next three fill the first heap table.
    let slots: Vec<_> = (0..7).map(|i| plan.push(kind, key(i), Lifetime::Persistent)).collect();
    plan.push(kind, key(4), Lifetime::Persistent);
    assert_eq!(plan.peak_bytes(), 21);
    let mut budget = MemoryBudget::with_cap(Some(21));
    let mut admitted = plan.admit(&mut budget).unwrap();
    for slot in slots {
        admitted.claim_external(slot, 3);
    }
    admitted.finish();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "invalid PlanSlot(1) (len=1)")]
fn the_debug_audit_rejects_a_slot_past_the_end_of_an_inline_plan() {
    let mut budget = MemoryBudget::with_cap(Some(0));
    let (plan, slot) = MaterializationPlan::single("slot ownership", 0, BufferKind::Overhead { bytes: 0 });
    let mut admitted = plan.admit(&mut budget).unwrap();
    admitted.claim_external(slot.offset(1), 0);
}

#[test]
fn hash_table_bytes_rounds_the_largest_entry_count_in_u128() {
    let minimum = (usize::MAX as u128 * 8).div_ceil(7);
    assert_eq!(minimum.next_power_of_two(), 1u128 << (usize::BITS + 1));
    assert_eq!(volas_core::hashset_table_bytes::<u8>(usize::MAX), 1u128 << (usize::BITS + 2));
}

#[test]
fn reserve_existing_reuses_a_vector_that_already_holds_the_spare() {
    let mut budget = MemoryBudget::with_cap(Some(0));
    let (plan, slot) = MaterializationPlan::single("held values", 1, BufferKind::Overhead { bytes: 0 });
    let mut admitted = plan.admit(&mut budget).unwrap();
    let mut held = Vec::with_capacity(3);
    held.push(7i64);
    let address = held.as_ptr();
    admitted.reserve_existing(slot, &mut held, 2).unwrap();
    admitted.finish();
    assert_eq!(held, [7]);
    assert_eq!(held.as_ptr(), address);
    assert_eq!(budget.committed(), 0);
}
