//! Boundary tests pinning refused-before-allocation admission for frame
//! operations under tight `MemoryBudget` caps using `MemoryReport`.

use volas_core::column::MembershipInput;
use volas_core::{
    BudgetLedgerHandle, CastTarget, CellWrite, Column, DType, DataFrame, MemoryBudget, Reduction,
    ReductionOptions, VolasError,
};

fn shared_frame(col: Column, ncols: usize) -> DataFrame {
    let names = (0..ncols).map(|i| format!("c{i}")).collect();
    let cols = vec![col; ncols];
    DataFrame::new(names, cols, None).expect("build shared frame")
}

struct StoragePlan;

impl volas_core::dataframe::ColumnMapPlan for StoragePlan {
    fn column_bytes(&self, _pos: usize, col: &Column) -> u128 {
        col.storage_bytes()
    }
}

fn assert_memory_role(err: VolasError, role: &str) {
    match err {
        VolasError::Memory(ref failure) => {
            assert!(
                failure.message.contains(role),
                "expected {role:?} in memory error, got: {}",
                failure.message
            );
        }
        other => panic!("expected Memory error with role {role:?}, got {other:?}"),
    }
}

#[test]
fn stage_cell_writes_big_scalar_refused_before_allocating_and_leaves_frame_unchanged() {
    let ncols = 16;
    let big_len = 64 * 1024;
    let big = "a".repeat(big_len);
    let col = Column::str(vec!["x".into(), "y".into()]);
    let mut df = shared_frame(col, ncols);

    let scalar = Column::str(vec![big]);
    let writes: Vec<CellWrite> = (0..ncols)
        .map(|c| CellWrite {
            col: c,
            rows: vec![0],
            values: scalar.clone(),
        })
        .collect();

    let cap = (big_len * 4) as u64; // fits 4 columns, not 16
    let budget_h = BudgetLedgerHandle::with_cap(cap);
    let mut budget = budget_h.open_budget();
    let err = df
        .stage_cell_writes(&writes, &mut budget)
        .expect_err("16 * 64 KiB scalar writes must be refused under 256 KiB cap");
    assert_memory_role(err, "cell write bytes");

    let report = budget_h.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_committed_bytes < big_len as u128,
        "must refuse before allocating any 64 KiB text column, peak={}",
        report.peak_committed_bytes
    );
    for c in 0..ncols {
        assert_eq!(df.columns()[c].str_at(0), Some("x"));
        assert_eq!(df.columns()[c].str_at(1), Some("y"));
    }
}

#[test]
fn replace_cells_shared_strings_refused_before_allocating() {
    let ncols = 10;
    let cell_len = 64 * 1024;
    let big = "a".repeat(cell_len);
    let col = Column::str(vec![big, "b".into()]);
    let df = shared_frame(col, ncols);
    let replacement = Column::str(vec!["z".into()]);

    let cap = (cell_len * 4) as u64; // 256 KiB < 640 KiB
    let budget_h = BudgetLedgerHandle::with_cap(cap);
    let mut budget = budget_h.open_budget();
    let err = df
        .replace_cells_in_budget(
            |_, c| {
                c.plan_replace(
                    |row| c.str_at(row) == Some("b"),
                    || Ok::<_, VolasError>(replacement.clone()),
                )
            },
            &mut budget,
        )
        .expect_err("shared string replace must be refused before allocating");
    assert_memory_role(err, "replacement values");

    let report = budget_h.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_committed_bytes < cell_len as u128,
        "must refuse before allocating column 0, peak={}",
        report.peak_committed_bytes
    );
}

#[test]
fn cast_columns_shared_refused_before_allocating_and_same_dtype_stays_zero_copy() {
    let nrows = 16_384;
    let ncols = 10;
    let col = Column::f64(vec![0.0; nrows]);
    let df = shared_frame(col, ncols);

    // Casting 10 * 16_384 f64 -> f32 needs 640 KiB; cap at 256 KiB.
    let f32_targets: Vec<(usize, CastTarget<'_>)> = (0..ncols)
        .map(|i| (i, CastTarget::DType(DType::F32)))
        .collect();
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    let err = df
        .cast_columns(&f32_targets, &mut budget)
        .expect_err("10 * 64 KiB f32 cast must be refused under 256 KiB cap");
    assert_memory_role(err, "cast columns");

    let report = budget_h.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(
        report.peak_committed_bytes < 1024,
        "must refuse before allocating any cast column, peak={}",
        report.peak_committed_bytes
    );
    assert!(report.refusal_count >= 1);

    // Same-dtype cast (f64 -> f64) stays zero-copy and succeeds under the same cap.
    let same_targets: Vec<(usize, CastTarget<'_>)> = (0..ncols)
        .map(|i| (i, CastTarget::DType(DType::F64)))
        .collect();
    let mut same_budget = MemoryBudget::with_cap(256 * 1024);
    let same = df
        .cast_columns(&same_targets, &mut same_budget)
        .expect("same-dtype cast must stay zero-copy");
    assert_eq!(same.width(), ncols);
    assert_eq!(same.height(), nrows);
}

#[test]
fn map_columns_cumulative_extremes_admit_shared_outputs_under_frame_role() {
    let cap: u64 = 512 * 1024;
    let extreme_len = (cap as usize) / 8; // 64 KiB
    let opts = ReductionOptions {
        skipna: true,
        min_count: 2,
        ..ReductionOptions::default()
    };

    for (op, ch, other) in [
        (Reduction::Min, "a", "z"),
        (Reduction::Max, "z", "a"),
    ] {
        let extreme = ch.repeat(extreme_len);
        let col = Column::str(vec![extreme, other.into()]);
        let df = shared_frame(col, 9); // 9 * 64 KiB = 576 KiB > 512 KiB

        let budget_h = BudgetLedgerHandle::with_cap(cap);
        let mut budget = budget_h.open_budget();
        let err = df
            .map_columns_planned(
                "cumulative frame values",
                &StoragePlan,
                &mut budget,
                |_, c, s| c.cumulatively_reduce_in(op, opts, s),
            )
            .expect_err("9 * 64 KiB cumulative outputs must be refused under 512 KiB cap");
        assert_memory_role(err, "cumulative frame values");

        let report = budget_h.report();
        assert_eq!(report.committed_bytes, 0);
        assert!(report.refusal_count >= 1);
        assert!(
            report.peak_committed_bytes < (extreme_len * 2) as u128,
            "must refuse after projecting remaining shared columns, peak={}",
            report.peak_committed_bytes
        );
    }
}

#[test]
fn map_columns_shift_ffill_and_preflight_refuse_before_allocating_all_shared_columns() {
    let cell_len = 64 * 1024;
    let big = "a".repeat(cell_len);

    // shift(1) on 12 shared columns under 256 KiB cap
    let shift_df = shared_frame(Column::str(vec![big.clone(), "b".into()]), 12);
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    let err = shift_df
        .map_columns_planned("shifted frame bytes", &StoragePlan, &mut budget, |_, c, _| {
            c.shift(1)
        })
        .expect_err("shared shift must be refused");
    assert_memory_role(err, "shifted frame bytes");
    let report = budget_h.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.peak_committed_bytes < (cell_len * 2) as u128);

    // fill_dir(true) on 12 shared columns (["a"*64K, NA] -> 128 KiB per col) under 256 KiB cap
    let ffill_df = shared_frame(Column::str_from_options_in_budget([Some(big), None], &mut MemoryBudget::tracked()).unwrap(), 12);
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    let err = ffill_df
        .map_columns_planned("filled frame bytes", &StoragePlan, &mut budget, |_, c, _| {
            c.fill_dir(true)
        })
        .expect_err("shared ffill must be refused");
    assert_memory_role(err, "filled frame bytes");
    let report = budget_h.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.peak_committed_bytes < (cell_len * 3) as u128);

    // Zero-copy map_columns (cloning shared Utf8 columns) must NOT be falsely refused
    let mut ok_budget = MemoryBudget::with_cap(256 * 1024);
    let cloned = {
        let mut scope = ok_budget.scope();
        let mut sink = scope.sink("noop frame bytes");
        let res = shift_df.map_columns_in(&mut sink, |_, c, _| {
            Ok::<_, VolasError>(c.clone())
        });
        drop(sink);
        let out = res.expect("zero-copy map_columns must succeed").expect("inner ok");
        scope.commit();
        out
    };
    assert_eq!(cloned.len(), 12);

    // map_columns_with_preflight refuses with peak == 0 before calling apply
    let mut calls = 0usize;
    let pre_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut pre_budget = pre_h.open_budget();
    let err = shift_df
        .map_columns_planned(
            "preflighted frame bytes",
            &StoragePlan,
            &mut pre_budget,
            |_, c, _| {
                calls += 1;
                c.shift(1)
            },
        )
        .expect_err("preflight must refuse before column 0");
    assert_memory_role(err, "preflighted frame bytes");
    assert_eq!(calls, 0);
    assert_eq!(pre_h.report().peak_committed_bytes, 0);
}

#[test]
fn interpolate_isin_compact_tail_and_pairwise_refuse_before_allocating() {
    // 1. interpolate_in_budget: 10 * 16_384 f64 = 1280 KiB under 256 KiB cap
    let df_f64 = shared_frame(Column::f64(vec![1.0; 16_384]), 10);
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    let err = df_f64
        .interpolate_in_budget(&mut budget)
        .expect_err("interpolate must refuse before allocating");
    assert_memory_role(err, "interpolated frame bytes");
    assert_eq!(budget_h.report().committed_bytes, 0);
    assert_eq!(budget_h.report().peak_committed_bytes, 0);

    // 2. isin_many: 10 * 65_536 bool = 640 KiB under 256 KiB cap
    let df_i64 = shared_frame(Column::i64(vec![1; 65_536]), 10);
    let probe = Column::i64(vec![1]);
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    let err = df_i64
        .isin_many(&[MembershipInput::Column(&probe)], &mut budget)
        .expect_err("isin_many must refuse before allocating");
    assert_memory_role(err, "membership result columns");
    assert_eq!(budget_h.report().committed_bytes, 0);
    assert_eq!(budget_h.report().peak_committed_bytes, 0);

    // 3. prepare_compact_tail_in: 10 * (8192 + 8192) * 8 = 1280 KiB under 256 KiB cap
    let budget_h = BudgetLedgerHandle::with_cap(256 * 1024);
    let mut budget = budget_h.open_budget();
    {
        let mut scope = budget.scope();
        let err = df_f64
            .prepare_compact_tail_in(8192, 16_384, 8192, |_| false, |_| false, &mut scope)
            .err()
            .expect("prepare_compact_tail_in must refuse before allocating");
        assert_memory_role(err, "compact slice");
    }
    assert_eq!(budget_h.report().committed_bytes, 0);
    assert_eq!(budget_h.report().peak_committed_bytes, 0);

    // 4. pairwise: 128 * 128 * 8 = 128 KiB under 64 KiB cap
    let df_wide = shared_frame(Column::f64(vec![1.0, 2.0, 3.0]), 128);
    let budget_h = BudgetLedgerHandle::with_cap(64 * 1024);
    let mut budget = budget_h.open_budget();
    let err = df_wide
        .pairwise(Reduction::Corr, ReductionOptions::default(), &mut budget)
        .expect_err("pairwise must refuse before allocating");
    assert_memory_role(err, "pairwise output");
    assert_eq!(budget_h.report().committed_bytes, 0);
    assert_eq!(budget_h.report().peak_committed_bytes, 0);
}
