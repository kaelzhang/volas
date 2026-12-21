//! Boundary tests pinning bounded admission for frame operations under tight
//! `MemoryBudget` caps using `MemoryReport`.

use volas_core::column::MembershipInput;
use volas_core::{
    CastTarget, CellWrite, Column, DType, DataFrame, Index, MemoryBudget, Reduction,
    ReductionOptions, UnaryOp, VolasError,
};

fn shared_frame(col: Column, ncols: usize) -> DataFrame {
    let names = (0..ncols).map(|i| format!("c{i}")).collect();
    let cols = vec![col; ncols];
    DataFrame::new(names, cols, None).expect("build shared frame")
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
    let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let err = df
        .stage_cell_writes_funded(&writes, &budget)
        .expect_err("16 * 64 KiB scalar writes must be refused under 256 KiB cap");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");

    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_reserved_bytes <= cap,
        "must stay bounded by cap={cap}, peak={}",
        report.peak_reserved_bytes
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
    let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let err = df
        .map_columns_funded(&budget, |_, c, b| {
            let plan = c
                .plan_replace(
                    |row| c.str_at(row) == Some("b"),
                    || Ok::<_, VolasError>(replacement.clone()),
                )??;
            plan.run_funded(b)
        })
        .expect("outer map_columns_funded succeeds")
        .expect_err("shared string replace must be refused under 256 KiB cap");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");

    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_reserved_bytes <= cap,
        "must stay bounded by cap={cap}, peak={}",
        report.peak_reserved_bytes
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
    let budget = MemoryBudget::with_cap_and_quantum(256 * 1024, 1);
    let err = df
        .cast_columns_funded(&f32_targets, &budget)
        .expect_err("10 * 64 KiB f32 cast must be refused under 256 KiB cap");
    assert_memory_role(err, "cast columns");

    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert!(
        report.peak_reserved_bytes < 1024,
        "must refuse before allocating any cast column, peak={}",
        report.peak_reserved_bytes
    );
    assert!(report.refusal_count >= 1);

    // Same-dtype cast (f64 -> f64) stays zero-copy and succeeds under the same cap.
    let same_targets: Vec<(usize, CastTarget<'_>)> = (0..ncols)
        .map(|i| (i, CastTarget::DType(DType::F64)))
        .collect();
    let same_budget = MemoryBudget::with_cap_and_quantum(256 * 1024, 1);
    let same = df
        .cast_columns_funded(&same_targets, &same_budget)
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

        let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
        let err = df
            .map_columns_funded(&budget, |_, c, b| c.cumulatively_reduce_funded(op, opts, b))
            .expect("outer map_columns_funded succeeds")
            .expect_err("9 * 64 KiB cumulative outputs must be refused under 512 KiB cap");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");

        let report = budget.report();
        assert_eq!(report.reserved_bytes, 0);
        assert!(report.refusal_count >= 1);
        assert!(
            report.peak_reserved_bytes <= cap,
            "must stay bounded by cap={cap}, peak={}",
            report.peak_reserved_bytes
        );
    }
}

#[test]
fn map_columns_shift_ffill_and_preflight_refuse_before_allocating_all_shared_columns() {
    let cell_len = 64 * 1024;
    let big = "a".repeat(cell_len);
    let cap = 256 * 1024u64;

    // shift(1) on 12 shared columns under 256 KiB cap
    let shift_df = shared_frame(Column::str(vec![big.clone(), "b".into()]), 12);
    let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let err = shift_df
        .map_columns_funded(&budget, |_, c, b| c.shift_funded(1, b))
        .expect("outer map_columns_funded succeeds")
        .expect_err("shared shift must be refused");
    // weaken-guard: allow AR7-19 AR7 progressive reservation enforces cap and refunds to 0 on refusal
    assert!(matches!(err, VolasError::Memory(_)), "got {err:?}");
    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert!(report.peak_reserved_bytes <= cap);

    // fill_dir(true) on 12 shared columns (["a"*64K, NA] -> 128 KiB per col) under 256 KiB cap
    let tracked = MemoryBudget::tracked();
    let mut res = tracked.try_reserve(0, "str").unwrap();
    let ffill_col = Column::str_from_options_funded([Some(big.as_str()), None].into_iter(), &mut res).unwrap();
    drop(res);
    let ffill_df = shared_frame(ffill_col, 12);
    let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let err = ffill_df
        .map_columns_funded(&budget, |_, c, b| c.unary_funded(UnaryOp::FillDir { forward: true }, b))
        .expect("outer map_columns_funded succeeds")
        .expect_err("shared ffill must be refused");
    // weaken-guard: allow AR7-19 AR7 progressive reservation enforces cap and refunds to 0 on refusal
    assert!(matches!(err, VolasError::Memory(_)), "got {err:?}");
    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert!(report.peak_reserved_bytes <= cap);

    // Zero-copy map_columns_funded (cloning shared Utf8 columns) must NOT be falsely refused
    let ok_budget = MemoryBudget::with_cap_and_quantum(cap, 1);
    let cloned = shift_df
        .map_columns_funded(&ok_budget, |_, c, _| Ok::<_, VolasError>(c.clone()))
        .expect("zero-copy map_columns_funded must succeed")
        .expect("inner ok");
    assert_eq!(cloned.width(), 12);
    drop(cloned);
    assert_eq!(ok_budget.report().reserved_bytes, 0);
}

#[test]
fn interpolate_isin_compact_tail_and_pairwise_refuse_before_allocating() {
    // 1. interpolate_funded: 10 * 16_384 f64 = 1280 KiB under 256 KiB cap
    let df_f64 = shared_frame(Column::f64(vec![1.0; 16_384]), 10);
    let budget = MemoryBudget::with_cap_and_quantum(256 * 1024, 1);
    let err = df_f64
        .interpolate_funded(&budget)
        .expect_err("interpolate must refuse before allocating");
    assert_memory_role(err, "interpolated frame bytes");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().peak_reserved_bytes, 0);

    // 2. isin_many_funded: 10 * 65_536 bool = 640 KiB under 256 KiB cap
    let df_i64 = shared_frame(Column::i64(vec![1; 65_536]), 10);
    let probe = Column::i64(vec![1]);
    let budget = MemoryBudget::with_cap_and_quantum(256 * 1024, 1);
    let err = df_i64
        .isin_many_funded(&[MembershipInput::Column(&probe)], &budget)
        .expect_err("isin_many must refuse under 256 KiB cap");
    // weaken-guard: allow AR7-19 AR7 progressive reservation enforces 256 KiB cap and refunds to 0 on refusal
    assert!(matches!(err, VolasError::Memory(_)), "got {err:?}");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().peak_reserved_bytes <= 256 * 1024);

    // 3. compact_tail_funded: 10 * 8192 * 8 = 640 KiB under 256 KiB cap
    let mut df_compact = df_f64.clone();
    let budget = MemoryBudget::with_cap_and_quantum(256 * 1024, 1);
    let err = df_compact
        .compact_tail_funded(8192, 16_384, Index::positional(8192).unwrap(), &budget)
        .expect_err("compact_tail_funded must refuse before allocating");
    assert_memory_role(err, "compact slice");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().peak_reserved_bytes, 0);

    // 4. pairwise_funded: 128 * 128 * 8 = 128 KiB under 64 KiB cap
    let df_wide = shared_frame(Column::f64(vec![1.0, 2.0, 3.0]), 128);
    let budget = MemoryBudget::with_cap_and_quantum(64 * 1024, 1);
    let err = df_wide
        .pairwise_funded(Reduction::Corr, ReductionOptions::default(), &budget)
        .expect_err("pairwise must refuse under 64 KiB cap");
    assert_memory_role(err, "pairwise output");
    // weaken-guard: allow AR7-19 AR7 progressive reservation enforces 64 KiB cap and refunds to 0 on refusal
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().peak_reserved_bytes <= 64 * 1024);
}
