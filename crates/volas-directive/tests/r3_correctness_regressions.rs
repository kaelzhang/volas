//! Round-3 correctness regression tests for `volas-directive` (CC-C1, CC-C2, CC-C3, CC-I1, CC-I2).
//!
//! Note on AR-15 (`exec_resume/chain.rs` `make_chain_state` vs `live/state_buffer.rs`
//! `ChainState::try_new`): `ChainState::try_new` is `pub(crate)` and its only two in-crate
//! callers (`CarriedState::fork` and `CarriedState::decode`) always allocate `stages` for a
//! non-empty `ChainPlan` via `try_alloc_exact_vec` on the same `MemoryReservation`, so neither
//! the zero-byte fast path nor a `carve_retained` under-reservation error can be triggered from
//! external integration tests; AR-15 must be covered by an in-crate unit test.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Buffer, Column, DType, DataFrame, Index, IndexKind, NanPolicy, Validity};
use volas_directive::{bind_live_frame, execute, parse, stringify, LiveFrame};

fn f64_close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values.to_vec())], None).unwrap()
}

fn opt_close_df(values: &[Option<f64>]) -> DataFrame {
    let validity =
        Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    let col = Column::f64_with(
        values.iter().map(|v| v.unwrap_or(0.0)).collect(),
        validity,
    )
    .unwrap();
    DataFrame::new(vec!["close".into()], vec![col], None).unwrap()
}

fn i64_indexed_close_df(labels: &[i64], values: &[f64]) -> DataFrame {
    let idx = Index::new(None, IndexKind::Int64(Buffer::from_vec(labels.to_vec()))).unwrap();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        Some(idx),
    )
    .unwrap()
}

fn install_canonical(
    live: &mut LiveFrame,
    expr: &str,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> String {
    let ast = bind_live_frame(live, &parse(expr).unwrap()).unwrap();
    let name = stringify(&ast);
    live.install_computed(&name, ast, options, budget).unwrap();
    name
}

fn assert_f64_col_matches_slice(actual: &Column, expected: &Column, offset: usize, context: &str) {
    assert_eq!(
        actual.len() + offset,
        expected.len(),
        "{context}: length mismatch (actual={}, offset={}, expected={})",
        actual.len(),
        offset,
        expected.len(),
    );
    for i in 0..actual.len() {
        let exp_i = offset + i;
        assert_eq!(
            actual.is_valid(i),
            expected.is_valid(exp_i),
            "{context}: row {i} (abs {exp_i}) validity mismatch: actual={}, expected={}",
            actual.is_valid(i),
            expected.is_valid(exp_i),
        );
        if actual.is_valid(i) {
            let got = actual.get_f64(i);
            let want = expected.get_f64(exp_i);
            if want.is_nan() {
                assert!(
                    got.is_nan(),
                    "{context}: row {i} (abs {exp_i}) expected NaN, got {got}",
                );
            } else {
                assert!(
                    (got - want).abs() <= 1e-11,
                    "{context}: row {i} (abs {exp_i}) expected {want}, got {got}",
                );
            }
        }
    }
}

// =============================================================================
// CC-C1: Recursive + non-codec rolling statistics must not drop recursive state
//        to a truncated raw checkpoint on compact_to / slice_rows.
// =============================================================================

#[test]
fn cc_c1_recursive_plus_non_codec_rolling_compact_matches_batch() {
    let initial = [100.0, 4.0, 6.0, 2.0, 8.0, 5.0];
    let appended = [7.0, 3.0];
    let mut full = initial.to_vec();
    full.extend_from_slice(&appended);
    let full_df = f64_close_df(&full);

    for expr in ["ema:3+median:3", "ema:3+rank:3", "ema:3+quantile:3,0.5"] {
        let mut budget = MemoryBudget::tracked();
        let mut live = LiveFrame::new_in_budget(f64_close_df(&initial), &mut budget).unwrap();
        let name = install_canonical(&mut live, expr, IndicatorOptions::default(), &mut budget);

        // Drop rows 0..4 (including the initial 100.0 seed outlier), leaving origin = 4.
        live.compact_to(2, &mut budget).unwrap();
        assert_eq!(live.origin(), 4, "{expr}: unexpected origin after compact_to(2)");

        live.append_rows(&f64_close_df(&appended), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();

        let expected =
            execute(&full_df, &parse(expr).unwrap(), IndicatorOptions::default()).unwrap();
        let actual = live.frame().column(&name).unwrap();
        assert_f64_col_matches_slice(actual, &expected, live.origin(), expr);
    }
}

#[test]
fn cc_c1_recursive_plus_median_slice_rows_matches_batch() {
    let initial = [100.0, 4.0, 4.0, 4.0, 4.0, 4.0];
    let appended = [4.0];
    let mut full = initial.to_vec();
    full.extend_from_slice(&appended);

    let expr = "ema:3+median:3";
    let mut budget = MemoryBudget::tracked();
    let mut live = LiveFrame::new_in_budget(f64_close_df(&initial), &mut budget).unwrap();
    let name = install_canonical(&mut live, expr, IndicatorOptions::default(), &mut budget);

    let mut sliced = live.slice_rows(4, 6, &mut budget).unwrap();
    assert_eq!(sliced.origin(), 4);

    sliced.append_rows(&f64_close_df(&appended), &mut budget).unwrap();
    sliced.refresh_cached(None, &mut budget).unwrap();

    let expected =
        execute(&f64_close_df(&full), &parse(expr).unwrap(), IndicatorOptions::default()).unwrap();
    let actual = sliced.frame().column(&name).unwrap();
    assert_f64_col_matches_slice(actual, &expected, sliced.origin(), "slice_rows ema:3+median:3");
    // Row 6 (rel row 2): ema:3 = 6.0, median:3 = 4.0 => 10.0 (truncated checkpoint yields 8.0).
    assert!(
        (actual.get_f64(2) - 10.0).abs() <= 1e-11,
        "expected 10.0 at final row, got {}",
        actual.get_f64(2),
    );
}

// =============================================================================
// CC-C2: Chained directive whose top expression has an observation-clock
//        non-codec window command (e.g. ema:2+midpoint:3) must gather enough
//        prior observations across NA/NaN gaps on single-row and multi-row refresh.
// =============================================================================

#[test]
fn cc_c2_chain_top_observation_window_single_and_multi_append_with_na() {
    let expr = "ema:2+midpoint:3";
    let ast = parse(expr).unwrap();
    let options = IndicatorOptions::default();

    let initial = [Some(10.0), Some(30.0), None, None];
    let step_one = [Some(50.0)];
    let step_two = [Some(70.0)];
    let batch_append = [Some(50.0), Some(70.0)];

    let mut full = initial.to_vec();
    full.extend_from_slice(&batch_append);
    let expected_five = execute(&opt_close_df(&full[..5]), &ast, options).unwrap();
    let expected_six = execute(&opt_close_df(&full), &ast, options).unwrap();

    // Sanity check batch ground truth: at row 4, ema:2(10,30,50)=40, midpoint:3(10,30,50)=30 => 70.
    assert!(expected_five.is_valid(4));
    assert!((expected_five.get_f64(4) - 70.0).abs() <= 1e-11);

    // Path A: single-row appends exercising `step_chain` (chain.rs:362-378).
    let mut budget = MemoryBudget::tracked();
    let mut single = LiveFrame::new_in_budget(opt_close_df(&initial), &mut budget).unwrap();
    let name = install_canonical(&mut single, expr, options, &mut budget);

    single.append_rows(&opt_close_df(&step_one), &mut budget).unwrap();
    single.refresh_cached(None, &mut budget).unwrap();
    assert_f64_col_matches_slice(
        single.frame().column(&name).unwrap(),
        &expected_five,
        0,
        "CC-C2 NA single-row step 1",
    );

    single.append_rows(&opt_close_df(&step_two), &mut budget).unwrap();
    single.refresh_cached(None, &mut budget).unwrap();
    assert_f64_col_matches_slice(
        single.frame().column(&name).unwrap(),
        &expected_six,
        0,
        "CC-C2 NA single-row step 2",
    );

    // Path B: multi-row append exercising `capture_chain` (chain.rs:212-214).
    let mut multi = LiveFrame::new_in_budget(opt_close_df(&initial), &mut budget).unwrap();
    let multi_name = install_canonical(&mut multi, expr, options, &mut budget);

    multi.append_rows(&opt_close_df(&batch_append), &mut budget).unwrap();
    multi.refresh_cached(None, &mut budget).unwrap();
    assert_f64_col_matches_slice(
        multi.frame().column(&multi_name).unwrap(),
        &expected_six,
        0,
        "CC-C2 NA multi-row capture",
    );
}

#[test]
fn cc_c2_chain_top_observation_window_with_omitted_nan() {
    let expr = "ema:2+midpoint:3";
    let ast = parse(expr).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        ..Default::default()
    };

    let initial = [10.0, 30.0, f64::NAN, f64::NAN];
    let step_one = [50.0];
    let batch_append = [50.0, 70.0];

    let mut full_five = initial.to_vec();
    full_five.extend_from_slice(&step_one);
    let mut full_six = initial.to_vec();
    full_six.extend_from_slice(&batch_append);

    let expected_five = execute(&f64_close_df(&full_five), &ast, options).unwrap();
    let expected_six = execute(&f64_close_df(&full_six), &ast, options).unwrap();
    assert!(expected_five.is_valid(4) && (expected_five.get_f64(4) - 70.0).abs() <= 1e-11);

    // Single-row step (`step_chain`) with NaN gaps under NanPolicy::Omit.
    let mut budget = MemoryBudget::tracked();
    let mut single = LiveFrame::new_in_budget(f64_close_df(&initial), &mut budget).unwrap();
    let name = install_canonical(&mut single, expr, options, &mut budget);
    single.append_rows(&f64_close_df(&step_one), &mut budget).unwrap();
    single.refresh_cached(None, &mut budget).unwrap();
    assert_f64_col_matches_slice(
        single.frame().column(&name).unwrap(),
        &expected_five,
        0,
        "CC-C2 NaN single-row step",
    );

    // Multi-row capture (`capture_chain`) with NaN gaps under NanPolicy::Omit.
    let mut multi = LiveFrame::new_in_budget(f64_close_df(&initial), &mut budget).unwrap();
    let multi_name = install_canonical(&mut multi, expr, options, &mut budget);
    multi.append_rows(&f64_close_df(&batch_append), &mut budget).unwrap();
    multi.refresh_cached(None, &mut budget).unwrap();
    assert_f64_col_matches_slice(
        multi.frame().column(&multi_name).unwrap(),
        &expected_six,
        0,
        "CC-C2 NaN multi-row capture",
    );
}

// =============================================================================
// CC-C3: VOLASCT1 snapshot restore must preserve aliased computed column
//        formulas (both stateless colliding with a built-in name and stateful).
// =============================================================================

#[test]
fn cc_c3a_snapshot_restore_preserves_aliased_stateless_formula() {
    let mut budget = MemoryBudget::tracked();
    let initial = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0]),
            Column::f64(vec![100.0, 200.0, 300.0]),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(initial, &mut budget).unwrap();

    // Alias name "obv" collides with the built-in OBV indicator, but binds to "close + 1".
    let formula = bind_live_frame(&live, &parse("close + 1").unwrap()).unwrap();
    live.install_computed("obv", formula, IndicatorOptions::default(), &mut budget)
        .unwrap();
    assert_eq!(live.frame().column("obv").unwrap().get_f64(2), 31.0);

    let record = live.encode_continuation(&mut budget).unwrap();
    let physical = live.frame().try_clone_funded(&budget).unwrap();
    let mut restored = LiveFrame::restore(physical, record.as_bytes(), &mut budget)
        .expect("restoring stateless aliased computed column 'obv' -> 'close + 1' must succeed");

    let next_row = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![40.0]), Column::f64(vec![500.0])],
        None,
    )
    .unwrap();
    restored.append_rows(&next_row, &mut budget).unwrap();
    restored.refresh_cached(None, &mut budget).unwrap();

    let col = restored.frame().column("obv").unwrap();
    let expected = [11.0, 21.0, 31.0, 41.0];
    assert_eq!(col.len(), expected.len());
    for (i, &want) in expected.iter().enumerate() {
        assert!(col.is_valid(i), "row {i} must be valid");
        assert!(
            (col.get_f64(i) - want).abs() <= 1e-12,
            "row {i}: aliased 'obv' must evaluate 'close + 1' ({want}), not built-in obv (got {})",
            col.get_f64(i),
        );
    }
}

#[test]
fn cc_c3b_snapshot_restore_preserves_aliased_stateful_formula() {
    let mut budget = MemoryBudget::tracked();
    let initial = [10.0, 20.0, 30.0, 40.0, 50.0];
    let appended = [60.0, 70.0];
    let mut full = initial.to_vec();
    full.extend_from_slice(&appended);

    let mut live = LiveFrame::new_in_budget(f64_close_df(&initial), &mut budget).unwrap();
    let formula = bind_live_frame(&live, &parse("ema:3").unwrap()).unwrap();
    live.install_computed("rising", formula, IndicatorOptions::default(), &mut budget)
        .unwrap();

    let record = live.encode_continuation(&mut budget).unwrap();
    let physical = live.frame().try_clone_funded(&budget).unwrap();
    let mut restored = LiveFrame::restore(physical, record.as_bytes(), &mut budget)
        .expect("restoring stateful aliased computed column 'rising' -> 'ema:3' must succeed");

    restored.append_rows(&f64_close_df(&appended), &mut budget).unwrap();
    restored.refresh_cached(None, &mut budget).unwrap();

    let expected = execute(
        &f64_close_df(&full),
        &parse("ema:3").unwrap(),
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_f64_col_matches_slice(
        restored.frame().column("rising").unwrap(),
        &expected,
        0,
        "CC-C3b restored aliased 'rising' -> 'ema:3'",
    );
}

// =============================================================================
// CC-I1: Retained lead must reject incompatible dtype assignment even when the
//        installed computed column is still unwarmed (`first_present.is_none()`).
// =============================================================================

#[test]
fn cc_i1_unwarmed_lead_rejects_incompatible_assign_column_dtype() {
    // Case A: non-input I64 column retained in lead while computed column is unwarmed.
    let mut budget = MemoryBudget::tracked();
    let df = DataFrame::new(
        vec!["close".into(), "tag".into()],
        vec![
            Column::f64(vec![10.0, 20.0, 30.0, 40.0]),
            Column::i64(vec![1, 2, 3, 4]),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new_in_budget(df, &mut budget).unwrap();
    let ma = install_canonical(&mut live, "ma:10@close", IndicatorOptions::default(), &mut budget);
    assert!(
        !live.frame().column(&ma).unwrap().is_valid(3),
        "ma:10@close must be unwarmed on 4 rows so first_present is None",
    );

    live.compact_to(2, &mut budget).unwrap();
    assert_eq!(live.origin(), 2);

    let err = live.assign_column(
        "tag",
        Column::str(vec!["a".into(), "b".into()]),
        &mut budget,
    );
    assert!(
        err.is_err(),
        "assign_column replacing I64 with Utf8 against retained I64 lead must be rejected even when unwarmed",
    );
    assert_eq!(live.frame().column("tag").unwrap().dtype(), DType::I64);

    // Case B: input I64 column itself replaced with Utf8 while unwarmed with retained lead.
    let df_single = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20, 30, 40])],
        None,
    )
    .unwrap();
    let mut live_single = LiveFrame::new_in_budget(df_single, &mut budget).unwrap();
    let ma_single = install_canonical(
        &mut live_single,
        "ma:10@close",
        IndicatorOptions::default(),
        &mut budget,
    );
    assert!(!live_single.frame().column(&ma_single).unwrap().is_valid(3));
    live_single.compact_to(2, &mut budget).unwrap();

    let err_single = live_single.assign_column(
        "close",
        Column::str(vec!["x".into(), "y".into()]),
        &mut budget,
    );
    assert!(
        err_single.is_err(),
        "assign_column replacing input I64 with Utf8 against retained lead must be rejected even when unwarmed",
    );
    assert_eq!(live_single.frame().column("close").unwrap().dtype(), DType::I64);
}

// =============================================================================
// CC-I2: `append_folded` when `forming` is None must still enforce the
//        `replace_last` vs trailing-label contract instead of appending or
//        silently overwriting.
// =============================================================================

#[test]
fn cc_i2_append_folded_without_forming_enforces_replace_last_contract() {
    let mut budget = MemoryBudget::tracked();

    // Case A: Range index with `replace_last = true` must error rather than append a new row.
    let mut range_live =
        LiveFrame::new_in_budget(f64_close_df(&[10.0, 20.0]), &mut budget).unwrap();
    assert!(range_live.forming_bar().is_none());
    let range_err = range_live.append_folded(&f64_close_df(&[99.0]), true, &mut budget);
    assert!(
        range_err.is_err(),
        "append_folded(replace_last=true) on Range-indexed frame without forming bar must fail",
    );
    assert_eq!(range_live.height(), 2);
    assert_eq!(range_live.frame().column("close").unwrap().get_f64(1), 20.0);

    // Case B: Labelled index with non-matching trailing label and `replace_last = true` must error.
    let mut mismatch_live =
        LiveFrame::new_in_budget(i64_indexed_close_df(&[0, 1], &[10.0, 20.0]), &mut budget)
            .unwrap();
    assert!(mismatch_live.forming_bar().is_none());
    let mismatch_err =
        mismatch_live.append_folded(&i64_indexed_close_df(&[2], &[99.0]), true, &mut budget);
    assert!(
        mismatch_err.is_err(),
        "append_folded(replace_last=true) with mismatched trailing label must fail",
    );
    assert_eq!(mismatch_live.height(), 2);
    assert_eq!(mismatch_live.frame().column("close").unwrap().get_f64(1), 20.0);

    // Case C: Labelled index with matching trailing label and `replace_last = false` must error
    // rather than silently overwriting the last row.
    let mut match_live =
        LiveFrame::new_in_budget(i64_indexed_close_df(&[0, 1], &[10.0, 20.0]), &mut budget)
            .unwrap();
    assert!(match_live.forming_bar().is_none());
    let overwrite_err =
        match_live.append_folded(&i64_indexed_close_df(&[1], &[99.0]), false, &mut budget);
    assert!(
        overwrite_err.is_err(),
        "append_folded(replace_last=false) with matching trailing label must fail instead of overwriting",
    );
    assert_eq!(match_live.height(), 2);
    assert_eq!(match_live.frame().column("close").unwrap().get_f64(1), 20.0);
}
