//! Decoder-boundary invariant tests for `FormingBar::restore_funded`.
//!
//! Each test encodes a valid `FormingBar` through `FormingBar::encode_state_funded`,
//! mutates a single invariant in the decoded binary record, and verifies that
//! `FormingBar::restore_funded` returns the expected `TimeError` without leaking budget.

mod support;
use support::ar7_tracked_budget;
use support::forming_record::{encode_forming, FormingRecord};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, CombineOp, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{cumulate, AggSpec, Cumulator, FormingBar, TimeError, TimeFrame};

const BASE_NS: i64 = 1_767_225_600_000_000_000; // 2026-01-01T00:00:00Z
const MIN_NS: i64 = 60_000_000_000;
const HOUR_NS: i64 = 3_600_000_000_000;

fn dt_index(minutes: &[i64], tz: Tz) -> Index {
    let labels: Vec<i64> = minutes.iter().map(|&m| BASE_NS + m * MIN_NS).collect();
    Index::new(None, IndexKind::Datetime(labels.into(), tz)).expect("datetime index")
}

fn fine_close_i64(minutes: &[i64], tz: Tz) -> DataFrame {
    let values: Vec<i64> = (1..=minutes.len() as i64).collect();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(values)],
        Some(dt_index(minutes, tz)),
    )
    .expect("fine frame")
}

fn cumulated_5m(minutes: &[i64], tz: Tz, budget: &mut MemoryBudget) -> (DataFrame, FormingBar) {
    let fine = fine_close_i64(minutes, tz);
    let tf = TimeFrame::from_label("5m").expect("5m");
    let spec = AggSpec::ohlcv();
    let display = cumulate(&fine, tf, &spec).expect("cumulate");
    let forming = FormingBar::from_bars(fine, tf, spec, budget).expect("open forming");
    (display, forming)
}

fn assert_restore_refused_budget_neutral(
    display: &DataFrame,
    bytes: &[u8],
    _budget: &mut MemoryBudget,
    check: impl FnOnce(&TimeError),
) {
    let restore_budget = ar7_tracked_budget();
    let err = match FormingBar::restore_funded(display, bytes, &restore_budget) {
        Ok(_) => panic!("expected FormingBar::restore_funded to refuse invalid record"),
        Err(err) => err,
    };
    assert_eq!(
        restore_budget.report().reserved_bytes,
        0,
        "failed restore must not leak reserved budget"
    );
    check(&err);
}

#[test]
fn open_period_on_empty_frame_is_refused() {
    let mut budget = MemoryBudget::tracked();
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);
    let bytes = encode_forming(&forming, &mut budget);
    let empty_display = DataFrame::new(
        display.names().to_vec(),
        vec![Column::i64(vec![])],
        Some(dt_index(&[], Tz::Naive)),
    )
    .expect("empty display");

    assert_restore_refused_budget_neutral(&empty_display, &bytes, &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("fine rows do not match the last display period")),
            "unexpected error: {err:?}"
        );
    });
}

#[test]
fn non_empty_frame_missing_open_period_is_refused() {
    let mut budget = MemoryBudget::tracked();
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);

    // tag = 0 (Unseeded) on a non-empty display
    let mut rec_unseeded = FormingRecord::from_forming(&forming, &mut budget);
    rec_unseeded.state_tag = 0;
    rec_unseeded.raw_frame_bytes.clear();
    assert_restore_refused_budget_neutral(&display, &rec_unseeded.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("state does not match the display")),
            "unexpected error: {err:?}"
        );
    });

    // tag = 1 (EmptySeed) on a non-empty display
    let mut rec_seed = FormingRecord::from_forming(&forming, &mut budget);
    let empty_raw = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![])],
        Some(dt_index(&[], Tz::Naive)),
    )
    .expect("empty raw");
    rec_seed.state_tag = 1;
    rec_seed.set_raw_frame(&empty_raw, &mut budget);
    assert_restore_refused_budget_neutral(&display, &rec_seed.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("raw seed requires an empty display")),
            "unexpected error: {err:?}"
        );
    });
}

#[test]
fn open_bar_schema_dtype_period_and_index_kind_mismatches_are_refused() {
    let mut budget = MemoryBudget::tracked();
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);
    let base = FormingRecord::from_forming(&forming, &mut budget);

    let wrong_name = DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vec![1, 2, 3, 4])],
        Some(dt_index(&[0, 1, 2, 3], Tz::Naive)),
    )
    .expect("wrong name");
    let wrong_dtype = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
        Some(dt_index(&[0, 1, 2, 3], Tz::Naive)),
    )
    .expect("wrong dtype");
    let later_period = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1, 2, 3, 4])],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(
                    [0, 1, 2, 3]
                        .map(|m| BASE_NS + m * MIN_NS + HOUR_NS)
                        .to_vec()
                        .into(),
                    Tz::Naive,
                ),
            )
            .expect("later dt"),
        ),
    )
    .expect("later period");
    let range_index = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1, 2, 3, 4])],
        Some(Index::new(None, IndexKind::Range { start: 0, len: 4 }).expect("range")),
    )
    .expect("range");
    let int64_index = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1, 2, 3, 4])],
        Some(Index::new(None, IndexKind::Int64(vec![0, 1, 2, 3].into())).expect("int64")),
    )
    .expect("int64");

    let cases: [(&str, DataFrame, &str); 5] = [
        ("column name mismatch", wrong_name, "fine schema or timezone differs"),
        ("column dtype mismatch", wrong_dtype, "close"),
        ("later period mismatch", later_period, "fine rows do not match the last display period"),
        ("range index on open bars", range_index, "DatetimeIndex"),
        ("int64 index on open bars", int64_index, "DatetimeIndex"),
    ];

    for (label, bad_open, expected_substr) in cases {
        let mut rec = base.clone();
        rec.set_raw_frame(&bad_open, &mut budget);
        assert_restore_refused_budget_neutral(&display, &rec.encode(), &mut budget, |err| {
            let msg = err.to_string();
            assert!(
                msg.contains(expected_substr),
                "case {label}: expected {expected_substr:?} in {msg:?}"
            );
        });
    }
}

#[test]
fn open_bar_timezone_mismatches_are_refused() {
    let mut budget = MemoryBudget::tracked();
    let utc = Tz::parse("UTC").expect("UTC");
    let shanghai = Tz::parse("Asia/Shanghai").expect("Asia/Shanghai");
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], utc, &mut budget);
    let base = FormingRecord::from_forming(&forming, &mut budget);

    for bad_tz in [Tz::Naive, shanghai] {
        let mut rec = base.clone();
        let bad_open = fine_close_i64(&[0, 1, 2, 3], bad_tz);
        rec.set_raw_frame(&bad_open, &mut budget);
        assert_restore_refused_budget_neutral(&display, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("fine schema or timezone differs")),
                "unexpected error: {err:?}"
            );
        });
    }
}

#[test]
fn display_without_datetime_index_is_refused() {
    let mut budget = MemoryBudget::tracked();
    let (_display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);
    let bytes = encode_forming(&forming, &mut budget);

    let range_display = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![4])],
        Some(Index::new(None, IndexKind::Range { start: 0, len: 1 }).expect("range")),
    )
    .expect("range display");
    let int64_display = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![4])],
        Some(Index::new(None, IndexKind::Int64(vec![10].into())).expect("int64")),
    )
    .expect("int64 display");

    for bad_display in [range_display, int64_display] {
        assert_restore_refused_budget_neutral(&bad_display, &bytes, &mut budget, |err| {
            assert!(
                err.to_string().contains("DatetimeIndex"),
                "expected DatetimeIndex refusal, got {err:?}"
            );
        });
    }
}

#[test]
fn display_labels_off_grid_are_refused() {
    let mut budget = MemoryBudget::tracked();
    let tf_1m = TimeFrame::from_label("1m").expect("1m");
    for minutes in [&[0_i64, 1][..], &[1_i64, 5][..]] {
        let display = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0])],
            Some(dt_index(minutes, Tz::Naive)),
        )
        .expect("display");
        let forming = FormingBar::seeded(tf_1m, AggSpec::ohlcv(), &display, &mut budget).expect("seeded 1m");
        let mut rec = FormingRecord::from_forming(&forming, &mut budget);
        rec.label = "5m".into();
        assert_restore_refused_budget_neutral(&display, &rec.encode(), &mut budget, |err| {
            let msg = err.to_string();
            assert!(
                msg.contains("00:01") && msg.contains("not a period start"),
                "expected off-grid 00:01 refusal, got {msg:?}"
            );
        });
    }
}

#[test]
fn aggspec_override_naming_absent_column_is_refused_under_both_ohlcv_policies() {
    let mut budget = MemoryBudget::tracked();
    let tf = TimeFrame::from_label("5m").expect("5m");
    let display = DataFrame::new(
        vec!["keep".into()],
        vec![Column::f64(vec![1.0])],
        Some(dt_index(&[0], Tz::Naive)),
    )
    .expect("display");
    let forming = FormingBar::seeded(tf, AggSpec::ohlcv(), &display, &mut budget).expect("seeded");
    let base = FormingRecord::from_forming(&forming, &mut budget);

    let cases = [
        (true, "a", "sum"),
        (true, "a", "last"),
        (true, "volume", "first"),
        (true, "volume", "sum"),
        // Literal policy (ohlcv_defaults = false) with absent baseline OHLCV name
        (false, "volume", "sum"),
    ];

    for (ohlcv_defaults, col_name, agg) in cases {
        let mut rec = base.clone();
        rec.ohlcv_defaults = ohlcv_defaults;
        rec.overrides = vec![(col_name.into(), agg.into())];
        assert_restore_refused_budget_neutral(&display, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, TimeError::MissingOverrideColumn { column } if column == col_name),
                "expected MissingOverrideColumn({col_name:?}), got {err:?}"
            );
        });
    }
}

#[test]
fn unknown_default_aggregator_and_duplicate_or_unordered_overrides_are_refused() {
    let mut budget = MemoryBudget::tracked();
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);
    let base = FormingRecord::from_forming(&forming, &mut budget);

    // Unknown default aggregator ('median')
    let mut bad_default = base.clone();
    bad_default.default_op = "median".into();
    assert_restore_refused_budget_neutral(&display, &bad_default.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("median"),
            "expected unknown aggregator 'median', got {err:?}"
        );
    });

    // Duplicate override ('close', 'last') twice
    let mut dup_override = base.clone();
    dup_override.overrides = vec![
        ("close".into(), "last".into()),
        ("close".into(), "last".into()),
    ];
    assert_restore_refused_budget_neutral(&display, &dup_override.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("unordered or duplicate override")),
            "expected duplicate override refusal, got {err:?}"
        );
    });

    // Unordered overrides ('z' before 'a')
    let mut unordered = base.clone();
    unordered.overrides = vec![("z".into(), "last".into()), ("a".into(), "sum".into())];
    assert_restore_refused_budget_neutral(&display, &unordered.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("unordered or duplicate override")),
            "expected unordered override refusal, got {err:?}"
        );
    });

    // Unknown override op
    let mut bad_override_op = base.clone();
    bad_override_op.overrides = vec![("close".into(), "median".into())];
    assert_restore_refused_budget_neutral(&display, &bad_override_op.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("median"),
            "expected unknown override op 'median', got {err:?}"
        );
    });
}

#[test]
fn empty_time_frame_raw_seed_invariants_and_roundtrip() {
    let mut budget = MemoryBudget::tracked();
    let tf = TimeFrame::from_label("5m").expect("5m");
    let spec = AggSpec::new(CombineOp::Count, []);
    let raw_seed = DataFrame::new(
        vec!["volume".into(), "trades".into()],
        vec![Column::f32(vec![]), Column::i32(vec![])],
        Some(dt_index(&[], Tz::Naive)),
    )
    .expect("raw seed");
    let (display, forming) = Cumulator::from_frame_in_budget(&raw_seed, tf, spec, &mut budget)
        .expect("empty count cumulator")
        .into_parts(&mut budget)
        .expect("into_parts");
    let forming = forming.expect("empty seed forming bar");

    // Positive round-trip preserves raw schema (float32, int32) for count display (int64, int64).
    let encoded = encode_forming(&forming, &mut budget);
    let restored = FormingBar::restore_funded(&display, &encoded, &budget).expect("restore empty seed");
    let reencoded = encode_forming(&restored, &mut budget);
    assert_eq!(reencoded, encoded, "empty seed must round-trip bit-for-bit");

    // Missing raw seed payload under tag = 1 is refused.
    let mut missing_raw = FormingRecord::decode(&encoded);
    missing_raw.raw_frame_bytes.clear();
    assert_restore_refused_budget_neutral(&display, &missing_raw.encode(), &mut budget, |err| {
        assert!(matches!(err, TimeError::Core(_)), "unexpected error: {err:?}");
    });

    // Reordered raw seed columns [('trades', i32), ('volume', f32)] vs display ['volume', 'trades'] is refused.
    let reordered_raw = DataFrame::new(
        vec!["trades".into(), "volume".into()],
        vec![Column::i32(vec![]), Column::f32(vec![])],
        Some(dt_index(&[], Tz::Naive)),
    )
    .expect("reordered");
    let mut bad_order = FormingRecord::decode(&encoded);
    bad_order.set_raw_frame(&reordered_raw, &mut budget);
    assert_restore_refused_budget_neutral(&display, &bad_order.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("fine schema or timezone differs")),
            "unexpected error: {err:?}"
        );
    });

    // Non-zero-row raw seed under tag = 1 is refused.
    let nonempty_raw = DataFrame::new(
        vec!["volume".into(), "trades".into()],
        vec![Column::f32(vec![1.0]), Column::i32(vec![2])],
        Some(dt_index(&[0], Tz::Naive)),
    )
    .expect("nonempty raw");
    let mut bad_height = FormingRecord::decode(&encoded);
    bad_height.set_raw_frame(&nonempty_raw, &mut budget);
    assert_restore_refused_budget_neutral(&display, &bad_height.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("zero rows")),
            "unexpected error: {err:?}"
        );
    });

    // Tag = 0 (Unseeded) on empty display with trailing bytes is refused.
    let mut trailing = FormingRecord::decode(&encoded);
    trailing.state_tag = 0;
    trailing.raw_frame_bytes = vec![0xAA];
    assert_restore_refused_budget_neutral(&display, &trailing.encode(), &mut budget, |err| {
        assert!(
            matches!(err, TimeError::Core(VolasError::Value(msg)) if msg.contains("state does not match")),
            "unexpected error: {err:?}"
        );
    });
}

#[test]
fn noncanonical_interval_and_malformed_header_fields_are_refused() {
    let mut budget = MemoryBudget::tracked();
    let (display, forming) = cumulated_5m(&[0, 1, 2, 3], Tz::Naive, &mut budget);
    let base = FormingRecord::from_forming(&forming, &mut budget);

    let mut bad_format = base.clone();
    bad_format.format = 2;
    assert_restore_refused_budget_neutral(&display, &bad_format.encode(), &mut budget, |err| {
        assert!(err.to_string().contains("unknown format"), "got {err:?}");
    });

    let mut bad_nan = base.clone();
    bad_nan.nan_policy = 9;
    assert_restore_refused_budget_neutral(&display, &bad_nan.encode(), &mut budget, |err| {
        assert!(err.to_string().contains("invalid NaN policy"), "got {err:?}");
    });

    let mut noncanon_tf = base.clone();
    noncanon_tf.label = "5min".into();
    assert_restore_refused_budget_neutral(&display, &noncanon_tf.encode(), &mut budget, |err| {
        assert!(
            err.to_string().contains("noncanonical") || err.to_string().contains("5min"),
            "got {err:?}"
        );
    });

    let mut bad_tag = base.clone();
    bad_tag.state_tag = 9;
    assert_restore_refused_budget_neutral(&display, &bad_tag.encode(), &mut budget, |err| {
        assert!(err.to_string().contains("state does not match"), "got {err:?}");
    });
}
