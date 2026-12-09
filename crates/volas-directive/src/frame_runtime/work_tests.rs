use super::*;
use volas_core::DType;

#[test]
fn a_narrowed_window_rebinds_after_an_append_before_refresh() {
    let name = "ma:3";
    let options = IndicatorOptions::default();
    let mut df = DataFrame::new(
        vec!["close".into()], vec![Column::f64(vec![0.5, 1.5, 2.5, 3.5, 4.5])], None,
    ).unwrap();
    let parsed = crate::parse(name).unwrap();
    let node = Arc::new(crate::bind_frame(&parsed, &|name| df.has_column(name), name).unwrap());
    PreparedCache::prepare(&df, &node, name, 0, options).unwrap().publish(&mut df).unwrap();
    let old_key = df.computed_binding_key(name).unwrap().to_owned();
    df.set_column_preserving_prefix("close", Column::f32(vec![0.5, 1.5, 2.5, 3.5, 7.5]), 4).unwrap();
    df.append(&DataFrame::new(vec!["close".into()], vec![Column::f32(vec![8.5])], None).unwrap()).unwrap();

    let (published, result) = refresh_cached(&mut df, Some(name), None);
    result.unwrap();
    assert!(published);
    assert_ne!(df.computed_binding_key(name), Some(old_key.as_str()));
    let state = df.computed_state_binding(name, false).unwrap();
    assert_eq!(df.computed_binding_key(name), Some(state.key.as_ref()));
    assert_eq!(state.covered, 0..6);
    assert!(df.column(name).unwrap().equals(&crate::exec::execute(&df, &node, options).unwrap()));
}

#[test]
fn a_narrowed_window_rebinds_when_its_lead_uses_the_old_dtype() {
    let name = "ma:3";
    let options = IndicatorOptions::default();
    let mut df = DataFrame::new(
        vec!["close".into()], vec![Column::f64((0..9).map(|row| f64::from(row) + 0.5).collect())], None,
    ).unwrap();
    let parsed = crate::parse(name).unwrap();
    let node = Arc::new(crate::bind_frame(&parsed, &|name| df.has_column(name), name).unwrap());
    PreparedCache::prepare(&df, &node, name, 0, options).unwrap().publish(&mut df).unwrap();
    let old_key = df.computed_binding_key(name).unwrap().to_owned();
    let mut tail = df.rows(6, 9, &crate::Replayer).unwrap();
    assert!(tail.lead_rows() >= 2);
    tail.set_column_preserving_prefix("close", Column::f32(vec![6.5, 57.5, 58.5]), 1).unwrap();

    let (published, result) = refresh_cached(&mut tail, Some(name), None);
    result.unwrap();
    assert!(published);
    assert_ne!(tail.computed_binding_key(name), Some(old_key.as_str()));
    assert!(tail.computed_state_binding(name, false).is_none());
    assert_eq!(tail.column(name).unwrap().as_f64().unwrap(), &[5.5, 69.5 / 3.0, 122.5 / 3.0]);
}

#[test]
fn a_sliced_alma_counts_retained_observations_and_rejects_missing_history() {
    use volas_core::{NanPolicy, Validity};

    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let node = Arc::new(crate::bind_frame(
        &crate::parse("alma:3").unwrap(), &|name| name == "close", "alma:3",
    ).unwrap());
    for kept_observation in [Some(8.0), None] {
        let values = [
            Some(0.0), Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0), Some(6.0), Some(7.0),
            kept_observation, None, Some(f64::NAN), Some(11.0), Some(12.0),
        ];
        let mask = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        let close = Column::f64_with(values.iter().map(|value| value.unwrap_or_default()).collect(), mask).unwrap();
        let full = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
        let mut base = full.slice_data(0, 12).unwrap();
        PreparedCache::prepare(&base, &node, "alma:3", 0, options).unwrap().publish(&mut base).unwrap();
        let mut tail = base.rows(11, 12, &crate::replay::Replayer).unwrap();
        assert_eq!(tail.lead_rows(), 3);
        tail.append(&full.slice_data(12, 13).unwrap()).unwrap();
        let (published, refreshed) = refresh_cached(&mut tail, Some("alma:3"), None);
        if kept_observation.is_some() {
            refreshed.unwrap();
            assert!(published);
            let wanted = crate::execute(&full, &node, options).unwrap().slice(11, 13).unwrap();
            assert!(tail.column("alma:3").unwrap().equals(&wanted));
        } else {
            assert!(matches!(refreshed, Err(VolasError::Shape(message)) if message.contains("cannot recompute")));
            assert!(!published);
            assert!(tail.has_stale_computed());
        }
    }
}

#[test]
fn coverage_excludes_a_derived_operands_synthetic_warmup() {
    use volas_core::{NanPolicy, Validity};

    let mask = Validity::from_valid_iter(6, [true, false, true, true, true, true]).unwrap();
    let close = Column::f64_with(vec![5.0, 0.0, 7.0, 8.0, f64::NAN, 10.0], mask).unwrap();
    let df = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let nested = crate::parse("close > alma:3@(ma:2)").unwrap();
    assert!(!window_context_is_exact(&df, &nested, 3, options, 0).unwrap());
    assert!(window_context_is_exact(&df, &nested, 4, options, 0).unwrap());
    let direct = crate::parse("increase:3").unwrap();
    assert!(!window_context_is_exact(&df, &direct, 2, options, 0).unwrap());
    assert!(window_context_is_exact(&df, &direct, 3, options, 0).unwrap());
}

fn rows_after_appends(appends: usize) -> usize {
    let missing = || DataFrame::new(vec!["close".into()], vec![Column::na_of(DType::F64, 1).unwrap()], None).unwrap();
    let mut frame = missing();
    let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
    PreparedCache::prepare(&frame, &node, "ema:3", 0, volas_core::IndicatorOptions::default()).unwrap().publish(&mut frame).unwrap();
    REFRESH_ROWS.with(|count| count.set(0));
    for _ in 0..appends {
        frame.append(&missing()).unwrap();
        assert!(observe_cold(&mut frame, None));
        assert!(!frame.has_stale_computed());
        assert_eq!(frame.computed_first_present("ema:3"), None);
    }
    REFRESH_ROWS.with(std::cell::Cell::get)
}

/// An ema:3 that never sees a close never seeds. Each append continues its unseeded
/// state over the one new row: the work over `n` appends is linear in `n`, never a
/// recompute from the first row per append.
#[test]
fn a_cold_recursion_continues_over_the_appended_rows_only() {
    let counts: Vec<usize> = [16, 32, 64, 128].map(rows_after_appends).to_vec();
    // The typed cursor carries warm-up, so the very first append also reads one row.
    assert_eq!(counts, [16, 32, 64, 128]);
}

/// Staged prefix refreshes over `appends` appends to an ema:3 whose cursor row holds
/// an int64 past 2^53, after `held` more rows.
fn probes_while_failing_at_the_cursor(held: usize, appends: usize) -> usize {
    let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
    let mut frame = ints(vec![10]);
    let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
    PreparedCache::prepare(&frame, &node, "ema:3", 0, volas_core::IndicatorOptions::default()).unwrap().publish(&mut frame).unwrap();
    frame.append(&ints(vec![(1 << 53) + 1])).unwrap();
    observe_cold(&mut frame, None);
    frame.append(&ints(vec![10; held])).unwrap();
    observe_cold(&mut frame, None);
    STAGED_PREFIXES.with(|count| count.set(0));
    for _ in 0..appends {
        frame.append(&ints(vec![10])).unwrap();
        assert!(!observe_cold(&mut frame, None));
        assert_eq!(frame.computed_first_present("ema:3"), None);
    }
    STAGED_PREFIXES.with(std::cell::Cell::get)
}

/// A cold column that fails at its cursor row probes forward from that row: one
/// staged prefix per append, however many rows the frame holds after it.
#[test]
fn a_cold_column_failing_at_its_cursor_probes_once_per_append() {
    for held in [8, 256, 4096] {
        assert_eq!([1, 16, 64].map(|n| probes_while_failing_at_the_cursor(held, n)), [1, 16, 64], "held {held}");
    }
}

/// A batch whose int64 past 2^53 sits after rows that compute: the probes from the
/// cursor grow until they pass the failing row, the last span is bisected, and the
/// valid prefix is published with its first value.
#[test]
fn a_later_failure_publishes_the_prefix_found_by_growing_probes() {
    let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
    let mut frame = ints(vec![10]);
    let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
    PreparedCache::prepare(&frame, &node, "ema:3", 0, volas_core::IndicatorOptions::default()).unwrap().publish(&mut frame).unwrap();
    let mut batch = vec![10; 12];
    batch[9] = (1 << 53) + 1;
    frame.append(&ints(batch)).unwrap();
    STAGED_PREFIXES.with(|count| count.set(0));
    assert!(observe_cold(&mut frame, None));
    // The failing input is frame row 10. Prefixes of 2, 4 and 8 rows refresh, the
    // probe of 12 fails, then the bisection tries 10 (refreshes) and 11 (fails): six.
    assert_eq!(STAGED_PREFIXES.with(std::cell::Cell::get), 6);
    let stale = frame.shared_stale_computed_columns(Some("ema:3")).next().unwrap();
    assert_eq!((stale.valid_rows, frame.computed_first_present("ema:3")), (10, Some(2)));
}

/// A warm column with more than one stale row resumes them in one block from its
/// carried state, bit for bit as a full compute.
#[test]
fn a_warm_block_resumes_from_the_carried_state() {
    let closes = |values: Vec<f64>| DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap();
    let all: Vec<f64> = (0..12).map(|i| 100.0 + f64::from(i % 5)).collect();
    for text in ["ema:3", "rsi:3", "ema:3@(rsi:3)"] {
        let mut frame = closes(all[..9].to_vec());
        let node = std::sync::Arc::new(crate::bind_frame(&crate::parse(text).unwrap(), &|name| name == "close", text).unwrap());
        PreparedCache::prepare(&frame, &node, text, 0, volas_core::IndicatorOptions::default()).unwrap().publish(&mut frame).unwrap();
        frame.append(&closes(all[9..].to_vec())).unwrap();
        REFRESH_ROWS.with(|count| count.set(0));
        let (published, result) = refresh_cached(&mut frame, Some(text), None);
        result.unwrap();
        assert!(published && !frame.has_stale_computed(), "{text}");
        assert_eq!(REFRESH_ROWS.with(std::cell::Cell::get), 3, "{text}: the three stale rows only");
        let expected = crate::execute(&closes(all.clone()), &node, volas_core::IndicatorOptions::default()).unwrap().to_f64_vec().unwrap();
        let got = frame.column(text).unwrap().to_f64_vec().unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{text}");
    }
}

/// A cold column whose history before the frame is lost never computes again: an
/// append neither refreshes nor probes it, and its read still raises why.
#[test]
fn a_cold_column_with_a_lost_history_is_not_observed() {
    let missing = || DataFrame::new(vec!["close".into()], vec![Column::na_of(DType::F64, 1).unwrap()], None).unwrap();
    let mut frame = missing();
    let node = std::sync::Arc::new(crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close", "ema:3").unwrap());
    PreparedCache::prepare(&frame, &node, "ema:3", 0, volas_core::IndicatorOptions::default()).unwrap().publish(&mut frame).unwrap();
    let why = VolasError::Value("an input past 2^53".into());
    frame.set_computed_checkpoint("ema:3", Err(Some(why.clone()))).unwrap();
    REFRESH_ROWS.with(|count| count.set(0));
    STAGED_PREFIXES.with(|count| count.set(0));
    for _ in 0..8 {
        frame.append(&missing()).unwrap();
        assert!(!observe_cold(&mut frame, None));
    }
    assert!(frame.cold_stale_computed_names().is_empty());
    assert_eq!((REFRESH_ROWS.with(std::cell::Cell::get), STAGED_PREFIXES.with(std::cell::Cell::get)), (0, 0));
    assert_eq!(frame.computed_history_lost("ema:3"), Some(&why));
}
