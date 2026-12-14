#[path = "support/checkpoints.rs"]
mod checkpoints;

#[path = "support/session.rs"]
mod session;
use session::TestFrameExecution;

use std::ops::Range;

use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Scalar, Validity, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::exec::{checkpoint_key, execute_resume, execute_with_states_and_anchors_in};
use session::capture;
use volas_directive::PreparedCache;
use volas_directive::live::{CachePublication, Checkpoint, CheckpointPhase, LiveFrame, ANCHOR_SPACING};
use volas_directive::{checkpoint_at_in, execute, parse, Ast};

const CACHE: &str = "average";
const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

fn execute_with_states(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
) -> volas_core::Result<volas_directive::exec::WithStates> {
    let (col, after, before, _) = execute_with_states_and_anchors_in(df, node, options, &mut volas_core::MemoryBudget::host_default())?;
    Ok((col, after, before))
}

fn directive(text: &str) -> Ast {
    (*parse(text).unwrap()).clone()
}

fn frame(values: &[Option<f64>]) -> DataFrame {
    let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    let values = values.iter().map(|value| value.unwrap_or(NAN)).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64_with(values, valid).unwrap()], None).unwrap()
}

fn eval(frame: &DataFrame, text: &str) -> Column {
    execute(frame, &parse(text).unwrap(), IndicatorOptions::default()).unwrap()
}

fn bools(column: &Column) -> Vec<Option<bool>> {
    (0..column.len()).map(|row| match column.numeric_scalar_at(row).unwrap() {
        Scalar::Bool(value) => Some(value),
        Scalar::NA(volas_core::DType::Bool) => None,
        value => panic!("expected a nullable Boolean, got {value:?}"),
    }).collect()
}

fn float_bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len()).map(|row| match column.numeric_scalar_at(row).unwrap() {
        Scalar::F64(value) => Some(value.to_bits()),
        Scalar::NA(volas_core::DType::F64) => None,
        value => panic!("expected a nullable Float64, got {value:?}"),
    }).collect()
}

fn assert_same(actual: &Column, expected: &Column) {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(float_bits(actual), float_bits(expected));
}

fn words_bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|word| word.to_bits()).collect()
}

fn resume(
    frame: &DataFrame, node: &Ast, state: &Checkpoint, rows: Range<usize>, since: usize,
) -> (Column, Checkpoint) {
    execute_resume(frame, node, state, rows, since, IndicatorOptions::default(), &mut MemoryBudget::host_default())
        .unwrap().expect("checkpoint should continue")
}

fn install(frame: &mut LiveFrame, node: &Ast, options: IndicatorOptions) {
    PreparedCache::prepare_in(frame, node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap().publish_in(frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
}

fn refresh(frame: &mut LiveFrame) {
    let (published, result) =
        frame.refresh_cached_reporting(Some(CACHE), &mut volas_core::MemoryBudget::host_default());
    result.unwrap();
    assert!(published);
}

#[test]
fn observation_ring_checkpoints_retain_gapped_inputs_at_absolute_positions() {
    let rows = 36;
    let columns = (0..4).map(|slot| {
        let valid = Validity::from_valid_iter(rows, (0..rows).map(|row| !matches!(row, 9..=12 | 20..=22) && (row + slot) % 11 != 3)).unwrap();
        Column::f64_with((0..rows).map(|row| 50.0 + (row * (slot + 3) % 19) as f64 / 8.0 + slot as f64).collect(), valid).unwrap()
    }).collect();
    let data = DataFrame::new(["open", "high", "low", "close"].map(str::to_owned).into(), columns, None)
        .unwrap();
    let options = IndicatorOptions::default();
    for text in ["cci:3", "relative_vigor:3", "relative_vigor.signal:3", "hhv:3", "change:3"] {
        let node = parse(text).unwrap();
        let full = execute(&data, &node, options).unwrap();
        for cut in [13, 21, 29] {
            let point = capture(&data, &node, cut, options).unwrap().unwrap();
            assert!(point.state.is_some() && point.raw.is_empty(), "{text} at {cut}");
            let (values, end) = resume(&data, &node, &point, cut..rows, 0);
            assert_same(&values, &full.slice(cut, rows).unwrap());
            assert_eq!(end.binding().covered, 0..rows, "{text} at {cut}");
            let expected = capture(&data, &node, rows, options).unwrap().unwrap();
            assert_eq!(words_bits(end.state.as_deref().unwrap()), words_bits(expected.state.as_deref().unwrap()));
        }
    }
}

#[test]
fn rolling_extrema_agree_on_f64_dtype_and_reject_wide_integers() {
    let exact_col = Column::i64_from_options([Some(1), None, Some(4), Some(2), Some(8)]);
    let exact_df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![exact_col.clone(), exact_col.clone(), exact_col],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let max_expected = [None, None, Some(4.0), Some(4.0), Some(8.0)].map(|v| v.map(f64::to_bits));
    let min_expected = [None, None, Some(1.0), Some(2.0), Some(2.0)].map(|v| v.map(f64::to_bits));
    for (expr, expected) in [
        ("hhv:2", max_expected),
        ("donchian.upper:2", max_expected),
        ("minmax.max:2", max_expected),
        ("llv:2", min_expected),
        ("donchian.lower:2", min_expected),
        ("minmax.min:2", min_expected),
    ] {
        let node = parse(expr).unwrap();
        let col = execute(&exact_df, &node, options).unwrap();
        assert_eq!(col.dtype(), volas_core::DType::F64, "{expr}");
        assert_eq!(float_bits(&col), expected, "{expr}");
    }

    let wide = (1_i64 << 53) + 1;
    let wide_col = Column::i64_from_options([Some(wide), None, Some(wide + 1), Some(wide), Some(8)]);
    let wide_df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![wide_col.clone(), wide_col.clone(), wide_col],
        None,
    ).unwrap();
    for expr in ["hhv:2", "donchian.upper:2", "minmax.max:2", "llv:2", "donchian.lower:2", "minmax.min:2"] {
        let node = parse(expr).unwrap();
        let err = execute(&wide_df, &node, options).unwrap_err();
        assert!(matches!(err, VolasError::PrecisionLoss(_)), "{expr}: {err}");
        let err = execute_with_states(&wide_df, &node, options).unwrap_err();
        assert!(matches!(err, VolasError::PrecisionLoss(_)), "{expr} with_states: {err}");
    }
}

#[test]
fn mavp_cache_keeps_covered_endpoints_through_the_warmup_boundary() {
    let data = DataFrame::new(vec!["close".into(), "periods".into()], vec![
        Column::f64((1..=19).map(f64::from).collect()), Column::f64(vec![3.0; 19]),
    ], None).unwrap();
    let node = directive("mavp:2,16,1@close,periods");
    let options = IndicatorOptions::default();
    let batch = execute(&data, &node, options).unwrap();
    let mut cached = LiveFrame::new(data.slice_data(0, 10).unwrap()).unwrap();
    install(&mut cached, &node, options);
    for end in 11..=data.height() {
        cached.append_rows(&data.slice_data(end - 1, end).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        refresh(&mut cached);
        assert_same(cached.frame().column(CACHE).unwrap(), &batch.slice(0, end).unwrap());
        let (_, endpoints) = cached.computed_tail_in(CACHE, end - 1, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let (_, after, before, _) =
            session::execute_for_cache(&data.slice_data(0, end).unwrap(), &node, options).unwrap();
        for ((state, expected), at) in endpoints.into_iter().zip([after, before]).zip([end, end - 1]) {
            let state = state.unwrap();
            let snapshot = state.snapshot(0, &mut MemoryBudget::host_default()).unwrap();
            assert_eq!(words_bits(snapshot.as_ref()), words_bits(expected.as_deref().unwrap()), "end {end}, endpoint {at}");
        }
        if end >= 16 {
            assert!(cached.computed_resume_buffer(CACHE).unwrap().words().is_some(), "end {end} should carry an owned covered state");
        }
    }
}

#[test]
fn inverse_keeps_unknown_and_nan_has_numeric_truth() {
    let data = frame(&[Some(NAN), None, Some(1.0), Some(0.0)]);
    assert_eq!(bools(&eval(&data, "~close")), [Some(false), None, Some(false), Some(true)]);
    assert_eq!(bools(&eval(&data, "~(close > 0)")), [Some(true), None, Some(false), Some(true)]);
    assert_eq!(bools(&eval(&data, "(close > 0) & (close < 2)")), [Some(false), None, Some(true), Some(false)]);
}

#[test]
fn cross_uses_ieee_comparison_before_kleene_logic() {
    let data = frame(&[Some(-1.0), None, Some(1.0), Some(NAN), Some(1.0), Some(-1.0)]);
    assert_eq!(bools(&eval(&data, "close // 0")), [Some(false), None, None, Some(false), Some(false), Some(false)]);
    assert_eq!(bools(&eval(&data, "close >< 0")), [None, None, None, Some(false), Some(false), Some(true)]);
}

#[test]
fn comparison_distinguishes_generated_nan_from_missing() {
    let data = frame(&[Some(f64::INFINITY), None, Some(1.0)]);
    let expression = "(close - close)";
    assert_eq!(bools(&eval(&data, &format!("{expression} != {expression}"))), [Some(true), None, Some(false)]);
    assert_eq!(bools(&eval(&data, &format!("{expression} == {expression}"))), [Some(false), None, Some(true)]);
}

#[test]
fn checkpoint_before_stair_step_seed_counts_observations() {
    let data = frame(&[Some(1.0), None, Some(3.0), None, Some(5.0), Some(9.0)]);
    let node = parse("ema:3").unwrap();
    let state = capture(&data, &node, 4, IndicatorOptions::default()).unwrap().unwrap();
    assert_eq!(state.at, 3);
    let (tail, point) = resume(&data, &node, &state, 4..6, 0);
    assert_eq!(point.at, 5);
    assert_eq!(float_bits(&tail), [Some(3.0f64.to_bits()), Some(6.0f64.to_bits())]);
}

#[test]
fn checkpoint_after_poison_continues_with_valid_nan() {
    let data = frame(&[Some(1.0), Some(3.0), Some(NAN), None, Some(8.0), Some(10.0)]);
    let node = parse("ema:2").unwrap();
    let state = capture(&data, &node, 3, IndicatorOptions::default()).unwrap().unwrap();
    let (tail, _) = resume(&data, &node, &state, 3..6, 0);
    let fresh = eval(&data, "ema:2");
    assert_same(&tail, &fresh.slice(3, 6).unwrap());
    assert!(!tail.is_valid(0));
    assert!(tail.is_valid(1) && tail.get_f64(1).is_nan());
    assert!(tail.is_valid(2) && tail.get_f64(2).is_nan());
}

#[test]
fn rolling_window_recovers_after_evicting_a_valid_nan() {
    let data = frame(&[Some(1.0), Some(2.0), Some(NAN), Some(4.0), Some(5.0)]);
    let node = parse("ma:2").unwrap();
    let state = capture(&data, &node, 3, IndicatorOptions::default()).unwrap().unwrap();
    let (tail, _) = resume(&data, &node, &state, 3..5, 0);
    assert!(tail.is_valid(0) && tail.get_f64(0).is_nan());
    assert_eq!(tail.numeric_scalar_at(1).unwrap(), Scalar::F64(4.5));
    assert_same(&tail, &eval(&data, "ma:2").slice(3, 5).unwrap());
}

#[test]
fn resume_across_gap_matches_validity_and_payload_bits() {
    let data = frame(&[Some(-0.0), Some(-0.0), None, Some(3.0), Some(NAN), Some(4.0)]);
    let node = parse("ema:2").unwrap();
    let state = capture(&data, &node, 2, IndicatorOptions::default()).unwrap().unwrap();
    let (tail, point) = resume(&data, &node, &state, 2..6, 0);
    let (single_gap, after_gap) = resume(&data, &node, &state, 2..3, 0);
    assert_eq!(after_gap.at, 2);
    assert_eq!(point.at, 5);
    assert!(!single_gap.is_valid(0));
    assert_same(&tail, &eval(&data, "ema:2").slice(2, 6).unwrap());
}

#[test]
fn replacing_the_last_row_matches_fresh_execution() {
    let node = directive("ema:2");
    let mut cached = LiveFrame::new(frame(&[Some(2.0), Some(4.0), Some(7.0)])).unwrap();
    install(&mut cached, &node, IndicatorOptions::default());
    cached.append_folded(&frame(&[Some(9.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    assert_eq!(cached.height(), 3);
    assert_same(cached.frame().column(CACHE).unwrap(), &eval(&frame(&[Some(2.0), Some(4.0), Some(9.0)]), "ema:2"));
}

#[test]
fn truncation_and_compaction_keep_absolute_anchors() {
    let values: Vec<_> = (1..=1600).map(|row| Some(f64::from(row))).collect();
    let raw = frame(&values);
    let data = checkpoints::with_origin(raw.clone(), 100);
    let mut cached = data.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let node = directive("ema:2");
    let opts = IndicatorOptions::default();
    let (full, _, _, _) = execute_with_states_and_anchors_in(&raw, &node, opts, &mut volas_core::MemoryBudget::host_default()).unwrap();
    install(&mut cached, &node, opts);
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(1023).is_some_and(|a| a.at == 1023));
    let mut retained = cached.slice_rows(500, 1300, &mut volas_core::MemoryBudget::host_default()).unwrap();
    retained.compact_to(500, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(retained.origin(), 900);
    let checkpoint = checkpoint_at_in(&retained, CACHE, 1023, &mut MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(checkpoint.at, 1023);
    let mut check_tail = retained.slice_rows(123, 124, &mut volas_core::MemoryBudget::host_default()).unwrap();
    check_tail.append_rows(&retained.data_slice(124, 125).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut check_tail);
    assert_same(&check_tail.frame().column(CACHE).unwrap().slice(1, 2).unwrap(), &full.slice(924, 925).unwrap());
}

#[test]
fn checkpoint_queries_rebind_without_publishing_anchors() {
    let end = ANCHOR_SPACING + 1;
    let at = ANCHOR_SPACING - 1;
    let mut cached = LiveFrame::new(frame(&vec![Some(2.0); end])).unwrap();
    let node = directive("ma:2");
    install(&mut cached, &node, IndicatorOptions::default());
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());

    let mut budget = MemoryBudget::host_default();
    cached.set_data_column_in("close", Column::i64(vec![2; end]), 0, &mut budget).unwrap();
    let retained = cached.retained_bytes();
    let (point, staged) = volas_directive::stage_checkpoint_at_in_budget(&cached, CACHE, at, &mut budget)
        .unwrap().unwrap();
    assert_eq!(staged.len(), 1);
    assert!(cached.proves_checkpoint(point.binding()));
    let actual = checkpoint_at_in(&cached, CACHE, at, &mut budget).unwrap().unwrap();
    assert_eq!(actual.binding(), point.binding());
    assert!(actual.binding().key.contains("int64"));
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());
    assert_eq!(cached.retained_bytes(), retained);

    cached.set_data_column_in("close", Column::f64(vec![2.0; end]), 0, &mut budget).unwrap();
    let (point, anchors) = volas_directive::stage_checkpoint_at_in_budget(&cached, CACHE, at, &mut budget)
        .unwrap().unwrap();
    assert!(cached.proves_checkpoint(point.binding()));
    assert!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).is_none());
    cached.keep_computed_anchors_in(CACHE, anchors, &mut budget).unwrap();
    assert_eq!(cached.computed_anchors_ref(CACHE).unwrap().nearest(at).unwrap().binding(), point.binding());
    assert!(budget.committed() >= cached.retained_bytes());
}

#[test]
fn stale_recompute_restarts_at_the_retained_origin_only_when_rewriting_from_zero() {
    let text = "close + 1.0";
    let options = IndicatorOptions::default();
    let original = checkpoints::with_origin(frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0)]), 90);
    let mut retained = checkpoints::retained(&original, 1);
    let node = volas_directive::bind_frame(&parse(text).unwrap(), &|name| original.frame().has_column(name))
        .unwrap();
    let reach = volas_directive::lookback::reach(&node);
    let binding_key = checkpoint_key(&node, |name| {
        original.frame().column(name).ok().map(Column::dtype)
    })
        .unwrap();
    let source_binding = original.checkpoint_binding(
        binding_key.clone(), options, original.origin(), original.origin() + original.height(),
    ).unwrap();
    let values = execute(original.frame(), &node, options).unwrap().slice(1, original.height())
        .unwrap();
    // Install the preserved range without keeping a lead so the stale column uses recompute_stale.
    retained.publish_computed_in(CACHE, CachePublication::Install {
        values, directive: node, reach, states: [None, None], anchors: Vec::new(),
        options, binding_key, source_binding: Some(source_binding),
    }, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(retained.origin(), 91);
    assert_eq!(retained.lead_rows(), 0);
    assert_eq!(retained.computed_since(CACHE), Some(90));

    retained.set_data_column_in("close", Column::f64(vec![2.0, 3.0, 5.0]), 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(retained.stale_computed_columns(Some(CACHE))[0].valid_rows, 2);
    refresh(&mut retained);
    assert_eq!(retained.computed_since(CACHE), Some(90));
    assert_same(retained.frame().column(CACHE).unwrap(), &eval(retained.frame(), text));

    retained.set_data_column_in("close", Column::f64(vec![9.0, 3.0, 5.0]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(retained.stale_computed_columns(Some(CACHE))[0].valid_rows, 0);
    refresh(&mut retained);
    assert_eq!(retained.computed_since(CACHE), Some(retained.origin()));
    assert_same(retained.frame().column(CACHE).unwrap(), &eval(retained.frame(), text));
}

#[test]
fn prepared_cache_refuses_changed_input_identity_or_generation() {
    let options = IndicatorOptions::default();
    let node = directive("close + 1.0");
    let mut changed_dtype =
        LiveFrame::new(DataFrame::new(vec!["close".into()], vec![Column::i64(Vec::new())], None).unwrap()).unwrap();
    let empty_live = LiveFrame::new(frame(&[])).unwrap();
    let prepared = PreparedCache::prepare_in(&empty_live, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(prepared.publish_in(&mut changed_dtype, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Value(_))));
    assert!(!changed_dtype.frame().has_column(CACHE));

    let mut revised = checkpoints::with_origin(frame(&[Some(2.0), Some(4.0), Some(7.0)]), 90);
    let prepared = PreparedCache::prepare_in(&revised, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    revised.set_data_column_in("close", Column::f64(vec![2.0, 4.0, 9.0]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let err = prepared.publish_in(&mut revised, &mut volas_core::MemoryBudget::host_default()).unwrap_err();
    assert!(matches!(err, VolasError::Value(message)
        if message == "computed publication does not match its source"));
    assert!(!revised.frame().has_column(CACHE));
    install(&mut revised, &node, options);
    assert_same(revised.frame().column(CACHE).unwrap(), &eval(revised.frame(), "close + 1.0"));
}

#[test]
fn shadows_and_options_do_not_reuse_an_unrelated_declaration() {
    let mut shadow = frame(&[Some(1.0), Some(4.0), Some(6.0)]);
    shadow.set_column("ema", Column::f64(vec![7.0, 8.0, 9.0])).unwrap();
    let (values, after, before) =
        execute_with_states(&shadow, &parse("ema").unwrap(), IndicatorOptions::default()).unwrap();
    assert_same(&values, shadow.column("ema").unwrap());
    assert!(after.is_none() && before.is_none());

    let node = directive("ma:2");
    let mut data = LiveFrame::new(frame(&[Some(1.0), Some(2.0), Some(NAN), Some(4.0)])).unwrap();
    install(&mut data, &node, IndicatorOptions::default());
    let before = float_bits(data.frame().column(CACHE).unwrap());
    let clean = frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
    let recursion = parse("ema:2").unwrap();
    let checkpoint = capture(&clean, &recursion, 3, IndicatorOptions::default()).unwrap().unwrap();
    assert!(checkpoint.state.is_some());
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let mut budget = MemoryBudget::host_default();
    assert!(execute_resume(&clean, &recursion, &checkpoint, 3..4, 0, omit, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);
    let temporary = execute(data.frame(), &node, omit).unwrap();
    assert_eq!(temporary.numeric_scalar_at(3).unwrap(), Scalar::F64(3.0));
    assert_ne!(before, float_bits(&temporary));
    assert_eq!(before, float_bits(data.frame().column(CACHE).unwrap()));

    let prepared = PreparedCache::prepare_in(&data, &node, "other_average", 0, omit, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_folded(&frame(&[Some(8.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(prepared.publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Value(_))));
    assert!(!data.frame().has_column("other_average"));
}

#[test]
fn raise_leaves_cache_values_endpoints_and_anchors_unchanged() {
    let node = directive("ema:2");
    let values: Vec<_> = (1..=600).map(|row| Some(f64::from(row))).collect();
    let mut cached = LiveFrame::new(frame(&values)).unwrap();
    let opts = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    install(&mut cached, &node, opts);
    cached.append_rows(&frame(&[Some(10.0), Some(NAN), Some(12.0)]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let values_before = float_bits(cached.frame().column(CACHE).unwrap());
    let states_before = cached.continuation().unwrap().computed;
    let anchor_before = cached.computed_anchors_ref(CACHE).unwrap().nearest(599).unwrap();
    let (published, result) =
        cached.refresh_cached_reporting(Some(CACHE), &mut volas_core::MemoryBudget::host_default());
    assert!(!published);
    assert!(matches!(result, Err(VolasError::Value(_))));
    assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), values_before);
    let states_after = cached.continuation().unwrap().computed;
    for (after, before) in states_after.iter().zip(&states_before) {
        assert_eq!(after.valid_rows, before.valid_rows);
        for (after, before) in [(&after.state, &before.state), (&after.state_before_last, &before.state_before_last)] {
            assert_eq!(after.as_ref().map(|state| &state.binding), before.as_ref().map(|state| &state.binding));
            assert_eq!(after.as_ref().map(|state| words_bits(&state.words)), before.as_ref().map(|state| words_bits(&state.words)));
        }
    }
    let anchor_after = cached.computed_anchors_ref(CACHE).unwrap().nearest(599).unwrap();
    assert_eq!(anchor_before.at, anchor_after.at);
    assert_eq!(words_bits(anchor_before.state.as_deref().unwrap()), words_bits(anchor_after.state.as_deref().unwrap()));
}

#[test]
fn forming_nan_revision_does_not_poison_the_last_closed_state() {
    let node = directive("ema:2");
    let mut cached = LiveFrame::new(frame(&[Some(2.0), Some(4.0), Some(6.0)])).unwrap();
    install(&mut cached, &node, IndicatorOptions::default());
    let closed = cached.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
    cached.append_folded(&frame(&[Some(NAN)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    assert!(cached.frame().column(CACHE).unwrap().is_valid(2));
    assert!(cached.frame().column(CACHE).unwrap().get_f64(2).is_nan());
    let after_nan = cached.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
    assert_eq!(words_bits(&closed.words), words_bits(&after_nan.words));
    cached.append_folded(&frame(&[Some(9.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    assert_same(cached.frame().column(CACHE).unwrap(), &eval(&frame(&[Some(2.0), Some(4.0), Some(9.0)]), "ema:2"));
}

#[test]
fn only_the_same_source_prefix_can_continue_or_publish() {
    let options = IndicatorOptions::default();
    let node = directive("ema:2");
    let source = LiveFrame::new(frame(&[Some(2.0), Some(4.0), Some(6.0)])).unwrap();
    let captured = capture(source.frame(), &node, 3, options).unwrap().unwrap();
    assert_eq!(captured.binding().phase, CheckpointPhase::Forming);
    let mut same = source.frame().clone();
    let mut other = LiveFrame::new(frame(&[Some(2.0), Some(4.0), Some(7.0)])).unwrap();
    let prepared = PreparedCache::prepare_in(&source, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(prepared.publish_in(&mut other, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Value(_))));
    assert!(!other.frame().has_column(CACHE));

    let new = frame(&[Some(8.0)]);
    same.append(&new).unwrap();
    let (value, next) = resume(&same, &node, &captured, 3..4, 0);
    assert_same(&value, &eval(&same, "ema:2").slice(3, 4).unwrap());
    assert_eq!(next.binding().covered, 0..4);
    let mut same_live = source.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    same_live.append_rows(&new, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let captured_live = checkpoints::rebind(&source, &node, captured.clone());
    assert!(same_live.proves_checkpoint(captured_live.binding()));
    other.append_rows(&new, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!other.proves_checkpoint(captured_live.binding()));

    let mut revised = source.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    revised.append_folded(&frame(&[Some(9.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    revised.append_rows(&new, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!revised.proves_checkpoint(captured_live.binding()));
    let closed = capture(source.frame(), &node, 2, options).unwrap().unwrap();
    let closed_live = checkpoints::rebind(&source, &node, closed.clone());
    assert!(revised.proves_checkpoint(closed_live.binding()));
    let (tail, _) = resume(revised.frame(), &node, &closed, 2..4, 0);
    assert_same(&tail, &eval(revised.frame(), "ema:2").slice(2, 4).unwrap());
}

#[test]
fn raw_and_typed_checkpoints_agree_and_reject_wrong_records() {
    use volas_directive::exec::{checkpoint_key, validate_checkpoint_record, validate_state_record_by};
    let options = IndicatorOptions::default();
    let data = frame(&[Some(1.0), None, Some(3.0), Some(5.0), Some(NAN)]);
    let live = LiveFrame::new(data.clone()).unwrap();
    let node = volas_directive::bind_frame(&parse("ema:3").unwrap(), &|name| data.has_column(name)).unwrap();
    let state = capture(&data, &node, 2, options).unwrap().unwrap();
    let key = checkpoint_key(&node, |name| data.column(name).ok().map(Column::dtype)).unwrap();
    assert_eq!(state.binding().key, key);

    let raw = Checkpoint::with_raw_in(
        state.binding().clone(), vec![("close".into(), data.column("close").unwrap().slice(0, 2).unwrap())], &mut volas_core::MemoryBudget::host_default()).unwrap();
    validate_checkpoint_record(&node, &key, options, 0, &raw).unwrap();
    let (raw_values, raw_end) = resume(&data, &node, &raw, 2..5, 0);
    let (state_values, state_end) = resume(&data, &node, &state, 2..5, 0);
    assert_same(&raw_values, &state_values);
    assert_eq!(raw_end.binding(), state_end.binding());
    assert_eq!(words_bits(raw_end.state.as_deref().unwrap()), words_bits(state_end.state.as_deref().unwrap()));

    let words = state.state.as_deref().unwrap();
    validate_state_record_by(&node, &key, options, 0, state.binding(), words.len(), |i| {
        words[i]
    }).unwrap();
    assert!(validate_state_record_by(&node, &key, options, 0, state.binding(), words.len(),
        |i| {
            if i == 0 { 0.0 } else { words[i]
            }
        }).is_err());
    let wrong_end = live.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    assert!(validate_state_record_by(&node, &key, options, 0, &wrong_end, words.len(), |i| words[i]).is_err());
    let wrong_dtype = Checkpoint::with_raw_in(state.binding().clone(), vec![("close".into(), Column::i64(vec![1, 2]))], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(validate_checkpoint_record(&node, &key, options, 0, &wrong_dtype).is_err());

    let mut budget = MemoryBudget::host_default();
    assert!(execute_resume(&data, &parse("ema:2").unwrap(), &state, 2..5, 0, options, &mut budget).unwrap().is_none());
    assert!(execute_resume(&data, &node, &state, 2..5, 1, options, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn mixed_clock_chain_preserves_nullable_output_across_resume_and_forming_replacement() {
    use volas_compute::Clock;
    let options = IndicatorOptions { recursive_clock: Clock::Positions, window_clock: Clock::Observations,
        ..IndicatorOptions::default() };
    let text = "ma:2@(ema:2)";
    let node = directive(text);
    let values = [Some(1.0), Some(2.0), None, Some(5.0), Some(6.0), None, Some(8.0),
        Some(9.0), Some(10.0), Some(11.0), None, Some(13.0)];
    let data = frame(&values);
    let full = execute(&data, &node, options).unwrap();
    let state = capture(&data, &node, 2, options).unwrap().unwrap();
    let mut budget = MemoryBudget::host_default();
    let (tail, point) = execute_resume(&data, &node, &state, 2..values.len(), 0, options, &mut budget)
        .unwrap().unwrap();
    assert_same(&tail, &full.slice(2, values.len()).unwrap());
    assert_eq!(point.binding().covered, 0..values.len());

    let mut cached = LiveFrame::new(data.slice_data(0, 10).unwrap()).unwrap();
    install(&mut cached, &node, options);
    assert_eq!(cached.computed_options(CACHE), Some(options));
    for value in &values[10..] {
        cached.append_rows(&frame(&[*value]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        refresh(&mut cached);
    }
    assert_same(cached.frame().column(CACHE).unwrap(), &full);
    cached.append_folded(&frame(&[Some(15.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    let revised = execute(cached.frame(), &node, options).unwrap();
    assert_same(cached.frame().column(CACHE).unwrap(), &revised);
}

#[test]
fn mavp_carries_an_unselected_stage_through_a_head_cut() {
    use volas_compute::Clock;
    let options = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let make = |prices: Vec<f64>, periods: Vec<f64>| {
        DataFrame::new(
        vec!["close".into(), "periods".into()], vec![Column::f64(prices), Column::f64(periods)], None,
    ).unwrap()
    };
    let raw = make(
        vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 19.0, 27.0],
        vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, f64::INFINITY, f64::NEG_INFINITY, NAN],
    );
    let data = checkpoints::with_origin(raw.clone(), 30);
    let node = directive("mavp:2,4,1@close,periods");
    let mut prefix = data.slice_rows(0, 6, &mut volas_core::MemoryBudget::host_default()).unwrap();
    install(&mut prefix, &node, options);
    let mut retained = prefix.slice_rows(6, 6, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(retained.origin(), 36);
    retained
        .append_rows(&raw.slice_data(6, 9).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut retained);
    let full = execute(&raw, &node, options).unwrap();
    let tail = retained.frame().column(CACHE).unwrap();
    assert_same(tail, &full.slice(6, 9).unwrap());
    assert!(tail.is_valid(2) && tail.get_f64(2).is_nan());
    let point = volas_directive::exec::checkpoint_cached(
        &retained,
        CACHE,
        &mut volas_core::MemoryBudget::host_default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(point.at, 38);
}

#[test]
fn bitmap_ring_rolls_back_the_entire_chain_on_invalid_candidate() {
    use volas_compute::Clock;
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, window_clock: Clock::Positions,
        ..IndicatorOptions::default() };
    let mut cached = LiveFrame::new(frame(&(0..96).map(|row| {
                if row == 54 { None } else { Some(f64::from(row)) }
            }).collect::<Vec<_>>())).unwrap();
    let node = directive("ema:2@(ma:35)");
    install(&mut cached, &node, options);
    cached.append_rows(&frame(&[Some(96.0)]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    let before = cached.computed_state_binding(CACHE, true).unwrap().clone();
    cached.append_folded(&frame(&[Some(NAN)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let values = float_bits(cached.frame().column(CACHE).unwrap());
    let endpoint = cached.computed_state_binding(CACHE, false).cloned();
    let (published, error) =
        cached.refresh_cached_reporting(Some(CACHE), &mut volas_core::MemoryBudget::host_default());
    assert!(!published && matches!(error, Err(VolasError::Value(_))));
    assert_eq!(cached.computed_state_binding(CACHE, false), endpoint.as_ref());
    assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), values);
    assert!(cached.proves_checkpoint(&before));
    cached.append_folded(&frame(&[Some(98.0)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    refresh(&mut cached);
    assert_same(cached.frame().column(CACHE).unwrap(), &execute(cached.frame(), &node, options).unwrap());
}

#[test]
fn every_generic_average_uses_the_same_math_for_full_and_resume() {
    use volas_compute::Clock;
    let values = (0..128).map(|row| (row != 17 && row != 79).then(|| 12.0 + (f64::from(row) * 0.35).sin())).collect::<Vec<_>>();
    let data = frame(&values);
    for matype in 0..=8 {
        for clock in [Clock::Observations, Clock::Positions] {
            if matype == 7 && clock == Clock::Positions { continue; }
            let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
            let node = directive(&format!("ma:4,{matype}"));
            let full = execute(&data, &node, options).unwrap();
            for cut in [1, 4, 32, 105] {
                let point = capture(&data, &node, cut, options).unwrap().unwrap();
                let (tail, next) = execute_resume(&data, &node, &point, cut..values.len(), 0, options,
                    &mut MemoryBudget::host_default()).unwrap().unwrap();
                assert_same(&tail, &full.slice(cut, values.len()).unwrap());
                assert_eq!(next.binding().covered, 0..128);
            }
        }
    }
}

fn install_for_step(data: &mut LiveFrame, text: &str, options: IndicatorOptions) -> Ast {
    let node = volas_directive::bind_frame(&parse(text).unwrap(), &|name| data.frame().has_column(name)).unwrap();
    install(data, &node, options);
    node
}

fn advance_one(data: &mut LiveFrame, node: &Ast) -> volas_core::Result<Option<Scalar>> {
    let position = (data.height() - 1, data.origin());
    volas_directive::advance_cached_in_budget(data, CACHE, node, position, None, &mut volas_core::MemoryBudget::host_default())
}

fn assert_cache_endpoints(data: &LiveFrame, node: &Ast, options: IndicatorOptions) {
    let mut fresh = checkpoints::with_origin(data.data_frame().unwrap().into_owned(), data.origin());
    install(&mut fresh, node, options);
    assert_same(data.frame().column(CACHE).unwrap(), fresh.frame().column(CACHE).unwrap());
    let saved = data.continuation().unwrap();
    let expected = fresh.continuation().unwrap();
    let cache = &saved.computed[0];
    let want = &expected.computed[0];
    assert_eq!(words_bits(&cache.state.as_ref().unwrap().words), words_bits(&want.state.as_ref().unwrap().words));
    assert_eq!(words_bits(&cache.state_before_last.as_ref().unwrap().words), words_bits(&want.state_before_last.as_ref().unwrap().words));
}

#[test]
fn multi_ring_chain_publishes_and_restores_both_endpoints() {
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let mut data = checkpoints::with_origin(frame(&(0..40).map(|row| Some(f64::from(row))).collect::<Vec<_>>()), 70);
    let node = install_for_step(&mut data, "ema:2@((ma:3) + (wma:4@(close - close)))", options);
    for value in [Some(41.0), None, Some(43.0)] {
        data.append_rows(&frame(&[value]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(advance_one(&mut data, &node).unwrap().is_some());
        assert!(data.computed_resume_state(CACHE).is_none());
        assert_cache_endpoints(&data, &node, options);
    }

    data.append_rows(&frame(&[Some(f64::INFINITY)]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let words = data.copy_computed_checkpoint_words_in(CACHE, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    let before = data.computed_state_binding(CACHE, true).unwrap().clone();
    let outputs = float_bits(data.frame().column(CACHE).unwrap());
    assert!(matches!(advance_one(&mut data, &node), Err(VolasError::Value(_))));
    assert_eq!(words_bits(&data.copy_computed_checkpoint_words_in(CACHE, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap()), words_bits(&words));
    assert_eq!(data.computed_state_binding(CACHE, true), Some(&before));
    assert_eq!(float_bits(data.frame().column(CACHE).unwrap()), outputs);

    for value in [44.0, 45.0] {
        data.append_folded(&frame(&[Some(value)]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(advance_one(&mut data, &node).unwrap().is_some());
        assert_cache_endpoints(&data, &node, options);
    }
}

#[test]
fn covered_mavp_and_mixed_ppo_advance_with_their_own_storage() {
    use volas_compute::ring::RingLayout;
    use volas_compute::Clock;

    let options = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let max = RingLayout::INLINE_NODES + 4;
    let mavp_frame = |prices: Vec<f64>, periods: Vec<f64>| {
        DataFrame::new(vec!["close".into(), "periods".into()],
            vec![Column::f64(prices), Column::f64(periods)], None).unwrap()
    };
    let rows = max + 5;
    let mut mavp = LiveFrame::new(mavp_frame((0..rows).map(|row| (row % 7) as f64 + 1.0).collect(), vec![1.0; rows])).unwrap();
    let node = install_for_step(&mut mavp, &format!("mavp:1,{max},1@close,periods"), options);
    for (price, period) in [(19.0, f64::INFINITY), (7.0, f64::NEG_INFINITY), (13.0, 4.5)] {
        mavp.append_rows(&mavp_frame(vec![price], vec![period]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(advance_one(&mut mavp, &node).unwrap().is_some());
        assert!(mavp.computed_resume_state(CACHE).is_some());
        assert_cache_endpoints(&mavp, &node, options);
    }

    let mut ppo = LiveFrame::new(frame(&(0..16).map(|row| Some(10.0 + f64::from(row % 7))).collect::<Vec<_>>())).unwrap();
    let node = install_for_step(&mut ppo, "ppo:1,4,3", options);
    for value in [None, Some(23.0), Some(NAN), Some(19.0)] {
        ppo.append_rows(&frame(&[value]), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(advance_one(&mut ppo, &node).unwrap().is_some());
        assert!(ppo.computed_resume_state(CACHE).is_none());
        assert_cache_endpoints(&ppo, &node, options);
    }
}

// Keep these cases in this test target under their existing libtest names.
include!("na_model_continuation/nullable_indicators.rs");

#[test]
fn six_comparisons_distinguish_nan_from_na() {
    let data = frame(&[Some(1.0), Some(NAN), None]);
    for (op, expected) in [
        ("<", [Some(false), Some(false), None]),
        ("<=", [Some(true), Some(false), None]),
        ("==", [Some(true), Some(false), None]),
        ("!=", [Some(false), Some(true), None]),
        (">=", [Some(true), Some(false), None]),
        (">", [Some(false), Some(false), None]),
    ] {
        assert_eq!(bools(&eval(&data, &format!("close {op} close"))), expected, "{op}");
    }
}

#[test]
fn increase_uses_exact_integers_and_nullable_kleene_runs() {
    let large = 1i64 << 53;
    let data = DataFrame::new(vec!["close".into()], vec![Column::i64_from_options([
        Some(large), Some(large + 1), Some(large), None, Some(20), Some(21), Some(22),
    ])], None).unwrap();
    // Default observation clock skips NA rows for pairing and emits NA on NA rows.
    assert_eq!(bools(&eval(&data, "increase:1")), [
        None, Some(true), Some(false), None, Some(false), Some(true), Some(true),
    ]);
    assert_eq!(bools(&eval(&data, "increase:2")), [
        None, None, Some(false), None, Some(false), Some(false), Some(true),
    ]);
    // Positional clock keeps positional pairing and Kleene AND across NA rows.
    let rows_clock = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    assert_eq!(bools(&execute(&data, &parse("increase:1").unwrap(), rows_clock).unwrap()), [
        None, Some(true), Some(false), None, None, Some(true), Some(true),
    ]);
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), rows_clock).unwrap()), [
        None, None, Some(false), Some(false), None, None, Some(true),
    ]);
    let floats = frame(&[Some(1.0), Some(NAN), Some(2.0), Some(1.0)]);
    assert_eq!(bools(&eval(&floats, "increase:1,-1")), [None, Some(false), Some(false), Some(true)]);
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
    assert_eq!(bools(&execute(&floats, &parse("increase:1,-1").unwrap(), omit).unwrap()), [
        None, None, Some(false), Some(true),
    ]);
    let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
    assert!(matches!(
        execute(&floats, &parse("increase:1,-1").unwrap(), raise),
        Err(VolasError::Value(_))
    ));
}

#[test]
fn increase_follows_window_basis_rows_vs_observations() {
    let data = frame(&[Some(1.0), Some(2.0), None, Some(3.0), Some(4.0)]);
    let obs = IndicatorOptions { window_clock: volas_compute::Clock::Observations, ..Default::default() };
    let rows = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), obs).unwrap()), [
        None, None, None, Some(true), Some(true),
    ]);
    assert_eq!(bools(&execute(&data, &parse("increase:2").unwrap(), rows).unwrap()), [
        None, None, None, None, None,
    ]);
    // Verify live refresh respects window_basis for increase as well.
    for (options, expected) in [
        (obs, [None, None, None, Some(true), Some(true)]),
        (rows, [None, None, None, None, None]),
    ] {
        let mut live = LiveFrame::new(data.slice_data(0, 3).unwrap()).unwrap();
        install(&mut live, &parse("increase:2").unwrap(), options);
        for row in 3..data.height() {
            live.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            refresh(&mut live);
        }
        assert_eq!(bools(live.frame().column(CACHE).unwrap()), expected, "{options:?}");
    }
}

#[test]
fn hot_arithmetic_skips_unpaired_integers_and_propagates_core_errors() {
    let large = (1i64 << 53) + 1;
    let data = DataFrame::new(
        vec!["left".into(), "right".into()],
        vec![Column::i64(vec![1, 2, large, large]), Column::i64_from_options([Some(1), Some(2), None, Some(3)])],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let text = "ema:2@(left + right)";
    let mut cached = LiveFrame::new(data.slice_data(0, 2).unwrap()).unwrap();
    let node = install_for_step(&mut cached, text, options);
    let good = data.slice_data(0, 3).unwrap();
    assert_eq!(float_bits(&execute(&good, &node, options).unwrap()), [None, Some(3.0f64.to_bits()), None]);
    cached.append_rows(&data.slice_data(2, 3).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(matches!(advance_one(&mut cached, &node).unwrap(), Some(Scalar::NA(volas_core::DType::F64))));
    let mut saved = cached.computed_state_binding(CACHE, false).unwrap().clone();
    assert_eq!(saved.phase, CheckpointPhase::Forming);
    cached.append_rows(&data.slice_data(3, 4).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    saved.phase = CheckpointPhase::Closed;
    let err = advance_one(&mut cached, &node).unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)));
    assert_eq!(err, execute(&data, &node, options).unwrap_err());
    assert_eq!(cached.computed_state_binding(CACHE, false), Some(&saved));

    let negatives = DataFrame::new(vec!["left".into()], vec![Column::i64(vec![1, 2, i64::MIN])], None).unwrap();
    let mut cached = LiveFrame::new(negatives.slice_data(0, 2).unwrap()).unwrap();
    let node = install_for_step(&mut cached, "ema:2@(-left)", options);
    cached.append_rows(&negatives.slice_data(2, 3).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let err = advance_one(&mut cached, &node).unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)));
    assert_eq!(err, execute(&negatives, &node, options).unwrap_err());
}

#[test]
fn indicator_raise_reports_the_same_absolute_row_after_a_head_cut() {
    let raw = frame(&[Some(1.0), Some(2.0), Some(3.0), Some(NAN)]);
    let data = checkpoints::with_origin(raw.clone(), 120);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let node = directive("macd:2,3");
    let mut prefix = data.slice_rows(0, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    install(&mut prefix, &node, options);
    let retained = checkpoints::retained(&data, 2);
    let full_error = data
        .execute_from(data.frame(), 0, &node, options, 0)
        .unwrap_err();
    let slice_error = retained
        .execute_from(retained.frame(), 0, &node, options, 0)
        .unwrap_err();
    let mut head_cut = prefix.slice_rows(2, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(head_cut.origin(), 122);
    head_cut.append_rows(retained.frame(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let range_res =
        head_cut.refresh_cached(Some(CACHE), &mut volas_core::MemoryBudget::host_default());
    let range_error = range_res.unwrap_err();
    assert!(matches!(&full_error, VolasError::Value(message) if message.ends_with("at row 123")));
    assert_eq!(full_error, slice_error);
    assert_eq!(full_error, range_error);
}

#[test]
fn overflowing_lag_operand_reports_the_failing_absolute_step() {
    let raw = DataFrame::new(
        vec!["close".into()], vec![Column::i64(vec![1, i64::MAX, 3, 4])], None,
    ).unwrap();
    let data = checkpoints::with_origin(raw, 120);
    let options = IndicatorOptions::default();
    let node = directive("mom:2");
    let mut prefix = data.slice_rows(0, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    install(&mut prefix, &node, options);
    let retained = checkpoints::retained(&data, 3);
    let full = data
        .execute_from(data.frame(), 0, &node, options, 0)
        .unwrap_err();
    let mut head_cut = prefix.slice_rows(3, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(head_cut.origin(), 123);
    head_cut.append_rows(retained.frame(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let resumed_res =
        head_cut.refresh_cached(Some(CACHE), &mut volas_core::MemoryBudget::host_default());
    let resumed = resumed_res.unwrap_err();
    assert!(matches!(&full, VolasError::PrecisionLoss(message) if message.ends_with("at row 123")));
    assert_eq!(full, resumed);
}

#[test]
fn non_default_cache_endpoint_keeps_its_published_binding() {
    let mut data = checkpoints::with_origin(frame(&[Some(1.0), Some(NAN), Some(3.0), Some(5.0)]), 18);
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit, recursive_clock: volas_compute::Clock::Positions,
        ..IndicatorOptions::default()
    };
    let node = directive("ema:2");
    install(&mut data, &node, options);
    let point = volas_directive::exec::checkpoint_cached(
        &data,
        CACHE,
        &mut volas_core::MemoryBudget::host_default(),
    )
    .unwrap()
    .unwrap();
    let binding = data.computed_state_binding(CACHE, false).unwrap();
    assert_eq!(point.binding(), binding);
    assert_eq!(point.binding().options, options);
    assert_eq!(point.binding().covered, 18..22);
    assert_eq!(point.at, 21);
}

#[test]
fn resume_rejects_ranges_past_the_frame() {
    let data = frame(&[Some(1.0), Some(2.0), Some(3.0)]);
    let node = directive("ema:2");
    let options = IndicatorOptions::default();
    let state = capture(&data, &node, 2, options).unwrap().unwrap();
    let mut budget = MemoryBudget::host_default();
    let before = budget.remaining();
    for rows in [2..4, Range { start: 4, end: 2 }] {
        assert!(matches!(execute_resume(&data, &node, &state, rows, 0, options, &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.remaining(), before);
    }
}

#[test]
fn unsupported_recursive_clock_is_a_value_error_on_batch_and_cache_paths() {
    let data = frame(&[Some(1.0), None, Some(2.0), Some(3.0)]);
    let live = LiveFrame::new(data.clone()).unwrap();
    let options = IndicatorOptions { recursive_clock: volas_compute::Clock::Positions, ..IndicatorOptions::default() };
    for text in ["trix:2", "ht_dcperiod", "ma:3,7"] {
        let node = directive(text);
        let error = execute(&data, &node, options).unwrap_err();
        assert!(matches!(error, VolasError::Directive(_)));
        assert!(error.to_string().contains("recursive_clock=positions"));
        assert!(matches!(PreparedCache::prepare_in(&live, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Directive(_))));
    }
}

#[test]
fn statistical_windows_follow_window_clock_for_direct_and_derived_inputs() {
    let data = frame(&[Some(1.0), None, Some(5.0), Some(9.0)]);
    let expected_obs = [None, None, Some(3.0f64.to_bits()), Some(7.0f64.to_bits())];
    let expected_pos = [None, None, None, Some(7.0f64.to_bits())];
    let pos = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..IndicatorOptions::default() };
    for text in ["median:2", "median:2@(close + 0.)"] {
        let node = directive(text);
        let obs_col = eval(&data, text);
        assert_eq!(float_bits(&obs_col), expected_obs, "{text} default observations");
        let pos_col = execute(&data, &node, pos).unwrap();
        assert_eq!(float_bits(&pos_col), expected_pos, "{text} positions");
    }
}
