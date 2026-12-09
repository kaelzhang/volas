use std::ops::Range;
use std::sync::Arc;

use volas_core::dataframe::{CachePublication, ANCHOR_SPACING};
use volas_core::{
    Checkpoint, Column, DataFrame, IndicatorOptions, MemoryBudget, NanPolicy, Scalar, Validity,
    VolasError,
};
use volas_directive::exec::{capture, checkpoint_key, execute_resume, execute_with_states, execute_with_states_and_anchors};
use volas_directive::frame_runtime::{refresh_cached, PreparedCache};
use volas_directive::{checkpoint_at, execute, parse, Ast, Replayer};

const CACHE: &str = "average";
const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

fn directive(text: &str) -> Arc<Ast> {
    Arc::new((*parse(text).unwrap()).clone())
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

fn retained_with_source_proof(data: &DataFrame, start: usize) -> DataFrame {
    let cut = data.slice_data(start, data.height()).unwrap();
    let mut continuation = data.continuation().unwrap();
    continuation.origin = cut.origin();
    DataFrame::new(cut.names().to_vec(), cut.columns().to_vec(), Some(cut.index().as_ref().clone()))
        .unwrap().with_continuation(continuation, |_| unreachable!("raw frame"), |_, _| false)
        .unwrap()
}

fn install(frame: &mut DataFrame, node: &Arc<Ast>, options: IndicatorOptions) {
    PreparedCache::prepare(frame, node, CACHE, 0, options)
        .unwrap().publish(frame).unwrap();
}

fn refresh(frame: &mut DataFrame) {
    let (published, result) = refresh_cached(frame, Some(CACHE), None);
    result.unwrap();
    assert!(published);
}

#[test]
fn observation_ring_checkpoints_retain_gapped_inputs_at_absolute_positions() {
    let rows = 36;
    let columns = (0..4).map(|slot| {
        let valid = Validity::from_valid_iter(rows, (0..rows).map(|row| {
            !matches!(row, 9..=12 | 20..=22) && (row + slot) % 11 != 3
        })).unwrap();
        Column::f64_with((0..rows).map(|row| {
            50.0 + (row * (slot + 3) % 19) as f64 / 8.0 + slot as f64
        }).collect(), valid).unwrap()
    }).collect();
    let data = DataFrame::new(["open", "high", "low", "close"].map(str::to_owned).into(), columns, None)
        .unwrap().with_origin(200).unwrap();
    let options = IndicatorOptions::default();
    for text in ["cci:3", "relative_vigor:3", "relative_vigor.signal:3", "hhv:3", "change:3"] {
        let node = parse(text).unwrap();
        let full = execute(&data, &node, options).unwrap();
        for cut in [13, 21, 29] {
            let point = capture(&data, &node, cut, options).unwrap().unwrap();
            assert!(point.state.is_some() && point.raw.is_empty(), "{text} at {cut}");
            let tail = retained_with_source_proof(&data, cut);
            let (values, end) = resume(&tail, &node, &point, 0..tail.height(), data.origin());
            assert_same(&values, &full.slice(cut, rows).unwrap());
            assert_eq!(end.binding().covered, 200..236, "{text} at {cut}");
            let expected = capture(&data, &node, rows, options).unwrap().unwrap();
            assert_eq!(words_bits(end.state.as_deref().unwrap()), words_bits(expected.state.as_deref().unwrap()));
        }
    }
}

#[test]
fn hhv_compares_wide_integer_observations_before_projecting_the_maximum() {
    let low = -(1_i64 << 53) - 1;
    let data = DataFrame::new(vec!["high".into()], vec![Column::i64_from_options([
        Some(low), None, Some(low + 1), Some(low), Some(8),
    ])], None).unwrap();
    let node = parse("hhv:2").unwrap();
    let options = IndicatorOptions::default();
    let expected = [None, None, Some((low + 1) as f64), Some((low + 1) as f64), Some(8.0)];
    let (values, after, before) = execute_with_states(&data, &node, options).unwrap();
    assert_eq!(float_bits(&values), expected.map(|value| value.map(f64::to_bits)));
    assert!(after.is_none() && before.is_none());
    assert_same(&values, &execute(&data, &node, options).unwrap());
}

#[test]
fn mavp_cache_keeps_covered_endpoints_through_the_warmup_boundary() {
    let data = DataFrame::new(vec!["close".into(), "periods".into()], vec![
        Column::f64((1..=19).map(f64::from).collect()), Column::f64(vec![3.0; 19]),
    ], None).unwrap();
    let node = directive("mavp:2,16,1@close,periods");
    let options = IndicatorOptions::default();
    let batch = execute(&data, &node, options).unwrap();
    let mut cached = data.slice_data(0, 10).unwrap();
    install(&mut cached, &node, options);
    for end in 11..=data.height() {
        cached.append(&data.slice_data(end - 1, end).unwrap()).unwrap();
        refresh(&mut cached);
        assert_same(cached.column(CACHE).unwrap(), &batch.slice(0, end).unwrap());
        let (_, endpoints) = cached.computed_tail(CACHE, end - 1).unwrap();
        let (_, after, before, _) =
            volas_directive::exec::execute_for_cache(&data.slice_data(0, end).unwrap(), &node, options).unwrap();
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
    let data = frame(&[Some(1.0), None, Some(3.0), None, Some(5.0), Some(9.0)]).with_origin(70).unwrap();
    let node = parse("ema:3").unwrap();
    let state = capture(&data, &node, 4, IndicatorOptions::default()).unwrap().unwrap();
    assert_eq!(state.at, 73);
    let (tail, point) = resume(&data, &node, &state, 4..6, 70);
    assert_eq!(point.at, 75);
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
    let mut cached = frame(&[Some(2.0), Some(4.0), Some(7.0)]);
    install(&mut cached, &node, IndicatorOptions::default());
    cached.replace_last_row(&frame(&[Some(9.0)]), 0).unwrap();
    refresh(&mut cached);
    assert_eq!(cached.height(), 3);
    assert_same(cached.column(CACHE).unwrap(), &eval(&frame(&[Some(2.0), Some(4.0), Some(9.0)]), "ema:2"));
}

#[test]
fn truncation_and_compaction_keep_absolute_anchors() {
    let values: Vec<_> = (1..=1600).map(|row| Some(f64::from(row))).collect();
    let data = frame(&values).with_origin(100).unwrap();
    let mut cached = data.clone();
    let node = directive("ema:2");
    let opts = IndicatorOptions::default();
    let (full, _, _, anchors) = execute_with_states_and_anchors(&data, &node, opts).unwrap();
    assert!(anchors.iter().any(|anchor| anchor.at == 1023));
    install(&mut cached, &node, opts);
    let mut retained = cached.rows(500, 1300, &Replayer).unwrap();
    retained.compact_tail(500, &Replayer).unwrap();
    assert_eq!(retained.origin(), 900);
    let checkpoint = checkpoint_at(&retained, CACHE, 1023).unwrap().unwrap();
    assert_eq!(checkpoint.at, 1023);
    let (one, _) = resume(&retained, &node, &checkpoint, 124..125, 100);
    assert_same(&one, &full.slice(924, 925).unwrap());
}

#[test]
fn replay_checks_the_binding_before_publishing_shared_anchors() {
    let end = ANCHOR_SPACING + 1;
    let at = ANCHOR_SPACING - 1;
    let mut cached = frame(&vec![Some(2.0); end]);
    let node = directive("ma:2");
    install(&mut cached, &node, IndicatorOptions::default());
    let shared = cached.computed_anchors(CACHE).unwrap();
    assert!(shared.nearest(at).is_none());

    cached.set_column("close", Column::i64(vec![2; end])).unwrap();
    let (point, staged) = volas_directive::stage_checkpoint_at(&cached, CACHE, at)
        .unwrap().unwrap();
    assert_eq!(staged.len(), 1);
    assert!(cached.proves_checkpoint(point.binding()));
    let err = checkpoint_at(&cached, CACHE, at).unwrap_err();
    assert!(matches!(err, VolasError::Value(message)
        if message == "checkpoint does not match the computed column or its source"));
    assert!(shared.nearest(at).is_none());

    cached.set_column("close", Column::f64(vec![2.0; end])).unwrap();
    let point = checkpoint_at(&cached, CACHE, at).unwrap().unwrap();
    assert!(cached.proves_checkpoint(point.binding()));
    assert_eq!(shared.nearest(at).unwrap().binding(), point.binding());
}

#[test]
fn stale_recompute_restarts_at_the_retained_origin_only_when_rewriting_from_zero() {
    let text = "close + 1.0";
    let options = IndicatorOptions::default();
    let original = frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0)])
        .with_origin(90).unwrap();
    let mut retained = original.slice_data(1, original.height()).unwrap();
    let node = volas_directive::bind_frame(&parse(text).unwrap(), &|name| original.has_column(name), text)
        .unwrap();
    let reach = volas_directive::lookback::reach(&node);
    let binding_key = checkpoint_key(&node, |name| original.column(name).ok().map(Column::dtype))
        .unwrap();
    let source_binding = original.checkpoint_binding(
        binding_key.clone(), options, original.origin(), original.origin() + original.height(),
    ).unwrap();
    let values = execute(&original, &node, options).unwrap().slice(1, original.height())
        .unwrap();
    // Install the preserved range without keeping a lead so the stale column uses recompute_stale.
    retained.publish_computed(CACHE, CachePublication::Install {
        values, directive: Arc::new(node), reach, states: [None, None], anchors: Vec::new(),
        options, binding_key, source_binding: Some(source_binding),
    }).unwrap();
    assert_eq!(retained.origin(), 91);
    assert_eq!(retained.lead_rows(), 0);
    assert_eq!(retained.computed_since(CACHE), Some(90));

    retained.set_column("close", Column::f64(vec![2.0, 3.0, 5.0])).unwrap();
    assert_eq!(retained.stale_computed_columns(Some(CACHE))[0].valid_rows, 2);
    refresh(&mut retained);
    assert_eq!(retained.computed_since(CACHE), Some(90));
    assert_same(retained.column(CACHE).unwrap(), &eval(&retained, text));

    retained.set_column("close", Column::f64(vec![9.0, 3.0, 5.0])).unwrap();
    assert_eq!(retained.stale_computed_columns(Some(CACHE))[0].valid_rows, 0);
    refresh(&mut retained);
    assert_eq!(retained.computed_since(CACHE), Some(retained.origin()));
    assert_same(retained.column(CACHE).unwrap(), &eval(&retained, text));
}

#[test]
fn prepared_cache_refuses_changed_input_identity_or_generation() {
    let options = IndicatorOptions::default();
    let node = directive("close + 1.0");
    let mut changed_dtype =
        DataFrame::new(vec!["close".into()], vec![Column::i64(Vec::new())], None).unwrap();
    let prepared = PreparedCache::prepare(&frame(&[]), &node, CACHE, 0, options).unwrap();
    assert!(matches!(prepared.publish(&mut changed_dtype), Err(VolasError::Value(_))));
    assert!(!changed_dtype.has_column(CACHE));

    let mut revised = frame(&[Some(2.0), Some(4.0), Some(7.0)]).with_origin(90).unwrap();
    let prepared = PreparedCache::prepare(&revised, &node, CACHE, 0, options).unwrap();
    revised.set_column("close", Column::f64(vec![2.0, 4.0, 9.0])).unwrap();
    let err = prepared.publish(&mut revised).unwrap_err();
    assert!(matches!(err, VolasError::Value(message)
        if message == "computed publication does not match its source"));
    assert!(!revised.has_column(CACHE));
    install(&mut revised, &node, options);
    assert_same(revised.column(CACHE).unwrap(), &eval(&revised, "close + 1.0"));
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
    let mut data = frame(&[Some(1.0), Some(2.0), Some(NAN), Some(4.0)]);
    install(&mut data, &node, IndicatorOptions::default());
    let before = float_bits(data.column(CACHE).unwrap());
    let clean = frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
    let recursion = parse("ema:2").unwrap();
    let checkpoint = capture(&clean, &recursion, 3, IndicatorOptions::default()).unwrap().unwrap();
    assert!(checkpoint.state.is_some());
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let mut budget = MemoryBudget::host_default();
    assert!(execute_resume(&clean, &recursion, &checkpoint, 3..4, 0, omit, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);
    let temporary = execute(&data, &node, omit).unwrap();
    assert_eq!(temporary.numeric_scalar_at(3).unwrap(), Scalar::F64(3.0));
    assert_ne!(before, float_bits(&temporary));
    assert_eq!(before, float_bits(data.column(CACHE).unwrap()));

    let prepared = PreparedCache::prepare(&data, &node, "other_average", 0, omit).unwrap();
    data.replace_last_row(&frame(&[Some(8.0)]), 0).unwrap();
    assert!(matches!(prepared.publish(&mut data), Err(VolasError::Value(_))));
    assert!(!data.has_column("other_average"));
}

#[test]
fn raise_leaves_cache_values_endpoints_and_anchors_unchanged() {
    let node = directive("ema:2");
    let values: Vec<_> = (1..=600).map(|row| Some(f64::from(row))).collect();
    let mut cached = frame(&values);
    let opts = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    install(&mut cached, &node, opts);
    cached.append(&frame(&[Some(10.0), Some(NAN), Some(12.0)])).unwrap();
    let values_before = float_bits(cached.column(CACHE).unwrap());
    let states_before = cached.continuation().unwrap().computed;
    let anchor_before = cached.computed_anchors_ref(CACHE).unwrap().nearest(599).unwrap();
    let (published, result) = refresh_cached(&mut cached, Some(CACHE), None);
    assert!(!published);
    assert!(matches!(result, Err(VolasError::Value(_))));
    assert_eq!(float_bits(cached.column(CACHE).unwrap()), values_before);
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
    let mut cached = frame(&[Some(2.0), Some(4.0), Some(6.0)]);
    install(&mut cached, &node, IndicatorOptions::default());
    let closed = cached.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
    cached.replace_last_row(&frame(&[Some(NAN)]), 0).unwrap();
    refresh(&mut cached);
    assert!(cached.column(CACHE).unwrap().is_valid(2));
    assert!(cached.column(CACHE).unwrap().get_f64(2).is_nan());
    let after_nan = cached.continuation().unwrap().computed.remove(0).state_before_last.unwrap();
    assert_eq!(words_bits(&closed.words), words_bits(&after_nan.words));
    cached.replace_last_row(&frame(&[Some(9.0)]), 0).unwrap();
    refresh(&mut cached);
    assert_same(cached.column(CACHE).unwrap(), &eval(&frame(&[Some(2.0), Some(4.0), Some(9.0)]), "ema:2"));
}

#[test]
fn only_the_same_source_prefix_can_continue_or_publish() {
    let options = IndicatorOptions::default();
    let node = directive("ema:2");
    let source = frame(&[Some(2.0), Some(4.0), Some(6.0)]).with_origin(40).unwrap();
    let captured = capture(&source, &node, 3, options).unwrap().unwrap();
    assert_eq!(captured.binding().phase, volas_core::CheckpointPhase::Forming);
    let mut same = source.clone();
    let mut other = frame(&[Some(2.0), Some(4.0), Some(7.0)]).with_origin(40).unwrap();
    let prepared = PreparedCache::prepare(&source, &node, CACHE, 0, options).unwrap();
    assert!(matches!(prepared.publish(&mut other), Err(VolasError::Value(_))));
    assert!(!other.has_column(CACHE));

    let new = frame(&[Some(8.0)]);
    same.append(&new).unwrap();
    other.append(&new).unwrap();
    let (value, next) = resume(&same, &node, &captured, 3..4, 40);
    assert_same(&value, &eval(&same, "ema:2").slice(3, 4).unwrap());
    assert_eq!(next.binding().covered, 40..44);
    assert!(same.proves_checkpoint(captured.binding()));
    let mut budget = MemoryBudget::host_default();
    assert!(execute_resume(&other, &node, &captured, 3..4, 40, options, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);

    let mut revised = source.clone();
    revised.replace_last_row(&frame(&[Some(9.0)]), 0).unwrap();
    revised.append(&new).unwrap();
    assert!(execute_resume(&revised, &node, &captured, 3..4, 40, options, &mut budget).unwrap().is_none());
    let closed = capture(&source, &node, 2, options).unwrap().unwrap();
    assert!(revised.proves_checkpoint(closed.binding()));
    let (tail, _) = resume(&revised, &node, &closed, 2..4, 40);
    assert_same(&tail, &eval(&revised, "ema:2").slice(2, 4).unwrap());
}

#[test]
fn raw_and_typed_checkpoints_agree_and_reject_wrong_records() {
    use volas_directive::exec::{checkpoint_key, validate_checkpoint_record, validate_state_record_by};
    let options = IndicatorOptions::default();
    let data = frame(&[Some(1.0), None, Some(3.0), Some(5.0), Some(NAN)]).with_origin(90).unwrap();
    let node = volas_directive::bind_frame(&parse("ema:3").unwrap(), &|name| data.has_column(name), "ema:3").unwrap();
    let state = capture(&data, &node, 2, options).unwrap().unwrap();
    let key = checkpoint_key(&node, |name| data.column(name).ok().map(Column::dtype)).unwrap();
    assert_eq!(state.binding().key, key);

    let raw = Checkpoint::with_raw(
        state.binding().clone(), vec![("close".into(), data.column("close").unwrap().slice(0, 2).unwrap())],
    ).unwrap();
    validate_checkpoint_record(&node, &key, options, 90, &raw).unwrap();
    let (raw_values, raw_end) = resume(&data, &node, &raw, 2..5, 90);
    let (state_values, state_end) = resume(&data, &node, &state, 2..5, 90);
    assert_same(&raw_values, &state_values);
    assert_eq!(raw_end.binding(), state_end.binding());
    assert_eq!(words_bits(raw_end.state.as_deref().unwrap()), words_bits(state_end.state.as_deref().unwrap()));

    let words = state.state.as_deref().unwrap();
    validate_state_record_by(&node, &key, options, 90, state.binding(), words.len(), |i| words[i]).unwrap();
    assert!(validate_state_record_by(&node, &key, options, 90, state.binding(), words.len(),
        |i| if i == 0 { 0.0 } else { words[i] }).is_err());
    let wrong_end = data.checkpoint_binding(key.clone(), options, 90, 93).unwrap();
    assert!(validate_state_record_by(&node, &key, options, 90, &wrong_end, words.len(), |i| words[i]).is_err());
    let wrong_dtype = Checkpoint::with_raw(state.binding().clone(), vec![("close".into(), Column::i64(vec![1, 2]))]).unwrap();
    assert!(validate_checkpoint_record(&node, &key, options, 90, &wrong_dtype).is_err());

    let mut budget = MemoryBudget::host_default();
    assert!(execute_resume(&data, &parse("ema:2").unwrap(), &state, 2..5, 90, options, &mut budget).unwrap().is_none());
    assert!(execute_resume(&data, &node, &state, 2..5, 89, options, &mut budget).unwrap().is_none());
    assert_eq!(budget.committed(), 0);
}

#[test]
fn mixed_clock_chain_preserves_nullable_output_across_resume_and_forming_replacement() {
    use volas_core::Clock;
    let options = IndicatorOptions { recursive_clock: Clock::Positions, window_clock: Clock::Observations,
        ..IndicatorOptions::default() };
    let text = "ma:2@(ema:2)";
    let node = directive(text);
    let values = [Some(1.0), Some(2.0), None, Some(5.0), Some(6.0), None, Some(8.0),
        Some(9.0), Some(10.0), Some(11.0), None, Some(13.0)];
    let data = frame(&values).with_origin(170).unwrap();
    let full = execute(&data, &node, options).unwrap();
    let state = capture(&data, &node, 2, options).unwrap().unwrap();
    let mut budget = MemoryBudget::host_default();
    let (tail, point) = execute_resume(&data, &node, &state, 2..values.len(), 170, options, &mut budget)
        .unwrap().unwrap();
    assert_same(&tail, &full.slice(2, values.len()).unwrap());
    assert_eq!(point.binding().covered, 170..182);

    let mut cached = data.slice_data(0, 10).unwrap();
    install(&mut cached, &node, options);
    assert_eq!(cached.computed_options(CACHE), Some(options));
    for value in &values[10..] {
        cached.append(&frame(&[*value])).unwrap();
        refresh(&mut cached);
    }
    assert_same(cached.column(CACHE).unwrap(), &full);
    cached.replace_last_row(&frame(&[Some(15.0)]), 0).unwrap();
    refresh(&mut cached);
    let revised = execute(&cached, &node, options).unwrap();
    assert_same(cached.column(CACHE).unwrap(), &revised);
}

#[test]
fn mavp_carries_an_unselected_stage_through_a_head_cut() {
    use volas_core::Clock;
    let options = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let make = |prices: Vec<f64>, periods: Vec<f64>| DataFrame::new(
        vec!["close".into(), "periods".into()], vec![Column::f64(prices), Column::f64(periods)], None,
    ).unwrap();
    let data = make(
        vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 19.0, 27.0],
        vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, f64::INFINITY, f64::NEG_INFINITY, NAN],
    ).with_origin(30).unwrap();
    let node = directive("mavp:2,4,1@close,periods");
    let state = capture(&data, &node, 6, options).unwrap().unwrap();
    let mut cached = data.clone();
    install(&mut cached, &node, options);
    let retained = cached.rows(6, data.height(), &Replayer).unwrap();
    assert!(retained.proves_checkpoint(state.binding()));
    let mut budget = MemoryBudget::host_default();
    let (tail, point) = execute_resume(&retained, &node, &state, 0..3, 30, options, &mut budget)
        .unwrap().unwrap();
    let full = execute(&data, &node, options).unwrap();
    assert_same(&tail, &full.slice(6, 9).unwrap());
    assert_eq!(point.at, 38);
    assert!(tail.is_valid(2) && tail.get_f64(2).is_nan());
}

#[test]
fn bitmap_ring_rolls_back_the_entire_chain_on_invalid_candidate() {
    use volas_core::Clock;
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, window_clock: Clock::Positions,
        ..IndicatorOptions::default() };
    let mut cached = frame(&(0..96).map(|row| if row == 54 { None } else { Some(f64::from(row)) }).collect::<Vec<_>>());
    let node = directive("ema:2@(ma:35)");
    install(&mut cached, &node, options);
    cached.append(&frame(&[Some(96.0)])).unwrap();
    refresh(&mut cached);
    let before = cached.computed_state_binding(CACHE, true).unwrap().clone();
    cached.replace_last_row(&frame(&[Some(NAN)]), 0).unwrap();
    let values = float_bits(cached.column(CACHE).unwrap());
    let endpoint = cached.computed_state_binding(CACHE, false).cloned();
    let (published, error) = refresh_cached(&mut cached, Some(CACHE), None);
    assert!(!published && matches!(error, Err(VolasError::Value(_))));
    assert_eq!(cached.computed_state_binding(CACHE, false), endpoint.as_ref());
    assert_eq!(float_bits(cached.column(CACHE).unwrap()), values);
    assert!(cached.proves_checkpoint(&before));
    cached.replace_last_row(&frame(&[Some(98.0)]), 0).unwrap();
    refresh(&mut cached);
    assert_same(cached.column(CACHE).unwrap(), &execute(&cached, &node, options).unwrap());
}

#[test]
fn every_generic_average_uses_the_same_math_for_full_and_resume() {
    use volas_core::Clock;
    let values = (0..128).map(|row| {
        (row != 17 && row != 79).then(|| 12.0 + (f64::from(row) * 0.35).sin())
    }).collect::<Vec<_>>();
    let data = frame(&values).with_origin(120).unwrap();
    for matype in 0..=8 {
        for clock in [Clock::Observations, Clock::Positions] {
            if matype == 7 && clock == Clock::Positions { continue; }
            let options = IndicatorOptions { recursive_clock: clock, window_clock: clock, ..IndicatorOptions::default() };
            let node = directive(&format!("ma:4,{matype}"));
            let full = execute(&data, &node, options).unwrap();
            for cut in [1, 4, 32, 105] {
                let point = capture(&data, &node, cut, options).unwrap().unwrap();
                let (tail, next) = execute_resume(&data, &node, &point, cut..values.len(), 120, options,
                    &mut MemoryBudget::host_default()).unwrap().unwrap();
                assert_same(&tail, &full.slice(cut, values.len()).unwrap());
                assert_eq!(next.binding().covered, 120..248);
            }
        }
    }
}

fn install_for_step(data: &mut DataFrame, text: &str, options: IndicatorOptions) -> Ast {
    let node = volas_directive::bind_frame(&parse(text).unwrap(), &|name| data.has_column(name), text).unwrap();
    install(data, &Arc::new(node.clone()), options);
    node
}

fn advance_one(data: &mut DataFrame, node: &Ast) -> volas_core::Result<Option<Scalar>> {
    let position = (data.height() - 1, data.origin());
    volas_directive::frame_runtime::advance_cached(data, CACHE, node, position, None)
}

fn assert_cache_endpoints(data: &DataFrame, node: &Ast, options: IndicatorOptions) {
    let (values, after, before, _) = volas_directive::exec::execute_for_cache(data, node, options).unwrap();
    assert_same(data.column(CACHE).unwrap(), &values);
    let saved = data.continuation().unwrap();
    let cache = &saved.computed[0];
    assert_eq!(words_bits(&cache.state.as_ref().unwrap().words), words_bits(&after.unwrap()));
    assert_eq!(words_bits(&cache.state_before_last.as_ref().unwrap().words), words_bits(&before.unwrap()));
}

#[test]
fn multi_ring_chain_publishes_and_restores_both_endpoints() {
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let mut data = frame(&(0..40).map(|row| Some(f64::from(row))).collect::<Vec<_>>()).with_origin(70).unwrap();
    let node = install_for_step(&mut data, "ema:2@((ma:3) + (wma:4@(close - close)))", options);
    for value in [Some(41.0), None, Some(43.0)] {
        data.append(&frame(&[value])).unwrap();
        assert!(advance_one(&mut data, &node).unwrap().is_some());
        assert!(data.computed_resume_state(CACHE).is_none());
        assert_cache_endpoints(&data, &node, options);
    }

    data.append(&frame(&[Some(f64::INFINITY)])).unwrap();
    let words = data.copy_computed_checkpoint_words(CACHE).unwrap().unwrap();
    let before = data.computed_state_binding(CACHE, true).unwrap().clone();
    let outputs = float_bits(data.column(CACHE).unwrap());
    assert!(matches!(advance_one(&mut data, &node), Err(VolasError::Value(_))));
    assert_eq!(words_bits(&data.copy_computed_checkpoint_words(CACHE).unwrap().unwrap()), words_bits(&words));
    assert_eq!(data.computed_state_binding(CACHE, true), Some(&before));
    assert_eq!(float_bits(data.column(CACHE).unwrap()), outputs);

    for value in [44.0, 45.0] {
        data.replace_last_row(&frame(&[Some(value)]), 0).unwrap();
        assert!(advance_one(&mut data, &node).unwrap().is_some());
        assert_cache_endpoints(&data, &node, options);
    }
}

#[test]
fn covered_mavp_and_mixed_ppo_advance_with_their_own_storage() {
    use volas_core::Clock;
    use volas_core::dataframe::RingLayout;

    let options = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    let max = RingLayout::INLINE_NODES + 4;
    let mavp_frame = |prices: Vec<f64>, periods: Vec<f64>| {
        DataFrame::new(vec!["close".into(), "periods".into()],
            vec![Column::f64(prices), Column::f64(periods)], None).unwrap()
    };
    let rows = max + 5;
    let mut mavp = mavp_frame((0..rows).map(|row| (row % 7) as f64 + 1.0).collect(), vec![1.0; rows]);
    let node = install_for_step(&mut mavp, &format!("mavp:1,{max},1@close,periods"), options);
    for (price, period) in [(19.0, f64::INFINITY), (7.0, f64::NEG_INFINITY), (13.0, 4.5)] {
        mavp.append(&mavp_frame(vec![price], vec![period])).unwrap();
        assert!(advance_one(&mut mavp, &node).unwrap().is_some());
        assert!(mavp.computed_resume_state(CACHE).is_some());
        assert_cache_endpoints(&mavp, &node, options);
    }

    let mut ppo = frame(&(0..16).map(|row| Some(10.0 + f64::from(row % 7))).collect::<Vec<_>>());
    let node = install_for_step(&mut ppo, "ppo:1,4,3", options);
    for value in [None, Some(23.0), Some(NAN), Some(19.0)] {
        ppo.append(&frame(&[value])).unwrap();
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
    assert_eq!(bools(&eval(&data, "increase:1")), [
        None, Some(true), Some(false), None, None, Some(true), Some(true),
    ]);
    assert_eq!(bools(&eval(&data, "increase:2")), [
        None, None, Some(false), Some(false), None, None, Some(true),
    ]);
    let floats = frame(&[Some(1.0), Some(NAN), Some(2.0), Some(1.0)]);
    assert_eq!(bools(&eval(&floats, "increase:1,-1")), [None, Some(false), Some(false), Some(true)]);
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
    let mut cached = data.slice_data(0, 2).unwrap();
    let node = install_for_step(&mut cached, text, options);
    let good = data.slice_data(0, 3).unwrap();
    assert_eq!(float_bits(&execute(&good, &node, options).unwrap()), [None, Some(3.0f64.to_bits()), None]);
    cached.append(&data.slice_data(2, 3).unwrap()).unwrap();
    assert!(matches!(advance_one(&mut cached, &node).unwrap(), Some(Scalar::NA(volas_core::DType::F64))));
    let mut saved = cached.computed_state_binding(CACHE, false).unwrap().clone();
    assert_eq!(saved.phase, volas_core::CheckpointPhase::Forming);
    cached.append(&data.slice_data(3, 4).unwrap()).unwrap();
    saved.phase = volas_core::CheckpointPhase::Closed;
    let err = advance_one(&mut cached, &node).unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)));
    assert_eq!(err, execute(&data, &node, options).unwrap_err());
    assert_eq!(cached.computed_state_binding(CACHE, false), Some(&saved));

    let negatives = DataFrame::new(vec!["left".into()], vec![Column::i64(vec![1, 2, i64::MIN])], None).unwrap();
    let mut cached = negatives.slice_data(0, 2).unwrap();
    let node = install_for_step(&mut cached, "ema:2@(-left)", options);
    cached.append(&negatives.slice_data(2, 3).unwrap()).unwrap();
    let err = advance_one(&mut cached, &node).unwrap_err();
    assert!(matches!(err, VolasError::Overflow(_)));
    assert_eq!(err, execute(&negatives, &node, options).unwrap_err());
}

#[test]
fn indicator_raise_reports_the_same_absolute_row_after_a_head_cut() {
    let data = frame(&[Some(1.0), Some(2.0), Some(3.0), Some(NAN)]).with_origin(120).unwrap();
    let retained = retained_with_source_proof(&data, 2);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    let node = directive("macd:2,3");
    let point = capture(&data, &node, 2, options).unwrap().unwrap();
    let full_error = execute(&data, &node, options).unwrap_err();
    let slice_error = execute(&retained, &node, options).unwrap_err();
    let range_error = execute_resume(
        &retained, &node, &point, 0..2, data.origin(), options, &mut MemoryBudget::host_default(),
    ).unwrap_err();
    assert!(matches!(&full_error, VolasError::Value(message) if message.ends_with("at row 123")));
    assert_eq!(full_error, slice_error);
    assert_eq!(full_error, range_error);
}

#[test]
fn overflowing_lag_operand_reports_the_failing_absolute_step() {
    let data = DataFrame::new(
        vec!["close".into()], vec![Column::i64(vec![1, i64::MAX, 3, 4])], None,
    ).unwrap().with_origin(120).unwrap();
    let options = IndicatorOptions::default();
    let node = directive("mom:2");
    let point = capture(&data, &node, 3, options).unwrap().unwrap();
    let retained = retained_with_source_proof(&data, 3);
    let full = execute(&data, &node, options).unwrap_err();
    let resumed = execute_resume(
        &retained, &node, &point, 0..1, data.origin(), options, &mut MemoryBudget::host_default(),
    ).unwrap_err();
    assert!(matches!(&full, VolasError::Overflow(message) if message.ends_with("at row 123")));
    assert_eq!(full, resumed);
}

#[test]
fn non_default_cache_endpoint_keeps_its_published_binding() {
    let mut data = frame(&[Some(1.0), Some(NAN), Some(3.0), Some(5.0)]).with_origin(18).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit, recursive_clock: volas_core::Clock::Positions,
        ..IndicatorOptions::default()
    };
    let node = directive("ema:2");
    install(&mut data, &node, options);
    let point = volas_directive::exec::checkpoint_cached(&data, CACHE).unwrap().unwrap();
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
    let options = IndicatorOptions { recursive_clock: volas_core::Clock::Positions, ..IndicatorOptions::default() };
    for text in ["trix:2", "ht_dcperiod", "ma:3,7"] {
        let node = directive(text);
        let error = execute(&data, &node, options).unwrap_err();
        assert!(matches!(error, VolasError::Value(_)));
        assert!(error.to_string().contains("recursive_clock=positions"));
        assert!(matches!(PreparedCache::prepare(&data, &node, CACHE, 0, options), Err(VolasError::Value(_))));
    }
}

#[test]
fn generic_windows_use_positions_for_direct_and_derived_inputs() {
    let data = frame(&[Some(1.0), None, Some(5.0), Some(9.0)]);
    let expected = [None, None, None, Some(7.0f64.to_bits())];
    let options = IndicatorOptions { window_clock: volas_core::Clock::Positions, ..IndicatorOptions::default() };
    for text in ["median:2", "median:2@(close + 0.)"] {
        let node = directive(text);
        let column = execute(&data, &node, options).unwrap();
        assert_eq!(float_bits(&column), expected, "{text}");
        assert_same(&column, &eval(&data, text));
    }
}
