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
    let (values, after, before) = execute_with_states(data, node, options).unwrap();
    assert_same(data.column(CACHE).unwrap(), &values);
    let saved = data.continuation().unwrap();
    let cache = &saved.computed[0];
    assert_eq!(words_bits(&cache.state.as_ref().unwrap().words), words_bits(&after.unwrap()));
    assert_eq!(words_bits(&cache.state_before_last.as_ref().unwrap().words), words_bits(&before.unwrap()));
}

fn step_workspace(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("cache step", 1);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[test]
fn adaptive_cache_steps_in_its_ring_without_owned_restore_capacity() {
    use volas_compute::raw::indicators::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
    use volas_directive::frame_runtime::advance_cached_in;

    let options = IndicatorOptions::default();
    let period = 2048;
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(period, 6).unwrap()), options).unwrap();
    assert_eq!(codec.ring_node_count().unwrap(), 1);
    let mut data = frame(&(0..period + 2).map(|row| Some(20.0 + (row % 17) as f64)).collect::<Vec<_>>());
    let node = install_for_step(&mut data, "kama:2048", options);
    data.append(&frame(&[Some(31.0)])).unwrap();
    assert!(advance_one(&mut data, &node).unwrap().is_some());

    data.append(&frame(&[Some(27.0)])).unwrap();
    let row = data.height() - 1;
    let state = data.computed_resume_buffer(CACHE).unwrap();
    // Leave room for the candidate and borrowed scratch, below the owned restore peak.
    let bytes = state.allocated_bytes() + codec.max_state_words().unwrap() as u128 * 8
        + codec.peak_state_bytes().unwrap() - period as u128 * 8;
    assert!(advance_cached_in(&mut data, CACHE, &node, (row, 0), None, &step_workspace(bytes))
        .unwrap().is_some());
    assert_cache_endpoints(&data, &node, options);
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
fn large_mavp_bank_and_mixed_ppo_advance_in_borrowed_rings() {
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
        assert!(mavp.computed_resume_state(CACHE).is_none());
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

fn nullable_bars() -> DataFrame {
    nullable_bars_with_nan(None)
}

fn nullable_bars_with_nan(nan_row: Option<usize>) -> DataFrame {
    let names = ["high", "low", "close", "volume", "open"];
    let columns = names.iter().enumerate().map(|(slot, _)| {
        let values = (0..96).map(|row| {
            let close = 50.0 + (row as f64 * 0.43).sin() + row as f64 / 32.0;
            match slot {
                0 => close + 1.0 + (row % 5) as f64 / 8.0,
                1 => close - 1.0 - (row % 3) as f64 / 8.0,
                2 if nan_row == Some(row) => NAN,
                2 => close,
                3 => 100.0 + ((row * 13) % 23) as f64,
                _ => close + (row as f64 * 0.21).cos() / 4.0,
            }
        }).collect::<Vec<_>>();
        let gaps = [[0, 37, 90], [0, 43, 91], [1, 41, 92], [0, 47, 93], [2, 45, 94]];
        let validity = Validity::from_valid_iter(values.len(), (0..values.len()).map(|row| {
            !gaps[slot].contains(&row)
        })).unwrap();
        Column::f64_with(values, validity).unwrap()
    }).collect();
    DataFrame::new(names.map(str::to_owned).to_vec(), columns, None).unwrap().with_origin(120).unwrap()
}

fn assert_indicator_continuation(expressions: &[&str]) {
    assert_indicator_continuation_with_clocks(expressions, true);
}

fn assert_indicator_continuation_with_clocks(expressions: &[&str], position_recursion: bool) {
    use volas_core::Clock;

    let data = nullable_bars();
    let since = data.origin();
    let end = data.height();
    for (recursive_clock, window_clock) in [
        (Clock::Observations, Clock::Observations),
        (Clock::Positions, Clock::Positions),
        (Clock::Positions, Clock::Observations),
    ] {
        if !position_recursion && recursive_clock == Clock::Positions { continue; }
        let options = IndicatorOptions { recursive_clock, window_clock, ..IndicatorOptions::default() };
        for &expression in expressions {
            let node = directive(expression);
            let full = execute(&data, &node, options).unwrap_or_else(|error| panic!("{expression}: {error}"));
            let (captured, after, _) = execute_with_states(&data, &node, options).unwrap();
            assert_eq!(float_bits(&captured), float_bits(&full), "{expression} capture");
            assert!((80..end).any(|row| full.is_valid(row)), "{expression} never became ready");
            let after = words_bits(&after.expect("final math state"));
            for cut in [1, 2, 37, 41, 42, 43, 89, 92, 93] {
                let prior = capture(&data, &node, cut, options).unwrap().expect("typed seed or active state");
                assert!(prior.state.is_some(), "{expression} used raw replay at {cut}");
                let (tail, point) = execute_resume(
                    &data, &node, &prior, cut..end, since, options, &mut MemoryBudget::host_default(),
                ).unwrap_or_else(|error| panic!("{expression} at {cut}: {error}")).expect("range continuation");
                assert_eq!(float_bits(&tail), float_bits(&full.slice(cut, end).unwrap()), "{expression} at {cut}");
                assert_eq!(words_bits(point.state.as_deref().unwrap()), after, "{expression} state at {cut}");
            }

            let mut cached = data.slice_data(0, 89).unwrap();
            let node = install_for_step(&mut cached, expression, options);
            for row in 89..end {
                cached.append(&data.slice_data(row, row + 1).unwrap()).unwrap();
                let output = advance_one(&mut cached, &node).unwrap().expect("cache step publishes NA or a value");
                match (output, full.numeric_scalar_at(row).unwrap()) {
                    (Scalar::NA(actual), Scalar::NA(expected)) => assert_eq!(actual, expected, "{expression} at {row}"),
                    (Scalar::F64(actual), Scalar::F64(expected)) => {
                        assert_eq!(actual.to_bits(), expected.to_bits(), "{expression} at {row}");
                    }
                    pair => panic!("{expression} at {row}: {pair:?}"),
                }
            }
            assert_cache_endpoints(&cached, &node, options);
        }
    }
}

#[test]
fn average_difference_and_percentage_resume_across_na_gaps() {
    assert_indicator_continuation(&[
        "apo:6,2,1", "apo:6,2,0", "macdext:6,0,2,1", "macdext.signal:6,0,2,1,3,5",
        "macdext.histogram:6,0,2,1,3,1", "ppo:6,2,0", "ppo:6,2,2", "ppo:6,2,1", "bias:4", "dma.ama:5,2,3",
    ]);
}

#[test]
fn stochastic_observes_extrema_on_rows_without_close() {
    assert_indicator_continuation(&[
        "stochf.d:3,2,0", "stoch.k:3,2,1", "stoch.d:3,2,0,2,1",
        "stochrsi.k:3,3", "stochrsi.d:3,3,2,1", "stoch_momentum:3,2", "stoch_momentum.signal:3,2,2",
    ]);
}

#[test]
fn gain_loss_and_directional_resume_across_independent_na_gaps() {
    assert_indicator_continuation(&[
        "rsi:3", "cmo:3", "plus_dm:3", "minus_dm:3", "plus_di:3", "minus_di:3", "dx:3", "adx:3", "adxr:3",
    ]);
}

#[test]
fn hilbert_outputs_resume_across_na_gaps() {
    assert_indicator_continuation_with_clocks(&[
        "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_phasor.quadrature", "ht_sine", "ht_sine.leadsine",
        "ht_trendline", "ht_trendmode", "mama", "mama.fama",
    ], false);
}

#[test]
fn volatility_resumes_close_only_and_true_range_only_observations() {
    assert_indicator_continuation(&[
        "atr:3", "natr:3", "keltner:3", "keltner.upper:3,2", "keltner.lower:3,2", "kcw:3,2",
        "supertrend:3", "supertrend.direction:3",
    ]);
}

#[test]
fn cumulative_lines_resume_across_independent_na_gaps() {
    assert_indicator_continuation(&["ad", "adosc:2,4", "obv", "pvt", "nvi", "pvi", "wad"]);
}

#[test]
fn raw_stochastic_lines_keep_typed_warmup_and_remain_stateless() {
    let data = nullable_bars();
    let options = IndicatorOptions::default();
    let expected = eval(&data, "stochf.d:3,1,0");
    for expression in ["rsv:3", "stochf.k:3"] {
        let node = directive(expression);
        let (values, after, before) = execute_with_states(&data, &node, options).unwrap();
        assert_same(&values, &expected);
        assert!(after.is_none() && before.is_none());
    }
}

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
fn nullable_indicators_do_not_read_the_na_payload() {
    let bars = |payload| {
        let close = vec![5.0, 6.0, 8.0, 9.0, 10.0, payload, 11.0, 13.0, 13.5, 14.0, 16.0, 17.0];
        let mask = Validity::from_valid_iter(close.len(), (0..close.len()).map(|row| row != 5)).unwrap();
        DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![Column::f64(vec![20.0; close.len()]), Column::f64(vec![1.0; close.len()]),
                 Column::f64_with(close, mask).unwrap()],
            None,
        ).unwrap()
    };
    let data = bars(0.0);
    let changed_payload = bars(NAN);
    for text in ["willr:2", "dpo:3", "cci:3", "mom:2"] {
        let actual = eval(&data, text);
        assert!(!actual.is_valid(0), "{text} warm-up");
        assert!(!actual.is_valid(5), "{text} gap");
        assert!(actual.is_valid(actual.len() - 1), "{text} recovery");
        assert_same(&actual, &eval(&changed_payload, text));
    }
    for text in ["willr:2", "cci:3"] {
        let node = directive(text);
        let point = capture(&data, &node, 5, IndicatorOptions::default()).unwrap().unwrap();
        assert_eq!(point.state.is_some(), text == "willr:2", "{text} checkpoint");
        let (tail, _) = resume(&data, &node, &point, 5..data.height(), 0);
        assert_same(&tail, &eval(&data, text).slice(5, data.height()).unwrap());
    }
}

#[test]
fn registered_classic_kernels_share_values_and_borrowed_endpoints() {
    assert_indicator_continuation(&[
        "tr", "kdj.k:4,2", "kdj.d:4,2,2", "kdj.j:4,2,2",
        "macd:6,2", "macd.signal:6,2,3", "macd.histogram:6,2,3",
        "macdfix", "macdfix.signal:3", "macdfix.histogram:3",
        "mom:3", "roc:3", "rocp:3", "rocr:3", "rocr100:3", "hv:3", "vwma:3",
        "willr:3", "dpo:5", "maxindex:4", "minindex:4", "minmaxindex.max:4", "minmaxindex.min:4",
        "linearreg:4", "linearreg_slope:4", "linearreg_intercept:4", "linearreg_angle:4", "tsf:4",
        "correl:4@close,open", "stddev:4,2", "cog:4",
        "avgprice", "medprice", "typprice", "wclprice", "bop",
        "hma:4", "bbi:2,3,4,5", "dkx@open,high,low,close", "dkx.ma:3",
    ]);
    assert_indicator_continuation_with_clocks(&["crsi:3,2,4", "sar", "sarext", "asi", "efi:3"], false);

    let data = nullable_bars();
    let [o, h, l, c] = ["open", "high", "low", "close"].map(|name| data.column(name).unwrap());
    let expected = volas_compute::indicators::dkx_ma(o, h, l, c, 3, data.origin(),
        IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
    assert_same(&eval(&data, "dkx.ma:3@open,high,low,close"), &expected);
}

#[test]
fn unregistered_state_kernels_resume_with_priced_nullable_columns() {
    let data = nullable_bars_with_nan(Some(64));
    let since = data.origin();
    let end = data.height();
    let cut = 60;
    let retained = retained_with_source_proof(&data, cut);
    for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit] {
        let options = IndicatorOptions { nan_policy, ..IndicatorOptions::default() };
        for text in [
            "accbands.upper:3", "accbands.lower:3", "tsi:4,3", "mass_index:3", "trix:3", "vr:3",
            "coppock:3,4,2", "relative_vigor:3", "relative_vigor.signal:3", "wvad:3",
            "mfi:3", "ultosc:3,4,5", "cci:3", "imi:3", "cmf:3", "kst", "emv:3", "beta:3@close,open",
        ] {
            let node = directive(text);
            let full = execute(&data, &node, options).unwrap();
            let point = capture(&data, &node, cut, options).unwrap().unwrap();
            assert!(point.state.is_none() && point.raw_rows == cut, "{text}");
            let mut budget = MemoryBudget::with_cap(Some(1));
            let remaining = budget.remaining();
            let result = execute_resume(&retained, &node, &point, 0..retained.height(), since, options, &mut budget);
            assert!(matches!(result, Err(VolasError::Memory(_))), "{text}");
            assert_eq!(budget.remaining(), remaining);
            let (tail, next) = execute_resume(
                &retained, &node, &point, 0..retained.height(), since, options, &mut MemoryBudget::host_default(),
            ).unwrap().unwrap();
            assert_eq!(float_bits(&tail), float_bits(&full.slice(cut, end).unwrap()), "{text}");
            assert!(next.state.is_none() && next.at == since + end - 1, "{text}");
        }
    }
}

#[test]
fn momentum_converts_only_the_endpoints_it_reads() {
    let large = (1i64 << 53) + 1;
    let data = DataFrame::new(
        vec!["close".into()], vec![Column::i64(vec![1, large, 4, 8])], None,
    ).unwrap().with_origin(120).unwrap();
    let options = IndicatorOptions::default();
    let text = "mom:2";
    let node = directive(text);
    let good = data.slice_data(0, 3).unwrap();
    assert_eq!(float_bits(&execute(&good, &node, options).unwrap()), [None, None, Some(3.0f64.to_bits())]);

    let prior = capture(&data, &node, 2, options).unwrap().unwrap();
    let (ok, next) = resume(&data, &node, &prior, 2..3, 120);
    assert_eq!(float_bits(&ok), [Some(3.0f64.to_bits())]);
    let bad = execute_resume(&data, &node, &next, 3..4, 120, options, &mut MemoryBudget::host_default()).unwrap_err();
    assert!(matches!(bad, VolasError::Overflow(ref message) if message.ends_with("at row 123")));

    let mut cached = data.slice_data(0, 2).unwrap();
    let bound = install_for_step(&mut cached, text, options);
    cached.append(&data.slice_data(2, 3).unwrap()).unwrap();
    assert!(matches!(advance_one(&mut cached, &bound).unwrap(), Some(Scalar::F64(value)) if value == 3.0));
    let mut saved = cached.computed_state_binding(CACHE, false).unwrap().clone();
    assert_eq!(saved.phase, volas_core::CheckpointPhase::Forming);
    cached.append(&data.slice_data(3, 4).unwrap()).unwrap();
    saved.phase = volas_core::CheckpointPhase::Closed;
    let bad = advance_one(&mut cached, &bound).unwrap_err();
    assert!(matches!(bad, VolasError::Overflow(ref message) if message.ends_with("at row 123")));
    assert_eq!(cached.computed_state_binding(CACHE, false), Some(&saved));
}

#[test]
fn true_range_does_not_convert_an_unread_bar() {
    let large = (1i64 << 53) + 1;
    let data = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::i64_from_options([Some(large), None, Some(7)]),
            Column::i64(vec![large, 1, 3]), Column::i64(vec![large, 2, 5])],
        None,
    ).unwrap();
    let text = "tr";
    let expected = [None, None, Some(5.0f64.to_bits())];
    assert_eq!(float_bits(&eval(&data, text)), expected);
    let mut cached = data.slice_data(0, 1).unwrap();
    let node = install_for_step(&mut cached, text, IndicatorOptions::default());
    for row in 1..data.height() {
        cached.append(&data.slice_data(row, row + 1).unwrap()).unwrap();
        assert!(advance_one(&mut cached, &node).unwrap().is_some());
    }
    assert_eq!(float_bits(cached.column(CACHE).unwrap()), expected);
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
    assert_eq!(bools(&eval(&floats, "increase:1,-1")), [None, None, None, Some(true)]);
}

#[test]
fn candle_registry_dispatches_plain_and_bound_penetration_entries() {
    use volas_compute::indicators::{cdl_doji, cdl_morningstar};

    let data = nullable_bars();
    let [o, h, l, c] = ["open", "high", "low", "close"].map(|name| data.column(name).unwrap());
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let doji = cdl_doji(o, h, l, c, data.origin(), options, &mut budget).unwrap();
    assert_same(&eval(&data, "style.doji"), &doji);
    for (text, penetration) in [("style.morningstar", 0.3), ("style.morningstar:0.6", 0.6)] {
        let expected = cdl_morningstar(o, h, l, c, penetration, data.origin(), options, &mut budget).unwrap();
        assert_same(&eval(&data, text), &expected);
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
