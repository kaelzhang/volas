use super::*;

#[test]
fn standalone_framed_points_publish_their_exact_words() {
    let mut points = FramedPoints::try_with_plan(1, 1, None).unwrap();
    points.push(1, &[-0.0]).unwrap();
    let published = points.finish().unwrap();
    assert_eq!(published.len(), 1);
    assert_eq!(published[0].0, 1);
    assert_eq!(published[0].1[0].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn standalone_chain_encoding_keeps_the_kernel_and_ring_in_order() {
    let mut chain = vec![1.0];
    try_push_chain(&mut chain, &[4.0, 5.0], 1, [-0.0].into_iter(), None).unwrap();
    assert_eq!(chain.len(), 5);
    assert_eq!(chain[..4], [1.0, 2.0, 4.0, 5.0]);
    assert_eq!(chain[4].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn reframing_refuses_a_new_state_when_the_old_frame_and_kernel_are_live() {
    let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0, 2.0, 3.0])], None).unwrap();
    let ast = crate::parse("ema:2").unwrap();
    let words = crate::exec::initial_state(&df, &ast, df.height()).unwrap().unwrap();
    let old = words.clone();
    let kernel = Node::read(&words).unwrap().kernel;
    let bytes = (2 * words.len() + kernel.len()) * size_of::<f64>();
    let map = |_: Frame<'_>, kernel: &[f64]| Ok(Some(kernel.to_vec()));
    let short = super::super::plan::test_workspace(bytes - 1);
    let frame = Frame::from(&df);
    assert!(matches!(map_kernel(frame.with_storage(Some(&short)), &words, map),
        Err(volas_core::VolasError::Memory(message))
        if message == format!("cannot reserve {} test directive workspace", words.len())));
    let exact = super::super::plan::test_workspace(bytes);
    assert_eq!(map_kernel(frame.with_storage(Some(&exact)), &words, map).unwrap().unwrap(), old);
    assert_eq!(words, old);
}

#[test]
fn adx_checkpoint_without_a_tail_declines_a_missing_predecessor() {
    use volas_core::Column;

    let frame = |high| DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![
        Column::f64(high), Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        Column::f64(vec![2.0, 3.0, 4.0, 5.0, 6.0]),
    ], None).unwrap();
    let clean = frame(vec![3.0, 4.0, 5.0, 6.0, 7.0]);
    let ast = crate::parse("adx:2").unwrap();
    let state = crate::exec::initial_state(&clean, &ast, 4).unwrap().unwrap();
    let kernel = Node::read(&state).unwrap().kernel;
    assert!(!kernel.is_empty());
    let mut words = vec![kernel.len() as f64, 0.0, 7.0, 0.0, 1.0, 0.0];
    words.extend_from_slice(kernel);
    words.extend_from_slice(&[0.0; 3]);
    // A tail-less ADX node is the previous seeded reach: it is refused.
    assert!(!admits(&ast, &words));
    let incomplete = frame(vec![3.0, 4.0, 5.0, f64::NAN, 7.0]);
    let mut out = vec![-0.0];
    let crate::types::Continuation::Own(command) = ast.continuation() else { panic!("ADX owns its state") };
    let cmd = super::super::bound(command);
    let result = resume((&incomplete).into(), &cmd, 0, &words, 4, 5, &mut out, true,
        |_, _, _, _, _| panic!("a checkpoint without its predecessor cannot run"));
    assert!(result.unwrap().is_none());
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn a_stateless_expression_has_no_seeded_checkpoint() {
    let node = crate::parse("1").unwrap();
    assert!(!seeded(&node, &[1.0]));
}

#[test]
fn an_unseeded_atr_tail_is_admitted_and_resumes_across_its_first_seed() {
    let series = |value| volas_core::Column::f64(vec![value, f64::NAN, value, value, value, value]);
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![series(3.0), series(1.0), series(2.0)],
        None,
    ).unwrap();
    let ast = crate::parse("atr:3").unwrap();
    let from = 2;
    let (_, state, _) = crate::exec::execute_with_states(&df.slice_data(0, from).unwrap(), &ast).unwrap();
    let state = state.expect("the warm prefix carries a tail");
    let node = Node::read(&state).unwrap();
    assert!(node.kernel.is_empty());
    assert_eq!(node.count, 1);
    assert!(admits(&ast, &state));

    let (resumed, seeded) = crate::exec::execute_resume(&df, &ast, &state, from, df.height(), 0).unwrap().unwrap();
    let full = crate::exec::execute(&df, &ast).unwrap();
    let resumed = resumed.as_f64().unwrap();
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(resumed), bits(&full.as_f64().unwrap()[from..]));
    assert!(resumed[..2].iter().all(|x| x.is_nan()));
    assert_eq!(bits(&resumed[2..]), [2.0_f64.to_bits(); 2]);
    assert!(!Node::read(&seeded).unwrap().kernel.is_empty());
    assert!(admits(&ast, &seeded));
}

/// A header that keeps the total length but moves words from the scratch into the
/// kernel — a scratch shorter than a tail row and its new row — is not a node: a
/// step would slice the scratch by the tail it does not hold.
#[test]
fn a_header_whose_scratch_is_not_one_row_past_its_tail_is_refused() {
    let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64((0..40).map(f64::from).collect())], None).unwrap();
    let node = crate::parse("ema:5").unwrap();
    let (_, Some(state), _) = crate::exec::execute_with_states(&df.slice_data(0, 39).unwrap(), &node).unwrap() else { panic!("a carried state") };
    assert!(admits(&node, &state));
    let read = Node::read(&state).unwrap();
    let (reach, slots) = (read.reach, read.mask.count_ones() as usize);
    let mut moved = state.clone();
    moved[4] = 0.0; // no scratch: its words counted into the kernel instead
    moved[0] += ((reach + 1) * slots) as f64;
    assert!(Node::read(&moved).is_none() && !admits(&node, &moved));
    assert_eq!(crate::exec::execute_resume_step(&df, &node, &moved, (39, 0), &mut moved.clone(), &mut crate::exec::ResumeScratch::default()).unwrap(), None);
    // a chain: its span at most the plan's, each node a state of its own, nothing after
    let chain = crate::parse("ema:3 - ema:5").unwrap();
    assert!(matches!(chain.continuation(), crate::types::Continuation::Chain(_)));
    let (_, Some(words), _) = crate::exec::execute_with_states(&df, &chain).unwrap() else { panic!("a carried chain") };
    assert!(admits(&chain, &words));
    for bad in [[&[1e300][..], &words[1..]].concat(), [&words[..], &[0.0][..]].concat(), state.clone()] {
        assert!(!admits(&chain, &bad));
    }
    // a line without a continuation carries no state
    let stateless = crate::parse("close + 1").unwrap();
    assert!(matches!(stateless.continuation(), crate::types::Continuation::None) && !admits(&stateless, &state));
    // every header word is a count: no fraction, sign, NaN or 2^53 and past
    for (at, word) in [(5, f64::NAN), (5, -1.0), (5, 0.5), (5, 1e300), (2, f64::NAN)] {
        let mut bad = state.clone();
        bad[at] = word;
        assert!(Node::read(&bad).is_none(), "{at}: {word}");
    }
}

/// A state counting more complete rows than its history has before the resumed row
/// (a pickle's, over a frame whose series starts at position 0) names a seed before
/// the series: declined, never a position wrapped below zero.
#[test]
fn a_tail_counting_rows_before_the_series_is_declined() {
    let rows = |n: usize| {
        let line = |k: f64| volas_core::Column::f64((0..n).map(|i| 100.0 + k + (i % 7) as f64).collect());
        DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![line(9.0), line(-9.0), line(0.0)], None).unwrap()
    };
    // An unseeded ATR retains the complete warm-up rows it already consumed.
    let node = crate::parse("atr:5").unwrap();
    let (_, Some(state), _) = crate::exec::execute_with_states(&rows(2), &node).unwrap() else { panic!("a carried state") };
    let warm = Node::read(&state).unwrap();
    assert!(warm.kernel.is_empty() && warm.count == 2 && admits(&node, &state));
    // Resuming from the first row must decline both the warm prefix and
    // an already-seeded state of the same directive.
    let short = rows(3);
    let seeded = crate::exec::initial_state(&rows(6), &node, 6).unwrap().unwrap();
    assert!(!Node::read(&seeded).unwrap().kernel.is_empty() && admits(&node, &seeded));
    for prior in [&state, &seeded] {
        assert!(crate::exec::execute_resume(&short, &node, prior, 0, 3, 0).unwrap().is_none());
        assert!(crate::exec::execute_resume_step(&short, &node, prior, (0, 0), &mut prior.clone(),
            &mut crate::exec::ResumeScratch::default()).unwrap().is_none());
    }
}

/// A chain's first word is the span of output rows it retains, a count: a word that is
/// not one (a fraction, a sign, a NaN) is no chain of the directive, declined by both
/// continuations — never read as the count it truncates to.
#[test]
fn a_chain_span_word_that_is_no_count_is_declined() {
    let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64((0..40).map(|i| 100.0 + (i as f64 * 0.3).sin()).collect())], None).unwrap();
    let chain = crate::parse("ema:3 - ema:5").unwrap();
    let (_, Some(words), _) = crate::exec::execute_with_states(&df.slice_data(0, 39).unwrap(), &chain).unwrap() else { panic!("a carried chain") };
    let span = decode_state_count(words[0]).unwrap();
    assert!(span > 0 && admits(&chain, &words));
    assert!(crate::exec::execute_resume_step(&df, &chain, &words, (39, 0), &mut words.clone(), &mut crate::exec::ResumeScratch::default()).unwrap().is_some());
    assert!(crate::exec::execute_resume(&df, &chain, &words, 39, 40, 0).unwrap().is_some());
    for word in [span as f64 + 0.5, span as f64 - 0.5, -(span as f64), f64::NAN] {
        let mut bad = words.clone();
        bad[0] = word;
        assert!(!admits(&chain, &bad), "{word}");
        assert_eq!(crate::exec::execute_resume_step(&df, &chain, &bad, (39, 0), &mut bad.clone(), &mut crate::exec::ResumeScratch::default()).unwrap(), None, "{word}");
        assert!(crate::exec::execute_resume(&df, &chain, &bad, 39, 40, 0).unwrap().is_none(), "{word}");
    }
}

/// A node reads every input slot of its command, and a recursion's tail carries its
/// complete rows — finite — after any warm-up padding: a state reading fewer slots, or
/// carrying a row that is not complete, is no state of its line.
#[test]
fn a_node_reading_other_slots_or_carrying_an_incomplete_row_is_refused() {
    let line = |k: f64| volas_core::Column::f64((0..40).map(|i| 100.0 + k + (i % 7) as f64).collect());
    let df = DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![line(9.0), line(-9.0), line(0.0)], None).unwrap();
    let node = crate::parse("atr:5").unwrap();
    let (_, Some(state), _) = crate::exec::execute_with_states(&df, &node).unwrap() else { panic!("a carried state") };
    let own = Node::read(&state).unwrap();
    assert!(own.mask == 0b111 && own.count == own.reach && admits(&node, &state));
    let tails = 6 + own.kernel.len();
    // the header and kernel alone, reading no slot
    let mut none = state[..tails].to_vec();
    none[2] = 0.0;
    assert!(Node::read(&none).is_some() && !admits(&node, &none));
    // A seeded ATR carries its prior close in the kernel. Its warm-up
    // retains complete input rows in the frame tail.
    let (_, Some(warm), _) = crate::exec::execute_with_states(&df.slice_data(0, 2).unwrap(), &node).unwrap() else { panic!("a warm tail") };
    let read = Node::read(&warm).unwrap();
    assert!(read.kernel.is_empty() && read.count < read.reach && admits(&node, &warm));
    let warm_close = read.offset(2).unwrap() + read.reach - 1;
    for word in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = state.clone();
        bad[6 + 3] = word;
        assert!(!admits(&node, &bad), "prior close: {word}");
        let mut bad = warm.clone();
        bad[warm_close] = word;
        assert!(!admits(&node, &bad), "warm-up close: {word}");
    }
}

#[test]
fn prepared_layout_preserves_opaque_kernel_words_and_raw_finite_tails() {
    let df = DataFrame::new(vec!["close".into()], vec![volas_core::Column::f64(vec![1.0, f64::NAN, 3.0])], None).unwrap();
    let ast = crate::parse("ma:2").unwrap();
    let crate::types::Continuation::Own(cmd) = ast.continuation() else { panic!("finite command owner") };
    let cmd = super::super::bound(cmd);
    let ops = Operands::new(&df, cmd.series);
    ops.f64(0, "close").unwrap();
    let encoder = FrameEncoder::new(&ops, &cmd, false, None).unwrap().with_kernel(&[10.0, 11.0]);
    assert!(encoder.unseeded_kernel(1).is_none());
    assert!(encoder.try_capture(1, &[10.0, 11.0]).unwrap().is_none());
    // Framing owns lengths and tails, not the kernel's opaque word contents.
    for kernel in [&[10.0, 11.0][..], &[12.0][..]] {
        let words = encoder.try_capture(3, kernel).unwrap().unwrap();
        let node = Node::read(&words).unwrap();
        assert_eq!(node.kernel, kernel);
        let tail = node.tail(0).unwrap();
        assert!(volas_compute::missing::is_missing(tail[0]));
        assert_eq!(tail[1], 3.0);
        assert!(words[words.len() - node.stride..].iter().all(|&v| v == 0.0));
    }
}

#[test]
fn framed_points_and_resize_refuse_over_host_reservations() {
    let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
    assert!(matches!(FramedPoints::try_with_plan(1usize << 53, 1, None), Err(volas_core::VolasError::Memory(_))));
    let mut pts = FramedPoints::try_with_plan(1, 2, None).unwrap();
    pts.push(1, &[1.0]).unwrap();
    assert!(matches!(pts.try_transform(vec![over_words], |_, _, _| Ok(true)), Err(volas_core::VolasError::Memory(_))));
    let mut chain = vec![1.0];
    assert!(matches!(try_push_chain(&mut chain, &[1.0], over_words, std::iter::empty(), None), Err(volas_core::VolasError::Memory(_))));
    let mut out = vec![1.0];
    let df = DataFrame::from_columns(Vec::new(), Vec::new(), 1).unwrap();
    assert!(resize_nan((&df).into(), &mut out, 1, 1usize << 53, 0).is_err());
    assert_eq!(out, vec![1.0]);
}

#[test]
fn checkpoints_refuse_previous_seeded_input_reaches() {
    let n = 64;
    let close: Vec<_> = (0..n).map(|row| 42.0 + (row as f64 * 0.2).sin()).collect();
    let df = DataFrame::new(
        vec!["close".into(), "high".into(), "low".into()],
        vec![
            volas_core::Column::f64(close.clone()),
            volas_core::Column::f64(close.iter().map(|x| x + 1.0).collect()),
            volas_core::Column::f64(close.iter().map(|x| x - 1.0).collect()),
        ],
        None,
    ).unwrap();
    let end = 40;
    for (expr, reach, mask) in [("apo:2,6,1", 6, 1usize), ("stochrsi.k:3,6", 5, 1), ("adx:5", 0, 7)] {
        let ast = crate::parse(expr).unwrap();
        let state = crate::exec::initial_state(&df, &ast, end).unwrap().unwrap();
        let current = Node::read(&state).unwrap();
        let mut legacy = vec![current.kernel.len() as f64, reach as f64, mask as f64,
            reach as f64, (reach + 1) as f64, 0.0];
        legacy.extend_from_slice(current.kernel);
        for _ in 0..mask.count_ones() {
            legacy.extend_from_slice(&close[end - reach..end]);
            legacy.extend(std::iter::repeat_n(0.0, reach + 1));
        }
        assert!(!crate::exec::admits_state(&ast, &legacy), "{expr}");
        assert!(crate::exec::execute_resume(&df, &ast, &legacy, end, n, 0).unwrap().is_none(), "{expr}");
        assert!(crate::exec::admits_state(&ast, &state), "{expr}");
        let (got, _) = crate::exec::execute_resume(&df, &ast, &state, end, n, 0).unwrap().unwrap();
        let want = crate::exec::execute(&df, &ast).unwrap();
        for (actual, expected) in got.as_f64().unwrap().iter().zip(&want.as_f64().unwrap()[end..]) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{expr}");
        }
    }
}
