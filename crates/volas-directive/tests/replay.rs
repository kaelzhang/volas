//! The directive layer's half of a derived frame: the frame a cached directive is
//! computed over, and the replay of a recursion's states a middle selection asks for.

#[path = "support/checkpoints.rs"]
mod checkpoints;

use std::borrow::Cow;

use volas_core::{Column, DataFrame, Replay};
use volas_directive::{execute, parse, refresh_frame, Replayer};

#[path = "../../volas-core/tests/support/allocation.rs"]
mod allocation;

#[test]
fn a_replayed_boundary_allocates_no_checkpoint_reference_until_publication() {
    use volas_core::CheckpointRef;
    use volas_directive::exec::capture;

    let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 6.0])], None).unwrap();
    let text = "ema:3";
    let node = parse(text).unwrap();
    // The fourth row advances the seeded mean from 2 to 4.
    let seed = capture(&frame, &node, 3, Default::default()).unwrap().unwrap();
    let expected = capture(&frame, &node, 4, Default::default()).unwrap().unwrap();
    frame.set_computed_column(text, execute(&frame, &node, Default::default()).unwrap(), std::sync::Arc::new((*node).clone()),
        volas_directive::lookback::reach(&node), seed.binding().key.clone(), Default::default()).unwrap();
    frame.set_computed_checkpoint(text, Ok(seed)).unwrap();
    let ((result, fired), calls, bytes) = allocation::measure(|| {
        allocation::refuse_next_layout(CheckpointRef::HEADER_BYTES, align_of::<usize>(), || {
            volas_directive::stage_checkpoint_at(&frame, text, 3)
        })
    });
    eprintln!("staging a seeded EMA boundary: {calls} allocations, {bytes} bytes");
    assert!(!fired, "staging must keep the new checkpoint by value");
    let (point, anchors) = result.unwrap().unwrap();
    assert_eq!(point, expected);
    assert!(anchors.is_empty());
    assert_eq!(frame.computed_checkpoint(text).unwrap().at, 2);
}

fn closes(n: usize) -> DataFrame {
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap()
}

#[test]
fn checkpoint_admission_rejects_a_finite_but_invalid_projection_payload() {
    use volas_compute::{raw::indicators::MaStage, resume::{IndicatorCodec, IndicatorKernel}};
    use volas_core::dataframe::RingSeed;
    use volas_core::Checkpoint;
    use volas_directive::exec::{validate_checkpoint_record, initial_state};

    let frame = closes(64);
    let node = parse("macdext.signal:1,0,3,0,7,5").unwrap();
    let words = initial_state(&frame, &node, frame.height(), Default::default()).unwrap().unwrap();
    let at = frame.height() - 1;
    let good = checkpoints::raw_state(&frame, &node, frame.origin(), at + 1, &words);
    let valid = |point: &Checkpoint| validate_checkpoint_record(&node, &good.binding().key,
        Default::default(), frame.origin(), point).is_ok();
    assert!(valid(&good));

    // The finite difference and its signal now share a composed input ring.
    // Locate the position track through the current codec before corrupting
    // an ordered position, a fractional position, and the final validity word.
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverageDifference {
        fast: MaStage::new(1, 0).unwrap(), slow: MaStage::new(3, 0).unwrap(),
        signal: MaStage::new(7, 5), histogram: false,
    }, Default::default()).unwrap();
    let mut rings = vec![RingSeed::default(); codec.ring_node_count().unwrap()];
    codec.seed_ring(&words[1..], &mut rings).unwrap();
    let positions = rings.last().unwrap().positions;
    assert!(positions.len() >= 7);
    let first_position = (positions.as_ptr().addr() - words.as_ptr().addr()) / size_of::<f64>();
    for (slot, malformed) in [(first_position + 1, 3.0), (first_position + 6, 0.5), (words.len() - 1, 1000.0)] {
        let mut invalid = words.clone();
        invalid[slot] = malformed;
        let bad = Checkpoint::with_state(good.binding().clone(), invalid.try_into().unwrap()).unwrap();
        assert!(!valid(&bad), "invalid payload word {slot}");
    }
    assert!(valid(&good));
}

#[test]
fn a_single_row_without_continuation_publishes_no_replay_state() {
    let mut frame = closes(1);
    let node = parse("close + 1").unwrap();
    let values = execute(&frame, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut frame, "cache", &node, values, [None, None], Vec::new());
    assert!(volas_directive::states_at(&frame, "cache", 1).unwrap().is_none());
    assert!(frame.computed_anchors_ref("cache").unwrap().nearest(0).is_none());
}

#[test]
fn an_unseeded_mavp_checkpoint_keeps_only_the_rows_read() {
    use volas_directive::exec::{capture, replay, replay_live};

    let mut df = closes(140);
    let periods = (0..df.height()).map(|row| if row < 80 { 2.0 } else { 32.0 });
    df.set_column("p", Column::f64(periods.collect())).unwrap();
    let node = parse("mavp:2,32,3@close,p").unwrap();
    let end = 10;
    let checkpoint = capture(&df, &node, end, Default::default()).unwrap().unwrap();
    let huge = parse("mavp:2,100000,3@close,p").unwrap();
    let huge_checkpoint = capture(&df, &huge, end, Default::default()).unwrap().unwrap();
    for point in [&checkpoint, &huge_checkpoint] {
        let state = point.state.as_ref().expect("a short prefix has a state checkpoint");
        assert!(point.raw.is_empty());
        const COVERED_HEADER: usize = 40; // directive tag and covered math framing
        assert!(state.len() <= COVERED_HEADER + 3 * end, "the state holds each absolute row and price once");
    }

    let warm_end = end + 3;
    let (warm, advanced) = replay(&df, &node, &checkpoint, warm_end, 0).unwrap().unwrap();
    assert_eq!(advanced, capture(&df, &node, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live(&df, &node, &checkpoint, warm_end, 0).unwrap().unwrap();
    assert_eq!(live.as_deref(), volas_directive::exec::initial_state(&df, &node, warm_end, Default::default()).unwrap().as_deref());
    for values in [warm, warm_live] {
        assert_eq!(values.len(), warm_end - end);
        assert!(values.to_f64_vec().unwrap().iter().all(|x| x.is_nan()));
    }
    let mut budget = volas_core::MemoryBudget::with_cap(Some(32_768));
    let (warm, advanced) = volas_directive::exec::execute_resume(
        &df, &huge, &huge_checkpoint, end..warm_end, 0, Default::default(), &mut budget,
    ).unwrap().unwrap();
    assert_eq!(warm.null_count(), warm_end - end);
    assert_eq!(advanced, capture(&df, &huge, warm_end, Default::default()).unwrap().unwrap());
    let (warm_live, live, _) = replay_live(&df, &huge, &huge_checkpoint, warm_end, 0).unwrap().unwrap();
    assert!(warm_live.equals(&warm));
    assert_eq!(live.as_deref(), advanced.state.as_deref());

    let (tail, seeded) = replay(&df, &node, &checkpoint, df.height(), 0).unwrap().unwrap();
    assert!(seeded.state.is_some());
    let full = execute(&df, &node, Default::default()).unwrap().to_f64_vec().unwrap();
    assert_eq!(tail.len(), full.len() - end);
    assert!(tail.to_f64_vec().unwrap().iter().zip(&full[end..]).all(|(a, b)|
        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()));
}

#[test]
fn a_frame_with_only_data_columns_is_its_own_refresh_frame() {
    let df = closes(5);
    assert!(matches!(refresh_frame(&df), Cow::Borrowed(_)));
    let mut named = df.clone();
    named.set_column("change", Column::f64(vec![0.0; 5])).unwrap(); // a bare command's name
    assert_eq!(refresh_frame(&named).names(), &["close".to_string()]);
}

#[test]
fn a_replay_gives_the_states_a_full_computation_ends_with() {
    let mut df = closes(30);
    let node = volas_directive::bind_frame(&parse("ema:5").unwrap(), &|name| df.has_column(name), "ema:5").unwrap();
    let values = execute(&df, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    let ends = volas_directive::states_at(&df, "ema:5", 20).unwrap();
    let carried = volas_directive::resume_states(&df.slice_data(0, 20).unwrap(), &node, Default::default()).unwrap();
    assert_eq!(ends, Some((carried.state.unwrap(), carried.before)));
    // a selection's first row: replayed over its lead, with no state before it
    let sub = df.rows(10, 30, &Replayer).unwrap();
    let first = volas_directive::resume_states(&df.slice_data(0, 11).unwrap(), &node, Default::default()).unwrap().state;
    assert_eq!(volas_directive::states_at(&sub, "ema:5", 1).unwrap(), Some((first.unwrap(), None)));
    let boundary = Replayer.boundary(&df, "ema:5", 7).unwrap().unwrap();
    assert_eq!((boundary.at, boundary.state.map(|state| state.to_vec())), (6, volas_directive::resume_states(&df.slice_data(0, 7).unwrap(), &node, Default::default()).unwrap().state));
    assert_eq!(Replayer.boundary(&df, "ema:5", 0).unwrap(), None); // no row before the first
    // states farther than the anchor spacing from the nearest point the frame keeps (a
    // history with no anchors) are not replayed
    let mut long = closes(2 * volas_core::dataframe::ANCHOR_SPACING);
    long.set_column("ema:5", execute(&long, &node, Default::default()).unwrap()).unwrap();
    long.set_computed("ema:5", std::sync::Arc::new(node.clone()), volas_directive::lookback::reach(&node)).unwrap();
    assert_eq!(volas_directive::states_at(&long, "ema:5", long.height()).unwrap(), None);
    // a name that is not a cached column, or one that does not parse, has no history
    assert_eq!(Replayer.boundary(&df, "close", 7).unwrap(), None);
    assert_eq!(volas_directive::states_at(&df, "ema:", 20).unwrap(), None);
}

/// A computation over a long history keeps the checkpoints of a recursion carried by its
/// state at the anchor rows it passes — each the one a capture there gives — and its
/// states are the full computation's; a frame whose row 0 is past position 0 keeps them
/// at the same absolute rows; a directive that is no such recursion keeps none.
#[test]
fn a_computation_over_a_long_history_keeps_its_anchors() {
    use volas_core::dataframe::ANCHOR_SPACING as S;
    use volas_directive::exec::{capture, initial_state};
    let n = 3 * S + 7;
    let df = closes(n);
    for text in ["ema:5", "ema:5@(ma:3)"] {
        let node = parse(text).unwrap();
        let carried = volas_directive::resume_states(&df, &node, Default::default()).unwrap();
        let rows: Vec<usize> = carried.anchors.iter().map(|cp| cp.at).collect();
        assert_eq!(rows, vec![S - 1, 2 * S - 1, 3 * S - 1], "{text}");
        for cp in &carried.anchors {
            assert_eq!(Some(cp), capture(&df, &node, cp.at + 1, Default::default()).unwrap().as_ref(), "{text}");
        }
        assert_eq!(carried.state, initial_state(&df, &node, n, Default::default()).unwrap(), "{text}");
        assert_eq!(carried.before, initial_state(&df, &node, n - 1, Default::default()).unwrap(), "{text}");
    }
    let node = parse("ema:5").unwrap();
    let later = df.slice_data(10, n).unwrap();
    let rows: Vec<usize> = volas_directive::resume_states(&later, &node, Default::default()).unwrap().anchors.iter().map(|cp| cp.at).collect();
    assert_eq!(rows, vec![S - 1, 2 * S - 1, 3 * S - 1]);
    let finite = parse("ma:5").unwrap();
    assert!(volas_directive::resume_states(&df, &finite, Default::default()).unwrap().anchors.is_empty());
    assert_eq!(volas_directive::exec::execute_with_states_and_anchors(&df, &finite, Default::default()).unwrap().3.len(), 3);
    // an anchor at the row before the last: the state before the last is the anchor's
    let short = closes(S + 1);
    let carried = volas_directive::resume_states(&short, &node, Default::default()).unwrap();
    assert_eq!(carried.anchors.iter().map(|cp| cp.at).collect::<Vec<_>>(), vec![S - 1]);
    assert_eq!(carried.before, initial_state(&short, &node, S, Default::default()).unwrap());
    assert_eq!(carried.state, initial_state(&short, &node, S + 1, Default::default()).unwrap());
}

/// Every checkpoint carries the same framed state as a full prefix, including chains
/// and complete-row compaction at raw anchor boundaries.
#[test]
fn same_pass_anchors_match_prefix_continuations() {
    use volas_directive::exec::{execute_with_states_and_anchors, initial_state};
    for origin in [0, 17] {
        for missing in [false, true] {
            let n = 1600;
            let close: Vec<f64> = (0..n).map(|i| if missing && (i % 19 == 0 || (490..530).contains(&i)) {
                f64::NAN
            } else { 100.0 + (i as f64 * 0.7).sin() }).collect();
            let df = DataFrame::new(
                ["close", "open", "high", "low", "volume"].map(String::from).to_vec(),
                vec![Column::f64(close.clone()), Column::f64(close.iter().map(|x| x - 0.5).collect()),
                    Column::f64(close.iter().map(|x| x + 1.0).collect()), Column::f64(close.iter().map(|x| x - 1.0).collect()),
                    Column::f64(close.iter().map(|x| x * 10.0).collect())], None).unwrap().with_origin(origin).unwrap();
            for text in ["ema:20", "ma:20", "rocr100:20", "crsi", "close>ma:20", "ema:5@(ma:3)", "stochrsi.d:5,5,3,1",
                "dema:20", "tema:20", "t3:20", "kama:20", "rsi:20", "wma:20", "trima:20", "sum:20",
                "vwma:20", "cci:20", "boll.upper:20", "var:20", "stddev:20", "linearreg:20", "mfi:20",
                "hma:20", "bbi", "dpo:20", "kst", "coppock", "cog:20", "correl:20@close,open", "beta:20@close,open",
                "vr:20", "imi:20", "emv:20", "cmf:20", "ultosc", "relative_vigor", "relative_vigor.signal", "dkx", "dkx.ma",
                "wvad", "apo", "ppo", "bias", "dma", "macdext", "stoch.d", "stochf.d"] {
                let node = parse(text).unwrap();
                let (col, state, before, anchors) = execute_with_states_and_anchors(&df, &node, Default::default()).unwrap();
                let expected = execute(&df, &node, Default::default()).unwrap();
                assert!(col.to_f64_vec().unwrap().iter().zip(expected.to_f64_vec().unwrap()).all(|(a,b)| a.to_bits()==b.to_bits() || a.is_nan() && b.is_nan()), "{text}");
                assert_eq!(anchors.len(), 3, "{text}, origin {origin}, missing {missing}");
                for cp in anchors {
                    let end = cp.at + 1 - origin;
                    let want = initial_state(&df, &node, end, Default::default()).unwrap().unwrap();
                    assert_eq!(format!("{:?}", cp.state.unwrap()), format!("{want:?}"), "{text} row {} origin {origin}, missing {missing}", cp.at);
                }
                assert_eq!(format!("{state:?}"), format!("{:?}", initial_state(&df, &node, n, Default::default()).unwrap()), "{text}");
                assert_eq!(format!("{before:?}"), format!("{:?}", initial_state(&df, &node, n - 1, Default::default()).unwrap()), "{text}");
            }
        }
    }
}

#[test]
fn relative_vigor_uses_columns_with_a_known_input_band() {
    use volas_core::missing::InputFact;

    let names = ["open", "high", "low", "close"].map(String::from).to_vec();
    let columns = [10., 12., 8., 11.].map(|price| Column::f64(vec![price; 12]));
    let df = DataFrame::new(names, columns.into(), None).unwrap();
    for name in df.names() {
        assert_eq!(df.column(name).unwrap().input_fact_with_floor(), InputFact::WithinBand);
    }

    let node = parse("relative_vigor:3").unwrap();
    let direct = execute(&df, &node, Default::default()).unwrap();
    let (carried, state, _, _) = volas_directive::exec::execute_with_states_and_anchors(&df, &node, Default::default()).unwrap();
    assert!(state.is_some());
    for column in [direct, carried] {
        assert!(column.as_f64().is_some());
        assert!((0..5).all(|row| !column.is_valid(row)));
        let values = column.to_f64_vec().unwrap();
        assert!(values[..5].iter().all(|value| value.is_nan()));
        assert_eq!(values[5..], [0.25; 7]);
    }
}

/// A newer retained boundary checkpoint wins over an older usable anchor.
#[test]
fn replay_starts_from_the_newest_available_checkpoint() {
    use volas_directive::exec::{capture, initial_state};
    let mut df = closes(1200);
    let node = parse("ema:5").unwrap();
    let values = execute(&df, &node, Default::default()).unwrap();
    checkpoints::install_words(&mut df, "ema:5", &node, values, [None, None], Vec::new());
    df.keep_computed_anchors("ema:5", vec![capture(&df, &node, 512, Default::default()).unwrap().unwrap()]).unwrap();
    df.set_computed_checkpoint("ema:5", Ok(capture(&df, &node, 901, Default::default()).unwrap().unwrap())).unwrap();
    let (state, before) = Replayer.continuation(&df, "ema:5", 1101).unwrap().unwrap();
    assert_eq!(Some(state), initial_state(&df, &node, 1101, Default::default()).unwrap());
    assert_eq!(before, initial_state(&df, &node, 1100, Default::default()).unwrap());
}

/// Checkpoints keep kernel inputs, while raw operands still retain the prefix needed
/// to evaluate the first new row after a checkpoint.
#[test]
fn checkpoint_replay_keeps_stateless_operand_prefix_rows() {
    use volas_directive::exec::{execute_with_states_and_anchors, initial_state};
    for text in ["ema:20@(change:)", "ema:20@(roc:7)", "ema:20@(close//open)"] {
        let n = 1200;
        let close: Vec<_> = (0..n).map(|i|100.0+(i as f64*0.7).sin()).collect();
        let open: Vec<_> = (0..n).map(|i|100.0+(i as f64*0.5).cos()).collect();
        let mut df=DataFrame::new(vec!["close".into(),"open".into()],vec![Column::f64(close),Column::f64(open)],None).unwrap();
        let node=parse(text).unwrap();
        let (column,state,before,anchors)=execute_with_states_and_anchors(&df, &node, Default::default()).unwrap();
        checkpoints::install_words(&mut df, text, &node, column, [state, before], anchors);
        let part=df.rows(900,1100,&Replayer).unwrap();
        let got=Replayer.continuation(&part,text,part.height()).unwrap().unwrap();
        assert_eq!(format!("{:?}",Some(got.0)),format!("{:?}",initial_state(&df, &node, 1100, Default::default()).unwrap()),"{text}");
        assert_eq!(format!("{:?}",got.1),format!("{:?}",initial_state(&df, &node, 1099, Default::default()).unwrap()),"{text}");
    }
}

#[test]
fn default_series_classification_distinguishes_bound_data_and_explicit_operands() {
    use volas_directive::{bind_frame, parse, uses_default_series};
    for text in ["close", "obv", "ema:2", "atr:14"] {
        assert!(uses_default_series(&parse(text).unwrap()), "{text}");
    }
    for text in ["2", "close+1", "ema:2@close", "ema:2@(close+open)"] {
        assert!(!uses_default_series(&parse(text).unwrap()), "{text}");
    }
    let data = bind_frame(&parse("close").unwrap(), &|name| name == "close", "close").unwrap();
    assert!(!uses_default_series(&data));
}

/// Persisted anchors share framed wire storage, while each borrowed range remains
/// independently resumable after the computing pass's temporary publication is gone.
#[test]
fn persisted_anchor_states_share_one_framed_word_pool() {
    let df=closes(1600);
    for text in ["ema:20", "ma:20", "crsi", "close>ma:20"] {
        let node=parse(text).unwrap();
        let (_,_,_,anchors)=volas_directive::exec::execute_with_states_and_anchors(&df, &node, Default::default()).unwrap();
        assert_eq!(anchors.len(),3);
        for adjacent in anchors.windows(2) {
            let left=adjacent[0].state.as_ref().unwrap();
            let right=adjacent[1].state.as_ref().unwrap();
            assert_eq!(left.as_ptr().wrapping_add(left.len()),right.as_ptr(),"{text}");
        }
        let cp=anchors[0].clone();
        drop(anchors);
        let (_,replayed)=volas_directive::exec::replay(&df,&node,&cp,1200,df.origin()).unwrap().unwrap();
        let expected=volas_directive::exec::initial_state(&df, &node, 1200, Default::default()).unwrap().unwrap();
        assert_eq!(format!("{:?}",replayed.state.unwrap()),format!("{expected:?}"),"{text}");
    }
}

/// Periodic anchors start at the first grid boundary after structural warm-up.
/// Slices before it still carry the partial seed needed to resume.
#[test]
fn anchor_boundaries_before_a_long_seed_remain_resumable() {
    use volas_directive::exec::{execute_with_states_and_anchors, execute_resume, initial_state};
    for origin in [0, 17] {
        for mode in ["clean", "leading", "interior"] {
            let n = 4096;
            let close: Vec<_> = (0..n).map(|i| {
                if mode == "leading" && i < 1300 || mode == "interior" && (i % 7 == 0 || (490..1050).contains(&i)) { f64::NAN }
                else { 100.0 + (i as f64 * 0.7).sin() }
            }).collect();
            let source = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap().with_origin(origin).unwrap();
            for (text, spacing) in [("ema:1000", 512), ("rsi:1000", 512),
                ("crsi:3,2,1000", 2160), ("crsi:1000,2,100", 512)] {
                let node = parse(text).unwrap();
                let (column, state, before, anchors) = execute_with_states_and_anchors(&source, &node, Default::default()).unwrap();
                let seed = volas_directive::lookback::lookback(&node) + 1;
                let ends: Vec<_> = (spacing - origin % spacing..n).step_by(spacing)
                    .filter(|&end| (0..end).filter(|&row| source.column("close").unwrap().is_valid(row)).count() >= seed)
                    .collect();
                assert_eq!(anchors.iter().map(|cp| cp.at + 1 - origin).collect::<Vec<_>>(), ends, "{text}, {mode}, origin{origin}");
                for cp in &anchors {
                    let expected = initial_state(&source, &node, cp.at + 1 - origin, Default::default()).unwrap().unwrap();
                    assert_eq!(format!("{:?}", cp.state.as_ref().unwrap()), format!("{expected:?}"), "{text}, {mode}, origin{origin}, at{}", cp.at);
                }
                let expected = execute(&source, &node, Default::default()).unwrap().to_f64_vec().unwrap();
                let mut cached = source.clone();
                checkpoints::install_words(&mut cached, text, &node, column, [state, before], anchors);
                let mut part = cached.rows(600, 900, &Replayer).unwrap();
                let (carried, _) = Replayer.continuation(&part, text, part.height()).unwrap().unwrap();
                assert_eq!(format!("{carried:?}"), format!("{:?}", initial_state(&source, &node, 900, Default::default()).unwrap().unwrap()), "derived {text}, {mode}, origin{origin}");
                let binding = checkpoints::binding(&part, &node, origin, origin + 900);
                let carried = volas_core::Checkpoint::with_state(binding, carried.try_into().unwrap()).unwrap();
                let rows = DataFrame::new(vec!["close".into()], vec![source.column("close").unwrap().slice(900, 1800).unwrap()], None).unwrap();
                part.append(&rows).unwrap();
                let (tail, next) = execute_resume(&part, &node, &carried, 300..part.height(), origin, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
                assert!(tail.to_f64_vec().unwrap().iter().zip(&expected[900..1800]).all(|(a,b)| a.to_bits()==b.to_bits() || a.is_nan() && b.is_nan()), "append {text}, {mode}, origin{origin}");
                assert_eq!(format!("{:?}", next.state.as_deref().unwrap()), format!("{:?}", initial_state(&source, &node, 1800, Default::default()).unwrap().unwrap()), "append state {text}, {mode}, origin{origin}");
            }
        }
    }
}

#[test]
fn a_short_first_anchor_replays_when_the_frame_holds_its_nonzero_history_start() {
    use volas_directive::exec::{execute_for_cache, initial_state};

    let mut frame = closes(620).with_origin(511).unwrap();
    let close = frame.column("close").unwrap().to_f64_vec().unwrap();
    frame.set_column("high", Column::f64(close.iter().map(|x| x + 1.0).collect())).unwrap();
    frame.set_column("low", Column::f64(close.iter().map(|x| x - 1.0).collect())).unwrap();
    let text = "ema:5@(willr:5)";
    let node = parse(text).unwrap();
    assert_eq!(node.resume_rows(), 4);
    let (column, state, before, anchors) = execute_for_cache(&frame, &node, Default::default()).unwrap();
    assert_eq!(anchors[0].at, 1023);
    let seed = initial_state(&frame, &node, 1024 - frame.origin(), Default::default()).unwrap().unwrap();
    assert_eq!(anchors[0].state.as_deref(), Some(seed.as_slice()));
    checkpoints::install_words(&mut frame, text, &node, column, [state, before], anchors);

    let end = 17;
    let absolute = frame.origin() + end - 1;
    let want = initial_state(&frame, &node, end, Default::default()).unwrap().unwrap();
    let want_before = initial_state(&frame, &node, end - 1, Default::default()).unwrap().unwrap();
    let boundary = Replayer.boundary(&frame, text, end).unwrap().expect("the frame holds the start of the history");
    assert_eq!(boundary.at, absolute);
    assert_eq!(boundary.state.unwrap().to_vec(), want);
    assert_eq!(volas_directive::states_at(&frame, text, end).unwrap(), Some((want, Some(want_before))));
}

fn warming_integer_checkpoint() -> (DataFrame, std::rc::Rc<volas_directive::Ast>) {
    let text = "ema:3+wma:600";
    let node = parse(text).unwrap();
    let full = DataFrame::new(vec!["close".into()],
        vec![Column::i64((1..=580).collect())], None).unwrap();
    let point = volas_directive::exec::checkpoint(&full, &node, None, 550, true, Default::default()).unwrap().unwrap();
    let values = execute(&full, &node, Default::default()).unwrap().slice(550, 580).unwrap();
    let mut frame = checkpoints::retained(&full, 550);
    let reach = volas_directive::lookback::reach(&node);
    frame.set_computed_column(text, values, std::sync::Arc::new((*node).clone()),
        reach, point.binding().key.clone(), Default::default()).unwrap();
    let mut snapshot = frame.continuation().unwrap();
    snapshot.source_history = full.continuation().unwrap().source_history;
    snapshot.computed[0].since = 0;
    snapshot.computed[0].checkpoint = Some(point);
    let frame = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap()
        .with_continuation(snapshot, |_| Ok((std::sync::Arc::new((*node).clone()), reach)),
            |_, carried| match carried {
                volas_core::dataframe::Carried::Checkpoint(point) => volas_directive::exec::validate_checkpoint_record(
                    &node, &point.binding().key, point.binding().options, point.binding().history_start, point).is_ok(),
                volas_core::dataframe::Carried::State { .. } => false,
            }).unwrap();
    (frame, node)
}

#[test]
fn cached_raw_and_deferred_replay_respect_the_request_cap() {
    use volas_core::{Checkpoint, MemoryBudget, VolasError};
    use volas_directive::frame_runtime::replay_cached;

    for (text, lead, raw) in [
        ("ema:3+wma:600", 0, true),
        ("ema:3+wma:600", 10, true),
        ("mavp:2,32,3@close,p", 0, true),
        ("mavp:2,32,3@close,p", 0, false),
    ] {
        let node = parse(text).unwrap();
        let reach = volas_directive::lookback::reach(&node);
        let source = if text.starts_with("mavp") {
            let mut frame = closes(640);
            frame.set_column("p", Column::f64((0..640).map(|i| if i < 580 { 2.0 } else { 32.0 }).collect())).unwrap();
            frame
        } else {
            closes(640)
        };
        let values = execute(&source, &node, Default::default()).unwrap();
        let start = 550;
        let prefix = source.slice_data(0, 580).unwrap();
        let mut frame = checkpoints::retained(&prefix, start);
        let key = checkpoints::binding(&source, &node, 0, 580).key;
        frame.set_computed_column(text, values.slice(start, 580).unwrap(), std::sync::Arc::new((*node).clone()),
            reach, key, Default::default()).unwrap();
        let mut carried = frame.continuation().unwrap();
        let end = start - lead;
        let data_rows = |first, last| source.names().iter().map(|name| {
            (name.clone(), source.column(name).unwrap().slice(first, last).unwrap())
        }).collect();
        if lead > 0 {
            carried.lead_rows = lead;
            carried.lead = data_rows(end, start);
        }
        let metadata = &mut carried.computed[0];
        metadata.since = 0;
        carried.source_history = prefix.continuation().unwrap().source_history;
        metadata.checkpoint = if raw {
            Some(Checkpoint::with_raw(checkpoints::binding(&source, &node, 0, end), data_rows(0, end)).unwrap())
        } else {
            volas_directive::exec::capture(&source, &node, end, Default::default()).unwrap()
        };
        assert_eq!(metadata.checkpoint.as_ref().unwrap().state.is_none(), raw);
        let plain = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
        let mut frame = plain.with_continuation(carried, |_| Ok((std::sync::Arc::new((*node).clone()), reach)),
            |_, input| match input {
                volas_core::dataframe::Carried::Checkpoint(point) => volas_directive::exec::validate_checkpoint_record(
                    &node, &point.binding().key, Default::default(), 0, point).is_ok(),
                volas_core::dataframe::Carried::State { binding, words } => volas_directive::exec::validate_state_record_by(
                    &node, &binding.key, Default::default(), 0, binding, words.len(), |i| words[i]).is_ok(),
            }).unwrap();
        frame.append(&source.slice_data(580, 640).unwrap()).unwrap();
        assert_eq!(frame.lead_rows(), lead);
        assert!(frame.has_stale_computed());
        let before = frame.continuation().unwrap();
        let existing: Vec<_> = frame.column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits()).collect();
        let span = (30, frame.height(), 0);
        let cap = if lead == 0 { volas_core::CheckpointRef::HEADER_BYTES as u64 + 32 } else { 4096 };
        let mut limited = MemoryBudget::with_cap(Some(cap));
        let result = replay_cached(&mut frame, text, &node, span, None, &mut limited);
        assert!(matches!(result, Err(VolasError::Memory(_))), "{text}, lead {lead}, raw {raw}");
        assert_eq!(limited.committed(), 0);
        assert_eq!(format!("{:?}", frame.continuation().unwrap()), format!("{before:?}"));
        assert_eq!(frame.column(text).unwrap().as_f64().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), existing);

        replay_cached(&mut frame, text, &node, span, None, &mut MemoryBudget::host_default()).unwrap();
        let want = &values.as_f64().unwrap()[start..];
        assert!(frame.column(text).unwrap().as_f64().unwrap().iter().zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()), "{text}");
        assert!(!frame.has_stale_computed());
    }
}

#[test]
fn numeric_widening_requires_a_new_raw_checkpoint_binding() {
    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    let checkpoint = frame.computed_checkpoint(text).unwrap().clone();
    assert!(!checkpoint.raw.is_empty());
    frame.set_column("close", Column::f64(vec![100.5; 30])).unwrap();
    assert!(volas_directive::exec::replay(&frame, &node, &checkpoint, frame.height(), 0).unwrap().is_none());
    let mut widened = (1..=550).map(f64::from).collect::<Vec<_>>();
    widened.extend([100.5; 30]);
    let source = DataFrame::new(vec!["close".into()], vec![Column::f64(widened)], None).unwrap();
    let point = volas_directive::exec::checkpoint(&source, &node, None, 550, true, Default::default()).unwrap().unwrap();
    let tail = checkpoints::retained(&source, 550);
    let (values, _) = volas_directive::exec::replay(&tail, &node, &point, tail.height(), 0).unwrap().unwrap();
    assert_eq!(values.len(), 30);
    assert_eq!(values.null_count(), 30);
}

#[test]
fn refreshing_a_widened_suffix_rebinds_its_raw_boundary() {
    use volas_directive::frame_runtime::refresh_cached;

    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    let extra = DataFrame::new(vec!["close".into()], vec![Column::i64((581..=620).collect())], None).unwrap();
    frame.append(&extra).unwrap();
    refresh_cached(&mut frame, Some(text), None).1.unwrap();
    assert!(frame.computed_resume_buffer(text).is_some());
    let old = frame.computed_checkpoint(text).unwrap().binding().clone();

    let edit = frame.height() - 1;
    let mut prices: Vec<f64> = (1..620).map(f64::from).collect();
    prices.push(620.5);
    frame.set_column_preserving_prefix("close", Column::f64(prices[550..].to_vec()), edit).unwrap();
    let (published, refresh) = refresh_cached(&mut frame, Some(text), None);
    refresh.unwrap();
    assert!(published);
    let boundary = frame.computed_checkpoint(text).unwrap();
    assert_ne!(boundary.binding().key, old.key);
    assert_eq!(boundary.binding().source, old.source);
    assert_eq!(boundary.binding().covered, old.covered);
    assert_eq!(boundary.raw[0].1.dtype(), volas_core::DType::F64);
    assert_eq!(frame.computed_state_binding(text, false).unwrap().key, boundary.binding().key);

    let full = DataFrame::new(vec!["close".into()], vec![Column::f64(prices)], None).unwrap();
    let expected = execute(&full, &node, Default::default()).unwrap().slice(550, 620).unwrap();
    assert!(frame.column(text).unwrap().equals(&expected));
}

#[test]
fn replacing_a_raw_checkpoint_input_with_text_is_refused_before_writing() {
    let (mut frame, _) = warming_integer_checkpoint();
    assert_eq!(frame.lead_rows(), 0);
    assert!(frame.set_column("close", Column::str(vec!["bad".into(); 30])).is_err());
    assert_eq!(frame.column("close").unwrap().dtype(), volas_core::DType::I64);
}

#[test]
fn a_directive_cannot_emit_rounded_absolute_extremum_positions() {
    let frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1., 2.])], None)
        .unwrap().with_origin(1usize << 53).unwrap();
    for text in ["maxindex:2", "minindex:2", "minmaxindex.min:2", "minmaxindex.max:2"] {
        let node = parse(text).unwrap();
        assert!(matches!(execute(&frame, &node, Default::default()), Err(volas_core::VolasError::Overflow(_))), "{text}");
    }
}

#[test]
fn data_writes_cannot_make_a_widened_raw_checkpoint_inexact() {
    let text = "ema:3+wma:600";
    let node = parse(text).unwrap();
    let mut source = closes(580);
    let (values, _, _, anchors) = volas_directive::exec::execute_for_cache(&source, &node, Default::default()).unwrap();
    let key = checkpoints::binding(&source, &node, source.origin(), source.origin() + source.height()).key;
    source.set_computed_column(text, values, std::sync::Arc::new((*node).clone()),
        volas_directive::lookback::reach(&node), key, Default::default()).unwrap();
    source.keep_computed_anchors(text, anchors).unwrap();
    let mut frame = source.rows(550, 580, &Replayer).unwrap();
    frame.set_column("close", Column::i64(vec![1; 30])).unwrap();
    let before = frame.clone();
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![(1i64 << 53) + 1])], None).unwrap();
    assert!(matches!(frame.append(&incoming), Err(volas_core::VolasError::DType(_))));
    assert!(frame.equals(&before));
}

#[test]
fn recomputing_from_row_zero_retires_the_previous_historys_checkpoint() {
    let (mut frame, node) = warming_integer_checkpoint();
    let text = "ema:3+wma:600";
    assert!(frame.computed_checkpoint(text).is_some());
    let tail = Column::f64(vec![f64::NAN; frame.height()]);
    let source_binding = Some(checkpoints::binding(&frame, &node, frame.origin(), frame.origin() + frame.height()));
    frame.publish_computed(text, volas_core::dataframe::CachePublication::Rows {
        source_binding,
        from: 0, tail: &tail, continues: false, states: volas_core::dataframe::CacheStates::Unchanged, anchors: Vec::new(), pending: None,
    }).unwrap();
    let continuation = frame.continuation().unwrap();
    assert_eq!(continuation.computed[0].since, frame.origin());
    assert!(continuation.computed[0].checkpoint.is_none());
}
