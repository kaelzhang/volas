use super::*;

fn limited_workspace(bytes: usize) -> AdmittedWorkspace {
    use volas_core::materialization::{MaterializationPlan, MemoryBudget};

    let mut plan = MaterializationPlan::new("mavp test workspace", 1);
    let slot = plan.push_workspace(0, bytes as u128);
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut admitted = plan.admit(&mut budget).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[test]
fn finite_mavp_refuses_stage_scratch_without_appending_values() {
    let mavp = Mavp::new(&[2, 3, 0].map(ArgValue::Usize));
    let real = [10.0, 20.0, 30.0, 40.0];
    let periods = [2.0; 4];
    let state = mavp.pass(&real[..3], &periods[..3], 0, &[]).unwrap().unwrap().after;
    let mut out = Vec::with_capacity(2);
    out.push(-0.0_f64);
    // The current stage table and both output words fit, but the stage scratch does not.
    let storage = limited_workspace((state.len() + out.capacity()) * size_of::<f64>());
    let result = mavp.with_storage(Some(storage)).resume(&real, &periods, (0, 0), &state, 3, &mut out);
    assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn finite_mavp_refuses_first_stage_table_growth_without_appending_values() {
    let mavp = Mavp::new(&[2, 3, 0].map(ArgValue::Usize));
    let real = [10.0, 20.0, 30.0, 40.0];
    let periods = [2.0, 2.0, f64::NAN, 2.0];
    let state = mavp.pass(&real[..3], &periods[..3], 0, &[]).unwrap().unwrap().after;
    assert_eq!(state, [3.0]);
    let mut out = Vec::with_capacity(2);
    out.push(-0.0_f64);
    // This workspace fits the original empty table and output, with no room for a stage.
    let storage = limited_workspace((state.len() + out.capacity()) * size_of::<f64>());
    let result = mavp.with_storage(Some(storage)).resume(&real, &periods, (0, 0), &state, 3, &mut out);
    assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn finite_mavp_refuses_restarting_a_dormant_stage_without_appending_values() {
    let mavp = Mavp::new(&[2, 3, 0].map(ArgValue::Usize));
    let prior = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    // Period two was last selected at row two. Its missed rows are gone, but
    // the last two retained prices suffice to restart its finite window.
    let periods = [2.0, 2.0, 2.0, 3.0, 3.0, 3.0];
    let state = mavp.pass(&prior, &periods, 0, &[]).unwrap().unwrap().after;
    let mut out = Vec::with_capacity(2);
    out.push(-0.0_f64);
    let storage = limited_workspace((state.len() + out.capacity()) * size_of::<f64>());
    let result = mavp.with_storage(Some(storage)).resume(&[50.0, 60.0, 70.0], &[2.0; 3], (4, 0), &state, 2, &mut out);
    assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn warm_mavp_refuses_output_reservation_without_appending_values() {
    let mavp = Mavp::new(&[2, 8, 1].map(ArgValue::Usize));
    let real = [10.0, 20.0, 30.0];
    let periods = [2.0; 3];
    let state = mavp.seal(&real[..1], &periods[..1]).unwrap().unwrap();
    let mut out = vec![-0.0_f64];
    // The warm cursor fits, but the existing output word and both new words do not.
    let storage = limited_workspace(2 * size_of::<f64>());
    let result = mavp.with_storage(Some(storage)).resume_values(&real, &periods, &state, 1, &mut out);
    assert!(matches!(result, Err(volas_core::VolasError::Memory(_))), "{result:?}");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn cached_mavp_carries_only_complete_input_rows_during_warmup() {
    let df = volas_core::DataFrame::new(vec!["close".into(), "periods".into()], vec![
        volas_core::Column::f64(vec![1.0, f64::NAN, f64::NAN]),
        volas_core::Column::f64(vec![2.0; 3]),
    ], None).unwrap();
    let node = crate::parse("mavp:2,2,1@close,periods").unwrap();
    let (values, after, _, _) = crate::session_fixtures::execute_for_cache(&df, &node, volas_compute::IndicatorOptions::default()).unwrap();
    assert!(values.as_f64().unwrap().iter().all(|x| x.is_nan()));
    assert!(crate::exec::admits_state(&node, &after.unwrap()));
}

#[test]
fn an_empty_mavp_stage_bank_needs_no_stage_scratch() {
    use volas_core::materialization::{MaterializationPlan, MemoryBudget};

    let mut plan = MaterializationPlan::new("empty mavp stages", 1);
    let slot = plan.push_workspace(0, 16);
    let mut budget = MemoryBudget::with_cap(Some(16));
    let mut admitted = plan.admit(&mut budget).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();

    let mavp = Mavp::new(&[2, 10, 7].map(ArgValue::Usize)).with_storage(Some(workspace));
    let mut values = Vec::with_capacity(1);
    let state = mavp.recursive_resume(&[4.0], &[4.0], &[0.0, 0.0], 0, &mut values).unwrap().unwrap();
    assert_eq!(state, [1.0, 0.0]);
    assert_eq!(values.len(), 1);
    assert!(values[0].is_nan());
}

#[test]
fn a_declined_recursive_resume_keeps_earlier_output_words() {
    let mavp = Mavp::new(&[2, 3, 1].map(ArgValue::Usize));
    let real: Vec<_> = (1..=10).map(f64::from).collect();
    let mut periods = vec![2.0; real.len()];
    let from = real.len() - 2;
    periods[from + 1] = 3.0;
    let state = mavp.pass(&real[..from], &periods[..from], 0, &[]).unwrap().unwrap().after;
    let mut out = vec![-0.0, 42.0];
    assert!(mavp.resume(&real, &periods, (0, 0), &state, from, &mut out).unwrap().is_none());
    assert_eq!(out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
}

#[test]
fn a_declined_finite_resume_keeps_earlier_output_words() {
    let mavp = Mavp::new(&[2, 3, 0].map(ArgValue::Usize));
    let real: Vec<_> = (1..=10).map(f64::from).collect();
    let mut periods = vec![2.0; real.len()];
    periods[5] = 3.0;
    let from = real.len() - 2;
    periods[from + 1] = 3.0;
    let mut state = mavp.pass(&real[..from], &periods[..from], 0, &[]).unwrap().unwrap().after;
    let stride = 2 + mavp.stage(3).state_len();
    state[2 + stride] = real.len() as f64;
    let mut out = vec![-0.0, 42.0];
    assert!(mavp.resume(&real, &periods, (0, 0), &state, from, &mut out).unwrap().is_none());
    assert_eq!(out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
}

#[test]
fn finite_mavp_checkpoints_keep_only_periods_selected_before_the_mark() {
    let args = [2, 10, 0].map(ArgValue::Usize);
    let mavp = Mavp::new(&args);
    let real: Vec<_> = (1..=24).map(f64::from).collect();
    let mut periods = vec![2.0; real.len()];
    periods[16] = 7.0;
    periods[23] = 5.0;
    let pass = mavp.pass(&real, &periods, 10, &[12, 17]).unwrap().unwrap();
    let stage = mavp.stage(10);
    assert_eq!(stage.carried_inputs(), 0);
    let width = 2 + stage.state_len();
    let early = pass.points.at(12).unwrap();
    let late = pass.points.at(17).unwrap();
    assert_eq!(early.len(), 1 + width);
    assert_eq!(late.len(), 1 + 2 * width);
    assert_eq!(pass.before.len(), late.len());
    assert_eq!(pass.after.len(), late.len() + width);

    let mut out = Vec::new();
    mavp.resume(&real, &periods, (10, 0), early, 12, &mut out).unwrap().unwrap();
    assert_eq!(out, pass.values.as_f64().unwrap()[12..]);

    let duplicate: Vec<_> = early.iter().chain(&early[1..]).copied().collect();
    assert!(mavp.resume(&real, &periods, (10, 0), &duplicate, 12, &mut Vec::new()).unwrap().is_none());
}

#[test]
fn recursive_states_keep_selected_stages_and_one_shared_tail() {
    for matype in [1, 3, 4, 6, 7, 8] {
        let mavp = Mavp::new(&[1, 20, matype].map(ArgValue::Usize));
        let real: Vec<_> = (0..180).map(f64::from).collect();
        let mut periods = vec![2.0; real.len()];
        periods[160] = 7.0;
        let pass = mavp.pass(&real, &periods, 0, &[150, 161]).unwrap().unwrap();
        let stride = mavp.recursive_layout(&pass.after).unwrap().stride;
        let early = pass.points.at(150).unwrap();
        assert_eq!(early.len(), HEADER + mavp.stage(2).carried_inputs() + stride);
        let sealed = mavp.seal(&real[..150], &periods[..150]).unwrap().unwrap();
        assert_eq!(mavp.live(&sealed).unwrap().as_deref(), Some(early));
        let mut out = Vec::new();
        let advanced = mavp.resume(&real, &periods, (0, 0), &sealed, 150, &mut out).unwrap().unwrap();
        assert_eq!(out, pass.values.as_f64().unwrap()[150..]);
        assert_eq!(mavp.live(&advanced).unwrap().as_deref(), Some(pass.after.as_slice()));
    }
}

#[test]
fn a_live_mavp_without_complete_rows_does_not_carry_boundary_seeds() {
    let mavp = Mavp::new(&[2, 10, 1].map(ArgValue::Usize));
    let empty = mavp.state(&[], &[], 0).unwrap().unwrap();
    let real = [101.0];
    let periods = [2.0];
    let mut values = Vec::new();
    let resumed = mavp.resume_preserved(&real, &periods, &empty, 0, &mut values).unwrap().unwrap();
    assert_eq!(resumed, mavp.state(&real, &periods, 0).unwrap().unwrap());
    assert!(values[0].is_nan());
}

#[test]
fn sealed_kernels_match_scalar_pass_through_warmup_and_multiple_boundaries() {
    for matype in [1, 3, 4, 6, 7, 8] {
        let mavp = Mavp::new(&[2, 19, matype].map(ArgValue::Usize));
        for scale in [1.0, f64::MAX / 8.0] {
            let real: Vec<_> = (0..240)
                .map(|i| scale * ((i as f64 * 0.271).cos() + 0.125))
                .collect();
            let periods = vec![2.0; real.len()];
            let mut checkpoint = mavp.seal(&real[..1], &periods[..1]).unwrap().unwrap();
            let mut from = 1;
            for end in [mavp.lookback, mavp.lookback + 1, mavp.lookback + 11, real.len()] {
                checkpoint = mavp.resume_preserved(&real[..end], &periods[..end],
                    &checkpoint, from, &mut Vec::new()).unwrap().unwrap();
                let full = mavp.seal(&real[..end], &periods[..end]).unwrap().unwrap();
                let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                assert_eq!(checkpoint.len(), full.len());
                assert!(checkpoint.iter().zip(&full).all(|(&a, &b)| same(a, b)),
                    "MA type {matype}, scale {scale}, boundary {end}");
                let layout = mavp.recursive_layout(&full).unwrap();
                let entries = layout.entries.chunks_exact(layout.stride);
                let periods = mavp.boundary_periods();
                assert_eq!(entries.len(), periods.clone().count());
                for (p, entry) in periods.zip(entries) {
                    let stage = mavp.stage(p);
                    let mut states = States::default();
                    // At these boundaries every aligned input has at least its
                    // warm-up rows, so even an unseeded stage publishes state.
                    stage.pass(&real[mavp.start(stage)..end], 0, &mut states).unwrap();
                    let words = states.after.unwrap();
                    assert!(entry[1..].iter().zip(&words[..layout.stride - 1]).all(|(&a, &b)| same(a, b)),
                        "MA type {matype}, scale {scale}, period {p}, boundary {end}");
                }
                from = end;
            }
        }
    }
}

/// A boundary checkpoint before the warm-up carries the shared tail the seeds of every
/// stage read: complete inputs, all finite. A tail word that is not (a pickle's) is
/// no state of the line — refused before a stage seeds from it, never a panic.
#[test]
fn a_shared_tail_holding_a_non_finite_word_is_refused() {
    for matype in [1, 3, 4, 6, 7, 8] {
        let mavp = Mavp::new(&[2, 10, matype].map(ArgValue::Usize));
        let real: Vec<_> = (0..40).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
        let periods = vec![5.0; real.len()];
        let early = mavp.seal(&real[..4], &periods[..4]).unwrap().unwrap();
        assert!(mavp.admits(&early) && early[0] as usize <= mavp.lookback, "MA type {matype}");
        let filled = HEADER + early[1] as usize;
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in [filled - 1, filled - 4] {
                let mut tampered = early.clone();
                tampered[at] = bad;
                assert!(!mavp.admits(&tampered), "MA type {matype}: word {at} = {bad}");
                assert!(mavp.resume_preserved(&real, &periods, &tampered, 4, &mut Vec::new()).unwrap().is_none());
            }
        }
    }
}

/// A finite average continues only a state of its own line ([`Mavp::admits`]): a
/// stage whose period the line does not declare, or whose cursor is no count, is
/// declined before a row is stepped — never carried on as a new stage beside it.
#[test]
fn a_finite_resume_declines_a_state_that_is_not_its_lines() {
    let mavp = Mavp::new(&[2, 10, 0].map(ArgValue::Usize));
    let real: Vec<_> = (1..=24).map(f64::from).collect();
    let periods = vec![2.0; real.len()];
    let pass = mavp.pass(&real, &periods, 0, &[12]).unwrap().unwrap();
    let own = pass.points.at(12).unwrap();
    assert!(mavp.admits(own) && mavp.resume(&real, &periods, (0, 0), own, 12, &mut Vec::new()).unwrap().is_some());
    for (at, word) in [(1, f64::NAN), (1, -5.0), (1, 1.5), (1, 11.0), (2, f64::NAN), (2, -1.0)] {
        let mut bad = own.to_vec();
        bad[at] = word;
        assert!(!mavp.admits(&bad), "word {at} = {word}");
        assert!(mavp.resume(&real, &periods, (0, 0), &bad, 12, &mut Vec::new()).unwrap().is_none(), "word {at} = {word}");
    }
}

/// A finite stage whose cursor is a valid count in `[start(stage), seen]` that has not
/// yet filled its window (such as a TRIMA stage at `seen = 5, cursor = 4` for `hi = 6`)
/// is admitted by its words alone and declined when `step` meets the rows; a cursor
/// outside `[start(stage), seen]` or an invalid stage slide word is refused outright.
#[test]
fn finite_trima_stage_distinguishes_unfilled_cursor_from_invalid_words() {
    let mavp = Mavp::new(&[2, 6, 5].map(ArgValue::Usize));
    let real: Vec<f64> = (10..22).map(f64::from).collect();
    let periods = vec![5.0; real.len()];
    let own = mavp.pass(&real[..11], &periods[..11], 0, &[]).unwrap().unwrap().after;
    assert_eq!(own[1], 5.0);

    // `lookback = 5`, `stage.lookback() = 4`, so `start(stage) = 1`.
    // `seen = 5`, `cursor = 4` puts the stage at `seed = 3` (delayed window still unfilled).
    let mut unfilled = own.clone();
    unfilled[0] = 5.0;
    unfilled[2] = 4.0;
    unfilled[3 + 8..3 + 12].copy_from_slice(&[f64::INFINITY, 0.0, 0.0, 4.0]);
    assert!(mavp.admits(&unfilled), "unfilled stage cursor with valid counts must be admitted");
    let mut out = vec![99.0];
    assert!(mavp.resume(&real, &periods, (0, 0), &unfilled, 11, &mut out).unwrap().is_none());
    assert_eq!(out, vec![99.0]);

    // Cursors before `start(stage) = 1`, past `seen = 5`, or non-counts are refused.
    for bad_cursor in [0.0, 6.0, -1.0, 1.5, f64::NAN, f64::INFINITY] {
        let mut bad = unfilled.clone();
        bad[2] = bad_cursor;
        assert!(!mavp.admits(&bad), "cursor={bad_cursor} must be refused");
        assert!(mavp.resume(&real, &periods, (0, 0), &bad, 11, &mut Vec::new()).unwrap().is_none());
    }

    // Invalid delayed-slide counts (`bad > a = 3` or `bad > pos`) stay refused.
    for bad_slide in [[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 3.0, 2.0]] {
        let mut bad = unfilled.clone();
        bad[3 + 8..3 + 12].copy_from_slice(&bad_slide);
        assert!(!mavp.admits(&bad), "slide={bad_slide:?} must be refused");
        assert!(mavp.resume(&real, &periods, (0, 0), &bad, 11, &mut Vec::new()).unwrap().is_none());
    }
}

/// The shared input tail holds at least what the widest stage it carries reads: a
/// shorter one is no state of the line, and keeping only some stages never reads the
/// rows seen and the tail length as inputs.
#[test]
fn a_shared_tail_shorter_than_its_widest_stage_reads_is_refused() {
    for matype in [1, 6, 8] {
        let mavp = Mavp::new(&[2, 10, matype].map(ArgValue::Usize));
        let real: Vec<_> = (0..60).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
        let periods = vec![10.0; real.len()];
        let own = mavp.state(&real, &periods, 0).unwrap().unwrap();
        let tail = own[1] as usize;
        assert!(tail == mavp.stage(10).carried_inputs() && mavp.admits(&own), "MA type {matype}");
        let mut short = own.clone();
        short.drain(HEADER..HEADER + 2);
        short[1] = (tail - 2) as f64;
        assert!(!mavp.admits(&short), "MA type {matype}");
        assert_eq!(mavp.live(&short).unwrap(), None, "MA type {matype}");
        // and a stage's complete count is a count
        for word in [f64::NAN, -1.0, 2.5] {
            let mut bad = own.clone();
            bad[HEADER + tail + 1] = word;
            assert!(!mavp.admits(&bad), "MA type {matype}: {word}");
        }
    }
}

#[test]
fn mavp_state_length_matches_the_actual_stage_layout() {
    let real: Vec<_> = (1..=240).map(f64::from).collect();
    for matype in 0..=8 {
        for (lo, hi) in [(1, 1), (1, 30), (2, 30), (7, 7), (3, 2)] {
            let mavp = Mavp::new(&[lo, hi, matype].map(ArgValue::Usize));
            let periods: Vec<_> = real.iter().map(|&x| x % 30.0 + 1.0).collect();
            let pass = mavp.pass(&real, &periods, 0, &[]).unwrap().unwrap();
            let selected = mavp.selection(&periods, 0).unwrap();
            let requested = selected.chunk_by(|left, right| left.0 == right.0).count();
            let width = if mavp.recursive() {
                let stage = mavp.stage(hi);
                let entries = requested - usize::from(selected.first().is_some_and(|&(period, _)| period == 1));
                HEADER + if entries == 0 { 0 } else { stage.carried_inputs() + (1 + Mavp::own_len(stage)) * entries }
            } else {
                1 + requested * (2 + mavp.stage(hi).state_len())
            };
            assert_eq!(pass.after.len(), width, "{lo}..={hi}, MA type {matype}");
            assert_eq!(mavp.state(&real, &periods, 0).unwrap(), Some(pass.after));
        }
    }
}

#[test]
fn mavp_with_missing_operands_fits_the_execution_plan() {
    let n = 2_404;
    let close = (0..n).map(|i| if i % 29 == 0 { f64::NAN } else { 100.0 + (i % 19) as f64 / 8.0 }).collect();
    let periods = (0..n).map(|i| if i % 31 == 0 { f64::NAN } else { [5.0, 10.0, 20.0, 50.0][i % 4] }).collect();
    let df = volas_core::DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![volas_core::Column::f64(close), volas_core::Column::f64(periods)],
        None,
    ).unwrap();
    let text = "mavp:1,128,1@close,p";
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame_resolved(&parsed, &|name| df.has_column(name).then(|| name.to_string())).unwrap();
    let expected = crate::exec::execute(&df, &node, volas_compute::IndicatorOptions::default()).unwrap();
    let (cached, _, _, _) = crate::session_fixtures::execute_for_cache(&df, &node, volas_compute::IndicatorOptions::default()).unwrap();
    assert_eq!(cached.len(), n);
    assert!(cached.as_f64().unwrap().iter().zip(expected.as_f64().unwrap())
        .all(|(cached, expected)| cached.to_bits() == expected.to_bits()));
}
