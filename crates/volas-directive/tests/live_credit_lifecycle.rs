//! Resident buffer accounting and transactional mutation of live frames.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::{bind_live_frame, parse, LiveFrame};

struct CountingAlloc;
thread_local! {
    static THREAD_LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static REFUSE_IDENTITY_GROWTH: Cell<bool> = const { Cell::new(false) };
}

fn thread_live_bytes() -> isize {
    THREAD_LIVE_BYTES.with(Cell::get)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 4 * size_of::<usize>()
            && layout.align() == align_of::<usize>()
            && REFUSE_IDENTITY_GROWTH.try_with(|on| on.replace(false)).unwrap_or(false)
        {
            return std::ptr::null_mut();
        }
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_add(layout.size() as isize)));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_sub(layout.size() as isize)));
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            let delta = new_size as isize - layout.size() as isize;
            let _ = THREAD_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_add(delta)));
        }
        out
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;
fn close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn installed(data: DataFrame, names: &[&str], budget: &mut MemoryBudget) -> LiveFrame {
    let mut live = LiveFrame::new(data).unwrap();
    for &name in names {
        let ast = bind_live_frame(&live, &parse(name).unwrap()).unwrap();
        live.install_computed(name, ast, IndicatorOptions::default(), budget).unwrap();
    }
    live
}

#[test]
fn compacted_and_sliced_anchor_views_cover_their_full_banks() {
    let mut budget = MemoryBudget::host_default();
    let baseline = thread_live_bytes();
    let mut parent = installed(close_df(&(0..60_000).map(f64::from).collect::<Vec<_>>()), &["ema:5", "rsi:5"], &mut budget);
    parent.append_rows(&close_df(&[60_000.0, 60_001.0]), &mut budget).unwrap();
    parent.refresh_cached(None, &mut budget).unwrap();
    parent.compact_to(2048, &mut budget).unwrap();
    assert_eq!(budget.committed(), parent.retained_bytes());
    assert!((thread_live_bytes() - baseline) as u128 <= budget.committed() + 8 * 1024);
    let slice = parent.slice_rows(256, 1_280, &mut budget).unwrap();
    assert!(budget.committed() >= parent.retained_bytes() + slice.retained_bytes());
    drop(parent);
    assert!(budget.committed() >= slice.retained_bytes());
    assert!((thread_live_bytes() - baseline) as u128 <= budget.committed() + 8 * 1024);
    assert_eq!(slice.frame().column("rsi:5").unwrap().get_f64(0), 100.0);
    drop(slice);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn retaining_a_slice_does_not_change_its_parent_reservation_or_buffers() {
    let mut budget = MemoryBudget::host_default();
    let values = Column::f64_with(vec![8.0; 5_000],
        volas_core::Validity::from_valid_iter(5_000, (0..5_000).map(|i| i % 3 != 1)).unwrap()).unwrap();
    let data = DataFrame::new(vec!["close".into()], vec![values], None).unwrap();
    let mut parent = installed(data, &["ma:200", "stddev:200"], &mut budget);
    parent.append_rows(&close_df(&[8.0; 10]), &mut budget).unwrap();
    parent.refresh_cached(None, &mut budget).unwrap();
    let before = (parent.retained_bytes(), parent.reservation_bytes(), budget.committed());
    for start in [1, 1_024, 2_500, 4_800] {
        let child = parent.slice_rows(start, parent.height(), &mut budget).unwrap();
        assert_eq!((parent.retained_bytes(), parent.reservation_bytes()), (before.0, before.1));
        assert_eq!(budget.committed(), before.0 + child.retained_bytes());
        drop(child);
        assert_eq!((parent.retained_bytes(), parent.reservation_bytes(), budget.committed()), before);
    }
}

#[test]
fn column_projection_charges_each_retained_state_holder() {
    let mut budget = MemoryBudget::host_default();
    let mut data = close_df(&vec![8.0; 5_000]);
    data.set_column("unused", Column::i32(vec![0; 5_000])).unwrap();
    let parent = installed(data, &["ma:4000"], &mut budget);
    let left = parent.drop_columns(&["unused"], &mut budget).unwrap();
    let right = parent.drop_columns(&["unused"], &mut budget).unwrap();
    assert!(budget.committed() >= parent.retained_bytes() + left.retained_bytes() + right.retained_bytes());
    drop(parent);
    assert!(budget.committed() >= left.retained_bytes() + right.retained_bytes());
    for fork in [left, right] {
        assert_eq!(fork.frame().column("ma:4000").unwrap().get_f64(4_999), 8.0);
    }
    assert_eq!(budget.committed(), 0);
}

#[test]
fn time_frame_cell_service_rejects_a_column_outside_the_schema() {
    let mut live = LiveFrame::new(close_df(&[8.0])).unwrap();
    let mut budget = MemoryBudget::host_default();
    let error = live.write_cells_with_tf(
        vec![(live.width(), vec![0], Column::f64(vec![9.0]))], None, &mut budget,
    ).unwrap_err();
    assert!(matches!(error, VolasError::Shape(_)));
    assert_eq!(live.frame().column("close").unwrap().get_f64(0), 8.0);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn allocation_refusal_during_append_preserves_values_labels_and_endpoint() {
    let mut budget = MemoryBudget::host_default();
    let mut live = installed(close_df(&vec![10.0; 6_000]), &["ema:5"], &mut budget);
    assert!(live.computed_anchors_ref("ema:5").unwrap().nearest(5_119).is_some());
    let before = live.continuation().unwrap();
    let before_credit = budget.committed();
    let incoming = close_df(&[11.0]);
    REFUSE_IDENTITY_GROWTH.with(|on| on.set(true));
    let error = live.append_rows(&incoming, &mut budget);
    let fired = REFUSE_IDENTITY_GROWTH.with(|on| !on.replace(false));
    assert!(fired, "the allocation refusal must be exercised");
    assert!(matches!(error, Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), before_credit);
    assert_eq!(live.origin(), 0);
    assert_eq!(live.height(), 6_000);
    assert_eq!(live.frame().index().label_at(5_999), volas_core::index::Label::I64(5_999));
    let close = live.frame().column("close").unwrap();
    assert_eq!(close.null_count(), 0);
    assert_eq!(close.as_f64().unwrap(), &[10.0; 6_000]);
    let endpoint = live.computed_state_binding("ema:5", false).unwrap();
    assert_eq!(endpoint.covered, 0..6_000);
    assert!(!live.has_stale_computed());
    assert_eq!(live.continuation().unwrap(), before);
}

#[test]
fn checkpoint_banks_refund_with_the_parent_even_when_a_child_moves_to_another_budget() {
    let mut first = MemoryBudget::with_cap(Some(2 * 1024 * 1024));
    let mut second = MemoryBudget::with_cap(Some(2 * 1024 * 1024));
    let mut blocked = MemoryBudget::with_cap(Some(0));
    let parent = installed(close_df(&[12.0; 6_000]), &["ema:5"], &mut first);
    let pin_anchors = |live: &LiveFrame| {
        let history = live.computed_anchors_ref("ema:5").unwrap();
        for ordinal in 1..=11 {
            let pos = ordinal * 512 - 1;
            let checkpoint = history.nearest(pos).unwrap();
            assert_eq!(checkpoint.at, pos);
            assert_eq!(checkpoint.binding().covered, 0..pos + 1);
        }
        let values = live.frame().column("ema:5").unwrap();
        assert_eq!(values.null_count(), 4);
        assert_eq!(values.get_f64(5_999), 12.0);
    };
    pin_anchors(&parent);
    let parent_credit = first.committed();
    // There are 6,000 doubles in each of two distinct slabs. The EMA also
    // has four missing cells, so its bitmap spans 94 machine words.
    assert!(parent_credit >= (2 * 6_000 * 8 + 94 * 8) as u128);
    let child = parent.try_clone(&mut first).unwrap();
    let child_credit = child.reservation_bytes();
    assert_eq!(first.committed(), parent_credit + child_credit);
    drop(child);
    assert_eq!(first.committed(), parent_credit);

    let mut child = parent.try_clone(&mut first).unwrap();
    let snapshot = child.continuation().unwrap();
    let before = first.committed();
    let rows = close_df(&[12.0]);
    assert!(matches!(child.append_rows(&rows, &mut blocked), Err(VolasError::Memory(_))));
    assert_eq!(child.continuation().unwrap(), snapshot);
    assert_eq!(first.committed(), before);
    assert_eq!(blocked.committed(), 0);
    child.append_rows(&rows, &mut second).unwrap();
    assert_eq!(first.committed(), parent_credit);
    assert_eq!(second.committed(), child.reservation_bytes());
    pin_anchors(&parent);
    drop(parent);
    assert_eq!(first.committed(), 0);
    assert_eq!(second.committed(), child.retained_bytes());
    assert_eq!(child.frame().column("close").unwrap().get_f64(6_000), 12.0);
    assert!(child.frame().column("close").unwrap().is_valid(6_000));
    drop(child);
    assert_eq!(second.committed(), 0);
}

#[test]
fn checkpoint_publication_follows_the_holder_to_a_new_budget() {
    let mut first = MemoryBudget::with_cap(Some(1024 * 1024));
    let mut second = MemoryBudget::with_cap(Some(1024 * 1024));
    let name = "ema:3";
    let mut frame = installed(close_df(&[8.0; 12]), &[name], &mut first);
    let mut staging = MemoryBudget::with_cap(Some(1024 * 1024));
    let (checkpoint, _) = volas_directive::stage_checkpoint_at_in_budget(&frame, name, 7, &mut staging)
        .unwrap().unwrap();
    frame.set_computed_checkpoint(name, Ok(checkpoint), &mut first).unwrap();
    assert_eq!(first.committed(), frame.retained_bytes());

    frame.append_rows(&close_df(&[8.0]), &mut second).unwrap();
    let checkpoint = frame.computed_checkpoint(name).unwrap();
    assert_eq!(checkpoint.at, 7);
    assert_eq!(checkpoint.binding().covered, 0..8);
    assert_eq!(first.committed(), 0);
    assert_eq!(second.committed(), frame.retained_bytes());
    drop(frame);
    assert_eq!(second.committed(), 0);
}

#[test]
fn externally_funded_checkpoint_words_follow_the_live_holder() {
    let name = "ema:3";
    for (funded_by_holder, shared) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut first = MemoryBudget::with_cap(Some(1024 * 1024));
        let mut second = MemoryBudget::with_cap(Some(1024 * 1024));
        let mut external = MemoryBudget::with_cap(Some(1024 * 1024));
        let mut frame = installed(close_df(&[8.0; 12]), &[name], &mut first);
        let mut staging = MemoryBudget::with_cap(Some(1024 * 1024));
        let (point, _) = volas_directive::stage_checkpoint_at_in_budget(&frame, name, 7, &mut staging)
            .unwrap().unwrap();
        let expected_words = point.state.as_ref().unwrap().to_vec();
        let funding = if funded_by_holder { &mut first } else { &mut external };
        let prior_commitment = funding.committed();
        let words = volas_compute::StateWords::from_vec_in(expected_words.clone(), funding).unwrap();
        let word_bytes = words.allocated_bytes();
        assert_eq!(funding.committed(), prior_commitment + word_bytes);
        let external_holder = shared.then(|| words.clone());
        let point = volas_directive::live::Checkpoint::with_state_in(
            point.binding().clone(), words, &mut staging,
        ).unwrap();
        frame.set_computed_checkpoint(name, Ok(point), &mut first).unwrap();
        let held_in_first = if shared && funded_by_holder { word_bytes } else { 0 };
        let held_in_external = if shared && !funded_by_holder { word_bytes } else { 0 };
        assert_eq!(first.committed(), frame.retained_bytes() + held_in_first);
        assert_eq!(external.committed(), held_in_external);

        let mut sibling = frame.try_clone(&mut first).unwrap();
        let before = first.committed();
        let mut blocked = MemoryBudget::with_cap(Some(0));
        assert!(matches!(
            sibling.append_rows(&close_df(&[8.0]), &mut blocked),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(first.committed(), before);
        assert_eq!(blocked.committed(), 0);
        sibling.append_rows(&close_df(&[8.0]), &mut second).unwrap();
        assert_eq!(first.committed(), frame.retained_bytes() + held_in_first);
        drop(frame);
        assert_eq!(first.committed(), held_in_first);
        assert_eq!(second.committed(), sibling.retained_bytes());
        let point = sibling.computed_checkpoint(name).unwrap();
        assert_eq!(point.at, 7);
        assert_eq!(point.binding().covered, 0..8);
        assert_eq!(point.state.as_deref(), Some(expected_words.as_slice()));
        if let Some(words) = external_holder {
            assert_eq!(&*words, expected_words.as_slice());
            drop(words);
        }
        assert_eq!(first.committed(), 0);
        assert_eq!(external.committed(), 0);
        drop(sibling);
        assert_eq!(second.committed(), 0);
    }
}

#[test]
fn following_a_funded_forming_row_write_refunds_its_preview() {
    use volas_core::{Index, IndexKind, Tz};
    use volas_core::materialization::MemoryReservation;
    use volas_time::{AggSpec, FormingBar, TimeFrame};

    let data = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![12.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(64 * 1024));
    let ballast = MemoryReservation::try_reserve(&mut budget, 1, 48 * 1024, "test ballast").unwrap();
    let mut live = LiveFrame::new(data.try_clone().unwrap()).unwrap().try_clone(&mut budget).unwrap();
    let mut forming = Box::new(FormingBar::seeded(TimeFrame::Min1, AggSpec::ohlcv(), &data, &mut budget).unwrap());
    assert_eq!(live.reservation_bytes(), 16, "one double and one datetime label");
    assert!(live.write_cells_with_tf(vec![(0, vec![0], Column::f64(vec![19.0]))], Some(&mut forming), &mut budget).unwrap());
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[19.0]);
    assert_eq!(forming.raw_bars_or_seed().unwrap().column("close").unwrap().get_f64(0), 19.0);
    assert_eq!(forming.open_key(), Some(0));
    assert_eq!(budget.committed(), ballast.bytes() + 16 + forming.reservation_bytes());
    drop((live, forming));
    assert_eq!(budget.committed(), 48 * 1024);
}

#[test]
fn separately_admitted_checkpoint_banks_charge_each_word_buffer_and_header() {
    use std::collections::HashSet;
    use std::sync::Arc;
    use volas_compute::StateWords;
    use volas_directive::live::{Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, SourceGeneration};

    let mut budget = MemoryBudget::with_cap(Some(64 * 1024));
    let key: Arc<str> = Arc::from("ema:5");
    let mut points = Vec::new();
    let mut identities = HashSet::new();
    let mut expected = 0;
    for ordinal in 1..=11 {
        let count = ordinal + 4;
        let end = 512 * ordinal;
        let proof = CheckpointBinding {
            key: Arc::clone(&key),
            options: IndicatorOptions::default(),
            source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
            history_start: 0,
            covered: 0..end,
            phase: CheckpointPhase::Closed,
        };
        let words = StateWords::from_vec_in(vec![ordinal as f64; count], &mut budget).unwrap();
        let point = Checkpoint::with_state_in(proof, words, &mut budget).unwrap();
        let bank = CheckpointRef::admit_owned(point, 0, &mut budget).unwrap();
        let record = bank.state.as_ref().unwrap();
        assert!(identities.insert(record.as_ptr()));
        assert_eq!(record.len(), count);
        assert_eq!(record[0], ordinal as f64);
        expected += (count * size_of::<f64>() + CheckpointRef::HEADER_BYTES) as u128
            + StateWords::OWNED_HEADER_BYTES;
        points.push(bank);
        assert_eq!(budget.committed(), expected);
    }
    while let Some(point) = points.pop() {
        let count = point.state.as_ref().unwrap().len();
        expected -= (count * size_of::<f64>() + CheckpointRef::HEADER_BYTES) as u128
            + StateWords::OWNED_HEADER_BYTES;
        drop(point);
        assert_eq!(budget.committed(), expected);
    }
    assert_eq!(budget.committed(), 0);
}
