#[path = "support/checkpoints.rs"]
mod checkpoints;
#[path = "support/anchor_binding.rs"]
mod anchor_binding;
use anchor_binding::anchor_binding;
use checkpoints::{binding, state_at};
#[path = "support/publish.rs"]
mod publish;
use publish::Publish as _;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::dataframe::{CachePublication, CacheStates, LiveState, StateBuffer, StateWordArena};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget, StateWorkspace};
use volas_core::{Result, VolasError};

#[derive(Clone, Copy, Default)]
struct Allocations {
    count: usize,
    queue: usize,
    fail_at: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Allocations> = const { Cell::new(Allocations { count: 0, queue: 0, fail_at: 0 }) };
    static ENCODES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

// SAFETY: all successful allocations and deallocations use the same layout
// and allocator. The thread-local counter does not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let failed = ALLOCATIONS.with(|counter| {
            let mut counts = counter.get();
            counts.count += 1;
            counts.queue += usize::from(layout.size() == 4000);
            counter.set(counts);
            counts.count == counts.fail_at
        });
        if failed { std::ptr::null_mut() } else { unsafe { System.alloc(layout) } }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy)]
struct Queue(usize);

impl LiveState for Queue {
    type Item = f64;

    fn snapshot_len(&self) -> usize { self.0 }

    fn write_snapshot(&self, storage: &[f64], output: &mut [f64]) {
        ENCODES.set(ENCODES.get() + 1);
        output.copy_from_slice(storage);
    }

    fn storage_len(&self) -> usize { self.0 }

    fn seed_storage(&self, words: &[f64], storage: &mut [f64]) -> Option<()> {
        if storage.len() != self.storage_len() || storage.len() != words.len() {
            return None;
        }
        storage.copy_from_slice(words);
        Some(())
    }
}

fn stage(slot: &mut Option<StateBuffer>, count: usize, value: f64, workspace: &mut StateWorkspace) -> Result<()> {
    StateBuffer::stage_live(slot, count, workspace, |words| {
        words.fill(value);
        Queue(words.len())
    })?;
    Ok(())
}

fn make_queue(count: usize, value: f64) -> StateBuffer {
    let mut slot = None;
    let bytes = StateBuffer::stage_bytes::<Queue>(&mut slot, count).unwrap();
    let mut workspace = StateWorkspace::admit("queue", 0, bytes, &mut MemoryBudget::host_default()).unwrap();
    stage(&mut slot, count, value, &mut workspace).unwrap();
    slot.unwrap()
}

fn workspace(bytes: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test state", 1);
    let slot = plan.push_workspace(0, u128::from(bytes));
    let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(bytes))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[test]
fn queue_capacity_includes_its_four_thousand_byte_allocation() {
    let small = make_queue(1, 2.0);
    let queue = make_queue(500, 2.0);
    assert_eq!(queue.allocated_bytes(), StateBuffer::live_bytes::<Queue>() as u128 + 4000);
    assert_eq!(queue.allocated_bytes() - small.allocated_bytes(), 499 * 8);
    println!("queue payload=4000 holder={} total={}", StateBuffer::live_bytes::<Queue>(), queue.allocated_bytes());
}

#[test]
fn queue_is_refused_by_a_ninety_six_byte_workspace() {
    let mut slot = None;
    let mut budget = MemoryBudget::with_cap(Some(96));
    let mut workspace = StateWorkspace::admit("queue", 0, 96, &mut budget).unwrap();
    ALLOCATIONS.set(Allocations::default());
    let result = stage(&mut slot, 500, 2.0, &mut workspace);
    let measured = ALLOCATIONS.get();
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(slot.is_none());
    assert_eq!(measured.queue, 0);
    println!("queue budget=96 payload allocations={}", measured.queue);
}

#[test]
fn exclusive_slot_obeys_the_current_workspace_limit() {
    let mut slot = Some(make_queue(1, 2.0));
    let mut workspace = StateWorkspace::admit("queue", 0, 0, &mut MemoryBudget::with_cap(Some(0))).unwrap();
    let result = stage(&mut slot, 1, 3.0, &mut workspace);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(slot.unwrap().snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), &[2.0]);
}

#[test]
fn observing_words_does_not_implicitly_encode_live_state() {
    let queue = make_queue(1, 2.0);
    assert!(queue.words().is_none());
    assert_eq!(ENCODES.get(), 0);
    let frozen = queue.snapshot(0, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(frozen.as_ref(), &[2.0]);
    assert_eq!(ENCODES.get(), 1);
}

#[test]
fn arena_never_gives_a_writer_room_to_overredeem() {
    let mut arena = StateWordArena::try_with_budget(1, 1).unwrap();
    let written = Cell::new(0);
    let result = arena.try_write(1, |words| {
        words.push(1.0)?;
        let overflow = words.push(2.0);
        written.set(words.len());
        assert!(overflow.is_err());
        Ok(true)
    });
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(written.get(), 1);
    assert_eq!(arena.allocated_words(), 0);
    assert!(arena.try_write(1, |words| { words.push(-0.0)?; Ok(true) }).unwrap());
    assert_eq!(arena.finish().unwrap()[0][0].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn sharing_deduplicates_only_the_same_physical_state_and_copy_charges_both() {
    let old = make_queue(1, 2.0);
    let mut slot = Some(old.clone());
    let bytes = old.allocated_bytes();
    assert_eq!(StateBuffer::resident_bytes([Some(&old), slot.as_ref()]), bytes);
    let mut one_short = StateWorkspace::admit_in(&mut workspace((2 * bytes - 1) as u64).state_credit("queue", 0, 2 * bytes - 1).unwrap()).unwrap();
    assert!(matches!(stage(&mut slot, 1, 3.0, &mut one_short), Err(VolasError::Memory(_))));
    assert_eq!(StateBuffer::resident_bytes([Some(&old), slot.as_ref()]), bytes);

    let mut exact = StateWorkspace::admit_in(&mut workspace((2 * bytes) as u64).state_credit("queue", 0, 2 * bytes).unwrap()).unwrap();
    let mut slot = None;
    stage(&mut slot, 1, 2.0, &mut exact).unwrap();
    let old = slot.clone().unwrap();
    stage(&mut slot, 1, 3.0, &mut exact).unwrap();
    assert_eq!(StateBuffer::resident_bytes([Some(&old), slot.as_ref()]), 2 * bytes);
    assert_eq!(old.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), &[2.0]);
    assert_eq!(slot.as_ref().unwrap().snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), &[3.0]);
    assert!(matches!(stage(&mut None, 1, 4.0, &mut exact), Err(VolasError::Memory(_))));
    drop(slot);
    stage(&mut None, 1, 4.0, &mut exact).unwrap();
}

#[test]
fn freezing_counts_the_live_queue_and_snapshot_at_the_exact_boundary() {
    let queue = make_queue(500, -0.0);
    let bytes = queue.allocated_bytes() as u64;
    let mut short = MemoryBudget::with_cap(Some(bytes + 3999));
    assert!(matches!(queue.snapshot(0, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    assert_eq!(ENCODES.get(), 0);
    let mut exact = MemoryBudget::with_cap(Some(bytes + 4000));
    let frozen = queue.snapshot(0, &mut exact).unwrap();
    assert_eq!(frozen[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(frozen.len(), 500);
    assert!(frozen.iter().all(|word| word.to_bits() == (-0.0f64).to_bits()));
    assert_eq!(exact.committed(), 4000);
    println!("queue and snapshot peak={} retained snapshot={}", bytes + 4000, exact.committed());
    assert_eq!(ENCODES.get(), 1);
    drop(frozen);
    assert_eq!(exact.committed(), 0);
    let frozen = StateBuffer::try_from(queue.snapshot(0, &mut exact).unwrap().into_owned()).unwrap();
    let encodes = ENCODES.get();
    assert_eq!(frozen.snapshot(0, &mut MemoryBudget::with_cap(Some(0))).unwrap().as_ptr(), frozen.words().unwrap().as_ptr());
    assert_eq!(ENCODES.get(), encodes);
}

#[test]
fn overflowing_the_live_layout_is_refused_before_initialization() {
    let mut slot = None;
    assert!(matches!(StateBuffer::stage_bytes::<Queue>(&mut slot, usize::MAX), Err(VolasError::Memory(_))));
    assert!(slot.is_none());
}

#[test]
fn a_failed_queue_reservation_preserves_the_old_slot_and_restores_the_allowance() {
    let old = make_queue(1, 2.0);
    let bytes = old.allocated_bytes() + StateBuffer::live_bytes::<Queue>() as u128 + 4000;
    for fail_at in 1..=3 {
        let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
        let mut slot = Some(old.clone());
        {
            let mut scope = budget.scope();
            let mut admitted = StateWorkspace::admit("queue", 0, bytes, &mut scope).unwrap();
            ALLOCATIONS.set(Allocations { fail_at, ..Allocations::default() });
            let failure = stage(&mut slot, 500, 3.0, &mut admitted);
            ALLOCATIONS.set(Allocations::default());
            assert!(matches!(failure, Err(VolasError::Memory(_))));
            assert_eq!(StateBuffer::resident_bytes([Some(&old), slot.as_ref()]), old.allocated_bytes());
            // Exercise the identical reservation again, without issuing more credit.
            stage(&mut slot, 500, 3.0, &mut admitted).unwrap();
            assert_eq!(slot.unwrap().snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), &[3.0; 500]);
            assert_eq!(old.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref(), &[2.0]);
        }
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn arena_metadata_and_words_are_admitted_together() {
    let bytes = (StateWordArena::metadata_bytes(1) + 8) as u64;
    assert!(matches!(StateWordArena::try_with_workspace(1, 1, workspace(bytes - 1)), Err(VolasError::Memory(_))));
    let mut arena = StateWordArena::try_with_workspace(1, 1, workspace(bytes)).unwrap();
    assert!(arena.try_write(1, |words| { words.push(7.0)?; Ok(true) }).unwrap());
    assert_eq!(&*arena.finish().unwrap()[0], &[7.0]);
}

#[test]
fn arena_copy_and_new_chunk_failures_preserve_the_previous_range() {
    for fail_at in 1..=4 {
        let mut arena = StateWordArena::try_with_budget(2, 5000).unwrap();
        arena.try_write(1000, |words| { words.resize(1000, 2.0)?; Ok(true) }).unwrap();
        let prior = arena.allocated_bytes();
        ALLOCATIONS.set(Allocations { fail_at, ..Allocations::default() });
        let failed = arena.try_write(3500, |_| panic!("writer ran before both chunks were allocated"));
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(failed, Err(VolasError::Memory(_))));
        assert_eq!(arena.allocated_bytes(), prior);
        assert_eq!(arena.iter().next().unwrap(), &[2.0; 1000]);
        assert!(arena.try_write(3500, |words| { words.resize(3500, 3.0)?; Ok(true) }).unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(&*states[0], &[2.0; 1000]);
        assert_eq!(&*states[1], &[3.0; 3500]);
    }
}

#[test]
fn state_workspace_charges_materialized_owners_and_refunds_the_last_reference() {
    let mut slot = None;
    let bytes = StateBuffer::stage_bytes::<Queue>(&mut slot, 1).unwrap();
    let mut budget = MemoryBudget::with_cap(Some((2 * bytes) as u64));
    let mut workspace = StateWorkspace::admit("queue", 0, 2 * bytes, &mut budget).unwrap();
    assert_eq!(budget.committed(), 0);

    stage(&mut slot, 1, 2.0, &mut workspace).unwrap();
    assert_eq!(budget.committed(), bytes);
    stage(&mut slot, 1, 3.0, &mut workspace).unwrap();
    assert_eq!(budget.committed(), bytes);

    let prior = slot.clone();
    assert_eq!(budget.committed(), bytes);
    stage(&mut slot, 1, 4.0, &mut workspace).unwrap();
    assert_eq!(budget.committed(), 2 * bytes);
    drop(prior);
    assert_eq!(budget.committed(), bytes);
    drop(slot);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn a_second_redemption_of_the_same_upstream_credit_is_refused() {
    let upstream = workspace(128);
    let mut credit = upstream.state_credit("first", 0, 128).unwrap();
    let first = StateWorkspace::admit_in(&mut credit).unwrap();
    assert!(matches!(StateWorkspace::admit_in(&mut credit), Err(VolasError::Memory(_))));
    assert!(matches!(upstream.clone().state_credit("second", 0, 128), Err(VolasError::Memory(_))));
    drop(first);
    assert!(matches!(StateWorkspace::admit_in(&mut credit), Err(VolasError::Memory(_))));
    assert!(upstream.state_credit("released allowance", 0, 128).is_ok());
}

#[test]
fn frozen_words_keep_their_full_charge_until_the_last_owner_drops() {
    let words = vec![1.0, 2.0];
    let bytes = StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * 8;
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let [owner, before] = StateBuffer::word_pair_in_budget([Some(words), None], 0, &mut budget).unwrap();
    assert!(before.is_none());
    assert_eq!(budget.committed(), bytes);
    let copy = owner.clone();
    drop(owner);
    assert_eq!(budget.committed(), bytes);
    drop(copy);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn frozen_endpoints_without_a_caller_budget_share_one_owner() {
    let words = [Some(vec![-0.0]), Some(vec![2.0])];
    ALLOCATIONS.set(Allocations::default());
    let pair = StateBuffer::word_pair(words, 0).unwrap();
    let measured = ALLOCATIONS.replace(Allocations::default());
    let [after, before] = pair;
    let (after, before) = (after.unwrap(), before.unwrap());
    assert_eq!(after.words().unwrap()[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(before.words(), Some(&[2.0][..]));
    assert_eq!(StateBuffer::resident_bytes([Some(&after), Some(&before)]), after.allocated_bytes());
    // One state holder and its account. The payloads already exist.
    assert_eq!(measured.count, 2);
}

#[test]
fn budgeted_endpoint_pair_keeps_both_widths_and_refunds_once() {
    let words = || [Some(vec![3.0, 4.0]), Some(vec![2.0])];
    let bytes = StateBuffer::FROZEN_HEADER_BYTES as u64 + 24;
    let mut short = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(StateBuffer::word_pair_in_budget(words(), 0, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(bytes));
    let [Some(after), Some(before)] = StateBuffer::word_pair_in_budget(words(), 0, &mut exact).unwrap()
    else { panic!("both endpoints were admitted"); };
    assert_eq!(after.words(), Some(&[3.0, 4.0][..]));
    assert_eq!(before.words(), Some(&[2.0][..]));
    assert_eq!(exact.committed(), u128::from(bytes));
    drop(after);
    assert_eq!(exact.committed(), u128::from(bytes));
    drop(before);
    assert_eq!(exact.committed(), 0);
}

#[test]
fn failed_checkpoint_header_allocation_does_not_replace_the_old_checkpoint() {
    use volas_core::{Checkpoint, Column, DataFrame, Reach};
    use volas_core::dataframe::History;

    let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap();
    frame.set_computed_column("ema", Column::f64(vec![2.0; 4]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried }, std::sync::Arc::from("ema"), Default::default()).unwrap();
    frame.set_computed_checkpoint("ema", Ok(Checkpoint::with_raw(binding(&frame, "ema", 0, 0), Vec::new()).unwrap())).unwrap();
    let checkpoint = state_at(&frame, "ema", 2, vec![-0.0]);

    ALLOCATIONS.set(Allocations { fail_at: 1, ..Allocations::default() });
    let result = frame.set_computed_checkpoint("ema", Ok(checkpoint));
    ALLOCATIONS.set(Allocations::default());
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(frame.computed_checkpoint("ema").unwrap().at, 0);
}

#[test]
fn failed_anchor_reservations_do_not_commit_values_or_the_directory() {
    use volas_core::{Checkpoint, Column, DataFrame, Reach};
    use volas_core::dataframe::History;

    let make_frame = || {
        let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap();
        frame.set_computed_column("ema", Column::f64(vec![2.0; 4]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried }, std::sync::Arc::from("ema"), Default::default()).unwrap();
        frame.keep_computed_anchors("ema", vec![Checkpoint::with_raw(binding(&frame, "ema", 0, 0), Vec::new()).unwrap()]).unwrap();
        frame
    };
    let new_anchors = |frame: &DataFrame| [1, 2].map(|at| Checkpoint::with_raw(binding(frame, "ema", 0, at), Vec::new()).unwrap()).to_vec();
    let tail = Column::f64(vec![9.0]);
    let publish = |frame: &mut DataFrame, anchors, source_binding| frame.publish_computed("ema", CachePublication::Rows {
        from: 3, tail: &tail, continues: false, states: CacheStates::Unchanged, anchors, pending: None, source_binding,
    });
    let mut measured = make_frame();
    let points = new_anchors(&measured);
    let proof = binding(&measured, "ema", 0, 3);
    ALLOCATIONS.set(Allocations::default());
    publish(&mut measured, points, Some(proof)).unwrap();
    let steps = ALLOCATIONS.replace(Allocations::default()).count;
    assert!(steps >= 4);
    assert_eq!(measured.computed_anchors_ref("ema").unwrap().nearest(2).unwrap().at, 2);

    for fail_at in 1..=steps {
        let mut frame = make_frame();
        let points = new_anchors(&frame);
        let proof = binding(&frame, "ema", 0, 3);
        ALLOCATIONS.set(Allocations { fail_at, ..Allocations::default() });
        let result = publish(&mut frame, points, Some(proof));
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))));
        assert_eq!(frame.computed_anchors_ref("ema").unwrap().nearest(2).unwrap().at, 0);
        assert_eq!(frame.column("ema").unwrap().get_f64(3), 2.0, "no value is written before the anchors are reserved");
    }
}

#[test]
fn an_oversize_copy_cannot_publish_an_arena_range() {
    let mut arena = StateWordArena::try_with_budget(1, 1).unwrap();
    assert!(matches!(
        arena.try_write(1, |writer| {
            writer.extend_from_slice(&[0.0, -0.0])?;
            Ok(true)
        }),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(arena.iter().count(), 0);
    assert_eq!(arena.allocated_words(), 0);
}

#[test]
fn an_owned_checkpoint_does_not_retain_excess_word_capacity() {
    use volas_core::StateWords;

    let mut words = Vec::with_capacity(8_192);
    words.extend([-0.0, f64::from_bits(0x7ff8000000000123)]);
    let original = words.as_ptr();
    let point = StateWords::try_from(words).unwrap();
    assert_ne!(point.as_ptr(), original);
    assert_eq!(point[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(point[1].to_bits(), 0x7ff8000000000123);
}

#[test]
fn copying_a_borrowed_frozen_snapshot_preserves_its_bits() {
    let frozen = StateBuffer::try_from(vec![-0.0, f64::from_bits(0x7ff8000000000123)]).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    let snapshot = frozen.snapshot(0, &mut budget).unwrap();
    assert_eq!(snapshot.as_ptr(), frozen.words().unwrap().as_ptr());
    let values = snapshot.into_owned();
    assert_ne!(values.as_ptr(), frozen.words().unwrap().as_ptr());
    assert_eq!(values[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(values[1].to_bits(), 0x7ff8000000000123);
}

#[test]
fn a_shared_raw_checkpoint_admits_its_names_and_slots_together() {
    use volas_core::{Checkpoint, CheckpointRef, Column};

    let raw = Column::f64(vec![2.0, 3.0]);
    let source = CheckpointRef::try_from(Checkpoint::with_raw(anchor_binding(1), vec![("close".into(), raw)]).unwrap()).unwrap();
    let peak = (size_of::<(String, Column)>() + "close".len()) as u64;
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(source.clone().into_owned_in(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);
    assert_eq!(source.raw[0].0, "close");
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let copy = source.clone().into_owned_in(&mut exact).unwrap();
    assert_eq!(copy, *source);
    assert_eq!(copy.raw[0].1.as_f64().unwrap().as_ptr(), source.raw[0].1.as_f64().unwrap().as_ptr());
    assert_ne!(copy.raw[0].0.as_ptr(), source.raw[0].0.as_ptr());
    assert_eq!(source.into_owned_in(&mut MemoryBudget::with_cap(Some(0))).unwrap(), copy);
}

#[test]
fn failed_raw_name_copy_preserves_the_pending_checkpoint() {
    use volas_core::{Checkpoint, Column, DataFrame, Reach, dataframe::History};

    let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap();
    frame.set_computed_column("ema", Column::f64(vec![2.0; 4]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried }, std::sync::Arc::from("ema"), Default::default()).unwrap();
    let point = Checkpoint::with_raw(binding(&frame, "ema", 0, 0), vec![("close".into(), Column::f64(vec![2.0]))]).unwrap();
    frame.set_computed_pending("ema", Some(point.clone())).unwrap();
    let alias = frame.clone();

    // Capacity ledgers, then slots, then the raw name. None may consume the saved point.
    for fail_at in 1..=4 {
        ALLOCATIONS.set(Allocations { fail_at, ..Allocations::default() });
        let result = frame.take_computed_pending("ema", 0);
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))), "allocation {fail_at}");
        assert!(frame.has_computed_pending("ema", 0));
    }
    assert_eq!(frame.take_computed_pending("ema", 0).unwrap(), Some(point));
    assert!(!frame.has_computed_pending("ema", 0));
    assert!(alias.has_computed_pending("ema", 0));
}

#[test]
fn an_arena_can_publish_under_a_later_phase_of_its_plan() {
    let space = workspace(1024);
    let mut arena = StateWordArena::try_with_uniform_workspace(1, 2, space.with_resident(512)).unwrap();
    arena.try_write(2, |words| { words.extend_from_slice(&[-0.0, 3.0])?; Ok(true) }).unwrap();
    let snapshot = arena.finish_in(&space).unwrap();
    assert_eq!(snapshot[0][0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(snapshot[0][1], 3.0);

    let arena = StateWordArena::try_with_uniform_workspace(1, 2, space).unwrap();
    assert!(matches!(arena.finish_in(&workspace(1024)), Err(VolasError::Memory(_))));
}

#[test]
fn a_cached_word_step_snapshots_the_live_state_until_publication() {
    use volas_core::{Column, DataFrame, Reach, dataframe::History};

    let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 2])], None).unwrap();
    frame.set_computed_column("ema", Column::f64(vec![2.0; 2]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried }, std::sync::Arc::from("ema"), Default::default()).unwrap();
    let tail = Column::f64(vec![2.0]);
    frame.publish_computed("ema", CachePublication::Rows {
        from: 1, tail: &tail, continues: false, states: CacheStates::Endpoints([Some(make_queue(1, 2.0)), Some(make_queue(1, 1.0))]),
        anchors: Vec::new(), pending: None, source_binding: Some(binding(&frame, "ema", 0, 1)),
    }).unwrap();
    assert_eq!(frame.copy_computed_checkpoint_words("ema").unwrap(), Some(vec![2.0]));
    let bar = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    frame.replace_last_row(&bar, 0).unwrap();
    let step = frame.resume_computed_value("ema", |_, previous, _, next| {
        assert_eq!(previous, [1.0]);
        next[0] = 3.0;
        Some(3.0)
    }).unwrap();
    assert_eq!(step, Some(3.0));
    assert_eq!(frame.column("ema").unwrap().as_f64().unwrap(), &[2.0, 3.0]);
    assert_eq!(frame.copy_computed_checkpoint_words("ema").unwrap(), Some(vec![3.0]));
}

#[test]
fn a_plan_counts_frozen_words_already_charged_to_the_budget() {
    let frozen_bytes = StateBuffer::FROZEN_HEADER_BYTES as u64 + 8;
    let mut budget = MemoryBudget::with_cap(Some(frozen_bytes));
    let [state, _] = StateBuffer::word_pair_in_budget([Some(vec![2.0]), None], 0, &mut budget).unwrap();
    let make_plan = || {
        let mut plan = MaterializationPlan::new("other work", 1);
        let slot = plan.push_workspace(0, 1);
        (plan, slot)
    };
    assert!(matches!(make_plan().0.admit(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), frozen_bytes as u128);
    drop(state);
    let (plan, slot) = make_plan();
    let mut admitted = plan.admit(&mut budget).unwrap();
    admitted.workspace(slot).unwrap();
    admitted.finish();
}

#[test]
fn an_external_checkpoint_pair_borrows_one_backing_block_during_the_copy() {
    use std::sync::Arc;
    use volas_core::StateWords;

    let values = Arc::new(vec![1.0, -0.0, 3.0]);
    let after = StateWords::from_shared(values.clone(), 1..3).unwrap().unwrap();
    let before = StateWords::from_shared(values, 0..1).unwrap().unwrap();
    ALLOCATIONS.set(Allocations::default());
    let (after, before) = StateWords::copy_pair(&after, Some(&before)).unwrap();
    let measured = ALLOCATIONS.replace(Allocations::default());
    assert_eq!(after[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(after[1], 3.0);
    assert_eq!(before, Some(vec![1.0]));
    // Only the two returned vectors outlive the call.
    assert_eq!(measured.count, 2);
}

#[test]
fn checkpoint_word_admission_propagates_a_declined_workspace() {
    use std::sync::Arc;
    use volas_core::StateWords;

    for capacity in [1, 8192] {
        let mut words = Vec::with_capacity(capacity);
        words.push(2.0);
        ALLOCATIONS.set(Allocations { fail_at: 1, ..Allocations::default() });
        let result = StateWords::try_from(words);
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(result, Err(VolasError::Memory(_))), "capacity {capacity}");
    }

    let mut words = Vec::with_capacity(8192);
    words.push(2.0);
    let source = Arc::new(words);
    ALLOCATIONS.set(Allocations { fail_at: 1, ..Allocations::default() });
    let result = StateWords::from_shared(source.clone(), 0..1);
    ALLOCATIONS.set(Allocations::default());
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(source.as_slice(), &[2.0]);
}

#[test]
fn continuation_export_and_frozen_adoption_propagate_a_declined_workspace() {
    use volas_core::{Column, DataFrame};

    let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 4])], None).unwrap();
    let words = vec![2.0];
    ALLOCATIONS.set(Allocations { fail_at: 1, ..Allocations::default() });
    let result = StateBuffer::try_from(words);
    ALLOCATIONS.set(Allocations::default());
    assert!(matches!(result, Err(VolasError::Memory(_))));

    // A name that is not a cached column carries no state to export.
    let tail = Column::f64(Vec::new());
    let refused = frame.publish_computed("unknown", CachePublication::Rows {
        from: 0, tail: &tail, continues: false, states: CacheStates::Endpoints([Some(StateBuffer::try_from(vec![2.0]).unwrap()), None]),
        anchors: Vec::new(), pending: None, source_binding: None,
    });
    assert!(matches!(refused, Err(VolasError::ColumnNotFound(_))));
    frame.set_computed_pending("unknown", None).unwrap();
    ALLOCATIONS.set(Allocations { fail_at: 1, ..Allocations::default() });
    let result = frame.continuation();
    ALLOCATIONS.set(Allocations::default());
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!(frame.continuation().unwrap().computed.is_empty());
}

#[test]
fn shared_raw_anchor_copy_failure_keeps_the_open_bank_and_index() {
    use volas_core::{Checkpoint, CheckpointRef, Column, dataframe::Anchors};

    let anchors = Anchors::default();
    anchors.keep(Checkpoint::with_raw(anchor_binding(0), vec![("close".into(), Column::f64(vec![2.0]))]).unwrap()).unwrap();
    let next = CheckpointRef::try_from(Checkpoint::with_raw(anchor_binding(1), vec![("close".into(), Column::f64(vec![2.0, 3.0]))]).unwrap()).unwrap();
    ALLOCATIONS.set(Allocations { fail_at: 4, ..Allocations::default() });
    let result = anchors.keep(next.clone());
    ALLOCATIONS.set(Allocations::default());
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(anchors.nearest(1).unwrap().at, 0);
    anchors.keep(next.clone()).unwrap();
    assert_eq!(*anchors.nearest(1).unwrap(), *next);
}

/// State words advance in a live word session. Every allocation of its first copy is
/// refused in turn: the step reports the refusal, and the cached column, its cursor
/// and both endpoints stay exactly as they were.
#[test]
fn a_refused_word_session_copy_keeps_the_cached_column() {
    use volas_core::{Column, DataFrame, Reach, dataframe::History};

    let make = || {
        let mut frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0; 2])], None).unwrap();
        frame.set_computed_column("ema", Column::f64(vec![2.0; 2]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried }, std::sync::Arc::from("ema"), Default::default()).unwrap();
        frame.set_computed_states("ema", Some(vec![2.0; 37]), Some(vec![1.0; 37])).unwrap();
        frame.append(&DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap()).unwrap();
        let held = frame.computed_resume_buffer("ema").unwrap().clone();
        (frame, held)
    };
    let step = |_: &DataFrame, prior: &[f64], _: usize, next: &mut [f64]| {
        next.copy_from_slice(prior);
        next[0] += 1.0;
        Some(next[0])
    };
    // Every fault injection starts with the same cold thread-local scratch pool.
    let steps = std::thread::spawn(move || {
        let (mut measured, _held) = make();
        ALLOCATIONS.set(Allocations::default());
        assert_eq!(measured.resume_computed_value("ema", step).unwrap(), Some(3.0));
        ALLOCATIONS.replace(Allocations::default()).count
    }).join().unwrap();
    assert!(steps >= 2, "the first step copies the shared frozen words once: {steps}");
    for fail_at in 1..=steps {
        std::thread::spawn(move || {
            let (mut frame, held) = make();
            let before = format!("{:?}", frame.continuation().unwrap());
            ALLOCATIONS.set(Allocations { fail_at, ..Allocations::default() });
            let result = frame.resume_computed_value("ema", step);
            ALLOCATIONS.set(Allocations::default());
            assert!(matches!(result, Err(VolasError::Memory(_))), "allocation {fail_at}: {result:?}");
            assert_eq!(format!("{:?}", frame.continuation().unwrap()), before, "allocation {fail_at}");
            assert!(frame.has_stale_computed());
            assert_eq!(held.words(), Some(&[2.0; 37][..]));
        }).join().unwrap();
    }
}
