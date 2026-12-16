//! StateWordArena, StateWords, and RingBuffer workspace materialization tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
use volas_compute::{StateWordArena, StateWords};
use volas_core::materialization::{
    AdmittedWorkspace, MaterializationPlan, MemoryBudget, StateWorkspace,
};
use volas_core::VolasError;

#[derive(Clone, Copy, Default)]
struct Allocations {
    count: usize,
    queue: usize,
    fail_at: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Allocations> = const { Cell::new(Allocations { count: 0, queue: 0, fail_at: 0 }) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let failed = ALLOCATIONS.with(|counter| {
            let mut counts = counter.get();
            counts.count += 1;
            counts.queue += usize::from(layout.size() == 4000);
            counter.set(counts);
            counts.count == counts.fail_at
        });
        if failed {
            std::ptr::null_mut()
        } else {
            // SAFETY: forwards the caller's layout unchanged to System.
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: pointer was allocated by System with this layout.
        unsafe { System.dealloc(pointer, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn workspace(bytes: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test state", 1);
    let slot = plan.push_workspace(0, u128::from(bytes));
    let mut budget = MemoryBudget::with_cap(Some(bytes));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

fn encode_kernel(snapshot: RingSnapshot<'_>, output: &mut [f64]) -> volas_core::Result<()> {
    output.copy_from_slice(snapshot.node(0).unwrap().kernel);
    Ok(())
}

fn open_ring_in(
    count: usize,
    value: f64,
    workspace: &mut StateWorkspace,
) -> volas_core::Result<RingBuffer> {
    let layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: count,
    }];
    let required = RingBuffer::required_bytes(&layout)?;
    let mut reservation = workspace.claim(1, required)?;
    let seed_words = vec![value; count];
    let mut seeds = [RingSeed::default()];
    seeds[0].kernel = &seed_words;
    Ok(
        RingBuffer::open(&layout, &seeds, count, encode_kernel, &mut reservation)?
            .expect("matching ring seed"),
    )
}

#[test]
fn queue_capacity_includes_its_four_thousand_byte_allocation() {
    let small_layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 1,
    }];
    let big_layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 500,
    }];
    let small_req = RingBuffer::required_bytes(&small_layout).unwrap();
    let big_req = RingBuffer::required_bytes(&big_layout).unwrap();
    let mut ws = StateWorkspace::admit(
        "queue",
        0,
        small_req + big_req,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let small = open_ring_in(1, 2.0, &mut ws).unwrap();
    let queue = open_ring_in(500, 2.0, &mut ws).unwrap();
    assert!(queue.allocated_bytes() >= RingLayout::HEADER_BYTES + 4000);
    assert!(queue.allocated_bytes() - small.allocated_bytes() >= 499 * 8);
}

#[test]
fn queue_is_refused_by_a_ninety_six_byte_workspace() {
    let mut budget = MemoryBudget::with_cap(Some(96));
    let mut ws = StateWorkspace::admit("queue", 0, 96, &mut budget).unwrap();
    ALLOCATIONS.set(Allocations::default());
    let result = open_ring_in(500, 2.0, &mut ws);
    let measured = ALLOCATIONS.get();
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(measured.queue, 0);
}

#[test]
fn exclusive_slot_obeys_the_current_workspace_limit() {
    let layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 1,
    }];
    let req = RingBuffer::required_bytes(&layout).unwrap();
    let mut init_ws =
        StateWorkspace::admit("queue", 0, req, &mut MemoryBudget::host_default()).unwrap();
    let ring = open_ring_in(1, 2.0, &mut init_ws).unwrap();
    let mut zero_ws =
        StateWorkspace::admit("queue", 0, 0, &mut MemoryBudget::with_cap(Some(0))).unwrap();
    let result = open_ring_in(1, 3.0, &mut zero_ws);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    let mut out = vec![0.0; ring.snapshot_len(RingRow::Last)];
    ring.write_snapshot(RingRow::Last, &mut out).unwrap();
    assert_eq!(out, &[2.0]);
}

#[test]
fn overflowing_the_live_layout_is_refused_before_initialization() {
    let layout = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: usize::MAX,
    }];
    assert!(matches!(
        RingBuffer::required_bytes(&layout),
        Err(VolasError::Overflow(_))
    ));
}

#[test]
fn a_failed_queue_reservation_preserves_the_old_slot_and_restores_the_allowance() {
    let layout1 = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 1,
    }];
    let layout500 = [RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: 500,
    }];
    let req1 = RingBuffer::required_bytes(&layout1).unwrap();
    let req500 = RingBuffer::required_bytes(&layout500).unwrap();
    let mut init_ws =
        StateWorkspace::admit("queue", 0, req1, &mut MemoryBudget::host_default()).unwrap();
    let old = open_ring_in(1, 2.0, &mut init_ws).unwrap();
    let bytes = old.allocated_bytes() + req500;
    for fail_at in 1..=3 {
        let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
        {
            let mut scope = budget.scope();
            let mut admitted = StateWorkspace::admit("queue", 0, bytes, &mut scope).unwrap();
            let seed_words = vec![3.0; 500];
            let mut seeds = [RingSeed::default()];
            seeds[0].kernel = &seed_words;
            ALLOCATIONS.set(Allocations {
                fail_at,
                ..Allocations::default()
            });
            let failure = admitted.claim(1, req500).and_then(|mut res| {
                RingBuffer::open(&layout500, &seeds, 500, encode_kernel, &mut res)
            });
            ALLOCATIONS.set(Allocations::default());
            assert!(
                matches!(failure, Err(VolasError::Memory(_))),
                "fail_at={fail_at}"
            );
            // Exercise the identical reservation again, without issuing more credit.
            let mut res = admitted.claim(1, req500).unwrap();
            let ring = RingBuffer::open(&layout500, &seeds, 500, encode_kernel, &mut res)
                .unwrap()
                .unwrap();
            let mut out = vec![0.0; ring.snapshot_len(RingRow::Last)];
            ring.write_snapshot(RingRow::Last, &mut out).unwrap();
            assert_eq!(out, vec![3.0; 500]);
            let mut old_out = vec![0.0; old.snapshot_len(RingRow::Last)];
            old.write_snapshot(RingRow::Last, &mut old_out).unwrap();
            assert_eq!(old_out, vec![2.0]);
        }
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn state_workspace_charges_materialized_owners_and_refunds_the_last_reference() {
    use volas_core::materialization::state::share_bytes;

    let bytes = share_bytes::<Vec<f64>>() as u128 + 8;
    let mut budget = MemoryBudget::with_cap(Some((2 * bytes) as u64));
    let mut ws = StateWorkspace::admit("queue", 0, 2 * bytes, &mut budget).unwrap();
    assert_eq!(budget.committed(), 0);

    let first = {
        let mut res = ws.claim(1, bytes).unwrap();
        let mut v: Vec<f64> = res.alloc_vec(1).unwrap();
        v.push(2.0);
        res.share(v).unwrap()
    };
    assert_eq!(budget.committed(), bytes);

    let prior = first.clone();
    assert_eq!(budget.committed(), bytes);
    let second = {
        let mut res = ws.claim(1, bytes).unwrap();
        let mut v: Vec<f64> = res.alloc_vec(1).unwrap();
        v.push(4.0);
        res.share(v).unwrap()
    };
    assert_eq!(budget.committed(), 2 * bytes);
    drop(first);
    assert_eq!(budget.committed(), 2 * bytes);
    drop(prior);
    assert_eq!(budget.committed(), bytes);
    drop(second);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn arena_never_gives_a_writer_room_to_overredeem() {
    let mut arena = StateWordArena::try_with_workspace(1, 1, workspace(64 * 1024)).unwrap();
    let written = Cell::new(0);
    let result = arena.try_write(1, |words| {
        words.push(1.0)?;
        let overflow = words.push(2.0);
        written.set(words.len());
        assert!(overflow.is_err());
        Ok(true)
    });
    assert!(matches!(result, Err(VolasError::Value(_))));
    assert_eq!(written.get(), 1);
    assert_eq!(arena.allocated_words(), 0);
    assert!(arena
        .try_write(1, |words| {
            words.push(-0.0)?;
            Ok(true)
        })
        .unwrap());
    assert_eq!(arena.finish().unwrap()[0][0].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn arena_metadata_and_words_are_admitted_together() {
    let bytes = (StateWordArena::metadata_bytes(1) + 8) as u64;
    assert!(matches!(
        StateWordArena::try_with_workspace(1, 1, workspace(bytes - 1)),
        Err(VolasError::Memory(_))
    ));
    let mut arena = StateWordArena::try_with_workspace(1, 1, workspace(bytes)).unwrap();
    assert!(arena
        .try_write(1, |words| {
            words.push(7.0)?;
            Ok(true)
        })
        .unwrap());
    assert_eq!(&*arena.finish().unwrap()[0], &[7.0]);
}

#[test]
fn arena_copy_and_new_chunk_failures_preserve_the_previous_range() {
    for fail_at in 1..=4 {
        let mut arena = StateWordArena::try_with_workspace(2, 5000, workspace(128 * 1024)).unwrap();
        arena
            .try_write(1000, |words| {
                words.resize(1000, 2.0)?;
                Ok(true)
            })
            .unwrap();
        let prior = arena.allocated_bytes();
        ALLOCATIONS.set(Allocations {
            fail_at,
            ..Allocations::default()
        });
        let failed = arena.try_write(3500, |_| {
            panic!("writer ran before both chunks were allocated")
        });
        ALLOCATIONS.set(Allocations::default());
        assert!(matches!(failed, Err(VolasError::Memory(_))));
        assert_eq!(arena.allocated_bytes(), prior);
        assert_eq!(arena.iter().next().unwrap(), &[2.0; 1000]);
        assert!(arena
            .try_write(3500, |words| {
                words.resize(3500, 3.0)?;
                Ok(true)
            })
            .unwrap());
        let states = arena.finish().unwrap();
        assert_eq!(&*states[0], &[2.0; 1000]);
        assert_eq!(&*states[1], &[3.0; 3500]);
    }
}

#[test]
fn an_oversize_copy_cannot_publish_an_arena_range() {
    let mut arena = StateWordArena::try_with_workspace(1, 1, workspace(64 * 1024)).unwrap();
    assert!(matches!(
        arena.try_write(1, |writer| {
            writer.extend_from_slice(&[0.0, -0.0])?;
            Ok(true)
        }),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(arena.iter().count(), 0);
    assert_eq!(arena.allocated_words(), 0);
}

#[test]
fn an_owned_checkpoint_does_not_retain_excess_word_capacity() {
    let mut words = Vec::with_capacity(8_192);
    words.extend([-0.0, f64::from_bits(0x7ff8000000000123)]);
    let original = words.as_ptr();
    let mut budget = MemoryBudget::host_default();
    let point = StateWords::from_vec_in(words, &mut budget).unwrap();
    assert_ne!(point.as_ptr(), original);
    assert_eq!(point[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(point[1].to_bits(), 0x7ff8000000000123);
}

#[test]
fn an_arena_can_publish_under_a_later_phase_of_its_plan() {
    let space = workspace(1024);
    let mut arena =
        StateWordArena::try_with_uniform_workspace(1, 2, space.with_resident(512)).unwrap();
    arena
        .try_write(2, |words| {
            words.extend_from_slice(&[-0.0, 3.0])?;
            Ok(true)
        })
        .unwrap();
    let snapshot = arena.finish_in(&space).unwrap();
    assert_eq!(snapshot[0][0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(snapshot[0][1], 3.0);

    let arena = StateWordArena::try_with_uniform_workspace(1, 2, space).unwrap();
    assert!(matches!(
        arena.finish_in(&workspace(1024)),
        Err(VolasError::Value(message)) if message == "checkpoint snapshots: phase belongs to a different state ledger"
    ));
}

#[test]
fn an_arena_checkpoint_pair_borrows_one_backing_block_during_the_copy() {
    let space = workspace(1024);
    let mut arena = StateWordArena::try_with_uniform_workspace(2, 3, space.with_resident(0)).unwrap();
    arena.try_write(1, |words| { words.push(1.0)?; Ok(true) }).unwrap();
    arena.try_write(2, |words| { words.extend_from_slice(&[-0.0, 3.0])?; Ok(true) }).unwrap();
    let published = arena.finish_in(&space).unwrap();
    let (before, after) = (&published[0], &published[1]);
    assert_eq!(before.identity(), after.identity());
    let mut budget = MemoryBudget::host_default();
    let resident = after.allocated_bytes();
    ALLOCATIONS.set(Allocations::default());
    let (after, before) = StateWords::copy_pair(after, Some(before), resident, &mut budget).unwrap();
    let measured = ALLOCATIONS.replace(Allocations::default());
    assert_eq!(after[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(after[1], 3.0);
    assert_eq!(before, Some(vec![1.0]));
    // Only the two returned vectors outlive the call.
    assert_eq!(measured.count, 2);
}

#[test]
fn checkpoint_word_admission_propagates_a_declined_workspace() {
    for capacity in [1, 8192] {
        let mut words = Vec::with_capacity(capacity);
        words.push(2.0);
        let mut budget = MemoryBudget::host_default();
        ALLOCATIONS.set(Allocations {
            fail_at: 1,
            ..Allocations::default()
        });
        let result = StateWords::from_vec_in(words, &mut budget);
        ALLOCATIONS.set(Allocations::default());
        assert!(
            matches!(result, Err(VolasError::Memory(_))),
            "capacity {capacity}"
        );
    }
}

#[test]
fn a_fixed_checkpoint_count_times_width_overflow_is_arithmetic() {
    let budget = MemoryBudget::with_cap(Some(1024));
    let workspace = budget.workspace("fixed checkpoint width");
    assert!(matches!(
        StateWordArena::try_with_uniform_workspace(3, usize::MAX / 2, workspace),
        Err(VolasError::Overflow(_)),
    ));
    assert_eq!(budget.committed(), 0);
}

#[test]
fn signed_and_unsigned_checkpoint_limbs_require_canonical_zero() {
    use volas_numeric::state_words::{decode_i64, decode_u64, decode_unsigned, encode_i64, encode_u64};

    assert_eq!(encode_u64(0x0123_4567_89ab_cdef), [0x89ab_cdef_u32 as f64, 0x0123_4567_u32 as f64]);
    assert_eq!(encode_i64(i64::MIN), [0.0, 2_147_483_648.0]);
    assert_eq!(encode_i64(-1), [4_294_967_295.0; 2]);
    for value in [0, -1, i64::MIN, i64::MAX, -(1_i64 << 53) - 1] {
        assert_eq!(decode_i64(encode_i64(value)), Some(value));
    }
    assert_eq!(decode_u64([4_294_967_295.0; 2]), Some(u64::MAX));
    assert_eq!(decode_unsigned(0.0), Some(0));
    assert_eq!(decode_unsigned(-0.0), None);
    for invalid in [-0.0, -1.0, 0.25, f64::NAN, f64::INFINITY, 4_294_967_296.0] {
        for words in [[invalid, 0.0], [0.0, invalid]] {
            assert_eq!(decode_u64(words), None);
            assert_eq!(decode_i64(words), None);
        }
    }
}

#[test]
fn native_increase_roundtrips_wide_signed_prices_and_rejects_negative_zero_limbs() {
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
    use volas_core::{Scalar, VolasError};

    let codec = IndicatorCodec::new(IndicatorKernel::Increase { repeat: 1, direction: 1 }, Default::default()).unwrap();
    let workspace = workspace(1 << 20);
    let mut state = codec.start(0, &workspace).unwrap();
    codec.advance_scalar_row(&mut state, 0, &[Scalar::I64(i64::MIN)], codec.clock(), &workspace).unwrap();
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    assert_eq!(&words[31..34], &[2.0, 0.0, 2_147_483_648.0]);
    let mut restored = codec.restore(&words, &workspace).unwrap();
    assert_eq!(codec.advance_scalar_row(
        &mut restored, 1, &[Scalar::I64(i64::MIN + 1)], codec.clock(), &workspace,
    ).unwrap(), StepOutcome::Value(Some(1.0)));
    words[32] = -0.0;
    assert!(matches!(codec.restore(&words, &workspace), Err(VolasError::Value(_))));
}
