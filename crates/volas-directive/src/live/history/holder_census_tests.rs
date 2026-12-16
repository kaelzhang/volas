use super::*;
use crate::live::{CheckpointBinding, LiveFrame};
use volas_compute::{IndicatorOptions, StateWords};
use volas_core::{Column, DataFrame};

const NAME: &str = "ema:3";
const ROWS: usize = 300;
const CLIPPED: usize = ANCHOR_CHUNK_POINTS + 5;

fn frame(budget: &mut MemoryBudget) -> LiveFrame {
    let data = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![8.0; ROWS]), Column::i32(vec![1; ROWS])],
        None,
    ).unwrap();
    let mut live = LiveFrame::from_projected_in(data, None, budget).unwrap();
    let ast = crate::bind_live_frame(&live, &crate::parse(NAME).unwrap()).unwrap();
    live.install_computed(NAME, ast, IndicatorOptions::default(), budget).unwrap();
    live
}

fn control_bytes(build: impl FnOnce(&mut MemoryBudget) -> LiveFrame) -> u128 {
    let mut budget = MemoryBudget::host_default();
    let holder = build(&mut budget);
    let bytes = budget.committed();
    drop(holder);
    assert_eq!(budget.committed(), 0);
    bytes
}

fn anchor_layout(parent: &LiveFrame) -> (u128, u128, [u128; 3]) {
    let owner = &parent.computed[NAME].anchors;
    let memo = owner.held.get().expect("published anchor owner");
    let publication = memo.get().lock();
    let Publication::Shared(directory) = &*publication else { panic!("shared directory") };
    let ChunkDirectory::Heap(chunks) = &directory.get().chunks else { panic!("heap descriptors") };
    assert_eq!(chunks.len(), 3);
    let bank_bytes = std::array::from_fn(|i| {
        let chunk = &chunks[i];
        let count = if i == 2 { 1 } else { ANCHOR_CHUNK_POINTS };
        let payload = match chunk.points.get() {
            CheckpointBank::One(_) => { assert_eq!(count, 1); 0 }
            CheckpointBank::Many { points, .. } => {
                assert_eq!(points.len(), count);
                points.capacity() * size_of::<Checkpoint>()
            }
        };
        (chunk.points.allocated_header_bytes() + payload + count * share_bytes::<CheckpointBinding>()) as u128
    });
    let descriptors = chunks.capacity() * size_of::<AnchorChunk>();
    (memo.allocated_header_bytes() as u128, (directory.allocated_header_bytes() + descriptors) as u128, bank_bytes)
}

#[test]
fn checkpoint_directory_holders_refund_exactly_the_storage_they_reserve() {
    let mut owner = MemoryBudget::host_default();
    let mut foreign = MemoryBudget::host_default();
    let mut external = MemoryBudget::host_default();
    let mut control_budget = MemoryBudget::host_default();
    let control = frame(&mut control_budget);
    let mut parent = frame(&mut owner);
    assert_eq!(owner.committed(), control_budget.committed());

    let word_payload = parent.copy_computed_checkpoint_words_in(NAME, &mut owner).unwrap().unwrap();
    drop(MemoryReservation::try_reserve(&mut external, 1, 0, "checkpoint word ledger").unwrap());
    let word_bytes = (share_bytes::<Vec<f64>>() + word_payload.capacity() * size_of::<f64>()) as u128;
    let words = StateWords::from_vec_in(word_payload, &mut external).unwrap();
    let key = parent.computed[NAME].binding_key.clone();
    let points = (0..2 * ANCHOR_CHUNK_POINTS + 1).map(|at| {
        let proof = parent.checkpoint_binding(key.clone(), IndicatorOptions::default(), 0, at + 1).unwrap();
        Checkpoint::with_state_in(proof, words.clone(), &mut owner).unwrap()
    }).collect();
    drop(words);
    assert_eq!(external.committed(), word_bytes);
    parent.publish_anchor_batch_for_fixture(NAME, points, &mut owner).unwrap();

    let (memo, directory, banks) = anchor_layout(&parent);
    let full_bank_bytes = banks.iter().sum::<u128>() + word_bytes;
    let parent_bytes = control_budget.committed() + memo + directory + full_bank_bytes;
    assert_eq!(owner.committed(), parent_bytes, "published directory");

    let full = parent.try_clone(&mut owner).unwrap();
    let full_bytes = control_bytes(|budget| control.try_clone(budget).unwrap()) + directory + full_bank_bytes;
    assert_eq!(owner.committed(), parent_bytes + full_bytes, "full directory snapshot");

    let clipped = parent.slice_rows(0, CLIPPED, &mut owner).unwrap();
    let clipped_directory = (share_bytes::<AnchorStore>() + 2 * size_of::<AnchorChunk>()) as u128;
    let clipped_bank_bytes = banks[0] + banks[1] + word_bytes;
    let clipped_anchor_bytes = clipped_directory + clipped_bank_bytes;
    let clipped_bytes = control_bytes(|budget| control.slice_rows(0, CLIPPED, budget).unwrap()) + clipped_anchor_bytes;
    assert_eq!(owner.committed(), parent_bytes + full_bytes + clipped_bytes, "clipped directory snapshot");

    let control_clip = control.slice_rows(0, CLIPPED, &mut control_budget).unwrap();
    let nested = clipped.drop_columns(&["volume"], &mut foreign).unwrap();
    let nested_bytes = control_bytes(|budget| control_clip.drop_columns(&["volume"], budget).unwrap()) + clipped_anchor_bytes;
    assert_eq!(foreign.committed(), nested_bytes, "nested column projection");

    let one_bank = clipped.slice_rows(0, 7, &mut owner).unwrap();
    let one_bank_bytes = control_bytes(|budget| control_clip.slice_rows(0, 7, budget).unwrap()) + banks[0] + word_bytes;
    assert_eq!(owner.committed(), parent_bytes + full_bytes + clipped_bytes + one_bank_bytes, "clipped single bank");

    let mut detached_budget = MemoryBudget::host_default();
    let mut full_detached_budget = MemoryBudget::host_default();
    let holder_bytes = share_bytes::<MemoryReservation>() as u128;
    let detached_full = parent.computed_anchors_ref(NAME).unwrap().snapshot_in(&mut full_detached_budget).unwrap();
    let detached_full_bytes = directory + full_bank_bytes + holder_bytes;
    assert_eq!(full_detached_budget.committed(), detached_full_bytes, "full detached directory");
    let detached = parent.computed[NAME].anchors.bounded_in(0, CLIPPED, &mut detached_budget).unwrap();
    let detached_clip_bytes = clipped_anchor_bytes + holder_bytes;
    assert_eq!(detached_budget.committed(), detached_clip_bytes, "clipped detached directory");
    let shared = detached.bounded_in(0, CLIPPED, &mut detached_budget).unwrap();
    assert_eq!(detached_budget.committed(), detached_clip_bytes, "an identical range shares its credit");
    let narrowed = shared.bounded_in(ANCHOR_CHUNK_POINTS, CLIPPED, &mut detached_budget).unwrap();
    let narrowed_bytes = banks[1] + word_bytes + holder_bytes;
    assert_eq!(detached_budget.committed(), detached_clip_bytes + narrowed_bytes, "separately funded nested bank");
    drop(detached);
    assert_eq!(detached_budget.committed(), detached_clip_bytes + narrowed_bytes);

    drop(clipped);
    assert_eq!(owner.committed(), parent_bytes + full_bytes + one_bank_bytes);
    drop(parent);
    assert_eq!(owner.committed(), full_bytes + one_bank_bytes);
    drop(full);
    assert_eq!(owner.committed(), one_bank_bytes);
    assert_eq!(one_bank.frame().column(NAME).unwrap().get_f64(6), 8.0);
    assert_eq!(one_bank.computed_anchors_ref(NAME).unwrap().nearest(usize::MAX).unwrap().at, 6);
    drop(one_bank);
    assert_eq!(owner.committed(), 0);
    assert_eq!(foreign.committed(), nested_bytes);
    assert_eq!(nested.frame().column(NAME).unwrap().get_f64(CLIPPED - 1), 8.0);
    assert_eq!(nested.computed_anchors_ref(NAME).unwrap().nearest(usize::MAX).unwrap().at, CLIPPED - 1);
    drop(nested);
    assert_eq!(foreign.committed(), 0);
    assert_eq!(external.committed(), word_bytes);
    assert_eq!(shared.nearest(usize::MAX).unwrap().at, CLIPPED - 1);
    drop(shared);
    assert_eq!(detached_budget.committed(), narrowed_bytes);
    assert!(narrowed.nearest(ANCHOR_CHUNK_POINTS - 1).is_none());
    assert_eq!(narrowed.nearest(usize::MAX).unwrap().at, CLIPPED - 1);
    drop(narrowed);
    assert_eq!(detached_budget.committed(), 0);
    assert_eq!(detached_full.nearest(usize::MAX).unwrap().at, 2 * ANCHOR_CHUNK_POINTS);
    assert_eq!(full_detached_budget.committed(), detached_full_bytes);
    assert_eq!(external.committed(), word_bytes);
    drop(detached_full);
    assert_eq!(full_detached_budget.committed(), 0);
    assert_eq!(external.committed(), 0);
}

#[test]
fn detached_bank_preserves_already_funded_words_and_bank_credit() {
    let mut budget = MemoryBudget::host_default();
    drop(MemoryReservation::try_reserve(&mut budget, 1, 0, "checkpoint word ledger").unwrap());
    let payload = vec![3.0];
    let word_bytes = (share_bytes::<Vec<f64>>() + payload.capacity() * size_of::<f64>()) as u128;
    let words = StateWords::from_vec_in(payload, &mut budget).unwrap();
    let checkpoint = Checkpoint::with_state_in(test_binding(20), words, &mut budget).unwrap();
    let bank = CheckpointRef::admit_owned(checkpoint, 0, &mut budget).unwrap();
    let already_funded = bank.points.allocated_header_bytes() as u128 + word_bytes;
    assert_eq!(budget.committed(), already_funded);
    let anchors = Anchors::default();
    anchors.keep_ref_after(bank, &mut budget, false, |_| Ok(())).unwrap();
    let memo = anchors.held.get().unwrap().allocated_header_bytes() as u128;
    assert_eq!(budget.committed(), already_funded + memo);

    let detached = anchors.bounded_in(0, 21, &mut budget).unwrap();
    let new_credit = (share_bytes::<CheckpointBinding>() + share_bytes::<MemoryReservation>()) as u128;
    assert_eq!(budget.committed(), already_funded + memo + new_credit);
    drop(anchors);
    assert_eq!(budget.committed(), already_funded + new_credit);
    assert_eq!(detached.nearest(20).unwrap().state.as_deref(), Some([3.0].as_slice()));
    drop(detached);
    assert_eq!(budget.committed(), 0);
}
