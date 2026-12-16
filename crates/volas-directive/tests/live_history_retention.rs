//! Live bytes, rather than allocation counts: a short derived frame must release
//! unreachable checkpoint banks AND their shared state publication arena.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use volas_compute::{StateWordArena, StateWords};
use volas_core::{Column, DataFrame};
use volas_directive::live::{Checkpoint, History, LiveFrame, Reach};
use volas_directive::parse;

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn retained(rows: usize, middle: bool, chunked: bool) -> isize {
    let before = LIVE.load(Ordering::Relaxed);
    let mut parent = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "ema".into()],
            vec![Column::f64(vec![1.0; rows]); 2],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut parent,
            "ema",
            (*parse("ema:200").unwrap()).clone(),
            Reach {
                lookback: 199,
                resume: 0,
                continuation: 200,
                history: History::Recursive,
            })
        .unwrap();
    let count = rows / 512 - 1;
    let width = 1200;
    if chunked {
        let mut budget = volas_core::MemoryBudget::host_default();
        let (persistent, transient) = StateWordArena::uniform_bytes(count, width);
        let mut plan = volas_core::MaterializationPlan::new("test arena", count);
        let slot = plan.push_workspace(persistent, transient);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        let mut arena = StateWordArena::try_with_uniform_workspace(count, width, workspace).unwrap();
        for _ in 0..count {
            arena
                .try_write(width, |words| {
                    words.resize(words.len() + width, 1.0)?;
                    Ok(true)
                })
                .unwrap();
        }
        let states = arena.finish().unwrap();
        admitted.finish();
        scope.commit();
        parent
            .publish_fixture_anchors(
                "ema",
                states
                    .into_iter()
                    .enumerate()
                    .map(|(k, state)| {
                        Checkpoint::with_state_in(
                            parent
                                .checkpoint_binding(
                                    "ema".into(),
                                    Default::default(),
                                    0,
                                    (k + 1) * 512,
                                )
                                .unwrap(),
                            state, &mut volas_core::MemoryBudget::host_default())
                        .unwrap()
                    })
                    .collect(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
    } else {
        let mut budget = volas_core::MemoryBudget::host_default();
        parent
            .publish_fixture_anchors(
                "ema",
                (0..count)
                    .map(|k| {
                        Checkpoint::with_state_in(
                            parent
                                .checkpoint_binding(
                                    "ema".into(),
                                    Default::default(),
                                    0,
                                    (k + 1) * 512,
                                )
                                .unwrap(),
                            StateWords::from_vec_in(vec![1.0; width], &mut budget).unwrap(), &mut volas_core::MemoryBudget::host_default())
                        .unwrap()
                    })
                    .collect(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
    }
    let end = if middle { rows / 2 + 100 } else { rows };
    let short = parent.slice_rows(end - 5, end, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(short.computed_checkpoint("ema").is_some());
    drop(parent);
    let bytes = LIVE.load(Ordering::Relaxed) - before;
    std::hint::black_box(&short);
    drop(short);
    bytes
}

#[test]
fn short_derivations_retain_bytes_independent_of_seed_length() {
    for (chunked, middle) in [(false, false), (false, true), (true, false), (true, true)] {
        let small = retained(16_384, middle, chunked);
        let medium = retained(131_072, middle, chunked);
        let large = retained(1_048_576, middle, chunked);
        println!(
            "chunked={chunked}, middle={middle}: seed16384={small} B, seed131072={medium} B, seed1048576={large} B"
        );
        assert!(medium <= small + 32_768);
        assert!(
            large <= small + 32_768,
            "five rows retained history proportional to seed: small={small}, large={large}, middle={middle}"
        );
        assert!(
            large < 128_000,
            "a bounded checkpoint and lead retained {large} bytes"
        );
    }
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;

use role_fixtures::PublishAnchorFixture;
