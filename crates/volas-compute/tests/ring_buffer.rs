//! Rolling-ring buffer staging, rollback, traffic, budget admission, and kernel-pair tests.

#[cfg(volas_test_work)]
use volas_compute::ring::measure_ring_traffic;
use volas_compute::ring::{
    RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot, RingTail,
};
use volas_core::materialization::StateWorkspace;
use volas_core::{MaterializationPlan, MemoryBudget, Result, VolasError};

const REACH: usize = 65;
const BITMAP: usize = REACH.div_ceil(32);
const WIDTH: usize = 2 * REACH + BITMAP + 1;
const LAYOUT: RingLayout = RingLayout {
    reach: REACH,
    slots: 1,
    kernel_words: 1,
};

fn seed(at: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut words = vec![0.0; WIDTH];
    for index in 0..REACH {
        words[index] = at(index);
        words[REACH + index] = (index * 2) as f64;
    }
    words[2 * REACH..][..BITMAP].copy_from_slice(&[u32::MAX as f64, 1.0, 1.0]);
    words[WIDTH - 1] = 42.0;
    words
}

fn decode<'a>(words: &'a [f64], seeds: &mut [RingSeed<'a>]) -> Option<()> {
    let tail = RingTail::from_snapshot(&words[..REACH], &words[2 * REACH..][..BITMAP]).ok()?;
    let mut tails = [None; 8];
    tails[0] = Some(tail);
    seeds[0] = RingSeed {
        tails,
        positions: &words[REACH..2 * REACH],
        kernel: &words[WIDTH - 1..],
        ..RingSeed::default()
    };
    Some(())
}

fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> Result<()> {
    let node = snapshot.node(0).unwrap();
    assert_eq!(node.count, REACH);
    let tail = node.tails[0].unwrap();
    words[2 * REACH..][..BITMAP].fill(0.0);
    for index in 0..tail.len() {
        let present = tail.get(index).unwrap();
        words[index] = present.unwrap_or(0.0);
        if present.is_some() {
            let word = &mut words[2 * REACH + index / 32];
            *word = ((*word as u32) | 1 << (index % 32)) as f64;
        }
    }
    words[REACH..2 * REACH].copy_from_slice(node.positions);
    words[WIDTH - 1] = node.kernel[0];
    Ok(())
}

fn open_ring(
    words: &[f64],
    layouts: &[RingLayout],
    decode_fn: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
    encode_fn: volas_compute::ring::RingEncode,
) -> Result<Option<RingBuffer>> {
    let mut seeds = vec![RingSeed::default(); layouts.len()];
    if decode_fn(words, &mut seeds).is_none() {
        return Ok(None);
    }
    let bytes = RingBuffer::required_bytes(layouts)?;
    let mut workspace = StateWorkspace::admit("ring test", 0, bytes, &mut volas_core::MemoryBudget::host_default())?;
    let mut reservation = workspace.claim(layouts.len(), bytes)?;
    RingBuffer::open(layouts, &seeds, words.len(), encode_fn, &mut reservation)
}

fn snapshot_bits(ring: &RingBuffer, row: RingRow) -> Vec<u64> {
    let mut out = vec![0.0; ring.snapshot_len(row)];
    ring.write_snapshot(row, &mut out).unwrap();
    out.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn ring_rolls_back_both_endpoints_across_validity_words_and_wrap() {
    let source = seed(|index| if index == 64 { f64::NAN } else { index as f64 });
    let mut ring = open_ring(&source, &[LAYOUT], decode, encode)
        .unwrap()
        .unwrap();
    for index in 0..5 {
        let mut step = ring.step(RingRow::Last, WIDTH);
        if index == 0 {
            assert_eq!(step.prior_value(0, 0, 33), Some(Some(31.0)));
            assert_eq!(step.prior_value(0, 0, 32), Some(Some(32.0)));
            assert_eq!(step.prior_value(0, 0, 31), Some(None));
            assert!(matches!(step.prior_value(0, 0, 0), Some(Some(value)) if value.is_nan()));
            assert_eq!(step.prior_value(0, 0, 65), None);
        }
        let mut row = [None; 8];
        row[0] = (index != 4).then_some(index as f64);
        step.push_row(0, 130 + index, row).unwrap();
        let operands = step.operands(0).unwrap();
        assert_eq!(operands.count, REACH);
        assert_eq!(
            operands.positions.last().copied(),
            Some((130 + index) as f64)
        );
        operands.next_kernel[0] += 1.0;
        assert!(step.prepare());
        assert!(ring.commit_staged());
    }
    let last = snapshot_bits(&ring, RingRow::Last);
    let prior = snapshot_bits(&ring, RingRow::Previous);
    assert!(ring.has_previous());
    {
        let mut step = ring.step(RingRow::Last, WIDTH);
        let mut row = [None; 8];
        row[0] = Some(f64::INFINITY);
        step.push_row(0, 135, row).unwrap();
        assert_eq!(step.tail_position(0, 0), Some(135));
        assert_eq!(step.tail_value(0, 0, 1), Some(None));
        step.operands(0).unwrap().next_kernel[0] = 100.0;
        assert!(step.prepare());
    }
    ring.discard_staged();
    assert_eq!(snapshot_bits(&ring, RingRow::Last), last);
    assert_eq!(snapshot_bits(&ring, RingRow::Previous), prior);

    {
        let mut trial = ring.step(RingRow::Previous, WIDTH);
        let mut row = [None; 8];
        row[0] = Some(-7.0);
        trial.push_row(0, 134, row).unwrap();
        trial.hold_row(0).unwrap();
        assert_eq!(trial.tail_position(0, 0), Some(133));
        assert_eq!(trial.tail_value(0, 0, 0), Some(Some(3.0)));
        assert_eq!(trial.operands(0).unwrap().next_kernel[0], 46.0);
    }
    assert_eq!(snapshot_bits(&ring, RingRow::Previous), prior);
}

#[cfg(volas_test_work)]
#[test]
fn trial_and_undo_traffic_includes_the_validity_and_position_mirrors() {
    let source = seed(|n| n as f64);
    let mut state = open_ring(&source, &[LAYOUT], decode, encode)
        .unwrap()
        .unwrap();
    let (_, traffic) = measure_ring_traffic(|| {
        let mut trial = state.step(RingRow::Last, WIDTH);
        trial.push_row(0, 130, [None; 8]).unwrap();
    });
    assert_eq!(traffic, [8, 12]);
}

#[cfg(volas_test_work)]
#[test]
fn staging_kernel_words_has_constant_traffic_for_a_fixed_edit() {
    fn traffic(period: usize) -> [[usize; 2]; 4] {
        let width = 2 + 2 * period;
        let layout = RingLayout {
            reach: period,
            slots: 1,
            kernel_words: width,
        };
        let source = vec![0.0; width];
        let mut state = open_ring(
            &source,
            &[layout],
            |words, seeds| {
                seeds[0].kernel = words;
                seeds[0].tails[0] = Some(RingTail::from_snapshot(&[], &[]).ok()?);
                Some(())
            },
            |_, _| Ok(()),
        )
        .unwrap()
        .unwrap();

        let (_, begin) = measure_ring_traffic(|| {
            state
                .step(RingRow::Last, width)
                .push_row(0, 1, [None; 8])
                .unwrap();
        });
        let mut edit = |row, commit| {
            measure_ring_traffic(|| {
                let mut step = state.step(RingRow::Last, width);
                step.push_row(0, row, [None; 8]).unwrap();
                step.operands_prefix(0, 2).unwrap().next_kernel[1] = 1.0;
                let prior: f64 = if row == 1 { 0.0 } else { -0.0 };
                assert_eq!(
                    step.kernel_word(0, width - 1).map(f64::to_bits),
                    Some(prior.to_bits())
                );
                step.set_kernel_word(0, width - 2, row as f64).unwrap();
                step.set_kernel_word(0, width - 1, 3.0).unwrap();
                step.set_kernel_word(0, width - 1, -0.0).unwrap();
                if commit {
                    assert!(step.prepare());
                    assert!(state.commit_staged());
                }
            })
            .1
        };
        [begin, edit(1, true), edit(2, true), edit(3, false)]
    }

    let small = traffic(8);
    assert_eq!(small, traffic(8192));
    assert_eq!(small[0], [7, 12]);
}

#[test]
fn opening_rejects_short_budgets_and_invalid_snapshot_geometry() {
    let source = seed(|n| n as f64);
    let resident = (source.len() * std::mem::size_of::<f64>()) as u128;
    let minimum =
        RingLayout::HEADER_BYTES + LAYOUT.live_bytes().unwrap() + RingLayout::SEED_BYTES_PER_NODE;
    let mut plan = MaterializationPlan::new("ring workspace", 1);
    let slot = plan.push_workspace(0, resident + minimum - 1);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    let mut state_ws = StateWorkspace::within("ring open", &workspace).unwrap();
    let required = RingBuffer::required_bytes(&[LAYOUT]).unwrap() + RingLayout::SEED_BYTES_PER_NODE;
    assert!(matches!(
        state_ws.claim_with_resident(1, required, resident),
        Err(VolasError::Memory(_))
    ));

    for (slot, value) in [
        (REACH + 1, 0.0),
        (REACH + 1, 0.5),
        (2 * REACH, -1.0),
        (2 * REACH + 2, 2.0),
    ] {
        let mut words = seed(|n| n as f64);
        words[slot] = value;
        assert!(open_ring(&words, &[LAYOUT], decode, encode)
            .unwrap()
            .is_none());
    }
    assert!(RingTail::from_snapshot(&[1.0], &[]).is_err());
    assert!(RingLayout {
        reach: usize::MAX,
        slots: 1,
        kernel_words: 1
    }
    .live_bytes()
    .is_err());
}

#[test]
fn a_prevalidated_kernel_pair_opens_in_one_charged_owner() {
    const WORDS: usize = 128;
    let layout = RingLayout {
        reach: 0,
        slots: 0,
        kernel_words: WORDS,
    };
    let current = [5.0; WORDS];
    let mut prior = [3.0; WORDS];
    prior[WORDS - 1] = -0.0;
    let encode_k = |snapshot: RingSnapshot<'_>, out: &mut [f64]| -> Result<()> {
        out.copy_from_slice(snapshot.node(0).unwrap().kernel);
        Ok(())
    };
    let bytes = RingLayout::HEADER_BYTES + layout.live_bytes().unwrap();
    assert_eq!(bytes, RingBuffer::required_bytes(&[layout]).unwrap());
    let mut budget = MemoryBudget::host_default();
    let mut short = StateWorkspace::admit("kernel ring", 0, bytes - 1, &mut budget).unwrap();
    assert!(matches!(short.claim(1, bytes), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let mut workspace = StateWorkspace::admit("kernel ring", 0, bytes, &mut budget).unwrap();
    let mut reservation = workspace.claim(1, bytes).unwrap();
    let ring = RingBuffer::from_kernels(&current, Some(&prior), WORDS, encode_k, &mut reservation)
        .unwrap();
    let mut ring = reservation.alloc_box(ring).unwrap();
    let charge = reservation.charge();
    drop(reservation);
    assert!(ring.has_previous());
    assert_eq!(ring.allocated_bytes(), bytes);
    assert_eq!(budget.committed(), bytes);
    assert_eq!(
        snapshot_bits(&ring, RingRow::Last),
        current.map(f64::to_bits)
    );
    assert_eq!(
        snapshot_bits(&ring, RingRow::Previous),
        prior.map(f64::to_bits)
    );

    {
        let mut trial = ring.step(RingRow::Previous, WORDS);
        trial.hold_row(0).unwrap();
        trial.set_kernel_word(0, 0, 9.0).unwrap();
        assert!(trial.prepare());
    }
    ring.discard_staged();
    assert_eq!(
        snapshot_bits(&ring, RingRow::Previous),
        prior.map(f64::to_bits)
    );

    {
        let mut revise = ring.step(RingRow::Previous, WORDS);
        revise.hold_row(0).unwrap();
        revise.set_kernel_word(0, 0, 9.0).unwrap();
        assert!(revise.prepare());
    }
    assert!(ring.commit_staged());
    let mut expected = prior;
    expected[0] = 9.0;
    assert_eq!(
        snapshot_bits(&ring, RingRow::Last),
        expected.map(f64::to_bits)
    );
    assert_eq!(
        snapshot_bits(&ring, RingRow::Previous),
        prior.map(f64::to_bits)
    );
    drop(ring);
    drop(charge);
    assert_eq!(budget.committed(), 0);
}
