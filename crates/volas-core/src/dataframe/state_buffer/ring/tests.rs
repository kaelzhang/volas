use super::*;
use crate::{MaterializationPlan, MemoryBudget};

const REACH: usize = 65;
const BITMAP: usize = REACH.div_ceil(32);
const WIDTH: usize = 2 * REACH + BITMAP + 1;
const LAYOUT: RingLayout = RingLayout { reach: REACH, slots: 1, kernel_words: 1 };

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
    seeds[0] = RingSeed { tails, positions: &words[REACH..2 * REACH], kernel: &words[WIDTH - 1..] };
    Some(())
}

fn encode(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    let node = snapshot.node(0).unwrap();
    assert_eq!(node.count, REACH);
    let tail = node.tails[0].unwrap();
    words[2 * REACH..][..BITMAP].fill(0.0);
    for index in 0..tail.len() {
        let present = tail.get(index).unwrap();
        words[index] = tail.values[index];
        if present.is_some() {
            let word = &mut words[2 * REACH + index / 32];
            *word = ((*word as u32) | 1 << (index % 32)) as f64;
        }
    }
    words[REACH..2 * REACH].copy_from_slice(node.positions);
    words[WIDTH - 1] = node.kernel[0];
}

fn frozen(words: Vec<f64>) -> StateBuffer {
    StateBuffer::word_pair([Some(words), None], 0).unwrap()[0].clone().unwrap()
}

fn snapshot(state: &StateBuffer) -> Vec<u64> {
    state.snapshot(0, &mut MemoryBudget::host_default()).unwrap()
        .iter().map(|word| word.to_bits()).collect()
}

#[test]
fn ring_rolls_back_both_endpoints_across_validity_words_and_wrap() {
    let source = frozen(seed(|index| if index == 64 { f64::NAN } else { index as f64 }));
    let mut ring = source.open_ring(&[LAYOUT], decode, encode, source.allocated_bytes(), None).unwrap().unwrap();
    for index in 0..5 {
        let mut step = ring.exclusive_ring(WIDTH).unwrap();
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
        assert_eq!(operands.positions.last().copied(), Some((130 + index) as f64));
        operands.next_kernel[0] += 1.0;
        assert!(step.prepare());
        assert!(ring.commit_staged());
    }
    let last = snapshot(&ring);
    let prior = snapshot(&ring.previous().unwrap());
    {
        let mut step = ring.exclusive_ring(WIDTH).unwrap();
        let mut row = [None; 8];
        row[0] = Some(f64::INFINITY);
        step.push_row(0, 135, row).unwrap();
        assert_eq!(step.tail_position(0, 0), Some(135));
        assert_eq!(step.tail_value(0, 0, 1), Some(None));
        step.operands(0).unwrap().next_kernel[0] = 100.0;
        assert!(step.prepare());
    }
    ring.discard_staged();
    assert_eq!(snapshot(&ring), last);
    assert_eq!(snapshot(&ring.previous().unwrap()), prior);

    let mut before = ring.previous().unwrap();
    drop(ring);
    let mut trial = before.exclusive_ring(WIDTH).unwrap();
    let mut row = [None; 8];
    row[0] = Some(-7.0);
    trial.push_row(0, 134, row).unwrap();
    trial.hold_row(0).unwrap();
    assert_eq!(trial.tail_position(0, 0), Some(133));
    assert_eq!(trial.tail_value(0, 0, 0), Some(Some(3.0)));
    assert_eq!(trial.operands(0).unwrap().next_kernel[0], 46.0);
    drop(trial);
    assert_eq!(snapshot(&before), prior);
}

#[cfg(debug_assertions)]
#[test]
fn trial_and_undo_traffic_includes_the_validity_and_position_mirrors() {
    let source = frozen(seed(|n| n as f64));
    let mut state = source.open_ring(&[LAYOUT], decode, encode, source.allocated_bytes(), None).unwrap().unwrap();
    let (_, traffic) = measure_ring_traffic(|| {
        let mut trial = state.exclusive_ring(WIDTH).unwrap();
        trial.push_row(0, 130, [None; 8]).unwrap();
    });
    assert_eq!(traffic, [8, 12]);
}

#[cfg(debug_assertions)]
#[test]
fn staging_kernel_words_has_constant_traffic_for_a_fixed_edit() {
    fn traffic(period: usize) -> [[usize; 2]; 4] {
        let width = 2 + 2 * period;
        let layout = RingLayout { reach: period, slots: 1, kernel_words: width };
        let source = frozen(vec![0.0; width]);
        let mut state = source.open_ring(&[layout], |words, seeds| {
            seeds[0].kernel = words;
            seeds[0].tails[0] = Some(RingTail::from_snapshot(&[], &[]).ok()?);
            Some(())
        }, |_, _| {}, source.allocated_bytes(), None).unwrap().unwrap();

        let (_, begin) = measure_ring_traffic(|| {
            state.exclusive_ring(width).unwrap().push_row(0, 1, [None; 8]).unwrap();
        });
        let mut edit = |row, commit| measure_ring_traffic(|| {
            let mut step = state.exclusive_ring(width).unwrap();
            step.push_row(0, row, [None; 8]).unwrap();
            step.operands_prefix(0, 2).unwrap().next_kernel[1] = 1.0;
            let prior: f64 = if row == 1 { 0.0 } else { -0.0 };
            assert_eq!(step.kernel_word(0, width - 1).map(f64::to_bits), Some(prior.to_bits()));
            step.set_kernel_word(0, width - 2, row as f64).unwrap();
            step.set_kernel_word(0, width - 1, 3.0).unwrap();
            step.set_kernel_word(0, width - 1, -0.0).unwrap();
            if commit {
                assert!(step.prepare());
                assert!(state.commit_staged());
            }
        }).1;
        [begin, edit(1, true), edit(2, true), edit(3, false)]
    }

    let small = traffic(8);
    assert_eq!(small, traffic(8192));
    assert_eq!(small[0], [7, 12]);
}

#[test]
fn opening_rejects_short_budgets_and_invalid_snapshot_geometry() {
    let source = frozen(seed(|n| n as f64));
    let resident = source.allocated_bytes();
    let minimum = RingLayout::HEADER_BYTES + LAYOUT.live_bytes().unwrap() + RingLayout::SEED_BYTES_PER_NODE;
    let mut plan = MaterializationPlan::new("ring workspace", 1);
    let slot = plan.push_workspace(0, resident + minimum - 1);
    let mut budget = MemoryBudget::host_default();
    let mut admitted = plan.admit(&mut budget).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    let before = snapshot(&source);
    assert!(matches!(source.open_ring(&[LAYOUT], decode, encode, resident, Some(&workspace)), Err(VolasError::Memory(_))));
    assert_eq!(snapshot(&source), before);

    for (slot, value) in [(REACH + 1, 0.0), (REACH + 1, 0.5), (2 * REACH, -1.0), (2 * REACH + 2, 2.0)] {
        let mut words = seed(|n| n as f64);
        words[slot] = value;
        assert!(frozen(words).open_ring(&[LAYOUT], decode, encode, 0, None).unwrap().is_none());
    }
    assert!(RingTail::from_snapshot(&[1.0], &[]).is_err());
    assert!(RingLayout { reach: usize::MAX, slots: 1, kernel_words: 1 }.live_bytes().is_err());
}

#[test]
fn a_prevalidated_kernel_pair_opens_in_one_charged_owner() {
    const WORDS: usize = 128;
    let layout = RingLayout { reach: 0, slots: 0, kernel_words: WORDS };
    let current = [5.0; WORDS];
    let mut prior = [3.0; WORDS];
    prior[WORDS - 1] = -0.0;
    let encode = |snapshot: RingSnapshot<'_>, out: &mut [f64]| {
        out.copy_from_slice(snapshot.node(0).unwrap().kernel);
    };
    let bytes = RingLayout::HEADER_BYTES + layout.live_bytes().unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut short = StateWorkspace::admit("kernel ring", 0, bytes - 1, &mut budget).unwrap();
    assert!(matches!(
        StateBuffer::kernel_ring_in_workspace(&current, Some(&prior), WORDS, encode, &mut short),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(budget.committed(), 0);

    let mut workspace = StateWorkspace::admit("kernel ring", 0, bytes, &mut budget).unwrap();
    let [last, before] = StateBuffer::kernel_ring_in_workspace(
        &current, Some(&prior), WORDS, encode, &mut workspace,
    ).unwrap();
    let (last, mut before) = (last.unwrap(), before.unwrap());
    assert!(last.same_allocation(&before));
    assert_eq!(budget.committed(), bytes);
    assert_eq!(snapshot(&last), current.map(f64::to_bits));
    assert_eq!(snapshot(&before), prior.map(f64::to_bits));

    drop(last);
    let mut trial = before.exclusive_ring(WORDS).unwrap();
    trial.hold_row(0).unwrap();
    trial.set_kernel_word(0, 0, 9.0).unwrap();
    assert!(trial.prepare());
    before.discard_staged();
    assert_eq!(snapshot(&before), prior.map(f64::to_bits));

    let mut revise = before.exclusive_ring(WORDS).unwrap();
    revise.hold_row(0).unwrap();
    revise.set_kernel_word(0, 0, 9.0).unwrap();
    assert!(revise.prepare());
    assert!(before.commit_staged());
    let mut expected = prior;
    expected[0] = 9.0;
    assert_eq!(snapshot(&before), expected.map(f64::to_bits));
    assert_eq!(snapshot(&before.previous().unwrap()), prior.map(f64::to_bits));
    drop(before);
    assert_eq!(budget.committed(), 0);
}
