use crate::exec::DirectiveExecPlan;
use crate::session_fixtures::capture;
use crate::frame_runtime::{advance_cached_in_budget, PreparedCache};
use crate::live::LiveFrame;
use crate::operands::Frame;
use crate::{parse, Ast};
use volas_core::{Column, DataFrame, MemoryBudget, Validity, VolasError};

fn frame(rows: usize, missing: impl Fn(usize) -> bool) -> DataFrame {
    let column = |shift: f64| {
        Column::f64_with(
            (0..rows)
                .map(|i| if missing(i) { 0.0 } else { 50.0 + (i % 41) as f64 / 4.0 + shift })
                .collect(),
            Validity::from_valid_iter(rows, (0..rows).map(|i| !missing(i))).unwrap(),
        )
        .unwrap()
    };
    DataFrame::new(
        ["high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        vec![column(2.0), column(-2.0), column(0.0), column(100.0)],
        None,
    )
    .unwrap()
}

fn value_bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len())
        .map(|row| column.is_valid(row).then(|| column.get_f64(row).to_bits()))
        .collect()
}

fn bits(words: &[f64]) -> Vec<u64> {
    words.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn a_refused_cache_workspace_keeps_the_row_and_endpoints() {
    const NAME: &str = "average";
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let mut data = LiveFrame::new(frame(256, |_| false)).unwrap();
    let node: Ast = crate::bind_frame(&parse("ma:20").unwrap(), &|name| name == "close").unwrap();
    PreparedCache::prepare_in(&data, &node, NAME, 0, Default::default(), &mut budget)
        .unwrap()
        .publish_in(&mut data, &mut budget)
        .unwrap();
    data.append_rows(&frame(1, |_| false), &mut budget)
        .unwrap();
    let (old_tail, old_state) = data.computed_tail_in(NAME, 255, &mut MemoryBudget::host_default()).unwrap();
    let old_values = value_bits(&old_tail);
    let old_state = old_state.map(|state| {
        state.map(|state| {
            bits(state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref())
        })
    });
    assert!(old_state.iter().all(Option::is_some));
    let prior = data.computed_resume_buffer(NAME).unwrap();
    assert_eq!(data.resume_state_resident(NAME, prior, &budget), 0);
    assert!(data.reservation_bytes() > 0);
    assert!(budget.committed() >= data.reservation_bytes());
    let ballast = budget.remaining() - 1;
    let hold = volas_core::materialization::MemoryReservation::try_reserve(&mut budget, 1, ballast, "fixture headroom").unwrap();
    assert_eq!(budget.remaining(), 1);
    let before = budget.committed();
    let error = advance_cached_in_budget(&mut data, NAME, &node, (256, 0), None, &mut budget).unwrap_err();
    assert!(matches!(&error, VolasError::Memory(message) if message.contains("rolling continuation state")), "{error}");
    assert_eq!(budget.committed(), before);
    let (tail, state) = data.computed_tail_in(NAME, 255, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(value_bits(&tail), old_values);
    assert_eq!(
        state.map(|state| {
            state.map(|state| {
                bits(state.snapshot(0, &mut MemoryBudget::host_default()).unwrap().as_ref())
            })
        }),
        old_state
    );
    assert!(data.has_stale_computed());

    drop(hold);
    assert!(advance_cached_in_budget(&mut data, NAME, &node, (256, 0), None, &mut budget).unwrap().is_some());
}

#[test]
fn continuation_peak_matches_refusal_boundary() {
    let raw = frame(256, |_| false);
    let node = parse("ema:9").unwrap();
    let seed = capture(&raw, &node, 64, Default::default()).unwrap().unwrap();
    let bound = crate::bind::bind_for_execution(&raw, &node).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    let cap = u64::try_from(DirectiveExecPlan::continuation_peak(
        Frame::new(&raw, &ws).with_resident(super::history::checkpoint_bytes(&seed)),
        &bound,
        seed.state.as_deref().unwrap(),
        64..raw.height(),
    ))
    .unwrap();
    let mut short = MemoryBudget::with_cap(Some(cap - 1));
    let short_ws = short.workspace("test");
    assert!(matches!(
        super::resume::execute_resume_in(Frame::new(&raw, &short_ws), &node, &seed, 64..raw.height(), 0, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);
    let mut exact = MemoryBudget::with_cap(Some(cap));
    let exact_ws = exact.workspace("test");
    assert!(
        super::resume::execute_resume_in(Frame::new(&raw, &exact_ws), &node, &seed, 64..raw.height(), 0, &mut exact)
            .unwrap()
            .is_some()
    );
}

