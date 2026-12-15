//! Every command's short-history publication must decline or continue exactly.
#[allow(dead_code)]
use crate::fixture_matrix as matrix;
use volas_core::{Column, DataFrame};
use volas_directive::{parse, exec::{execute}, live::LiveFrame, lookback::lookback};

use crate::checkpoint_fixtures as checkpoints;

fn frame(n: usize) -> DataFrame {
    let names = ["open", "high", "low", "close", "volume", "periods"];
    let cols = names.iter().enumerate().map(|(k, _)| Column::f64((0..n).map(|i| if k == 5 { 3.0 } else { 100.0 + ((i * 7) % 13) as f64 + k as f64 }).collect())).collect();
    DataFrame::new(names.iter().map(|s| s.to_string()).collect(), cols, None).unwrap()
}
fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a,b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan())
}
#[test]
fn every_command_publishes_safe_short_history_states() {
    let mut texts: Vec<_> = matrix::lines().iter().flat_map(matrix::variants).collect();
    texts.extend(["stochrsi.fastk:2,", "stochrsi.d:2,5,8", "stoch.d:2,3,0,8,0", "macdext.signal:2,1,3,1,8,0", "mavp:2,8,1@close,periods", "ema:3+ma:2", "ema:3@(ma:2)"].map(str::to_owned));
    for text in texts {
        let node = parse(&text).unwrap();
        let reach = volas_directive::lookback::reach(&node).resume;
        for n in 0..=reach.max(lookback(&node)) + 1 {
            let head = frame(n);
            if volas_directive::lookback::history(&node).recursive() {
                let mut sparse = frame(2 * (lookback(&node) + 1) + 2 + n);
                let total = sparse.height();
                for name in ["open", "high", "low", "close", "volume"] {
                    let mut values = sparse.column(name).unwrap().to_f64_vec().unwrap();
                    values[..total - n].fill(f64::NAN);
                    sparse.set_column(name, Column::f64(values)).unwrap();
                }
                let (got, _, _, _) = crate::owner_cases::PeriodicCapture::new(&sparse, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default())
                    .unwrap_or_else(|error| panic!("sparse {text} n={n}: {error}"));
                assert!(same(&got.to_f64_vec().unwrap(), &execute(&sparse, &node, Default::default()).unwrap().to_f64_vec().unwrap()), "sparse {text} n={n}");
            }
            let (got, after, _, _) = crate::owner_cases::PeriodicCapture::new(&head, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
            assert!(same(&got.to_f64_vec().unwrap(), &execute(&head, &node, Default::default()).unwrap().to_f64_vec().unwrap()), "{text} n={n}");
            if let Some(state) = after {
                let next = frame(n + 1);
                let next_live = LiveFrame::new(next.clone()).unwrap();
                let point = checkpoints::raw_state(&next_live, &node, 0, n, &state);
                if let Some((tail, _)) = {
                    let budget = &mut volas_core::MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(&next, &workspace).with_options(Default::default());
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &point, n..n+1, 0, budget)
                }.unwrap() {
                    assert!(same(&tail.to_f64_vec().unwrap(), &execute(&next, &node, Default::default()).unwrap().to_f64_vec().unwrap()[n..]), "{text} n={n}");
                }
            }
        }
    }
}

#[test]
fn a_single_row_chain_publishes_no_state_before_its_first_row() {
    let node = parse("ema:3@(ema:2)").unwrap();
    let (_, after, before, _) = crate::owner_cases::PeriodicCapture::new(&frame(1), &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let data = LiveFrame::new(frame(1)).unwrap();
    let point = checkpoints::raw_state(&data, &node, 0, 1, &after.unwrap());
    assert!(volas_directive::exec::validate_checkpoint_record(&node, &point.binding().key,
        Default::default(), 0, &point).is_ok());
    assert!(before.is_none(), "published an empty chain cursor: {before:?}");
}
