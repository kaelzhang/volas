use crate::session_fixtures as session;

use volas_core::{Column, DataFrame};
use volas_directive::{
    bind_command,
    execute,
    live::Checkpoint,
    types::{Command, Cst, Node, Op},
    Ast,
};
use session::execute_for_cache;
use session::capture;

fn fixture(slot: usize) -> (DataFrame, Ast) {
    let name = format!("\u{1}chain{slot}");
    let frame = DataFrame::new(
        vec!["close".into(), name.clone()],
        vec![
            Column::f64((1..=32).map(f64::from).collect()),
            Column::f64(vec![100.; 32]),
        ],
        None,
    )
    .unwrap();
    let ema = |period: usize| -> Cst {
        Node::Command(Command {
            name: "ema".into(),
            sub: None,
            args: vec![Some(period.to_string())],
            series: vec![],
        })
    };
    let mut operand = ema(2);
    for k in 0..slot {
        operand = Node::Binary {
            left: Box::new(operand),
            op: Op::Add,
            right: Box::new(ema(k + 3)),
        };
    }
    let directive = bind_command(
        "correl",
        None,
        &[Some("2".into())],
        &[operand, Node::Data(name)],
    )
    .unwrap();
    (frame, directive)
}

#[test]
fn first_cache_reads_physical_columns_with_colliding_names() {
    for slot in [0, 1, 2] {
        let (frame, node) = fixture(slot);
        let expected = execute(&frame, &node, Default::default()).unwrap();
        let (actual, _, _, _) = execute_for_cache(&frame, &node, Default::default()).unwrap();
        let expected = expected.as_f64().unwrap()[31];
        assert_eq!(expected.to_bits(), 0.0f64.to_bits());
        assert_eq!(
            actual.as_f64().unwrap()[31].to_bits(),
            expected.to_bits(),
            "slot {slot}"
        );
    }
}

#[test]
fn vector_resume_reads_physical_columns_with_colliding_names() {
    for slot in [0, 1, 2] {
        let (frame, node) = fixture(slot);
        let point = capture(&frame, &node, 28, Default::default()).unwrap().unwrap();
        let (actual, _) = {
            let budget = &mut volas_core::MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
            crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 28..32, 0, budget)
        }.unwrap().unwrap();
        let expected = execute(&frame, &node, Default::default()).unwrap();
        for (actual, expected) in actual
            .as_f64()
            .unwrap()
            .iter()
            .zip(&expected.as_f64().unwrap()[28..])
        {
            assert_eq!(actual.to_bits(), expected.to_bits(), "slot {slot}");
        }
    }
}

#[test]
fn scalar_resume_reads_physical_columns_with_colliding_names() {
    for slot in [0, 1, 2] {
        let (frame, node) = fixture(slot);
        let head = frame.slice_data(0, 31).unwrap();
        let (_, cached, _, _) = execute_for_cache(&head, &node, Default::default()).unwrap();
        let (_, captured, _, _) = crate::owner_cases::PeriodicCapture::new(&head, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let expected = execute(&frame, &node, Default::default()).unwrap();
        for state in [cached.unwrap(), captured.unwrap()] {
            let prior = capture(&frame, &node, 31, Default::default()).unwrap().unwrap();
            let point = Checkpoint::with_state_in(prior.binding().clone(), volas_compute::StateWords::from_vec_in(state.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let (actual, _) = {
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&frame, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, 31..32, 0, budget)
            }.unwrap().unwrap();
            assert!(actual.is_valid(0));
            assert_eq!(
                actual.get_f64(0).to_bits(),
                expected.as_f64().unwrap()[31].to_bits(),
                "slot {slot}"
            );
        }
    }
}
