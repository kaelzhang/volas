use volas_core::{Column, DataFrame};
use volas_directive::{
    bind_command,
    exec::{capture_states, execute_for_cache, execute_resume, execute_resume_step, ResumeScratch},
    execute,
    types::{Command, Cst, Node, Op},
    Ast,
};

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
        let (_, state, _, _) = execute_for_cache(&frame.slice_data(0, 28).unwrap(), &node, Default::default()).unwrap();
        let (actual, _) = execute_resume(&frame, &node, &state.unwrap(), 28, 32, 0).unwrap().unwrap();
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
        let (captured, _) = capture_states(&head, &node, Default::default()).unwrap();
        let expected = execute(&frame, &node, Default::default()).unwrap();
        for state in [cached.unwrap(), captured.unwrap()] {
            let actual = execute_resume_step(
                &frame,
                &node,
                &state,
                (31, 0),
                &mut state.clone(),
                &mut ResumeScratch::default(),
            )
            .unwrap();
            assert_eq!(
                actual.to_bits(),
                expected.as_f64().unwrap()[31].to_bits(),
                "slot {slot}"
            );
        }
    }
}
