use volas_directive::{bind_frame, parse, stringify, types::Node};

#[test]
fn bound_tree_is_a_read_only_view() {
    let ast = parse("ema:2").unwrap();
    let Node::Command(c) = ast.node() else { panic!("command expected") };
    assert_eq!(c.args.values()[0].as_usize(), 2);
    assert!(c.args.bare().is_none());
    assert_eq!(c.args.spec().lookback_of(c.args.values()), 1);
    let mut detached = ast.node().clone();
    let Node::Command(c) = &mut detached else { unreachable!() };
    c.series.clear();
    c.name = "untrusted".into();
    assert_eq!(stringify(ast.as_ref()), "ema:2");
}

#[test]
fn binding_preserves_the_bare_command_identity() {
    let ast = bind_frame(&parse("obv").unwrap(), &|_| false).unwrap();
    let Node::Command(c) = ast.node() else { unreachable!() };
    assert_eq!(c.args.bare(), Some("obv"));
}
