#[test]
fn full_cache_rebind_requires_an_explicit_new_binding() {
    use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
    use volas_directive::live::CachePublication;
    use volas_directive::{LiveFrame, bind_live_frame, parse};

    let frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let mut live = LiveFrame::new(frame).unwrap();
    let mut budget = MemoryBudget::host_default();
    let options = Default::default();
    let current = bind_live_frame(&live, &parse("close + 1").unwrap()).unwrap();
    live.install_computed("out", current.clone(), options, &mut budget).unwrap();
    let key: std::sync::Arc<str> = live.computed_binding_key("out").unwrap().into();
    let source = live.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let values = Column::f64(vec![2.0, 3.0]);
    let reach = volas_directive::lookback::reach(&current);
    live.publish_computed_in("out", CachePublication::Install {
        values: values.clone(), directive: current.clone(), reach, states: [None, None],
        anchors: Vec::new(), options, binding_key: key.clone(), source_binding: Some(source.clone()),
    }, &mut budget).unwrap();
    let before = budget.committed();
    let same_key = live.publish_computed_in("out", CachePublication::RebindInstall {
        values, directive: current, reach, states: [None, None], anchors: Vec::new(),
        options, binding_key: key.clone(), source_binding: Some(source),
    }, &mut budget);
    assert!(matches!(same_key, Err(VolasError::Value(_))));
    let different = bind_live_frame(&live, &parse("close + 2").unwrap()).unwrap();
    let different_key = volas_directive::exec::checkpoint_key(
        &different, |name| live.frame().column(name).ok().map(Column::dtype),
    ).unwrap();
    let different_source = live.checkpoint_binding(different_key.clone(), options, 0, 2).unwrap();
    let implicit = live.publish_computed_in("out", CachePublication::Install {
        values: Column::f64(vec![3.0, 4.0]), reach: volas_directive::lookback::reach(&different),
        directive: different, states: [None, None], anchors: Vec::new(), options,
        binding_key: different_key, source_binding: Some(different_source),
    }, &mut budget);
    assert!(matches!(implicit, Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), before);
    assert_eq!(live.computed_binding_key("out"), Some(key.as_ref()));
    assert_eq!(live.frame().column("out").unwrap().as_f64().unwrap(), &[2.0, 3.0]);

    // The cached directive is unchanged when its source dtype changes.
    {
        let values = Column::i64(vec![1, 2]);
        let budget = &mut budget;
        live.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, 1, scope)
        }).and_then(|(candidate, ())| live.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    let directive = live.computed_directive("out").unwrap().clone();
    let rebound_key = volas_directive::exec::checkpoint_key(
        &directive, |name| live.frame().column(name).ok().map(Column::dtype),
    ).unwrap();
    assert_ne!(rebound_key, key);
    let source = live.checkpoint_binding(rebound_key.clone(), options, 0, 2).unwrap();
    let values = volas_directive::execute(live.frame(), &directive, options).unwrap();
    live.publish_computed_in("out", CachePublication::RebindInstall {
        values: values.clone(), reach: volas_directive::lookback::reach(&directive),
        directive, states: [None, None], anchors: Vec::new(), options,
        binding_key: rebound_key.clone(), source_binding: Some(source),
    }, &mut budget).unwrap();
    assert_eq!(live.computed_binding_key("out"), Some(rebound_key.as_ref()));
    assert!(live.frame().column("out").unwrap().equals(&values));
    assert!(!live.has_stale_computed());
}
