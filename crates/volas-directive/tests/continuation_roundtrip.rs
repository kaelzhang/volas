use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, VolasError};
use volas_directive::{execute, parse, ContinuationError, LiveFrame, ServiceError};

fn labelled(start: usize, prices: &[f64]) -> DataFrame {
    let index = Index::new(
        None, IndexKind::Range { start: start as i64, len: prices.len() },
    ).unwrap();
    DataFrame::new(vec!["close".into()], vec![Column::f64(prices.to_vec())], Some(index)).unwrap()
}

#[test]
fn window_continuation_rejects_tampered_payload_without_leaking_budget() {
    let budget_handle = volas_core::BudgetLedgerHandle::with_cap(1 << 20);
    let mut budget = budget_handle.open_budget();
    let mut live = LiveFrame::new_in_budget(labelled(0, &[9.0, 11.0, 13.0, 17.0]), &mut budget).unwrap();
    live.install_computed("ma:3@close", (*parse("ma:3@close").unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();
    let record = live.encode_continuation(&mut budget).unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();

    let mut tampered = record.as_bytes().to_vec();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0xFF;
    let committed = budget_handle.committed();
    let result = LiveFrame::restore(data.clone(), &tampered, &mut budget);
    assert!(matches!(result, Err(ServiceError::Continuation(_))));
    assert_eq!(budget_handle.committed(), committed);
}

#[test]
fn restore_rejects_wrong_source_corrupt_truncated_and_trailing_records() {
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let mut live = LiveFrame::new_in_budget(labelled(0, &[1.0, 2.0, 4.0]), &mut budget).unwrap();
    live.install_computed("ema:2", (*parse("ema:2").unwrap()).clone(), Default::default(), &mut budget)
        .unwrap();
    let record = live.encode_continuation(&mut budget).unwrap();
    assert!(record.as_bytes().starts_with(b"VOLASCT1"));
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let wrong = DataFrame::new(
        data.names().to_vec(),
        vec![Column::f64(vec![1.0, 2.0, 5.0]), data.columns()[1].clone()],
        Some((**data.index()).clone()),
    ).unwrap();
    let before = budget_handle.committed();
    assert!(matches!(
        LiveFrame::restore(wrong, record.as_bytes(), &mut budget),
        Err(ServiceError::Continuation(ContinuationError::Binding { .. }))
    ));
    assert_eq!(budget_handle.committed(), before);

    let mut corrupt = record.as_bytes().to_vec();
    corrupt[0] ^= 1;
    let mut trailing = record.as_bytes().to_vec();
    trailing.push(0);
    let bytes = record.as_bytes();
    for rejected in [corrupt.as_slice(), trailing.as_slice(), &bytes[..8], &bytes[..bytes.len() - 1]] {
        let before = budget_handle.committed();
        assert!(matches!(
            LiveFrame::restore(data.clone(), rejected, &mut budget),
            Err(ServiceError::Continuation(_))
        ));
        assert_eq!(budget_handle.committed(), before);
    }
}

#[test]
fn restored_caches_continue_after_append_and_final_row_replacement_at_multiple_cuts() {
    let prices = (1..=48).map(f64::from).collect::<Vec<_>>();
    for expression in ["ema:5", "ma:5", "median:5", "ema:4@(ma:3)"] {
        for cut in [2, 8, 20, 38] {
            let mut budget = MemoryBudget::unbounded();
            let ast = parse(expression).unwrap();
            let mut live = LiveFrame::new_in_budget(labelled(0, &prices[..cut]), &mut budget).unwrap();
            live.install_computed(expression, (*ast).clone(), Default::default(), &mut budget).unwrap();
            let record = live.encode_continuation(&mut budget).unwrap();
            let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
            let mut restored = LiveFrame::restore(data, record.as_bytes(), &mut budget).unwrap();
            assert!(restored.frame().equals(live.frame()));

            restored.append_rows(&labelled(cut, &prices[cut..cut + 2]), &mut budget).unwrap();
            restored.refresh_cached(None, &mut budget).unwrap();
            let expected = execute(&labelled(0, &prices[..cut + 2]), &ast, Default::default()).unwrap();
            assert!(restored.frame().column(expression).unwrap().equals(&expected));

            for replacement in [140.0, 164.0] {
                restored.append_folded(&labelled(cut + 1, &[replacement]), true, &mut budget).unwrap();
                restored.refresh_cached(None, &mut budget).unwrap();
                let mut complete = prices[..cut + 2].to_vec();
                complete[cut + 1] = replacement;
                let expected = execute(&labelled(0, &complete), &ast, Default::default()).unwrap();
                assert!(restored.frame().column(expression).unwrap().equals(&expected));
            }
        }
    }
}

#[test]
fn bounded_cold_error_survives_restore_with_its_structured_cause() {
    let data = |values| DataFrame::new(
        vec!["close".into()], vec![Column::i64(values)], None,
    ).unwrap();
    let budget_handle = volas_core::BudgetLedgerHandle::tracked();
    let mut budget = budget_handle.open_budget();
    let request = "ema:40";
    let mut live = LiveFrame::bounded(data(vec![1, 2]), 3, &[request], Default::default(), &mut budget).unwrap();
    let mut values = vec![3, (1_i64 << 53) + 1];
    values.extend(5..150);
    live.append_rows(&data(values), &mut budget).unwrap();
    let failure = live.refresh_cached(Some(request), &mut budget).unwrap_err();
    let ServiceError::Core(VolasError::PrecisionLoss(message)) = failure else {
        panic!("expected the original precision error, got {failure:?}")
    };

    let record = live.encode_continuation(&mut budget).unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut restored = LiveFrame::restore(data, record.as_bytes(), &mut budget).unwrap();
    assert_eq!(restored.visible_view().height(), live.visible_view().height());
    assert_eq!(
        restored.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)),
        live.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)),
    );
    let before = budget_handle.committed();
    assert!(matches!(
        restored.refresh_cached(Some(request), &mut budget),
        Err(ServiceError::Core(VolasError::PrecisionLoss(restored))) if restored == message
    ));
    assert_eq!(budget_handle.committed(), before);
}
