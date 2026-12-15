use super::{tests::capture_batch, *};
use volas_core::IndexKind;

const MIN: i64 = 60_000_000_000;

#[test]
fn batch_publication_requires_room_for_all_coarse_rows() {
    let spec = AggSpec::new(crate::Agg::Last, []);
    let payload = "x".repeat(512);
    let seed = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec![payload.clone()])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut init_budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(seed, TimeFrame::Min1, spec, &mut init_budget).unwrap();
    let before_open_key = forming.open_key();

    // Each of four separate periods contributes a row to the callback output.
    let fine = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec![
            payload.clone(),
            payload.clone(),
            payload.clone(),
            payload,
        ])],
        Some(
            Index::new(
                None,
                IndexKind::Datetime(vec![MIN, 2 * MIN, 3 * MIN, 4 * MIN].into(), Tz::Utc),
            )
            .unwrap(),
        ),
    )
    .unwrap();

    // Measure budget consumed by the 4 `fold_bar` steps alone (without `out_rows` or `combined.append`).
    let mut fold_only_budget = MemoryBudget::host_default();
    let mut probe = forming.try_clone(&mut fold_only_budget).unwrap();
    for i in 0..fine.height() {
        probe.fold_bar(&fine, i, &mut fold_only_budget).unwrap();
    }
    let fold_only_bytes = fold_only_budget.committed() as u64;

    // The batch must refuse before publication, leaving its holder unchanged.
    let mut tight = MemoryBudget::with_cap(Some(fold_only_bytes));
    let err = capture_batch(&mut forming, &fine, &Tz::Utc, None, &mut tight)
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "{err}");
    assert_eq!(forming.open_key(), before_open_key);
    assert_eq!(tight.committed(), 0);

    // The callback rows are temporary, and only the final period stays charged.
    let mut generous = MemoryBudget::host_default();
    let (combined, replaces) = capture_batch(&mut forming, &fine, &Tz::Utc, None, &mut generous)
        .unwrap();
    assert!(!replaces);
    assert_eq!(combined.height(), 4);
    assert_eq!(
        generous.committed(),
        forming.retained_bytes_in_budget(&mut generous).unwrap(),
    );
    drop(forming);
    assert_eq!(generous.committed(), 0);
}

#[test]
fn single_row_batch_publication_and_resends_keep_amortized_growth() {
    use crate::{Agg, AggSpec, TimeFrame};
    use volas_core::{Column, Index, IndexKind, Tz};

    let mut bar = FormingBar::from_admitted(
        TimeFrame::from_label("1D").unwrap(),
        AggSpec::new(Agg::Sum, []),
        FormingState::Unseeded,
    );
    let mut budget = MemoryBudget::host_default();
    let mut published = None;
    let mut previous = None;
    let mut pointer_changes = 0;
    let mut total = 0.0;
    for row in 0..128_i64 {
        let index = Index::new(None, IndexKind::Datetime(vec![row * 1_000_000_000].into(), Tz::Utc)).unwrap();
        for value in [row as f64, row as f64 + 0.5] {
            let input = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![value])], Some(index.clone())).unwrap();
            bar.fold_batch_into(
                &mut published, &input, &Tz::Utc, None, &mut budget, |_, _, _| Ok(()),
                |target, rows, replaces, _| {
                    assert_eq!(rows.height(), 1);
                    assert_eq!(replaces, target.is_some());
                    *target = Some(rows.column("x")?.as_f64().unwrap()[0]);
                    Ok(())
                },
                |error| error,
            ).unwrap();
            assert_eq!(published, Some(total + value));
            let raw = bar.bars().unwrap().column("x").unwrap().as_f64().unwrap();
            assert_eq!(raw.len(), row as usize + 1);
            assert_eq!(raw[row as usize], value);
            let next = raw.as_ptr();
            pointer_changes += usize::from(previous.is_some_and(|previous| previous != next));
            previous = Some(next);
        }
        total += row as f64 + 0.5;
    }
    assert!(pointer_changes <= 16, "{pointer_changes} backing pointer changes for 128 appends and 128 resends");

    let before = budget.committed();
    let published_before = published;
    let index = Index::new(None, IndexKind::Datetime(vec![127_000_000_000].into(), Tz::Utc)).unwrap();
    let resend = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1000.0])], Some(index)).unwrap();
    let error = bar.fold_batch_into(
        &mut published, &resend, &Tz::Utc, None, &mut budget, |_, _, _| Ok(()),
        |_, rows, replaces, budget| {
            assert!(replaces);
            assert_eq!(rows.column("x")?.as_f64().unwrap()[0], total - 127.5 + 1000.0);
            let mut scope = budget.scope();
            scope.charge_persistent(1, 8, "callback draft")?;
            scope.commit();
            Err(VolasError::Value("publication refused".into()))
        },
        |error| error,
    ).unwrap_err();
    assert!(matches!(error, VolasError::Value(message) if message == "publication refused"));
    assert_eq!(published, published_before);
    assert_eq!(budget.committed(), before);
    let raw = bar.bars().unwrap().column("x").unwrap().as_f64().unwrap();
    assert_eq!(Some(raw.as_ptr()), previous);
    assert_eq!(raw[127], 127.5);
}
