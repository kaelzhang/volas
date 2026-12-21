use super::*;
use crate::{CombineOp, TimeError};
use volas_core::budget::MemoryBudget;

#[test]
fn fold_batch_rejects_tz_awareness_mismatch_including_empty_batch() {
    use volas_core::{Column, Index, IndexKind, Tz};

    let empty = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![])],
            Some(Index::new(None, IndexKind::Datetime(Vec::<i64>::new().into(), tz)).unwrap()),
        )
        .unwrap()
    };
    let single = |tz: Tz| {
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0])],
            Some(Index::new(None, IndexKind::Datetime(vec![0].into(), tz)).unwrap()),
        )
        .unwrap()
    };

    let mut fb = FormingBar::from_admitted(
        TimeFrame::Day1,
        AggSpec::new(CombineOp::Sum, []),
        FormingState::Unseeded,
    );
    let mut budget = MemoryBudget::tracked();

    let err = fb
        .prepare(
            FormingEdit::Append {
                fine: &empty(Tz::Naive),
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut budget,
        )
        .err()
        .expect("timezone mismatch");
    assert!(
        matches!(&err, TimeError::Core(VolasError::Value(m)) if m == "cannot append a tz-naive bar to a tz-aware period-aggregated DataFrame"),
        "expected tz-naive/tz-aware mismatch for empty batch, got {err:?}"
    );

    let err = fb
        .prepare(
            FormingEdit::Append {
                fine: &empty(Tz::Utc),
                tz: &Tz::Naive,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut budget,
        )
        .err()
        .expect("timezone mismatch");
    assert!(
        matches!(&err, TimeError::Core(VolasError::Value(m)) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for empty batch, got {err:?}"
    );

    let err = fb
        .prepare(
            FormingEdit::Append {
                fine: &single(Tz::Utc),
                tz: &Tz::Naive,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut budget,
        )
        .err()
        .expect("timezone mismatch");
    assert!(
        matches!(&err, TimeError::Core(VolasError::Value(m)) if m == "cannot append a tz-aware bar to a tz-naive period-aggregated DataFrame"),
        "expected tz-aware/tz-naive mismatch for non-empty batch, got {err:?}"
    );
    assert!(fb.bars().is_none());

    let empty_naive = empty(Tz::Naive);
    let next = fb
        .prepare(
            FormingEdit::Append {
                fine: &empty_naive,
                tz: &Tz::Naive,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut budget,
        )
        .unwrap();
    assert!(next.rows().is_none());
    next.land();
    assert!(fb.bars().is_none());
    assert_eq!(budget.report().reserved_bytes, 0);
}
