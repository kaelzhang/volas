#[path = "support/allocation.rs"]
mod allocation;
use std::sync::Arc;
use volas_core::{Column, Continuation, DataFrame, History, Reach, Replay, Result, VolasError};

struct NoReplay;

impl Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<volas_core::Checkpoint>> {
        Ok(None)
    }

    fn continuation(
        &self,
        _: &DataFrame,
        _: &str,
        _: usize,
    ) -> Result<Option<volas_core::CarriedStates>> {
        Ok(None)
    }
}

fn rolling_frame() -> DataFrame {
    let mut frame = DataFrame::new(
        vec!["price".into(), "ma".into()],
        vec![
            Column::f64(vec![5., 7., 11.]),
            Column::f64(vec![5., 6., 9.]),
        ],
        None,
    )
    .unwrap();
    frame
        .set_computed(
            "ma",
            Arc::new(()),
            Reach {
                lookback: 1,
                resume: 0,
                continuation: 1,
                history: History::Window,
            },
        )
        .unwrap();
    frame
}

#[test]
fn selection_reports_a_refused_shared_slab_before_exposing_its_columns() {
    let frame = rolling_frame();
    // Two visible values and one preceding raw value share one slab.
    let (result, fired) = allocation::refuse_next_layout(24, 8, || frame.rows(1, 2, &NoReplay));
    assert!(fired);
    assert_eq!(
        result.unwrap_err(),
        VolasError::Memory("cannot reserve 3 frame slice bytes".into())
    );
    assert_eq!(
        frame.column("price").unwrap().as_f64().unwrap(),
        &[5., 7., 11.]
    );
    let (selected, _, _) = allocation::measure(|| frame.rows(1, 2, &NoReplay).unwrap());
    assert_eq!((selected.height(), selected.lead_rows()), (1, 1));
}

#[test]
fn selection_reports_a_refused_older_lead_after_reserving_visible_values() {
    let first = rolling_frame().rows(1, 3, &NoReplay).unwrap();
    // A two-column, two-row slab is 32 bytes. The older one-row lead is 8.
    let (result, fired) = allocation::refuse_next_layout(8, 8, || first.rows(0, 2, &NoReplay));
    assert!(fired);
    assert_eq!(
        result.unwrap_err(),
        VolasError::Memory("cannot reserve 1 frame slice bytes".into())
    );
    assert_eq!(first.column("price").unwrap().as_f64().unwrap(), &[7., 11.]);
    let selected = first.rows(0, 2, &NoReplay).unwrap();
    assert_eq!((selected.origin(), selected.lead_rows()), (1, 1));
}

#[test]
fn lead_uses_dtype_specific_missing_cells_for_columns_without_history() {
    let frame = DataFrame::new(
        vec![
            "held".into(),
            "price".into(),
            "instant".into(),
            "tag".into(),
        ],
        vec![
            Column::i64(vec![4]),
            Column::f32(vec![0.25]),
            Column::datetime(vec![42]).unwrap(),
            Column::str(vec!["é".into()]),
        ],
        None,
    )
    .unwrap()
    .with_continuation(
        Continuation {
            source_history: volas_core::SourceHistory { spans: vec![volas_core::GenerationSpan { rows: 0..2, generation: volas_core::SourceGeneration::from_words([0, 0, 1]).unwrap() }] },
            origin: 1,
            stale_by_write: false,
            lead_rows: 1,
            lead: vec![("held".into(), Column::i64(vec![2]))],
            computed: vec![],
        },
        |_| unreachable!(),
        |_, _| unreachable!(),
    )
    .unwrap();

    let led = frame.led(&frame, 1).unwrap();
    assert_eq!(led.origin(), 0);
    assert_eq!(led.column("held").unwrap().as_i64().unwrap(), &[2, 4]);
    let price = led.column("price").unwrap();
    assert_eq!(price.dtype(), volas_core::DType::F32);
    assert!(!price.is_valid(0) && price.is_valid(1));
    assert_eq!(price.get_f64(1), 0.25);
    let instant = led.column("instant").unwrap();
    assert!(!instant.is_valid(0) && instant.is_valid(1));
    assert_eq!(instant.as_datetime().unwrap()[1], 42);
    let tag = led.column("tag").unwrap();
    assert!(!tag.is_valid(0));
    assert!(tag.is_valid(1));
    assert_eq!((tag.str_at(0), tag.str_at(1)), (Some(""), Some("é")));
}
