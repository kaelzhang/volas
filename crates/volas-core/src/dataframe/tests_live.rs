//! A cached column's live session advances in place by one row and keeps the row
//! before as its own record; every refusal restores the column and both endpoints.

use super::*;
use super::test_publish::Publish;
use crate::materialization::StateWorkspace;

/// A running total that remembers its value one row earlier.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Total {
    sum: f64,
    undo: Option<f64>,
}

impl LiveState for Total {
    type Item = ();

    fn snapshot_len(&self) -> usize { 1 }

    fn write_snapshot(&self, _: &[()], output: &mut [f64]) { output[0] = self.sum; }

    fn previous(&self) -> Option<Self> { self.undo.map(|sum| Self { sum, undo: None }) }
}

fn session(total: Total) -> StateBuffer {
    let mut slot = None;
    let bytes = StateBuffer::stage_bytes::<Total>(&mut slot, 0).unwrap();
    let mut workspace = StateWorkspace::admit_host("test session", 0, bytes).unwrap();
    StateBuffer::stage_live(&mut slot, 0, &mut workspace, |_| total).unwrap();
    slot.unwrap()
}

/// `x` = 1, 2, 4 and the running total `c` = 1, 3, 7 cached over it. The last bar
/// is replaced, so `c` is stale at row 2 and resumes from the total 3 at row 1.
fn replaced(column: Column) -> DataFrame {
    let mut df = DataFrame::new(vec!["x".into(), "c".into()], vec![Column::f64(vec![1.0, 2.0, 4.0]), column], None).unwrap();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    df.set_computed("c", std::sync::Arc::new(()), reach).unwrap();
    let state = session(Total { sum: 7.0, undo: Some(3.0) });
    let before = state.previous();
    df.set_computed_buffers("c", Some(state), before);
    assert_eq!(df.computed_state_bytes("c"), df.computed_resume_buffer("c").unwrap().allocated_bytes());
    let bar = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![5.0])], None).unwrap();
    df.replace_last_row(&bar, 0).unwrap();
    df
}

fn carried(df: &DataFrame) -> String {
    format!("{:?} {:?}", df.continuation().unwrap(), df.column("c").unwrap())
}

type Step = fn(&DataFrame, &mut Total) -> Result<Option<f64>>;

fn add(df: &DataFrame, total: &mut Total) -> Result<Option<f64>> {
    total.undo = Some(total.sum);
    total.sum += df.column("x").unwrap().get_f64(2);
    Ok(Some(total.sum))
}

#[test]
fn a_replaced_row_resumes_in_place_from_the_session_record() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let opened = df.computed_resume_buffer("c").unwrap().live::<Total>();
    assert_eq!(opened, Some(Total { sum: 3.0, undo: None }));
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(8.0));
    assert_eq!(df.column("c").unwrap().as_f64().unwrap(), &[1.0, 3.0, 8.0]);
    let state = df.computed_resume_buffer("c").unwrap();
    assert_eq!(state.live::<Total>(), Some(Total { sum: 8.0, undo: Some(3.0) }));
    let continuation = df.continuation().unwrap();
    assert_eq!(continuation.computed[0].state_before_last.as_deref(), Some(&[3.0][..]));
    assert_eq!(df.computed_state_bytes("c"), state.allocated_bytes());
}

#[test]
fn every_refusal_restores_the_column_and_both_endpoints() {
    let refusals: [Step; 2] = [
        |_, total| { total.sum = -1.0; Err(VolasError::Value("refused row".into())) },
        |_, total| { total.sum = -1.0; Ok(None) },
    ];
    for step in refusals {
        let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
        let before = carried(&df);
        assert!(df.advance_computed_live("c", |state| state.live::<Total>(), step).unwrap_or(None).is_none());
        assert_eq!(carried(&df), before);
        assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(8.0));
    }
    // A column whose dtype cannot hold a one-row value declines before the step.
    let mut df = replaced(Column::i64(vec![1, 3, 7]));
    let before = carried(&df);
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), None);
    assert_eq!(carried(&df), before);
    // A session it cannot open is declined without a change.
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let before = carried(&df);
    assert_eq!(df.advance_computed_live("c", |_| None::<Total>, add).unwrap(), None);
    assert_eq!(df.advance_computed_live("missing", |state| state.live::<Total>(), add).unwrap(), None);
    assert_eq!(carried(&df), before);
}

#[test]
fn a_shared_session_is_copied_and_the_other_frame_keeps_its_own() {
    let mut df = replaced(Column::f64(vec![1.0, 3.0, 7.0]));
    let sibling = df.clone();
    let before = carried(&sibling);
    assert_eq!(df.advance_computed_live("c", |state| state.live::<Total>(), add).unwrap(), Some(8.0));
    assert_eq!(carried(&sibling), before);
    assert_eq!(sibling.computed_resume_buffer("c").unwrap().live::<Total>(), Some(Total { sum: 3.0, undo: None }));
}
