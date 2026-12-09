//! Public entry points at the edges of their domain: an empty frame, a write that
//! fails after a state stepped, a date at the end of the calendar.

#[path = "support/publish.rs"]
mod publish;
use publish::Publish as _;
use std::sync::Arc;

use volas_core::{datetime, Column, DataFrame, History, Reach};

fn cached(values: Vec<f64>) -> DataFrame {
    let mut df = DataFrame::new(vec!["value".into()], vec![Column::f64(values)], None).unwrap();
    df.set_computed("value", Arc::new(()), Reach { lookback: 1, resume: 0, continuation: 1, history: History::Window }).unwrap();
    df
}

/// A replay that continues a cached column of a frame without rows writes nothing and
/// leaves it with no state: there is no last row a state could describe.
#[test]
fn continuing_a_cached_column_of_an_empty_frame_carries_no_state() {
    let mut df = cached(Vec::new());
    let empty = Column::f64(Vec::new());
    assert!(matches!(df.continue_computed("value", 0, &empty, Some(vec![1.0]), Some(vec![2.0])), Err(volas_core::VolasError::Value(_))));
    df.continue_computed("value", 0, &empty, None, None).unwrap();
    let meta = &df.computed_columns()[0].1;
    assert_eq!((meta.valid_rows, meta.state.is_some(), meta.state_before_last.is_some()), (0, false, false));
    // and with rows it keeps both
    let mut df = cached(vec![1.0, 2.0, 3.0]);
    df.continue_computed("value", 1, &Column::f64(vec![8.0, 9.0]), Some(vec![1.0]), Some(vec![2.0])).unwrap();
    let meta = &df.computed_columns()[0].1;
    assert_eq!((meta.valid_rows, meta.state.as_ref().map(|state| state.words().unwrap()), meta.state_before_last.as_ref().map(|state| state.words().unwrap())), (3, Some(&[1.0][..]), Some(&[2.0][..])));
}

/// A stepped row whose write fails leaves the column as it was: the states do not
/// advance past a row that was never written.
#[test]
fn a_failed_write_of_a_stepped_row_leaves_the_states_untouched() {
    let mut df = cached(vec![1.0, 2.0, 3.0]);
    df.set_computed_states("value", Some(vec![10.0]), Some(vec![9.0])).unwrap();
    // every row is valid: the row after the last is not a row of the frame, so the
    // continuation is not lent and the step never runs
    let stepped = df.resume_computed_value("value", |_, _, _, _| unreachable!("no row to advance"));
    assert_eq!(stepped.unwrap(), None);
    let meta = &df.computed_columns()[0].1;
    assert_eq!((meta.valid_rows, meta.state.as_ref().map(|state| state.words().unwrap()), meta.state_before_last.as_ref().map(|state| state.words().unwrap())), (3, Some(&[10.0][..]), Some(&[9.0][..])));
    assert_eq!(df.column("value").unwrap().as_f64().unwrap(), &[1.0, 2.0, 3.0]);
    // the same step over a stale row writes it and advances both states
    let mut df = DataFrame::new(vec!["close".into(), "value".into()], vec![Column::f64(vec![5.0, 6.0, 7.0]), Column::f64(vec![1.0, 2.0, 3.0])], None).unwrap();
    df.set_computed("value", Arc::new(()), Reach { lookback: 1, resume: 0, continuation: 1, history: History::Window }).unwrap();
    df.set_computed_states("value", Some(vec![10.0]), Some(vec![9.0])).unwrap();
    df.append(&DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap()).unwrap();
    let stepped = df.resume_computed_value("value", |_, prev, _, next| {
        next[0] = prev[0] + 1.0;
        Some(4.0)
    });
    assert_eq!(stepped.unwrap(), Some(4.0));
    let meta = &df.computed_columns()[0].1;
    assert_eq!((meta.valid_rows, meta.state.as_ref().map(|state| state.words().unwrap()), meta.state_before_last.as_ref().map(|state| state.words().unwrap())), (4, Some(&[11.0][..]), Some(&[10.0][..])));
}

/// A week-based date at the end of the calendar names no instant: an error, not an
/// overflow of the day arithmetic.
#[test]
fn a_week_date_at_the_end_of_the_calendar_is_no_instant() {
    for (text, format) in [
        ("+25252734927768524-W53-7", "%G-W%V-%u"),
        ("25252734927768524-W53-7", "%G-W%V-%u"),
        ("-25252734927768524-W01-1", "%G-W%V-%u"),
        ("25252734927768524 53 6", "%Y %U %w"),
        ("25252734927768524 53 6", "%Y %W %w"),
        ("-25252734927768524 00 0", "%Y %U %w"),
    ] {
        assert!(datetime::parse_ns_format(text, format).is_err(), "{text}");
    }
    assert!(datetime::parse_ns_format("2026-W53-7", "%G-W%V-%u").is_ok());
    assert!(datetime::parse_ns_format("2026 01 1", "%Y %U %w").is_ok());
}
