use super::try_row_pass;
use crate::pass::{States, ValueSink};
use volas_core::VolasError;

#[test]
fn a_declined_kernel_cannot_publish_a_partial_column() {
    let mut capture = States::try_with_marks(vec![1], 1).unwrap();
    let mut seen = Vec::new();
    let values = try_row_pass(4, &mut capture, &mut [0.0], &mut [0.0], 0, |row, _, next, _| {
        seen.push(row);
        next[0] = row as f64;
        Ok((row == 0).then_some(f64::NAN))
    });
    assert_eq!(seen, [0, 1]);
    assert!(values.is_empty());
    assert!(capture.before.is_none() && capture.after.is_none());
    assert!(capture.points.is_empty());
    assert!(capture.snapshot(1, 4).is_none());
    assert!(matches!(capture.take_error(), Err(VolasError::Value(message)) if message == "kernel state rejected"));

    let values = ValueSink::run(None, |sink| {
        Ok(try_row_pass(4, sink, &mut [], &mut [], 0, |row, _, _, _| Ok((row == 0).then_some(f64::NAN))))
    });
    assert!(matches!(values, Err(VolasError::Value(message)) if message == "kernel state rejected"));
}
