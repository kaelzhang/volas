use super::try_row_pass;
use volas_core::VolasError;

#[test]
fn a_declined_kernel_cannot_publish_a_partial_column() {
    let ws = crate::raw::codec_test_support::workspace();
    let mut seen = Vec::new();
    let values = try_row_pass(4, &ws, &mut [0.0], &mut [0.0], 0, |row, _, next, _| {
        seen.push(row);
        next[0] = row as f64;
        Ok((row == 0).then_some(f64::NAN))
    });
    assert_eq!(seen, [0, 1]);
    assert!(matches!(values, Err(VolasError::Value(message)) if message == "kernel state rejected"));
}
