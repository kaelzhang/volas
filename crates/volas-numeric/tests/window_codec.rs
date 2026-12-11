use volas_numeric::wide::Wide;
use volas_numeric::window::{SlidingWideSum, WideWindowError};

#[test]
fn sparse_frames_require_canonical_integer_zero() {
    let mut ring = SlidingWideSum::try_new(1, usize::MAX).unwrap();
    ring.push(Wide::new(1.0, 4096));
    // Header (9) + 1 queued term (3) + 1 sparse record (6) = 18 words.
    let mut frame = vec![0.0; 18];
    ring.encode_into(&mut frame).unwrap();
    // One queued term uses words 9..12. The first record then starts with
    // the low and high halves of limb index 64. Its high half must be +0.
    assert_eq!(frame[13].to_bits(), 0);
    frame[13] = -0.0;
    assert!(matches!(
        SlidingWideSum::decode(1, &frame, usize::MAX),
        Err(WideWindowError::Invalid)
    ));
}
