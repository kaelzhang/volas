use volas_core::{Column, DataFrame};
use volas_directive::{exec::execute, parse};

#[test]
fn overflowing_line_keeps_the_tiny_alternations_seen_by_kama() {
    let mut close = vec![0.0; 5];
    close.extend([-f64::MAX, -f64::MAX, f64::MAX]);
    let low = 2.0_f64.powi(-1012);
    let step = f64::from_bits(1 << 12);
    close.extend((0..40).map(|i| low + (i % 2) as f64 * step));
    let evaluate = |factor, line| {
        let frame = DataFrame::new(
            vec!["close".to_string()],
            vec![Column::f64(close.iter().map(|x| x * factor).collect())],
            None,
        ).unwrap();
        execute(&frame, &parse(&format!("macdext.{line}:1,0,3,0,4,6")).unwrap(), Default::default()).unwrap()
    };
    for (line, expected) in [("signal", -2.5099797286764643e307), ("histogram", 2.5099797286764643e307)] {
        let ordinary = evaluate(0.25, line).get_f64(47) * 4.0;
        assert_eq!(ordinary, expected);
        assert_eq!(evaluate(1.0, line).get_f64(47), expected);
    }
}
