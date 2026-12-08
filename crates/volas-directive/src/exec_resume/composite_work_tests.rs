use super::*;
use volas_core::{Column, DataFrame};
use volas_numeric::exact::work::measure_work;

#[test]
fn composed_trima_overflow_keeps_linear_batch_work_and_step_bits() {
    const W: usize = 48;
    const N: usize = 3 * W;
    let prices: Vec<_> = (0..N)
        .map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX })
        .collect();
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(prices)], None).unwrap();
    let ops = Operands::new(&df, &[]);
    let args = [1, 0, 3, 0, W, 5].map(ArgValue::Usize);
    let name = "macdext";
    let sub = Some("signal");
    let spec = crate::spec::command_spec(name, sub).unwrap();
    let cmd = BoundCommand { name, sub, args: &args, series: &[], spec: &spec };
    let mut states = volas_compute::pass::States::with_marks(vec![W + 4]);
    let (batch, _) = measure_work(12 * N, || composite_causal_pass(&ops, N, &cmd, &mut states));
    let mut previous = composite_initial(&cmd, N, 0).unwrap();
    let mut next = previous.clone();
    for (row, &value) in batch.iter().enumerate() {
        let expected = step(&ops, &cmd, &previous, row, &mut next, 0).unwrap().unwrap();
        assert_eq!(value.to_bits(), expected.to_bits(), "row {row}");
        if row + 1 == N {
            assert_eq!(states.after.as_ref().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), next.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        std::mem::swap(&mut previous, &mut next);
    }
    assert!(batch[N - 1].is_finite());
}

#[test]
fn composed_pass_rejects_an_unknown_smoothing_type() {
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let ops = Operands::new(&df, &[]);
    let args = [1, 0, 2, 0, 2, 9].map(ArgValue::Usize);
    let mut states = volas_compute::pass::States::default();
    let name = "macdext";
    let sub = Some("signal");
    let spec = crate::spec::command_spec(name, sub).unwrap();
    let cmd = BoundCommand { name, sub, args: &args, series: &[], spec: &spec };
    let out = composite_causal_pass(&ops, 1, &cmd, &mut states);
    assert_eq!(out.len(), 1);
    assert!(out[0].is_nan());
    assert!(states.after.is_none());
}
