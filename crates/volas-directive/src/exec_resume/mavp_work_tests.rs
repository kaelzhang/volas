use super::*;
use volas_numeric::exact::work::measure_work;

#[test]
fn mavp_batch_resume_carries_the_tail_once() {
    const W: usize = 18;
    const FROM: usize = 6 * W;
    const N: usize = FROM + 24;
    let mavp = Mavp::new(&[W, W, 8].map(ArgValue::Usize));
    let values: Vec<_> = (1..=N).map(|i| i as f64).collect();
    let requests = [W as f64; N];
    let state = mavp.pass(&values[..FROM], &requests[..FROM], 0, &[]).unwrap().unwrap().after;
    let expected = mavp.pass(&values, &requests, 0, &[]).unwrap().unwrap();
    let mut out = Vec::new();
    let (advanced, _) = measure_work(4 * N, || {
        mavp.recursive_resume(&values, &requests, &state, FROM, &mut out).unwrap().unwrap()
    });
    assert_eq!(advanced, expected.after);
    assert_eq!(out, expected.values.as_f64().unwrap()[FROM..]);
}
