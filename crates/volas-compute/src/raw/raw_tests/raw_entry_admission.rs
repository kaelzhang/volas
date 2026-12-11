//! Public raw entries reject unpaired columns and mis-sized outputs before
//! they write to anything the caller owns.

use crate::raw::indicators as ind;
use volas_core::VolasError;

const SENTINEL: f64 = 123.25;

#[test]
fn a_percent_oscillator_rejects_unpaired_columns_without_writing() {
    assert!(ind::RecursivePpo::new(0, 2, 1).is_none());
    assert!(ind::RecursivePpo::new(1, 0, 1).is_none());
    let ppo = ind::RecursivePpo::new(1, 2, 1).unwrap();
    let got = ppo.pass(&[2.0, 6.0], 0, true, &mut ());
    assert!(got[0].is_nan());
    // EMA(1)[1]=6.0, EMA(2)[1]=4.0 -> (6 - 4) / 4 * 100 = 50 %.
    assert_eq!(got[1], 50.0);
}

#[test]
fn moving_average_snapshots_write_exactly_the_boundaries_they_hold() {
    use crate::StateWordWriter;
    // Eight rows, a requested boundary at four. Every stage holds a state there
    // and at the last two boundaries; EMA(1) holds one after every row. Five
    // was not requested, and no boundary lies past the eight rows.
    let data: Vec<f64> = (1..=8).map(f64::from).collect();
    let stages = [(3, 0), (3, 1), (3, 2), (3, 3), (3, 6), (1, 0)]
        .map(|(period, matype)| (period, matype, ind::MaStage::new(period, matype).unwrap()));
    for (period, matype, stage) in stages.into_iter().chain([(1, 1, ind::MaStage::ema(1))]) {
        let identity = (period, matype) == (1, 1);
        let (_, snapshots) = stage.capture_pass(&data, 0, &[4], None).unwrap().unwrap();
        for end in (0..=data.len() + 2).chain([usize::MAX - 1, usize::MAX]) {
            let case = format!("period {period}, matype {matype}, end {end}");
            let mut words = Vec::with_capacity(65);
            words.push(SENTINEL);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                snapshots.write(end, &mut StateWordWriter::new(&mut words, 64).unwrap())
            }))
            .unwrap_or_else(|_| panic!("{case}: panicked"));
            assert_eq!(snapshots.has(end), result.is_ok(), "{case}");
            match result {
                Ok(()) => assert!(words.len() > 1, "{case}"),
                Err(error) => {
                    assert!(matches!(error, VolasError::Value(_)), "{case}: {error}");
                    assert_eq!(words, [SENTINEL], "{case}");
                }
            }
            let held = [4, 7, 8].contains(&end) || (identity && (1..=data.len()).contains(&end));
            let foreign = end > data.len() || (end == 5 && !identity);
            assert!(!held || snapshots.has(end), "{case}");
            assert!(!foreign || !snapshots.has(end), "{case}");
        }
    }
}

