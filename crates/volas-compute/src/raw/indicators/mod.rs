//! Technical indicators as pure-Rust functions over `f64` / `bool` slices, over rows
//! taken to be complete (see [`crate::raw`]).
//!
//! Ported from stock-pandas's Rust core (the pyo3 wrappers are stripped; the math
//! is unchanged). All float results use `NaN` for warm-up / undefined values.
//!
//! Organised by responsibility into one submodule per indicator family; every
//! function is re-exported here, so callers keep using `indicators::<name>`
//! regardless of which submodule owns it.

mod bands;
mod candles;
pub(crate) mod directional;
pub(crate) mod group_a;
pub(crate) mod group_b;
pub(crate) mod hilbert;
mod math_ops;
mod momentum;
mod oscillators;
mod kdj;
pub(crate) mod statistic;
mod stochastic;
mod transform;
pub(crate) mod trend;
pub(crate) mod volume;

pub use bands::*;
pub use candles::*;
pub use directional::*;
pub use group_a::*;
pub use group_b::*;
pub use hilbert::*;
pub(crate) use math_ops::*;
pub use momentum::*;
pub(crate) use oscillators::*;
pub use kdj::*;
pub use statistic::*;
pub(crate) use stochastic::*;
pub use transform::*;
pub use trend::*;
pub use volume::*;

/// Shared deterministic test fixtures + the bit-exact state-carry oracle, reused by
/// every submodule's `#[cfg(test)] mod tests` (via `use crate::raw::indicators::test_support::*;`).
/// Kept in the parent so the generators and the `assert_bits` comparator are not
/// duplicated across files.
#[cfg(test)]
pub(crate) mod test_support {
    /// A non-degenerate oscillating series (sine carrier + slow drift), long enough
    /// that every indicator is well past its warm-up. Iterating a resume's `from`
    /// across this naturally fires the rare rolling-extreme rebuild / new-extreme arms.
    pub fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                100.0 + 0.05 * t + 6.0 * (t * 0.30).sin() + 2.0 * (t * 0.11).cos()
            })
            .collect()
    }

    /// Oscillating high/low/close triplet. The carrier swings hard enough (and the
    /// two sines beat against each other) that a Parabolic-SAR walk reverses in BOTH
    /// directions repeatedly, and the directional-movement extremes flip sign — so a
    /// resume iterated over many `from` offsets exercises every reversal arm.
    pub fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut high = Vec::with_capacity(n);
        let mut low = Vec::with_capacity(n);
        let mut close = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64;
            let mid = 100.0 + 0.04 * t + 8.0 * (t * 0.25).sin() + 3.0 * (t * 0.13).cos();
            let span = 1.5 + 0.8 * (t * 0.37).sin().abs();
            high.push(mid + span);
            low.push(mid - span);
            // Close walks within the bar, sometimes near the high, sometimes the low.
            close.push(mid + span * 0.6 * (t * 0.41).sin());
        }
        (high, low, close)
    }

    /// Compare two slices for exact bit equality (NaN == NaN) — the state-carry oracle:
    /// a resume fed the carried state of a full compute over the head must reproduce
    /// the tail of a full compute over the whole input, bit-for-bit.
    pub fn assert_bits(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(
            a.len(),
            b.len(),
            "{what}: length {} != {}",
            a.len(),
            b.len()
        );
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "{what}: bar {i}: resume {x:?} != full {y:?}",
            );
        }
    }

    pub fn col(data: &[f64]) -> volas_core::Column {
        volas_core::Column::f64(data.to_vec())
    }

    pub fn values(col: volas_core::Column) -> Vec<f64> {
        (0..col.len()).map(|row| if col.is_valid(row) { col.get_f64(row) } else { f64::NAN }).collect()
    }

    pub fn prop_options() -> crate::IndicatorOptions {
        crate::IndicatorOptions {
            nan_policy: volas_core::NanPolicy::Propagate,
            ..crate::IndicatorOptions::default()
        }
    }

    pub fn obs_options() -> crate::IndicatorOptions {
        crate::IndicatorOptions {
            nan_policy: volas_core::NanPolicy::Omit,
            ..crate::IndicatorOptions::default()
        }
    }

    pub fn budget() -> volas_core::budget::MemoryBudget {
        volas_core::budget::MemoryBudget::tracked()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{budget, col, prop_options, values};
    use super::*;
    use crate::indicators as prod;

    #[test]
    fn ma_basic() {
        let r = values(crate::kernels::sma(&col(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3, 0, prop_options(), &mut budget()).unwrap());
        assert!(r[0].is_nan() && r[1].is_nan());
        assert!((r[2] - 2.0).abs() < 1e-10);
        assert!((r[4] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn tr_atr_basic() {
        let high = col(&[10.0, 12.0, 11.0]);
        let low = col(&[8.0, 9.0, 10.0]);
        let close = col(&[9.0, 11.0, 10.5]);
        let t = values(prod::tr(&high, &low, &close, prop_options(), &mut budget()).unwrap());
        assert!(t[0].is_nan()); // TA-Lib: no TR at index 0
                                // tr[1] = max(hl=3, hc=|12-9|=3, lc=|9-9|=0) = 3 ; tr[2] = max(1,0,1) = 1
        assert!((t[1] - 3.0).abs() < 1e-10);
        assert!((t[2] - 1.0).abs() < 1e-10);
        // atr:2 SMA-seeded Wilder -> seed at idx 2 = mean(tr[1], tr[2]) = mean(3,1) = 2
        let a = values(prod::atr(&high, &low, &close, 2, prop_options(), &mut budget()).unwrap());
        assert!(a[0].is_nan() && a[1].is_nan());
        assert!((a[2] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn rsi_bounds() {
        let close: Vec<f64> = (1..=30).map(|x| x as f64).collect();
        let r = values(prod::rsi(&col(&close), 14, prop_options(), &mut budget()).unwrap());
        // strictly increasing -> RSI 100 once defined
        assert!((r[29] - 100.0).abs() < 1e-9);
    }

    fn bool_options(col: &volas_core::Column) -> Vec<Option<bool>> {
        let values = col.as_bool().expect("bool column");
        (0..col.len()).map(|i| col.is_valid(i).then_some(values[i])).collect()
    }

    #[test]
    fn repeat_uses_kleene_truth_and_rejects_a_zero_window() {
        use volas_core::budget::MemoryBudget;
        use volas_core::Column;
        let (t, f) = (Some(true), Some(false));
        let run = |vals: &[Option<bool>], k: usize| {
            let mut budget = MemoryBudget::tracked();
            let col = Column::bool_from_options(vals.to_vec());
            bool_options(&crate::indicators::repeat(&col, k, &mut budget).unwrap())
        };
        // Kleene AND over the window: the first row's window reaches before the start
        assert_eq!(run(&[t, t, t, f], 2), vec![None, t, t, f]);
        assert_eq!(run(&[f, t, None, t], 2), vec![f, f, None, None]);
        assert_eq!(run(&[t, None], 1), vec![t, None]);
        let mut budget = volas_core::test_support::ar7_tracked_budget();
        let col = Column::bool_from_options(vec![t, f]);
        assert!(matches!(
            crate::indicators::repeat(&col, 0, &mut budget),
            Err(volas_core::VolasError::Value(message)) if message == "rolling window must be >= 1"
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn increase_is_the_kleene_and_of_its_steps() {
        use volas_core::budget::MemoryBudget;
        use volas_core::{Column, Validity};
        use crate::{Clock, IndicatorOptions};
        let (t, f) = (Some(true), Some(false));
        let x = Column::f64_with(
            vec![1.0, 2.0, 3.0, 2.0, 0.0, 5.0, 6.0],
            Validity::from_valid_iter(7, [true, true, true, true, false, true, true]).unwrap(),
        ).unwrap();
        let run = |col: &Column, k: usize, dir: i32, clock: Clock| {
            let mut budget = MemoryBudget::tracked();
            let opts = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
            bool_options(&crate::indicators::increase(col, k, dir, opts, &mut budget).unwrap())
        };
        assert_eq!(run(&x, 1, 1, Clock::Positions), vec![None, t, t, f, None, None, t]);
        assert_eq!(run(&x, 2, 1, Clock::Positions), vec![None, None, t, f, f, None, None]);
        assert_eq!(run(&x, 1, -1, Clock::Positions), vec![None, f, f, t, None, None, f]);
        assert_eq!(run(&x, 1, 1, Clock::Observations), vec![None, t, t, f, None, t, t]);
        assert_eq!(run(&x, 2, 1, Clock::Observations), vec![None, None, t, f, None, f, t]);
        assert_eq!(run(&x, 1, -1, Clock::Observations), vec![None, f, f, t, None, f, f]);
        let pair = Column::f64(vec![1.0, 2.0]);
        assert_eq!(run(&pair, 1, 0, Clock::Observations), vec![None, f]); // no direction holds
    }

    #[test]
    fn nan_delta_and_oversized_windows() {
        use volas_core::budget::MemoryBudget;
        use volas_core::Column;
        use crate::IndicatorOptions;
        // rsi skips NaN deltas (the `continue` branch)
        let r = values(prod::rsi(&col(&[1.0, f64::NAN, 3.0, 4.0, 5.0]), 2, prop_options(), &mut budget()).unwrap());
        assert_eq!(r.len(), 5);
        // increase / repeat are missing while the window exceeds the rows so far
        let mut budget = MemoryBudget::tracked();
        let pair = Column::f64(vec![1.0, 2.0]);
        assert_eq!(bool_options(&crate::indicators::increase(&pair, 5, 1, IndicatorOptions::default(), &mut budget).unwrap()), vec![None, None]);
        let trues = Column::bool_from_options(vec![Some(true), Some(true)]);
        assert_eq!(bool_options(&crate::indicators::repeat(&trues, 5, &mut budget).unwrap()), vec![None, None]);
    }

    /// Zero-denominator / flat-data branches (no range, no variance, no directional
    /// movement) — the `… == 0 { 0.0 }` fall-backs that real price series never reach.
    #[test]
    fn flat_data_produces_zero_for_undefined_indicator_ratios() {
        const N: usize = 40;
        let opt = prop_options();
        let f_vec = vec![100.0; N]; // perfectly flat OHLC: every range / variance is 0
        let f = col(&f_vec);
        let vol = col(&vec![1000.0; N]);
        // willr flat range; bop no range; cci zero deviation; mfi zero/again-flat flow.
        assert!(values(prod::willr(&f, &f, &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::bop(&f, &f, &f, &f, opt, &mut budget()).unwrap()).iter().all(|x| *x == 0.0));
        assert!(values(prod::cci(&f, &f, &f, 14, 0, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::mfi(&f, &f, &f, &vol, 14, 0, opt, &mut budget()).unwrap()).contains(&0.0));
        // directional: smoothed TR is 0, so +DI / −DI / DX are 0.
        assert!(values(prod::plus_di(&f, &f, &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::minus_di(&f, &f, &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::dx(&f, &f, &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        // statistics: zero variance / zero regression denominator.
        assert!(values(prod::stddev(&f, 5, 1.0, 0, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::correl(&f, &f, 30, 0, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::beta(&f, &f, 5, 0, opt, &mut budget()).unwrap()).contains(&0.0));
        // oscillators: flat stochastic range; CMO's flat-window guard; volume: zero
        // money-flow multiplier.
        assert!(values(prod::stoch_fastk(&f, &f, &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::cmo(&f, 14, opt, &mut budget()).unwrap()).contains(&0.0));
        assert!(values(prod::ad(&f, &f, &f, &vol, opt, &mut budget()).unwrap()).contains(&0.0));
        // kama efficiency ratio defaults to 1.0 when there is no net change.
        assert_eq!(values(prod::kama(&f, 30, 0, opt, &mut budget()).unwrap()).len(), N);

        // cmo skips NaN deltas (the shared gains/losses helper's `continue`).
        assert_eq!(values(prod::cmo(&col(&[100.0, f64::NAN, 102.0, 103.0, 104.0]), 2, opt, &mut budget()).unwrap()).len(), 5);

        // DX inner zero: inside bars give nonzero TR but no directional movement, so
        // +DI + −DI == 0 while smoothed TR != 0.
        let hi: Vec<f64> = (0..N).map(|i| 110.0 - i as f64 * 0.3).collect();
        let lo: Vec<f64> = (0..N).map(|i| 90.0 + i as f64 * 0.3).collect();
        assert!(values(prod::dx(&col(&hi), &col(&lo), &f, 14, opt, &mut budget()).unwrap()).contains(&0.0));

        // roc / beta: a zero prior price yields a 0 result (the divide-by-zero guard).
        let z = col(&[0.0, 0.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0]);
        assert_eq!(values(prod::roc(&z, 2, opt, &mut budget()).unwrap())[2], 0.0);
        assert!(values(prod::beta(&z, &col(&f_vec[..8]), 5, 0, opt, &mut budget()).unwrap()).contains(&0.0));

        // accbands: high + low == 0 falls back to the bare high / low edge.
        let pos = col(&vec![5.0; N]);
        let neg = col(&vec![-5.0; N]);
        assert!(values(prod::accbands_upper(&pos, &neg, 20, 0, opt, &mut budget()).unwrap())
            .iter()
            .any(|x| (*x - 5.0).abs() < 1e-9));
        assert!(values(prod::accbands_lower(&pos, &neg, 20, 0, opt, &mut budget()).unwrap())
            .iter()
            .any(|x| (*x + 5.0).abs() < 1e-9));

        // adosc with fast == slow == 1 has lookback 0, so it emits at index 0.
        assert!(!values(prod::adosc(&f, &f, &f, &vol, 1, 1, opt, &mut budget()).unwrap())[0].is_nan());
    }

    /// SAR initial-direction branches (down-opening) and SAREXT start-value sign
    /// branches, which the upward-opening tencent series does not exercise.
    #[test]
    fn sar_initial_direction_branches() {
        let opt = prop_options();
        // Down-opening: −DM at bar 1 is positive, so SAR starts short.
        let hi = col(&[110.0, 105.0, 104.0, 106.0, 108.0, 107.0]);
        let lo = col(&[100.0, 95.0, 94.0, 96.0, 98.0, 97.0]);
        assert_eq!(values(prod::sar(&hi, &lo, 0.02, 0.2, opt, &mut budget()).unwrap()).len(), 6);
        // SAREXT with an explicit positive then negative start value.
        assert_eq!(
            values(prod::sarext(&hi, &lo, 1.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, opt, &mut budget()).unwrap()).len(),
            6
        );
        assert_eq!(
            values(prod::sarext(&hi, &lo, -1.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, opt, &mut budget()).unwrap()).len(),
            6
        );
    }

    #[test]
    fn assert_bits_reports_length_mismatch() {
        let err = std::panic::catch_unwind(|| {
            test_support::assert_bits(&[1.0], &[], "length-check");
        });
        assert!(err.is_err());
    }

    /// Warm-up guards reached only by degenerate periods / inputs.
    #[test]
    fn warmup_guards() {
        let opt = prop_options();
        let p2 = col(&[1.0, 2.0]);
        assert!(values(prod::mom(&p2, 5, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan())); // period >= n
        assert!(values(prod::roc(&p2, 5, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
        assert!(values(prod::rocp(&p2, 5, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
        assert_eq!(values(prod::rocr(&col(&[0.0, 2.0]), 1, opt, &mut budget()).unwrap())[1], 0.0);
        assert!(prod::imi(&p2, &p2, 0, 0, opt, &mut budget()).is_err());
        assert!(prod::aroon_up(&col(&[1.0]), &col(&[1.0]), 0, 0, opt, &mut budget()).is_err()); // period == 0
        let f = col(&[100.0; 5]);
        assert!(prod::ultosc(&f, &f, &f, 0, 14, 28, 0, opt, &mut budget()).is_err()); // p1 == 0
        assert!(values(prod::adx(&f, &f, &f, 14, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan())); // 2*period-1 >= n
        assert!(values(prod::t3(&f, 10, 0.7, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan())); // 6*(period-1) >= n
    }
}

#[cfg(test)]
mod complete_input_extents_tests;
#[cfg(test)]
mod nonfinite_terms_tests;
#[cfg(test)]
mod numerics_tests;
#[cfg(test)]
mod parameter_guards_tests;
#[cfg(test)]
mod range_scale_tests;
