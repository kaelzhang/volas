//! The Aroon lines against TA-Lib's tracker written out as its own loop: keep the
//! extreme while it is inside the window, rescan once it has left, let a tie move
//! it to the later bar. Every output must match bit for bit: on clean prices
//! (ties and signed zeros included) whether or not the caller states them clean,
//! and through infinities and missing bars under the missing-window rule.

use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

/// TA-Lib's AROON loop for one line (`up`: highest high, else lowest low),
/// before the missing-window rule.
fn tracker(series: &[f64], period: usize, up: bool) -> Vec<f64> {
    let n = series.len();
    if period == 0 || period >= n {
        return vec![f64::NAN; n];
    }
    let takes = |candidate: f64, extreme: f64| if up { candidate >= extreme } else { candidate <= extreme };
    let mut out = vec![f64::NAN; period];
    let factor = 100.0 / period as f64;
    let (mut trailing, mut at, mut extreme) = (0usize, usize::MAX, 0.0);
    for today in period..n {
        let value = series[today];
        if at == usize::MAX || at < trailing {
            at = trailing;
            extreme = series[trailing];
            for (i, &candidate) in series.iter().enumerate().take(today + 1).skip(trailing + 1) {
                if takes(candidate, extreme) {
                    at = i;
                    extreme = candidate;
                }
            }
        } else if takes(value, extreme) {
            at = today;
            extreme = value;
        }
        out.push(factor * (period as f64 - (today - at) as f64));
        trailing += 1;
    }
    out
}

/// A NaN invalidates the result for its window. Infinities compete with other extrema.
fn ieee_window(series: &[f64], period: usize, up: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; series.len()];
    if period == 0 || period >= series.len() { return out; }
    for (end, value) in out.iter_mut().enumerate().skip(period) {
        let bar = &series[end - period..=end];
        if bar.iter().any(|value| value.is_nan()) { continue; }
        let mut extreme = 0;
        for (i, &candidate) in bar.iter().enumerate().skip(1) {
            if (up && candidate >= bar[extreme]) || (!up && candidate <= bar[extreme]) {
                extreme = i;
            }
        }
        *value = (100.0 / period as f64) * extreme as f64;
    }
    out
}

fn same(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
}

/// A deterministic stream of prices (xorshift), coarse enough to tie often.
struct Prices(u64);
impl Prices {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn series(&mut self, n: usize, levels: u64, special: u64) -> Vec<f64> {
        let mut walk = 0.0;
        (0..n)
            .map(|_| {
                let draw = self.next();
                if special > 0 && draw.is_multiple_of(special) {
                    return [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0][(self.next() % 5) as usize];
                }
                walk += (draw % levels) as f64 - (levels / 2) as f64;
                walk
            })
            .collect()
    }
}

fn check(series: &[f64], period: usize) {
    let opt = prop_options();
    let sc = col(series);
    if period == 0 {
        assert!(prod::aroon_up(&sc, &sc, 0, 0, opt, &mut budget()).is_err());
        assert!(prod::aroon_down(&sc, &sc, 0, 0, opt, &mut budget()).is_err());
        return;
    }
    let clean = series.iter().all(|x| x.is_finite());
    for up in [true, false] {
        let raw = tracker(series, period, up);
        let got = if up {
            values(prod::aroon_up(&sc, &sc, period, 0, opt, &mut budget()).unwrap())
        } else {
            values(prod::aroon_down(&sc, &sc, period, 0, opt, &mut budget()).unwrap())
        };
        if clean {
            assert!(same(&got, &raw), "up={up} period={period} complete: {series:?}");
        }
        assert!(same(&got, &ieee_window(series, period, up)), "up={up} period={period}: {series:?}");
    }
}

#[test]
fn aroon_lines_equal_the_reference_tracker_on_clean_prices() {
    let mut prices = Prices(0x9E37_79B9_7F4A_7C15);
    // Lengths around every block boundary: one window, one bar more, whole
    // blocks, a partial last block.
    for n in [0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 29, 30, 31, 45, 64, 257] {
        for period in [0, 1, 2, 3, 4, 14, 15, 25, 29, 63, 300] {
            for levels in [2, 3, 7, 1000] {
                check(&prices.series(n, levels, 0), period);
            }
        }
    }
}

#[test]
fn aroon_lines_equal_the_reference_tracker_through_missing_and_infinite_bars() {
    let mut prices = Prices(0xD1B5_4A32_D192_ED03);
    for n in [1, 2, 5, 16, 64, 257] {
        for period in [1, 2, 3, 14, 25] {
            for special in [2, 3, 9, 40] {
                check(&prices.series(n, 5, special), period);
            }
        }
    }
    // A missing first bar of a rescan window is never beaten until it leaves.
    check(&[f64::NAN, 5.0, 4.0, 6.0, 3.0, 2.0, 7.0, 1.0], 2);
    check(&[1.0, f64::NAN, f64::NAN, 2.0, 2.0, -0.0, 0.0, -0.0, 3.0], 3);
}

#[test]
fn aroon_trends_rescan_every_bar_or_never() {
    let rising: Vec<f64> = (0..200).map(f64::from).collect();
    let falling: Vec<f64> = (0..200).map(|i| -f64::from(i)).collect();
    let flat = vec![1.5; 200];
    for series in [&rising, &falling, &flat] {
        check(series, 14);
        check(series, 1);
    }
}
