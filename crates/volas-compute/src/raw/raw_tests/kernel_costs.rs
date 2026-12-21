//! Exact-bit fingerprint matrix for compute kernels.
use crate::indicators as prod;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::window;
use volas_core::budget::MemoryBudget;
use volas_core::test_support::ar7_tracked_budget;
use volas_core::{Column, NanPolicy, ReductionOptions, VolasError};
use crate::IndicatorOptions;

fn options() -> ReductionOptions {
    ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() }
}

fn prices(n: usize) -> Vec<f64> {
    (0..n).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect()
}

fn checksum(x: &[f64]) -> u64 {
    x.iter().fold(0xcbf29ce484222325, |h, x| {
        (h ^ x.to_bits()).wrapping_mul(0x100000001b3)
    })
}

/// An exact-bit fingerprint matrix for paired builds, including NaN payloads,
/// signed zeros, non-finite windows, origins and terminal recurrence states.
#[test]
#[ignore]
fn snapshot_kernel_bits() {
    for fixture in 0..12 {
        let mut c = prices(137);
        match fixture {
            1 => c.fill(12345.67),
            2 => {
                for x in &mut c {
                    *x = 12345.67 + (*x - 100.0) * 1e-6;
                }
            }
            3 => {
                for (i, x) in c.iter_mut().enumerate() {
                    *x = if i % 2 == 0 { -0.0 } else { 0.0 };
                }
            }
            4 => {
                c[0] = f64::NAN;
                c[7] = f64::from_bits(0x7ff8000000000028);
                c[81] = f64::NAN;
            }
            5 => {
                c[7] = f64::INFINITY;
                c[81] = f64::NEG_INFINITY;
            }
            6 => {
                c[7] = 1e300;
                c[81] = -1e300;
            }
            7 => {
                for (i, x) in c.iter_mut().enumerate() {
                    *x = (i as f64 - 68.0) * 1e-310;
                }
            }
            8 => {
                c.fill(f64::NAN);
            }
            9 => {
                c[0..135].fill(f64::NAN);
            }
            10 => {
                for (i, x) in c.iter_mut().enumerate() {
                    *x = (i as f64 * 0.33).sin() * 2.0f64.powi((i as i32 * 53 % 1800) - 900);
                }
            }
            11 => {
                c.fill(1e308);
                c[1] = -1e308;
            }
            _ => {}
        }
        let h: Vec<_> = c.iter().map(|x| x + 1.0).collect();
        let l: Vec<_> = c.iter().map(|x| x - 1.0).collect();
        let moment_prices = Column::f64(c.clone());
        for p in [1, 2, 3, 4, 20, 200, usize::MAX] {
            for min in [0, 1, 3, 20] {
                if min > p {
                    assert!(matches!(window::skew(&moment_prices, p, min, options(), &mut ar7_tracked_budget()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    assert!(matches!(window::kurt(&moment_prices, p, min, options(), &mut ar7_tracked_budget()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    assert!(matches!(window::var(&moment_prices, p, min, 1, options(), &mut ar7_tracked_budget()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    continue;
                }
                for (name, kernel) in [
                    ("skew", window::skew as fn(&Column, usize, usize, ReductionOptions, &mut MemoryBudget) -> volas_core::Result<Column>),
                    ("kurt", window::kurt),
                ] {
                    println!(
                        "BITS,{fixture},{p},{min},{name},{:016x}",
                        checksum(&kernel(&moment_prices, p, min, options(), &mut ar7_tracked_budget()).unwrap().to_f64_vec().unwrap())
                    );
                }
                println!(
                    "BITS,{fixture},{p},{min},var,{:016x}",
                    checksum(&window::var(&moment_prices, p, min, 1, options(), &mut ar7_tracked_budget()).unwrap().to_f64_vec().unwrap())
                );
            }
        }
        let cc = col(&c);
        let hc = col(&h);
        let lc = col(&l);
        let opt = prop_options();
        for p in [1, 2, 3, 20, 200] {
            for origin in [0, 3, 511] {
                for (name, kernel) in [
                    ("wma", prod::wma as fn(&Column, usize, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>),
                    ("boll", crate::kernels::sma),
                    ("bbw", prod::bbw),
                    ("linearreg", prod::linearreg),
                    ("slope", prod::linearreg_slope),
                    ("intercept", prod::linearreg_intercept),
                    ("angle", prod::linearreg_angle),
                    ("tsf", prod::tsf),
                ] {
                    println!(
                        "BITS,{fixture},{p},{origin},{name},{:016x}",
                        checksum(&values(kernel(&cc, p, origin, opt, &mut budget()).unwrap()))
                    );
                }
                for (name, kernel) in [
                    (
                        "upper",
                        prod::boll_upper as fn(&Column, usize, f64, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>,
                    ),
                    ("lower", prod::boll_lower),
                    ("hv", prod::hv),
                ] {
                    println!(
                        "BITS,{fixture},{p},{origin},{name},{:016x}",
                        checksum(&values(kernel(&cc, p, 2.0, origin, opt, &mut budget()).unwrap()))
                    );
                }
            }
        }
        for p in [1, 2, 20, 200] {
            for (name, out) in [
                ("bbi", values(prod::bbi(&cc, p, 3, 5, 20, 0, opt, &mut budget()).unwrap())),
                ("kdj_k", values(prod::kdj_k(&hc, &lc, &cc, p, 3, 50.0, opt, &mut budget()).unwrap())),
                ("kdj_d", values(prod::kdj_d(&hc, &lc, &cc, p, 3, 3, 50.0, opt, &mut budget()).unwrap())),
                ("kdj_j", values(prod::kdj_j(&hc, &lc, &cc, p, 3, 3, 50.0, opt, &mut budget()).unwrap())),
                ("donchian", values(prod::donchian(&hc, &lc, p, opt, &mut budget()).unwrap())),
                ("midpoint", values(prod::midpoint(&cc, p, 0, opt, &mut budget()).unwrap())),
                ("midprice", values(prod::midprice(&hc, &lc, p, 0, opt, &mut budget()).unwrap())),
                ("psy", values(prod::psy(&cc, p, 0, opt, &mut budget()).unwrap())),
                ("mass_index", values(prod::mass_index(&hc, &lc, p, 0, opt, &mut budget()).unwrap())),
                ("chop", values(prod::chop(&hc, &lc, &cc, p, 0, opt, &mut budget()).unwrap())),
                ("vr", values(prod::vr(&cc, &hc, p, 0, opt, &mut budget()).unwrap())),
                ("wvad", values(prod::wvad(&lc, &hc, &lc, &cc, &hc, p, 0, opt, &mut budget()).unwrap())),
            ] {
                println!("BITS,{fixture},{p},0,{name},{:016x}", checksum(&out));
            }
        }
        for fast in [3, 12, 26] {
            println!(
                "BITS,{fixture},{fast},0,macd,{:016x}",
                checksum(&values(prod::macd(&cc, fast, 12, opt, &mut budget()).unwrap()))
            );
            println!(
                "BITS,{fixture},{fast},0,signal,{:016x}",
                checksum(&values(prod::macd_signal(&cc, fast, 12, 9, opt, &mut budget()).unwrap()))
            );
            println!(
                "BITS,{fixture},{fast},0,histogram,{:016x}",
                checksum(&values(prod::macd_histogram(&cc, fast, 12, 9, opt, &mut budget()).unwrap()))
            );
        }
    }
}
