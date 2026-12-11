//! Exact-bit fingerprint matrix for raw compute kernels.
use crate::{raw::indicators as ind, window};
use volas_core::{Column, MemoryBudget, NanPolicy, ReductionOptions, VolasError};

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
                    assert!(matches!(window::skew(&moment_prices, p, min, options(), &mut MemoryBudget::host_default()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    assert!(matches!(window::kurt(&moment_prices, p, min, options(), &mut MemoryBudget::host_default()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    assert!(matches!(window::var(&moment_prices, p, min, 1, options(), &mut MemoryBudget::host_default()), Err(VolasError::Value(message)) if message == window::WindowError::MinPeriods.to_string()));
                    continue;
                }
                for (name, kernel) in [
                    ("skew", window::skew as fn(&Column, usize, usize, ReductionOptions, &mut MemoryBudget) -> volas_core::Result<Column>),
                    ("kurt", window::kurt),
                ] {
                    println!(
                        "BITS,{fixture},{p},{min},{name},{:016x}",
                        checksum(&kernel(&moment_prices, p, min, options(), &mut MemoryBudget::host_default()).unwrap().to_f64_vec().unwrap())
                    );
                }
                println!(
                    "BITS,{fixture},{p},{min},var,{:016x}",
                    checksum(&window::var(&moment_prices, p, min, 1, options(), &mut MemoryBudget::host_default()).unwrap().to_f64_vec().unwrap())
                );
            }
        }
        for p in [0, 1, 2, 3, 20, 200] {
            for origin in [0, 3, 511] {
                for (name, kernel) in [
                    ("wma", ind::wma as fn(&[f64], usize, usize) -> Vec<f64>),
                    ("boll", ind::boll),
                    ("bbw", ind::bbw),
                    ("linearreg", ind::linearreg),
                    ("slope", ind::linearreg_slope),
                    ("intercept", ind::linearreg_intercept),
                    ("angle", ind::linearreg_angle),
                    ("tsf", ind::tsf),
                ] {
                    println!(
                        "BITS,{fixture},{p},{origin},{name},{:016x}",
                        checksum(&kernel(&c, p, origin))
                    );
                }
                for (name, kernel) in [
                    (
                        "upper",
                        ind::boll_upper as fn(&[f64], usize, f64, usize) -> Vec<f64>,
                    ),
                    ("lower", ind::boll_lower),
                    ("hv", ind::hv),
                ] {
                    println!(
                        "BITS,{fixture},{p},{origin},{name},{:016x}",
                        checksum(&kernel(&c, p, 2.0, origin))
                    );
                }
            }
        }
        for p in [1, 2, 20, 200] {
            for (name, out) in [
                ("bbi", ind::bbi(&c, p, 3, 5, 20, 0)),
                ("kdj_k", ind::kdj_k(&h, &l, &c, p, 3, 50.0)),
                ("kdj_d", ind::kdj_d(&h, &l, &c, p, 3, 3, 50.0)),
                ("kdj_j", ind::kdj_j(&h, &l, &c, p, 3, 3, 50.0)),
                ("donchian", super::col_to_f64(crate::indicators::donchian(&Column::f64(h.clone()), &Column::f64(l.clone()), p, volas_core::IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap())),
                ("midpoint", super::col_to_f64(crate::indicators::midpoint(&Column::f64(c.clone()), p, 0, volas_core::IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap())),
                ("midprice", super::col_to_f64(crate::indicators::midprice(&Column::f64(h.clone()), &Column::f64(l.clone()), p, 0, volas_core::IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap())),
                ("psy", ind::psy(&c, p, 0)),
                ("mass_index", ind::mass_index(&h, &l, p, 0)),
                ("chop", super::chop_f64(&h, &l, &c, p, 0)),
                ("vr", ind::vr(&c, &h, p, 0)),
                ("wvad", ind::wvad(&l, &h, &l, &c, &h, p, 0)),
            ] {
                println!("BITS,{fixture},{p},0,{name},{:016x}", checksum(&out));
            }
        }
        for fast in [3, 12, 26] {
            println!(
                "BITS,{fixture},{fast},0,macd,{:016x}",
                checksum(&ind::macd(&c, fast, 12))
            );
            println!(
                "BITS,{fixture},{fast},0,signal,{:016x}",
                checksum(&ind::macd_signal(&c, fast, 12, 9))
            );
            println!(
                "BITS,{fixture},{fast},0,histogram,{:016x}",
                checksum(&ind::macd_histogram(&c, fast, 12, 9))
            );
        }
    }
}
