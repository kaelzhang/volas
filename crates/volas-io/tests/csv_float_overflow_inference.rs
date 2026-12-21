mod support;

use std::io::Write;

use support::{ar7_capped_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed};
use volas_core::{DType, DataFrame};
use volas_io::{read_csv, read_csv_reader_in, CsvReadSelection, ReadCsvOptions};

fn read_str(input: &str) -> DataFrame {
    let mut budget = ar7_capped_budget(1024 * 1024);
    let df = read_csv_reader_in(
        input.as_bytes(),
        &ReadCsvOptions::default(),
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    )
    .unwrap();
    assert_ar7_cap_bounded(&budget);
    df
}

#[test]
fn read_csv_overflowing_decimal_falls_back_to_utf8_while_explicit_infinity_infers_f64() {
    let path = std::env::temp_dir().join(format!(
        "volas_io_decimal_overflow_vs_inf_{}.csv",
        std::process::id()
    ));
    {
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(
            f,
            "pos_over,neg_over,mixed_over,explicit_inf,promoted_inf,finite_max"
        )
        .unwrap();
        writeln!(f, "1e400,-1e400,1.5,inf,1,1.7976931348623157e308").unwrap();
        writeln!(f, "2.5,-2.5,1e400,-inf,Infinity,-1.7976931348623157e308").unwrap();
        writeln!(f, "NA,NA,-1e400,Infinity,-Infinity,0.0").unwrap();
    }

    let df = read_csv(&path, &ReadCsvOptions::default()).unwrap();
    std::fs::remove_file(&path).ok();

    let pos_over = df.column("pos_over").unwrap();
    assert_eq!(pos_over.dtype(), DType::Utf8);
    assert_eq!(pos_over.str_at(0), Some("1e400"));
    assert_eq!(pos_over.str_at(1), Some("2.5"));
    assert!(!pos_over.is_valid(2));

    let neg_over = df.column("neg_over").unwrap();
    assert_eq!(neg_over.dtype(), DType::Utf8);
    assert_eq!(neg_over.str_at(0), Some("-1e400"));
    assert_eq!(neg_over.str_at(1), Some("-2.5"));
    assert!(!neg_over.is_valid(2));

    let mixed_over = df.column("mixed_over").unwrap();
    assert_eq!(mixed_over.dtype(), DType::Utf8);
    assert_eq!(mixed_over.str_at(0), Some("1.5"));
    assert_eq!(mixed_over.str_at(1), Some("1e400"));
    assert_eq!(mixed_over.str_at(2), Some("-1e400"));

    let explicit_inf = df.column("explicit_inf").unwrap();
    assert_eq!(explicit_inf.dtype(), DType::F64);
    let infs = explicit_inf.as_f64().unwrap();
    assert!(infs[0].is_infinite() && infs[0].is_sign_positive());
    assert!(infs[1].is_infinite() && infs[1].is_sign_negative());
    assert!(infs[2].is_infinite() && infs[2].is_sign_positive());

    let promoted_inf = df.column("promoted_inf").unwrap();
    assert_eq!(promoted_inf.dtype(), DType::F64);
    let prom = promoted_inf.as_f64().unwrap();
    assert_eq!(prom[0], 1.0);
    assert!(prom[1].is_infinite() && prom[1].is_sign_positive());
    assert!(prom[2].is_infinite() && prom[2].is_sign_negative());

    let finite_max = df.column("finite_max").unwrap();
    assert_eq!(finite_max.dtype(), DType::F64);
    let maxes = finite_max.as_f64().unwrap();
    assert_eq!(maxes[0], f64::MAX);
    assert_eq!(maxes[1], -f64::MAX);
    assert_eq!(maxes[2], 0.0);
}

#[test]
fn int_column_followed_by_overflowing_decimal_falls_back_to_utf8() {
    let mut budget = ar7_capped_budget(1024 * 1024);
    let df = read_csv_reader_in(
        b"a,b,c\n1, +inf ,1.8e308\n1e400, -INFINITY ,NA\n".as_slice(),
        &ReadCsvOptions::default(),
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    )
    .unwrap();
    assert_ar7_cap_bounded(&budget);

    let a = df.column("a").unwrap();
    assert_eq!(a.dtype(), DType::Utf8);
    assert_eq!(a.str_at(0), Some("1"));
    assert_eq!(a.str_at(1), Some("1e400"));

    let b = df.column("b").unwrap();
    assert_eq!(b.dtype(), DType::F64);
    let bv = b.as_f64().unwrap();
    assert!(bv[0].is_infinite() && bv[0].is_sign_positive());
    assert!(bv[1].is_infinite() && bv[1].is_sign_negative());

    let c = df.column("c").unwrap();
    assert_eq!(c.dtype(), DType::Utf8);
    assert_eq!(c.str_at(0), Some("1.8e308"));
    assert!(!c.is_valid(1));

    let live = budget.report().reserved_bytes;
    assert!(live > 0);
    drop(df);
    assert_ar7_reclaimed(&budget, live);

    // Ensure helper `read_str` stays exercised.
    let df2 = read_str("x\n1e400\n");
    assert_eq!(df2.column("x").unwrap().dtype(), DType::Utf8);
}
