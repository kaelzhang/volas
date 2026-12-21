mod support;

use support::{ar7_capped_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed};
use volas_core::{DType, DataFrame};
use volas_io::{read_csv_reader_in, CsvReadSelection, ReadCsvOptions};

fn read(input: &str) -> DataFrame {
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
fn float_inference_preserves_exponents_and_signed_zero() {
    let frame = read("text,number\n-,1e3\nword,-0\nother,+0.0\n");
    let text = frame.column("text").unwrap();
    assert_eq!(text.dtype(), DType::Utf8);
    assert_eq!(text.str_at(0), Some("-"));
    let number = frame.column("number").unwrap();
    assert_eq!(number.dtype(), DType::F64);
    let numbers = number.as_f64().unwrap();
    assert_eq!(numbers, &[1000.0, 0.0, 0.0]);
    assert_eq!(numbers[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(numbers[2].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn numeric_inference_preserves_selected_values_after_promotion() {
    let mut budget = ar7_capped_budget(1024 * 1024);
    let frame = read_csv_reader_in(
        b"integer,promoted\nNA,-000\n-9223372036854775808,NA\n7,1e3\n-0,18446744073709551616\n"
            .as_slice(),
        &ReadCsvOptions::default(),
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    )
    .unwrap();
    assert_ar7_cap_bounded(&budget);
    let ints = frame.column("integer").unwrap();
    assert!(!ints.is_valid(0));
    assert_eq!(&ints.as_i64().unwrap()[1..], &[i64::MIN, 7, 0]);
    let promoted = frame.column("promoted").unwrap();
    let floats = promoted.as_f64().unwrap();
    assert_eq!(floats[0].to_bits(), (-0.0_f64).to_bits());
    assert!(!promoted.is_valid(1));
    assert_eq!(&floats[2..], &[1000.0, 18_446_744_073_709_551_616.0]);
    let live = budget.report().reserved_bytes;
    assert!(live > 0);
    drop(frame);
    assert_ar7_reclaimed(&budget, live);
}
