use volas_core::{DType, DataFrame, MemoryBudget};
use volas_io::{read_csv_table_from_reader, ReadCsvOptions};

fn read(input: &str) -> DataFrame {
    read_csv_table_from_reader(
        input.as_bytes(), &ReadCsvOptions::default(), MemoryBudget::with_cap(Some(1024 * 1024)),
    ).unwrap().into_frame(&[], None).unwrap()
}

#[test]
fn float_inference_has_one_parser_entry() {
    let frame = read("text,number\n-,1e3\nword,-0\nother,+0.0\n");
    let text = frame.column("text").unwrap();
    assert_eq!(text.dtype(), DType::Utf8);
    assert_eq!(text.str_at(0), Some("-"));
    let numbers = frame.column("number").unwrap().as_f64().unwrap();
    assert_eq!(numbers, &[1000.0, 0.0, 0.0]);
    assert_eq!(numbers[1].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(numbers[2].to_bits(), 0.0_f64.to_bits());

    let source = include_str!("../src/lib.rs");
    assert!(!source.lines().any(|line| line.trim_start().starts_with("fn float_token(")));
}

#[test]
fn winning_numeric_cells_are_not_reparsed() {
    // The parser's unit test counts accesses by candidate and phase. The public
    // reader must preserve the already-classified values through typing.
    let frame = read("integer,promoted\nNA,-000\n-9223372036854775808,NA\n7,1e3\n-0,18446744073709551616\n");
    let ints = frame.column("integer").unwrap();
    assert!(!ints.is_valid(0));
    assert_eq!(&ints.as_i64().unwrap()[1..], &[i64::MIN, 7, 0]);
    let floats = frame.column("promoted").unwrap().as_f64().unwrap();
    assert_eq!(floats[0].to_bits(), (-0.0_f64).to_bits());
    assert!(floats[1].is_nan());
    assert_eq!(&floats[2..], &[1000.0, 18_446_744_073_709_551_616.0]);
}
