use std::io::Cursor;
use std::path::Path;

use volas_core::{Column, DataFrame, Index, MemoryBudget, Tz, Validity, VolasError};
use volas_io::{
    frame_to_csv_string, read_csv, read_csv_table_from_reader, write_csv, write_csv_path,
    DateParse, EpochUnit, FloatFormat, ReadCsvOptions, WriteCsvOptions,
};

#[test]
fn write_csv_streams_to_disk_and_roundtrips_with_read_csv() {
    let valid_f = Validity::from_valid_iter(3, [true, false, true]).unwrap();
    let df = DataFrame::new(
        vec!["id".into(), "price".into(), "note".into()],
        vec![
            Column::i64(vec![10, 20, 30]),
            Column::f64_with(vec![1.5, 0.0, 3.0], valid_f).unwrap(),
            Column::str(vec!["plain".into(), "a,b".into(), "say \"hi\"".into()]),
        ],
        Some(
            Index::from_column(&Column::i64(vec![100, 200, 300]))
                .unwrap()
                .with_name(Some("row".into())),
        ),
    )
    .unwrap();

    let path = std::env::temp_dir().join(format!(
        "volas_io_stream_roundtrip_{}.csv",
        std::process::id()
    ));
    let opts = WriteCsvOptions::default();
    write_csv_path(&df, &path, &opts).unwrap();

    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        text,
        "row,id,price,note\n100,10,1.5,plain\n200,20,,\"a,b\"\n300,30,3.0,\"say \"\"hi\"\"\"\n"
    );

    let back = read_csv(&path, &ReadCsvOptions::default()).unwrap();
    assert_eq!(back.height(), 3);
    assert_eq!(back.column("id").unwrap().as_i64().unwrap(), &[10, 20, 30]);
    assert!(!back.column("price").unwrap().is_valid(1));
    assert_eq!(back.column("note").unwrap().str_at(1), Some("a,b"));
    assert_eq!(back.column("note").unwrap().str_at(2), Some("say \"hi\""));
    std::fs::remove_file(&path).ok();
}

#[test]
fn write_csv_handles_formatting_options_and_single_empty_field() {
    let df = DataFrame::new(
        vec!["val".into()],
        vec![Column::str(vec!["".into(), "x".into()])],
        None,
    )
    .unwrap();

    let mut buf = Vec::new();
    let opts = WriteCsvOptions {
        sep: b',',
        na_rep: "",
        float_format: None,
        header: true,
        index: false,
        columns: None,
    };
    write_csv(&df, &mut buf, &opts).unwrap();
    assert_eq!(String::from_utf8(buf).unwrap(), "val\n\"\"\nx\n");

    let nums = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.23456, f64::NAN])],
        None,
    )
    .unwrap();
    let mut budget = MemoryBudget::host_default();
    let s = frame_to_csv_string(
        &nums,
        &WriteCsvOptions {
            sep: b';',
            na_rep: "MISSING",
            float_format: Some(FloatFormat::new(Some(2), 'f').unwrap()),
            header: true,
            index: false,
            columns: None,
        },
        &mut budget,
    )
    .unwrap();
    assert_eq!(s, "x\n1.23\nNaN\n");

    // Empty frame with index=false and 0 columns is rejected.
    let empty = DataFrame::new(vec![], vec![], None).unwrap();
    let err = frame_to_csv_string(
        &empty,
        &WriteCsvOptions { index: false, ..WriteCsvOptions::default() },
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "{err:?}");

    // Tight budget rejects frame_to_csv_string with VolasError::Memory.
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let mem_err = frame_to_csv_string(&nums, &WriteCsvOptions::default(), &mut tiny).unwrap_err();
    assert!(matches!(mem_err, VolasError::Memory(_)), "{mem_err:?}");
}

#[test]
fn missing_index_column_fails_fast_before_typing_columns() {
    // Column "t" contains an invalid date token; asking for a non-existent index column
    // must fail immediately with ColumnNotFound rather than failing while parsing "t".
    let csv = b"t,v\nnot-a-date,1\n";
    let table = read_csv_table_from_reader(
        Cursor::new(&csv[..]),
        &ReadCsvOptions::default(),
        MemoryBudget::host_default(),
    )
    .unwrap();
    let dates = [("t".to_string(), DateParse::Text(Tz::Utc))];
    let err = table.into_frame(&dates, Some(("no_such_index", Tz::Utc))).unwrap_err();
    assert!(
        matches!(err, VolasError::ColumnNotFound(ref name) if name == "no_such_index"),
        "expected fast ColumnNotFound for missing index, got {err:?}",
    );
}

#[test]
fn date_parse_text_reads_nat_as_na_even_without_default_na() {
    for keep_default_na in [true, false] {
        let csv = b"t\n2024-01-01\nNaT\nnAt\n";
        let opts = ReadCsvOptions { keep_default_na, ..ReadCsvOptions::default() };
        let table = read_csv_table_from_reader(
            Cursor::new(&csv[..]),
            &opts,
            MemoryBudget::host_default(),
        )
        .unwrap();
        let dates = [("t".to_string(), DateParse::Text(Tz::Utc))];
        let frame = table.into_frame(&dates, None).unwrap();
        let col = &frame.columns()[0];
        assert_eq!(col.len(), 3);
        assert!(col.is_valid(0));
        assert!(!col.is_valid(1), "NaT must be NA (keep_default_na={keep_default_na})");
        assert!(!col.is_valid(2), "nAt must be NA (keep_default_na={keep_default_na})");
    }
}

#[test]
fn epoch_unit_parse_accepts_documented_units_and_rejects_others() {
    assert_eq!(EpochUnit::parse("s").unwrap(), EpochUnit::Seconds);
    assert_eq!(EpochUnit::parse("ms").unwrap(), EpochUnit::Milliseconds);
    assert_eq!(EpochUnit::parse("us").unwrap(), EpochUnit::Microseconds);
    assert_eq!(EpochUnit::parse("ns").unwrap(), EpochUnit::Nanoseconds);
    assert_eq!(EpochUnit::Seconds.as_str(), "s");
    assert_eq!(EpochUnit::Milliseconds.as_str(), "ms");
    assert_eq!(EpochUnit::Microseconds.as_str(), "us");
    assert_eq!(EpochUnit::Nanoseconds.as_str(), "ns");

    for bad in ["", "S", "sec", "ms ", "D", "μs", "bogus"] {
        let err = EpochUnit::parse(bad).unwrap_err();
        assert!(
            matches!(err, VolasError::Value(ref msg) if msg.contains("unknown epoch unit")),
            "expected unknown epoch unit error for {bad:?}, got {err:?}"
        );
    }

    assert!(FloatFormat::parse("%.2f").is_ok());
    assert!(FloatFormat::parse("%e").is_ok());
    assert!(FloatFormat::parse("%.3g").is_ok());
    assert!(FloatFormat::parse("%.2d").is_err());
    assert!(FloatFormat::parse("2f").is_err());
    assert!(FloatFormat::new(Some(volas_io::MAX_FLOAT_PRECISION + 1), 'f').is_err());
    assert!(FloatFormat::new(Some(2), 'x').is_err());
}

#[test]
fn csv_epoch_date_parse_roundtrips_all_epoch_units() {
    let csv = concat!(
        "sec,ms,us,ns\n",
        "1704067200.5,1704067200500,1704067200500000,1704067200500000000\n",
        "-2.25,-2250,-2250000,-2250000000\n",
        ",NA,,\n",
    );
    let table = read_csv_table_from_reader(
        Cursor::new(csv.as_bytes()),
        &ReadCsvOptions::default(),
        MemoryBudget::host_default(),
    )
    .unwrap();
    let dates = [
        ("sec".to_string(), DateParse::Epoch(EpochUnit::parse("s").unwrap())),
        ("ms".to_string(), DateParse::Epoch(EpochUnit::parse("ms").unwrap())),
        ("us".to_string(), DateParse::Epoch(EpochUnit::parse("us").unwrap())),
        ("ns".to_string(), DateParse::Epoch(EpochUnit::parse("ns").unwrap())),
    ];
    let frame = table.into_frame(&dates, None).unwrap();
    for name in ["sec", "ms", "us", "ns"] {
        let col = frame.column(name).unwrap();
        assert_eq!(col.len(), 3, "{name}");
        assert!(col.is_valid(0) && col.is_valid(1) && !col.is_valid(2), "{name}");
        assert_eq!(col.as_datetime().unwrap()[0], 1_704_067_200_500_000_000, "{name}");
        assert_eq!(col.as_datetime().unwrap()[1], -2_250_000_000, "{name}");
    }
}

#[test]
fn read_rs_routes_epoch_unit_validation_through_typed_epoch_unit() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/read.rs");
    let source = std::fs::read_to_string(&path).unwrap();
    let prod = source.split("\n#[cfg(test)]").next().unwrap_or(&source);
    assert!(
        !prod.contains("validate_epoch_unit"),
        "volas-io/src/read.rs must not call validate_epoch_unit; DateParse::Epoch(EpochUnit) validates once via EpochUnit::parse"
    );
}
