#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use std::io::Cursor;

use volas_core::{datetime::EpochUnit, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, Validity, VolasError};
use volas_io::{
    frame_to_csv_string, read_csv, read_csv_table_from_reader, write_csv, write_csv_path,
    DateParse, FloatFormat, ReadCsvOptions, WriteCsvOptions,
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
    assert!(matches!(back.index().kind(), IndexKind::Range { start: 0, len: 3 }));
    assert_eq!(back.index().name(), None);
    assert_eq!(back.names(), &["row", "id", "price", "note"]);
    assert_eq!(back.column("row").unwrap().as_i64().unwrap(), &[100, 200, 300]);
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
fn quoted_and_unquoted_empty_cells_stay_missing_with_custom_markers() {
    let input = b"label,value\nfirst,\nsecond,\"\"\nthird,NA\nfourth,MISSING\nfifth,\" MISSING \"\n";
    for (keep_default_na, expected) in [
        (true, [None, None, None, None, Some(" MISSING ")]),
        (false, [None, None, Some("NA"), None, Some(" MISSING ")]),
    ] {
        let options = ReadCsvOptions {
            keep_default_na,
            na_values: vec!["MISSING".into()],
            ..Default::default()
        };
        let frame = read_csv_table_from_reader(&input[..], &options, MemoryBudget::host_default())
            .unwrap()
            .into_frame(&[], Some(("label", Tz::Naive)))
            .unwrap();
        let IndexKind::Str(labels) = frame.index().kind() else { panic!("expected string index") };
        assert_eq!(labels.to_vec(), ["first", "second", "third", "fourth", "fifth"]);
        assert_eq!(frame.index().name(), Some("label"));
        let values = frame.column("value").unwrap();
        assert_eq!(values.len(), expected.len());
        for (row, expected) in expected.into_iter().enumerate() {
            assert_eq!(values.is_valid(row), expected.is_some());
            assert_eq!(values.str_at(row), Some(expected.unwrap_or("")));
        }
    }
}

#[test]
fn csv_string_index_rejects_missing_labels_and_keeps_disabled_markers() {
    for (input, keep_default_na, expected) in [
        (&b"label,x\n,4\nok,7\n"[..], false, None),
        (&b"label,x\n\"\",4\nok,7\n"[..], false, None),
        (&b"label,x\nMISSING,4\nok,7\n"[..], false, None),
        (&b"label,x\nNA,4\nok,7\n"[..], true, None),
        (&b"label,x\nNA,4\nok,7\n"[..], false, Some("NA")),
    ] {
        let options = ReadCsvOptions {
            keep_default_na,
            na_values: vec!["MISSING".into()],
            ..Default::default()
        };
        let result = read_csv_table_from_reader(input, &options, MemoryBudget::host_default())
            .unwrap()
            .into_frame(&[], Some(("label", Tz::Naive)));
        if let Some(first) = expected {
            let frame = result.unwrap();
            let IndexKind::Str(labels) = frame.index().kind() else { panic!("expected string index") };
            assert_eq!(labels.to_vec(), [first, "ok"]);
            assert_eq!(frame.column("x").unwrap().as_i64().unwrap(), &[4, 7]);
        } else {
            assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("missing")));
        }
    }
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
fn csv_resolved_index_uses_the_supplied_parser_and_keeps_the_header_name() {
    let csv = b"qty,elapsed,flag\n2,1.250,NA\n3,2.500,ok\n";
    let table = read_csv_table_from_reader(
        Cursor::new(csv), &ReadCsvOptions::default(), MemoryBudget::host_default(),
    ).unwrap();
    let frame = table.into_frame_with_index(
        &[("elapsed".into(), DateParse::Text(Tz::Naive))],
        Some((volas_io::CsvIndex::Position(1), Tz::Utc)),
        Some(&DateParse::Epoch(EpochUnit::parse("s").unwrap())),
    ).unwrap();
    assert_eq!(frame.names(), ["qty", "flag"]);
    assert_eq!(frame.index().name(), Some("elapsed"));
    let IndexKind::Datetime(labels, zone) = frame.index().kind() else { panic!("expected datetime labels") };
    assert_eq!(labels.as_slice(), &[1_250_000_000, 2_500_000_000]);
    assert_eq!(*zone, Tz::Utc);
    assert_eq!(frame.columns()[0].as_i64().unwrap(), &[2, 3]);
    assert!(!frame.columns()[1].is_valid(0));
    assert_eq!(frame.columns()[1].str_at(1), Some("ok"));
}

#[test]
fn csv_epoch_columns_decode_all_four_units_exactly() {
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
fn leading_bom_codepoint_roundtrips_in_the_first_wire_field() {
    fn export(frame: &DataFrame, header: bool, index: bool, expected: &str) -> Vec<u8> {
        let opts = WriteCsvOptions { header, index, ..Default::default() };
        let mut stream = Vec::new();
        write_csv(frame, &mut stream, &opts).unwrap();
        assert_eq!(stream.as_slice(), expected.as_bytes());
        let text = frame_to_csv_string(frame, &opts, &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(text, expected);
        stream
    }

    fn decode(bytes: &[u8], has_header: bool, index: Option<&str>) -> DataFrame {
        let opts = ReadCsvOptions { has_header, ..Default::default() };
        read_csv_table_from_reader(bytes, &opts, MemoryBudget::host_default())
            .unwrap()
            .into_frame(&[], index.map(|name| (name, Tz::Naive)))
            .unwrap()
    }

    let frame = DataFrame::new(
        vec!["\u{feff}code".into(), "other".into()],
        vec![Column::i64(vec![4]), Column::i64(vec![7])],
        None,
    ).unwrap();
    let bytes = export(&frame, true, false, "\"\u{feff}code\",other\n4,7\n");
    let back = decode(&bytes, true, None);
    assert_eq!(back.names(), &["\u{feff}code", "other"]);
    assert_eq!(back.height(), 1);
    assert_eq!(back.columns()[0].as_i64().unwrap(), &[4]);
    assert_eq!(back.columns()[1].as_i64().unwrap(), &[7]);

    for (first, wire) in [
        ("\u{feff}", "\"\u{feff}\"\n\u{feff}y\n"),
        ("\u{feff}z", "\"\u{feff}z\"\n\u{feff}y\n"),
    ] {
        let frame = DataFrame::new(
            vec!["x".into()],
            vec![Column::str(vec![first.into(), "\u{feff}y".into()])],
            None,
        ).unwrap();
        let bytes = export(&frame, false, false, wire);
        let back = decode(&bytes, false, None);
        assert_eq!(back.names(), &["0"]);
        assert_eq!(back.height(), 2);
        assert_eq!(back.columns()[0].str_at(0), Some(first));
        assert_eq!(back.columns()[0].str_at(1), Some("\u{feff}y"));
    }

    let labels = Column::str(vec!["\u{feff}row".into(), "next".into()]);
    let index = Index::from_column(&labels).unwrap().with_name(Some("\u{feff}key".into()));
    let frame = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![4, 7])], Some(index)).unwrap();
    for (header, name, wire) in [
        (true, "\u{feff}key", "\"\u{feff}key\",x\n\u{feff}row,4\nnext,7\n"),
        (false, "0", "\"\u{feff}row\",4\nnext,7\n"),
    ] {
        let bytes = export(&frame, header, true, wire);
        let with_bom = [b"\xef\xbb\xbf".as_slice(), bytes.as_slice()].concat();
        for input in [&bytes, &with_bom] {
            let back = decode(input, header, Some(name));
            assert_eq!(back.height(), 2);
            assert_eq!(back.index().name(), Some(name));
            let IndexKind::Str(labels) = back.index().kind() else { panic!("expected string index") };
            assert_eq!(labels.get(0), "\u{feff}row");
            assert_eq!(labels.get(1), "next");
            assert_eq!(back.names(), &[if header { "x" } else { "1" }]);
            assert_eq!(back.columns()[0].as_i64().unwrap(), &[4, 7]);
        }
    }
}

fn uses_typed_epoch_decoder(source: &str) -> bool {
    use prod_source::Token::{Ident as I, Punct as P};
    let production = prod_source::prod_source(source);
    let tokens: Vec<_> = prod_source::tokenize_rust(&production)
        .into_iter()
        .map(|(_, token)| token)
        .collect();
    let epoch = [I("DateParse"), P(b':'), P(b':'), I("Epoch"), P(b'(')];
    let reparse = [I("EpochUnit"), P(b':'), P(b':'), I("parse")];
    if tokens.windows(reparse.len()).any(|window| window == reparse)
        || tokens.contains(&I("validate_epoch_unit"))
    {
        return false;
    }
    let mut arms = tokens.iter().enumerate().filter_map(|(start, _)| {
        let tail = tokens[start..].strip_prefix(&epoch)?;
        match tail {
            [I(unit), P(b')'), P(b'='), P(b'>'), body @ ..] => Some((*unit, body)),
            _ => None,
        }
    });
    let uses_core = |(unit, body): (&str, &[prod_source::Token<'_>])| {
        let block = body.strip_prefix(&[P(b'{')]);
        let call = [I("datetime"), P(b':'), P(b':'), I("epoch_text_to_ns"), P(b'(')];
        let Some([I(_), P(b','), P(b'*'), I(argument), end @ ..]) =
            block.unwrap_or(body).strip_prefix(&call)
        else {
            return false;
        };
        let end = end.strip_prefix(&[P(b',')]).unwrap_or(end);
        let Some(end) = end.strip_prefix(&[P(b')')]) else {
            return false;
        };
        let end = end.strip_prefix(&[P(b'?')]).unwrap_or(end);
        *argument == unit
            && matches!((block, end.first()), (_, Some(P(b'}'))) | (None, Some(P(b','))))
    };
    arms.next().is_some_and(uses_core) && arms.all(uses_core)
}

#[test]
fn the_csv_record_decoder_uses_the_core_typed_epoch_converter() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/read.rs");
    assert!(uses_typed_epoch_decoder(&std::fs::read_to_string(source).unwrap()));

    let direct = "DateParse::Epoch(unit) => datetime::epoch_text_to_ns(t, *unit)?,";
    assert!(uses_typed_epoch_decoder(direct));
    assert!(uses_typed_epoch_decoder(
        "DateParse::Epoch(scale) => { datetime::epoch_text_to_ns(\n token, *scale,\n)? }"
    ));
    for bypass in ["validate_epoch_unit(unit)?;", "EpochUnit :: parse(unit.as_str())?;"] {
        let in_loop = format!("for t in cells {{ {bypass} match parse {{ {direct} }} }}");
        assert!(!uses_typed_epoch_decoder(&in_loop));
    }
    assert!(!uses_typed_epoch_decoder(
        "DateParse::Epoch(unit) => local_epoch_decoder(t, *unit)?,"
    ));
    assert!(!uses_typed_epoch_decoder(
        "DateParse::Epoch(scale) => datetime::epoch_text_to_ns(token, *other)?,"
    ));
    assert!(!uses_typed_epoch_decoder(&format!(
        "{direct} DateParse::Epoch(scale) => local_epoch_decoder(token, *scale)?,"
    )));
}

#[test]
fn declared_epoch_columns_keep_zero_and_treat_nat_as_missing() {
    let opts = ReadCsvOptions { keep_default_na: false, ..ReadCsvOptions::default() };
    let data = b"date,value\n0,10\nnAt,20\n";
    let dates = [("date".to_owned(), DateParse::Epoch(EpochUnit::Nanoseconds))];
    let frame = read_csv_table_from_reader(&data[..], &opts, MemoryBudget::host_default())
        .unwrap().into_frame(&dates, None).unwrap();
    let column = frame.column("date").unwrap();
    assert_eq!(column.dtype(), volas_core::DType::Datetime);
    assert_eq!(column.as_datetime().unwrap(), &[0, 0]);
    assert!(column.is_valid(0));
    assert!(!column.is_valid(1));
    assert_eq!(frame.column("value").unwrap().as_i64().unwrap(), &[10, 20]);
}
