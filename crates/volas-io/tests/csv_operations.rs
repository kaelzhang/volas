mod support;

use std::io::{self, Read, Write};

use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::{datetime::EpochUnit, IndexKind, Tz, VolasError};
use volas_io::{
    read_csv_reader_in, write_csv_in, CsvIndexOptions, CsvIndexSelector, CsvReadSelection,
    DateParse, ReadCsvOptions, WriteCsvOptions,
};

struct Chunks<'a> {
    bytes: &'a [u8],
    length: usize,
}

impl Read for Chunks<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let size = buffer.len().min(self.length);
        self.bytes.read(&mut buffer[..size])
    }
}

fn plain() -> CsvReadSelection<'static> {
    CsvReadSelection {
        dates: &[],
        index: None,
    }
}

#[test]
fn chunked_read_resolves_negative_index_and_prefers_its_explicit_parser() {
    let csv = b"\xef\xbb\xbfvalue,note,epoch\r\nNaN,\"one,\"\"two\"\"\",9007199254740993\r\nNA,ok,9007199254740994.0\r\n";
    let dates = [("epoch".into(), DateParse::Text(Tz::Utc))];
    for length in [1, 2, csv.len()] {
        let selection = CsvReadSelection {
            dates: &dates,
            index: Some(CsvIndexOptions {
                selector: CsvIndexSelector::Position(-1),
                tz: Tz::Utc,
                parse: Some(DateParse::Epoch(EpochUnit::Nanoseconds)),
            }),
        };
        let mut budget = ar7_tracked_budget();
        let frame = read_csv_reader_in(
            Chunks { bytes: csv, length },
            &ReadCsvOptions::default(),
            selection,
            &mut budget,
        )
        .unwrap();
        assert_eq!(frame.names(), ["value", "note"]);
        assert_eq!(frame.index().name(), Some("epoch"));
        let IndexKind::Datetime(labels, tz) = frame.index().kind() else {
            panic!("expected datetime index")
        };
        assert_eq!(labels.as_slice(), &[9_007_199_254_740_993, 9_007_199_254_740_994]);
        assert_eq!(*tz, Tz::Utc);
        let value = frame.column("value").unwrap();
        assert!(value.is_valid(0) && value.as_f64().unwrap()[0].is_nan());
        assert!(!value.is_valid(1));
        assert_eq!(frame.column("note").unwrap().str_at(0), Some("one,\"two\""));
        let live = budget.report().reserved_bytes;
        assert!(live > 0);
        drop(frame);
        assert_ar7_reclaimed(&budget, live);
    }
}

#[test]
fn out_of_range_positions_and_malformed_records_leave_the_budget_intact() {
    let mut budget = ar7_tracked_budget();
    let options = ReadCsvOptions::default();
    for position in [2, -3, isize::MIN, isize::MAX] {
        let selection = CsvReadSelection {
            dates: &[],
            index: Some(CsvIndexOptions {
                selector: CsvIndexSelector::Position(position),
                tz: Tz::Naive,
                parse: None,
            }),
        };
        let result = read_csv_reader_in(&b"a,b\n1,2\n"[..], &options, selection, &mut budget);
        assert!(matches!(
            result,
            Err(volas_io::IoError::Core(VolasError::Index(message))) if message.contains(&position.to_string())
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }
    let result = read_csv_reader_in(
        Chunks {
            bytes: b"a,b\r\n1,\"unfinished",
            length: 1,
        },
        &options,
        plain(),
        &mut budget,
    );
    assert!(matches!(
        result,
        Err(volas_io::IoError::Core(VolasError::Value(message))) if message.contains("record 2") && message.contains("unterminated")
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
}

struct FailedRead(&'static [u8]);

impl Read for FailedRead {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.0.is_empty() {
            return Err(io::Error::other("reader stopped"));
        }
        self.0.read(buffer)
    }
}

#[derive(Default)]
struct FailedWrite(Vec<u8>);

impl Write for FailedWrite {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0.len() >= 3 {
            return Err(io::Error::other("writer stopped"));
        }
        self.0.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn io_errors_preserve_the_frame_and_its_budget() {
    let mut budget = ar7_tracked_budget();
    let read = ReadCsvOptions::default();
    let input = &b"value,label\n3,a\n4,b\n"[..];
    let frame = read_csv_reader_in(input, &read, plain(), &mut budget).unwrap();
    let before = budget.report().reserved_bytes;
    assert!(before > 0);
    let error = read_csv_reader_in(FailedRead(input), &read, plain(), &mut budget).unwrap_err();
    assert!(matches!(&error, volas_io::IoError::Io { .. }));
    assert!(error.to_string().contains("reader stopped"));
    assert_eq!(budget.report().reserved_bytes, before);

    let mut writer = FailedWrite::default();
    let options = WriteCsvOptions {
        index: false,
        ..Default::default()
    };
    let error = write_csv_in(&frame, &mut writer, &options, &mut budget).unwrap_err();
    assert!(matches!(&error, volas_io::IoError::Io { .. }));
    assert!(error.to_string().contains("writer stopped"));
    assert!(!writer.0.is_empty());
    assert_eq!(budget.report().reserved_bytes, before);
    let mut output = Vec::new();
    write_csv_in(&frame, &mut output, &options, &mut budget).unwrap();
    assert_eq!(output, input);
    assert_eq!(budget.report().reserved_bytes, before);
    drop(frame);
    assert_ar7_reclaimed(&budget, before);
}

#[test]
fn cap_refusal_allows_retry_on_the_same_ledger() {
    let mut budget = ar7_capped_budget_with_quantum(32 * 1024, 64);
    let options = ReadCsvOptions::default();
    let mut input = b"value\n\"".to_vec();
    input.extend(std::iter::repeat_n(b'a', 64 * 1024));
    input.extend_from_slice(b"\"\n");
    let error = read_csv_reader_in(input.as_slice(), &options, plain(), &mut budget).unwrap_err();
    assert!(matches!(
        error,
        volas_io::IoError::Core(VolasError::Memory(_))
    ));
    assert_ar7_cap_bounded(&budget);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);

    let frame = read_csv_reader_in(&b"value\n7\n"[..], &options, plain(), &mut budget).unwrap();
    assert_eq!(frame.column("value").unwrap().as_i64().unwrap(), &[7]);
    let live = budget.report().reserved_bytes;
    assert!(live > 0);
    drop(frame);
    assert_ar7_reclaimed(&budget, live);
}
