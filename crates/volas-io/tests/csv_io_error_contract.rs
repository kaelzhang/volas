//! Boundary contract tests for `IoError` classification (OS I/O vs core data/budget
//! errors) and zero-leak memory-budget accounting in `volas-io`.

mod support;

use std::io::{self, Read, Write};
use std::path::Path;

use support::{capped_budget, tracked_budget};
use volas_core::{Column, DataFrame, VolasError};
use volas_io::{
    read_csv, read_csv_reader_in, write_csv_in, write_csv_path, CsvReadSelection, IoError,
    ReadCsvOptions, WriteCsvOptions,
};

struct FailingReader;
impl Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "synthetic read failure"))
    }
}

struct FailingWriter;
impl Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "synthetic write failure"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn io_error_distinguishes_os_io_from_data_and_option_errors() {
    // Missing file path -> IoError::Io with Some(path) and NotFound source.
    let missing = Path::new("/no/such/directory/volas_io_contract_missing.csv");
    let err = read_csv(missing, &ReadCsvOptions::default()).unwrap_err();
    match err {
        IoError::Io { path, source } => {
            assert_eq!(path.as_deref(), Some(missing));
            assert_eq!(source.kind(), io::ErrorKind::NotFound);
        }
        other => panic!("expected IoError::Io for missing file, got {other:?}"),
    }

    // Failing stream reader -> IoError::Io with path == None.
    let (handle, mut budget) = tracked_budget();
    let selection = CsvReadSelection {
        dates: &[],
        index: None,
    };
    let err = read_csv_reader_in(
        FailingReader,
        &ReadCsvOptions::default(),
        selection,
        &mut budget,
    )
    .unwrap_err();
    match err {
        IoError::Io { path, source } => {
            assert!(path.is_none());
            assert_eq!(source.kind(), io::ErrorKind::BrokenPipe);
        }
        other => panic!("expected IoError::Io for failing reader, got {other:?}"),
    }
    assert_eq!(handle.report().committed_bytes, 0);

    // Invalid delimiter -> IoError::Core(VolasError::Value(_)).
    let bad_opts = ReadCsvOptions {
        delimiter: b'"',
        ..Default::default()
    };
    let err = read_csv_reader_in(
        &b"a,b\n1,2\n"[..],
        &bad_opts,
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    )
    .unwrap_err();
    assert!(
        matches!(err, IoError::Core(VolasError::Value(_))),
        "expected IoError::Core(Value) for bad delimiter, got {err:?}"
    );

    // Malformed CSV record -> IoError::Core(VolasError::Value(_)).
    let err = read_csv_reader_in(
        &b"a,b\n\"unterminated"[..],
        &ReadCsvOptions::default(),
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    )
    .unwrap_err();
    assert!(
        matches!(err, IoError::Core(VolasError::Value(_))),
        "expected IoError::Core(Value) for malformed CSV, got {err:?}"
    );
    assert_eq!(handle.report().committed_bytes, 0);

    // Failing stream writer -> IoError::Io with path == None.
    let df = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
    let err = write_csv_in(&df, FailingWriter, &WriteCsvOptions::default(), &mut budget)
        .unwrap_err();
    match err {
        IoError::Io { path, source } => {
            assert!(path.is_none());
            assert_eq!(source.kind(), io::ErrorKind::BrokenPipe);
        }
        other => panic!("expected IoError::Io for failing writer, got {other:?}"),
    }
    assert_eq!(handle.report().committed_bytes, 0);

    // Unwritable file path -> IoError::Io with Some(path).
    let bad_path = Path::new("/no/such/directory/volas_io_contract_out.csv");
    let err = write_csv_path(&df, bad_path, &WriteCsvOptions::default()).unwrap_err();
    match err {
        IoError::Io { path, .. } => assert_eq!(path.as_deref(), Some(bad_path)),
        other => panic!("expected IoError::Io for bad write path, got {other:?}"),
    }
}

#[test]
fn csv_read_enforces_tight_budget_and_refunds_to_zero() {
    let csv = b"a,b,c\n1,1.5,hello\n2,2.5,world\n3,3.5,volas\n";
    let selection = CsvReadSelection {
        dates: &[],
        index: None,
    };

    // Tight cap: refuses with IoError::Core(VolasError::Memory(_)) and returns committed_bytes to 0.
    let (tight_handle, mut tight) = capped_budget(256);
    let err = read_csv_reader_in(
        &csv[..],
        &ReadCsvOptions::default(),
        selection,
        &mut tight,
    )
    .unwrap_err();
    assert!(
        matches!(err, IoError::Core(VolasError::Memory(_))),
        "expected memory refusal under tight cap, got {err:?}"
    );
    assert_eq!(
        tight_handle.report().committed_bytes,
        0,
        "refused CSV read must leave committed_bytes at zero"
    );

    // Sufficient cap: succeeds and returns committed_bytes to 0 once the DataFrame is dropped.
    let (ample_handle, mut ample) = capped_budget(256 * 1024);
    let df = read_csv_reader_in(
        &csv[..],
        &ReadCsvOptions::default(),
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut ample,
    )
    .expect("sufficient budget succeeds");
    assert_eq!((df.height(), df.width()), (3, 3));
    assert!(ample_handle.report().committed_bytes > 0);
    drop(df);
    assert_eq!(
        ample_handle.report().committed_bytes,
        0,
        "dropping CSV DataFrame must refund committed_bytes to zero"
    );
}
