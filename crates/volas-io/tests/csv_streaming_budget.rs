mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{self, Read};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget,
    assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_core::budget::{MemoryBudget, DEFAULT_QUANTUM_BYTES};
use volas_core::{
    datetime::EpochUnit, ColumnView, DType, DataFrame, IndexKind, Tz, VolasError,
};
use volas_io::{
    read_csv, read_csv_path_in, read_csv_reader_in, CsvIndexOptions, CsvIndexSelector,
    CsvReadSelection, DateParse, ReadCsvOptions,
};

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static REFUSE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static REFUSE_NEXT: Cell<bool> = const { Cell::new(false) };
}

struct MeasureLive;

#[global_allocator]
static ALLOCATOR: MeasureLive = MeasureLive;

fn allocated(size: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((current, peak)) = state.get() {
            state.set(Some((current + size, peak.max(current + size))));
        }
    });
}

fn freed(size: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((current, peak)) = state.get() {
            state.set(Some((current - size, peak)));
        }
    });
}

unsafe impl GlobalAlloc for MeasureLive {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let refused_next = REFUSE_NEXT
            .try_with(|flag| flag.replace(false))
            .unwrap_or(false);
        if refused_next {
            return ptr::null_mut();
        }
        let refused = REFUSE
            .try_with(|fault| {
                if fault.get() == Some((layout.size(), layout.align())) {
                    fault.set(None);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if refused {
            return ptr::null_mut();
        }
        // SAFETY: forward the allocator's layout to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forward the allocator's layout to System.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        freed(layout.size());
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // A moving allocator keeps both blocks live while copying. Force that
        // permitted behavior so the high-water mark is independent of the OS.
        let Ok(new_layout) = Layout::from_size_align(size, layout.align()) else {
            return ptr::null_mut();
        };
        // SAFETY: the replacement uses a valid layout with the original alignment.
        let next = unsafe { self.alloc(new_layout) };
        if !next.is_null() {
            // SAFETY: both blocks hold the copied range and do not overlap.
            unsafe {
                ptr::copy_nonoverlapping(ptr, next, layout.size().min(size));
                self.dealloc(ptr, layout);
            }
        }
        next
    }
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LIVE.with(|state| state.set(Some((0, 0))));
    let frame = f();
    let (_, peak) = LIVE.with(|state| state.replace(None)).unwrap();
    (frame, peak)
}

struct Chunks<'a> {
    bytes: &'a [u8],
    chunk: usize,
    delivered: &'a Cell<usize>,
}

impl Read for Chunks<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let n = output.len().min(self.chunk).min(self.bytes.len());
        output[..n].copy_from_slice(&self.bytes[..n]);
        self.bytes = &self.bytes[n..];
        self.delivered.set(self.delivered.get() + n);
        Ok(n)
    }
}

#[test]
fn capped_reader_refuses_before_consuming_a_long_quoted_field() {
    let mut input = b"x\n\"".to_vec();
    input.resize(input.len() + 256 * 1024, b'a');
    input.extend_from_slice(b"\"\n");
    let delivered = Cell::new(0);
    let reader = Chunks {
        bytes: &input,
        chunk: 1024,
        delivered: &delivered,
    };
    let mut budget = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let result = read_csv_reader_in(
        reader,
        &ReadCsvOptions::default(),
        plain_selection(),
        &mut budget,
    );
    assert!(matches!(
        result,
        Err(volas_io::IoError::Core(VolasError::Memory(_)))
    ));
    assert!(
        (3..256 * 1024).contains(&delivered.get()),
        "delivered {} bytes",
        delivered.get()
    );
    assert_ar7_cap_bounded(&budget);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Integer,
    Float,
    Text,
    MissingText,
}

fn csv_frame(input: &[u8], cap: u64) -> Result<DataFrame, volas_io::IoError> {
    let mut budget = ar7_capped_budget_with_quantum(cap, 64);
    read_csv_reader_in(
        input,
        &ReadCsvOptions::default(),
        plain_selection(),
        &mut budget,
    )
}

#[test]
fn csv_working_set_matches_the_measured_allocation_peak() {
    const REPEATS: usize = 30_000;
    for (fixture, row, dtype) in [
        (Fixture::Integer, "1234567\n-54321\n", DType::I64),
        (Fixture::Float, "-0\n3.125\n", DType::F64),
        (Fixture::Text, "bare\n\"comma, \"\"quote\"\"\"\n", DType::Utf8),
        (Fixture::MissingText, "one long retained value\n\"NA\"\n", DType::Utf8),
    ] {
        let input = format!("x\n{}", row.repeat(REPEATS));
        let mut lower = 0;
        let mut upper = 64 * 1024 * 1024;
        assert!(csv_frame(input.as_bytes(), upper).is_ok());
        while lower + 1 < upper {
            let cap = (lower + upper) / 2;
            match csv_frame(input.as_bytes(), cap) {
                Ok(_) => upper = cap,
                Err(volas_io::IoError::Core(VolasError::Memory(_))) => lower = cap,
                Err(error) => panic!("unexpected {fixture:?} error: {error}"),
            }
        }
        assert!(matches!(
            csv_frame(input.as_bytes(), upper - 1),
            Err(volas_io::IoError::Core(VolasError::Memory(_)))
        ));
        let mut budget = ar7_capped_budget_with_quantum(upper, 64);
        let (frame, measured) = measure(|| {
            read_csv_reader_in(
                input.as_bytes(),
                &ReadCsvOptions::default(),
                CsvReadSelection {
                    dates: &[],
                    index: None,
                },
                &mut budget,
            )
        });
        let frame = frame.unwrap();
        assert_ar7_cap_bounded(&budget);
        // Allow <= 1 KiB for M20-excluded ledger/RefHandle control blocks.
        assert!(
            measured as u64 <= upper + 1024 && upper * 10 <= measured as u64 * 11,
            "{fixture:?}: minimum cap {upper}, measured live peak {measured}",
        );
        let col = frame.column("x").unwrap();
        assert_eq!((frame.height(), col.dtype()), (2 * REPEATS, dtype));
        match fixture {
            Fixture::Integer => assert_eq!(&col.as_i64().unwrap()[..2], &[1_234_567, -54_321]),
            Fixture::Float => {
                let v = col.as_f64().unwrap();
                assert_eq!(v[0].to_bits(), (-0.0f64).to_bits());
                assert_eq!(v[1], 3.125);
            }
            Fixture::Text => {
                assert_eq!(col.str_at(0).unwrap(), "bare");
                assert_eq!(col.str_at(1).unwrap(), "comma, \"quote\"");
            }
            Fixture::MissingText => {
                let ColumnView::Str(values, valid) = col.view() else {
                    panic!("expected text")
                };
                assert_eq!(values.get(0), "one long retained value");
                assert_eq!(values.get(1), "");
                assert!(valid.is_valid(0) && !valid.is_valid(1));
            }
        }
        let retained = budget.report().reserved_bytes;
        assert!(retained > 0);
        drop(frame);
        assert_ar7_reclaimed(&budget, retained);

        // Default 64 KiB quantum must strictly cover the entire measured peak.
        let mut default_budget = ar7_capped_budget(upper + 8 * DEFAULT_QUANTUM_BYTES);
        let (default_frame, default_measured) = measure(|| {
            read_csv_reader_in(
                input.as_bytes(),
                &ReadCsvOptions::default(),
                plain_selection(),
                &mut default_budget,
            )
            .unwrap()
        });
        assert!(
            default_budget.report().peak_reserved_bytes >= default_measured as u64,
            "{fixture:?}: default-quantum peak ({}) must cover measured peak ({default_measured})",
            default_budget.report().peak_reserved_bytes,
        );
        drop(default_frame);
        assert_ar7_reclaimed(&default_budget, default_measured as u64);
    }
}

struct FixtureFile(PathBuf);

impl FixtureFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "volas-streaming-csv-{}-{}.csv",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for FixtureFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn public_path_preserves_quoted_text_missingness_and_declared_utc_index() {
    let input = concat!(
        "\u{feff}when,count,msg,blank\r\n",
        "2024-01-01T01:00:00.000000001+01:00,7,\"line 1\r\nline \"\"2\"\"\",NA\r\n",
        "2024-01-01T00:00:01.000000003Z,,bare,ready",
    );
    let path = FixtureFile::new(input.as_bytes());
    let opts = ReadCsvOptions::default();
    let plain = read_csv(&path.0, &opts).unwrap();
    assert_eq!(plain.names(), &["when", "count", "msg", "blank"]);
    assert_eq!(plain.column("when").unwrap().dtype(), DType::Utf8);

    let dates = [("when".to_owned(), DateParse::Text(Tz::Utc))];
    let selection = || CsvReadSelection {
        dates: &dates,
        index: Some(CsvIndexOptions {
            selector: CsvIndexSelector::Name("when"),
            tz: Tz::Utc,
            parse: None,
        }),
    };
    let mut path_budget = ar7_tracked_budget();
    let frame = read_csv_path_in(&path.0, &opts, selection(), &mut path_budget).unwrap();
    assert_eq!(frame.names(), &["count", "msg", "blank"]);
    assert_eq!(frame.index().name(), Some("when"));
    let IndexKind::Datetime(ns, zone) = frame.index().kind() else {
        panic!("expected datetime index")
    };
    assert_eq!(
        ns.as_slice(),
        &[1_704_067_200_000_000_001, 1_704_067_201_000_000_003]
    );
    assert_eq!(*zone, Tz::Utc);
    let count = frame.column("count").unwrap();
    assert_eq!(count.as_i64().unwrap()[0], 7);
    assert!(!count.is_valid(1));
    let msg = frame.column("msg").unwrap();
    assert_eq!(msg.str_at(0).unwrap(), "line 1\r\nline \"2\"");
    assert_eq!(msg.str_at(1).unwrap(), "bare");
    assert!(!frame.column("blank").unwrap().is_valid(0));
    assert_eq!(frame.column("blank").unwrap().str_at(1).unwrap(), "ready");

    let delivered = Cell::new(0);
    let reader = Chunks {
        bytes: input.as_bytes(),
        chunk: 1,
        delivered: &delivered,
    };
    let mut stream_budget = ar7_tracked_budget();
    let streamed = read_csv_reader_in(reader, &opts, selection(), &mut stream_budget).unwrap();
    assert_eq!(delivered.get(), input.len());
    assert!(frame.equals(&streamed));

    let path_live = path_budget.report().reserved_bytes;
    let stream_live = stream_budget.report().reserved_bytes;
    assert!(path_live > 0 && stream_live > 0);
    drop(frame);
    drop(streamed);
    assert_ar7_reclaimed(&path_budget, path_live);
    assert_ar7_reclaimed(&stream_budget, stream_live);
}

#[test]
fn wide_records_preserve_blank_headers_and_reject_wrong_field_counts() {
    let header = ["", "Unnamed: 0", "name", "name.1", "name"].join(",");
    let input = format!("{header},{}\r\n1,{}", "other,".repeat(62), "1,".repeat(66));
    let frame = csv_frame(input.as_bytes(), 256 * 1024).unwrap();
    assert_eq!(frame.width(), 68);
    assert_eq!(
        &frame.names()[..5],
        &["Unnamed: 0.1", "Unnamed: 0", "name", "name.1", "name.2"]
    );
    assert!(matches!(
        csv_frame(b"a,b\r\n1,2\r\n3", 64 * 1024),
        Err(volas_io::IoError::Core(VolasError::Value(message))) if message.contains("bad CSV record") && message.contains("expected 2")
    ));
}

#[test]
fn index_validation_accounts_for_decoded_columns_with_progressive_duplicate_detection() {
    use std::fmt::Write;

    const COUNT: usize = 8192;
    const CAP: u64 = 256 * 1024;
    const INDEX_CAP: u64 = 320 * 1024;
    const ROOMY: u64 = 512 * 1024;
    let opts = ReadCsvOptions::default();
    let read_index = |input: &str, cap| {
        let selection = CsvReadSelection {
            dates: &[],
            index: Some(CsvIndexOptions {
                selector: CsvIndexSelector::Name("k"),
                tz: Tz::Naive,
                parse: None,
            }),
        };
        let mut budget = ar7_capped_budget_with_quantum(cap, 64);
        let res = read_csv_reader_in(input.as_bytes(), &opts, selection, &mut budget);
        assert_ar7_cap_bounded(&budget);
        (res, budget)
    };
    let make_input = |labels: &[i64]| {
        let mut input = String::from("k\n");
        for label in labels {
            writeln!(input, "{label}").unwrap();
        }
        input
    };

    let duplicate: Vec<_> = (0..COUNT)
        .map(|i| if i < 2 { 2 } else { i as i64 + 2 })
        .collect();
    let duplicate_input = make_input(&duplicate);
    let (dup_res, dup_budget) = read_index(&duplicate_input, CAP);
    assert!(matches!(
        dup_res,
        Err(volas_io::IoError::Core(VolasError::Value(ref m))) if m.contains("duplicate labels")
    ));
    assert_eq!(dup_budget.report().reserved_bytes, 0);

    let ordered: Vec<_> = (1..=COUNT as i64).collect();
    let (ordered_res, ordered_budget) = read_index(&make_input(&ordered), CAP);
    let ordered_frame = ordered_res.unwrap();
    let IndexKind::Int64(labels) = ordered_frame.index().kind() else {
        panic!("expected integer index")
    };
    assert_eq!(labels.as_slice(), ordered.as_slice());
    drop(ordered_frame);
    assert_ar7_reclaimed(&ordered_budget, (COUNT * std::mem::size_of::<i64>()) as u64);

    let mut unordered = ordered;
    for pair in unordered.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
    let unordered_input = make_input(&unordered);
    let (unord_res, unord_budget) = read_index(&unordered_input, CAP);
    assert!(matches!(
        unord_res,
        Err(volas_io::IoError::Core(VolasError::Memory(message))) if message.message.contains("index label uniqueness table")
            && message.message.contains(&CAP.to_string())
    ));
    assert_eq!(unord_budget.report().reserved_bytes, 0);

    // A standalone uniqueness table fits under CAP. The decoder's label
    // buffer remains live while Core rehashes and makes the same cap insufficient.
    let (_, unique_peak) = measure(|| {
        volas_core::Index::new_funded(
            None,
            IndexKind::Int64(unordered.clone().into()),
            &ar7_capped_budget_with_quantum(CAP, 64),
        )
        .unwrap()
    });
    let raw_labels = COUNT * std::mem::size_of::<i64>();
    assert!(unique_peak > CAP as usize && unique_peak - raw_labels <= CAP as usize);

    // Keep the offset sentinel within the last power-of-two decoding buffer.
    // This lets both columns decode before testing their joint resident cost.
    let with_data_labels = &unordered[..COUNT - 1];
    let (index_only, idx_budget) = read_index(&make_input(with_data_labels), INDEX_CAP);
    let index_only = index_only.unwrap();
    assert_eq!(index_only.height(), COUNT - 1);
    drop(index_only);
    assert_ar7_reclaimed(&idx_budget, ((COUNT - 1) * std::mem::size_of::<i64>()) as u64);

    let mut with_data = String::from("k,v\n");
    for label in with_data_labels {
        writeln!(with_data, "{label},7").unwrap();
    }
    let (tight_res, tight_budget) = read_index(&with_data, INDEX_CAP);
    assert!(matches!(
        tight_res,
        Err(volas_io::IoError::Core(VolasError::Memory(message))) if message.message.contains("index label uniqueness table")
            && message.message.contains(&INDEX_CAP.to_string())
    ));
    assert_eq!(tight_budget.report().reserved_bytes, 0);

    let ((frame, roomy_budget), peak) = measure(|| read_index(&with_data, ROOMY));
    let frame = frame.unwrap();
    assert!(
        peak as u64 > INDEX_CAP && peak as u64 <= ROOMY,
        "allocation peak {peak}"
    );
    assert_eq!(frame.height(), COUNT - 1);
    let data = frame.column("v").unwrap().as_i64().unwrap();
    assert_eq!(data.len(), COUNT - 1);
    assert!(data.iter().all(|&value| value == 7));
    let IndexKind::Int64(labels) = frame.index().kind() else {
        panic!("expected integer index")
    };
    assert_eq!(labels.as_slice(), with_data_labels);
    assert_eq!(frame.index().name(), Some("k"));
    drop(frame);
    assert_ar7_reclaimed(&roomy_budget, INDEX_CAP);
}

#[test]
fn declared_epoch_columns_use_exact_core_unit_conversion() {
    for (unit, exact, lossy) in [
        (EpochUnit::Seconds, "-0.0000000020000", "0.0000000025"),
        (EpochUnit::Milliseconds, "-0.0000020000", "0.0000025"),
        (EpochUnit::Microseconds, "-0.0020000", "0.0025"),
        (EpochUnit::Nanoseconds, "-2.0000", "2.5"),
    ] {
        let dates = [("t".to_string(), DateParse::Epoch(unit))];
        let read = |input: &str| {
            let mut budget = ar7_tracked_budget();
            let res = read_csv_reader_in(
                input.as_bytes(),
                &ReadCsvOptions::default(),
                CsvReadSelection {
                    dates: &dates,
                    index: None,
                },
                &mut budget,
            );
            (res, budget)
        };
        let (frame, budget) = read(&format!("t\n{exact}\nNA\n"));
        let frame = frame.unwrap();
        let date = frame.column("t").unwrap();
        assert_eq!(frame.height(), 2);
        assert_eq!(date.as_datetime().unwrap()[0], -2);
        assert!(date.is_valid(0) && !date.is_valid(1));
        drop(frame);
        assert_ar7_reclaimed(&budget, 1);

        let (err, err_budget) = read(&format!("t\n{lossy}\n"));
        assert!(matches!(
            err,
            Err(volas_io::IoError::Core(VolasError::PrecisionLoss(_)))
        ));
        assert_eq!(err_budget.report().reserved_bytes, 0);
    }
}

#[test]
fn datetime_csv_preserves_fractional_precision_errors_at_range_edges() {
    let dates = [("t".to_string(), DateParse::Text(Tz::Utc))];
    for text in [
        "2262-04-11T23:47:16.8547758075Z",
        "1677-09-21T00:12:43.1452241925Z",
    ] {
        let input = format!("t\n{text}\n");
        let mut budget = ar7_tracked_budget();
        assert!(matches!(
            read_csv_reader_in(
                input.as_bytes(),
                &ReadCsvOptions::default(),
                CsvReadSelection {
                    dates: &dates,
                    index: None,
                },
                &mut budget,
            ),
            Err(volas_io::IoError::Core(VolasError::PrecisionLoss(_)))
        ));
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn csv_date_text_reports_subnanosecond_precision_before_range() {
    for (parse, fractional, whole) in [
        (
            DateParse::Text(Tz::Utc),
            "2262-04-11 23:47:16.8547758085",
            "2262-04-11 23:47:16.8547758080",
        ),
        (
            DateParse::Epoch(EpochUnit::Nanoseconds),
            "9223372036854775808.5",
            "9223372036854775808.0",
        ),
        (
            DateParse::Text(Tz::Utc),
            "1677-09-21 00:12:43.1452241915",
            "1677-09-21 00:12:43.1452241920",
        ),
        (
            DateParse::Epoch(EpochUnit::Nanoseconds),
            "-9223372036854775808.5",
            "-9223372036854775808.0",
        ),
    ] {
        let dates = [("t".to_owned(), parse)];
        let read = |token: &str| {
            let input = format!("t\n{token}\n");
            let mut budget = ar7_tracked_budget();
            let res = read_csv_reader_in(
                input.as_bytes(),
                &ReadCsvOptions::default(),
                CsvReadSelection {
                    dates: &dates,
                    index: None,
                },
                &mut budget,
            );
            assert_eq!(budget.report().reserved_bytes, 0);
            res
        };
        assert!(
            matches!(
                read(fractional),
                Err(volas_io::IoError::Core(VolasError::PrecisionLoss(_)))
            ),
            "{fractional}"
        );
        assert!(
            matches!(
                read(whole),
                Err(volas_io::IoError::Core(VolasError::Overflow(_)))
            ),
            "{whole}"
        );
    }
}

#[test]
fn csv_missing_marker_storage_overlaps_record_buffers() {
    const CAP: u64 = 16 * 1024;
    const TOKEN_BYTES: usize = 12 * 1024;
    let opts = ReadCsvOptions {
        keep_default_na: false,
        na_values: vec!["x".repeat(TOKEN_BYTES)],
        ..Default::default()
    };
    let read = |options: &ReadCsvOptions, cap| {
        let mut budget = ar7_capped_budget_with_quantum(cap, 64);
        let res = read_csv_reader_in(&b"level\n7\n"[..], options, plain_selection(), &mut budget);
        assert_ar7_cap_bounded(&budget);
        (res, budget)
    };
    let (control, control_budget) = read(&ReadCsvOptions::default(), CAP);
    let control = control.unwrap();
    assert_eq!(control.column("level").unwrap().as_i64().unwrap(), &[7]);
    drop(control);
    assert_ar7_reclaimed(&control_budget, 8 * 1024);

    let (refused, refused_budget) = read(&opts, CAP);
    assert!(matches!(
        refused,
        Err(volas_io::IoError::Core(VolasError::Memory(message))) if message.message.contains("CSV record storage")
    ));
    assert_eq!(refused_budget.report().reserved_bytes, 0);
    assert!(refused_budget.report().refusal_count >= 1);

    let ((result, roomy_budget), peak) = measure(|| read(&opts, 2 * CAP));
    assert!(
        peak >= TOKEN_BYTES + 8 * 1024,
        "measured peak was only {peak} bytes"
    );
    let frame = result.unwrap();
    assert_eq!(frame.column("level").unwrap().as_i64().unwrap(), &[7]);
    drop(frame);
    assert_ar7_reclaimed(&roomy_budget, (TOKEN_BYTES + 8 * 1024) as u64);
}

#[test]
fn csv_path_prepares_fallible_storage_before_opening_or_truncating() {
    use volas_core::datetime::FractionalSeconds;
    use volas_core::Column;
    use volas_io::{write_csv_path, write_csv_path_in, WriteCsvOptions};

    const WIDTH: usize = 137;
    let columns = (0..WIDTH).map(|_| Column::f64(vec![1.0])).collect();
    let names = (0..WIDTH).map(|i| format!("v{i}")).collect();
    let data = DataFrame::from_columns(names, columns, 1).unwrap();
    let empty = DataFrame::from_columns(Vec::new(), Vec::new(), 0).unwrap();
    let root = std::env::temp_dir().join(format!("volas-csv-prepare-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let existing = root.join("existing.csv");
    let absent = root.join("absent.csv");
    let invalid = existing.join("child.csv");
    std::fs::write(&existing, b"existing bytes").unwrap();
    let opts = WriteCsvOptions::default();

    // 1. OS allocator OOM during workspace / writer-buffer preparation leaves destinations untouched.
    for (frame, layout, role) in [
        (
            &data,
            (
                WIDTH * std::mem::size_of::<FractionalSeconds>(),
                align_of::<FractionalSeconds>(),
            ),
            "CSV column precisions",
        ),
        (&empty, (8192, align_of::<u8>()), "CSV writer buffer"),
    ] {
        for path in [&existing, &absent, &invalid] {
            REFUSE.set(Some(layout));
            let result = write_csv_path(frame, path, &opts);
            assert_eq!(
                REFUSE.replace(None),
                None,
                "expected the allocation to reach the allocator"
            );
            assert!(matches!(
                result,
                Err(volas_io::IoError::Core(VolasError::Memory(message))) if message.message.contains(role)
            ));
            assert_eq!(std::fs::read(&existing).unwrap(), b"existing bytes");
            assert!(!absent.exists());
        }
        assert!(matches!(
            write_csv_path(frame, &invalid, &opts),
            Err(volas_io::IoError::Io { .. })
        ));
    }

    // 2. Budget cap refusal before opening/truncating leaves existing/absent/invalid untouched.
    for path in [&existing, &absent, &invalid] {
        let mut short = ar7_capped_budget(8191);
        assert!(matches!(
            write_csv_path_in(&empty, path, &opts, &mut short),
            Err(volas_io::IoError::Core(VolasError::Memory(_)))
        ));
        assert_ar7_cap_bounded(&short);
        assert_eq!(short.report().reserved_bytes, 0);
        assert!(short.report().refusal_count >= 1);
        assert_eq!(std::fs::read(&existing).unwrap(), b"existing bytes");
        assert!(!absent.exists());
    }

    // 3. Exact 8192-byte cap succeeds and reclaims cleanly to 0.
    let mut exact = ar7_capped_budget(8192);
    write_csv_path_in(&empty, &absent, &opts, &mut exact).unwrap();
    assert_eq!(std::fs::read(&absent).unwrap(), b"\"\"\n");
    assert_ar7_reclaimed(&exact, 8192);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn csv_string_holds_maximum_precision_scratch_beside_output_growth() {
    use volas_core::Column;
    use volas_io::{frame_to_csv_string_funded, FloatFormat, WriteCsvOptions};

    let frame =
        DataFrame::from_columns(vec!["x".into()], vec![Column::f64(vec![1.25])], 1).unwrap();
    let opts = WriteCsvOptions {
        index: false,
        header: false,
        float_format: Some(FloatFormat::new(Some(1074), 'f').unwrap()),
        ..WriteCsvOptions::default()
    };
    let expected = format!("1.25{}\n", "0".repeat(1072));
    // Scratch is published by WriteCsvOptions::scratch_bytes; the final delimiter
    // byte grows the output buffer from `expected.len() - 1` to `expected.len()`.
    let scratch = opts.scratch_bytes(&frame);
    let peak = scratch + (expected.len() - 1) as u128 + expected.len() as u128;
    let short = ar7_capped_budget_with_quantum((peak - 1) as u64, 1);
    assert!(matches!(
        frame_to_csv_string_funded(&frame, &opts, &short),
        Err(VolasError::Memory(_))
    ));
    assert_ar7_cap_bounded(&short);
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);

    let exact = ar7_capped_budget_with_quantum(peak as u64, 1);
    let output = frame_to_csv_string_funded(&frame, &opts, &exact).unwrap();
    assert_eq!(output.as_str().as_bytes(), expected.as_bytes());
    assert_eq!(exact.report().reserved_bytes, expected.len() as u64);
    assert_ar7_cap_bounded(&exact);
    drop(output);
    assert_ar7_reclaimed(&exact, peak as u64);
}

#[test]
fn held_string_csv_ownership_and_drop_refund_contract() {
    use volas_core::Column;
    use volas_io::{frame_to_csv_string_funded, HeldString, WriteCsvOptions};

    let frame = DataFrame::from_columns(
        vec!["a".into(), "b".into()],
        vec![
            Column::i64(vec![10, 20, 30]),
            Column::str(vec!["alpha".into(), "beta".into(), "gamma".into()]),
        ],
        3,
    )
    .unwrap();
    let opts = WriteCsvOptions::default();
    let expected = ",a,b\n0,10,alpha\n1,20,beta\n2,30,gamma\n";

    // 1. Fine quantum: verify exact ownership, Deref<Target = str>, competing refusal, and drop refund.
    let q = 64u64;
    let budget = ar7_capped_budget_with_quantum(256, q);
    let held: HeldString = frame_to_csv_string_funded(&frame, &opts, &budget).unwrap();
    assert_eq!(held.as_str(), expected);
    assert_eq!(&*held, expected);
    assert_eq!(held.len(), expected.len());
    assert!(!held.is_empty());
    assert!(held.capacity() >= held.len());
    let live = budget.report().reserved_bytes;
    assert!(
        live >= held.capacity() as u64 && live <= held.capacity() as u64 + q,
        "HeldString live debit ({live}) must cover capacity ({}) within 1 quantum ({q})",
        held.capacity(),
    );
    // Competing reservation exceeding remaining cap is refused while HeldString is live.
    let remaining = budget.limit() - live;
    let refused = budget.try_reserve(u128::from(remaining + 1), "competing");
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, live);
    assert_eq!(held.as_str(), expected);
    // Dropping HeldString refunds the ledger to 0 and unblocks the competing reservation.
    drop(held);
    assert_ar7_reclaimed(&budget, live);
    let after = budget
        .try_reserve(u128::from(remaining + 1), "competing after drop")
        .unwrap();
    drop(after);
    assert_eq!(budget.report().reserved_bytes, 0);

    // 2. Default quantum (64 KiB): verify debit live while HeldString lives and 0 after drop.
    let default_budget = ar7_tracked_budget();
    let held_default = frame_to_csv_string_funded(&frame, &opts, &default_budget).unwrap();
    assert_eq!(held_default.as_str(), expected);
    let default_live = default_budget.report().reserved_bytes;
    assert!(default_live >= held_default.capacity() as u64);
    assert!(default_live <= held_default.capacity() as u64 + DEFAULT_QUANTUM_BYTES);
    drop(held_default);
    assert_ar7_reclaimed(&default_budget, default_live);
}

#[test]
fn frame_to_csv_string_releases_budget_on_drop_and_float_try_format_handles_oom() {
    use volas_core::Column;
    use volas_io::{frame_to_csv_string_funded, FloatFormat, WriteCsvOptions};

    let frame = DataFrame::from_columns(
        vec!["x".into()],
        vec![Column::i64(vec![1_000_000_000; 16])],
        16,
    )
    .unwrap();
    let opts = WriteCsvOptions::default();
    let probe = frame_to_csv_string_funded(&frame, &opts, &ar7_tracked_budget()).unwrap();
    let tight_cap = (opts.scratch_bytes(&frame) + probe.capacity() as u128 * 2 + 64) as u64;
    let budget = ar7_capped_budget_with_quantum(tight_cap, 1);
    for _ in 0..8 {
        let output = frame_to_csv_string_funded(&frame, &opts, &budget).unwrap();
        assert_eq!(output.as_str(), probe.as_str());
        assert_eq!(budget.report().reserved_bytes, output.capacity() as u64);
        drop(output);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
    assert_ar7_cap_bounded(&budget);

    let fmt = FloatFormat::new(Some(6), 'f').unwrap();
    let fmt_budget = ar7_tracked_budget();
    {
        let mut res = fmt_budget.try_reserve(0, "test float format").unwrap();
        let mut out = String::new();
        fmt.try_format_funded(1.25, &mut out, &mut res).unwrap();
        assert_eq!(out.as_str(), "1.250000");
        let cap = out.capacity() as u64;
        drop(out);
        res.shrink(cap);

        let mut oom_out = String::new();
        REFUSE_NEXT.set(true);
        let oom = fmt.try_format_funded(1.25, &mut oom_out, &mut res);
        assert!(
            !REFUSE_NEXT.replace(false),
            "expected try_format_funded allocation to reach the allocator"
        );
        assert!(
            matches!(oom, Err(VolasError::Memory(_))),
            "expected memory error on OOM, got {oom:?}"
        );
        drop(oom_out);
        drop(res);
    }
    assert_eq!(fmt_budget.report().reserved_bytes, 0);
}

#[test]
fn frame_to_csv_string_refuses_height_times_fields_floor_before_workspace_prepare() {
    use volas_core::Column;
    use volas_io::{frame_to_csv_string_funded, WriteCsvOptions};

    let rows = 512;
    let frame = DataFrame::from_columns(
        vec!["ts".into(), "x".into()],
        vec![
            Column::datetime(vec![1_700_000_000_000_000_000; rows]).unwrap(),
            Column::i64(vec![1; rows]),
        ],
        rows,
    )
    .unwrap();
    let opts = WriteCsvOptions {
        index: false,
        ..WriteCsvOptions::default()
    };
    // Floor is height * fields = 512 * 2 = 1024 bytes; cap below floor must refuse
    // on "CSV bytes" before scanning datetime precisions.
    let budget = ar7_capped_budget(1023);
    let err = frame_to_csv_string_funded(&frame, &opts, &budget).unwrap_err();
    assert!(
        matches!(&err, VolasError::Memory(failure) if failure.message.contains("CSV bytes")),
        "expected CSV bytes floor refusal, got {err:?}"
    );
    assert_ar7_cap_bounded(&budget);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().refusal_count, 1);
}

#[test]
fn write_csv_scratch_bytes_includes_datetime_index_strftime_tokens() {
    use volas_core::{Column, Index};
    use volas_io::{write_csv_in, WriteCsvOptions};

    let index = Index::new(
        None,
        volas_core::IndexKind::Datetime(vec![1_700_000_000_000_000_000].into(), Tz::Utc),
    )
    .unwrap();
    let frame = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![42])], Some(index)).unwrap();
    let with_index = WriteCsvOptions {
        index: true,
        ..WriteCsvOptions::default()
    };
    let without_index = WriteCsvOptions {
        index: false,
        ..WriteCsvOptions::default()
    };

    let quoted = with_index.scratch_bytes(&frame);
    assert!(
        quoted > without_index.scratch_bytes(&frame),
        "datetime index scratch_bytes ({quoted}) must include Strftime token storage above non-indexed ({})",
        without_index.scratch_bytes(&frame),
    );

    let mut fine_budget = MemoryBudget::tracked_with_quantum(1);
    let mut out = Vec::new();
    write_csv_in(&frame, &mut out, &with_index, &mut fine_budget).unwrap();
    assert_eq!(fine_budget.report().peak_reserved_bytes, quoted as u64);
    assert_ar7_reclaimed(&fine_budget, quoted as u64);

    let mut default_budget = ar7_tracked_budget();
    let mut out_default = Vec::new();
    write_csv_in(&frame, &mut out_default, &with_index, &mut default_budget).unwrap();
    assert!(default_budget.report().peak_reserved_bytes >= quoted as u64);
    assert_ar7_reclaimed(&default_budget, quoted as u64);

    let mut short = ar7_capped_budget_with_quantum((quoted - 1) as u64, 1);
    let mut refused = Vec::new();
    let err = write_csv_in(&frame, &mut refused, &with_index, &mut short).unwrap_err();
    assert!(matches!(
        err,
        volas_io::IoError::Core(VolasError::Memory(_))
    ));
    assert_ar7_cap_bounded(&short);
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
}

fn plain_selection() -> CsvReadSelection<'static> {
    CsvReadSelection {
        dates: &[],
        index: None,
    }
}
