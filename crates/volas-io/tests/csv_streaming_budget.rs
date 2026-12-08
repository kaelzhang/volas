use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{self, Read};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use volas_core::{ColumnView, DType, DataFrame, IndexKind, MemoryBudget, Tz, VolasError};
use volas_io::{read_csv, read_csv_table, read_csv_table_from_reader, DateParse, ReadCsvOptions};

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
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
    let reader = Chunks { bytes: &input, chunk: 1024, delivered: &delivered };
    let budget = MemoryBudget::with_cap(Some(64 * 1024));
    let result = read_csv_table_from_reader(reader, &ReadCsvOptions::default(), budget);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert!((3..256 * 1024).contains(&delivered.get()), "delivered {} bytes", delivered.get());
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Integer,
    Float,
    Text,
    MissingText,
}

fn csv_frame(input: &[u8], cap: u64) -> volas_core::Result<DataFrame> {
    let budget = MemoryBudget::with_cap(Some(cap));
    read_csv_table_from_reader(input, &ReadCsvOptions::default(), budget)?.into_frame(&[], None)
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
                Err(VolasError::Memory(_)) => lower = cap,
                Err(error) => panic!("unexpected {fixture:?} error: {error}"),
            }
        }
        assert!(matches!(csv_frame(input.as_bytes(), upper - 1), Err(VolasError::Memory(_))));
        let (frame, measured) = measure(|| csv_frame(input.as_bytes(), upper));
        let frame = frame.unwrap();
        assert!(
            measured as u64 <= upper && upper * 10 <= measured as u64 * 11,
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
                let ColumnView::Str(values, valid) = col.view() else { panic!("expected text") };
                assert_eq!(values.get(0), "one long retained value");
                assert_eq!(values.get(1), "");
                assert!(valid.is_valid(0) && !valid.is_valid(1));
            }
        }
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
    let table = read_csv_table(&path.0, &opts).unwrap();
    let frame = table.into_frame(&dates, Some(("when", Tz::Utc))).unwrap();
    assert_eq!(frame.names(), &["count", "msg", "blank"]);
    assert_eq!(frame.index().name(), Some("when"));
    let IndexKind::Datetime(ns, zone) = frame.index().kind() else { panic!("expected datetime index") };
    assert_eq!(ns.as_slice(), &[1_704_067_200_000_000_001, 1_704_067_201_000_000_003]);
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
    let reader = Chunks { bytes: input.as_bytes(), chunk: 1, delivered: &delivered };
    let table = read_csv_table_from_reader(reader, &opts, MemoryBudget::host_default()).unwrap();
    let streamed = table.into_frame(&dates, Some(("when", Tz::Utc))).unwrap();
    assert_eq!(delivered.get(), input.len());
    assert!(frame.equals(&streamed));
}

#[test]
fn wide_records_preserve_blank_headers_and_reject_wrong_field_counts() {
    let header = ["", "Unnamed: 0", "name", "name.1", "name"].join(",");
    let input = format!("{header},{}\r\n1,{}", "other,".repeat(62), "1,".repeat(66));
    let frame = csv_frame(input.as_bytes(), 256 * 1024).unwrap();
    assert_eq!(frame.width(), 68);
    assert_eq!(&frame.names()[..5], &["Unnamed: 0.1", "Unnamed: 0", "name", "name.1", "name.2"]);
    assert!(matches!(
        csv_frame(b"a,b\r\n1,2\r\n3", 64 * 1024),
        Err(VolasError::Value(message)) if message.contains("bad CSV record") && message.contains("expected 2")
    ));
}
