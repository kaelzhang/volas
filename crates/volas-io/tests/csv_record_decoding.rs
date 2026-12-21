mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{self, Read};

use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::{
    datetime::{epoch_text_to_ns, EpochUnit},
    DataFrame, Tz, VolasError,
};
use volas_io::{read_csv_reader_in, CsvReadSelection, DateParse, ReadCsvOptions};

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct MeasureLive;

#[global_allocator]
static ALLOCATOR: MeasureLive = MeasureLive;

// Use the default moving reallocation, which measures both blocks during the copy.
unsafe impl GlobalAlloc for MeasureLive {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: System receives the caller's layout unchanged.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = LIVE.try_with(|state| {
                if let Some((current, peak)) = state.get() {
                    let current = current + layout.size();
                    state.set(Some((current, peak.max(current))));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = LIVE.try_with(|state| {
            if let Some((current, peak)) = state.get() {
                state.set(Some((current - layout.size(), peak)));
            }
        });
        // SAFETY: this block was allocated by System with the same layout.
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LIVE.with(|state| state.set(Some((0, 0))));
    let value = f();
    let (_, peak) = LIVE.with(|state| state.replace(None)).unwrap();
    (value, peak)
}

#[test]
fn epoch_parsing_is_exact_without_joining_digits() {
    for (unit, exact, sub_ns) in [
        (EpochUnit::Nanoseconds, "2.", "2.5"),
        (EpochUnit::Microseconds, "0.002", "0.0025"),
        (EpochUnit::Milliseconds, "0.000002", "0.0000025"),
        (EpochUnit::Seconds, "0.000000002", "0.0000000025"),
    ] {
        for (sign, multiplier) in [("", 1), ("-", -1)] {
            let exact_text = format!("{sign}{exact}{}0", "0".repeat(128 * 1024));
            let (value, peak) = measure(|| epoch_text_to_ns(&exact_text, unit));
            assert_eq!(value.unwrap(), 2 * multiplier);
            assert_eq!(peak, 0, "exact epoch conversion allocated {peak} bytes");

            let lossy_text = format!("{sign}{sub_ns}{}1", "0".repeat(128 * 1024));
            let (err, peak) = measure(|| epoch_text_to_ns(&lossy_text, unit));
            assert!(matches!(err, Err(VolasError::PrecisionLoss(_))), "{err:?}");
            assert!(peak < 2048, "epoch error allocated {peak} live bytes");
        }
    }
    for text in [
        "+15e-1",
        "-15e-1",
        "-.5",
        "2.499999999999999999999999999999999999999",
        "9223372036854775807.4999",
        "-9223372036854775807.4999",
    ] {
        assert!(
            matches!(
                epoch_text_to_ns(text, EpochUnit::Nanoseconds),
                Err(VolasError::PrecisionLoss(_))
            ),
            "{text}"
        );
    }
    for text in ["9223372036854775808", "-9223372036854775808"] {
        assert!(
            matches!(
                epoch_text_to_ns(text, EpochUnit::Nanoseconds),
                Err(VolasError::Overflow(_))
            ),
            "{text}"
        );
    }
    for text in [
        "\u{1}🧪".repeat(64 * 1024),
        format!("9223372036854775808.{}", "0".repeat(128 * 1024)),
    ] {
        let (error, peak) = measure(|| epoch_text_to_ns(&text, EpochUnit::Nanoseconds));
        assert!(error.is_err());
        assert!(peak < 2048, "epoch error allocated {peak} live bytes");
    }
}

fn csv_frame(
    input: &str,
    cap: u64,
    options: &ReadCsvOptions,
) -> Result<DataFrame, volas_io::IoError> {
    let mut budget = ar7_capped_budget_with_quantum(cap, 64);
    let res = read_csv_reader_in(
        input.as_bytes(),
        options,
        CsvReadSelection {
            dates: &[],
            index: None,
        },
        &mut budget,
    );
    assert_ar7_cap_bounded(&budget);
    if res.is_err() {
        assert_eq!(budget.report().reserved_bytes, 0);
    }
    res
}

fn assert_cap_tracks_peak(input: &str) {
    let options = ReadCsvOptions::default();
    let mut low = 0;
    let mut high = 4 * 1024 * 1024;
    while low + 1 < high {
        let cap = (low + high) / 2;
        match csv_frame(input, cap, &options) {
            Ok(_) => high = cap,
            Err(volas_io::IoError::Core(VolasError::Memory(_))) => low = cap,
            Err(error) => panic!("unexpected CSV error: {error}"),
        }
    }
    let mut budget = ar7_capped_budget_with_quantum(high, 64);
    let (frame, peak) = measure(|| {
        read_csv_reader_in(
            input.as_bytes(),
            &options,
            CsvReadSelection {
                dates: &[],
                index: None,
            },
            &mut budget,
        )
    });
    let frame = frame.unwrap();
    assert_ar7_cap_bounded(&budget);
    // Allow <= 1 KiB for M20-excluded control-block bookkeeping.
    assert!(
        peak as u64 <= high + 1024 && high * 10 <= peak as u64 * 11,
        "cap {high}, peak {peak}"
    );
    let live = budget.report().reserved_bytes;
    assert!(live > 0);
    drop(frame);
    assert_ar7_reclaimed(&budget, live);
    assert!(matches!(
        csv_frame(input, high - 1, &options),
        Err(volas_io::IoError::Core(VolasError::Memory(_)))
    ));
}

#[test]
fn numeric_inference_keeps_exact_values_and_respects_the_working_set() {
    const CAP: u64 = 1024 * 1024;
    let options = ReadCsvOptions::default();
    let input = "integer,float,mixed\r\n,1.25,-000\r\n-9223372036854775808,+inf,\r\n7,-inf,1.5\r\n-0,NA,18446744073709551616\r\n";
    let frame = csv_frame(input, CAP, &options).unwrap();
    let ints = frame.column("integer").unwrap();
    assert!(!ints.is_valid(0));
    assert_eq!(&ints.as_i64().unwrap()[1..], &[i64::MIN, 7, 0]);
    let float_column = frame.column("float").unwrap();
    let floats = float_column.as_f64().unwrap();
    assert_eq!(&floats[..3], &[1.25, f64::INFINITY, f64::NEG_INFINITY]);
    assert!(!float_column.is_valid(3));
    let mixed_column = frame.column("mixed").unwrap();
    let mixed = mixed_column.as_f64().unwrap();
    assert_eq!(mixed[0].to_bits(), (-0.0_f64).to_bits());
    assert!(!mixed_column.is_valid(1));
    assert_eq!(&mixed[2..], &[1.5, 18_446_744_073_709_551_616.0]);

    let no_na = ReadCsvOptions {
        keep_default_na: false,
        ..Default::default()
    };
    let huge_integer = "9".repeat(1024);
    for tail in ["nan", "9223372036854775809", huge_integer.as_str()] {
        let input = format!("x\n 001 \n1.25\n{tail}\n");
        let frame = csv_frame(&input, CAP, &no_na).unwrap();
        let column = frame.column("x").unwrap();
        if tail == "nan" {
            assert_eq!(&column.as_f64().unwrap()[..2], &[1.0, 1.25]);
            assert!(column.is_valid(2) && column.get_f64(2).is_nan());
        } else {
            assert_eq!(column.str_at(0), Some(" 001 "));
            assert_eq!(column.str_at(2), Some(tail));
        }
    }

    for row in ["1234567\n-54321\n", "\"\"\n-54321\n", "\"\"\n-54321.5\n"] {
        assert_cap_tracks_peak(&format!("x\n{}", row.repeat(4096)));
    }

    // After decoding, leave room for the retained strings and frame metadata,
    // but no room for the candidate. A late text token can still transfer raw storage.
    let prefix = format!("x\n{}", "12\n".repeat(4094));
    for (tail, typing_bytes) in [
        ("no", 64 * 1024),
        ("12", 64 * 1024),
        (".5", 64 * 1024),
        (".5", 80 * 1024),
    ] {
        let input = format!("{prefix}{tail}\n");
        let result = csv_frame(&input, typing_bytes, &options);
        match (tail, result) {
            ("no", Ok(frame)) => {
                let column = frame.column("x").unwrap();
                assert_eq!(column.str_at(0), Some("12"));
                assert_eq!(column.str_at(4094), Some(tail));
            }
            (".5", Ok(frame)) if typing_bytes == 80 * 1024 => {
                let values = frame.column("x").unwrap().as_f64().unwrap();
                assert_eq!((values[0], values[4094]), (12.0, 0.5));
            }
            ("12" | ".5", Err(volas_io::IoError::Core(VolasError::Memory(message))))
                if typing_bytes == 64 * 1024 =>
            {
                assert!(message.message.contains("CSV integer values"));
            }
            (_, result) => panic!(
                "unexpected CSV result for {tail} with {typing_bytes} bytes: {result:?}"
            ),
        }
    }
}

struct ShortReads<'a> {
    remaining: &'a [u8],
    max_bytes: usize,
}

impl Read for ShortReads<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let limit = self.max_bytes.min(output.len());
        self.remaining.read(&mut output[..limit])
    }
}

#[test]
fn quote_errors_report_the_start_of_the_record_across_reads() {
    for max_bytes in [1, 2, 7, 8192] {
        let read = |remaining: &[u8], has_header| {
            let reader = ShortReads {
                remaining,
                max_bytes,
            };
            let opts = ReadCsvOptions {
                has_header,
                ..Default::default()
            };
            let mut budget = ar7_tracked_budget();
            let res = read_csv_reader_in(
                reader,
                &opts,
                CsvReadSelection {
                    dates: &[],
                    index: None,
                },
                &mut budget,
            );
            if res.is_err() {
                assert_eq!(budget.report().reserved_bytes, 0);
            }
            res
        };
        for (tail, reason) in [
            ("\"unterminated\r\n", "unterminated quoted field"),
            ("\"a\"junk\r\n", "unexpected byte after closing quote"),
        ] {
            let input = format!("\u{feff}\r\nx\r\n\"first\r\nvalid\"\r\n\r\n{tail}");
            assert!(matches!(
                read(input.as_bytes(), true),
                Err(volas_io::IoError::Core(VolasError::Value(message)))
                    if message == format!("bad CSV record: record 3 (line 6): {reason}")
            ));
        }
        for (has_header, context) in [(true, "header"), (false, "record")] {
            let input = b"\r\n\"unclosed";
            assert!(matches!(
                read(input, has_header),
                Err(volas_io::IoError::Core(VolasError::Value(message))) if message == format!(
                    "bad CSV {context}: record 1 (line 2): unterminated quoted field"
                )
            ));
        }

        let frame = read(
            b"\xef\xbb\xbfx\r\n\"line 1\r\nline \"\"2\"\"\"\r\nbare\"quote\r\"last\"",
            true,
        )
        .unwrap();
        let values = frame.column("x").unwrap();
        assert_eq!(frame.height(), 3);
        assert_eq!(values.str_at(0), Some("line 1\r\nline \"2\""));
        assert_eq!(values.str_at(1), Some("bare\"quote"));
        assert_eq!(values.str_at(2), Some("last"));
        let empty = read(b"\xef\xbb\xbf", false).unwrap();
        assert_eq!((empty.height(), empty.width()), (0, 0));
    }
}

#[test]
fn missing_markers_apply_after_record_boundaries_and_unescaping() {
    let input = concat!(
        "\u{feff}MISSING;t;e\r\n",
        "\"MISS\"\"ING\";\"MISS\"\"ING\";\"MISS\"\"ING\"\r\n",
        "\"line\r\n\"\"value\"\"\";1970-01-01T00:00:00.000000001Z;2\r\n",
    );
    let dates = [
        ("t".to_owned(), DateParse::Text(Tz::Utc)),
        ("e".to_owned(), DateParse::Epoch(EpochUnit::Nanoseconds)),
    ];
    for max_bytes in [1, 2, 7, 8192] {
        for enabled in [false, true] {
            let na_values = if enabled {
                vec!["MISSING".into(), "MISS\"ING".into()]
            } else {
                Vec::new()
            };
            let options = ReadCsvOptions {
                delimiter: b';',
                na_values,
                ..Default::default()
            };
            let read = |remaining: &[u8]| {
                let mut budget = ar7_tracked_budget();
                let res = read_csv_reader_in(
                    ShortReads {
                        remaining,
                        max_bytes,
                    },
                    &options,
                    CsvReadSelection {
                        dates: if enabled { &dates } else { &[] },
                        index: None,
                    },
                    &mut budget,
                );
                (res, budget)
            };
            let (frame, budget) = read(input.as_bytes());
            let frame = frame.unwrap();
            assert_eq!(frame.names(), &["MISSING", "t", "e"]);
            assert_eq!((frame.height(), frame.width()), (2, 3));
            let text = frame.column("MISSING").unwrap();
            assert_eq!(text.is_valid(0), !enabled);
            assert_eq!(
                text.str_at(0),
                Some(if enabled { "" } else { "MISS\"ING" })
            );
            assert_eq!(text.str_at(1), Some("line\r\n\"value\""));
            if enabled {
                for (name, ns) in [("t", 1), ("e", 2)] {
                    let column = frame.column(name).unwrap();
                    assert!(!column.is_valid(0) && column.is_valid(1));
                    assert_eq!(column.as_datetime().unwrap(), &[0, ns]);
                }
            }
            drop(frame);
            assert_ar7_reclaimed(&budget, 1);

            let wrong_width = format!("{input}only;two\r\n");
            let (err, err_budget) = read(wrong_width.as_bytes());
            assert!(matches!(
                err,
                Err(volas_io::IoError::Core(VolasError::Value(message)))
                    if message == "bad CSV record: record 4 (line 5): found 2 fields, expected 3"
            ));
            assert_eq!(err_budget.report().reserved_bytes, 0);
        }
    }
}
