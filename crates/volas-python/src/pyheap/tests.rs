use super::*;

const PYMALLOC_312: Pymalloc = Pymalloc { threshold: 512, alignment: 16, pool: 16384, pool_header: 48 };

const SIZES_312: Sizes = Sizes {
    float: 24,
    int_base: 24,
    int_digit: 4,
    digit_bits: 30,
    ascii_header: 40,
    compact_header: 56,
    list_header: 56,
    tuple_pair: 56,
    gc_header: 16,
    timestamp: 48,
    dict_header: 32,
    dict_object: 64,
    dict_entry: 24,
    dict_unicode_entry: 16,
};

const CPYTHON_312: Layout = Layout {
    alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 0 },
    sizes: SIZES_312,
};

/// A pool's share for each of the blocks of a class it holds.
fn pooled(class: u128) -> u128 { (16384 * SHARE).div_ceil((16384 - 48) / class) }

#[test]
fn objects_take_their_allocators_blocks() {
    let l = CPYTHON_312;
    let (c32, c48, c64) = (pooled(32), pooled(48), pooled(64));
    // a pool holds 510 blocks of 32 bytes and 31 of 512 past its 48-byte header
    assert_eq!([c32, pooled(512)], [(16384 * SHARE).div_ceil(510), (16384 * SHARE).div_ceil(31)]);
    assert_eq!([l.int_object(256), l.int_object(257), l.int_object(-6), l.int_object(1 << 59)], [0, c32, c32, c32]);
    assert_eq!([l.int_object(1 << 60), l.int_object(i64::MIN), l.int_object(i64::MAX)], [c48, c48, c48]);
    // a label range is priced by digit band, as each label would be
    for (first, step, len) in [
        (-10i64, 1i64, 300usize),
        (300, -3, 200),
        ((1 << 60) - 5, 2, 9),
        (i64::MIN, 1 << 58, 40),
        (7, 0, 4),
        (0, 1, 0),
        ((1 << 30) - 3, 1, 6),
    ] {
        let each: u128 = (0..len as i64).map(|i| l.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
        assert_eq!(l.range_int_objects(first, step, len), each, "{first} {step} {len}");
    }
    assert_eq!(
        [l.str_object(""), l.str_object("a"), l.str_object("ab"), l.str_object(&"x".repeat(23))],
        [0, 0, c48, c64]
    );
    assert_eq!([l.str_object("é"), l.str_object("éa"), l.str_object("中文"), l.str_object("😀")], [0, c64, c64, c64]);
    // a 3.11 string header carries `wstr`: 'ab' is 48 + 3 bytes, a 64-byte class
    let wide = Layout { sizes: Sizes { ascii_header: 48, compact_header: 72,..SIZES_312 },..CPYTHON_312 };
    assert_eq!([wide.str_object("ab"), wide.str_object("éa")], [c64, pooled(80)]);
    // past the threshold the system allocator serves the object
    let long = "x".repeat(1000);
    assert_eq!(l.str_object(&long), system_block(1041));
    let off = Layout { alloc: Allocator { pymalloc: None, hooks: 0, }, sizes: SIZES_312 };
    assert_eq!(off.str_object("ab"), system_block(43));
    // the debug hooks add 24 bytes to each request before it is served
    let hooked = Layout { alloc: Allocator { pymalloc: Some(PYMALLOC_312), hooks: 24, }, sizes: SIZES_312 };
    assert_eq!(
        [hooked.alloc.object(24), hooked.str_object("ab"), hooked.str_object(&"x".repeat(450))],
        [c48, pooled(80), system_block(515)]
    );
    let malloc_debug = Layout { alloc: Allocator { pymalloc: None, hooks: 24, }, sizes: SIZES_312 };
    assert_eq!(malloc_debug.str_object("ab"), system_block(67));
    // every replaced table is held beside the final one and every object
    assert_eq!(l.dict_peak(0, 0, false), 0);
    assert_eq!(l.dict_peak(5, 0, false), whole(pooled(160)));
    // tables of 32 + 8 + 16 * 5 = 120 and 32 + 16 + 16 * 10 = 208 bytes
    assert_eq!(l.dict_peak(6, 60, true), 60 + whole(pooled(128) + pooled(208)));
}

#[test]
fn the_windows_heap_bounds_scaled_entries() {
    let block = |request: u128| windows_heap_block(request) / SHARE;
    for request in 1..=WINDOWS_LFH_BOUND - WINDOWS_X64_ENTRY {
        assert_eq!(block(request), WINDOWS_LFH_BOUND);
        assert!(block(request) >= request + WINDOWS_X64_ENTRY);
    }
    let limit = WINDOWS_LFH_BOUND - WINDOWS_X64_ENTRY;
    assert_eq!(block(limit + 1), WINDOWS_LFH_BOUND + 4096);
    assert_eq!(block(1 << 20), (1 << 20) + 4096);
    for request in (48_000u128..=300_000).step_by(7) {
        let b = block(request);
        assert!(b >= request + WINDOWS_X64_ENTRY && b * 10 <= (request + WINDOWS_X64_ENTRY) * 11);
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn windows_heap_blocks_fit_independent_calibration() {
    use pyo3::{ffi::c_str, types::PyList};
    use std::ffi::CStr;
    use std::io::Write;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let source = CStr::from_bytes_with_nul(
            concat!(include_str!("../../../test/windows_heap_calibration.py"), "\0").as_bytes(),
        ).unwrap();
        let calibration = PyModule::from_code(
            py,
            source,
            c_str!("windows_heap_calibration.py"),
            c_str!("windows_heap_calibration"),
        ).unwrap();
        let fixture = include_str!("../../../test/fixtures/windows_export_heap.tsv");
        let rows = calibration.call_method1("load_heap_calibration", (fixture,)).unwrap();
        let rows = rows.cast::<PyList>().unwrap();
        if rows.is_empty() {
            // libtest has no runtime skip status. Write directly to stderr so
            // the missing measurements are visible even on a successful run.
            let reason = calibration.getattr("UNCALIBRATED").unwrap().extract::<String>().unwrap();
            writeln!(std::io::stderr().lock(), "{reason}").unwrap();
            return;
        }
        for row in rows.iter() {
            let number = |key| row.get_item(key).unwrap().extract::<u128>().unwrap();
            let (request, measured, expected) = (number("request"), number("measured"), number("expected"));
            let plan = whole(windows_heap_block(request));
            assert!(request <= measured && measured <= plan && plan <= expected, "{row}, plan={plan}");
            assert!(plan * 10 <= measured * 11, "{row}, plan={plan}");
        }
    });
}

#[test]
fn the_system_allocator_prices_a_block_at_least_its_request() {
    for request in [513u128, 1041, 1541, 5041, 20041, 40000, 100_000, 9_000_000] {
        let block = system_block(request);
        assert!(block >= request * SHARE, "{request}: {block}");
        #[cfg(any(target_vendor = "apple", target_os = "linux"))]
        assert!(block <= (request + request / 2 + 64) * SHARE, "{request}: {block}");
        #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
        assert!(block <= (request + WINDOWS_LFH_BOUND) * SHARE, "{request}: {block}");
    }
}

#[test]
fn unknown_and_wrapped_allocators_fall_back_without_refusing() {
    for name in [None, Some(""), Some("default"), Some("mimalloc"), Some("custom")] {
        let alloc = Allocator::from_config(name, false, PYMALLOC_312);
        assert_eq!(alloc.pymalloc, Some(PYMALLOC_312));
        assert_eq!(alloc.hooks, 0);
        let dev_alloc = Allocator::from_config(name, true, PYMALLOC_312);
        assert_eq!(dev_alloc.pymalloc, Some(PYMALLOC_312));
        assert_eq!(dev_alloc.hooks, 3 * POINTER);
    }
    assert_eq!(Allocator::from_config(Some("pymalloc"), true, PYMALLOC_312).hooks, 0);
    assert_eq!(Allocator::from_config(Some("pymalloc_debug"), false, PYMALLOC_312).hooks, 3 * POINTER);
    assert_eq!(Allocator::from_config(Some("debug"), false, PYMALLOC_312).hooks, 3 * POINTER);
    assert_eq!(Allocator::from_config(Some("malloc"), true, PYMALLOC_312), Allocator { pymalloc: None, hooks: 0 });
    assert_eq!(
        Allocator::from_config(Some("malloc_debug"), false, PYMALLOC_312),
        Allocator { pymalloc: None, hooks: 3 * POINTER }
    );
}

#[test]
fn analytical_system_blocks_never_overflow_and_bound_requests() {
    for req in [
        0u128,
        1,
        16,
        512,
        1008,
        1009,
        1041,
        15_360,
        15_361,
        20_049,
        32_768,
        32_769,
        40_000,
        usize::MAX as u128,
    ] {
        assert!(whole(apple_heap_block(req)) >= req, "apple {req}");
        assert!(whole(linux_heap_block(req)) >= req, "linux {req}");
        assert!(whole(windows_heap_block(req)) >= req, "windows {req}");
    }
    assert_eq!(apple_heap_block(u128::MAX), u128::MAX);
    assert_eq!(linux_heap_block(u128::MAX), u128::MAX);
    assert_eq!(windows_heap_block(u128::MAX), u128::MAX);
    assert_eq!(whole(windows_heap_block(24)), WINDOWS_LFH_BOUND);
    assert_eq!(whole(windows_heap_block(40_000)) % 4096, 0);
}

#[test]
fn range_and_string_pricing_matches_per_item() {
    let layout = Layout { alloc: Allocator::from_config(Some("pymalloc"), false, PYMALLOC_312), sizes: SIZES_312 };
    assert_eq!(layout.int_object(256), 0);
    assert_eq!(layout.int_object(-5), 0);
    assert!(whole(layout.int_object(257)) >= 32);
    assert!(whole(layout.int_object(i64::MAX)) >= 48);
    for (first, step, len) in [
        (-10i64, 1i64, 300usize),
        (300, -3, 200),
        ((1 << 60) - 5, 2, 9),
        (i64::MIN, 1 << 58, 40),
        (7, 0, 4),
        (0, 1, 0),
        ((1 << 30) - 3, 1, 6),
    ] {
        let each: u128 = (0..len as i64).map(|i| layout.int_object(first.wrapping_add(step.wrapping_mul(i)))).sum();
        assert_eq!(layout.range_int_objects(first, step, len), each, "{first} {step} {len}");
    }
    assert_eq!(layout.str_object(""), 0);
    assert_eq!(layout.str_object("a"), 0);
    assert_eq!(layout.str_object("é"), 0);
    assert!(whole(layout.str_object("ab")) >= 48);
    assert!(whole(layout.str_object("éa")) >= 64);
    assert_eq!(layout.dict_peak(0, 0, false), 0);
    assert!(layout.dict_peak(6, 60, true) > 60);
}

#[test]
fn boxed_estimates_bound_real_python_object_footprints() {
    use pyo3::types::PyBytes;

    crate::entry_budget::initialize();
    Python::attach(|py| {
        let getsizeof = py.import("sys").unwrap().getattr("getsizeof").unwrap();
        let sizeof = |obj: &Bound<'_, PyAny>| -> u128 { getsizeof.call1((obj,)).unwrap().extract().unwrap() };
        let layout = layout(py).unwrap();

        // None
        let none = py.None();
        let none_ref = none.bind(py);
        assert!(exact_cell_bytes(none_ref).unwrap() >= sizeof(none_ref));

        // floats
        for value in [0.0f64, 0.5, -1e300, f64::INFINITY] {
            let obj = PyFloat::new(py, value);
            let real = sizeof(obj.as_any());
            assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real);
            assert!(whole(layout.alloc.object(layout.sizes.float)) >= real);
        }

        // ints of several digit bands
        for value in [0i64, -5, 256, 257, -6, 1 << 30, 1 << 60, i64::MAX, i64::MIN] {
            let obj = value.into_pyobject(py).unwrap();
            let real = sizeof(obj.as_any());
            assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "int exact_cell_bytes({value})");
            if !(-5..=256).contains(&value) {
                assert!(whole(layout.int_object(value)) >= real, "int_object({value})");
            }
        }

        // strings across ASCII / Latin-1 / BMP / astral and small / medium / large sizes
        let long_ascii = "x".repeat(600);
        let huge_ascii = "x".repeat(20_000);
        let bmp = "中文".repeat(50);
        let astral = "😀".repeat(30);
        for sample in [
            "",
            "a",
            "ab",
            "x".repeat(40).as_str(),
            long_ascii.as_str(),
            huge_ascii.as_str(),
            "éa",
            bmp.as_str(),
            astral.as_str(),
        ] {
            let obj = PyString::new(py, sample);
            let real = sizeof(obj.as_any());
            assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "str exact_cell_bytes(len={})", sample.len());
            let is_singleton = sample.is_empty()
                || (sample.chars().count() == 1 && (sample.chars().next().unwrap() as u32) < 256);
            if !is_singleton {
                assert!(whole(layout.str_object(sample)) >= real, "str_object(len={})", sample.len());
            }
        }

        // bytes of several sizes
        for len in [0usize, 1, 40, 600, 20_000] {
            let data = vec![b'z'; len];
            let obj = PyBytes::new(py, &data);
            let real = sizeof(obj.as_any());
            assert!(exact_cell_bytes(obj.as_any()).unwrap() >= real, "bytes exact_cell_bytes(len={len})");
        }
    });
}
