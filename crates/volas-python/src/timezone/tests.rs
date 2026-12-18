use std::ffi::CString;
use std::sync::Arc;

use pyo3::ffi::c_str;

use super::*;

#[test]
fn concurrent_first_use_returns_the_stored_arc() {
    const KEY: &str = "America/New_York";
    crate::entry_budget::initialize();
    let controller = Python::attach(|py| {
        crate::ensure_test_volas_rs(py).unwrap();
        let source = CString::new(r#"
import threading
from volas import _timezone

original = _timezone._resolve
barrier = threading.Barrier(8)
reads = 0

def resolve(key):
    global reads
    reads += 1
    data = original(key)
    barrier.wait(timeout=5)
    return data

def forbidden(key):
    raise AssertionError('a cached key must not resolve again')

def forbid_reads():
    _timezone._resolve = forbidden

def restore():
    _timezone._resolve = original

_timezone._resolve = resolve
"#).unwrap();
        PyModule::from_code(py, &source, c_str!("timezone_race.py"), c_str!("timezone_race"))
            .unwrap().unbind()
    });
    // Joining outside the GIL lets every resolver reach the Python barrier.
    let results = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8).map(|_| {
            scope.spawn(|| Python::attach(|py| named(py, KEY)))
        }).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>()
    });
    let (reads, warm) = Python::attach(|py| {
        let control = controller.bind(py);
        control.call_method0("forbid_reads").unwrap();
        let warm = named(py, KEY);
        control.call_method0("restore").unwrap();
        (control.getattr("reads").unwrap().extract::<usize>().unwrap(), warm)
    });
    assert_eq!(reads, 8, "all callers must resolve before the first insertion");
    let rules: Vec<_> = results.into_iter().chain([warm]).map(|result| {
        let Tz::Named(rules) = result.unwrap() else { panic!("expected named rules") };
        rules
    }).collect();
    assert!(rules.iter().all(|rule| Arc::ptr_eq(&rules[0], rule)));
}

#[test]
fn non_canonical_case_aliases_do_not_grow_cache() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        crate::ensure_test_volas_rs(py).unwrap();
        let before = CACHE.get_or_init(Mutex::default).lock_py_attached(py)
            .unwrap_or_else(|error| error.into_inner()).len();
        for alias in ["america/new_york", "AMERICA/NEW_YORK", "America/new_york", "utc"] {
            let err = named(py, alias).unwrap_err();
            assert!(err.to_string().contains("unknown timezone"), "{alias:?} -> {err}");
        }
        let after = CACHE.get_or_init(Mutex::default).lock_py_attached(py)
            .unwrap_or_else(|error| error.into_inner()).len();
        assert_eq!(after, before);
    });
}
