//! Static ownership gates for NumPy array construction and input admission in `volas-python`.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{collect_rs_files, is_test_file, prod_source, tokenize_rust, Token};

fn python_src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn prod_python_files() -> Vec<PathBuf> {
    let mut found = Vec::new();
    collect_rs_files(&python_src_dir(), &mut found);
    found.sort();
    found
        .into_iter()
        .filter(|path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let in_tests_dir = path.components().any(|c| c.as_os_str() == "tests");
            !(is_test_file(path) || name.starts_with("tests_") || in_tests_dir)
        })
        .collect()
}

#[test]
fn static_gate_numpy_array_construction_stays_inside_owner() {
    let forbidden_raw = [
        "PyArray_Zeros",
        "PyArray_Empty",
        "PyArray_NewFromDescr",
        "PyArray_New",
        "PyArray_Arange",
        "PyArray_ArangeObj",
        "PyArray_SetBaseObject",
    ];
    let forbidden_rust_numpy = [
        "IntoPyArray",
        "ToPyArray",
        "into_pyarray",
        "to_pyarray",
        "pyarray",
    ];
    let mut violations = Vec::new();
    for path in prod_python_files() {
        let rel = path
            .strip_prefix(python_src_dir())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let source = fs::read_to_string(&path).expect("read");
        let prod = prod_source(&source);
        let tokens = tokenize_rust(&prod);
        for (idx, (line, tok)) in tokens.iter().enumerate() {
            let Token::Ident(ident) = *tok else {
                continue;
            };
            if ident == "pyarray" {
                if matches!(tokens.get(idx + 1), Some((_, Token::Punct(b'!')))) {
                    violations.push(format!("{rel}:{line}: unchecked rust-numpy macro `pyarray!`"));
                }
                continue;
            }
            if forbidden_rust_numpy.contains(&ident) {
                violations.push(format!("{rel}:{line}: unchecked rust-numpy symbol `{ident}`"));
            }
            if rel != "numpy_array.rs" && forbidden_raw.contains(&ident) {
                violations.push(format!(
                    "{rel}:{line}: raw NumPy C-API `{ident}` outside numpy_array.rs"
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "NumPy array construction owner violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn static_gate_values_route_decided_has_single_owner() {
    let mut violations = Vec::new();
    for path in prod_python_files() {
        let rel = path
            .strip_prefix(python_src_dir())
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "coerce.rs" {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read");
        let prod = prod_source(&source);
        if prod.contains("ValuesRoute::decided") {
            violations.push(format!("{rel}: calls ValuesRoute::decided outside coerce.rs"));
        }
    }
    assert!(
        violations.is_empty(),
        "ValuesRoute::decided owner violations:\n{}",
        violations.join("\n")
    );
}
