//! Static ownership gates for `volas-python` production sources.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{
    collect_rs_files,
    call_lines, check_duplicate_policy_or_clock_tables, production_rs_files,
    prod_source, tokenize_rust, Token,
};

fn python_src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn prod_python_files() -> Vec<PathBuf> {
    production_rs_files(&python_src_dir())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(word) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let right_ok = abs + wlen == bytes.len() || !is_ident_byte(bytes[abs + wlen]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_power_of_10(mut n: u128) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

fn is_raw_time_constant(value: u128) -> bool {
    if value == 1_000_000_000 {
        return true;
    }
    if value >= 600 && value.is_multiple_of(60) && is_power_of_10(value / 60) {
        return true;
    }
    [3600u128, 86400u128]
        .iter()
        .any(|&base| value.is_multiple_of(base) && is_power_of_10(value / base))
}

fn raw_time_constant_literals(line: &str) -> Vec<String> {
    let code = line.split("//").next().unwrap_or(line);
    let bytes = code.as_bytes();
    let mut hits = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            let digits_end = i;
            let mut end = digits_end;
            let rest = &code[digits_end..];
            let rest_trimmed = rest.strip_prefix('_').unwrap_or(rest);
            for suffix in [
                "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128",
                "usize",
            ] {
                if let Some(after) = rest_trimmed.strip_prefix(suffix) {
                    if after.as_bytes().first().is_none_or(|&b| !is_ident_byte(b)) {
                        end = digits_end + (rest.len() - after.len());
                        break;
                    }
                }
            }
            if end < bytes.len() && is_ident_byte(bytes[end]) {
                while i < bytes.len() && is_ident_byte(bytes[i]) {
                    i += 1;
                }
                continue;
            }
            let cleaned: String = code[start..digits_end]
                .chars()
                .filter(|&c| c != '_')
                .collect();
            if let Ok(val) = cleaned.parse::<u128>() {
                if is_raw_time_constant(val) {
                    hits.push(code[start..end].to_string());
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    hits
}

#[test]
fn static_gate_temporal_constant_detector_self_test() {
    for bad in [
        "let x = 86_400i64;",
        "const N: i64 = 1_000_000_000i64;",
        "let h = 3_600;",
        "let m = 60_000_000_000;",
        "let ms = 60_000u64;",
        "let day_ns = 86_400_000_000_000_i64;",
        "let hr_ns = 3_600_000_000_000i128;",
    ] {
        assert!(
            !raw_time_constant_literals(bad).is_empty(),
            "missed time constant in {bad:?}"
        );
    }
    for ok in [
        "let a = 0;",
        "let b = 60;",
        "let c = 100;",
        "let d = 1024;",
        "let e = 64i64;",
        "let f = 10_000;",
        "let g = 1_000_000;",
        "// 86_400i64 in comment",
    ] {
        assert!(
            raw_time_constant_literals(ok).is_empty(),
            "false positive on {ok:?}"
        );
    }
}

#[test]
fn static_gate_error_message_composition() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if line.contains("{dtype:?}") || line.contains("{target:?}") {
                offenders.push(format!(
                    "{name}:{lineno}: debug dtype format in message: {}",
                    line.trim()
                ));
            }
            if let Some(pos) = line.find("VolasError::") {
                if let Some(open) = line[pos..].find('(') {
                    let after_open = &line[pos + open + 1..];
                    let inside = after_open.split(')').next().unwrap_or(after_open);
                    if inside.contains('"')
                        && ["F64", "F32", "I64", "I32", "Utf8"]
                            .iter()
                            .any(|w| contains_word(inside, w))
                    {
                        offenders.push(format!(
                            "{name}:{lineno}: Rust dtype variant literal in VolasError: {}",
                            line.trim()
                        ));
                    }
                }
            }
            if line.contains("Err(VolasError::Shape(")
                && line.contains("=> Err(VolasError::Shape(format!(\"column")
            {
                offenders.push(format!(
                    "{name}:{lineno}: hand-written column prefix: {}",
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Error composition gate violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_count_arguments_use_pycount() {
    let count_names = [
        "window",
        "min_periods",
        "min_count",
        "ddof",
        "limit",
        "max_rows",
        "min_rows",
        "max_bytes",
        "max_lookback",
    ];
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "convert.rs" {
            continue;
        }
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if let Some(pos) = line
                .find("extract_integer")
                .or_else(|| line.find("extract_optional_integer"))
            {
                let tail = &line[pos..];
                if count_names.iter().any(|w| contains_word(tail, w)) {
                    offenders.push(format!(
                        "{name}:{lineno}: count arg uses extract_integer instead of PyCount: {}",
                        line.trim()
                    ));
                }
            }
            let bytes = line.as_bytes();
            let mut start = 0;
            while let Some(pos) = line[start..].find("non_negative(") {
                let abs = start + pos;
                if abs == 0 || (!is_ident_byte(bytes[abs - 1]) && bytes[abs - 1] != b'.') {
                    offenders.push(format!(
                        "{name}:{lineno}: legacy non_negative() call: {}",
                        line.trim()
                    ));
                    break;
                }
                start = abs + 1;
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Count parameter gate violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_temporal_extraction_uses_single_owners() {
    let allowed_py_date = ["scalar.rs", "convert.rs", "cell_scalar.rs", "numpy_export.rs"];
    let py_date_patterns = [
        "is_instance_of::<PyDateTime>",
        "is_instance_of::<PyDate>",
        "is_instance_of::<PyDelta>",
        "is_instance_of::<pyo3::types::PyDateTime>",
        "is_instance_of::<pyo3::types::PyDate>",
        "is_instance_of::<pyo3::types::PyDelta>",
        "cast::<PyDateTime>",
        "cast::<PyDate>",
        "cast::<PyDelta>",
        "cast::<pyo3::types::PyDateTime>",
        "cast::<pyo3::types::PyDate>",
        "cast::<pyo3::types::PyDelta>",
    ];
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if name != "coerce.rs" && line.contains("call_method1(\"datetime_data\"") {
                offenders.push(format!(
                    "{name}:{lineno}: direct datetime_data call outside coerce.rs: {}",
                    line.trim()
                ));
            }
            if !allowed_py_date.contains(&name)
                && py_date_patterns.iter().any(|p| line.contains(p))
            {
                offenders.push(format!(
                    "{name}:{lineno}: direct PyDate/PyDelta check outside time owners: {}",
                    line.trim()
                ));
            }
            if !raw_time_constant_literals(line).is_empty() {
                offenders.push(format!(
                    "{name}:{lineno}: raw nanosecond/day literal instead of volas_core::datetime constants: {}",
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Temporal ownership gate violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_float_to_bool_uses_exact_into() {
    let export_rs = prod_source(
        &fs::read_to_string(python_src_dir().join("export_target.rs")).expect("read"),
    );
    assert!(
        export_rs.contains("check_float_to_bool("),
        "export_target.rs must delegate column float->bool admission to Column::check_float_to_bool"
    );
    assert!(
        export_rs.contains("ExactTarget::Bool"),
        "export_target.rs must delegate scalar float->bool admission to exact_into(..., ExactTarget::Bool)"
    );
    assert!(
        !export_rs.contains(".is_nan()"),
        "export_target.rs must not hand-roll .is_nan() checks instead of exact_into / check_float_to_bool"
    );
}

#[test]
fn static_gate_missing_column_errors_use_column_not_found() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if name != "errors.rs" && line.contains("key_err(format!(\"column ") {
                offenders.push(format!(
                    "{name}:{lineno}: bypassed VolasError::ColumnNotFound: {}",
                    line.trim()
                ));
            }
            if name == "errors.rs" && line.contains("format!(\"column \\\"") {
                offenders.push(format!(
                    "{name}:{lineno}: duplicate ColumnNotFound formatting in errors.rs: {}",
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Missing-column gate violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_nan_policy_clock_and_keep_single_owners() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let raw_text = fs::read_to_string(&path).expect("read");
        offenders.extend(check_duplicate_policy_or_clock_tables(name, &raw_text));
        let text = prod_source(&raw_text);
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if line.contains("Clock::Observations => \"observations\"") {
                offenders.push(format!(
                    "{name}:{lineno}: duplicate Clock::state_name table: {}",
                    line.trim()
                ));
            }
            if name != "convert.rs" {
                if let Some(pos) = line.find("\"first\"") {
                    let rest = line[pos + "\"first\"".len()..].trim_start();
                    if let Some(after_arrow) = rest.strip_prefix("=>") {
                        let rhs = after_arrow.trim_start();
                        let rhs = rhs.strip_prefix("Ok(").map(str::trim_start).unwrap_or(rhs);
                        if rhs.starts_with("false") {
                            offenders.push(format!(
                                "{name}:{lineno}: duplicate keep_last parser: {}",
                                line.trim()
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Policy/option single-owner gate violations:\n{}",
        offenders.join("\n")
    );
}

mod error_ownership;

fn datetime_unit_returns_core_parse(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let source = prod_source(source);
    let tokens: Vec<_> = tokenize_rust(&source).into_iter().map(|(_, token)| token).collect();
    let Some(body) = prod_source::function_body(&tokens, "datetime_unit_of") else { return false };
    let body = &tokens[body];
    let parse = [
        I("EpochUnit"), P(b':'), P(b':'), I("parse"), P(b'('), I("unit"), P(b')'),
        P(b'.'), I("ok"), P(b'('), P(b')'),
    ];
    let Some(prefix) = body.strip_suffix(&parse) else { return false };
    let mut depth = 0;
    !prefix.iter().any(|token| match token {
        P(b'{') => { depth += 1; false }
        P(b'}') => { depth -= 1; false }
        I("return") => depth == 0,
        _ => false,
    })
}

#[test]
fn static_gate_single_epoch_time_unit_owner() {
    let coerce_rs = prod_source(
        &fs::read_to_string(python_src_dir().join("coerce.rs")).expect("read"),
    );
    assert!(
        !coerce_rs.contains("\"datetime64[ms]\" =>"),
        "coerce.rs must delegate epoch units to volas-core EpochUnit"
    );
    assert!(coerce_rs.contains("-> Option<datetime::EpochUnit>"));
    assert!(datetime_unit_returns_core_parse(&coerce_rs));
    let dt = prod_source(&fs::read_to_string(python_src_dir().join("dt.rs")).unwrap());
    assert!(dt.contains("let unit = datetime::EpochUnit::parse(unit).map_err(pyerr)?;"));
    assert!(dt.contains("CastTarget::Ingest {"));
    assert!(call_lines(&coerce_rs, "as_str").is_empty() || !coerce_rs.contains("map(EpochUnit::as_str)"));
    assert!(!dt.contains("validate_epoch_unit"));
}

#[test]
fn datetime_unit_returns_the_qualified_parser_result() {
    let signature = "fn datetime_unit_of(s: &str) -> Option<datetime::EpochUnit>";
    let local = "fn parse(_: &str) -> Result<datetime::EpochUnit, ()> { unimplemented!() }";
    let valid = format!("{local} {signature} {{ let unit = s; EpochUnit :: parse(unit).ok() }}");
    assert!(datetime_unit_returns_core_parse(&valid));
    let bypass = valid.replace("EpochUnit :: parse(unit)", "parse(unit)");
    assert!(!datetime_unit_returns_core_parse(&bypass));
    let discarded = valid.replace(".ok()", ".ok(); parse(unit).ok()");
    assert!(!datetime_unit_returns_core_parse(&discarded));
    let unreachable = valid.replace("EpochUnit :: parse(unit)", "return parse(unit).ok(); EpochUnit :: parse(unit)");
    assert!(!datetime_unit_returns_core_parse(&unreachable));
}

#[test]
fn static_gate_numpy_dtype_parsing_has_single_owner() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if !line.contains("call_method1(\"dtype\"") {
                continue;
            }
            if name == "numpy_export.rs" && line.contains("(dtype,)") {
                continue;
            }
            if name == "flexible.rs" && line.contains("((requested, width),)") {
                continue;
            }
            offenders.push(format!(
                "{name}:{lineno}: direct np.dtype() call outside requested_descr: {}",
                line.trim()
            ));
        }
    }
    assert!(
        offenders.is_empty(),
        "NumPy dtype parsing gate violations:\n{}",
        offenders.join("\n")
    );
}

fn export_plan_violations(rel: &str, source: &str) -> Vec<String> {
    let prod = prod_source(source);
    let mut found = Vec::new();
    for (idx, line) in prod.lines().enumerate() {
        let code = line.split("//").next().unwrap_or(line);
        if rel == "frame_io.rs" && code.contains("\"CSV bytes\"") {
            continue;
        }
        let bare_take = code.contains(".take(")
            && (code.contains("Buffer::") || code.contains("Planned::"));
        let standalone_admission = [
            "admit_allocation(",
            "admit_bytes(",
            "admit_objects(",
        ]
        .iter()
        .any(|pat| {
            let word = &pat[..pat.len() - 1];
            contains_word(code, word) && code.contains(pat)
        });
        let standalone_alloc = [
            "numpy_array::zeros",
            "numpy_array::from_vec",
            "numpy_array::matrix_from_vec",
            "numpy_array::object_1d",
            "numpy_array::empty",
            "call_method(\"empty\"",
            "\"__invert__\"",
        ]
        .iter()
        .any(|pat| code.contains(pat))
            || ["from_vec(", "object_1d(", "matrix_from_vec("]
                .iter()
                .any(|pat| {
                    code.match_indices(pat).any(|(pos, _)| {
                        pos == 0 || {
                            let prev = code.as_bytes()[pos - 1];
                            !is_ident_byte(prev) && prev != b'.' && prev != b':'
                        }
                    })
                });
        if bare_take || standalone_admission || standalone_alloc {
            found.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
        }
    }
    found
}

#[test]
fn static_gate_export_paths_allocate_only_through_admitted_plan() {
    let src = python_src_dir();
    let export_paths = [
        "numpy_export.rs",
        "export_target.rs",
        "frame_io.rs",
        "series_io.rs",
        "convert.rs",
        "frame_row.rs",
        "pandas_export.rs",
    ];
    let mut found = Vec::new();
    for rel in export_paths {
        let path = src.join(rel);
        if path.exists() {
            let text = fs::read_to_string(&path).expect("read");
            found.extend(export_plan_violations(rel, &text));
        }
    }
    let flex_path = src.join("export_target/flexible.rs");
    if flex_path.exists() {
        let text = fs::read_to_string(&flex_path).expect("read");
        found.extend(
            export_plan_violations("export_target/flexible.rs", &text)
                .into_iter()
                .filter(|line| line.contains("admit")),
        );
    }
    assert!(
        found.is_empty(),
        "export paths that allocate or admit outside their plan:\n{}",
        found.join("\n")
    );
}

#[test]
fn static_gate_export_descriptors_share_the_dtype_classifier() {
    let src = python_src_dir();
    let mut violations = Vec::new();
    for path in prod_python_files() {
        let rel = path
            .strip_prefix(&src)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "array_like.rs" {
            continue;
        }
        let prod = prod_source(&fs::read_to_string(&path).expect("read"));
        let lines: Vec<&str> = prod
            .lines()
            .map(|l| l.split("//").next().unwrap_or(l))
            .collect();
        for (idx, line) in lines.iter().enumerate() {
            if line.contains("IndexKind::") {
                continue;
            }
            for pat in [".kind()", ".getattr(\"kind\")", ".getattr_opt(\"kind\")"] {
                let mut offset = 0;
                while let Some(pos) = line[offset..].find(pat) {
                    let abs = offset + pos;
                    let before = line[..abs].trim_end();
                    let is_index = before.ends_with("index")
                        || before.ends_with("index()");
                    if !is_index {
                        violations.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
                    }
                    offset = abs + pat.len();
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "raw descriptor kind dispatches outside array_like.rs:\n{}",
        violations.join("\n")
    );
    for rel in [
        "export_plan/alloc.rs",
        "export_target.rs",
        "export_target/flexible.rs",
    ] {
        let text = prod_source(&fs::read_to_string(src.join(rel)).expect("read"));
        assert!(
            text.contains("NumpyKind::of_dtype("),
            "{rel} must classify dtypes via NumpyKind::of_dtype("
        );
    }
}

#[test]
fn static_gate_flexible_text_write_precedes_view_creation() {
    let text = prod_source(
        &fs::read_to_string(python_src_dir().join("numpy_export/explicit.rs")).expect("read"),
    );
    let start = text
        .find("fn converted_to_numpy<'py>(")
        .expect("converted_to_numpy");
    let rest = &text[start..];
    let brace = rest.find('{').expect("function body open brace");
    let mut depth = 0usize;
    let mut end = rest.len();
    for (i, ch) in rest[brace..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = brace + i + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[..end];
    let last_write = body
        .match_indices(".write(&output")
        .map(|(pos, _)| pos)
        .max();
    let first_view = ["output.get_item(", "output.clone("]
        .iter()
        .filter_map(|pat| body.find(pat))
        .min();
    assert!(
        matches!((last_write, first_view), (Some(w), Some(v)) if w < v),
        "flexible text write must precede view creation in converted_to_numpy:\n{body}"
    );
}

#[test]
fn static_gate_lib_tests_use_entry_budget_initialize() {
    let src = python_src_dir();
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    let mut offenders = Vec::new();
    for path in files {
        let rel = path.strip_prefix(&src).unwrap().display().to_string();
        let text = fs::read_to_string(&path).expect("read");
        for (idx, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap_or(line);
            if code.contains("Python::initialize(") {
                offenders.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "volas-python src must initialize the embedded interpreter through \
         crate::entry_budget::initialize(), never bare Python::initialize():\n{}",
        offenders.join("\n")
    );
}

fn check_masked_array_output_dtype(source: &str) -> Vec<String> {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    if !tokens.windows(2).any(|w| matches!(w, [(_, Token::Ident("enum")), (_, Token::Ident("DirectLayout"))])) {
        violations.push("missing enum DirectLayout in masked_array.rs".into());
    }
    let output_dtype_fns: Vec<usize> = tokens.windows(2).filter_map(|w| match w {
        [(line, Token::Ident("fn")), (_, Token::Ident("output_dtype"))] => Some(*line),
        _ => None,
    }).collect();
    if output_dtype_fns.len() != 1 {
        violations.push(format!(
            "masked_array.rs must have exactly one fn output_dtype, found {} at lines {:?}",
            output_dtype_fns.len(), output_dtype_fns
        ));
    }
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].1 == Token::Ident("impl") {
            let (mut j, mut is_direct_impl) = (i + 1, false);
            while j < tokens.len() && tokens[j].1 != Token::Punct(b'{') && tokens[j].1 != Token::Punct(b';') {
                if tokens[j].1 == Token::Ident("DirectLayout") { is_direct_impl = true; }
                j += 1;
            }
            if is_direct_impl && tokens.get(j).is_some_and(|t| t.1 == Token::Punct(b'{')) {
                let (mut depth, mut k) = (1usize, j + 1);
                while k < tokens.len() && depth > 0 {
                    match tokens[k].1 {
                        Token::Punct(b'{') => depth += 1,
                        Token::Punct(b'}') => depth -= 1,
                        Token::Ident("fn") if matches!(tokens.get(k + 1), Some((_, Token::Ident("output_dtype")))) => {
                            violations.push(format!("masked_array.rs:{}: DirectLayout must not define fn output_dtype", tokens[k].0));
                        }
                        Token::Ident("DType") if matches!((tokens.get(k + 1), tokens.get(k + 2)), (Some((_, Token::Punct(b':'))), Some((_, Token::Punct(b':'))))) => {
                            violations.push(format!("masked_array.rs:{}: DirectLayout impl must not map to DType::", tokens[k].0));
                        }
                        _ => {}
                    }
                    k += 1;
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
    violations
}

fn numpy_kind_variants(source: &str) -> Option<Vec<String>> {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let pos = tokens.windows(3).position(|w| matches!(
        w, [(_, Token::Ident("enum")), (_, Token::Ident("NumpyKind")), (_, Token::Punct(b'{'))]
    ))?;
    let (mut variants, mut depth, mut expect_variant) = (Vec::new(), 0usize, true);
    for &(_, tok) in &tokens[pos + 3..] {
        match tok {
            Token::Punct(b'{' | b'(' | b'[') => depth += 1,
            Token::Punct(b'}') if depth == 0 => break,
            Token::Punct(b'}' | b')' | b']') => depth -= 1,
            Token::Punct(b',') if depth == 0 => expect_variant = true,
            Token::Ident(name) if depth == 0 && expect_variant => { variants.push(name.to_string()); expect_variant = false; }
            _ => {}
        }
    }
    Some(variants)
}

fn check_numpy_kind_text_variants(source: &str) -> Vec<String> {
    let Some(variants) = numpy_kind_variants(source) else {
        return vec!["missing enum NumpyKind in array_like.rs".into()];
    };
    let mut violations = Vec::new();
    if !variants.iter().any(|v| v == "FixedText") { violations.push("NumpyKind must define FixedText".into()); }
    if !variants.iter().any(|v| v == "VarText") { violations.push("NumpyKind must define VarText".into()); }
    if variants.iter().any(|v| v == "Text") { violations.push("NumpyKind must not define collapsed Text variant".into()); }
    violations
}

#[test]
fn static_gate_masked_layout_has_one_dtype_owner() {
    let text = fs::read_to_string(python_src_dir().join("masked_array.rs")).expect("read");
    let violations = check_masked_array_output_dtype(&text);
    assert!(violations.is_empty(), "masked_array.rs output_dtype gate violations:\n{}", violations.join("\n"));

    let bad = "enum DirectLayout {} impl DirectLayout { fn r#output_dtype() { let _ = DType::F64; } } fn output_dtype() {}";
    let caught = check_masked_array_output_dtype(bad);
    assert_eq!(caught.len(), 3, "expected gate to flag duplicate output_dtype + DirectLayout mapping, got: {caught:?}");
}

#[test]
fn static_gate_numpy_kind_separates_fixed_and_var_text() {
    let text = fs::read_to_string(python_src_dir().join("array_like.rs")).expect("read");
    let violations = check_numpy_kind_text_variants(&text);
    assert!(violations.is_empty(), "NumpyKind text variant gate violations:\n{}", violations.join("\n"));

    let bad = "enum NumpyKind { Bool, Text }";
    let caught = check_numpy_kind_text_variants(bad);
    assert_eq!(caught.len(), 3, "expected gate to flag missing FixedText/VarText and collapsed Text, got: {caught:?}");
}

#[test]
fn isin_uses_the_shared_value_and_budget_owners() {
    let mut offenders = Vec::new();
    let mut definitions = [0; 2];
    for path in prod_python_files() {
        let source = prod_source(&fs::read_to_string(&path).expect("read"));
        let tokens: Vec<_> = tokenize_rust(&source).into_iter().map(|(_, token)| token).collect();
        for (i, name) in ["is_float_nan", "is_pandas_input"].into_iter().enumerate() {
            definitions[i] += tokens.windows(2)
                .filter(|pair| *pair == [Token::Ident("fn"), Token::Ident(name)]).count();
        }
    }
    assert_eq!(definitions, [1, 1], "one owner each for NaN and pandas input checks");
    let isin_rs = prod_source(
        &fs::read_to_string(python_src_dir().join("isin.rs")).expect("read"),
    );
    for (needle, why) in [
        ("host_default", "isin must use its caller's budget"),
        ("reserve_rows", "isin must allocate through its caller's budget"),
        ("pyany_to_column", "isin must materialize through materialize_input_in_budget"),
        (r#""is_uint64""#, "Arrow UInt64 classification belongs to the validated Arrow schema"),
        (".is_float_nan(", "isin must use array_like::is_float_nan"),
        ("cannot compare a datetime column with a non-datetime scalar", "isin.rs duplicates comparison error string"),
        ("a datetime scalar requires a datetime column", "isin.rs duplicates comparison error string"),
        ("cannot compare a str column with a non-string scalar", "isin.rs duplicates comparison error string"),
        ("unsupported operand for a comparison", "isin.rs duplicates comparison error string"),
    ] {
        if isin_rs.contains(needle) {
            offenders.push(format!("{why}: found {needle:?}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "isin single-owner gate violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_no_forged_arrow_max_bytes_from_remaining() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let rel = path.strip_prefix(python_src_dir()).unwrap_or(&path).display().to_string();
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        let mut rest = text.as_str();
        while let Some(pos) = rest.find("ImportOptions") {
            let window = &rest[pos..rest.len().min(pos + 240)];
            if window.contains("max_bytes: Some(") && window.contains("remaining") {
                offenders.push(format!(
                    "{rel}: ImportOptions passes local remaining() as max_bytes"
                ));
            }
            rest = &rest[pos + "ImportOptions".len()..];
        }
        for (idx, line) in text.lines().enumerate() {
            if line.contains("max_bytes") && line.contains(".remaining()") {
                offenders.push(format!(
                    "{rel}:{}: derives max_bytes from local .remaining(): {}",
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }
    let budget_rs = prod_source(
        &fs::read_to_string(python_src_dir().join("frame_input/budget.rs")).expect("read"),
    );
    if budget_rs.contains("frame_budget.remaining()") {
        offenders.push("frame_input/budget.rs: forges error with frame_budget.remaining()".into());
    }
    assert!(
        offenders.is_empty(),
        "forged budget remaining() violations:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn static_gate_arrow_capsule_and_continuation_refuse_single_owners() {
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let rel = path.strip_prefix(python_src_dir()).unwrap_or(&path).display().to_string();
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        if rel != "arrow.rs" && text.contains("capsule_pointer") {
            offenders.push(format!(
                "{rel}: duplicates Arrow capsule_pointer outside arrow.rs"
            ));
        }
        if contains_word(&text, "with_raw") || (rel == "pickle_continuation.rs" && text.contains("host_default()")) {
            offenders.push(format!("{rel}: checkpoints must restore through the shared pickle budget"));
        }
        if rel == "pickle_continuation.rs" {
            assert!(text.contains("checkpoint_raw_columns(node, options)"), "raw checkpoints must use the binding options");
        }
        if text.contains("continuation is not its own") {
            offenders.push(format!(
                "{rel}: hardcodes continuation refusal prefix instead of LiveContinuation::refuse"
            ));
        }
    }
    assert!(offenders.is_empty(), "single-owner structural gate violations:\n{}", offenders.join("\n"));
}

#[test]
fn text_membership_never_creates_a_cached_python_utf8_view() {
    let isin = fs::read_to_string(python_src_dir().join("isin.rs")).unwrap();
    assert!(call_lines(&isin, "to_cow").is_empty());
    assert!(call_lines(&isin, "to_str").is_empty());
}

fn projection_uses_one_budget(body: &str, stages: &[(&str, &[Token<'_>])]) -> bool {
    use Token::{Ident as I, Punct as P};
    let tokens: Vec<_> = tokenize_rust(body).into_iter().map(|(_, token)| token).collect();
    let init = [P(b'='), I("MemoryBudget"), P(b':'), P(b':'), I("host_default")];
    let Some(at) = tokens.windows(init.len()).position(|window| window == init) else {
        return false;
    };
    let Some(I(ledger)) = at.checked_sub(1).and_then(|at| tokens.get(at)).copied() else {
        return false;
    };
    if at < 3 || tokens[at - 3..at - 1] != [I("let"), I("mut")]
        || call_lines(body, "host_default").len() != 1
        || tokens.windows(2).filter(|window| *window == [I(ledger), P(b'=')]).count() != 1
    {
        return false;
    }
    stages.iter().all(|&(stage, expected)| {
        let mut calls = tokens.windows(2).enumerate().filter(|(_, pair)| *pair == [I(stage), P(b'(')]);
        let Some((at, _)) = calls.next() else { return false; };
        if calls.next().is_some() {
            return false;
        }
        let mut depth = 0;
        let arguments = &tokens[at + 2..];
        let end = arguments.iter().position(|token| match token {
            P(b'(' | b'[' | b'{') => { depth += 1; false }
            P(b')') if depth == 0 => true,
            P(b')' | b']' | b'}') => { depth -= 1; false }
            _ => false,
        });
        end.is_some_and(|end| {
            let expected: Vec<_> = expected.iter().map(|token| match token {
                I("budget") => I(ledger),
                other => *other,
            }).collect();
            arguments[..end].ends_with(&expected)
        })
    })
}

#[test]
fn frame_projection_entries_pass_one_budget_to_each_stage() {
    use Token::{Ident as I, Punct as P};
    let borrow = &[P(b'&'), I("mut"), I("budget")][..];
    let common = [("copy_in", borrow), ("project_staged", borrow), ("derive_new_series_in", borrow)];
    let source = fs::read_to_string(python_src_dir().join("frame_access.rs")).unwrap();
    let source = prod_source(&source);
    let body = source.split_once("fn project(").unwrap().1.split_once("\n    }").unwrap().0;
    assert!(projection_uses_one_budget(body, &common));

    let source = fs::read_to_string(python_src_dir().join("frame_construct.rs")).unwrap();
    let source = prod_source(&source);
    let body = source.split_once("fn from_frame_projection(").unwrap().1.split_once("\n    }").unwrap().0;
    let mut stages = common.to_vec();
    stages.extend([
        ("remask_for_construction", borrow),
        ("try_clone", borrow),
        ("assemble", &[I("budget"), P(b','), I("reservation")][..]),
    ]);
    assert!(projection_uses_one_budget(body, &stages));
}

#[test]
fn projection_gate_rejects_a_separate_ledger_at_each_stage() {
    use Token::{Ident as I, Punct as P};
    let borrow = &[P(b'&'), I("mut"), I("budget")][..];
    let stages = [("copy_in", borrow), ("project_staged", borrow), ("derive_new_series_in", borrow)];
    let valid = "let mut budget = MemoryBudget::host_default();
        source.copy_in(&mut budget)?;
        next.project_staged(list, None, &mut budget)?;
        next.derive_new_series_in(data, TfDerivation::Project, &mut budget)?;";
    assert!(projection_uses_one_budget(valid, &stages));
    let renamed = valid.replace("mut budget", "mut room").replace("host_default()", "host_default
()");
    assert!(projection_uses_one_budget(&renamed, &stages));
    let second = valid.replace("next.project_staged", "let more = MemoryBudget::host_default(); next.project_staged");
    assert!(!projection_uses_one_budget(&second, &stages));
    let shadow = valid.replace("next.project_staged", "let mut budget = other; next.project_staged");
    assert!(!projection_uses_one_budget(&shadow, &stages));
    for (stage, _) in stages {
        let (before, after) = valid.split_once(stage).unwrap();
        let invalid = format!("{before}{stage}{}", after.replacen("&mut budget", "&mut other", 1));
        assert!(!projection_uses_one_budget(&invalid, &stages));
    }
}
