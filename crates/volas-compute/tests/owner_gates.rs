use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{check_duplicate_policy_or_clock_tables, collect_rs_files, is_test_file, prod_source, tokenize_rust, Token};
use volas_compute::indicators::{self, IchimokuLine, MikeLine};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Column, MemoryBudget, NanPolicy, ReductionOptions, VolasError};
use volas_compute::IndicatorOptions;

fn check_local_float_key_definitions(rel: &str, source: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let stripped = prod_source(source);
    for (idx, line) in stripped.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") { continue; }
        if trimmed.contains("fn value_key(") || trimmed.contains("fn float_key(") {
            violations.push(format!("{rel}:{}: local float key definition: {trimmed}", idx + 1));
        }
    }
    violations
}

#[test]
fn prod_source_strips_only_cfg_test_items_and_preserves_trailing_prod_code() {
    let src = r#"
fn before() {}

#[cfg(test)]
mod tests {
    fn value_key(x: f64) -> u64 { x.to_bits() }
}

fn value_key(x: f64) -> u64 { x.to_bits() }

#[cfg(test)]
mod external_tests;

fn float_key(x: f64) -> u64 { x.to_bits() }
"#;
    let found = check_local_float_key_definitions("synthetic.rs", src);
    assert_eq!(found.len(), 2, "expected trailing prod functions to be scanned, got: {found:?}");
}

#[test]
fn prod_source_shared_lexeme_and_signature_sample_set() {
    let src = r###"
pub fn before<'a>(s: &'a str) -> char { '{' }

#[cfg(test)]
mod tests {
    // { unmatched open brace in line comment
    /* { unmatched open brace in /* nested */ block comment */
    fn lexemes<'a, 'b>(s: &'a str, t: &'b str) -> [char; 4] {
        let _open = '{';
        let _raw = r#"{ unmatched open brace in raw string"#;
        let _ = fn_leak_a();
        ['{', '\'', '\\', '\u{7d}']
    }
}

#[cfg(test)]
fn f() -> [u8; 3] {
    let _ = fn_leak_b();
    [1, 2, 3]
}

#[cfg(test)]
mod external_tests;

pub fn after<'a>(s: &'a str) -> char { '}' }
"###;
    let stripped = prod_source(src);
    assert!(stripped.contains("pub fn before<'a>"), "before missing:\n{stripped}");
    assert!(stripped.contains("pub fn after<'a>"), "after missing:\n{stripped}");
    assert!(!stripped.contains("fn_leak_a"), "mod tests leaked:\n{stripped}");
    assert!(!stripped.contains("fn_leak_b"), "cfg(test) fn returning [u8; 3] leaked:\n{stripped}");
    assert!(!stripped.contains("external_tests"), "cfg(test) mod; leaked:\n{stripped}");
    assert_eq!(stripped.matches('\n').count(), src.matches('\n').count(), "line count drifted");
}

#[test]
fn no_duplicate_nan_policy_or_clock_encoding_tables() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&dir, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) { continue; }
        let rel = path.strip_prefix(&dir).unwrap_or(&path).display().to_string();
        let content = fs::read_to_string(&path).expect("read source");
        violations.extend(check_duplicate_policy_or_clock_tables(&rel, &content));
    }
    assert!(violations.is_empty(), "duplicate encoding table violations:\n{}", violations.join("\n"));
}

#[test]
fn encoding_table_gate_catches_literal_maps() {
    let bad = r#"
        let a = match p { NanPolicy::Propagate => 0, NanPolicy::Omit => 1, NanPolicy::Raise => 2 };
        let b = match s { "propagate" => NanPolicy::Propagate, _ => NanPolicy::Omit };
        let c = match ck { Clock::Observations => 0.0, Clock::Positions => 1.0 };
    "#;
    let found = check_duplicate_policy_or_clock_tables("synthetic.rs", bad);
    assert_eq!(found.len(), 3, "expected gate to flag all 3 encoding tables, got: {found:?}");
}

#[test]
fn compute_reuses_core_float_key() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&dir, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) { continue; }
        let rel = path.strip_prefix(&dir).unwrap_or(&path).display().to_string();
        let content = fs::read_to_string(&path).expect("read source");
        violations.extend(check_local_float_key_definitions(&rel, &content));
    }
    assert!(violations.is_empty(), "local float key violations:\n{}", violations.join("\n"));
}

#[test]
fn float_key_gate_catches_local_definition() {
    let bad = "fn value_key(x: f64) -> u64 { x.to_bits() }";
    let found = check_local_float_key_definitions("synthetic.rs", bad);
    assert_eq!(found.len(), 1, "expected gate to flag local value_key, got: {found:?}");
}

fn pivot_doc_comment(source: &str) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let fn_idx = lines.iter().position(|line| line.trim_start().starts_with("pub fn pivot("))?;
    let mut i = fn_idx;
    while i > 0 && lines[i - 1].trim_start().starts_with("#[") {
        i -= 1;
    }
    let end = i;
    while i > 0 && lines[i - 1].trim_start().starts_with("///") {
        i -= 1;
    }
    (i < end).then(|| lines[i..end].join("\n"))
}

fn check_pivot_doc_comment(source: &str) -> Vec<String> {
    let Some(doc) = pivot_doc_comment(source) else {
        return vec!["missing /// doc comment on pub fn pivot".into()];
    };
    let mut violations = Vec::new();
    if doc.contains("non-causal") {
        violations.push("pivot doc comment must not claim non-causal".into());
    }
    if !doc.contains("causal") {
        violations.push("pivot doc comment must describe causal confirmation".into());
    }
    if !doc.contains("back-fill") {
        violations.push("pivot doc comment must explain no back-fill".into());
    }
    violations
}

#[test]
fn pivot_doc_comment_describes_causal_confirmation() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/indicators/row_entries.rs");
    let content = fs::read_to_string(&path).expect("read row_entries.rs");
    let violations = check_pivot_doc_comment(&content);
    assert!(violations.is_empty(), "pivot doc violations:\n{}", violations.join("\n"));

    let bad = "/// non-causal pivot.\npub fn pivot() {}";
    assert!(!check_pivot_doc_comment(bad).is_empty(), "expected gate to flag non-causal doc comment");
}

#[test]
fn repeat_column_entry_matches_expected_truths_and_enforces_memory_budget() {
    let truths = vec![Some(true), Some(true), None, Some(true), Some(false), Some(true), Some(true)];
    let bool_col = Column::bool_from_options(truths);
    let cases: &[(usize, &[Option<bool>])] = &[
        (0, &[None, None, None, None, None, None, None]),
        (1, &[Some(true), Some(true), None, Some(true), Some(false), Some(true), Some(true)]),
        (2, &[None, Some(true), None, None, Some(false), Some(false), Some(true)]),
        (3, &[None, None, None, None, Some(false), Some(false), Some(false)]),
    ];
    for &(period, expected) in cases {
        let mut budget = MemoryBudget::with_cap(None);
        let actual = indicators::repeat(&bool_col, period, &mut budget).expect("repeat bool");
        let values = actual.as_bool().expect("bool output");
        assert_eq!(actual.len(), expected.len());
        for (row, exp) in expected.iter().enumerate() {
            let got = actual.is_valid(row).then_some(values[row]);
            assert_eq!(got, *exp, "period={period} row={row}");
        }
    }

    let ints = Column::i64(vec![1, 2, 0, 3, 4]);
    let mut budget = MemoryBudget::with_cap(None);
    let actual = indicators::repeat(&ints, 2, &mut budget).expect("repeat i64");
    let expected = [None, Some(true), Some(false), Some(false), Some(true)];
    let values = actual.as_bool().expect("bool output");
    for (row, exp) in expected.iter().enumerate() {
        assert_eq!(actual.is_valid(row).then_some(values[row]), *exp, "i64 row={row}");
    }

    let floats = Column::f64_with(
        vec![f64::NAN, f64::INFINITY, -0.0, 1.0, 0.0, 2.0],
        volas_core::Validity::from_valid_iter(6, [true, true, true, true, false, true]).unwrap(),
    ).unwrap();
    let mut budget = MemoryBudget::with_cap(None);
    let actual = indicators::repeat(&floats, 1, &mut budget).expect("repeat f64");
    let values = actual.as_bool().expect("bool output");
    for (row, &val) in values.iter().enumerate() {
        assert_eq!(actual.is_valid(row).then_some(val), floats.truth_at(row), "f64 row={row}");
    }

    let mut tight = MemoryBudget::with_cap(Some(0));
    let err = indicators::repeat(&bool_col, 2, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0);
}

#[test]
fn mike_and_ichimoku_senkou_enforce_workspace_budget() {
    let n = 64;
    let high = Column::f64((0..n).map(|i| 105.0 + i as f64).collect());
    let low = Column::f64((0..n).map(|i| 95.0 + i as f64).collect());
    let close = Column::f64((0..n).map(|i| 100.0 + i as f64).collect());
    let options = IndicatorOptions::default();

    for line in [MikeLine::WeakR, MikeLine::MidR, MikeLine::StrongR] {
        let mut tight = MemoryBudget::with_cap(Some((n * 8) as u64));
        let err = indicators::mike(&high, &low, &close, 5, line, 0, options, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "mike {line:?}: expected Memory error, got {err:?}");
        assert_eq!(tight.committed(), 0);

        let mut ok_budget = MemoryBudget::with_cap(None);
        let col = indicators::mike(&high, &low, &close, 5, line, 0, options, &mut ok_budget).expect("mike ok");
        assert_eq!(col.len(), n);
    }

    for line in [IchimokuLine::SenkouA, IchimokuLine::SenkouB] {
        let mut tight = MemoryBudget::with_cap(Some((n * 8) as u64));
        let err = indicators::ichimoku(&high, &low, &close, 9, 26, 52, line, 0, options, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "ichimoku {line:?}: expected Memory error, got {err:?}");
        assert_eq!(tight.committed(), 0);

        let mut ok_budget = MemoryBudget::with_cap(None);
        let col = indicators::ichimoku(&high, &low, &close, 9, 26, 52, line, 0, options, &mut ok_budget)
            .expect("ichimoku ok");
        assert_eq!(col.len(), n);
    }
}

#[test]
fn mfi_dense_path_respects_budget_through_value_sink() {
    let n = 32;
    let high_v: Vec<f64> = (0..n).map(|i| 102.0 + (i as f64 * 0.3).sin()).collect();
    let low_v: Vec<f64> = (0..n).map(|i| 98.0 + (i as f64 * 0.3).sin()).collect();
    let close_v: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.3).cos()).collect();
    let vol_v: Vec<f64> = (0..n).map(|i| 1000.0 + i as f64 * 10.0).collect();

    let high = Column::f64(high_v);
    let low = Column::f64(low_v);
    let close = Column::f64(close_v);
    let volume = Column::f64(vol_v);

    let mut tight = MemoryBudget::with_cap(Some(0));
    let err = indicators::mfi(&high, &low, &close, &volume, 5, 0, IndicatorOptions::default(), &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0);

    let mut ok_budget = MemoryBudget::with_cap(None);
    let col = indicators::mfi(&high, &low, &close, &volume, 5, 0, IndicatorOptions::default(), &mut ok_budget)
        .expect("mfi ok");
    assert_eq!(col.len(), n);
    for row in 0..5 { assert!(!col.is_valid(row), "expected warmup NA at row {row}"); }
    for row in 5..n {
        assert!(col.is_valid(row), "expected valid MFI at row {row}");
        let v = col.get_f64(row);
        assert!((0.0..=100.0).contains(&v), "MFI out of range at row {row}: {v}");
    }
}

#[test]
fn adosc_raise_reports_canonical_indicator_input_row_error() {
    let high = Column::f64(vec![2.0, 2.0, 2.0, 2.0]);
    let low = Column::f64(vec![1.0, 1.0, 1.0, 1.0]);
    let close = Column::f64(vec![2.0, 1.0, 1.5, 1.5]);
    let volume = Column::f64(vec![f64::INFINITY, f64::INFINITY, 1.0, 1.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise,..IndicatorOptions::default() };
    let mut budget = MemoryBudget::with_cap(None);
    let err = indicators::adosc(&high, &low, &close, &volume, 2, 3, options, &mut budget).unwrap_err();
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg == "NaN in an indicator input at row 1"),
        "expected canonical row error, got {err:?}",
    );
}

#[test]
fn window_nunique_canonicalizes_distinct_nan_payloads() {
    let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);
    let col = Column::f64(vec![nan_a, nan_b, 1.0]);
    let request = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: false,
        metric: WindowMetric::Nunique,
        options: ReductionOptions { skipna: true, min_count: 1, nan_policy: NanPolicy::Propagate },
    };
    let mut budget = MemoryBudget::with_cap(None);
    let out = request.run(&col, None, &mut budget).expect("nunique");
    assert_eq!(out.as_i64().expect("i64 output"), &[1, 1, 2]);
}

#[test]
fn asm_baseline_gates_probe_ma_and_probe_ema() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/asm_baseline.txt");
    let baseline = fs::read_to_string(&path).expect("read scripts/asm_baseline.txt");
    for probe in ["probe_ma", "probe_ema"] {
        assert!(baseline.lines().any(|line| {
            let mut fields = line.split_whitespace();
            fields.next() == Some(probe) && fields.next() == Some("exact")
                && fields.next().and_then(|count| count.parse::<usize>().ok()).is_some_and(|count| count > 0)
                && fields.next().is_none()
        }), "missing assembly gate {probe}");
    }
}

#[test]
fn sma_value_sink_has_a_production_assembly_gate() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/hot_asm_inventory.txt");
    let inventory = fs::read_to_string(&path).expect("read scripts/hot_asm_inventory.txt");
    assert!(inventory.lines().any(|line| {
        let mut fields = line.split('|');
        fields.next() == Some("volas-compute") && fields.next() == Some("sma_value_kernel")
            && fields.next() == Some("max")
    }));
}

fn skip_balanced(tokens: &[(usize, Token<'_>)], start: usize, open: u8, close: u8) -> usize {
    let mut depth = 0usize;
    let mut i = start;
    while i < tokens.len() {
        match tokens[i].1 {
            Token::Punct(b) if b == open => depth += 1,
            Token::Punct(b) if b == close => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    tokens.len()
}

fn cfg_attr_mentions_positive_test(tokens: &[(usize, Token<'_>)], attr_start: usize, attr_end: usize) -> bool {
    if tokens.get(attr_start + 2).map(|(_, t)| *t) != Some(Token::Ident("cfg")) {
        return false;
    }
    let mut not_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut not_exit_depth = Vec::new();
    let mut i = attr_start + 3;
    while i < attr_end {
        match tokens[i].1 {
            Token::Ident("not") if tokens.get(i + 1).map(|(_, t)| *t) == Some(Token::Punct(b'(')) => {
                not_exit_depth.push(paren_depth);
                not_depth += 1;
                paren_depth += 1;
                i += 2;
                continue;
            }
            Token::Punct(b'(') => paren_depth += 1,
            Token::Punct(b')') => {
                paren_depth = paren_depth.saturating_sub(1);
                if not_exit_depth.last() == Some(&paren_depth) {
                    not_exit_depth.pop();
                    not_depth = not_depth.saturating_sub(1);
                }
            }
            Token::Ident("test") if not_depth == 0 => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

fn check_no_cfg_test_fn_outside_test_modules(rel: &str, source: &str) -> Vec<String> {
    let tokens = tokenize_rust(source);
    let mut violations = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].1 == Token::Punct(b'#')
            && tokens.get(i + 1).map(|(_, t)| *t) == Some(Token::Punct(b'['))
        {
            let attr_line = tokens[i].0;
            let attr_end = skip_balanced(&tokens, i + 1, b'[', b']');
            if !cfg_attr_mentions_positive_test(&tokens, i, attr_end) {
                i = attr_end;
                continue;
            }
            // Advance past chained attributes on the same item.
            let mut j = attr_end;
            while j + 1 < tokens.len()
                && tokens[j].1 == Token::Punct(b'#')
                && tokens[j + 1].1 == Token::Punct(b'[')
            {
                j = skip_balanced(&tokens, j + 1, b'[', b']');
            }
            // Skip visibility (`pub`, `pub(...)`) and fn qualifiers.
            while j < tokens.len() {
                match tokens[j].1 {
                    Token::Ident("pub") => {
                        j += 1;
                        if tokens.get(j).map(|(_, t)| *t) == Some(Token::Punct(b'(')) {
                            j = skip_balanced(&tokens, j, b'(', b')');
                        }
                    }
                    Token::Ident("const" | "unsafe" | "async" | "extern") => j += 1,
                    _ => break,
                }
            }
            match tokens.get(j).map(|(_, t)| *t) {
                Some(Token::Ident("mod")) => {
                    let mut k = j + 1;
                    while k < tokens.len() {
                        match tokens[k].1 {
                            Token::Punct(b';') => {
                                k += 1;
                                break;
                            }
                            Token::Punct(b'{') => {
                                k = skip_balanced(&tokens, k, b'{', b'}');
                                break;
                            }
                            _ => k += 1,
                        }
                    }
                    i = k;
                    continue;
                }
                Some(Token::Ident("fn")) => {
                    let name = match tokens.get(j + 1).map(|(_, t)| *t) {
                        Some(Token::Ident(n)) => n,
                        _ => "<anonymous>",
                    };
                    violations.push(format!(
                        "{rel}:{attr_line}: #[cfg(test)] fn `{name}` declared outside a test module"
                    ));
                    i = j + 1;
                    continue;
                }
                Some(Token::Ident("impl")) => {
                    let mut k = j + 1;
                    while k < tokens.len() && tokens[k].1 != Token::Punct(b'{') {
                        k += 1;
                    }
                    let block_end = skip_balanced(&tokens, k, b'{', b'}');
                    for idx in k..block_end {
                        if tokens[idx].1 == Token::Ident("fn") {
                            let name = match tokens.get(idx + 1).map(|(_, t)| *t) {
                                Some(Token::Ident(n)) => n,
                                _ => "<anonymous>",
                            };
                            violations.push(format!(
                                "{rel}:{attr_line}: #[cfg(test)] impl declares fn `{name}` outside a test module"
                            ));
                        }
                    }
                    i = block_end;
                    continue;
                }
                _ => {
                    // Check macro blocks like `#[cfg(test)] fma_dispatch! { fn ... }`.
                    let mut k = j;
                    while k < tokens.len()
                        && !matches!(tokens[k].1, Token::Punct(b'!' | b';' | b'{'))
                    {
                        k += 1;
                    }
                    if tokens.get(k).map(|(_, t)| *t) == Some(Token::Punct(b'!'))
                        && tokens.get(k + 1).map(|(_, t)| *t) == Some(Token::Punct(b'{'))
                    {
                        let block_end = skip_balanced(&tokens, k + 1, b'{', b'}');
                        for idx in (k + 1)..block_end {
                            if tokens[idx].1 == Token::Ident("fn") {
                                let name = match tokens.get(idx + 1).map(|(_, t)| *t) {
                                    Some(Token::Ident(n)) => n,
                                    _ => "<anonymous>",
                                };
                                violations.push(format!(
                                    "{rel}:{attr_line}: #[cfg(test)] macro declares fn `{name}` outside a test module"
                                ));
                            }
                        }
                        i = block_end;
                        continue;
                    }
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    violations
}

#[test]
fn production_sources_declare_no_cfg_test_functions_outside_test_modules() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "window_edge_contracts.rs" {
            continue;
        }
        if is_test_file(&path) || rel == "raw/read_work.rs" || rel.starts_with("window_work") || rel == "window_edge_contracts.rs" {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read production source");
        violations.extend(check_no_cfg_test_fn_outside_test_modules(&rel, &source));
    }
    assert!(
        violations.is_empty(),
        "production source files under volas-compute/src must not declare #[cfg(test)] functions outside test modules:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_unbudgeted_csum_helpers_in_production_compute_source() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "window_edge_contracts.rs" {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read production source");
        let stripped = prod_source(&source);
        for (idx, line) in stripped.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for pat in ["Csum::of(", "Csum::of_rows(", "Csum::settle("] {
                if trimmed.contains(pat) {
                    violations.push(format!(
                        "{rel}:{}: unbudgeted `{pat}` must use budgeted `Csum::try_*`: {trimmed}",
                        idx + 1
                    ));
                }
            }
            if let Some(pos) = trimmed.find("SpillBudget::new(") {
                let rest = &trimmed[pos + "SpillBudget::new(".len()..];
                if rest.as_bytes().first().is_some_and(|b| (b'1'..=b'9').contains(b)) {
                    violations.push(format!(
                        "{rel}:{}: positive local `SpillBudget::new(...)` bypasses caller budget: {trimmed}",
                        idx + 1
                    ));
                }
            }
        }
        // Reject `Csum::try_of` / `Csum::try_of_rows` / `Csum::try_settle` passed `None`
        // as the spill budget (including multi-line call expressions).
        for pat in ["Csum::try_of(", "Csum::try_of_rows(", "Csum::try_settle("] {
            let mut cursor = 0usize;
            while let Some(rel_pos) = stripped[cursor..].find(pat) {
                let start = cursor + rel_pos;
                let line_no = stripped[..start].bytes().filter(|&b| b == b'\n').count() + 1;
                let call_open = start + pat.len() - 1;
                let mut depth = 0usize;
                let mut end = stripped.len();
                for (off, ch) in stripped[call_open..].char_indices() {
                    match ch {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                end = call_open + off + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let call = &stripped[start..end];
                let compact: String = call.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.ends_with(",None)") || compact.contains(",None,") {
                    violations.push(format!(
                        "{rel}:{line_no}: unbudgeted `{pat}.., None)` must pass caller `&SpillBudget`"
                    ));
                }
                cursor = end;
            }
        }
    }
    assert!(
        violations.is_empty(),
        "production volas-compute sources must route exact sums through budgeted Csum::try_* with caller SpillBudget:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_obs_window_in_production_compute_source() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "window_edge_contracts.rs" {
            continue;
        }
        if rel.contains("obs_window") {
            violations.push(format!("{rel}: dead `obs_window` file must not exist"));
        }
        let source = fs::read_to_string(&path).expect("read source");
        for (idx, line) in source.lines().enumerate() {
            if line.contains("obs_window") || line.contains("ObsWindow") {
                violations.push(format!(
                    "{rel}:{}: dead `obs_window` reference in volas-compute/src/: {}",
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "volas-compute/src/ must not contain dead obs_window code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_duplicate_nan_input_error_literals_in_production_compute_source() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "window_edge_contracts.rs" {
            continue;
        }
        if rel == "missing.rs" {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read production source");
        let stripped = prod_source(&source);
        for (idx, line) in stripped.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("\"NaN in ") {
                violations.push(format!(
                    "{rel}:{}: duplicate NaN-Raise error literal must route through missing::nan_input_error_at_row: {trimmed}",
                    idx + 1
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "production volas-compute sources must route NaN-Raise errors through missing::nan_input_error_at_row:\n{}",
        violations.join("\n")
    );
}

#[test]
fn state_words_never_calls_admit_host() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/state_words.rs");
    let source = fs::read_to_string(&path).expect("read state_words.rs");
    let stripped = prod_source(&source);
    let violations: Vec<String> = stripped
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                return None;
            }
            if trimmed.contains("admit_host") {
                Some(format!("state_words.rs:{}: {trimmed}", idx + 1))
            } else {
                None
            }
        })
        .collect();
    assert!(
        violations.is_empty(),
        "state_words.rs production code must never call StateWorkspace::admit_host:\n{}",
        violations.join("\n")
    );
}

#[test]
fn certified_comoment_is_sole_windowed_moment_owner() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "window_edge_contracts.rs" {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read production source");
        let stripped = prod_source(&source);
        for (idx, line) in stripped.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("comoment(") && !trimmed.contains("certified_comoment(") {
                violations.push(format!(
                    "{rel}:{}: uncertified `comoment(` call must route through `certified_comoment`: {trimmed}",
                    idx + 1
                ));
            }
        }
    }
    for required in [
        "window.rs",
        "window/sliding_reduction.rs",
        "resume/ring/projection.rs",
        "raw/kernels/dispersion.rs",
    ] {
        let source = fs::read_to_string(src_root.join(required)).expect("read moment consumer");
        assert!(
            prod_source(&source).contains("certified_comoment("),
            "{required} must route second-moment fast readouts through certified_comoment"
        );
    }
    assert!(
        violations.is_empty(),
        "all windowed second-moment fast paths must route through certified_comoment:\n{}",
        violations.join("\n")
    );
}

#[test]
fn volatility_activity_uses_single_readset_transition() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let source = fs::read_to_string(src_root.join("resume/volatility.rs")).expect("read volatility.rs");
    let stripped = prod_source(&source);
    assert!(
        !stripped.contains("immediate_nan") && !stripped.contains("defer_poison"),
        "resume/volatility.rs must not reintroduce hand-written immediate_nan/defer_poison rules"
    );
    assert!(
        stripped.contains("reads_current_close("),
        "resume/volatility.rs must determine row NaN poisoning via VolatilityCodec::reads_current_close"
    );
}
