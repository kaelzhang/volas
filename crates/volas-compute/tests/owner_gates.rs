use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{check_duplicate_policy_or_clock_tables, prod_source, production_rs_files, tokenize_rust, Token};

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
    let files = production_rs_files(&dir);
    let mut violations = Vec::new();
    for path in files {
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
    let files = production_rs_files(&dir);
    let mut violations = Vec::new();
    for path in files {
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
    let files = production_rs_files(&src_root);
    let mut violations = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if matches!(rel.as_str(), "raw/read_work.rs" | "window_work.rs" | "window_edge_contracts.rs")
            || rel.starts_with("window_work/")
        {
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

fn matches_tokens(tokens: &[(usize, Token<'_>)], pattern: &[Token<'_>]) -> bool {
    tokens.len() >= pattern.len() && tokens.iter().zip(pattern).all(|((_, a), b)| a == b)
}

fn discards_parameter(tokens: &[(usize, Token<'_>)], start: usize, name: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let before = &tokens[..start];
    let Some(fun) = before.windows(2).rposition(|pair| matches!(pair, [(_, I("fn")), (_, I(_))]))
    else { return false; };
    let Some(mut cursor) = before[fun + 2..].iter().position(|(_, token)| matches!(token, P(b'(' | b'<' | b'[')))
        .map(|offset| fun + 2 + offset)
    else { return false; };
    while cursor < start && tokens[cursor].1 != P(b'(') {
        cursor = match tokens[cursor].1 {
            P(b'<') => skip_balanced(tokens, cursor, b'<', b'>'),
            P(b'[') => skip_balanced(tokens, cursor, b'[', b']'),
            _ => cursor + 1,
        };
    }
    if cursor >= start { return false; }
    let end = skip_balanced(tokens, cursor, b'(', b')');
    if end > start { return false; }
    let params = &tokens[cursor + 1..end];
    if name == "self" && params.iter().any(|(_, token)| *token == I("self")) {
        return true;
    }
    params.windows(2).any(|pair| matches_tokens(pair, &[I(name), P(b':')]))
}

fn inline_spill_has_fixed_extent(rel: &str, tokens: &[(usize, Token<'_>)], call: usize) -> bool {
    use Token::{Ident as I, Punct as P};
    let Some(fun) = tokens[..call].windows(2).rposition(|pair| matches!(pair, [(_, I("fn")), (_, I(_))]))
    else { return false; };
    let extent = match (rel, tokens[fun + 1].1) {
        ("raw/indicators/trend/ma.rs", I("symmetric_four_mean_wide")) =>
            &[P(b'['), I("f64"), P(b';'), P(b'4'), P(b']')][..],
        ("raw/indicators/momentum/ultosc.rs", I("wide_weighted_average_ratio_product")) =>
            &[P(b')'), P(b';'), P(b'3'), P(b']')][..],
        ("raw/indicators/stochastic.rs", I("stoch_d_sma_fused")) =>
            &[I("StreamMean"), P(b':'), P(b':'), P(b'<'), P(b'3'), P(b'>')][..],
        ("raw/indicators/candles/precision.rs", I("candle_mean_inline")) =>
            &[P(b'['), I("Wide"), P(b';'), P(b'1'), P(b'0'), P(b']')][..],
        _ => return false,
    };
    let Some(offset) = tokens[fun..call].iter().position(|(_, token)| *token == P(b'{'))
    else { return false; };
    let end = skip_balanced(tokens, fun + offset, b'{', b'}');
    call < end && tokens[fun..end].windows(extent.len()).any(|part| matches_tokens(part, extent))
}

fn has_top_level_none(tokens: &[(usize, Token<'_>)]) -> bool {
    use Token::{Ident as I, Punct as P};
    let end = skip_balanced(tokens, 0, b'(', b')').saturating_sub(1);
    let mut start = 1;
    let mut cursor = 1;
    while cursor <= end {
        match tokens[cursor].1 {
            P(b'(') => cursor = skip_balanced(tokens, cursor, b'(', b')'),
            P(b'[') => cursor = skip_balanced(tokens, cursor, b'[', b']'),
            P(b'{') => cursor = skip_balanced(tokens, cursor, b'{', b'}'),
            P(b',' | b')') => {
                if matches!(tokens.get(start..cursor), Some([(_, I("None"))])) {
                    return true;
                }
                start = cursor + 1;
                cursor += 1;
            }
            _ => cursor += 1,
        }
    }
    false
}

fn check_compute_admission_owners(rel: &str, source: &str) -> Vec<String> {
    use Token::{Ident as I, Punct as P};
    let tokens = tokenize_rust(source);
    let mut violations = Vec::new();
    for (i, &(line, token)) in tokens.iter().enumerate() {
        let rest = &tokens[i..];
        let rule = match token {
            I("Csum") if matches!(rest.get(1..5), Some([
                (_, P(b':')), (_, P(b':')), (_, I("of" | "of_rows" | "settle")), (_, P(b'(')),
            ])) => "Csum must use its budgeted try_* entry",
            I("Csum") if matches!(rest.get(1..5), Some([
                (_, P(b':')), (_, P(b':')), (_, I("try_of" | "try_of_rows" | "try_settle")), (_, P(b'(')),
            ])) && has_top_level_none(&rest[4..]) => "Csum requires a caller spill capability",
            I("SpillBudget") if rel != "admission.rs" && matches_tokens(rest, &[I("SpillBudget"), P(b':'), P(b':'), I("new")]) => {
                if matches_tokens(&rest[4..], &[P(b'('), P(b'0'), P(b')')])
                    && inline_spill_has_fixed_extent(rel, &tokens, i)
                {
                    continue;
                }
                "spill construction belongs to admission::admit_wide_spill"
            }
            I("remaining_for") if matches_tokens(rest, &[I("remaining_for"), P(b'(')]) => {
                let end = skip_balanced(rest, 1, b'(', b')');
                if !matches_tokens(&rest[end..], &[P(b'.'), I("unwrap_or"), P(b'('), P(b'0'), P(b')')]) {
                    continue;
                }
                "workspace admission errors must propagate"
            }
            I("is_multiple_of") if matches_tokens(rest, &[I("is_multiple_of"), P(b'(')]) => {
                let end = skip_balanced(rest, 1, b'(', b')');
                if !rest[2..end].iter().any(|(_, t)| *t == I("period")) { continue; }
                "rolling recovery must not periodically rescan whole windows"
            }
            I("let") if matches_tokens(rest, &[I("let"), I("_"), P(b'=')]) => {
                let Some(&[(_, I(name)), (_, P(b';'))]) = rest.get(3..5) else { continue; };
                if !discards_parameter(&tokens, i, name) { continue; }
                "remove unused parameters from the function and its callers"
            }
            I("fn") if rel != "missing.rs" && matches_tokens(rest, &[I("fn"), I("same_len")]) =>
                "indicator shape checks belong to missing::same_len",
            I("raw") if rel == "missing.rs" && matches_tokens(rest, &[I("raw"), P(b':'), P(b':'), I("indicators")]) =>
                "missing-data policy must not depend on indicator kernels",
            _ => continue,
        };
        violations.push(format!("{rel}:{line}: {rule}"));
    }
    for (pos, _) in source.match_indices(".expect") {
        let rest = &source[pos + ".expect".len()..];
        let line_start = source[..pos].rfind('\n').map_or(0, |index| index + 1);
        if !source[line_start..pos].trim_start().starts_with("//")
            && rest.trim_start().strip_prefix('(').is_some_and(|arg| {
                arg.trim_start().starts_with("\"recursive stage never spills\"")
            })
        {
            let line = source[..pos].bytes().filter(|&byte| byte == b'\n').count() + 1;
            violations.push(format!("{rel}:{line}: recursive stages must propagate spill exhaustion"));
        }
    }
    violations.extend(prod_source::capacity_error_violations(rel, source));
    violations
}

#[test]
fn admission_gates_catch_discarded_parameters_and_spill_bypasses() {
    let source = prod_source(r#"
fn advance(input: &[f64], period: usize) {
    let _ = input;
    let local = 1;
    let _ = local;
    let spill = SpillBudget :: new(0);
    let headroom = workspace.remaining_for(1, 0)
        .unwrap_or(0);
    let value = stage.step().expect("recursive stage never spills");
    let overflow = VolasError::Memory(
        "window capacity overflows".into());
    let periodic = index.is_multiple_of(period);
}
#[cfg(test)]
mod tests {
    fn helper(input: usize) { let _ = input; }
}
"#);
    let violations = check_compute_admission_owners("example.rs", &source);
    assert_eq!(violations.len(), 6, "{violations:?}");
    assert!(violations.iter().any(|entry| entry.contains("capacity overflow")));
}

#[test]
fn cumulative_sum_gate_rejects_unbudgeted_calls() {
    let source = "fn run() { Csum :: of(x); Csum::of_rows(rows); Csum :: settle (x); Csum::try_settle(x, spill); }";
    assert_eq!(check_compute_admission_owners("example.rs", source).len(), 3);
}

#[test]
fn cumulative_sum_gate_reads_qualified_calls_and_top_level_arguments() {
    let source = r#"
        fn run() {
            exact :: Csum :: try_of (rows, None);
            Csum :: try_of_rows (
                rows.map(|row| convert(row, Some(1))),
                None,
            );
            Csum :: try_settle(words, None, |items| update(items));
            Csum :: try_of(rows.map(|row| test(row, None)), Some(budget));
            Csum :: try_settle(words, Some(budget), |items| update(items, None));
        }
    "#;
    let violations = check_compute_admission_owners("example.rs", source);
    assert_eq!(violations.len(), 3, "{violations:?}");
}

#[test]
fn compute_uses_shared_admission_and_capacity_owners() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = production_rs_files(&src_root);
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
        let source = fs::read_to_string(&path).expect("read production source");
        let stripped = prod_source(&source);
        violations.extend(check_compute_admission_owners(&rel, &stripped));

    }
    assert!(
        violations.is_empty(),
        "production compute admission or capacity policy violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_duplicate_nan_input_error_literals_in_production_compute_source() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = production_rs_files(&src_root);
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

fn call_count(source: &str, name: &str) -> usize {
    let stripped = prod_source(source);
    tokenize_rust(&stripped).windows(3).filter(|tokens| {
        matches!(tokens, [(_, preceding), (_, Token::Ident(found)), (_, Token::Punct(b'('))]
            if *preceding != Token::Ident("fn") && *found == name)
    }).count()
}

#[test]
fn owner_gate_recognizes_calls_but_ignores_definitions_and_comments() {
    assert_eq!(call_count("fn run() { codec.reads_current_close(
 seed
); }", "reads_current_close"), 1);
    assert_eq!(call_count("// reads_current_close(seed);
fn reads_current_close(seed: bool) {}", "reads_current_close"), 0);
    assert_eq!(call_count("fn run() { other.reads_close(seed); }", "reads_current_close"), 0);
}

#[test]
fn variance_entries_share_the_certified_readout() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let delegates = [
        ("window.rs", "present_var", "read_certified_variance"),
        ("window/range.rs", "finish_var", "read_variance_statistic"),
        ("window/sliding_reduction.rs", "variance", "read_variance_statistic"),
        ("raw/kernels/dispersion.rs", "read_scaled_deviation", "read_certified_variance"),
        ("raw/kernels/dispersion.rs", "read_variance_statistic", "read_certified_variance"),
        ("raw/kernels/dispersion.rs", "read_certified_mean_std", "read_variance_statistic"),
        ("raw/kernels/dispersion.rs", "rolling_mean_std_each", "read_certified_mean_std"),
        ("resume/ring/projection.rs", "project", "read_variance_statistic"),
        ("resume/ring/projection.rs", "project", "read_certified_mean_std"),
        ("resume/ring/projection.rs", "project", "read_scaled_deviation"),
    ];
    let owners = ["read_certified_variance", "read_variance_statistic", "read_certified_mean_std", "read_scaled_deviation"];
    let mut checked_entries = 0;
    for path in production_rs_files(&src).iter().filter(|path| !path.ends_with("window_edge_contracts.rs")) {
        let file = path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
        let source = fs::read_to_string(path).expect("read moment source");
        let entries = delegates.iter().filter(|(path, _, _)| *path == file);
        for &(_, entry, owner) in entries.clone() {
            assert!(function_delegates(&source, entry, owner), "{file}::{entry} must delegate through {owner}");
            checked_entries += 1;
        }
        assert_eq!(call_count(&source, "comoment"), 0, "{file} must use the certified readout");
        for owner in owners {
            let expected = entries.clone().filter(|(_, _, call)| *call == owner).count();
            assert!(delegates_exactly(&source, owner, expected), "{file} must call {owner} {expected} times");
        }
    }
    assert_eq!(checked_entries, delegates.len(), "every variance entry must be examined");
    let squeeze = fs::read_to_string(src.join("raw/indicators/group_b/squeeze.rs")).expect("read Squeeze variance entry");
    assert!(squeeze_delegates_widths_once(&squeeze));
}

fn delegates_exactly(source: &str, owner: &str, count: usize) -> bool {
    call_count(source, owner) == count
}

#[test]
fn variance_gate_rejects_a_second_delegate_call() {
    let owner = "read_certified_variance";
    let one = "fn present_var() { read_certified_variance(values); }";
    let twice = "fn present_var() { read_certified_variance(values); read_certified_variance(values); }";
    assert!(delegates_exactly(one, owner, 1));
    assert!(function_delegates(twice, "present_var", owner));
    assert!(!delegates_exactly(twice, owner, 1));
    assert!(!delegates_exactly(one, owner, 0));
}

fn squeeze_delegates_widths_once(source: &str) -> bool {
    ["rolling_population_deviation", "try_compare_population_width"]
        .into_iter().all(|call| call_count(source, call) == 1)
}

#[test]
fn variance_gate_rejects_a_bypassed_entry_even_when_its_sibling_delegates() {
    let fixture = "fn present_var(values: Values) { read_certified_variance(values); }
                   fn finish_var(remainder: Values) { reread_window(remainder); }";
    assert!(function_delegates(fixture, "present_var", "read_certified_variance"));
    assert!(!function_delegates(fixture, "finish_var", "read_certified_variance"));
}

#[test]
fn squeeze_width_gate_rejects_a_second_delegate_call() {
    let one = "fn squeeze() { rolling_population_deviation(); ring.try_compare_population_width(); }";
    assert!(squeeze_delegates_widths_once(one));
    for extra in ["rolling_population_deviation", "try_compare_population_width"] {
        assert!(!squeeze_delegates_widths_once(&format!("{one} fn duplicate() {{ {extra}(); }}")));
    }
}

#[test]
fn volatility_transition_uses_the_codec_close_read_set() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/resume/volatility.rs");
    let source = fs::read_to_string(path).expect("read volatility activity");
    let production = prod_source(&source);
    let (_, transition) = production.split_once("fn step_transition(").expect("volatility transition");
    let (transition, _) = transition.split_once("fn admits_width(").expect("next activity method");
    assert!(uses_codec_close_read_set(transition));
}

fn uses_codec_close_read_set(transition: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let tokens = tokenize_rust(transition);
    let Some(start) = tokens.windows(2).position(|pair| matches_tokens(pair, &[I("let"), I("row_reads_nan")]))
    else { return false; };
    let mut after = tokens[start..].splitn(2, |(_, token)| *token == P(b';'));
    let read_set = after.next().unwrap();
    let close_read = [I("codec"), P(b'.'), I("reads_current_close"), P(b'('), I("is_seed"), P(b')'),
        P(b'&'), P(b'&'), I("values"), P(b'['), P(b'2'), P(b']'), P(b'.'), I("is_nan"), P(b'('), P(b')')];
    let poison_guard = [I("if"), P(b'!'), I("codec"), P(b'.'), I("is_memoryless_tr"),
        P(b'('), P(b')'), P(b'&'), P(b'&'), I("row_reads_nan"), P(b'{')];
    read_set.windows(close_read.len()).any(|window| matches_tokens(window, &close_read))
        && after.next().is_some_and(|rest| matches_tokens(rest, &poison_guard))
}

#[test]
fn volatility_read_set_gate_rejects_another_receiver_or_a_modified_guard() {
    let valid = "let row_reads_nan = codec.reads_current_close(is_seed) && values[2].is_nan();
        if !codec.is_memoryless_tr() && row_reads_nan { poison(); }";
    assert!(uses_codec_close_read_set(valid));
    for invalid in [
        valid.replace("codec.reads_current_close", "another.reads_current_close"),
        valid.replace("if !codec", "if ready && !codec"),
        valid.replace("row_reads_nan {", "row_reads_nan && ready {"),
    ] {
        assert!(!uses_codec_close_read_set(&invalid), "{invalid}");
    }
}

fn ppo_storage_paths_share_the_leg_transition(source: &str) -> bool {
    let production = prod_source(source);
    production.split("fn ").any(|item| {
        item.starts_with("preview_words(") && call_count(item, "advance_leg") == 1
    }) && production.split("fn ").any(|item| {
        item.starts_with("preview(") && call_count(item, "advance_leg") == 2
    })
}

#[test]
fn ppo_serving_and_checkpoint_steps_share_recursive_leg_arithmetic() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let path = production_rs_files(&source).into_iter()
        .find(|path| path.ends_with("raw/indicators/trend/stage/ppo.rs"))
        .expect("PPO stage source");
    assert!(ppo_storage_paths_share_the_leg_transition(&fs::read_to_string(path).unwrap()));
    let bypass = r#"
        fn preview_words(state: State) { advance_leg(state); }
        fn preview(candidate: State) {
            if candidate.is_identity() { return advance_leg(candidate); }
            unrelated_step(candidate);
        }
    "#;
    assert!(!ppo_storage_paths_share_the_leg_transition(bypass));
    let shared = bypass.replace("unrelated_step(candidate)", "crate::stage::advance_leg (candidate)");
    assert!(ppo_storage_paths_share_the_leg_transition(&shared));
}

fn function_delegates(source: &str, entry: &str, owner: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let production = prod_source(source);
    let tokens = tokenize_rust(&production);
    tokens.split(|(_, token)| *token == I("fn")).skip(1).any(|function| {
        matches!(function.first(), Some((_, I(name))) if *name == entry)
            && function.windows(2).any(|pair| matches!(pair,
                [(_, I(name)), (_, P(b'('))] if *name == owner))
    })
}

#[test]
fn numeric_windows_delegate_participation_before_projection() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, entry, owner) in [
        ("window/classify.rs", "float_special", "reduction_special"),
        ("window/sliding_reduction.rs", "current", "reduction_special"),
        ("window/ewm.rs", "evaluate", "float_special"),
        ("window/operation.rs", "execute", "float_special"),
        ("resume/ring/projection.rs", "project", "float_special"),
    ] {
        let source = fs::read_to_string(src.join(file)).unwrap();
        assert!(function_delegates(&source, entry, owner), "{file}::{entry} must call {owner}");
    }
    let fixture = "fn evaluate(samples: Samples) { crate::window::classify::float_special(samples) }";
    assert!(function_delegates(fixture, "evaluate", "float_special"));
    assert!(!function_delegates(&fixture.replace("float_special", "mathematical_gate"), "evaluate", "float_special"));
}

#[test]
fn column_admission_precedes_stage_specific_reads() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, entry, owner) in [
        ("missing.rs", "validate_inputs_at", "validate_integer"),
        ("column_kernel/row_input.rs", "joint", "validate_integer"),
        ("column_kernel/batch.rs", "evaluate_projected", "validate_inputs_at"),
        ("resume/pipeline/spec.rs", "validate_inputs", "validate_inputs_at"),
        ("resume/batch.rs", "validate_column_inputs", "validate_inputs_at"),
        ("resume/mavp/covered.rs", "validate", "validate_inputs_at"),
    ] {
        let source = fs::read_to_string(src.join(file)).unwrap();
        assert!(function_delegates(&source, entry, owner), "{file}::{entry} must call {owner}");
    }
    let fixture = "fn validate(values: &[Column]) { validate_lag_only(values); } fn other(v: &[Column]) { validate_inputs_at(v); }";
    assert!(!function_delegates(fixture, "validate", "validate_inputs_at"));
}
