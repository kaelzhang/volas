//! Shared Rust source preprocessor, lexer, and traversal helpers for static
//! ownership gates.
//!
//! Strips every item annotated with `#[cfg(test)]` (balanced `{ ... }` block or
//! top-level `;`-terminated item) while preserving line numbers and leaving
//! subsequent production code intact.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_line_comment(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_block_comment(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 1usize;
    i += 2;
    while i + 1 < bytes.len() && depth > 0 {
        if bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    if depth > 0 {
        bytes.len()
    } else {
        i
    }
}

fn skip_string(bytes: &[u8], mut i: usize) -> usize {
    // Assumes bytes[i] == b'"'
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if bytes[i] == b'"' {
            return i + 1;
        } else {
            i += 1;
        }
    }
    i
}

fn skip_raw_string(bytes: &[u8], i: usize) -> Option<usize> {
    let r_pos = if bytes.get(i) == Some(&b'r') {
        i
    } else if matches!(bytes.get(i), Some(b'b' | b'c')) && bytes.get(i + 1) == Some(&b'r') {
        i + 1
    } else {
        return None;
    };
    if i > 0 && is_ident_continue(bytes[i - 1]) {
        return None;
    }
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while bytes.get(j) == Some(&b'#') {
        hashes += 1;
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if bytes[j] == b'"' {
            let mut k = j + 1;
            let mut count = 0;
            while count < hashes && bytes.get(k) == Some(&b'#') {
                count += 1;
                k += 1;
            }
            if count == hashes {
                return Some(k);
            }
        }
        j += 1;
    }
    Some(bytes.len())
}

fn skip_char_literal(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'\'') {
        return None;
    }
    let mut j = i + 1;
    if j >= bytes.len() {
        return None;
    }
    if bytes[j] == b'\\' {
        j += 2;
        while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' {
            j += 1;
        }
        if bytes.get(j) == Some(&b'\'') {
            return Some(j + 1);
        }
        return None;
    }
    let ch = std::str::from_utf8(&bytes[j..]).ok()?.chars().next()?;
    let after = j + ch.len_utf8();
    if ch != '\'' && ch != '\n' && bytes.get(after) == Some(&b'\'') {
        Some(after + 1)
    } else {
        None
    }
}

fn skip_lexeme(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
        return Some(skip_line_comment(bytes, i));
    }
    if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
        return Some(skip_block_comment(bytes, i));
    }
    if let Some(end) = skip_raw_string(bytes, i) {
        return Some(end);
    }
    if bytes[i] == b'"' {
        return Some(skip_string(bytes, i));
    }
    if let Some(end) = skip_char_literal(bytes, i) {
        return Some(end);
    }
    None
}

fn push_blank_newlines(out: &mut String, slice: &str) {
    for b in slice.bytes() {
        if b == b'\n' {
            out.push('\n');
        }
    }
}

fn is_cfg_test_attr(rest: &str) -> Option<usize> {
    let rest_bytes = rest.as_bytes();
    if !rest.starts_with("#[") {
        return None;
    }
    let mut depth = 1usize;
    let mut k = 2;
    while k < rest_bytes.len() && depth > 0 {
        match rest_bytes[k] {
            b'[' => depth += 1,
            b']' => depth -= 1,
            _ => {}
        }
        k += 1;
    }
    if depth != 0 {
        return None;
    }
    let inner: String = rest[2..k - 1]
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    (inner == "cfg(test)").then_some(k)
}

/// Strip every item annotated with `#[cfg(test)]` (balanced braces or top-level
/// trailing semicolon) while preserving line numbers and leaving production code
/// that appears *after* a mid-file `#[cfg(test)]` item intact.
pub fn prod_source(content: &str) -> String {
    let bytes = content.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;

    while i < n {
        if let Some(end) = skip_lexeme(bytes, i) {
            out.push_str(&content[i..end]);
            i = end;
            continue;
        }
        if let Some(attr_len) = is_cfg_test_attr(&content[i..]) {
            let start = i;
            i += attr_len;
            let mut brace_depth = 0usize;
            let mut bracket_depth = 0usize;
            let mut paren_depth = 0usize;
            let mut saw_brace = false;
            while i < n {
                if let Some(end) = skip_lexeme(bytes, i) {
                    i = end;
                    continue;
                }
                match bytes[i] {
                    b'{' => {
                        saw_brace = true;
                        brace_depth += 1;
                        i += 1;
                    }
                    b'}' => {
                        brace_depth = brace_depth.saturating_sub(1);
                        i += 1;
                        if saw_brace && brace_depth == 0 {
                            break;
                        }
                    }
                    b'[' => {
                        bracket_depth += 1;
                        i += 1;
                    }
                    b']' => {
                        bracket_depth = bracket_depth.saturating_sub(1);
                        i += 1;
                    }
                    b'(' => {
                        paren_depth += 1;
                        i += 1;
                    }
                    b')' => {
                        paren_depth = paren_depth.saturating_sub(1);
                        i += 1;
                    }
                    b';' if !saw_brace && bracket_depth == 0 && paren_depth == 0 => {
                        i += 1;
                        break;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            push_blank_newlines(&mut out, &content[start..i]);
            continue;
        }
        let ch = content[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token<'a> {
    Ident(&'a str),
    Punct(u8),
}

/// The token range inside a named function's matched braces.
pub fn function_body(tokens: &[Token<'_>], name: &str) -> Option<std::ops::Range<usize>> {
    use Token::{Ident, Punct};
    let signature = tokens.windows(2).position(|pair| pair == [Ident("fn"), Ident(name)])? + 2;
    let mut groups = 0;
    let open = tokens[signature..].iter().position(|token| match token {
        Punct(b'(' | b'[') => { groups += 1; false }
        Punct(b')' | b']') => { groups -= 1; false }
        Punct(b'{' | b';') => groups == 0,
        _ => false,
    })? + signature;
    if tokens[open] != Punct(b'{') {
        return None;
    }
    let start = open + 1;
    let mut depth = 0;
    let end = tokens[start..].iter().position(|token| match token {
        Punct(b'{') => { depth += 1; false }
        Punct(b'}') if depth == 0 => true,
        Punct(b'}') => { depth -= 1; false }
        _ => false,
    })? + start;
    Some(start..end)
}

pub fn tokenize_rust(source: &str) -> Vec<(usize, Token<'_>)> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::new();
    let mut line = 1usize;
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i = skip_line_comment(bytes, i);
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let end = skip_block_comment(bytes, i);
            line += bytes[i..end].iter().filter(|&&b| b == b'\n').count();
            i = end;
            continue;
        }
        if let Some(end) = skip_raw_string(bytes, i) {
            line += bytes[i..end].iter().filter(|&&b| b == b'\n').count();
            i = end;
            continue;
        }
        if bytes[i] == b'"'
            || (matches!(bytes[i], b'b' | b'c') && bytes.get(i + 1) == Some(&b'"'))
        {
            let q = if bytes[i] == b'"' { i } else { i + 1 };
            let end = skip_string(bytes, q);
            line += bytes[i..end].iter().filter(|&&b| b == b'\n').count();
            i = end;
            continue;
        }
        if bytes[i] == b'b' && bytes.get(i + 1) == Some(&b'\'') {
            if let Some(end) = skip_char_literal(bytes, i + 1) {
                i = end;
                continue;
            }
        }
        if let Some(end) = skip_char_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == b'r'
            && bytes.get(i + 1) == Some(&b'#')
            && bytes.get(i + 2).is_some_and(|&b| is_ident_start(b))
        {
            let start = i + 2;
            i = start + 1;
            while i < n && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push((line, Token::Ident(&source[start..i])));
            continue;
        }
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < n && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push((line, Token::Ident(&source[start..i])));
            continue;
        }
        if !bytes[i].is_ascii_whitespace() {
            tokens.push((line, Token::Punct(bytes[i])));
        }
        i += 1;
    }
    tokens
}

pub fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read source directory") {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let in_test_dir = path.components().any(|c| {
        c.as_os_str().to_str().is_some_and(|s| {
            s == "tests" || s.ends_with("_tests") || s.starts_with("tests_")
        })
    });
    name == "tests.rs" || name.ends_with("_tests.rs") || name.starts_with("tests_") || in_test_dir
}

/// Sorted Rust production modules below `src`, including module files beside
/// their subdirectories. Test paths are classified relative to `src`.
pub fn production_rs_files(src: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_rs_files(src, &mut files);
    files.retain(|path| !is_test_file(path.strip_prefix(src).expect("source-relative path")));
    files.sort();
    files
}

/// Function call sites identified by token adjacency, excluding declarations,
/// comments, literal contents and items gated to tests.
pub fn call_lines(source: &str, name: &str) -> Vec<usize> {
    let source = prod_source(source);
    let tokens = tokenize_rust(&source);
    tokens.windows(2).enumerate().filter_map(|(index, pair)| {
        let (line, first) = pair[0];
        let second = pair[1].1;
        let declaration = index > 0 && tokens[index - 1].1 == Token::Ident("fn");
        (first == Token::Ident(name) && second == Token::Punct(b'(') && !declaration)
            .then_some(line)
    }).collect()
}

/// Heuristic single-line source gate catching literal copies of the canonical
/// `NanPolicy` / `Clock` wire-code and string-mapping tables in production code
/// (excluding `options.rs`, which owns the `Clock` code table).
///
/// Scope: line-oriented pattern check over `prod_source`-stripped text; it is
/// not a full semantic AST check and is paired with the token-based gates below.
pub fn check_duplicate_policy_or_clock_tables(rel: &str, source: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let stripped = prod_source(source);
    for (idx, line) in stripped.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if trimmed.contains("NanPolicy::Propagate => 0") {
            violations.push(format!("{rel}:{}: duplicate NanPolicy code table: {trimmed}", idx + 1));
        }
        if trimmed.contains("\"propagate\" =>") {
            violations.push(format!("{rel}:{}: duplicate NanPolicy string table: {trimmed}", idx + 1));
        }
        if trimmed.contains("Clock::Observations => 0")
            && rel != "options.rs"
            && !rel.ends_with("/options.rs")
        {
            violations.push(format!("{rel}:{}: duplicate Clock code table: {trimmed}", idx + 1));
        }
    }
    violations
}

/// Detect production code outside `volas-core/src/materialization/` performing
/// manual arithmetic/snapshotting on `.committed()`.
pub fn check_budget_committed_arithmetic(rel: &str, source: &str) -> Vec<String> {
    let norm = rel.replace('\\', "/");
    if norm.contains("volas-core/src/materialization/") || norm.starts_with("materialization/") {
        return Vec::new();
    }
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    let n = tokens.len();

    for i in 0..n {
        let (line, tok) = tokens[i];

        // Pattern 1: `.committed()` used to compute a byte count (following or preceding arithmetic)
        if tok == Token::Punct(b'.')
            && tokens.get(i + 1).is_some_and(|(_, t)| *t == Token::Ident("committed"))
            && tokens.get(i + 2).is_some_and(|(_, t)| *t == Token::Punct(b'('))
            && tokens.get(i + 3).is_some_and(|(_, t)| *t == Token::Punct(b')'))
        {
            // Skip past optional `as <ty>` and closing `)` to catch `(b.committed() as u64).saturating_add(...)`
            let mut after = i + 4;
            while after < n {
                if tokens[after].1 == Token::Ident("as") && after + 1 < n {
                    after += 2;
                } else if tokens[after].1 == Token::Punct(b')') {
                    after += 1;
                } else {
                    break;
                }
            }
            let next = tokens.get(after).map(|(_, t)| *t);
            let is_arith_op = matches!(next, Some(Token::Punct(b'-' | b'+' | b'*' | b'/')));
            let is_arith_method = next == Some(Token::Punct(b'.'))
                && tokens.get(after + 1).is_some_and(|(_, t)| {
                    matches!(
                        *t,
                        Token::Ident(
                            "saturating_sub"
                                | "checked_sub"
                                | "wrapping_sub"
                                | "saturating_add"
                                | "checked_add"
                                | "wrapping_add"
                                | "saturating_mul"
                                | "checked_mul"
                        )
                    )
                });
            // Also check for arithmetic immediately preceding the receiver chain (e.g. `x - b.committed()`
            // or `x.saturating_sub(b.committed())`).
            let mut before = i;
            while before > 0 {
                match tokens[before - 1].1 {
                    Token::Ident(_) | Token::Punct(b'.' | b'(' | b')' | b':') => {
                        if matches!(
                            tokens[before - 1].1,
                            Token::Ident(
                                "saturating_sub"
                                    | "checked_sub"
                                    | "wrapping_sub"
                                    | "saturating_add"
                                    | "checked_add"
                                    | "wrapping_add"
                                    | "saturating_mul"
                                    | "checked_mul"
                            )
                        ) {
                            break;
                        }
                        before -= 1;
                    }
                    _ => break,
                }
            }
            let prev = before.checked_sub(1).map(|idx| tokens[idx].1);
            let is_prev_arith = matches!(
                prev,
                Some(
                    Token::Punct(b'-' | b'+' | b'*' | b'/')
                        | Token::Ident(
                            "saturating_sub"
                                | "checked_sub"
                                | "wrapping_sub"
                                | "saturating_add"
                                | "checked_add"
                                | "wrapping_add"
                                | "saturating_mul"
                                | "checked_mul"
                        )
                )
            );
            if is_arith_op || is_arith_method || is_prev_arith {
                violations.push(format!(
                    "{rel}:{line}: manual arithmetic on .committed(); use BudgetScope::mark_transient / commit / commit_net or MemoryBudget::transient"
                ));
                continue;
            }
            // Pattern 2: snapshotting `.committed()` into a local binding (`let <name> = ...committed();`)
            let mut j = i;
            let mut saw_eq = false;
            let mut saw_let = false;
            while j > 0 {
                j -= 1;
                match tokens[j].1 {
                    Token::Punct(b';' | b'{' | b'}') => break,
                    Token::Punct(b'=') => saw_eq = true,
                    Token::Ident("let") if saw_eq => {
                        saw_let = true;
                        break;
                    }
                    _ => {}
                }
            }
            if saw_let {
                violations.push(format!(
                    "{rel}:{line}: snapshotting .committed() into a local variable; use BudgetScope::mark_transient / commit / commit_net"
                ));
            }
        }
    }
    violations.extend(check_forged_with_cap(rel, source));
    violations
}

/// Detect same-file non-root `MemoryBudget::with_cap(...)` constructed from local
/// remaining-byte / headroom arithmetic instead of threading `&mut MemoryBudget`
/// or deriving via `AdmittedWorkspace::sub_budget`.
///
/// Scope: token-level single-file guard over `prod_source`-stripped production
/// code outside `volas-core/src/materialization/`. Legitimate root user-cap
/// entries (such as explicit `ImportOptions::max_bytes` in `volas-arrow`) pass
/// an explicit caller cap directly; cross-crate internal headroom channels are
/// prevented structurally by threading `&mut MemoryBudget` directly.
pub fn check_forged_with_cap(rel: &str, source: &str) -> Vec<String> {
    let norm = rel.replace('\\', "/");
    if norm.contains("volas-core/src/materialization/") || norm.starts_with("materialization/") {
        return Vec::new();
    }
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    let n = tokens.len();

    let is_local_headroom_token = |tok: Token<'_>| {
        matches!(
            tok,
            Token::Punct(b'-' | b'+' | b'*' | b'/')
                | Token::Ident(
                    "saturating_sub"
                        | "checked_sub"
                        | "wrapping_sub"
                        | "saturating_add"
                        | "checked_add"
                        | "wrapping_add"
                        | "remaining"
                        | "remaining_for"
                        | "committed"
                        | "limit"
                        | "host_memory"
                )
        )
    };

    for i in 0..n {
        if tokens[i].1 != Token::Ident("MemoryBudget") {
            continue;
        }
        if tokens.get(i + 1).map(|(_, t)| *t) != Some(Token::Punct(b':'))
            || tokens.get(i + 2).map(|(_, t)| *t) != Some(Token::Punct(b':'))
            || tokens.get(i + 3).map(|(_, t)| *t) != Some(Token::Ident("with_cap"))
            || tokens.get(i + 4).map(|(_, t)| *t) != Some(Token::Punct(b'('))
        {
            continue;
        }
        let line = tokens[i].0;
        let mut depth = 0usize;
        let mut end = i + 4;
        while end < n {
            match tokens[end].1 {
                Token::Punct(b'(') => depth += 1,
                Token::Punct(b')') => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            end += 1;
        }
        let arg_slice = &tokens[i + 5..end.min(n)];
        let direct_forged = arg_slice.iter().any(|&(_, tok)| is_local_headroom_token(tok));
        let mut binding_forged = false;
        if !direct_forged {
            // Also catch `let rem = budget.remaining()...; MemoryBudget::with_cap(Some(rem))`
            let local_ident = match arg_slice {
                [(_, Token::Ident(name))] => Some(*name),
                [(_, Token::Ident("Some")), (_, Token::Punct(b'(')), (_, Token::Ident(name)), (_, Token::Punct(b')'))] => {
                    Some(*name)
                }
                _ => None,
            };
            if let Some(name) = local_ident {
                let window_start = i.saturating_sub(64);
                let mut k = window_start;
                while k + 3 < i {
                    if tokens[k].1 == Token::Ident("let") {
                        let name_pos = if tokens[k + 1].1 == Token::Ident("mut") {
                            k + 2
                        } else {
                            k + 1
                        };
                        if name_pos < i && tokens[name_pos].1 == Token::Ident(name) {
                            let mut rhs = name_pos + 1;
                            while rhs < i && tokens[rhs].1 != Token::Punct(b';') {
                                if is_local_headroom_token(tokens[rhs].1) {
                                    binding_forged = true;
                                    break;
                                }
                                rhs += 1;
                            }
                        }
                    }
                    if binding_forged {
                        break;
                    }
                    k += 1;
                }
            }
        }
        if direct_forged || binding_forged {
            violations.push(format!(
                "{rel}:{line}: forged MemoryBudget::with_cap from local headroom/arithmetic; thread &mut MemoryBudget or derive via AdmittedWorkspace::sub_budget"
            ));
        }
    }
    violations
}

/// Inspect `materialization/` and plan admission entry points to ensure no public
/// `admit*` method (other than RAII `StateWorkspace::admit`) accepts a bare
/// `&mut MemoryBudget` instead of `&mut BudgetScope`.
/// The Core plan entry and every production module under materialization/.
pub fn materialization_admission_files(src: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    production_rs_files(src).into_iter().filter(move |path| {
        path == &src.join("column/plan.rs") || path.starts_with(src.join("materialization"))
    })
}

pub fn check_materialization_admission_signatures(rel: &str, source: &str) -> Vec<String> {
    let norm = rel.replace('\\', "/");
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    let n = tokens.len();

    for i in 0..n {
        if tokens[i].1 != Token::Ident("pub") {
            continue;
        }
        // Only check true `pub fn` (skip `pub(crate)` / `pub(super)`).
        if tokens.get(i + 1).map(|(_, t)| *t) != Some(Token::Ident("fn")) {
            continue;
        }
        let Some((line, Token::Ident(fn_name))) = tokens.get(i + 2).copied() else {
            continue;
        };
        if !fn_name.starts_with("admit") {
            continue;
        }
        // StateWorkspace directly admits capacity on the caller's typed state ledger.
        if norm.ends_with("materialization/state.rs") && fn_name == "admit"
            && tokens[..i].windows(3).rfind(|pair| pair[0].1 == Token::Ident("impl"))
                .is_some_and(|owner| owner[1].1 == Token::Ident("StateWorkspace"))
        {
            continue;
        }
        // Scan parameter list `(...)` for `&mut ... MemoryBudget`.
        let mut p = i + 3;
        while p < n && tokens[p].1 != Token::Punct(b'(') && tokens[p].1 != Token::Punct(b'{') {
            p += 1;
        }
        if p >= n || tokens[p].1 != Token::Punct(b'(') {
            continue;
        }
        let mut depth = 0usize;
        let mut k = p;
        while k < n {
            match tokens[k].1 {
                Token::Punct(b'(') => depth += 1,
                Token::Punct(b')') => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Token::Punct(b'&')
                    if tokens.get(k + 1).map(|(_, t)| *t) == Some(Token::Ident("mut")) =>
                {
                    // Check if the type following `&mut` (skipping optional lifetime / path) is `MemoryBudget`.
                    let mut t = k + 2;
                    if tokens.get(t).map(|(_, tok)| *tok) == Some(Token::Punct(b'\'')) {
                        t += 2;
                    }
                    while t + 2 < n
                        && matches!(tokens[t].1, Token::Ident(_))
                        && tokens[t + 1].1 == Token::Punct(b':')
                        && tokens[t + 2].1 == Token::Punct(b':')
                    {
                        t += 3;
                    }
                    if tokens.get(t).map(|(_, tok)| *tok) == Some(Token::Ident("MemoryBudget")) {
                        violations.push(format!(
                            "{rel}:{line}: public admission entry `pub fn {fn_name}` accepts `&mut MemoryBudget`; require `&mut BudgetScope<'_>` instead"
                        ));
                    }
                }
                _ => {}
            }
            k += 1;
        }
    }
    violations
}

pub fn capacity_error_violations(path: &str, production: &str) -> Vec<String> {
    const CONSTRUCTOR: &str = "VolasError::Memory";
    production.match_indices(CONSTRUCTOR).filter_map(|(offset, _)| {
        let argument = production[offset + CONSTRUCTOR.len()..].trim_start().strip_prefix('(')?;
        let (message, _) = argument.trim_start().strip_prefix('"')?.split_once('"')?;
        if !message.to_ascii_lowercase().contains("overflow") {
            return None;
        }
        let line = production[..offset].bytes().filter(|&byte| byte == b'\n').count() + 1;
        Some(format!("{path}:{line}: capacity overflow must use capacity_overflow"))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::{
        check_forged_with_cap, check_materialization_admission_signatures, collect_rs_files,
        materialization_admission_files, production_rs_files,
    };
    use std::path::Path;

    #[test]
    fn production_walk_keeps_sibling_modules_and_ignores_test_sources() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../volas-numeric/src");
        let production = production_rs_files(&src);
        let mut all = Vec::new();
        collect_rs_files(&src, &mut all);

        for path in ["partials.rs", "partials/budget.rs", "exact.rs", "exact/running.rs"] {
            assert!(production.contains(&src.join(path)), "missing {path}");
        }
        for path in ["exact/tests.rs", "exact/running_tests.rs"] {
            assert!(all.contains(&src.join(path)), "missing test fixture {path}");
            assert!(!production.contains(&src.join(path)), "scanned {path}");
        }
        assert!(production.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn production_walk_applies_test_directory_names_only_inside_the_source_root() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../volas-core/src/column/tests/../..");
        let production = production_rs_files(&src);
        let nested_test = src.join("column/tests/mutations.rs");
        assert!(nested_test.is_file());
        assert!(!production.contains(&nested_test));
        assert!(production.contains(&src.join("column/cast.rs")));
    }

    #[test]
    fn admission_gate_scans_materialization_siblings_and_nested_modules() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../volas-core/src");
        let mut scanned = Vec::new();
        let mut violations = Vec::new();
        for path in materialization_admission_files(&src) {
            let rel = path.strip_prefix(&src).unwrap().to_str().unwrap().replace('\\', "/");
            let fixture = match rel.as_str() {
                "materialization/reservation.rs" | "materialization/state/cold.rs" => {
                    "pub fn admit_probe(renamed: &mut super::MemoryBudget) {}"
                }
                _ => "pub fn admit_legal(scope: &mut BudgetScope<'_>) {}",
            };
            violations.extend(check_materialization_admission_signatures(&rel, fixture));
            scanned.push(rel);
        }
        assert!(scanned.iter().any(|path| path == "column/plan.rs"));
        assert!(scanned.iter().any(|path| path == "materialization/state_lock.rs"));
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(violations.iter().any(|hit| hit.starts_with("materialization/reservation.rs:")));
        assert!(violations.iter().any(|hit| hit.starts_with("materialization/state/cold.rs:")));
        let fixture = r#"
            impl StateWorkspace {
                pub fn admit(renamed: &mut MemoryBudget) {}
                pub fn admit_probe(renamed: &mut MemoryBudget) {}
            }
            impl Unrelated {
                pub fn admit(renamed: &mut MemoryBudget) {}
            }
        "#;
        assert_eq!(check_materialization_admission_signatures("materialization/state.rs", fixture).len(), 2);
        let bare_parent = r#"
            impl MaterializationPlan {
                pub fn admit_with_conditional_workspace(self, supplied: &mut MemoryBudget, slot: WorkspaceSlot) {}
                pub fn admit_peak_and_commit(&mut self, supplied: &mut super::MemoryBudget) {}
            }
        "#;
        assert_eq!(check_materialization_admission_signatures("materialization/plan.rs", bare_parent).len(), 2);
    }

    #[test]
    fn check_forged_with_cap_flags_direct_and_bound_local_headroom() {
        let direct = r#"
            fn f(budget: &MemoryBudget, ws: &AdmittedWorkspace, limit: u64, used: u64) {
                let _a = MemoryBudget::with_cap(Some(budget.remaining()));
                let _b = MemoryBudget::with_cap(Some(ws.remaining_for(slot)));
                let _c = MemoryBudget::with_cap(Some(limit.saturating_sub(used)));
                let _d = MemoryBudget::with_cap(Some(limit - used));
            }
        "#;
        let caught = check_forged_with_cap("volas-directive/src/synthetic.rs", direct);
        assert_eq!(
            caught.len(),
            4,
            "expected all 4 direct forged caps caught, got: {caught:?}"
        );

        let bound = r#"
            fn g(budget: &MemoryBudget, total: u64, used: u64) {
                let rem = budget.remaining();
                let _a = MemoryBudget::with_cap(Some(rem));
                let mut headroom = total - used;
                let _b = MemoryBudget::with_cap(Some(headroom));
                let opt = Some(budget.remaining());
                let _c = MemoryBudget::with_cap(opt);
            }
        "#;
        let caught_bound = check_forged_with_cap("volas-python/src/synthetic.rs", bound);
        assert_eq!(
            caught_bound.len(),
            3,
            "expected all 3 bound forged caps caught, got: {caught_bound:?}"
        );
    }

    #[test]
    fn check_forged_with_cap_allows_explicit_root_caps_and_materialization_owner() {
        let allowed = r#"
            fn from_arrow(options: &ImportOptions) {
                let _a = MemoryBudget::with_cap(options.max_bytes);
                let _b = MemoryBudget::with_cap(None);
            }

            fn from_param(max_bytes: Option<u64>) {
                let _c = MemoryBudget::with_cap(max_bytes);
            }

            #[cfg(test)]
            mod tests {
                fn helper(budget: &MemoryBudget) {
                    let _ = MemoryBudget::with_cap(Some(budget.remaining()));
                }
            }
        "#;
        let violations = check_forged_with_cap("volas-arrow/src/import.rs", allowed);
        assert!(violations.is_empty(), "expected no violations, got: {violations:?}");

        let in_owner = r#"
            fn derive(budget: &MemoryBudget) {
                let _ = MemoryBudget::with_cap(Some(budget.remaining()));
            }
        "#;
        let owner_violations =
            check_forged_with_cap("volas-core/src/materialization/budget.rs", in_owner);
        assert!(
            owner_violations.is_empty(),
            "expected materialization owner to be exempted, got: {owner_violations:?}"
        );
    }
}
