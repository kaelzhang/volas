//! Static ownership gates for `volas-numeric` production sources.

use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{production_rs_files, prod_source, tokenize_rust, Token};

fn check_partials_no_unwind_or_tls(rel: &str, source: &str) -> Vec<String> {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();
    for (idx, &(line, tok)) in tokens.iter().enumerate() {
        match tok {
            Token::Ident("thread_local") if matches!(tokens.get(idx + 1), Some((_, Token::Punct(b'!')))) => {
                violations.push(format!("{rel}:{line}: forbidden thread_local! in partials"));
            }
            Token::Ident("resume_unwind") => {
                violations.push(format!("{rel}:{line}: forbidden resume_unwind in partials"));
            }
            Token::Ident("catch_unwind") => {
                violations.push(format!("{rel}:{line}: forbidden catch_unwind in partials"));
            }
            _ => {}
        }
    }
    violations
}

#[test]
fn partials_contain_no_thread_local_or_unwind_machinery() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut violations = Vec::new();
    for path in production_rs_files(&src).into_iter()
        .filter(|path| path == &src.join("partials.rs") || path.starts_with(src.join("partials")))
    {
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let content = fs::read_to_string(&path).expect("read partials source");
        violations.extend(check_partials_no_unwind_or_tls(&rel, &content));
    }
    assert!(
        violations.is_empty(),
        "partials must not use thread_local! or unwind machinery:\n{}",
        violations.join("\n")
    );
}

#[test]
fn partials_unwind_gate_catches_forbidden_tokens_and_ignores_comments_and_tests() {
    let bad = r#"
        thread_local! { static CELL: core::cell::Cell<usize> = const { core::cell::Cell::new(0) }; }
        fn a() { std::panic::resume_unwind(Box::new(())); }
        fn b() { let _ = std::panic::catch_unwind(|| 1); }
        fn c() { std::panic::r#resume_unwind(Box::new(())); }
    "#;
    let found = check_partials_no_unwind_or_tls("synthetic.rs", bad);
    assert_eq!(found.len(), 4, "expected all 4 violations, got: {found:?}");

    let clean = r#"
        // thread_local! resume_unwind catch_unwind in line comment
        /* catch_unwind /* nested resume_unwind */ thread_local! */
        const DOC: &str = "thread_local! resume_unwind catch_unwind";
        fn my_catch_unwind_helper() {}
        #[cfg(test)]
        mod tests {
            thread_local! { static X: u8 = const { 0 }; }
            fn t() { let _ = std::panic::catch_unwind(|| std::panic::resume_unwind(Box::new(()))); }
        }
    "#;
    let ok = check_partials_no_unwind_or_tls("synthetic.rs", clean);
    assert!(ok.is_empty(), "unexpected false positives: {ok:?}");
}

fn uses_fused_quotient_residual(tokens: &[(usize, Token<'_>)]) -> bool {
    use Token::{Ident as I, Punct as P};
    let exactly_once = |expression: &[Token<'_>]| {
        tokens.windows(expression.len()).filter(|window| {
            window.iter().map(|(_, token)| token).eq(expression.iter())
        }).count() == 1
    };
    exactly_once(&[I("hi"), P(b'*'), I("inv")]) &&
        exactly_once(&[P(b'('), P(b'-'), I("q"), P(b')'), P(b'.'), I("mul_add"),
            P(b'('), I("divisor"), P(b','), I("hi"), P(b')')])
}

#[test]
fn quotient_owner_gate_rejects_an_unfused_residual() {
    assert!(uses_fused_quotient_residual(&tokenize_rust(
        "let q = hi * inv; let r = (-q).mul_add(divisor, hi) + lo;"
    )));
    assert!(!uses_fused_quotient_residual(&tokenize_rust(
        "let q = hi * inv; let r = hi - q * divisor + lo;"
    )));
}

#[test]
fn ordinary_and_settled_means_share_the_quotient_in_ieee() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ieee.rs");
    let source = fs::read_to_string(path).expect("read ieee.rs");
    let source = prod_source(&source);
    let tokens = tokenize_rust(&source);
    let declarations = tokens.windows(2).filter(|pair| matches!(pair,
        [(_, Token::Ident("fn")), (_, Token::Ident("quotient_correction"))]
    )).count();
    assert_eq!(declarations, 1);
    let correction = tokens.split(|(_, token)| *token == Token::Ident("fn"))
        .find(|item| matches!(item.first(), Some((_, Token::Ident("quotient_correction")))))
        .expect("quotient correction");
    assert!(uses_fused_quotient_residual(correction));
    for reader in ["mean_of_ordinary_words", "mean_of_words"] {
        let definition = tokens.split(|(_, token)| *token == Token::Ident("fn"))
            .find(|item| matches!(item.first(), Some((_, Token::Ident(name))) if *name == reader))
            .expect("mean reader");
        assert!(definition.windows(2).any(|pair| matches!(pair,
            [(_, Token::Ident("quotient_correction")), (_, Token::Punct(b'('))]
        )), "{reader}");
    }
}

fn unbudgeted_exact_calls(rel: &str, source: &str) -> Vec<String> {
    let source = prod_source(source);
    let tokens = tokenize_rust(&source);
    let mut scopes = Vec::new();
    let mut violations = Vec::new();
    for (i, &(line, token)) in tokens.iter().enumerate() {
        let previous = i.checked_sub(1).map(|i| tokens[i].1);
        match token {
            Token::Punct(b'(') => scopes.push(match previous {
                Some(Token::Ident(name @ (
                    "with_budget" | "with_budget_ref" | "try_new" | "try_new_ref" |
                    "try_of" | "try_of_rows" | "try_push" | "try_settle" | "try_normalized_wide_words"
                ))) => Some(name),
                _ => None,
            }),
            Token::Punct(b'[' | b'{') => scopes.push(None),
            Token::Punct(b')' | b']' | b'}') => { scopes.pop(); }
            Token::Ident("None")
                if matches!(previous, Some(Token::Punct(b'(' | b',')))
                    && matches!(tokens.get(i + 1), Some((_, Token::Punct(b')' | b',')))) =>
            {
                if let Some(Some(name)) = scopes.last() {
                    violations.push(format!("{rel}:{line}: {name} must use its spill budget"));
                }
            }
            _ => {}
        }
    }
    violations
}

#[test]
fn exact_recovery_threads_the_spill_budget() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut violations = Vec::new();
    for path in production_rs_files(&src).into_iter()
        .filter(|path| path == &src.join("exact.rs") || path.starts_with(src.join("exact")))
    {
        let rel = path.strip_prefix(&src).unwrap().display().to_string();
        let source = fs::read_to_string(path).expect("read exact source");
        violations.extend(unbudgeted_exact_calls(&rel, &source));
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn spill_budget_gate_handles_nested_and_multiline_calls() {
    let source = r#"
        fn read(budget: &SpillBudget) {
            Csum::try_of_rows(rows.map(|row| [row, row * row]),
                None,
            );
            let (value, status) = (0.0, None);
            Csum::try_of([value], Some(budget));
            RecoveryBox::try_new(words, None);
        }
        #[cfg(test)]
        fn unbounded_fixture() { Csum::try_of(rows, None); }
    "#;
    assert_eq!(unbudgeted_exact_calls("fixture.rs", source).len(), 2);
}

#[test]
fn certified_variance_has_one_readout_owner() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let owner = src.join("exact/running.rs");
    let scaled = src.join("window/variance.rs");
    let mut certificates = Vec::new();
    let mut readouts = Vec::new();
    let mut certificate_calls = Vec::new();
    for path in production_rs_files(&src) {
        let source = prod_source(&fs::read_to_string(&path).expect("read numeric source"));
        let tokens = tokenize_rust(&source);
        for triple in tokens.windows(3) {
            match triple {
                [(_, Token::Ident("fn")), (_, Token::Ident("certified_comoment")), _] => certificates.push(path.clone()),
                [(_, Token::Ident("fn")), (_, Token::Ident("read_certified_variance")), _] => readouts.push(path.clone()),
                [_, (_, Token::Ident("certified_comoment")), (_, Token::Punct(b'('))] => certificate_calls.push(path.clone()),
                _ => {}
            }
        }
    }
    assert_eq!(certificates.as_slice(), std::slice::from_ref(&owner));
    assert_eq!(readouts.as_slice(), std::slice::from_ref(&owner));
    certificate_calls.sort();
    assert_eq!(certificate_calls.as_slice(), &[owner.clone(), scaled]);

    let source = prod_source(&fs::read_to_string(owner).expect("read certified moment owner"));
    let tokens = tokenize_rust(&source);
    let body = tokens.split(|&(_, token)| token == Token::Ident("fn"))
        .find(|item| matches!(item.first(), Some((_, Token::Ident("read_certified_variance")))))
        .expect("readout definition");
    for dependency in ["certified_comoment", "trusted", "recover", "variance_from_moment"] {
        assert!(body.windows(2).any(|pair| matches!(pair,
            [(_, Token::Ident(name)), (_, Token::Punct(b'('))] if *name == dependency
        )), "read_certified_variance must call {dependency}");
    }

    let source = prod_source(&fs::read_to_string(src.join("window/variance.rs")).expect("read variance.rs"));
    let tokens = tokenize_rust(&source);
    assert!(!tokens.iter().any(|&(_, token)| token == Token::Ident("ERR_FACTOR")),
        "midpoint error bounds belong to certified_comoment");
}

#[test]
fn binary64_helpers_live_in_numeric_and_indicator_policy_lives_with_callers() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace crates");
    let mut violations = Vec::new();
    for name in ["volas-core", "volas-compute", "volas-directive", "volas-numeric"] {
        for path in production_rs_files(&crates.join(name).join("src")) {
            let raw = fs::read_to_string(&path).expect("read crate source");
            let source = prod_source(&raw);
            let tokens = tokenize_rust(&source);
            if name == "volas-numeric" {
                let indicator_docs = [
                    "cci", "trix", "tsi", "smi", "mass index", "kcw", "ppo", "obv", "pvt", "wad", "asi",
                ];
                let has_indicator_doc = source.lines().filter_map(|line| line.trim_start().strip_prefix("///"))
                    .any(|doc| {
                        let words: Vec<_> = doc.to_ascii_lowercase()
                            .split(|ch: char| !ch.is_ascii_alphanumeric())
                            .filter(|word| !word.is_empty())
                            .map(str::to_owned)
                            .collect();
                        let normalized = format!(" {} ", words.join(" "));
                        indicator_docs.iter().any(|indicator| normalized.contains(&format!(" {indicator} ")))
                    });
                let defines_ema_seed = tokens.windows(2).any(|pair| matches!(pair,
                    [(_, Token::Ident("fn")), (_, Token::Ident("wide_ema_seed"))]));
                if has_indicator_doc || defines_ema_seed || tokens.iter().any(|(_, token)| *token == Token::Ident("TA_IS_ZERO")) {
                    violations.push(format!("{}: indicator policy in numeric", path.display()));
                }
                continue;
            }

            let defines_helper = tokens.windows(3).any(|window| match window {
                [(_, Token::Ident("struct")), (_, Token::Ident(ty)), _] => ty.starts_with("Wide"),
                [(_, Token::Ident("fn")), (_, Token::Ident(function)), (_, Token::Punct(b'('))] =>
                    matches!(*function, "two_sum" | "two_prod" | "fast_two_sum" | "fast_two_prod"
                        | "binade" | "unbiased_exponent" | "fast_binade" | "fast_unbiased_exponent"),
                _ => false,
            });
            let compact: String = source.chars().filter(|ch| !ch.is_whitespace()).collect();
            let constants = ["1023-960", "1023-380", "1023+480", ">>52)&0x7ff"];
            let has_exponent_constants = constants.iter().any(|&formula| {
                compact.match_indices(formula).any(|(offset, _)| {
                    compact.as_bytes().get(offset + formula.len())
                        .is_none_or(|byte| !byte.is_ascii_alphanumeric() && *byte != b'_')
                })
            });
            if defines_helper || has_exponent_constants {
                violations.push(format!("{}: binary64 implementation belongs in numeric", path.display()));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

fn delegates_wide_kurtosis(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let source = prod_source(source);
    tokenize_rust(&source).windows(3).any(|window| matches!(window,
        [(_, prior), (_, I("read_wide_kurt")), (_, P(b'('))] if *prior != I("fn")))
}

#[test]
fn exact_power_windows_share_the_wide_kurtosis_normalization() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let power = fs::read_to_string(src.join("window/power.rs")).unwrap();
    let finite = fs::read_to_string(src.join("../../volas-compute/src/raw/indicators/trend/finite_linear/moments.rs")).unwrap();
    assert!(delegates_wide_kurtosis(&power));
    assert!(delegates_wide_kurtosis(&finite));
    assert!(!delegates_wide_kurtosis("fn read(value: Wide) -> f64 { value.parts().0 }"));
    assert!(delegates_wide_kurtosis("fn project(v: Wide, m: Wide, n: usize) { crate::moments::read_wide_kurt(v, m, n); }"));
}
