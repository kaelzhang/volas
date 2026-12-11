//! Static ownership gates for `volas-numeric` production sources.

use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{collect_rs_files, is_test_file, prod_source, tokenize_rust, Token};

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
    let mut files = vec![src.join("partials.rs")];
    let partials_dir = src.join("partials");
    if partials_dir.is_dir() {
        collect_rs_files(&partials_dir, &mut files);
    }
    files.sort();
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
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

#[test]
fn ordinary_and_settled_means_share_the_quotient_in_ieee() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ieee.rs");
    let source = fs::read_to_string(&path).expect("read ieee.rs");
    assert_eq!(source.matches("let q = hi * inv;").count(), 1);
    assert_eq!(source.matches("(-q).mul_add(divisor, hi)").count(), 1);
}

#[test]
fn decay_does_not_define_wide_ema_seed() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/scale/decay.rs");
    let numeric = fs::read_to_string(&path).expect("read scale/decay.rs");
    assert!(!numeric.contains("fn wide_ema_seed"), "cascade warm-up belongs to the indicator kernel");
}
