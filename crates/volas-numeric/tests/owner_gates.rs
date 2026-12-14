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
    let mut files = vec![src.join("exact.rs")];
    collect_rs_files(&src.join("exact"), &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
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

/// Independent exact `Wide` reference for `n * Σx² - (Σx)² = (n - 1) * Σx² - 2 * Σ_{i<j} x_i x_j`.
fn exact_wide_comoment_reference(window: &[f64]) -> volas_numeric::wide::Wide {
    use volas_numeric::wide::{Wide, WideSum};
    let n = window.len();
    let mut total = WideSum::default();
    for (i, &xi) in window.iter().enumerate() {
        let wx = Wide::of(xi);
        for _ in 1..n {
            total.try_add_float_product_bounded(wx, wx).unwrap();
        }
        let neg_two_x = (-wx).scale_pow2(1);
        for &xj in &window[i + 1..] {
            total.try_add_float_product_bounded(neg_two_x, Wide::of(xj)).unwrap();
        }
    }
    total.compress();
    total.try_rounded_wide().unwrap()
}

#[test]
fn unanchored_variance_try_moment_matches_exact_wide_reference_across_mixed_scales() {
    use volas_numeric::window::UnanchoredVariance;
    use volas_numeric::SpillBudget;

    let budget = SpillBudget::new(u128::MAX);
    let mut rng = 0xd1b5_4a32_d192_ed03_u64;
    let mut next_f64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mant = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        mant * 2.0 - 1.0
    };
    let scale_exps = [-120i32, -52, -16, -5, 0, 5, 16, 52, 120];

    for window in [2usize, 3, 5, 7] {
        let mut series = Vec::with_capacity(32);
        for k in 0..32 {
            let exp = scale_exps[(k * 3 + window) % scale_exps.len()];
            series.push(next_f64() * 2.0_f64.powi(exp));
        }
        // Inject a near-constant cluster to test cancellation fallback.
        series[12] = 12345.6789;
        series[13] = 12345.6789 + 1e-11;
        series[14] = 12345.6789 - 1e-11;
        series[15] = 12345.6789;

        let mut full = UnanchoredVariance::with_budget(Some(&budget));
        for i in (window - 1)..series.len() {
            full.try_advance(i, window, series.len(), &|j| series[j]).unwrap();
            let got_full = full.try_moment().unwrap();

            let slice = &series[i + 1 - window..=i];
            let mut solo = UnanchoredVariance::with_budget(Some(&budget));
            solo.try_advance(window - 1, window, slice.len(), &|j| slice[j]).unwrap();
            let got_solo = solo.try_moment().unwrap();

            let expected = exact_wide_comoment_reference(slice);
            assert_eq!(
                (got_full.parts().0.to_bits(), got_full.parts().1),
                (expected.parts().0.to_bits(), expected.parts().1),
                "full mismatch at window={window}, row={i}"
            );
            assert_eq!(
                (got_solo.parts().0.to_bits(), got_solo.parts().1),
                (expected.parts().0.to_bits(), expected.parts().1),
                "solo mismatch at window={window}, row={i}"
            );
        }
    }
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn certified_variance_has_one_readout_owner() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    let owner = src.join("exact/running.rs");
    let scaled = src.join("window/variance.rs");
    let mut certificates = Vec::new();
    let mut readouts = Vec::new();
    let mut certificate_calls = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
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
        let mut files = Vec::new();
        collect_rs_files(&crates.join(name).join("src"), &mut files);
        for path in files.into_iter().filter(|path| !is_test_file(path)) {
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
                if has_indicator_doc || tokens.iter().any(|(_, token)| *token == Token::Ident("TA_IS_ZERO")) {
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
