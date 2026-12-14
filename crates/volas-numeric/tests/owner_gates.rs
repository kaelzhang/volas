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

fn has_pub_fn(source: &str, fn_name: &str) -> bool {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    for (idx, &(_, tok)) in tokens.iter().enumerate() {
        if tok == Token::Ident("pub")
            && matches!(tokens.get(idx + 1), Some((_, Token::Ident("fn"))))
            && matches!(tokens.get(idx + 2), Some((_, Token::Ident(name))) if *name == fn_name)
        {
            return true;
        }
    }
    false
}

fn has_pub_fn_by_value_self(source: &str, fn_name: &str) -> bool {
    let stripped = prod_source(source);
    let tokens = tokenize_rust(&stripped);
    for (idx, &(_, tok)) in tokens.iter().enumerate() {
        if tok == Token::Ident("pub")
            && matches!(tokens.get(idx + 1), Some((_, Token::Ident("fn"))))
            && matches!(tokens.get(idx + 2), Some((_, Token::Ident(name))) if *name == fn_name)
            && matches!(tokens.get(idx + 3), Some((_, Token::Punct(b'('))))
            && matches!(tokens.get(idx + 4), Some((_, Token::Ident("self"))))
        {
            return true;
        }
    }
    false
}

#[test]
fn no_dead_infallible_wrappers_reintroduced() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let forbidden: &[(&str, &[&str])] = &[
        ("wide.rs", &["negated", "add_product"]),
        ("exact.rs", &["add_exact", "settle", "try_add_prod", "from_exact", "try_from_exact"]),
        ("exact/running.rs", &["push"]),
        ("exact/center.rs", &["of"]),
        ("scale/decay.rs", &["advance_signed_decay"]),
        ("window/sum.rs", &["try_csum_state_without"]),
        ("algebra.rs", &["try_value_minus_mean", "value_minus_window_mean"]),
        ("window.rs", &["window_lsb_exp_bounds"]),
        ("window/wide_ring.rs", &["push", "step", "has_nonfinite"]),
        ("window/wide_ring/indexed.rs", &["write_finite_checkpoint", "try_from_finite_checkpoint"]),
        ("window/wide_ring/codec.rs", &["max_words", "encode_into", "decode"]),
    ];
    let mut violations = Vec::new();
    for &(rel, names) in forbidden {
        let content = fs::read_to_string(src.join(rel)).expect("read numeric source");
        for &name in names {
            if has_pub_fn(&content, name) {
                violations.push(format!("{rel}: dead infallible wrapper `pub fn {name}` reintroduced"));
            }
        }
    }
    let exact_src = fs::read_to_string(src.join("exact.rs")).expect("read exact.rs");
    if has_pub_fn_by_value_self(&exact_src, "mean") {
        violations.push("exact.rs: dead infallible wrapper `Exact::mean(self, ..)` reintroduced".to_string());
    }
    assert!(
        violations.is_empty(),
        "dead infallible wrappers must not be reintroduced:\n{}",
        violations.join("\n")
    );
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
fn certified_comoment_is_sole_midpoint_certification_owner() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let variance = prod_source(&fs::read_to_string(src.join("window/variance.rs")).expect("read variance.rs"));
    let variance_tokens = tokenize_rust(&variance);
    assert!(
        variance_tokens.iter().any(|&(_, t)| t == Token::Ident("certified_comoment")),
        "window/variance.rs must delegate scaled moment certification to exact::certified_comoment"
    );
    assert!(
        !variance_tokens.iter().any(|&(_, t)| t == Token::Ident("ERR_FACTOR")),
        "window/variance.rs must not duplicate midpoint-certification error constants"
    );
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    let mut def_count = 0usize;
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let content = fs::read_to_string(&path).expect("read numeric source");
        if has_pub_fn(&content, "certified_comoment") {
            def_count += 1;
        }
    }
    assert_eq!(def_count, 1, "certified_comoment must have exactly one public definition");
}
