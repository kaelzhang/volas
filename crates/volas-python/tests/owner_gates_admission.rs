//! Static ownership gates for NumPy array construction and input admission in `volas-python`.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{production_rs_files, prod_source, tokenize_rust, Token};

fn python_src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn prod_python_files() -> Vec<PathBuf> {
    production_rs_files(&python_src_dir())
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

fn body<'a, 't>(tokens: &'t [Token<'a>], name: &str) -> Option<&'t [Token<'a>]> {
    Some(&tokens[prod_source::function_body(tokens, name)?])
}

fn tokens(source: &str) -> Vec<Token<'_>> {
    tokenize_rust(source).into_iter().map(|(_, token)| token).collect()
}

fn stream_lookup_follows_the_capsule_owner(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    // Expose the protocol literal to the Rust tokenizer. Comments and every
    // other string are still ignored by the tokenizer.
    let source = prod_source(source).replace("\"__arrow_c_stream__\"", "STREAM_PROTOCOL_LITERAL");
    if prod_source::call_lines(&source, "take_c_stream").len() != 1 {
        return false;
    }
    let tokens = tokens(&source);
    let literal = I("STREAM_PROTOCOL_LITERAL");
    if tokens.iter().filter(|&&token| token == literal).count() != 1 {
        return false;
    }
    let Some(owner) = body(&tokens, "take_stream") else { return false };
    owner.windows(3).any(|lookup| lookup == [I("getattr_opt"), P(b'('), literal])
        && owner.windows(2).any(|call| call == [I("take_c_stream"), P(b'(')])
}

fn has_dtype_string_probe(source: &str) -> bool {
    ["\"uint64\"", "\"L\"", "\"is_uint64\""].iter().any(|literal| source.contains(literal))
}

fn arrow_schema_has_one_classifier(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let source = prod_source(source);
    let tokens = tokens(&source);
    !has_dtype_string_probe(&source)
        && prod_source::call_lines(&source, "classify_schema").len() == 1
        && body(&tokens, "arrow_probe_schema").is_some_and(|probe| {
            probe.windows(2).any(|w| w == [I("classify_schema"), P(b'(')])
        })
}

fn arrow_membership_uses_validated_classification(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let source = prod_source(source);
    let tokens = tokens(&source);
    let Some(body) = body(&tokens, "prepare_arrow_isin_source") else { return false };
    let Some(array) = body.windows(3).find_map(|p| match p {
        [I("let"), I(name), P(b'=')] if body.windows(5).any(|w| w == [
            I(name), P(b'.'), I("schema"), P(b'('), P(b')'),
        ]) => Some(*name),
        _ => None,
    }) else { return false };
    let direct = [I(array), P(b'.'), I("schema"), P(b'('), P(b')'), P(b'.'), I("is_uint64"), P(b'('), P(b')')];
    if !body.windows(direct.len()).any(|window| window == direct) {
        return false;
    }
    // Follow the schema capsule result into classification and into the comparison
    // against each chunk's own schema.
    let Some(at) = body.windows(2).position(|w| w == [I("arrow_probe_schema"), P(b'(')]) else {
        return false;
    };
    let Some(expected) = body[..at].windows(3).rev().find_map(|w| match w {
        [I("let"), I(name), P(b'=')] => Some(*name),
        _ => None,
    }) else { return false };
    let classify = [I(expected), P(b'.'), I("is_uint64"), P(b'('), P(b')')];
    let ties_chunk = |kind: &str| {
        body.windows(8).any(|w| matches!(w, [
            I(_), P(b'.'), I("schema"), P(b'('), P(b')'), P(b'='), P(b'='), I(name)
        ] if *name == kind))
            || body.windows(9).any(|w| matches!(w, [
                I("let"), I(local), P(b'='), I(_), P(b'.'), I("schema"), P(b'('), P(b')'), P(b';')
            ] if body.windows(4).any(|w| w == [I(local), P(b'='), P(b'='), I(kind)])))
    };
    let uint64_calls = body.windows(2).filter(|w| *w == [I("is_uint64"), P(b'(')]).count();
    body.windows(classify.len()).any(|w| w == classify) && ties_chunk(expected)
        && uint64_calls == 2
        && !has_dtype_string_probe(&source)
}

#[test]
fn arrow_protocol_lookup_and_membership_share_the_validated_owners() {
    let arrow = fs::read_to_string(python_src_dir().join("arrow.rs")).unwrap();
    assert!(stream_lookup_follows_the_capsule_owner(&arrow));
    assert_eq!(prod_source::call_lines(&arrow, "take_stream").len(), 2);
    assert!(arrow_schema_has_one_classifier(&arrow));

    let membership = fs::read_to_string(python_src_dir().join("isin.rs")).unwrap();
    assert!(arrow_membership_uses_validated_classification(&membership));
    assert!(arrow_membership_uses_validated_classification(
        &membership.replace("expected_schema", "requested").replace("input.schema()", "input\n.schema()")
    ));
    assert!(!arrow_membership_uses_validated_classification(
        &membership.replace("input.schema().is_uint64()", "other_uint64_predicate(&input)")
    ));
    assert!(!arrow_membership_uses_validated_classification(
        &membership.replace("schema == expected_schema", "chunk_uint64_predicate(input)")
    ));
    let string_probe = "fn probe(dtype: &str) -> bool { dtype == \"uint64\" }";
    assert!(!arrow_membership_uses_validated_classification(&format!("{membership}\n{string_probe}")));
}

#[test]
fn stream_lookup_must_be_inside_the_capsule_owner() {
    let valid = r#"fn take_stream(source: Input) {
        let callback = source
            .getattr_opt("__arrow_c_stream__")?;
        take_c_stream(callback.call0()?);
    }"#;
    assert!(stream_lookup_follows_the_capsule_owner(valid));
    let outside = r#"fn lookup(source: Input) { source.getattr_opt("__arrow_c_stream__") }
    fn take_stream(source: Input) { take_c_stream(lookup(source)?.call0()?); }"#;
    assert!(!stream_lookup_follows_the_capsule_owner(outside));
    assert!(!stream_lookup_follows_the_capsule_owner(
        &format!("{valid}\nfn consume_again(ptr: Pointer) {{ take_c_stream(ptr); }}")
    ));
}

#[test]
fn arrow_schema_probe_rejects_extra_classification_and_dtype_strings() {
    let valid = "fn arrow_probe_schema(dtype: Input) { with_arrow_schema(dtype, |ptr| ArrowInput::classify_schema(ptr)) }";
    assert!(arrow_schema_has_one_classifier(valid));
    assert!(!arrow_schema_has_one_classifier(
        &valid.replace("ArrowInput::classify_schema(ptr)",
            "{ let _ = ArrowInput::classify_schema(ptr); ArrowInput::classify_schema(ptr) }")
    ));
    assert!(!arrow_schema_has_one_classifier(
        &format!("{valid}\nfn dtype_probe(dtype: &str) -> bool {{ dtype == \"L\" }}")
    ));
}
