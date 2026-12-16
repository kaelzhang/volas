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

fn numpy_array_construction_bypasses(rel: &str, source: &str) -> Vec<String> {
    let forbidden_raw = [
        "PyArray_Zeros", "PyArray_Empty", "PyArray_NewFromDescr", "PyArray_New",
        "PyArray_Arange", "PyArray_ArangeObj", "PyArray_SetBaseObject",
    ];
    let forbidden_rust_numpy = ["IntoPyArray", "ToPyArray", "into_pyarray", "to_pyarray"];
    let production = prod_source(source);
    let tokens = tokenize_rust(&production);
    let mut violations = Vec::new();
    for (idx, &(line, token)) in tokens.iter().enumerate() {
        let Token::Ident(ident) = token else { continue };
        if ident == "pyarray"
            && matches!(tokens.get(idx + 1), Some((_, Token::Punct(b'!'))))
        {
            violations.push(format!("{rel}:{line}: unchecked rust-numpy macro `pyarray!`"));
        }
        if forbidden_rust_numpy.contains(&ident) {
            violations.push(format!("{rel}:{line}: unchecked rust-numpy symbol `{ident}`"));
        }
        if rel != "numpy_array.rs" && forbidden_raw.contains(&ident) {
            violations.push(format!("{rel}:{line}: raw NumPy C-API `{ident}` outside numpy_array.rs"));
        }
    }
    violations
}

#[test]
fn numpy_array_construction_stays_inside_the_allocation_owner() {
    let src = python_src_dir();
    let mut violations = Vec::new();
    for path in prod_python_files() {
        let rel = path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
        let source = fs::read_to_string(&path).expect("read");
        violations.extend(numpy_array_construction_bypasses(&rel, &source));
    }
    assert!(
        violations.is_empty(),
        "NumPy array construction owner violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn raw_numpy_allocation_is_refused_in_a_sibling_of_the_owner() {
    let direct = "fn allocate(shape: Shape) { PY_ARRAY_API . PyArray_Zeros(shape) }";
    assert!(numpy_array_construction_bypasses("numpy_array.rs", direct).is_empty());
    let path = "numpy_export/explicit.rs";
    assert_eq!(numpy_array_construction_bypasses(path, direct).len(), 1);
    let legal = "fn allocate(approved: &mut Build) { approved.zeros(shape)?; }";
    assert!(numpy_array_construction_bypasses(path, legal).is_empty());
    let extra = format!("{legal} fn sibling(input: Vec<i64>) {{ input.into_pyarray(py); }}");
    assert_eq!(numpy_array_construction_bypasses(path, &extra).len(), 1);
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
        && prod_source::call_lines(&source, "from_c_schema").len() == 1
        && body(&tokens, "arrow_probe_schema").is_some_and(|probe| {
            probe.windows(2).any(|w| w == [I("from_c_schema"), P(b'(')])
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
    let valid = "fn arrow_probe_schema(dtype: Input) { with_arrow_schema(dtype, |ptr| ColumnSchema::from_c_schema(ptr)) }";
    assert!(arrow_schema_has_one_classifier(valid));
    assert!(!arrow_schema_has_one_classifier(
        &valid.replace("ColumnSchema::from_c_schema(ptr)",
            "{ let _ = ColumnSchema::from_c_schema(ptr); ColumnSchema::from_c_schema(ptr) }")
    ));
    assert!(!arrow_schema_has_one_classifier(
        &format!("{valid}\nfn dtype_probe(dtype: &str) -> bool {{ dtype == \"L\" }}")
    ));
}


fn entry_uses_owners(source: &str, entry: &str, owners: &[&str], bypasses: &[&str]) -> bool {
    use Token::{Ident as I, Punct as P};
    let stripped = prod_source(source);
    let all = tokens(&stripped);
    let Some(entry) = body(&all, entry) else { return false };
    let calls = |name| entry.windows(2).any(|w| w == [I(name), P(b'(')]);
    owners.iter().all(|owner| calls(owner)) && bypasses.iter().all(|bypass| !calls(bypass))
}

#[test]
fn selection_gather_and_writes_use_the_same_budget_owners() {
    let load = |file| fs::read_to_string(python_src_dir().join(file)).unwrap();
    for (file, entry, owners, bypasses) in [
        ("frame_index.rs", "select_2d", &["fund_positions", "projection_names", "derive_rows_in", "gather_series_in"][..], &["derive_rows", "take", "host_default"][..]),
        ("frame_index.rs", "read_cell", &["cells", "np_scalar_to_py"], &["frame_in", "host_default"]),
        ("frame_index.rs", "assign_columns", &["fund_positions", "resolve_assignment", "write_cells"], &["admit_bytes", "host_default"]),
        ("frame_reshape.rs", "astype", &["data_columns_in", "derive_transformed_in", "cast_columns"], &["derive_data", "derive_data_in", "derive_frame_in"]),
        ("frame_derive.rs", "derive_transformed_in", &["hold_plan_bytes", "derive_new_series_in"], &["host_default"]),
        ("series_index.rs", "read_rows", &["select_series_in"], &["reindexed", "take", "host_default"]),
        ("series_support.rs", "slice_series", &["select_series_in"], &["take", "host_default"]),
        ("series_support.rs", "select_series_in", &["slice_rows_in_budget", "take_data_stride_in_budget", "checked_positions", "fund_positions", "gather_series_in"], &["take", "host_default"]),
        ("series_support.rs", "gather_series_in", &["take_in_budget"], &["take", "host_default"]),
        ("series_ops.rs", "__setitem__", &["write_rows"], &["try_borrow_mut", "scatter"]),
    ] {
        let source = load(file);
        assert!(entry_uses_owners(&source, entry, owners, bypasses), "{file} {entry}");
    }
}

fn explicit_export_consumes_the_admitted_build(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let stripped = prod_source(source);
    let all = tokens(&stripped);
    let Some(entry) = body(&all, "build_in") else { return false };
    let Some((at, build)) = entry.windows(3).enumerate().find_map(|(at, binding)| match binding {
        [I("let"), I("mut"), I(name)] if entry.get(at + 3) == Some(&P(b'=')) => Some((at, *name)),
        _ => None,
    }) else { return false };
    let Some(end) = entry[at..].iter().position(|token| *token == P(b';')) else { return false };
    let initializer = &entry[at + 4..at + end];
    if !initializer.windows(2).any(|pair| pair == [I("admit_in"), P(b'(')])
        || initializer.last() != Some(&P(b'?'))
    {
        return false;
    }
    let after = &entry[at + end + 1..];
    let borrowed = [P(b'&'), I("mut"), I(build)];
    let finish = [I(build), P(b'.'), I("finish"), P(b'('), P(b')'), P(b'?')];
    let Some(finish_at) = after.windows(finish.len()).position(|pair| pair == finish) else {
        return false;
    };
    ["object_array", "native_to_numpy", "converted_to_numpy"].into_iter().all(|branch| {
        after[..finish_at].windows(7).any(|call| {
            matches!(call, [I(name), P(b'('), I(_), P(b','), ..] if *name == branch)
                && call[4..] == borrowed
        })
    }) && entry.iter().filter(|&&token| token == I(build)).count() == 5
}

fn detached_evaluation_uses_presentation_scope(source: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    let stripped = prod_source(source);
    let all = tokens(&stripped);
    let Some(entry) = body(&all, "with_export") else { return false };
    let Some(scope) = entry.windows(5).find_map(|pattern| match pattern {
        [I("transient"), P(b'('), P(b'|'), I(scope), P(b'|')] => Some(*scope),
        _ => None,
    }) else { return false };
    let Some((at, output)) = entry.windows(21).enumerate().find_map(|(at, pattern)| match pattern {
        [I("let"), I(output), P(b'='), I(_), P(b'.'), I("detach"), P(b'('), P(b'|'), P(b'|'),
            I(_), P(b'.'), I("evaluate_visible_in"), P(b'('), I(_), P(b','), I(_), P(b','),
            I(_), P(b','), I(funds), P(b')')] if *funds == scope => Some((at, *output)),
        _ => None,
    }) else { return false };
    let present = [I("present"), P(b'('), I(output), P(b','), I(scope), P(b')')];
    entry[at + 21..].windows(present.len()).any(|call| call == present)
        && entry.iter().filter(|&&token| token == I(scope)).count() == 3
        && entry.iter().filter(|&&token| token == I(output)).count() == 2
}

#[test]
fn exports_consume_the_caller_plan_and_present_scoped_evaluations() {
    let load = |file| fs::read_to_string(python_src_dir().join(file)).unwrap();
    let numpy = load("numpy_export.rs");
    let explicit = load("numpy_export/explicit.rs");
    let pandas = load("pandas_export.rs");
    let frame = load("frame_io.rs");
    assert!(entry_uses_owners(&numpy, "to_masked_in", &["admit_in"], &["admit", "host_default"]));
    assert!(entry_uses_owners(&pandas, "frame_to_pandas", &["admit_in"], &["admit", "host_default"]));
    assert!(entry_uses_owners(&explicit, "build_in", &["admit_in"], &["admit", "host_default"]));
    assert!(explicit_export_consumes_the_admitted_build(&explicit));
    assert!(entry_uses_owners(&frame, "exec", &["with_export", "build_in", "column_into_numpy", "column_to_numpy_in"], &["evaluate_visible_in"]));
    assert!(entry_uses_owners(&frame, "with_export", &["detach", "evaluate_visible_in", "present"],
        &["with_evaluated_visible_in", "host_default"]));
    assert!(detached_evaluation_uses_presentation_scope(&frame));
}

#[test]
fn a_sibling_using_a_fresh_budget_or_a_host_wrapper_fails_the_owner_gate() {
    let selection = "fn select_series_in(selected: Rows, ledger: Scope) {
        if let Some(range) = selected.range() { return frame.slice_rows_in_budget(range, ledger); }
        if let Some(stride) = selected.stride() { return frame.take_data_stride_in_budget(stride, ledger); }
        let chosen = selected.checked_positions(ledger);
        fund_positions(chosen, ledger); gather_series_in(chosen, ledger);
    }";
    let check = |source: &str| entry_uses_owners(source, "select_series_in",
        &["slice_rows_in_budget", "take_data_stride_in_budget", "checked_positions", "fund_positions", "gather_series_in"],
        &["take", "host_default"]);
    assert!(check(&selection.replace("chosen", "indices").replace("ledger", "operation")));
    assert!(!check(&selection.replace("gather_series_in(chosen, ledger)", "target.take(chosen)")));
    assert!(!check(&selection.replace("gather_series_in(chosen, ledger)",
        "gather_series_in(chosen, MemoryBudget::host_default())")));

    assert!(!check(&selection.replace("slice_rows_in_budget(range, ledger)", "slice_rows(range)")));
    assert!(!check(&selection.replace("take_data_stride_in_budget(stride, ledger)",
        "take_data_stride_in_budget(stride, MemoryBudget::host_default())")));

    let export = "fn build_in(plan: Plan, renamed: Ledger) { plan.admit_in(role, renamed); }";
    let check = |source: &str| entry_uses_owners(source, "build_in", &["admit_in"], &["admit", "host_default"]);
    assert!(check(export));
    assert!(!check(&export.replace("admit_in(role, renamed)", "admit(role)")));
}

#[test]
fn detached_evaluation_and_presentation_keep_one_temporary_scope() {
    let routed = "fn with_export() {
        budget.transient(|funds| {
            let result = interpreter.detach(|| live.evaluate_visible_in(text, bound, options, funds))?;
            present(result, funds)
        })
    }";
    assert!(detached_evaluation_uses_presentation_scope(routed));
    assert!(detached_evaluation_uses_presentation_scope(&routed.replace("funds", "shared")));
    for bypass in [
        routed.replace("options, funds", "options, fresh_scope"),
        routed.replace("present(result, funds)", "present(result, fresh_scope)"),
        routed.replace("interpreter.detach(|| live.evaluate_visible_in", "other_call(|| live.evaluate_visible_in"),
    ] {
        assert!(!detached_evaluation_uses_presentation_scope(&bypass), "{bypass}");
    }
}

#[test]
fn every_explicit_export_branch_must_consume_the_same_admitted_build() {
    let routed = "fn build_in(plan: Plan, funds: Budget) {
        let mut admitted = plan.admit_in(role, funds)?;
        let out = match target {
            Objects => object_array(python, &mut admitted, values)?,
            Native => native_to_numpy(python, &mut admitted, values)?,
            Converted => converted_to_numpy(python, &mut admitted, values)?,
        };
        admitted.finish()?;
        Ok(out)
    }";
    assert!(explicit_export_consumes_the_admitted_build(routed));
    assert!(explicit_export_consumes_the_admitted_build(&routed.replace("admitted", "builder")));
    for branch in ["object_array", "native_to_numpy", "converted_to_numpy"] {
        let bad = routed.replace(
            &format!("{branch}(python, &mut admitted"),
            &format!("{branch}(python, &mut independent"),
        );
        assert!(!explicit_export_consumes_the_admitted_build(&bad), "{branch}");
    }
    assert!(!explicit_export_consumes_the_admitted_build(
        &routed.replace("admitted.finish()?", "independent.finish()?")
    ));
}

#[test]
fn csv_and_epoch_adapters_use_their_shared_owners() {
    let load = |file| fs::read_to_string(python_src_dir().join(file)).unwrap();
    let read = load("readers.rs");
    let write = load("frame_io.rs");
    let scalar = load("scalar.rs");
    assert!(entry_uses_owners(&read, "parse_index_col_option", &["string_items_in_budget"], &["copy_option"]));
    assert!(entry_uses_owners(&write, "to_csv", &["argument_strings_in", "write_path_in_budget", "frame_to_csv_string"], &["optional_argument_strings", "write_csv_path"]));
    let convert = load("convert.rs");
    assert!(entry_uses_owners(&scalar, "parse_timestamp_arg", &["parse_timestamp_value"], &["integer_epoch_ns", "try_py_int_i64"]));
    for entry in ["parse_timestamp_value", "parse_label_in_tz"] {
        assert!(entry_uses_owners(&convert, entry, &["parse_ts_with"], &["integer_epoch_ns", "try_py_int_i64"]));
    }
    assert!(entry_uses_owners(&convert, "parse_ts_with",
        &["integer_epoch_ns", "index_integer", "label_integer"], &["try_py_int_i64"]));
    assert_eq!(prod_source::call_lines(&scalar, "integer_epoch_ns").len(), 0);
    assert_eq!(prod_source::call_lines(&convert, "integer_epoch_ns").len(), 1);

    let input = "fn parse_index_col_option(option: Arg, scope: Ledger) { string_items_in_budget(option, scope); }";
    assert!(!entry_uses_owners(&input.replace("string_items_in_budget(option, scope)", "copy_option(option)"),
        "parse_index_col_option", &["string_items_in_budget"], &["copy_option"]));
}


#[test]
fn pickle_admits_borrowed_overrides_before_reserving_the_directory() {
    use Token::{Ident as I, Punct as P};
    let check = |source: &str| {
        let prod = prod_source(source);
        let code = tokens(&prod);
        let Some(entry) = body(&code, "assignments_ref_in_budget") else { return false };
        let first = |name| entry.windows(2).position(|w| w == [I(name), P(b'(')]);
        matches!(
            (first("charge_persistent"), first("reserve_rows"), first("extend"), first("sort_unstable_by_key")),
            (Some(admit), Some(reserve), Some(fill), Some(sort)) if admit < reserve && reserve < fill && fill < sort
        ) && ["assignments", "clone", "to_owned", "collect", "sort_by"].iter().all(|name| first(name).is_none())
    };
    let writer = fs::read_to_string(python_src_dir().join("pickle.rs")).unwrap();
    assert!(entry_uses_owners(&writer, "pickle_state_in",
        &["assignments_ref_in_budget"], &["assignments", "aggregation_copy_bytes"]));
    let owner = fs::read_to_string(python_src_dir().join("../../volas-time/src/agg.rs")).unwrap();
    assert!(check(&owner));
    assert!(check(&owner.replace("let count", "let override_count").replace("count,", "override_count,").replace("count as u128", "override_count as u128")));
    assert!(!check(&owner.replace("scope.charge_persistent(", "scope.unpriced_override_entries(")));
    assert!(!check(&owner.replace("by_name.extend(self.by_name.iter()", "by_name.extend(self.by_name.clone().iter()")));
}
