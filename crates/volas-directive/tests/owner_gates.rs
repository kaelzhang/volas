use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{
    check_budget_committed_arithmetic, check_duplicate_policy_or_clock_tables,
    check_materialization_admission_signatures, collect_rs_files, is_test_file, prod_source,
};
use volas_core::{Column, DataFrame};
use volas_directive::{execute, parse};

fn scan_duplicate_policy_or_clock_tables(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    collect_rs_files(dir, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(dir).unwrap_or(&path).display().to_string();
        let content = fs::read_to_string(&path).expect("read source");
        violations.extend(check_duplicate_policy_or_clock_tables(&rel, &content));
    }
    violations
}

fn check_missing_column_bypasses(rel: &str, file_name: &str, source: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let prod = prod_source(source);
    let is_live_frame = rel.starts_with("live/") || rel.starts_with("live\\");
    for (idx, line) in prod.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if file_name != "operands.rs" && trimmed.contains("missing_column(") && trimmed.contains(".map_err(") {
            violations.push(format!("{rel}:{}: scattered map_err(missing_column): {trimmed}", idx + 1));
        }
        if file_name != "operands.rs"
            && !is_live_frame
            && trimmed.contains("VolasError::ColumnNotFound(")
            && !trimmed.contains("matches!(")
            && !trimmed.contains('|')
        {
            violations.push(format!("{rel}:{}: direct VolasError::ColumnNotFound construction: {trimmed}", idx + 1));
        }
        if let Some(pos) = trimmed.find(".column(") {
            let prefix = &trimmed[..pos];
            let is_other_receiver = prefix.ends_with("ops")
                || prefix.ends_with("operands")
                || prefix.ends_with("codec");
            if !is_other_receiver
                && trimmed[pos..].contains(")?")
                && !trimmed[pos..].contains(".ok()?")
                && !trimmed[pos..].contains(".map_err(")
            {
                violations.push(format!("{rel}:{}: bare DataFrame::column(?) on execution path: {trimmed}", idx + 1));
            }
        }
    }
    violations
}

#[test]
fn cfg_test_stripper_preserves_production_code_after_midfile_test_items() {
    let sample = r#"
#[cfg(test)]
use something::TestOnly;

#[cfg(test)]
fn helper() {
    let _ = VolasError::ColumnNotFound("ignored".into());
}

fn real_prod(name: &str) -> VolasError {
    VolasError::ColumnNotFound(name.into())
}
"#;
    let caught = check_missing_column_bypasses("synthetic.rs", "synthetic.rs", sample);
    assert_eq!(caught.len(), 1, "expected mid-file prod violation to be caught, got: {caught:?}");
}

#[test]
fn cfg_test_stripper_handles_comments_chars_and_raw_strings() {
    let sample = r###"
#[cfg(test)]
fn helper_with_lexemes() {
    // { unmatched open brace in line comment
    /* { unmatched open brace in /* nested */ block comment */
    let _open = '{';
    let _raw = r#"{ unmatched open brace in raw string"#;
    let _ = VolasError::ColumnNotFound("ignored".into());
}

fn real_prod(name: &str) -> VolasError {
    VolasError::ColumnNotFound(name.into())
}
"###;
    let caught = check_missing_column_bypasses("synthetic.rs", "synthetic.rs", sample);
    assert_eq!(
        caught.len(),
        1,
        "expected exactly 1 prod violation after lexeme-rich test fn, got: {caught:?}"
    );
    assert!(
        caught[0].contains("VolasError::ColumnNotFound(name.into())"),
        "got: {caught:?}"
    );
}

#[test]
fn directive_missing_column_gate_passes_and_catches_bypasses() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let content = fs::read_to_string(&path).expect("read source");
        violations.extend(check_missing_column_bypasses(&rel, file_name, &content));
    }
    assert!(violations.is_empty(), "missing column owner violations:\n{}", violations.join("\n"));

    let bad = "let col = df.column(name).map_err(|_| missing_column(name))?;\nreturn Err(VolasError::ColumnNotFound(name.into()));\nlet bare = df.column(name)?;";
    let caught = check_missing_column_bypasses("synthetic.rs", "synthetic.rs", bad);
    assert_eq!(caught.len(), 3, "expected gate to catch all three missing-column bypasses, got: {caught:?}");
}

#[test]
fn no_duplicate_nan_policy_or_clock_encoding_tables() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let violations = scan_duplicate_policy_or_clock_tables(&src);
    assert!(violations.is_empty(), "duplicate encoding table violations:\n{}", violations.join("\n"));
}

#[test]
fn encoding_table_gate_catches_literal_maps() {
    let bad = r#"
        #[cfg(test)]
        mod tests {
            fn ignored() { let _ = match p { NanPolicy::Propagate => 0, _ => 1 }; }
        }
        let a = match p { NanPolicy::Propagate => 0, NanPolicy::Omit => 1, NanPolicy::Raise => 2 };
        let b = match s { "propagate" => NanPolicy::Propagate, _ => NanPolicy::Omit };
        let c = match ck { Clock::Observations => 0.0, Clock::Positions => 1.0 };
    "#;
    let found = check_duplicate_policy_or_clock_tables("synthetic.rs", bad);
    assert_eq!(found.len(), 3, "expected gate to flag all 3 encoding tables, got: {found:?}");
}

#[test]
fn directive_repeat_executes_through_admitted_compute_owner() {
    let df = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![11.0, 12.0, 9.0, 15.0, 16.0])],
        None,
    )
    .expect("frame");
    let ast = parse("repeat:2@(close>10)").expect("parse repeat");
    let out = execute(&df, &ast, Default::default()).expect("execute repeat");
    let values = out.as_bool().expect("bool output");
    let expected = [None, Some(true), Some(false), Some(false), Some(true)];
    assert_eq!(out.len(), expected.len());
    for (row, exp) in expected.iter().enumerate() {
        assert_eq!(out.is_valid(row).then_some(values[row]), *exp, "row {row}");
    }
}

#[test]
fn budget_accounting_stays_inside_materialization_owner() {
    let crates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let mut violations = Vec::new();
    for crate_name in [
        "volas-core",
        "volas-time",
        "volas-directive",
        "volas-io",
        "volas-arrow",
        "volas-compute",
        "volas-python",
        "volas",
    ] {
        let src_dir = crates_root.join(crate_name).join("src");
        let mut files = Vec::new();
        collect_rs_files(&src_dir, &mut files);
        files.sort();
        for path in files {
            if is_test_file(&path) {
                continue;
            }
            let rel = path.strip_prefix(crates_root).unwrap_or(&path).display().to_string();
            let content = fs::read_to_string(&path).expect("read source");
            violations.extend(check_budget_committed_arithmetic(&rel, &content));
        }
    }
    assert!(
        violations.is_empty(),
        "manual .committed() arithmetic, commit_excluding(), or drop(scope)+charge_persistent outside materialization/:\n{}",
        violations.join("\n"),
    );

    let bad = r#"
        fn bad(budget: &mut MemoryBudget, total: u128) {
            let mut scope = budget.scope();
            let after = scope.committed();
            let g = scope.committed().saturating_sub(after);
            let r = total.saturating_sub(scope.committed());
            scope.commit_excluding(g);
            drop(scope);
            budget.charge_persistent(1, r, "x").unwrap();
        }
    "#;
    let caught = check_budget_committed_arithmetic("volas-core/src/synthetic.rs", bad);
    assert_eq!(caught.len(), 5, "expected all 5 anti-patterns caught, got: {caught:?}");

    let mut sig_violations = Vec::new();
    for rel_path in [
        "volas-core/src/materialization/plan.rs",
        "volas-core/src/materialization/budget.rs",
        "volas-core/src/materialization/alloc.rs",
        "volas-core/src/materialization/mod.rs",
        "volas-core/src/column/plan.rs",
    ] {
        let path = crates_root.join(rel_path);
        let content = fs::read_to_string(&path).expect("read materialization source");
        sig_violations.extend(check_materialization_admission_signatures(rel_path, &content));
    }
    assert!(
        sig_violations.is_empty(),
        "public admission entry points must require &mut BudgetScope instead of &mut MemoryBudget:\n{}",
        sig_violations.join("\n"),
    );

    let bad_sig = r#"
        impl MaterializationPlan {
            pub fn admit_with_conditional_workspace(self, budget: &mut MemoryBudget, slot: WorkspaceSlot) {}
            pub fn admit_peak_and_commit(&mut self, budget: &mut super::MemoryBudget) {}
        }
    "#;
    let caught_sig = check_materialization_admission_signatures("volas-core/src/materialization/plan.rs", bad_sig);
    assert_eq!(caught_sig.len(), 2, "expected both bare-MemoryBudget admission signatures caught, got: {caught_sig:?}");
}
