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
fn materialization_owns_ledger_arithmetic_and_admission_signatures() {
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
        "manual .committed() arithmetic or forged MemoryBudget::with_cap outside materialization/:\n{}",
        violations.join("\n"),
    );

    let bad = r#"
        fn bad(budget: &mut MemoryBudget, total: u128) {
            let mut scope = budget.scope();
            let after = scope.committed();
            let g = scope.committed().saturating_sub(after);
            let r = total.saturating_sub(scope.committed());
            let _ = (g, r);
        }
    "#;
    let caught = check_budget_committed_arithmetic("volas-core/src/synthetic.rs", bad);
    assert_eq!(caught.len(), 3, "expected all 3 anti-patterns caught, got: {caught:?}");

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

#[test]
fn indicator_integer_precision_uses_the_core_limit() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let norm = rel.replace('\\', "/");
        let content = fs::read_to_string(&path).expect("read source");
        let prod = prod_source(&content);
        for (idx, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("1u64 << 53") {
                violations.push(format!(
                    "{norm}:{}: hardcoded 1u64 << 53 duplicate (use volas_core::numeric::F64_EXACT_INT): {trimmed}",
                    idx + 1
                ));
            }
            if norm != "live/window.rs" && trimmed.contains("F64_EXACT_INT") {
                violations.push(format!(
                    "{norm}:{}: duplicate F64_EXACT_INT check outside live/window.rs: {trimmed}",
                    idx + 1
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "observation-tail / exact-int owner violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn can_restart_retained_is_called_only_inside_retained_window_is_exact() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    let mut calls = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let norm = rel.replace('\\', "/");
        let content = fs::read_to_string(&path).expect("read source");
        let prod = prod_source(&content);
        let mut current_fn = String::new();
        for (idx, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if let Some(pos) = trimmed.find("fn ") {
                let rest = &trimmed[pos + 3..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    current_fn = name;
                }
            }
            if trimmed.contains("can_restart_retained(")
                && !trimmed.contains("fn can_restart_retained(")
            {
                calls.push((norm.clone(), idx + 1, current_fn.clone(), trimmed.to_string()));
            }
        }
    }
    assert_eq!(
        calls.len(),
        1,
        "expected exactly 1 can_restart_retained call in prod src (inside retained_window_is_exact), got: {calls:?}"
    );
    assert_eq!(calls[0].0, "frame_runtime.rs", "unexpected file: {:?}", calls[0]);
    assert_eq!(
        calls[0].2, "retained_window_is_exact",
        "can_restart_retained must only be called inside retained_window_is_exact, got: {:?}",
        calls[0]
    );
}

#[test]
fn no_spec_bind_live_back_edges() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut violations = Vec::new();

    // 1. types <-> spec: spec/ must not reference crate::types.
    let mut spec_files = Vec::new();
    collect_rs_files(&src.join("spec"), &mut spec_files);
    for path in spec_files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let prod = prod_source(&fs::read_to_string(&path).expect("read spec source"));
        for (idx, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.starts_with("//") && trimmed.contains("crate::types") {
                violations.push(format!("{rel}:{}: spec -> types back-edge: {trimmed}", idx + 1));
            }
        }
    }

    // 2. bind <-> live: bind.rs must not reference crate::live.
    let bind_prod = prod_source(&fs::read_to_string(src.join("bind.rs")).expect("read bind.rs"));
    for (idx, line) in bind_prod.lines().enumerate() {
        let trimmed = line.trim();
        if !trimmed.starts_with("//") && trimmed.contains("crate::live") {
            violations.push(format!("bind.rs:{}: bind -> live back-edge: {trimmed}", idx + 1));
        }
    }

    // 3. operands <-> live: live/ must not reference crate::operands.
    let mut live_files = Vec::new();
    collect_rs_files(&src.join("live"), &mut live_files);
    for path in live_files {
        if is_test_file(&path) {
            continue;
        }
        let rel = path.strip_prefix(&src).unwrap_or(&path).display().to_string();
        let prod = prod_source(&fs::read_to_string(&path).expect("read live source"));
        for (idx, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.starts_with("//") && trimmed.contains("crate::operands") {
                violations.push(format!("{rel}:{}: live -> operands back-edge: {trimmed}", idx + 1));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "spec/bind/live back-edge violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_direct_window_clock_comparison_outside_window_context() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    let mut violations = Vec::new();
    for path in files {
        if is_test_file(&path) {
            continue;
        }
        let norm = path.strip_prefix(&src).unwrap_or(&path).display().to_string().replace('\\', "/");
        if norm == "exec_resume/window_context.rs" {
            continue;
        }
        let prod = prod_source(&fs::read_to_string(&path).expect("read source"));
        for (idx, line) in prod.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.starts_with("//") && trimmed.contains("window_clock ==") {
                violations.push(format!("{norm}:{}: direct window_clock == bypass: {trimmed}", idx + 1));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "direct window_clock == outside exec_resume/window_context.rs:\n{}",
        violations.join("\n")
    );
}

fn check_streaming_admission(path: &str, content: &str) -> Vec<String> {
    use prod_source::Token::{Ident, Punct};

    let runtime = path == "frame_runtime.rs" || path == "replay.rs" || path.starts_with("frame_runtime/");
    let replay = path == "exec_resume.rs" || path.starts_with("exec_resume/");
    let live = path.starts_with("live/");
    if !(runtime || replay || live) || path == "live/snapshot.rs" {
        return Vec::new();
    }
    let production = prod_source(content);
    let tokens = prod_source::tokenize_rust(&production);
    let mut violations = Vec::new();
    for (idx, &(line, token)) in tokens.iter().enumerate() {
        let next = |offset: usize| tokens.get(idx + offset).map(|item| item.1);
        let call = next(1) == Some(Punct(b'('));
        let direct_append = (runtime || replay) && token == Ident("append") && call
            && idx > 0 && tokens[idx - 1].1 == Punct(b'.');
        let legacy_record = replay && matches!(token, Ident("with_raw" | "with_state")) && call;
        let global_state_charge = token == Ident("state_committed") && call;
        let host_budget = token == Ident("host_default") && call
            && !(path == "live/history.rs"
                && production.lines().nth(line - 1).is_some_and(|s| s.contains("Self::with_raw_in(")));
        let late_reservation = runtime && matches!(token, Ident("try_resize_reservation" | "sync_reservation")) && call;
        if direct_append || legacy_record || global_state_charge || host_budget || late_reservation {
            violations.push(format!("{path}:{line}: admission bypass {token:?}"));
        }
    }
    for (idx, line) in production.lines().enumerate() {
        let declaration = line.trim();
        if !declaration.starts_with("//")
            && ((declaration.contains("let _ =") && declaration.contains("try_resize"))
                || (declaration.contains("VolasError::Memory(") && declaration.contains("overflow")))
        {
            violations.push(format!("{path}:{}: admission bypass {declaration}", idx + 1));
        }
    }
    violations
}

#[test]
fn streaming_and_replay_share_the_callers_budget_and_owned_state_accounting() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src, &mut files);
    files.sort();
    let violations: Vec<_> = files.into_iter().filter(|path| !is_test_file(path)).flat_map(|file| {
        let path = file.strip_prefix(&src).unwrap().display().to_string().replace('\\', "/");
        check_streaming_admission(&path, &fs::read_to_string(file).unwrap())
    }).collect();
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn streaming_admission_gate_catches_independent_bypasses() {
    let allowed = r#"
        #[cfg(test)]
        fn test() { let budget = MemoryBudget::host_default(); col.append(&next); }
        fn publish(col: &mut Column, next: &Column, budget: &mut MemoryBudget) {
            col.append_in_budget(next, budget)?;
            let resident = self.budget_owned_state_bytes(budget);
        }
    "#;
    assert!(check_streaming_admission("frame_runtime/install.rs", allowed).is_empty());
    let forbidden = r#"
        fn publish(budget: &mut MemoryBudget) {
            let available = retained - budget.state_committed();
            let ws = MemoryBudget::host_default();
            let _ = frame.try_resize_reservation(budget, bytes, role);
            col.append
                (&part)?;
            return Err(VolasError::Memory("column capacity overflow".into()));
        }
    "#;
    assert_eq!(check_streaming_admission("frame_runtime/install.rs", forbidden).len(), 6);
    assert_eq!(check_streaming_admission("live/mod.rs", "let bytes = peak - budget.state_committed();").len(), 1);
}

fn calls_owner(source: &str, owner: &str) -> bool {
    use prod_source::Token::{Ident, Punct};
    let production = prod_source(source);
    let tokens = prod_source::tokenize_rust(&production);
    tokens.windows(2).enumerate().any(|(idx, pair)| {
        pair[0].1 == Ident(owner)
            && pair[1].1 == Punct(b'(')
            && (idx == 0 || tokens[idx - 1].1 != Ident("fn"))
    })
}

fn body_calls_owner(source: &str, entry: &str, owner: &str) -> bool {
    use prod_source::Token::{Ident, Punct};
    let production = prod_source(source);
    let tokens = prod_source::tokenize_rust(&production);
    let Some(at) = tokens.windows(2).position(|pair| pair[0].1 == Ident("fn") && pair[1].1 == Ident(entry)) else {
        return false;
    };
    let Some(open) = tokens[at + 2..].iter().position(|token| token.1 == Punct(b'{')) else {
        return false;
    };
    let mut depth = 1;
    for pair in tokens[at + open + 3..].windows(2) {
        match pair[0].1 {
            Punct(b'{') => depth += 1,
            Punct(b'}') => {
                depth -= 1;
                if depth == 0 {
                    return false;
                }
            }
            Ident(name) if name == owner && pair[1].1 == Punct(b'(') => return true,
            _ => {}
        }
    }
    false
}

#[test]
fn refresh_and_before_cut_replay_share_prefix_proofs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, owner) in [
        ("frame_runtime/replay_publish.rs", "usable_boundary"),
        ("replay.rs", "usable_boundary"),
        ("replay.rs", "rebind_boundary"),
        ("live/compact.rs", "stage_checkpoint_for_retention_in"),
        ("live/mod.rs", "stage_checkpoint_for_retention_in"),
        ("live/compact.rs", "window_context_is_exact"),
        ("frame_runtime.rs", "window_context_is_exact"),
        ("exec_resume/history.rs", "retained_suffix_start"),
        ("exec_resume/window_context.rs", "earliest_exact_row"),
        ("exec_resume/window_context.rs", "observation_end"),
    ] {
        assert!(calls_owner(&fs::read_to_string(root.join(file)).unwrap(), owner), "{file} must use {owner}");
    }
    for (file, entry, owner) in [
        ("replay.rs", "stage_checkpoint_for_retention_in", "usable_boundary"),
        ("replay.rs", "nearest_in", "usable_boundary"),
        ("exec_resume/window_context.rs", "window_context_is_exact", "exact_from"),
        ("exec_resume/window_context.rs", "retained_suffix_start", "exact_from"),
    ] {
        let source = fs::read_to_string(root.join(file)).unwrap();
        assert!(body_calls_owner(&source, entry, owner), "{file}::{entry} must use {owner}");
    }
}

#[test]
fn prefix_proof_gate_requires_production_calls() {
    for owner in ["usable_boundary", "window_context_is_exact"] {
        let good = format!("fn use_owner() {{ owners::{owner}(source)?; }}");
        let bad = format!("// {owner}(source)\n#[cfg(test)]\nfn test() {{ {owner}(source); }}\nfn {owner}(source: Frame) {{ own_prefix_check(source); }}");
        assert!(calls_owner(&good, owner));
        assert!(!calls_owner(&bad, owner));
    }
    let pass_through = "fn retention(_frame: Frame, reach: Reach) -> usize { reach.lead() }";
    let proved = "fn retention(frame: Frame) { if exact_from(frame) { keep(); } }";
    assert!(!body_calls_owner(pass_through, "retention", "exact_from"));
    assert!(body_calls_owner(proved, "retention", "exact_from"));
}

#[test]
fn checkpoint_capture_planning_uses_typed_owners_without_inline_pricing() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/exec_resume");
    for file in ["plan.rs", "anchor_plan.rs"] {
        let source = fs::read_to_string(dir.join(file)).unwrap();
        let prod = prod_source(&source);
        for forbidden in ["ScaledState::", "compact_ma_capture", "kernel_row_bytes"] {
            assert!(
                !prod.contains(forbidden),
                "exec_resume/{file} must not inline capture layout/pricing (`{forbidden}`)"
            );
        }
    }
    let states = fs::read_to_string(dir.join("states.rs")).unwrap();
    let states_prod = prod_source(&states);
    assert!(
        !states_prod.contains(".name == \"adx\""),
        "exec_resume/states.rs must not select prefix borrowing by literal command name \"adx\""
    );
}

#[test]
fn full_cache_rebind_requires_explicit_publication() {
    let live = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/live");
    let source = fs::read_to_string(live.join("publish.rs")).unwrap();
    let source = prod_source(&source);
    let dispatcher = source.split("fn publish_computed_in(").nth(1).unwrap()
        .split("fn publish_computed_rebind(").next().unwrap();
    assert!(dispatcher.contains("matches!(&publication, CachePublication::RebindInstall { .. })"));
    assert_eq!(dispatcher.matches(".publish_computed_rebind(").count(), 1);
    let (_, gated) = dispatcher.rsplit_once("if rebind_install {").unwrap();
    let (explicit_branch, ordinary_branch) = gated.split_once("frame.set_computed_column(").unwrap();
    assert!(explicit_branch.contains(".publish_computed_rebind("));
    assert!(!ordinary_branch.contains(".publish_computed_rebind("));
}
