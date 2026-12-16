use std::fs;
use std::path::Path;

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use prod_source::{
    check_budget_committed_arithmetic, check_duplicate_policy_or_clock_tables,
    production_rs_files, prod_source,
};

fn scan_duplicate_policy_or_clock_tables(dir: &Path) -> Vec<String> {
    let files = production_rs_files(dir);
    let mut violations = Vec::new();
    for path in files {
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
    let files = production_rs_files(&src);
    let mut violations = Vec::new();
    for path in files {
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
fn materialization_owns_ledger_arithmetic_across_crates() {
    let crates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let mut violations = Vec::new();
    for crate_name in [
        "volas-core",
        "volas-time",
        "volas-directive",
        "volas-io",
        "volas-numeric",
        "volas-arrow",
        "volas-compute",
        "volas-python",
        "volas",
    ] {
        let src_dir = crates_root.join(crate_name).join("src");
        let files = production_rs_files(&src_dir);
        for path in files {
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
}

fn check_integer_precision_owner(path: &str, source: &str) -> Vec<usize> {
    use prod_source::Token::{Ident, Punct};
    let production = prod_source(source);
    let tokens = prod_source::tokenize_rust(&production);
    let mut violations = Vec::new();
    for (i, &(line, token)) in tokens.iter().enumerate() {
        if token == Ident("F64_EXACT_INT") && path != "live/window.rs" {
            violations.push(line);
        }
        if token != Punct(b'<') || tokens.get(i + 1).map(|entry| entry.1) != Some(Punct(b'<')) {
            continue;
        }
        let lhs = tokens[..i].iter().rev().map(|entry| entry.1)
            .find(|token| !matches!(token, Punct(b')') | Ident("u64" | "_u64" | "i64" | "_i64")));
        let mut rhs = tokens[i + 2..].iter().map(|entry| entry.1).skip_while(|token| *token == Punct(b'('));
        let equals_53 = rhs.next() == Some(Punct(b'5')) && rhs.next() == Some(Punct(b'3'))
            && !matches!(rhs.next(), Some(Punct(b'0'..=b'9')));
        let reads_mantissa = tokens[i + 2..].iter().map(|entry| entry.1)
            .take_while(|token| !matches!(token, Punct(b';' | b',' | b'}')))
            .any(|token| token == Ident("MANTISSA_DIGITS"));
        if lhs == Some(Punct(b'1')) && (equals_53 || reads_mantissa) {
            violations.push(line);
        }
    }
    violations
}

#[test]
fn indicator_integer_precision_uses_the_core_limit() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in production_rs_files(&src) {
        let relative = path.strip_prefix(&src).unwrap().display().to_string().replace('\\', "/");
        let source = fs::read_to_string(&path).unwrap();
        let violations = check_integer_precision_owner(&relative, &source);
        assert!(violations.is_empty(), "{relative}: copied integer precision limit at {violations:?}");
    }
    let bad = "let renamed = (1_u64) << (f64::MANTISSA_DIGITS);
let other = 1u64<<53;";
    assert_eq!(check_integer_precision_owner("sample.rs", bad), [1, 2]);
    let good = "let digits = f64::MANTISSA_DIGITS;
let limit = volas_core::numeric::F64_EXACT_INT;";
    assert!(check_integer_precision_owner("live/window.rs", good).is_empty());
}

#[test]
fn no_spec_bind_live_back_edges() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut violations = Vec::new();

    // 1. types <-> spec: spec/ must not reference crate::types.
    let spec_files = production_rs_files(&src.join("spec"));
    for path in spec_files {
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
    let live_files = production_rs_files(&src.join("live"));
    for path in live_files {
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

fn window_clock_field_reads(source: &str) -> Vec<usize> {
    use prod_source::Token::{Ident, Punct};
    let production = prod_source(source);
    prod_source::tokenize_rust(&production).windows(2).filter_map(|pair| {
        match pair {
            [(_, Punct(b'.')), (line, Ident("window_clock"))] => Some(*line),
            _ => None,
        }
    }).collect()
}

#[test]
fn window_clock_field_reads_belong_to_window_context() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in production_rs_files(&src) {
        if path == src.join("exec_resume/window_context.rs") {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read source");
        let violations = window_clock_field_reads(&source);
        assert!(violations.is_empty(), "{}: window clock read at {violations:?}", path.display());
    }
    for source in [
        "options . window_clock != expected",
        "matches!(settings.window_clock, Clock::Positions)",
        "match opts.window_clock { _ => () }",
    ] {
        assert_eq!(window_clock_field_reads(source), [1]);
    }
    assert!(window_clock_field_reads(
        "IndicatorOptions { window_clock: Clock::Positions, ..opts }"
    ).is_empty());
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
        let global_state_charge = token == Ident("state_committed") && call;
        let host_budget = token == Ident("host_default") && call;
        let late_reservation = runtime
            && matches!(token, Ident("sync_reservation" | "try_resize_reservation")) && call;
        if direct_append || global_state_charge || host_budget || late_reservation {
            violations.push(format!("{path}:{line}: admission bypass {token:?}"));
        }
    }
    for (start, binding) in tokens.windows(3).enumerate() {
        if !matches!(binding, [(_, Ident("let")), (_, Ident("_")), (_, Punct(b'='))]) {
            continue;
        }
        let statement = &tokens[start + 3..];
        let end = statement.iter().position(|(_, token)| *token == Punct(b';'))
            .unwrap_or(statement.len());
        let statement = &statement[..end];
        let discards_resize = statement.windows(2).enumerate().any(|(call, pair)| {
            if !matches!(pair, [(_, Ident("try_resize")), (_, Punct(b'('))]) {
                return false;
            }
            let arguments = &statement[call + 2..];
            let mut nested = 0;
            let close = arguments.iter().position(|(_, token)| match token {
                Punct(b'(') => { nested += 1; false }
                Punct(b')') if nested == 0 => true,
                Punct(b')') => { nested -= 1; false }
                _ => false,
            });
            !matches!(close.and_then(|end| arguments.get(end + 1)), Some((_, Punct(b'?'))))
        });
        if discards_resize {
            violations.push(format!("{path}:{}: reservation resize result is discarded", binding[0].0));
        }
    }
    for (index, line) in production.lines().enumerate() {
        let line = line.trim();
        if !line.starts_with("//") && line.contains("VolasError::Memory(") && line.contains("overflow") {
            violations.push(format!("{path}:{}: admission bypass {line}", index + 1));
        }
    }
    violations
}

#[test]
fn serving_census_rejects_a_private_host_budget_regardless_of_local_names() {
    for path in ["live/mod.rs", "live/history/record.rs", "live/lead/selection.rs", "frame_runtime/refresh.rs"] {
        let funded = "fn measure(columns: &[Column], supplied: &mut MemoryBudget) {
            DataFrame::allocated_storage_bytes_in_budget(columns, None, supplied)
        }";
        assert!(check_streaming_admission(path, funded).is_empty());
        let detached = "fn measure(columns: &[Column], supplied: &mut MemoryBudget) {
            let mut independent = MemoryBudget::host_default();
            DataFrame::allocated_storage_bytes_in_budget(columns, None, &mut independent)
        }";
        assert_eq!(check_streaming_admission(path, detached).len(), 1);
    }
}

#[test]
fn streaming_and_replay_share_the_callers_budget_and_owned_state_accounting() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = production_rs_files(&src);
    let violations: Vec<_> = files.into_iter().flat_map(|file| {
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
            frame.try_resize_reservation(budget)?;
            col.append
                (&part)?;
            let _ =
                reservation . try_resize(budget, rows, bytes, role);
            frame.sync_reservation(budget)?;
            return Err(VolasError::Memory("column capacity overflow".into()));
        }
    "#;
    let violations = check_streaming_admission("frame_runtime/install.rs", forbidden);
    assert_eq!(violations.len(), 7);
    assert!(violations.iter().any(|entry| entry.contains("capacity overflow")));
    let formatted = r#"VolasError::Memory(format!("buffer capacity overflow: {size}"))"#;
    assert_eq!(check_streaming_admission("live/mod.rs", formatted).len(), 1);
    let late = "fn publish() { frame.publish_computed_in(name, output, budget)?; frame . try_resize_reservation (budget)?; }";
    assert_eq!(check_streaming_admission("replay.rs", late).len(), 1);
    let permitted = "fn publish() { let _ = renamed.try_resize(supplied, rows, bytes, role)?; }";
    assert!(check_streaming_admission("frame_runtime/install.rs", permitted).is_empty());
    let masked = "fn publish() { let _ = renamed.try_resize(supplied, rows, bytes, role).or(Ok(()))?; }";
    assert_eq!(check_streaming_admission("frame_runtime/install.rs", masked),
        ["frame_runtime/install.rs:1: reservation resize result is discarded"]);
    assert_eq!(check_streaming_admission("frame_runtime/install.rs", "fn finish() { frame.sync_reservation(budget)?; }").len(), 1);
    assert_eq!(check_streaming_admission("live/mod.rs", "let bytes = peak - budget.state_committed();").len(), 1);
}

fn body_calls_owner(source: &str, entry: &str, owner: &str) -> bool {
    use prod_source::Token::{Ident, Punct};
    let production = prod_source(source);
    let tokens: Vec<_> = prod_source::tokenize_rust(&production)
        .into_iter().map(|(_, token)| token).collect();
    let Some(body) = prod_source::function_body(&tokens, entry) else { return false };
    let body = &tokens[body];
    body.windows(2).enumerate().any(|(index, pair)| {
        pair == [Ident(owner), Punct(b'(')] && (index == 0 || body[index - 1] != Ident("fn"))
    })
}

fn rejects_invalid_raw_extent(source: &str, entry: &str) -> bool {
    use prod_source::Token::{Ident as I, Punct as P};
    let production = prod_source(source);
    let tokens: Vec<_> = prod_source::tokenize_rust(&production)
        .into_iter().map(|(_, token)| token).collect();
    let Some(body) = prod_source::function_body(&tokens, entry) else { return false };
    let body = &tokens[body];
    body.windows(2).enumerate().any(|(at, pair)| {
        if pair != [I("if"), P(b'!')] {
            return false;
        }
        let mut callee = &body[at + 2..];
        while matches!(callee, [I(_), P(b':'), P(b':'), ..]) {
            callee = &callee[3..];
        }
        let Some(args) = callee.strip_prefix(&[I("raw_checkpoint_extent_is_valid"), P(b'(')]) else {
            return false;
        };
        let Some(branch) = args.iter().position(|token| *token == P(b'{')) else {
            return false;
        };
        matches!(&args[branch + 1..], [I("return"), I("Err" | "Ok"), ..])
    })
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
        ("live/compact.rs", "retained_prefix_is_exact"),
        ("frame_runtime.rs", "window_context_is_exact"),
        ("exec_resume/history/retention.rs", "retained_suffix_start"),
        ("exec_resume/window_context.rs", "earliest_exact_row"),
        ("exec_resume/window_context.rs", "observation_end"),
    ] {
        assert!(!prod_source::call_lines(&fs::read_to_string(root.join(file)).unwrap(), owner).is_empty(), "{file} must use {owner}");
    }
    for (file, entry, owner) in [
        ("frame_runtime/replay_stage.rs", "stage_checkpoint_for_retention_in", "usable_boundary"),
        ("replay.rs", "nearest_in", "usable_boundary"),
        ("exec_resume/window_context.rs", "window_context_is_exact", "exact_from"),
        ("exec_resume/window_context.rs", "retained_suffix_start", "exact_from"),
        ("exec_resume/window_context.rs", "retained_prefix_is_exact", "exact_from"),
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
        assert!(!prod_source::call_lines(&good, owner).is_empty());
        assert!(prod_source::call_lines(&bad, owner).is_empty());
    }
    let pass_through = "fn retention(_frame: Frame, reach: Reach) -> usize { reach.lead() }";
    let proved = "fn retention(frame: Frame) { if exact_from(frame) { keep(); } }";
    assert!(!body_calls_owner(pass_through, "retention", "exact_from"));
    assert!(body_calls_owner(proved, "retention", "exact_from"));
}

#[test]
fn append_and_folded_append_share_the_row_set_history_owner() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/live/mutate.rs");
    let source = fs::read_to_string(path).unwrap();
    for entry in ["append_rows", "append_folded"] {
        assert!(body_calls_owner(&source, entry, "validate_append_rows"));
    }
    let bypass = "fn append_folded(&mut self, renamed: &DataFrame) { self.check_data_rows(renamed); }";
    assert!(!body_calls_owner(bypass, "append_folded", "validate_append_rows"));
}

#[test]
fn packed_capture_restore_and_replay_share_stage_and_extent_admission() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, entry, owner) in [
        ("exec_resume/window_history.rs", "seal", "commands"),
        ("exec_resume/window_history.rs", "replay", "commands"),
        ("exec_resume/window_history.rs", "commands", "visit_windows"),
        ("exec_resume/window_history.rs", "validate", "visit_windows"),
        ("exec_resume/window_history.rs", "checkpoint_stage_lookbacks", "visit_windows"),
        ("live/snapshot.rs", "with_continuation", "validate_restored_windows"),
        ("live/snapshot.rs", "validate_restored_windows", "validate_restored_window"),
        ("frame_runtime/resume_prep.rs", "validate_restored_window", "replay_raw_in"),
    ] {
        let source = fs::read_to_string(root.join(file)).unwrap();
        assert!(body_calls_owner(&source, entry, owner), "{file}::{entry} must use {owner}");
    }
    for (file, entry) in [
        ("exec_resume/window_history.rs", "seal_leaf"),
        ("exec_resume/history/retention.rs", "seal_checkpoint"),
        ("exec_resume/history/binding.rs", "validate_checkpoint_record"),
    ] {
        let source = fs::read_to_string(root.join(file)).unwrap();
        assert!(rejects_invalid_raw_extent(&source, entry), "{file}::{entry}");
    }
    let routed = "fn validate(candidate: Image) {
        if !history::raw_checkpoint_extent_is_valid(candidate) { return Err(invalid()); }
        Ok(())
    }";
    assert!(rejects_invalid_raw_extent(routed, "validate"));
    for bypass in [
        "fn validate(snapshot: Image) { if snapshot.rows.len() > 4 { return Err(invalid()); } Ok(()) }",
        "fn validate(renamed: Image) { let _ = history::raw_checkpoint_extent_is_valid(renamed); Ok(()) }",
    ] {
        assert!(!rejects_invalid_raw_extent(bypass, "validate"));
    }
}

#[test]
fn checkpoint_capture_planning_uses_typed_owners_without_inline_pricing() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/exec_resume");
    for file in ["plan.rs", "anchor_plan.rs"] {
        let source = fs::read_to_string(dir.join(file)).unwrap();
        let prod = prod_source(&source);
        use prod_source::Token::{Ident, Punct};
        let tokens = prod_source::tokenize_rust(&prod);
        assert!(!tokens.iter().any(|(_, token)| matches!(token, Ident("compact_ma_capture" | "kernel_row_bytes"))),
            "exec_resume/{file} must use the owners of checkpoint layout and pricing");
        assert!(!tokens.windows(3).any(|window| matches!(window,
            [(_, Ident("ScaledState")), (_, Punct(b':')), (_, Punct(b':'))])),
            "exec_resume/{file} must use the owner of scaled-state layout");
    }
    let states = fs::read_to_string(dir.join("states.rs")).unwrap();
    let states_prod = prod_source(&states);
    assert!(
        !states_prod.contains(".name == \"adx\""),
        "exec_resume/states.rs must not select prefix borrowing by literal command name \"adx\""
    );
}

fn cache_rebind_uses_explicit_variants(source: &str) -> bool {
    use prod_source::Token::{Ident as I, Punct as P};
    let production = prod_source(source);
    let tokens: Vec<_> = prod_source::tokenize_rust(&production)
        .into_iter().map(|(_, token)| token).collect();
    let entry = "publish_candidate_in";
    let Some(signature) = tokens.windows(2).position(|part| part == [I("fn"), I(entry)]) else { return false };
    let Some(body) = prod_source::function_body(&tokens, entry) else { return false };
    let parameters = &tokens[signature + 2..body.start - 1];
    let body = &tokens[body];
    let [I("let"), I(rebind_install), P(b'='), I("matches"), P(b'!'), P(b'('), P(b'&'), I(tested), P(b','),
        I("CachePublication"), P(b':'), P(b':'), I("RebindInstall"), P(b'{'), P(b'.'), P(b'.'), P(b'}'), P(b')'), P(b';'),
        I("match"), I(dispatched), P(b'{'), ..] = body else { return false };
    if tested != dispatched || !parameters.windows(3).any(|part| part == [I(tested), P(b':'), I("CachePublication")]) {
        return false;
    }
    if !body.windows(8).any(|part| matches!(part,
        [I("if"), I(local), P(b'{'), I("return"), I(_), P(b'.'), I("publish_computed_rebind"), P(b'(')]
        if local == rebind_install
    )) {
        return false;
    }
    for (variant, owner) in [
        ("RebindWindow", "publish_window_rebind"),
        ("RebindRaw", "publish_checkpoint_rebind"),
        ("RebindState", "publish_checkpoint_rebind"),
    ] {
        let pattern = [I("CachePublication"), P(b':'), P(b':'), I(variant)];
        let Some(arm) = body.windows(pattern.len()).position(|part| part == pattern) else { return false };
        let Some(dispatch) = body[arm + pattern.len()..].windows(2)
            .position(|part| part == [P(b'='), P(b'>')])
        else { return false };
        let target = &body[arm + pattern.len() + dispatch + 2..];
        if !target.starts_with(&[I("self"), P(b'.'), I(owner), P(b'(')]) {
            return false;
        }
    }
    [("publish_computed_rebind", 1), ("publish_window_rebind", 1), ("publish_checkpoint_rebind", 2)]
        .into_iter().all(|(owner, expected)| body.windows(2)
            .filter(|part| *part == [I(owner), P(b'(')]).count() == expected)
}

#[test]
fn cache_rebind_dispatch_is_reserved_for_explicit_variants() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/live/publish.rs");
    assert!(cache_rebind_uses_explicit_variants(&fs::read_to_string(path).unwrap()));
    let routed = "fn publish_candidate_in(candidate: CachePublication<'_>) {
        let requested = matches!(&candidate, CachePublication::RebindInstall { .. });
        match candidate {
            CachePublication::Install { .. } | CachePublication::RebindInstall { .. } => {
                if requested { return staged.publish_computed_rebind(value); }
                staged.publish_computed(value)
            }
            CachePublication::RebindWindow { .. } => self.publish_window_rebind(value),
            CachePublication::RebindRaw(proof) => self.publish_checkpoint_rebind(proof),
            CachePublication::RebindState(proof) => self.publish_checkpoint_rebind(proof),
        }
    }";
    assert!(cache_rebind_uses_explicit_variants(routed));
    let decoy = routed.replace("candidate: CachePublication<'_>", "candidate: CachePublication<'_>, decoy: CachePublication<'_>")
        .replace("matches!(&candidate", "matches!(&decoy");
    assert!(!cache_rebind_uses_explicit_variants(&decoy));
    assert!(!cache_rebind_uses_explicit_variants(&routed.replace("if requested", "if ordinary")));
    assert!(!cache_rebind_uses_explicit_variants(
        &routed.replace("staged.publish_computed(value)", "staged.publish_computed_rebind(value)")
    ));
    assert!(!cache_rebind_uses_explicit_variants(
        &routed.replace("RebindState(proof) => self.publish_checkpoint_rebind", "RebindState(proof) => self.publish_window_rebind")
    ));
}

#[test]
fn ordinary_cache_install_rejects_a_binding_change_without_publishing() {
    use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
    use volas_directive::{
        exec::checkpoint_key, live::{CachePublication, LiveFrame}, lookback::reach, parse,
    };

    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let data = DataFrame::from_columns(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0])], 2).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let options = Default::default();
    let ast = parse("ma:2@close").unwrap();
    let key = checkpoint_key(&ast, |name| (name == "close").then_some(volas_core::DType::F64)).unwrap();
    live.install_computed("signal", (*ast).clone(), options, &mut budget).unwrap();
    let committed = budget.committed();

    let replacement = parse("ma:3@close").unwrap();
    let new_key = checkpoint_key(&replacement, |name| (name == "close").then_some(volas_core::DType::F64)).unwrap();
    let proof = live.checkpoint_binding(new_key.clone(), options, 0, 2).unwrap();
    let error = live.publish_computed_in("signal", CachePublication::Install {
        values: Column::f64(vec![70.0, 80.0]),
        directive: (*replacement).clone(),
        reach: reach(&replacement),
        states: [None, None],
        anchors: Vec::new(),
        options,
        binding_key: new_key,
        source_binding: Some(proof),
    }, &mut budget);
    assert!(matches!(error, Err(VolasError::Value(msg)) if msg == "cache installation requires an explicit rebind"));
    assert_eq!(budget.committed(), committed);
    assert_eq!(live.computed_binding_key("signal"), Some(key.as_ref()));
    let signal = live.frame().column("signal").unwrap();
    assert!(!signal.is_valid(0));
    assert!(signal.is_valid(1));
    assert_eq!(signal.as_f64().unwrap()[1].to_bits(), 3.0_f64.to_bits());
}

#[test]
fn raw_checkpoint_validation_refuses_history_past_the_window_extent() {
    use volas_core::{Column, DataFrame, DType, MemoryBudget, VolasError};
    use volas_directive::{
        exec::{checkpoint_key, validate_checkpoint_record}, live::{Checkpoint, LiveFrame}, parse,
    };

    let values = [9.0, 11.0, 13.0, 17.0];
    let data = DataFrame::from_columns(vec!["close".into()], vec![Column::f64(values.to_vec())], 4).unwrap();
    let live = LiveFrame::new(data).unwrap();
    let ast = parse("ma:3@close").unwrap();
    let options = Default::default();
    let key = checkpoint_key(&ast, |name| (name == "close").then_some(DType::F64)).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    for (start, end) in [(1, 4), (0, 4)] {
        let proof = live.checkpoint_binding(key.clone(), options, start, end).unwrap();
        let raw = vec![("close".into(), Column::f64(values[start..end].to_vec()))];
        let checkpoint = Checkpoint::with_raw_in(proof, raw, &mut budget).unwrap();
        let committed = budget.committed();
        let result = validate_checkpoint_record(&ast, &key, options, start, &checkpoint);
        if start == 1 {
            assert!(result.is_ok(), "{result:?}");
        } else {
            assert!(matches!(result, Err(VolasError::Value(_))));
        }
        assert_eq!(budget.committed(), committed);
    }
}

#[test]
fn visible_float_preflight_and_bounded_execution_share_admission() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let exec = fs::read_to_string(root.join("exec.rs")).unwrap();
    assert!(body_calls_owner(&exec, "validate_visible_indicator_inputs", "validate_f64_inputs_in_range"));
    let service = fs::read_to_string(root.join("live/service.rs")).unwrap();
    assert!(body_calls_owner(&service, "evaluate_visible_in", "validate_visible_indicator_inputs"));
    assert_eq!(prod_source::call_lines(&service, "validate_visible_indicator_inputs").len(), 1);
    let siblings = "fn validate_visible_indicator_inputs(data: Frame) { local_cast_scan(data); }
        fn other() { volas_compute::validate_f64_inputs_in_range(frame); }";
    assert!(!body_calls_owner(siblings, "validate_visible_indicator_inputs", "validate_f64_inputs_in_range"));
    let routed = siblings.replace("local_cast_scan(data)", "volas_compute::validate_f64_inputs_in_range(data)");
    assert!(body_calls_owner(&routed, "validate_visible_indicator_inputs", "validate_f64_inputs_in_range"));
}

#[test]
fn replay_uses_bound_rows_without_accessing_the_live_holder() {
    let uses_live_frame = |source: &str| {
        let production = prod_source(source);
        prod_source::tokenize_rust(&production).into_iter()
            .any(|(_, token)| token == prod_source::Token::Ident("LiveFrame"))
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let replay = fs::read_to_string(root.join("replay.rs")).unwrap();
    assert!(!uses_live_frame(&replay));
    assert!(uses_live_frame("fn replay(owner: &LiveFrame) { owner.frame(); }"));
    assert!(body_calls_owner(&replay, "stage_at_in_budget", "nearest_in"));
}
