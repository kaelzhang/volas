//! Check the operation budget through each stage of a frame projection.

use super::*;

type ArgumentCheck<'a> = (&'a str, usize, &'a [Token<'a>]);

fn projection_uses_one_budget(body: &str, stages: &[ArgumentCheck<'_>]) -> bool {
    projection_uses_budget(body, stages, None)
}

fn projection_uses_budget(body: &str, stages: &[ArgumentCheck<'_>], supplied: Option<&str>) -> bool {
    use Token::{Ident as I, Punct as P};
    let tokens: Vec<_> = tokenize_rust(body).into_iter().map(|(_, token)| token).collect();
    let (ledger, declaration_uses, calls_start) = if let Some(ledger) = supplied {
        if !call_lines(body, "host_default").is_empty() {
            return false;
        }
        (ledger, 0, 0)
    } else {
        let init = [P(b'='), I("MemoryBudget"), P(b':'), P(b':'), I("host_default")];
        let Some(at) = tokens.windows(init.len()).position(|window| window == init) else {
            return false;
        };
        let Some(I(ledger)) = at.checked_sub(1).and_then(|at| tokens.get(at)).copied() else {
            return false;
        };
        if at < 3 || tokens[at - 3..at - 1] != [I("let"), I("mut")]
            || call_lines(body, "host_default").len() != 1
        {
            return false;
        }
        (ledger, 1, at + init.len())
    };
    // The declaration and checked arguments are the only uses of this name.
    // This also rejects replacement and shadowing by Rust binding patterns.
    let argument_uses = stages.iter().flat_map(|(_, _, tokens)| *tokens)
        .filter(|&&token| token == I("budget")).count();
    if tokens.iter().filter(|&&token| token == I(ledger)).count() != declaration_uses + argument_uses {
        return false;
    }
    stages.iter().all(|&(stage, slot, expected)| {
        let mut calls = tokens.windows(2).enumerate().filter(|(_, pair)| *pair == [I(stage), P(b'(')]);
        let Some((at, _)) = calls.next() else { return false; };
        if at < calls_start || calls.next().is_some() {
            return false;
        }
        call_arguments(&tokens[at + 2..]).and_then(|args| args.get(slot).copied()).is_some_and(|arg| {
            arg.iter().copied().eq(expected.iter().map(|token| match token {
                I("budget") => I(ledger),
                other => *other,
            }))
        })
    })
}

fn call_arguments<'a, 'src>(tokens: &'a [Token<'src>]) -> Option<Vec<&'a [Token<'src>]>> {
    use Token::{Ident as I, Punct as P};
    let mut args = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    let mut closure_parameters = false;
    for (at, token) in tokens.iter().copied().enumerate() {
        match token {
            P(b'(' | b'[' | b'{') => depth += 1,
            P(b')') if depth == 0 => {
                if start < at {
                    args.push(&tokens[start..at]);
                }
                return Some(args);
            }
            P(b')' | b']' | b'}') => depth -= 1,
            P(b'|') if depth == 0 && (closure_parameters || matches!(&tokens[start..at], [] | [I("move")])) => {
                closure_parameters = !closure_parameters;
            }
            P(b',') if depth == 0 && !closure_parameters => {
                args.push(&tokens[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    None
}

fn list_uses_its_host_budget(body: &str) -> bool {
    use Token::{Ident as I, Punct as P};
    projection_uses_one_budget(body, &[
        ("project_with", 0, &[P(b'&'), I("list")]),
        ("project_with", 1, &[P(b'&'), I("mut"), I("budget")]),
    ])
}

#[test]
fn frame_projection_entries_pass_one_budget_to_each_stage() {
    use Token::{Ident as I, Punct as P};
    let borrow = &[P(b'&'), I("mut"), I("budget")][..];
    let common = [("copy_in", 0, borrow), ("project_staged", 2, borrow), ("derive_new_series_in", 3, borrow)];
    let ledger = &[I("budget")][..];
    let direct = [("copy_in", 0, ledger), ("project_staged", 2, ledger), ("derive_new_series_in", 3, ledger)];
    let source = fs::read_to_string(python_src_dir().join("frame_access.rs")).unwrap();
    let source = prod_source(&source);
    let (signature, body) = source.split_once("fn project_with<T>(").unwrap().1.split_once('{').unwrap();
    assert!(signature.contains("budget: &mut MemoryBudget,"));
    let body = body.split_once("\n    }").unwrap().0;
    assert!(projection_uses_budget(body, &direct, Some("budget")));
    let list_route = source.split_once("let frame = py.detach(|| {").unwrap().1
        .split_once("\n            })?;").unwrap().0;
    assert_eq!(call_lines(list_route, "host_default").len(), 1);
    assert!(list_uses_its_host_budget(list_route));

    let source = fs::read_to_string(python_src_dir().join("frame_construct.rs")).unwrap();
    let source = prod_source(&source);
    let body = source.split_once("fn from_frame_projection(").unwrap().1.split_once("\n    }").unwrap().0;
    let mut stages = common.to_vec();
    stages.extend([
        ("remask_for_construction", 1, borrow),
        ("try_clone", 0, borrow),
        ("assemble", 3, &[I("budget")][..]),
        ("assemble", 4, &[I("reservation")][..]),
    ]);
    assert!(projection_uses_one_budget(body, &stages));
}

#[test]
fn projection_gate_rejects_a_separate_ledger_at_each_stage() {
    use Token::{Ident as I, Punct as P};
    let borrow = &[P(b'&'), I("mut"), I("budget")][..];
    let stages = [("copy_in", 0, borrow), ("project_staged", 2, borrow), ("derive_new_series_in", 3, borrow)];
    let valid = "let mut budget = MemoryBudget::host_default();
        source.copy_in(&mut budget)?;
        next.project_staged(list, None, &mut budget)?;
        next.derive_new_series_in(data, TfDerivation::Project, credit, &mut budget)?;";
    assert!(projection_uses_one_budget(valid, &stages));
    let renamed = valid.replace("mut budget", "mut room").replace("host_default()", "host_default
()");
    assert!(projection_uses_one_budget(&renamed, &stages));
    let second = valid.replace("next.project_staged", "let more = MemoryBudget::host_default(); next.project_staged");
    assert!(!projection_uses_one_budget(&second, &stages));
    let shadow = valid.replace("next.project_staged", "let mut budget = other; next.project_staged");
    assert!(!projection_uses_one_budget(&shadow, &stages));
    for (stage, _, _) in stages {
        let (before, after) = valid.split_once(stage).unwrap();
        let invalid = format!("{before}{stage}{}", after.replacen("&mut budget", "&mut other", 1));
        assert!(!projection_uses_one_budget(&invalid, &stages));
    }
}

#[test]
fn list_projection_rejects_a_decoy_or_replaced_host_budget() {
    let prefix = "let mut budget = MemoryBudget::host_default();";
    let call = "this.project_with(&list, &mut budget, |frame| wrap(frame));";
    assert!(list_uses_its_host_budget(&format!("{prefix} {call}")));
    assert!(!list_uses_its_host_budget(&format!(
        "let mut unrelated = MemoryBudget::host_default(); let mut budget = other; {call}"
    )));
    for replacement in ["budget = other;", "let mut budget: MemoryBudget = other;"] {
        assert!(!list_uses_its_host_budget(&format!("{prefix} {replacement} {call}")));
    }
    assert!(!list_uses_its_host_budget(&format!(
        "{prefix} for mut budget in ledgers {{ {call} }}"
    )));
}

#[test]
fn supplied_projection_budget_must_reach_each_stage() {
    use Token::Ident as I;
    let ledger = &[I("budget")][..];
    let stages = [("copy_in", 0, ledger), ("project_staged", 2, ledger), ("derive_new_series_in", 3, ledger)];
    let valid = "source.copy_in(budget)?;
        next.project_staged(list, None, budget)?;
        next.derive_new_series_in(data, TfDerivation::Project, credit, budget)?;";
    assert!(projection_uses_budget(valid, &stages, Some("budget")));
    for (stage, _, _) in stages {
        let (before, after) = valid.split_once(stage).unwrap();
        for replacement in ["other", "wrapper.budget"] {
            let invalid = format!("{before}{stage}{}", after.replacen("budget", replacement, 1));
            assert!(!projection_uses_budget(&invalid, &stages, Some("budget")), "{stage}: {replacement}");
        }
    }
    for replacement in ["budget = other;", "let budget: &mut MemoryBudget = other;"] {
        assert!(!projection_uses_budget(&format!("{replacement} {valid}"), &stages, Some("budget")));
    }
}
