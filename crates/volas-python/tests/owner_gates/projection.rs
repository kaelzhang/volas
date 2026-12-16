//! Check the operation budget through each stage of a frame projection.

use super::*;

type ArgumentCheck<'a> = (&'a str, usize, &'a [Token<'a>]);

fn projection_tokens(source: &str) -> Vec<Token<'_>> {
    tokenize_rust(source).into_iter().map(|(_, token)| token).collect()
}

fn projection_uses_one_budget(body: &str, stages: &[ArgumentCheck<'_>]) -> bool {
    projection_uses_budget(&projection_tokens(body), stages, None, None)
}

fn projection_uses_budget(
    tokens: &[Token<'_>],
    stages: &[ArgumentCheck<'_>],
    supplied: Option<&str>,
    scoped_receiver: Option<&str>,
) -> bool {
    use Token::{Ident as I, Punct as P};
    let host_defaults = tokens.windows(2).filter(|pair| *pair == [I("host_default"), P(b'(')]).count();
    let (ledger, declaration_uses, calls_start) = if let Some(ledger) = supplied {
        if host_defaults != 0 {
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
            || host_defaults != 1
        {
            return false;
        }
        (ledger, 1, at + init.len())
    };
    // The declaration and checked arguments are the only uses of this name.
    // This also rejects replacement and shadowing by Rust binding patterns.
    let argument_uses = stages.iter().flat_map(|(_, _, tokens)| *tokens)
        .filter(|&&token| token == I("budget")).count();
    if let Some(method) = scoped_receiver {
        if tokens.windows(4).filter(|pair| *pair == [I(ledger), P(b'.'), I(method), P(b'(')]).count() != 1 {
            return false;
        }
    }
    if tokens.iter().filter(|&&token| token == I(ledger)).count()
        != declaration_uses + argument_uses + (scoped_receiver.is_some() as usize)
    {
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

fn list_uses_its_host_budget(
    tokens: &[Token<'_>], sibling_stages: &[ArgumentCheck<'_>], scoped_receiver: Option<&str>,
) -> bool {
    use Token::{Ident as I, Punct as P};
    let Some((at, list)) = tokens.windows(7).enumerate().find_map(|(at, pattern)| match pattern {
        [I("if"), I("let"), I("Some"), P(b'('), I(list), P(b')'), P(b'=')] => {
            let rest = &tokens[at + 7..];
            let condition_end = rest.iter().position(|token| *token == P(b'{'))?;
            rest[..condition_end].windows(2).any(|pair| pair == [I("string_items_in_budget"), P(b'(')])
                .then_some((at, *list))
        }
        _ => None,
    }) else { return false };
    let borrow = &[P(b'&'), I("mut"), I("budget")][..];
    let mut stages = sibling_stages.to_vec();
    stages.extend([
        ("string_items_in_budget", 1, borrow),
        ("project_with", 1, borrow),
    ]);
    // The input being projected must be the name list produced by this branch.
    let projection = [I("project_with"), P(b'('), P(b'&'), I(list), P(b',')];
    tokens[at..].windows(projection.len()).any(|pair| pair == projection)
        && tokens.iter().filter(|&&token| token == I(list)).count() == 2
        && !tokens.windows(2).any(|pair| pair == [I("string_items"), P(b'(')])
        && projection_uses_budget(tokens, &stages, None, scoped_receiver)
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
    let tokens = projection_tokens(&source);
    let project = prod_source::function_body(&tokens, "project_with").unwrap();
    let header = tokens[..project.start].windows(2)
        .rposition(|pair| pair == [I("fn"), I("project_with")]).unwrap();
    let signature = &tokens[header..project.start];
    let Some(ledger) = signature.windows(5).find_map(|parts| match parts {
        [I(name), P(b':'), P(b'&'), I("mut"), I("MemoryBudget")] => Some(*name),
        _ => None,
    }) else { panic!("projection requires a mutable caller budget") };
    assert!(projection_uses_budget(&tokens[project], &direct, Some(ledger), None));

    let getitem = prod_source::function_body(&tokens, "__getitem__").unwrap();
    let getitem = &tokens[getitem];
    // The slice route returns from its own branch. The remaining projection
    // routes start after the frame's mutable borrow and share a single ledger.
    let borrow_frame = getitem.windows(2).position(|pair| pair == [I("try_borrow_mut"), P(b'(')]).unwrap();
    assert!(list_uses_its_host_budget(&getitem[borrow_frame..], &[
        ("positions", 1, borrow),
        ("derive_rows_in", 2, borrow),
        ("read_column_object_in", 1, borrow),
    ], Some("transient")));

    let source = fs::read_to_string(python_src_dir().join("frame_construct.rs")).unwrap();
    let source = prod_source(&source);
    let tokens = projection_tokens(&source);
    let body = prod_source::function_body(&tokens, "from_frame_projection").unwrap();
    let mut stages = common.to_vec();
    stages.extend([
        ("remask_for_construction", 1, borrow),
        ("try_clone", 0, borrow),
        ("assemble", 3, &[I("budget")][..]),
        ("assemble", 4, &[I("reservation")][..]),
    ]);
    assert!(projection_uses_budget(&tokens[body], &stages, None, None));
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
    let prefix = "let mut funds = MemoryBudget::host_default();";
    let route = "if let Some(names) = probe(string_items_in_budget(key, &mut funds, 0, role, |name| name))? {
        this.project_with(&names, &mut funds, |frame| wrap(frame));
    }";
    let check = |source: &str| list_uses_its_host_budget(&projection_tokens(source), &[], None);
    assert!(check(&format!("{prefix} {route}")));
    assert!(!check(&format!(
        "let mut unrelated = MemoryBudget::host_default(); let mut funds = other; {route}"
    )));
    for replacement in ["funds = other;", "let mut funds: MemoryBudget = other;"] {
        assert!(!check(&format!("{prefix} {replacement} {route}")));
    }
    assert!(!check(&format!(
        "{prefix} for mut funds in ledgers {{ {route} }}"
    )));
    for bypass in [
        route.replace("string_items_in_budget(key, &mut funds, 0, role, |name| name)", "string_items(key, role)"),
        route.replace("string_items_in_budget(key, &mut funds", "string_items_in_budget(key, &mut other"),
        route.replace("project_with(&names, &mut funds", "project_with(&names, &mut other"),
        route.replace("project_with(&names", "project_with(&different_names"),
    ] {
        assert!(!check(&format!("{prefix} {bypass}")), "{bypass}");
    }
}

#[test]
fn supplied_projection_budget_must_reach_each_stage() {
    use Token::Ident as I;
    let ledger = &[I("budget")][..];
    let stages = [("copy_in", 0, ledger), ("project_staged", 2, ledger), ("derive_new_series_in", 3, ledger)];
    let valid = "source.copy_in(budget)?;
        next.project_staged(list, None, budget)?;
        next.derive_new_series_in(data, TfDerivation::Project, credit, budget)?;";
    assert!(projection_uses_budget(&projection_tokens(valid), &stages, Some("budget"), None));
    let renamed = valid.replace("budget", "shared");
    assert!(projection_uses_budget(&projection_tokens(&renamed), &stages, Some("shared"), None));
    for (stage, _, _) in stages {
        let (before, after) = valid.split_once(stage).unwrap();
        for replacement in ["other", "wrapper.budget"] {
            let invalid = format!("{before}{stage}{}", after.replacen("budget", replacement, 1));
            assert!(!projection_uses_budget(&projection_tokens(&invalid), &stages, Some("budget"), None), "{stage}: {replacement}");
        }
    }
    for replacement in ["budget = other;", "let budget: &mut MemoryBudget = other;"] {
        assert!(!projection_uses_budget(&projection_tokens(&format!("{replacement} {valid}")), &stages, Some("budget"), None));
    }
}
