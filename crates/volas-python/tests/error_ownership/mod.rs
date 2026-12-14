use super::{fs, prod_python_files, prod_source, tokenize_rust, Token};

#[test]
fn python_exception_construction_uses_error_helpers() {
    let mut violations = Vec::new();
    for path in prod_python_files() {
        if path.file_name().is_some_and(|name| name == "errors.rs") {
            continue;
        }
        let raw = fs::read_to_string(&path).expect("read Python binding source");
        let source = prod_source(&raw);
        for tokens in tokenize_rust(&source).windows(4) {
            if let [(_, Token::Ident(ty)), (_, Token::Punct(b':')),
                (_, Token::Punct(b':')), (line, Token::Ident(method))] = tokens
            {
                let bare_err = *ty == "PyErr" && matches!(*method, "new" | "from_type");
                let bare_subclass = ty.starts_with("Py") && ty.ends_with("Error") && *method == "new_err";
                if bare_err || bare_subclass {
                    violations.push(format!("{}:{line}: {ty}::{method}", path.display()));
                }
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn static_gate_no_unmapped_integer_extract_patterns() {
    let int_types = [
        "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize",
    ];
    let mut offenders = Vec::new();
    for path in prod_python_files() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let text = prod_source(&fs::read_to_string(&path).expect("read"));
        check_bare_integer_extracts(name, &text, &int_types, &mut offenders);
        let is_pickle = path.to_string_lossy().contains("pickle");

        // 1. Closure `|...|` containing `.extract::<int>()` without `.map_err(`
        let mut cursor = 0;
        while let Some(bar1_rel) = text[cursor..].find('|') {
            let bar1 = cursor + bar1_rel;
            let Some(bar2_rel) = text[bar1 + 1..].find('|') else {
                break;
            };
            let bar2 = bar1 + 1 + bar2_rel;
            if bar2 == bar1 + 1 {
                let prev_non_ws = text[..bar1].trim_end().as_bytes().last().copied();
                if matches!(
                    prev_non_ws,
                    Some(b')' | b']' | b'}' | b'"' | b'\'')
                        | Some(b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' | b'_')
                ) {
                    cursor = bar2 + 1;
                    continue;
                }
            }
            let body_end = (bar2 + 1 + 300).min(text.len());
            let mut end = body_end;
            while end > bar2 + 1 && !text.is_char_boundary(end) {
                end -= 1;
            }
            let window = &text[bar2 + 1..end];
            let body = window.split(';').next().unwrap_or(window);
            for ty in int_types {
                let pat = format!(".extract::<{ty}>()");
                if let Some(hit) = body.find(&pat) {
                    let snippet = &text[bar1..bar2 + 1 + hit + pat.len()];
                    let tail_start = bar2 + 1 + hit + pat.len();
                    let mut tail_end = (tail_start + 40).min(text.len());
                    while tail_end > tail_start && !text.is_char_boundary(tail_end) {
                        tail_end -= 1;
                    }
                    let tail = &text[tail_start..tail_end];
                    if !snippet.contains(".map_err(") && !tail.trim_start().starts_with(".map_err(")
                    {
                        let lineno = text[..bar1].matches('\n').count() + 1;
                        let first_line = snippet.lines().next().unwrap_or("").trim();
                        offenders.push(format!(
                            "{name}:{lineno}: unmapped closure integer extract: {first_line}"
                        ));
                    }
                }
            }
            cursor = bar2 + 1;
        }

        // 2. `-> PyResult<int> { ... .extract() }` outside pyheap.rs
        if name != "pyheap.rs" {
            for ty in int_types {
                let needle = format!("PyResult<{ty}>");
                let mut pos = 0;
                while let Some(rel) = text[pos..].find(&needle) {
                    let start = pos + rel;
                    let after = &text[start + needle.len()..];
                    if let Some(brace) = after.find('{') {
                        if after[..brace].trim().is_empty() {
                            let body_start = start + needle.len() + brace + 1;
                            let mut body_end = (body_start + 300).min(text.len());
                            while body_end > body_start && !text.is_char_boundary(body_end) {
                                body_end -= 1;
                            }
                            let body = text[body_start..body_end].split('}').next().unwrap_or("");
                            if body.contains(".extract()") && !body.contains(".map_err(") {
                                let lineno = text[..start].matches('\n').count() + 1;
                                offenders.push(format!(
                                    "{name}:{lineno}: unmapped inferred closure integer extract: -> {needle}"
                                ));
                            }
                        }
                    }
                    pos = start + needle.len();
                }
            }
        }

        // 3. Line-level checks
        for (idx, line) in text.lines().enumerate() {
            let lineno = idx + 1;
            if line.contains("match ")
                && line.contains(".getattr(")
                && ["i64", "i128", "u64", "u128"]
                    .iter()
                    .any(|ty| line.contains(&format!("?.extract::<{ty}>()")))
            {
                offenders.push(format!(
                    "{name}:{lineno}: unmapped match getattr integer extract: {}",
                    line.trim()
                ));
            }
            if is_pickle
                && [
                    "entry(state, \"start\")?.extract(",
                    "entry(state, \"step\")?.extract(",
                    "entry(state, \"len\")?.extract(",
                ]
                .iter()
                .any(|p| line.contains(p))
            {
                offenders.push(format!(
                    "{name}:{lineno}: unmapped pickle integer extract: {}",
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Integer extract ownership gate violations:\n{}",
        offenders.join("\n")
    );
}

fn check_bare_integer_extracts(
    name: &str,
    source: &str,
    integer_types: &[&str],
    offenders: &mut Vec<String>,
) {
    use std::collections::BTreeMap;

    let approved = [
        ("arrow.rs", r#"let chunks = obj.getattr("num_chunks")?.extract::<usize>()?;"#),
        ("arrow.rs", r#"let has_nulls = chunk.getattr("null_count")?.extract::<usize>()? != 0;"#),
        ("cell_scalar.rs", "Some(DType::I32) => Ok(Some(Column::i32(vec![item.extract::<i32>()?]))),"),
        ("cell_scalar.rs", "Some(DType::I64) => Ok(Some(Column::i64(vec![item.extract::<i64>()?]))),"),
        ("cell_scalar.rs", "Ok(bytes.extract::<usize>()? as u128)"),
        ("coerce.rs", r#"let raw = obj.call_method1("astype", ("int64",))?.call_method0("item")?.extract::<i64>()?;"#),
        ("pyheap.rs", r#"let basic = ty.getattr("__basicsize__")?.extract::<u128>()?;"#),
        ("pyheap.rs", r#"let gc = if ty.getattr("__flags__")?.extract::<u64>()? & HAVE_GC != 0 { layout.sizes.gc_header } else { 0 };"#),
    ];
    let direct: Vec<_> = integer_types.iter().map(|ty| format!("extract::<{ty}>()?")).collect();
    let mut active = BTreeMap::new();
    let mut pending_match = 0;
    for (idx, line) in source.lines().map(str::trim).enumerate() {
        let number = idx + 1;
        let compact: String = line.chars().filter(|ch| !ch.is_whitespace()).collect();
        let argument_extract = compact
            .split_once("integer_argument(")
            .and_then(|(_, tail)| tail.split_once(")?.extract"))
            .is_some_and(|(args, extract)| !args.contains(')') && (extract.starts_with("()") || extract.starts_with("::<")));
        if !approved.contains(&(name, line))
            && (argument_extract || direct.iter().any(|call| compact.contains(call)))
        {
            offenders.push(format!("{name}:{number}: unmapped integer extract: {line}"));
        }

        if name == "convert.rs" {
            continue;
        }
        if line.contains("integer_argument(") || line.contains("index_integer(") {
            if let Some((binding, _)) = line.strip_prefix("let ").and_then(|stmt| stmt.split_once('=')) {
                let binding = binding.trim();
                let variable = binding.strip_prefix("Some(").and_then(|arg| arg.strip_suffix(')')).unwrap_or(binding);
                active.insert(variable, number + 8);
            } else if line.starts_with("match ") {
                pending_match = number + 3;
            }
        }
        if number <= pending_match {
            if let Some((variable, tail)) = line.strip_prefix("Some(").and_then(|arm| arm.split_once(')')) {
                if tail.trim_start().starts_with("=>") {
                    active.insert(variable.trim(), number + 4);
                }
            }
        }
        active.retain(|_, end| *end >= number);
        if line.contains("applies(") || line.contains(".unwrap_or") || line.contains(".map_err") {
            continue;
        }
        for variable in active.keys() {
            let needle = format!("{variable}.extract");
            let handled = compact.contains(&format!("match{needle}"))
                || (compact.contains("ifletOk(") && compact.contains(&format!(")={needle}")));
            if handled {
                continue;
            }
            if compact.contains(&format!("{needle}(")) || compact.contains(&format!("{needle}::<")) {
                offenders.push(format!("{name}:{number}: unmapped integer binding extract: {line}"));
            }
        }
    }
}
