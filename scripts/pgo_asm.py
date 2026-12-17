#!/usr/bin/env python3
"""Report final-wheel assembly separately; never rewrite normal baselines."""

import argparse
import json
import re
from pathlib import Path

from build_config import sha, source_hash
from build_pair import manifest
from build_release import output


from asm_symbols import is_branch, is_call, parse, stack_access_indices, target_operand
from asm_references import References, disassemble



def _forwarding_wrapper_call(text, wrapper, target):
    """Return ``(line, statement)`` if ``pub fn <wrapper>`` forwards directly to ``<target>(...)``."""
    matches = list(re.finditer(
        rf"^\s*pub\s+fn\s+{re.escape(wrapper)}\b[^{{]*\{{([^{{}}]*)\}}",
        text,
        re.MULTILINE,
    ))
    if len(matches) != 1:
        return None
    match = matches[0]
    base = text.count("\n", 0, match.start(1)) + 1
    body = [
        (base + offset, line.strip())
        for offset, line in enumerate(match.group(1).splitlines())
        if line.strip() and not line.strip().startswith("//")
    ]
    if len(body) != 1 or not re.fullmatch(rf"{re.escape(target)}\([^;]*\)", body[0][1]):
        return None
    return body[0]


def _unique_callsite(text, callee):
    """Return ``(line, statement)`` if ``.<callee>(...)`` appears at one non-comment call site."""
    call = re.compile(rf"\.{re.escape(callee)}\(")
    hits = [
        (n + 1, line.strip())
        for n, line in enumerate(text.splitlines())
        if call.search(line.split("//", 1)[0])
    ]
    return hits[0] if len(hits) == 1 else None


def _execute_callsite(text):
    if _forwarding_wrapper_call(text, "execute", "execute_in") is None:
        return None
    match = re.search(
        r"^pub fn execute_in\b[^{}]*\{([^{}]*)\}", text, re.MULTILINE
    )
    if match is None:
        return None
    body = [line.strip() for line in match[1].strip().splitlines() if line.strip()]
    expected_prefix = [
        "let mut scope = budget.scope();",
        "let node = crate::bind::bind_for_execution(frame, directive).map_err(ServiceError::execution)?;",
    ]
    expected_call = (
        "let values = execute_frame_in(Frame::new(frame).with_options(options), &node, &mut scope)"
        ".map_err(ServiceError::execution)?;"
    )
    expected_suffix = [
        "values.admit_storage_in(&mut scope)?;",
        "scope.commit();",
        "Ok(values)",
    ]
    if len(body) not in (6, 7) or body[:2] != expected_prefix or body[-3:] != expected_suffix:
        return None
    call_lines = body[2:-3]
    if "".join(call_lines) != expected_call:
        return None
    statement = call_lines[0]
    line = text.count("\n", 0, match.start(1) + match[1].index(statement)) + 1
    return line, statement


def _exact_symbol(symbol, path):
    return re.fullmatch(r"_?" + re.escape(path) + r"(?:::h[0-9a-f]{16})?", symbol)


def inline_carriers(source, functions):
    """Locate source-reviewed containers, never count an absent body as zero.

    Linked release libraries omit wrapper/inlined symbols after LTO. These
    mappings retain the entire actual container for review; its instruction
    count is not an isolated count for the missing inventory function.
    Source provenance is checked by the entry point before using mappings.
    """
    path = "crates/volas-directive/src/exec.rs"
    location = _execute_callsite((source / path).read_text())
    hits = [s for s in functions if _exact_symbol(s, "volas_directive::exec::execute_frame_in")]
    if not location or not hits:
        return {}
    line, statement = location
    return {"execute": {
        "kind": "forwarding-wrapper-target",
        "source": {"path": path, "line": line, "statement": statement},
        "containers": hits,
        "isolated_instruction_count": None,
    }}


FORMING_PATHS = {
    "CheckpointFold::candidate": "volas_time::fold_input::bound::CheckpointFold::candidate",
    "FormingBar::fold_bar_inner": "volas_time::forming_bar::FormingBar::fold_bar_inner",
    "PreparedCheckpoint::land_checked": "volas_time::fold_input::bound::PreparedCheckpoint::land_checked",
}


def inventory_functions(name, functions, crate=None):
    if name in FORMING_PATHS:
        path = FORMING_PATHS[name]
        hits = {s: f for s, f in functions.items() if _exact_symbol(s, path)}
        if name == "CheckpointFold::candidate":
            # A second specialization can serve a different fold entry. Resolve
            # the call from land_checked as in the per-crate assembly gate.
            calls = {
                int(target[1], 16)
                for s, f in functions.items()
                if _exact_symbol(s, FORMING_PATHS["PreparedCheckpoint::land_checked"])
                for instruction in f["instructions"]
                if is_call(instruction["text"]) and (target := target_operand(instruction["text"]))
            }
            hits = {s: f for s, f in hits.items() if f["address"] in calls}
            if len(hits) != 1:
                return {}
        return hits
    if (crate, name) == ("volas-directive", "execute"):
        return {s: f for s, f in functions.items() if _exact_symbol(s, "volas_directive::exec::execute")}
    pattern = re.compile(r"::" + re.escape(name) + r"(?:\(|::|$)")
    return {s: f for s, f in functions.items() if pattern.search(s)}


def inventory_complete(functions, missing):
    return not missing and not any(
        "@unresolved(" in i for f in functions.values() for i in f["normalized"]
    )


def read_base_report(path):
    report = json.loads((path / "report.json").read_text())
    if (
        not isinstance(report, dict)
        or "missing_symbols" not in report
        or not isinstance(report["missing_symbols"], list)
        or not all(isinstance(name, str) for name in report["missing_symbols"])
    ):
        raise ValueError("base report missing_symbols must be present and a list of strings")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-report", type=Path)
    ap.add_argument("--source", type=Path, help="matching source for reviewed LTO containers")
    args = ap.parse_args()
    build = manifest(args.site)
    if args.source and source_hash(args.source) != build["identity"]["source"]:
        raise ValueError("inline report source provenance mismatch")
    debug = build["native_debug"]
    lib = Path(debug["path"])
    if sha(lib) != debug["sha256"]:
        raise ValueError("unstripped native library hash mismatch")
    host = next(
        line.split(": ")[1]
        for line in output(["rustc", "-Vv"]).splitlines()
        if line.startswith("host:")
    )
    objdump = (
        Path(output(["rustc", "--print", "sysroot"]))
        / "lib/rustlib"
        / host
        / "bin/llvm-objdump"
    )
    text = disassemble(objdump, lib, output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "final-library.asm").write_text(text + "\n")
    functions = parse(text)
    references = References(text, functions)
    inventory = [
        line.split("|", 2)[:2]
        for line in Path(__file__)
        .with_name("hot_asm_inventory.txt")
        .read_text()
        .splitlines()
        if line
    ]
    carriers = inline_carriers(args.source, functions) if args.source else {}
    selected, missing, standalone_missing, inline_sites = {}, [], [], {}
    for crate, name in inventory:
        hits = inventory_functions(name, functions, crate)
        if not hits:
            standalone_missing.append(name)
            if name in carriers:
                inline_sites[name] = carriers[name]
                hits = {s: functions[s] for s in carriers[name]["containers"]}
            else:
                missing.append(name)
        for symbol, f in hits.items():
            ins = f["instructions"]
            if not ins:
                raise ValueError(f"empty instruction body in final library: {symbol}")
            addresses = {i["address"]: n for n, i in enumerate(ins)}
            normalized, edges, calls = [], [], []
            for n, i in enumerate(ins):
                body = i["text"]
                target = target_operand(body)
                if (
                    target
                    and int(target[1], 16) in addresses
                    and not references.instruction_relocations(i, f)
                ):
                    dest = addresses[int(target[1], 16)]
                    if is_branch(body):
                        edges.append([n, dest])
                body = references.normalize(i, f, addresses)
                normalized.append(body)
                if is_call(body):
                    calls.append(body)
            selected[symbol] = dict(
                address=f["address"],
                mod32=f["address"] % 32,
                mod64=f["address"] % 64,
                normalized=normalized,
                cfg_edges=edges,
                calls=calls,
                stack_accesses=[normalized[i] for i in stack_access_indices(f)],
                # A load/store does not establish why the compiler used memory.
                confirmed_spills=[],
                unresolved_references=[i for i in normalized if "@unresolved(" in i],
                nop=sum(i == "nop" for i in normalized),
                non_nop=sum(i != "nop" for i in normalized),
            )
    report = {
        "build": build,
        "functions": selected,
        "missing_symbols": missing,
        "standalone_missing_symbols": standalone_missing,
        "inline_sites": inline_sites,
        "status": "review-required",
        "comparison_complete": inventory_complete(selected, missing),
    }
    base_missing = []
    if args.base_report:
        base_report = read_base_report(args.base_report)
        base = base_report["functions"]
        base_missing = base_report["missing_symbols"]
        report["base_missing_symbols"] = base_missing
        report["added"] = sorted(selected.keys() - base.keys())
        report["removed"] = sorted(base.keys() - selected.keys())
        report["modified"] = sorted(
            s
            for s in selected.keys() & base.keys()
            if selected[s]["normalized"] != base[s]["normalized"]
            or any("@unresolved(" in i for i in selected[s]["normalized"] + base[s]["normalized"])
        )
        report["comparison_complete"] &= inventory_complete(base, base_missing)
        report["changed"] = sorted(
            report["added"] + report["removed"] + report["modified"]
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if missing:
        raise ValueError(
            f"final library missing inventory symbols (inlining must be reviewed): {missing}"
        )
    if base_missing:
        raise ValueError(f"base report missing inventory symbols: {base_missing}")
    print("PGO final-library report: review required; normal baseline unchanged")


if __name__ == "__main__":
    main()
