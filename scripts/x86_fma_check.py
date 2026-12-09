#!/usr/bin/env python3
"""Check x86-64 release kernels for software fused multiply-add on hot paths."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .build_config import child_output, run_child
    from .toolchain import ROOT, RUST
else:
    from build_config import child_output, run_child
    from toolchain import ROOT, RUST

# Directive batch and resume call into compute's indicator codecs and raw
# kernels. The baseline/fused pairs are emitted by compute and numeric.
KERNEL_CRATES = ("volas-numeric", "volas-compute")
CRATES = (*KERNEL_CRATES, "volas-directive")


def build_assembly():
    target = "x86_64-apple-darwin" if sys.platform == "darwin" else "x86_64-unknown-linux-gnu"
    out = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target").resolve() / "x86-fma-check"
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / (crate + ".s") for crate in CRATES]
    cargo = ["rustup", "run", RUST, "cargo"]
    # Cargo searches the working directory's ancestors even in a nested worktree.
    # Keep the project's own configuration while excluding an enclosing checkout's.
    for name in ("config", "config.toml"):
        config = ROOT / ".cargo" / name
        if config.is_file():
            cargo += ["--config", config]
            break
    with TemporaryDirectory(prefix="volas-x86-fma-") as cwd:
        for crate, path in zip(CRATES, paths):
            run_child(
                [
                    *cargo, "rustc", "--manifest-path", ROOT / "Cargo.toml",
                    "--target-dir", out, "--locked", "--release", "--target", target,
                    "-p", crate, "--lib", "--", f"--emit=asm={path},llvm-ir={path.with_suffix('.ll')}",
                ],
                cwd=cwd, check=True,
            )
    return paths


# Both targets use rustc's AT&T output. The Mach-O assembler adds one underscore.
SYMBOL = r"[A-Za-z_.$][A-Za-z0-9_.$-]*"
BASELINE_COUNTER = "3isa8BASELINE"
LABEL = re.compile(rf"^({SYMBOL}):")
TRANSFER = re.compile(rf"^(?:callq?|j[a-z]+)\s+\*?({SYMBOL})(?:[@\s(]|$)")
LIBM = re.compile(r"^_?fmaf?$")
GOT_FMA = re.compile(r"(?<![\w.])_?fmaf?@GOTPCREL\b")


def cold_functions(ir):
    """LLVM carries #[cold] even on platforms that emit all functions in .text."""
    cold = set(re.findall(r"^attributes #(\d+) = \{[^\n]*\bcold\b", ir, re.M))
    return {name for name, attrs in IR_FUNCTION.findall(ir) if attrs in cold}


@dataclass
class Function:
    calls: set[str] = field(default_factory=set)
    fma_entries: set[str] = field(default_factory=set)
    checks_isa: bool = False
    hot_software: bool = True
    software: int = 0
    hardware: int = 0


def read_assembly(lines, ir_names, macho):
    def normalize(symbol):
        return symbol.removeprefix("_") if macho else symbol

    functions = {}
    fn = None
    for line in lines:
        label = LABEL.match(line)
        if label and (name := normalize(label[1])) in ir_names:
            fn = functions.setdefault(name, Function())
        elif line.lstrip().startswith(".cfi_endproc"):
            fn = None
        elif fn is not None and line.startswith("\t"):
            instruction = line.strip()
            call = TRANSFER.match(instruction)
            fn.checks_isa |= BASELINE_COUNTER in instruction
            if call and not LIBM.fullmatch(call[1]):
                fn.calls.add(normalize(call[1]))
            if (call and LIBM.fullmatch(call[1])) or GOT_FMA.search(instruction):
                fn.software += 1
            if instruction.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
                fn.hardware += 1
    return functions


IR_FUNCTION = re.compile(rf'^define\b.*?@"?({SYMBOL})"?\(.*? #(\d+) [^{{\n]*\{{', re.M)
BLOCK_NAME = r'"?([\w.$-]+)"?'
IR_BLOCK = re.compile(rf"^{BLOCK_NAME}:.*$", re.M)
IR_LABEL = re.compile(rf"\blabel %{BLOCK_NAME}")
IR_CALL = re.compile(rf'\b(?:call|invoke)\b[^@\n]*@"?({SYMBOL})"?\(')
IR_SOFTWARE_FMA = re.compile(r"^(?:llvm\.fma\.|llvm\.fmuladd\.|_?fmaf?$)")
VALUE = r"%[\w.$-]+"
FMA_BIT = str(1 << 56)


def fma_blocks(ir):
    """Follow both selections on an FMA-capable CPU, changing only the baseline switch."""
    headers = list(IR_BLOCK.finditer(ir))
    blocks = {
        header[1]: ir[header.end():end]
        for header, end in zip(headers, [h.start() for h in headers[1:]] + [len(ir)])
    }
    # This is the feature-table bit for FMA in the pinned std_detect. Match
    # its source too, so an unrelated numeric operation cannot prune an edge.
    features = set(re.findall(
        rf"({VALUE}) = (?:load atomic [^\n]*5cache5CACHE|(?:tail )?(?:call|invoke) [^\n]*5cache21detect_and_initialize)",
        ir,
    ))
    counters = set(re.findall(
        rf"({VALUE}) = load atomic i\d+, ptr @[^ ]*{BASELINE_COUNTER}\w*", ir,
    ))
    masked = {
        result
        for result, bits in re.findall(rf"({VALUE}) = and i\d+ ({VALUE}), {FMA_BIT}\b", ir)
        if bits in features
    }
    comparisons = re.findall(
        rf"({VALUE}) = icmp (eq|ne) i\d+ ({VALUE}), 0\b", ir
    )
    branches = {
        label: re.search(
            rf"^ +br i1 ({VALUE}), label %{BLOCK_NAME}, label %{BLOCK_NAME}", block, re.M
        )
        for label, block in blocks.items()
    }
    successors = {label: set(IR_LABEL.findall(block)) & blocks.keys() for label, block in blocks.items()}

    def reachable(entry, baseline):
        zero = {**dict.fromkeys(masked, False), **dict.fromkeys(counters, not baseline)}
        conditions = {dst: zero[src] == (op == "eq") for dst, op, src in comparisons if src in zero}
        active = set()
        pending = [entry] if entry is not None else []
        while pending:
            label = pending.pop()
            if label in active:
                continue
            active.add(label)
            branch = branches[label]
            if branch and branch[1] in conditions:
                pending.append(branch[2] if conditions[branch[1]] else branch[3])
            else:
                pending.extend(successors[label])
        return active

    checks = {dst: op == "eq" for dst, op, src in comparisons if src in counters}
    # A nested dispatcher can be emitted inside an outer baseline arm. Prove
    # its own guard locally so the outer guard does not hide a real entry.
    guarded = [
        (reachable(branch[2] if checks[branch[1]] else branch[3], False),
         reachable(branch[3] if checks[branch[1]] else branch[2], True))
        for branch in branches.values()
        if branch and branch[1] in checks
    ]
    return blocks, reachable(next(iter(blocks), None), False), guarded


def inspect_dispatches(ir, functions):
    for declaration in IR_FUNCTION.finditer(ir):
        name = declaration[1]
        fn = functions.get(name)
        if not fn or not fn.checks_isa:
            continue
        end = ir.index("\n}", declaration.end())
        blocks, active, guarded = fma_blocks(ir[declaration.end():end])
        if not active:
            continue
        calls = {label: set(IR_CALL.findall(body)) for label, body in blocks.items()}
        any_calls = set().union(*calls.values())
        active_calls = set().union(*(calls[label] for label in active))
        for enabled, baseline in guarded:
            enabled_calls = set().union(*(calls[label] for label in enabled))
            baseline_calls = set().union(*(calls[label] for label in baseline))
            fn.fma_entries.update(fn.calls & (enabled_calls - baseline_calls))
        fn.calls.difference_update(any_calls - active_calls)
        if any(IR_SOFTWARE_FMA.search(call) for call in any_calls):
            fn.hot_software = any(IR_SOFTWARE_FMA.search(call) for call in active_calls)


def dispatch_owner(symbol, role):
    # Rust legacy symbols encode each path component by its length, including
    # closures nested under the macro-generated functions.
    if symbol.startswith("_ZN"):
        match = re.search(rf"(?<!\d){len(role)}{role}(?=\d|E)", symbol)
        if match:
            return symbol[:match.start()]
    return None


def inspect(modules):
    """Find libm edges on fused call paths and in undispatched hot kernels."""
    definitions = defaultdict(list)
    for module, (functions, _) in enumerate(modules):
        for name, fn in functions.items():
            definitions[name].append((module, name, fn))

    def callees(module, targets):
        local = modules[module][0]
        for target in sorted(targets):
            if target in local:
                yield module, target, local[target]
            else:
                yield from definitions.get(target, ())

    fused = {
        (owner, name): target
        for module, (functions, _) in enumerate(modules)
        for fn in functions.values()
        for owner, name, target in callees(module, fn.fma_entries)
        if dispatch_owner(name, "fused")
    }
    owners = {dispatch_owner(name, "fused") for _, name in fused}
    paths = {key: (key[1],) for key in fused}
    queue = deque((module, name, fn) for (module, name), fn in fused.items())
    while queue:
        module, name, fn = queue.popleft()
        for other, callee, body in callees(module, fn.calls):
            key = other, callee
            if key not in paths and callee not in modules[other][1]:
                paths[key] = (*paths[module, name], callee)
                queue.append((other, callee, body))

    violations = []
    for module, (functions, cold) in enumerate(modules):
        for name, fn in functions.items():
            key = module, name
            if fn.hardware and key not in paths and name not in cold:
                violations.append(("hardware FMA outside dispatch", (name,), fn.hardware))
            if not fn.software or not fn.hot_software or name in cold:
                continue
            if key in paths:
                violations.append(("libm reachable from FMA", paths[key], fn.software))
            elif dispatch_owner(name, "baseline") not in owners:
                # A standalone scalar helper can put a libm call in the outer
                # loop just as surely as an inlined mul_add in the loop body.
                violations.append(("undispatched libm", (name,), fn.software))
    return fused, violations


def check(paths):
    modules = []
    for path in paths:
        ir = path.with_suffix(".ll").read_text()
        ir_names = {symbol for symbol, _ in IR_FUNCTION.findall(ir)}
        macho = bool(re.search(r'^target triple = "x86_64-apple-', ir, re.M))
        with path.open() as assembly:
            functions = read_assembly(assembly, ir_names, macho)
        cold = cold_functions(ir)
        inspect_dispatches(ir, functions)
        software = sum(fn.software for fn in functions.values())
        hardware = sum(fn.hardware for fn in functions.values())
        print(
            f"{path.stem}: {len(functions)} functions, {len(functions.keys() & cold)} cold, "
            f"{software} libm references, {hardware} FMA instructions",
            flush=True,
        )
        if not functions:
            raise SystemExit(f"{path.stem}: no functions found in assembly")
        if path.stem != "volas-directive" and not (software and hardware):
            raise SystemExit(f"{path.stem}: expected both baseline and FMA code")
        modules.append((functions, cold))
    fused, violations = inspect(modules)
    if violations:
        symbols = sorted({name for _, chain, _ in violations for name in chain})
        demangler = shutil.which("c++filt")
        names = dict(zip(symbols, child_output(
            [demangler, "-n"], input="\n".join(symbols) + "\n", text=True,
        ).splitlines(), strict=True)) if demangler else dict(zip(symbols, symbols))
        for reason, chain, count in sorted(set(violations)):
            print(f"{reason} ({count} references): " + " -> ".join(names[name] for name in chain))
    print(f"x86 FMA gate: {len(fused)} fused functions, {len(violations)} violations")
    return bool(violations)


if __name__ == "__main__":
    sys.exit(check(build_assembly()))
