#!/usr/bin/env python3
"""Keep PyO3's ``Vec<T>`` extraction out of the Python binding.

PyO3 extracts a ``Vec<T>`` by reserving ``len(obj)`` items before it reads the first:
a ``range(2**50)``, a zero-stride array or a class's ``__len__`` declares that length
with no memory behind it, and the reservation aborts the process. The binding reads
every sequence through ``crate::sequence::sequence_items`` instead.

``make lint`` runs this gate. It compiles the binding's MIR (as an rlib, in its own
target directory) and fails on every call that extracts a type holding a ``Vec`` —
an explicit ``extract::<Vec<…>>``, a ``Vec`` method argument, a derived or typed
``.extract()`` — wherever the type was written or inferred.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

if __package__:
    from . import build_config as processes
else:
    import build_config as processes

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "target" / "sequence-gate"

# `extract::<'_, Vec<…>>`, `extract_argument_with_default::<…, Option<Vec<…>>, …>`,
# a derive's `extract_struct_field::<Vec<…>>`, and `<Vec<…> as FromPyObject>::extract`.
EXTRACTIONS = (
    re.compile(r"\bextract\w*::<[^(]*\bVec<"),
    re.compile(r"<[^ ]*\bVec<.*\bas pyo3::(?:conversion::)?FromPyObject\b"),
)


def violations(mir: str) -> list[tuple[str, str]]:
    """Each ``(function, statement)`` of ``mir`` that extracts a type holding a ``Vec``."""
    found, function = [], "?"
    for line in mir.splitlines():
        if line.startswith(("fn ", "const ", "static ")):
            function = line.split("(", 1)[0][len(line.split(" ", 1)[0]) + 1:]
        elif any(pattern.search(line) for pattern in EXTRACTIONS):
            found.append((function, line.strip()))
    return found


def binding_mir() -> str:
    """The MIR of the ``volas-python`` library, compiled as an rlib (nothing to link)."""
    command = ["cargo", "rustc", "-p", "volas-python", "--lib", "--crate-type", "rlib",
               "--target-dir", str(TARGET), "--", "--emit=mir"]
    processes.run_child(command, cwd=ROOT, check=True)
    emitted = sorted(TARGET.glob("debug/deps/volas_rs*.mir"), key=lambda path: path.stat().st_mtime)
    if not emitted:
        raise SystemExit(f"check_sequence_extraction: no MIR under {TARGET}")
    return emitted[-1].read_text()


def main() -> int:
    found = violations(binding_mir())
    for function, statement in found:
        print(f"{function}: {statement}")
    if found:
        print(f"{len(found)} PyO3 Vec extraction(s): read sequences through crate::sequence::sequence_items",
              file=sys.stderr)
        return 1
    print("no PyO3 Vec extraction in volas-python")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
