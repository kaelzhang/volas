#!/usr/bin/env python3
"""Write (or, with --check, verify) the notices of the third-party crates the wheel links.

The extension module statically links the Rust crates it depends on, so a binary
distribution must carry their licence notices. The set is derived from the locked
dependency graph (`cargo metadata --locked`): every crate reachable from
`volas-python` through normal dependencies on any target, except procedural macros
(they run in the compiler and are not linked) and the workspace's own crates
(their licence is the repository's LICENSE). Each crate's licence files are copied
verbatim from its package; a crate whose package carries none is listed with its
declared licence expression. The output is THIRD-PARTY-LICENSES.txt, shipped in
every wheel and sdist through pyproject.toml's `license-files`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

if __package__:
    from . import build_config as processes
else:
    import build_config as processes

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "THIRD-PARTY-LICENSES.txt"
ROOT_CRATE = "volas-python"
LICENSE_FILE = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|UNLICENSE)([-_.][A-Za-z0-9._-]*)?", re.IGNORECASE)


def metadata() -> dict:
    return json.loads(
        processes.child_output(
            ["cargo", "metadata", "--format-version", "1", "--locked"], cwd=ROOT
        )
    )


def linked(meta: dict) -> list[dict]:
    """The third-party packages linked into the extension, sorted by name and version."""
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    start = next(p["id"] for p in meta["packages"] if p["name"] == ROOT_CRATE and p["source"] is None)
    seen, stack = {start}, [start]
    while stack:
        for dep in nodes[stack.pop()]["deps"]:
            package = packages[dep["pkg"]]
            normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
            macro = any("proc-macro" in t["kind"] for t in package["targets"])
            if normal and not macro and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                stack.append(dep["pkg"])
    third = [packages[i] for i in seen if packages[i]["source"] is not None]
    return sorted(third, key=lambda p: (p["name"], p["version"]))


def notice_files(package: dict) -> list[Path]:
    root = Path(package["manifest_path"]).parent
    files = {p for p in root.iterdir() if p.is_file() and LICENSE_FILE.fullmatch(p.name)}
    if package.get("license_file"):
        files.add(root / package["license_file"])
    return sorted(files, key=lambda p: p.name)


def render(packages: list[dict]) -> str:
    out = [
        "Third-party software linked into the volas extension module",
        "",
        "The volas wheels contain a compiled extension module that statically links the",
        "Rust crates listed below. Each crate is distributed under the licence it",
        "declares; its licence files follow its entry verbatim. volas itself is under",
        "the MIT licence in LICENSE.",
        "",
    ]
    for package in packages:
        out += ["=" * 79, f"{package['name']} {package['version']}"]
        out.append(f"License: {package['license'] or 'see the files below'}")
        if package.get("repository"):
            out.append(f"Repository: {package['repository']}")
        files = notice_files(package)
        if not files:
            out.append("(The crate's package carries no licence file; its declared licence applies.)")
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").rstrip()
            out += ["", f"--- {path.name} ---", "", *[line.rstrip() for line in text.split("\n")]]
        out.append("")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail if the file is out of date")
    args = ap.parse_args()
    text = render(linked(metadata()))
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT.name} is out of date: run python scripts/third_party_licenses.py", file=sys.stderr)
            return 1
        print(f"{OUTPUT.name} lists every linked third-party crate")
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
