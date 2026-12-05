#!/usr/bin/env python3
"""Validate the contents of release wheels and source distributions.

The release workflow and the local release build share these checks:

- ``rustflags``: the ``--remap-path-prefix`` flags that make rustc write the
  workspace and the Cargo home (the registry sources of the dependencies) under fixed
  names, ``/volas`` and ``/cargo``, instead of the build machine's directories;
- ``normalize``: the CycloneDX SBOM maturin puts in a wheel names the workspace
  crates by their absolute source path; the workspace root is renamed ``/volas``
  there too, and the wheel's RECORD entry is updated;
- ``finalize-wheel``: retain the linked extension for audit, strip the copy
  in the delivery wheel, and write the final RECORD for the changed members;
- ``check``: every file of each wheel or sdist is searched for the workspace root,
  the Cargo home and the home directory of this machine, and for a Cargo or rustup
  directory under any root; a match fails the release;
- ``check-wheel-typing``: each wheel contains the extension stub and every
  ``.pyi`` / ``py.typed`` file declared by the workspace's Python packages.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePath, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import tomllib
import zipfile

if __package__:
    from .build_config import child_output, run_child, sha
else:
    from build_config import child_output, run_child, sha

WORKSPACE = "/volas"
CARGO = "/cargo"
# A Cargo or rustup directory left in a binary under any root (the workspace root,
# the Cargo home and the home directory are matched exactly besides).
MARKERS = ("/.cargo/registry/", "/.cargo/git/", "/.rustup/", "\\.cargo\\registry\\", "\\.cargo\\git\\", "\\.rustup\\")


def cargo_home() -> Path:
    return Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")


def rustflags(workspace: Path | str, home: Path | str) -> list[str]:
    """Remap the workspace, then the Cargo home (the later mapping wins where both match)."""
    return [f"--remap-path-prefix={workspace}={WORKSPACE}", f"--remap-path-prefix={home}={CARGO}"]


def _spellings(path: PurePath | str) -> set[bytes]:
    native = path if isinstance(path, PurePath) else Path(path)
    text = str(path).rstrip("/\\")
    forms = {text, text.replace("\\", "/"), text.replace("/", "\\")}
    if re.fullmatch(r"[A-Za-z]:", native.drive):
        forms |= {form[0].swapcase() + form[1:] for form in forms}
    return {f.encode() for f in forms if len(f) > 1}


def _file_uri_pattern(path: PurePath | str) -> re.Pattern[bytes]:
    """The absolute file URI spellings used by pathlib and Cargo package IDs."""
    native = path if isinstance(path, PurePath) else Path(path)
    if not native.is_absolute():
        native = Path(native).resolve()
    uri = native.as_uri().encode()

    def percent_spelling(match: re.Match[bytes]) -> bytes:
        escaped = b"(?i:" + match[0] + b")"
        octet = bytes([int(match[0][1:], 16)])
        # Cargo's URL path encoder leaves some printable characters, such as @,
        # literal even when pathlib quotes them. Keep URI delimiters escaped.
        if b"!" <= octet <= b"~" and octet not in b'"#%/<>?\\`{}':
            return b"(?:" + re.escape(octet) + b"|" + escaped + b")"
        return escaped

    pattern = re.sub(rb"%[0-9A-F]{2}", percent_spelling, re.escape(uri))
    pattern = re.sub(rb"^file:///([A-Za-z]):", rb"file:///(?i:\1):", pattern)
    # A workspace prefix ends at a path boundary, never inside a sibling's name.
    return re.compile(pattern.rstrip(b"/") + rb'(?=[/#?"\s]|$)')


def _normalized_sboms(entries, workspace):
    old = _file_uri_pattern(workspace)
    new = PurePosixPath(WORKSPACE).as_uri().encode()
    changed = {}
    for info, data in entries:
        if "/sboms/" in info.filename:
            normalized = old.sub(new, data)
            if normalized != data:
                changed[info.filename] = normalized
    return changed


def _rewrite_wheel(wheel, entries, changed):
    record = next(info.filename for info, _ in entries if info.filename.endswith(".dist-info/RECORD"))
    original_record = next(data for info, data in entries if info.filename == record)
    rows = list(csv.reader(io.StringIO(original_record.decode(), newline="")))
    for row in rows:
        name = row[0]
        if name in changed:
            payload = changed[name]
            digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
            row[1:] = [f"sha256={digest}", str(len(payload))]
    new_record = io.StringIO(newline="")
    csv.writer(new_record, lineterminator="\n").writerows(rows)
    changed[record] = new_record.getvalue().encode()
    with tempfile.TemporaryDirectory(prefix=".wheel-", dir=wheel.parent) as temporary:
        output = Path(temporary) / wheel.name
        with zipfile.ZipFile(output, "w") as out:
            for info, data in entries:
                out.writestr(info, changed.get(info.filename, data))
        output.replace(wheel)


def normalize(wheel: Path, workspace: PurePath | str) -> bool:
    """Rename the workspace root inside the wheel's SBOMs; whether the wheel changed."""
    with zipfile.ZipFile(wheel) as z:
        entries = [(info, z.read(info)) for info in z.infolist()]
    changed = _normalized_sboms(entries, workspace)
    if not changed:
        return False
    _rewrite_wheel(wheel, entries, changed)
    return True


def _strip_native(native, target):
    if target.endswith("-apple-darwin"):
        run_child(["/usr/bin/strip", "-x", native], check=True)
        # The embedded signature must describe the stripped Mach-O bytes.
        run_child(["/usr/bin/codesign", "--force", "--sign", "-", native], check=True)
        return
    if "-linux-" in target:
        option = "--discard-all"
    elif target.endswith("-windows-msvc"):
        option = "--strip-all"
    else:
        raise ValueError(f"unsupported wheel target for native symbol stripping: {target}")
    # The host copy of LLVM handles cross-built ELF and PE images as well.
    libdir = Path(child_output(["rustc", "--print", "target-libdir"], text=True).strip())
    tool = libdir.parent / "bin" / ("llvm-strip.exe" if os.name == "nt" else "llvm-strip")
    run_child([tool, option, native], check=True)


def finalize_wheel(wheel, workspace, audit_dir, target, target_dir):
    """Finish a staged maturin wheel and link its preserved native image to it."""
    with zipfile.ZipFile(wheel) as archive:
        entries = [(info, archive.read(info)) for info in archive.infolist()]
    natives = [
        (info.filename, data) for info, data in entries
        if info.filename.startswith("volas_rs/volas_rs.")
        and info.filename.endswith((".so", ".pyd"))
    ]
    if len(natives) != 1:
        raise ValueError(f"{wheel.name}: expected one volas_rs native extension, got {len(natives)}")
    (member, linked), = natives
    name = PurePosixPath(member).name
    audit_dir.mkdir(parents=True, exist_ok=False)
    preserved = audit_dir / name
    preserved.write_bytes(linked)
    native_debug = {"path": str(preserved), "sha256": hashlib.sha256(linked).hexdigest()}
    if target.endswith("-apple-darwin"):
        bundle = target_dir / target / "release" / "libvolas_rs.dylib.dSYM"
        if bundle.is_dir():
            copied = shutil.copytree(bundle, audit_dir / bundle.name)
            native_debug["dsym"] = {
                "path": str(copied),
                "files": {p.relative_to(copied).as_posix(): sha(p)
                          for p in sorted(copied.rglob("*")) if p.is_file()},
            }
    with tempfile.TemporaryDirectory(prefix=".strip-", dir=wheel.parent) as temporary:
        native = Path(temporary) / name
        native.write_bytes(linked)
        _strip_native(native, target)
        stripped = native.read_bytes()
    changed = _normalized_sboms(entries, workspace)
    changed[member] = stripped
    _rewrite_wheel(wheel, entries, changed)
    return {
        "wheel": str(wheel),
        "wheel_sha256": sha(wheel),
        "native_member": member,
        "native_sha256": hashlib.sha256(stripped).hexdigest(),
        "native_debug": native_debug,
    }


def wheel_typing_files(workspace: Path) -> set[str]:
    """Typing files the source tree at ``workspace`` ships inside a wheel."""
    root = Path(workspace).resolve()
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        raise ValueError(f"{root}: missing pyproject.toml")
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = config.get("project", {})
    maturin = config.get("tool", {}).get("maturin", {})
    manifest = (root / maturin.get("manifest-path", "Cargo.toml")).resolve()
    crate = tomllib.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    module = (
        maturin.get("module-name")
        or crate.get("lib", {}).get("name")
        or project.get("name")
        or crate.get("package", {}).get("name")
    )
    if not module:
        raise ValueError(f"{root}: cannot determine extension module name")
    required = {f"{module}/__init__.pyi"}
    for package in maturin.get("python-packages", ()):
        for path in (root / package).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.relative_to(root).parts
                and (path.suffix == ".pyi" or path.name == "py.typed")
            ):
                required.add(path.relative_to(root).as_posix())
    return required


def check_wheel_typing(wheel: Path, workspace: Path) -> None:
    required = wheel_typing_files(workspace)
    with zipfile.ZipFile(wheel) as archive:
        missing = required.difference(archive.namelist())
    if missing:
        raise ValueError(f"{wheel.name}: missing typing files: {', '.join(sorted(missing))}")


def members(artifact: Path):
    """``(name, bytes)`` of every file in a wheel or a gzipped sdist."""
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as z:
            for info in z.infolist():
                if not info.is_dir():
                    yield info.filename, z.read(info)
    elif artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact, "r:gz") as t:
            for info in t.getmembers():
                if info.isfile():
                    yield info.name, t.extractfile(info).read()
    else:
        raise ValueError(f"not a wheel or an sdist: {artifact}")


def leaks(artifact: Path, workspace: PurePath | str, home: PurePath | str) -> list[str]:
    """Each ``member: path`` of a build-machine path the artifact contains."""
    roots = (workspace, home, Path.home())
    needles = set().union(*map(_spellings, roots), (marker.encode() for marker in MARKERS))
    uris = [_file_uri_pattern(root) for root in roots]
    found = []
    for name, data in members(artifact):
        hits = {needle for needle in needles if needle in data}
        for uri in uris:
            match = uri.search(data)
            if match and not any(needle in match[0] for needle in hits):
                hits.add(match[0])
        found.extend(f"{name}: {hit.decode()}" for hit in sorted(hits))
    return found


def check(artifacts, workspace: PurePath | str, home: PurePath | str) -> None:
    found = [f"{a.name}: {leak}" for a in artifacts for leak in leaks(a, workspace, home)]
    if found:
        raise ValueError("build-machine paths in release artifacts:\n  " + "\n  ".join(found))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["rustflags", "normalize", "finalize-wheel", "check", "check-wheel-typing"])
    ap.add_argument("artifacts", nargs="*", type=Path)
    ap.add_argument("--workspace", type=Path, default=Path.cwd())
    ap.add_argument("--cargo-home", type=Path, default=None)
    ap.add_argument("--audit-dir", type=Path)
    ap.add_argument("--target")
    ap.add_argument("--revision")
    args = ap.parse_args()
    home = args.cargo_home or cargo_home()
    if args.action == "rustflags":
        print(" ".join(rustflags(args.workspace, home)))
        return 0
    if not args.artifacts:
        ap.error("no artifacts given")
    if args.action == "finalize-wheel":
        if len(args.artifacts) != 1 or not all((args.audit_dir, args.target, args.revision)):
            ap.error("finalize-wheel requires one wheel, --audit-dir, --target and --revision")
        manifest = finalize_wheel(args.artifacts[0], args.workspace, args.audit_dir,
                                  args.target, args.workspace / "target")
        manifest.update(target=args.target, revision=args.revision)
        (args.audit_dir / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return 0
    if args.action == "normalize":
        for wheel in args.artifacts:
            print(f"{wheel.name}: {'SBOM normalized' if normalize(wheel, args.workspace) else 'unchanged'}")
        return 0
    try:
        if args.action == "check-wheel-typing":
            for wheel in args.artifacts:
                check_wheel_typing(wheel, args.workspace)
            print(f"typing files present in {len(args.artifacts)} wheel(s)")
            return 0
        check(args.artifacts, args.workspace, home)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"no build-machine paths in {len(args.artifacts)} artifact(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
