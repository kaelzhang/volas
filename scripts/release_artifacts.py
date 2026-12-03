#!/usr/bin/env python3
"""Validate the contents of release wheels and source distributions.

The release workflow and the local release build share these checks:

- ``rustflags``: the ``--remap-path-prefix`` flags that make rustc write the
  workspace and the Cargo home (the registry sources of the dependencies) under fixed
  names, ``/volas`` and ``/cargo``, instead of the build machine's directories;
- ``normalize``: the CycloneDX SBOM maturin puts in a wheel names the workspace
  crates by their absolute source path; the workspace root is renamed ``/volas``
  there too, and the wheel's RECORD entry is updated;
- ``check``: every file of each wheel or sdist is searched for the workspace root,
  the Cargo home and the home directory of this machine, and for a Cargo or rustup
  directory under any root; a match fails the release;
- ``check-wheel-typing``: each wheel contains the extension stub and every
  ``.pyi`` / ``py.typed`` file declared by the workspace's Python packages.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
from pathlib import Path, PurePath, PurePosixPath
import re
import sys
import tarfile
import tomllib
import zipfile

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


def normalize(wheel: Path, workspace: PurePath | str) -> bool:
    """Rename the workspace root inside the wheel's SBOMs; whether the wheel changed."""
    old = _file_uri_pattern(workspace)
    new = PurePosixPath(WORKSPACE).as_uri().encode()
    with zipfile.ZipFile(wheel) as z:
        entries = [(info, z.read(info)) for info in z.infolist()]
    changed = {}
    for info, data in entries:
        if "/sboms/" in info.filename:
            normalized = old.sub(new, data)
            if normalized != data:
                changed[info.filename] = normalized
    if not changed:
        return False
    record = next(info.filename for info, _ in entries if info.filename.endswith(".dist-info/RECORD"))
    lines = []
    for line in next(data for info, data in entries if info.filename == record).decode().splitlines():
        name = line.split(",", 1)[0]
        if name in changed:
            digest = base64.urlsafe_b64encode(hashlib.sha256(changed[name]).digest()).rstrip(b"=").decode()
            line = f"{name},sha256={digest},{len(changed[name])}"
        lines.append(line)
    changed[record] = ("\n".join(lines) + "\n").encode()
    rewritten = io.BytesIO()
    with zipfile.ZipFile(rewritten, "w") as out:
        for info, data in entries:
            out.writestr(info, changed.get(info.filename, data))
    wheel.write_bytes(rewritten.getvalue())
    return True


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
    ap.add_argument("action", choices=["rustflags", "normalize", "check", "check-wheel-typing"])
    ap.add_argument("artifacts", nargs="*", type=Path)
    ap.add_argument("--workspace", type=Path, default=Path.cwd())
    ap.add_argument("--cargo-home", type=Path, default=None)
    args = ap.parse_args()
    home = args.cargo_home or cargo_home()
    if args.action == "rustflags":
        print(" ".join(rustflags(args.workspace, home)))
        return 0
    if not args.artifacts:
        ap.error("no artifacts given")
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
