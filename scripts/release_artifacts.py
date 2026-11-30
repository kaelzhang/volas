#!/usr/bin/env python3
"""Release artifacts carry no build-machine path.

One owner for the three steps every published wheel and sdist goes through, in the
release workflow and in a local release build alike:

- ``rustflags``: the ``--remap-path-prefix`` flags that make rustc write the
  workspace and the Cargo home (the registry sources of the dependencies) under fixed
  names, ``/volas`` and ``/cargo``, instead of the build machine's directories;
- ``normalize``: the CycloneDX SBOM maturin puts in a wheel names the workspace
  crates by their absolute source path; the workspace root is renamed ``/volas``
  there too, and the wheel's RECORD entry is updated;
- ``check``: every file of each wheel or sdist is searched for the workspace root,
  the Cargo home and the home directory of this machine, and for a Cargo or rustup
  directory under any root; a match fails the release.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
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


def _spellings(path: Path | str) -> set[bytes]:
    text = str(path).rstrip("/\\")
    forms = {text, text.replace("\\", "/"), text.replace("/", "\\")}
    return {f.encode() for f in forms if len(f) > 1}


def normalize(wheel: Path, workspace: Path | str) -> bool:
    """Rename the workspace root inside the wheel's SBOMs; whether the wheel changed."""
    old = f"file://{PurePosixPath(Path(workspace).as_posix())}".encode()
    new = f"file://{WORKSPACE}".encode()
    with zipfile.ZipFile(wheel) as z:
        entries = [(info, z.read(info)) for info in z.infolist()]
    changed = {}
    for info, data in entries:
        if "/sboms/" in info.filename and old in data:
            changed[info.filename] = data.replace(old, new)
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


def leaks(artifact: Path, workspace: Path | str, home: Path | str) -> list[str]:
    """Each ``member: path`` of a build-machine path the artifact contains."""
    needles = _spellings(workspace) | _spellings(home) | _spellings(Path.home())
    needles |= {m.encode() for m in MARKERS}
    found = []
    for name, data in members(artifact):
        for needle in sorted(needles):
            if needle in data:
                found.append(f"{name}: {needle.decode()}")
    return found


def check(artifacts, workspace: Path | str, home: Path | str) -> None:
    found = [f"{a.name}: {leak}" for a in artifacts for leak in leaks(a, workspace, home)]
    if found:
        raise ValueError("build-machine paths in release artifacts:\n  " + "\n  ".join(found))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["rustflags", "normalize", "check"])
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
        check(args.artifacts, args.workspace, home)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"no build-machine paths in {len(args.artifacts)} artifact(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
