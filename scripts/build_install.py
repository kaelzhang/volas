#!/usr/bin/env python3
"""Own installed build identities, their uninstall lifetime and coverage snapshots."""

import argparse
import base64
import csv
import hashlib
import importlib
import json
from pathlib import Path

import sys
import sysconfig

if __package__:
    from . import build_config as processes
else:
    import build_config as processes

MANIFEST = "volas-build.json"


def _installed_site():
    """The interpreter's installation directory for the binary volas wheel."""
    return Path(sysconfig.get_path("platlib"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(site, data):
    """Register the sidecar as distribution-owned, so pip replacement removes it.

    This includes unwrapped `maturin develop`: no special wrapper or import-time
    repair is needed to invalidate a release identity on non-release installs.
    """
    site = Path(site)
    records = list(site.glob("volas-*.dist-info/RECORD"))
    if len(records) != 1:
        raise ValueError(f"expected one installed volas RECORD: {records}")
    path = site / MANIFEST
    path.write_text(json.dumps(data, indent=2) + "\n")
    with records[0].open(newline="") as f:
        rows = [row for row in csv.reader(f) if row[0] != MANIFEST]
    encoded = (
        base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
        .rstrip(b"=")
        .decode()
    )
    rows.append([MANIFEST, "sha256=" + encoded, str(path.stat().st_size)])
    with records[0].open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def native_path():
    module = importlib.import_module("volas_rs")
    if not module.__file__.endswith((".so", ".pyd")):
        module = importlib.import_module("volas_rs.volas_rs")
    return Path(module.__file__)


def verify(data):
    if digest(data["wheel"]) != data["wheel_sha256"]:
        raise ValueError("release wheel hash mismatch")
    if digest(native_path()) != data["native_sha256"]:
        raise ValueError("installed native library hash mismatch")


def installed_release(root):
    """Return the verified release install built from the sources under `root`.

    None when no release-owner install is present (for example after maturin
    develop). A release from other sources is never a test subject.
    """
    path = _installed_site() / MANIFEST
    if not path.exists():
        return None
    snapshot = path.read_bytes()
    data = json.loads(snapshot)
    if data.get("identity", {}).get("source") != processes.source_hash(root):
        raise ValueError(
            "build provenance mismatch: the installed release wheel is from different "
            "sources. Run make build with the same PYTHON and your intended BUILD_OPT."
        )
    verify(data)
    return data["wheel"], snapshot


def save(destination, root):
    """Coverage validates before replacing, and protects an independent copy."""
    release = installed_release(root)
    if release is None:
        return ""
    wheel, snapshot = release
    Path(destination).write_bytes(snapshot)
    return wheel


def install(data):
    if digest(data["wheel"]) != data["wheel_sha256"]:
        raise ValueError("release wheel hash mismatch")
    processes.run_child(
        [sys.executable, "-m", "pip", "install", data["wheel"]],
        check=True,
    )
    # Resolve missing dependencies first, keeping compatible installed versions.
    # Reinstall only this wheel so debug/coverage bytes cannot survive pip's
    # same-version shortcut, without forcing unrelated dependency replacements.
    processes.run_child(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--force-reinstall",
            data["wheel"],
        ],
        check=True,
    )
    verify(data)
    publish(_installed_site(), data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    commands.add_parser("check")
    for command in ("save", "install", "restore"):
        commands.add_parser(command).add_argument("snapshot", type=Path)
    args = ap.parse_args()
    try:
        if args.action == "check":
            installed_release(Path.cwd())
        elif args.action == "save":
            wheel = save(args.snapshot, Path.cwd())
            if wheel:
                print(wheel)
        else:
            install(json.loads(args.snapshot.read_text()))
    except ValueError as error:
        ap.exit(1, f"error: {error}\n")
