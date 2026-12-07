#!/usr/bin/env python3
"""Provisioning values and active-tool checks for existing CI entry points."""

import argparse
import re
from pathlib import Path

import sys
import subprocess

if __package__:
    from . import build_config as processes
    from .toolchain import CARGO_LLVM_COV, MYPY_REQUIREMENT, RUST, MATURIN, COMPONENTS, PIP, llvm_tool
else:
    import build_config as processes
    from toolchain import CARGO_LLVM_COV, MYPY_REQUIREMENT, RUST, MATURIN, COMPONENTS, PIP, llvm_tool


def check_pip():
    """`maturin develop` installs the `dev` dependency group with this pip."""
    found = processes.child_output(
        [sys.executable, "-m", "pip", "--version"], text=True,
    ).split()[1]
    version = re.match(r"(\d+)\.(\d+)", found)
    if not version or tuple(map(int, version.groups())) < tuple(map(int, PIP.split("."))):
        raise ValueError(
            f"requires pip >= {PIP} (dependency groups, `pip install --group`, "
            f"which maturin develop uses): {sys.executable} has pip {found}; "
            f"run: {sys.executable} -m pip install 'pip>={PIP}'"
        )
    return found


def check(rust_only=False, cargo_llvm_cov=False):
    rust = processes.child_output(["rustc", "-Vv"], text=True)
    fields = dict(line.split(": ", 1) for line in rust.splitlines() if ": " in line)
    if fields.get("release") != RUST:
        raise ValueError(f"requires rustc {RUST}: {rust}")
    cargo = processes.child_output(["cargo", "--version"], text=True).strip()
    if cargo.split()[1] != RUST:
        raise ValueError(f"requires cargo {RUST}: {cargo}")
    maturin = ""
    if not rust_only:
        print(f"pip {check_pip()}")
        maturin = processes.child_output(
            [sys.executable, "-m", "maturin", "--version"],
            text=True,
        ).strip()
        if maturin != f"maturin {MATURIN}":
            raise ValueError(f"requires maturin {MATURIN}: {maturin}")
    sysroot = Path(
        processes.child_output(["rustc", "--print", "sysroot"], text=True).strip()
    )
    for name in ("llvm-profdata", "llvm-cov", "llvm-objdump"):
        path = llvm_tool(sysroot, fields["host"], name)
        if not path.is_file():
            raise ValueError(
                f"install llvm-tools-preview for Rust {RUST}: missing {path}"
            )
        version = processes.child_output([str(path), "--version"], text=True).strip()
        if fields["LLVM version"] not in version:
            raise ValueError(f"LLVM version mismatch: {path}: {version}")
        print(f"{path}: {version}")
    if cargo_llvm_cov:
        try:
            version = processes.child_output(
                ["cargo", "llvm-cov", "--version"], text=True,
                stderr=subprocess.STDOUT,
            ).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"install cargo-llvm-cov (same selector as the coverage job): {error.output}"
            ) from None
        if version != f"cargo-llvm-cov {CARGO_LLVM_COV}":
            raise ValueError(f"requires cargo-llvm-cov {CARGO_LLVM_COV}: {version}")
        print(version)
    print(f"rustc {RUST}; {cargo}; {maturin}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--versions",
        action="store_true",
        help="GitHub step outputs from the build owner",
    )
    ap.add_argument(
        "--rust-only", action="store_true", help="check Rust and its LLVM tools"
    )
    ap.add_argument("--pip", action="store_true",
                    help="check only the pip that maturin develop uses")
    ap.add_argument("--value", choices=["rust", "maturin", "components", "pip", "cargo-llvm-cov", "mypy"])
    ap.add_argument("--cargo-llvm-cov", action="store_true",
                    help="also check the Cargo plugin required by collected tests")
    args = ap.parse_args()
    values = {"rust": RUST, "maturin": MATURIN, "components": ",".join(COMPONENTS),
              "pip": PIP, "cargo-llvm-cov": CARGO_LLVM_COV, "mypy": MYPY_REQUIREMENT}
    if args.value:
        print(values[args.value])
        return
    if args.pip:
        try:
            check_pip()
        except ValueError as error:
            ap.exit(1, f"error: {error}\n")
        return
    if args.versions:
        print("\n".join(f"{key}={value}" for key, value in values.items()))
    else:
        check(args.rust_only, args.cargo_llvm_cov)


if __name__ == "__main__":
    main()
