"""Read the repository's standard Rust and Python build-tool pins."""

from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]
RUST = TOOLCHAIN["channel"]
COMPONENTS = TOOLCHAIN["components"]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
BUILD_REQUIRES = PYPROJECT["build-system"]["requires"]
if len(BUILD_REQUIRES) != 1 or not re.fullmatch(
    r"maturin==\d+\.\d+\.\d+", BUILD_REQUIRES[0]
):
    raise ValueError("build-system.requires must pin exactly one maturin version")
MATURIN = BUILD_REQUIRES[0].split("==")[1]
# The first pip with PEP 735 dependency groups (`pip install --group`), which
# `maturin develop` uses to install the `dev` group.
PIP = "25.1"
CARGO_LLVM_COV = "0.8.7"
MYPY_REQUIREMENT = next(req for req in PYPROJECT["dependency-groups"]["dev"]
                        if req.startswith("mypy=="))


def executable_name(name: str, host: str) -> str:
    """Name of an executable shipped by Rust for this host."""
    return name + (".exe" if "-windows-" in host else "")


def llvm_tool(sysroot: Path, host: str, name: str) -> Path:
    """Locate an LLVM executable shipped for the active Rust host."""
    return sysroot / "lib/rustlib" / host / "bin" / executable_name(name, host)
