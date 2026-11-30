"""What the published wheels and sdist are built from and carry.

- Every build targets the baseline CPU of its platform: no Cargo configuration adds
  target features (the FMA kernels choose their instructions at run time, see
  `volas_core::isa`), so a wheel and a build from the sdist compile the same code.
- The package metadata names the platforms the extension is built for, the
  development dependencies are dependency groups (not published extras), the sdist
  carries the toolchain pin, the stub ships once, and the notices of the linked
  third-party crates ship in every distribution.
"""

from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_no_cargo_configuration_adds_target_features():
    configs = [*ROOT.glob(".cargo/config*"), *ROOT.glob("crates/*/.cargo/config*")]
    for path in configs:
        text = path.read_text()
        assert "target-feature" not in text and "target-cpu" not in text, path
    for name in (".github/workflows/release.yml", "scripts/build_release.py", "scripts/build_config.py"):
        text = (ROOT / name).read_text()
        assert "target-feature=" not in text and "target-cpu=" not in text, name


def test_the_metadata_names_the_platforms_and_publishes_no_development_extras():
    project = PYPROJECT["project"]
    systems = {c for c in project["classifiers"] if c.startswith("Operating System ::")}
    assert systems == {
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
    }
    assert "optional-dependencies" not in project
    groups = PYPROJECT["dependency-groups"]
    assert set(groups) == {"dev", "benchmark"}
    assert "twine" not in groups["dev"]


def test_the_sdist_carries_the_toolchain_pin_and_the_stub_ships_once():
    # The stub enters the sdist only: in a wheel maturin places it as
    # volas_rs/__init__.pyi, and a wheel-format include would ship a second copy.
    maturin = PYPROJECT["tool"]["maturin"]
    assert maturin["include"] == [
        {"path": "volas_rs.pyi", "format": "sdist"},
        {"path": "rust-toolchain.toml", "format": "sdist"},
    ]


def test_the_declared_rust_version_is_the_toolchain_pin():
    pin = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]
    assert pin.startswith(workspace["rust-version"] + ".")
    for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        package = tomllib.loads(manifest.read_text())["package"]
        assert package["rust-version"] == {"workspace": True}, manifest


def test_the_third_party_notices_are_current_and_shipped():
    assert "THIRD-PARTY-LICENSES.txt" in PYPROJECT["project"]["license-files"]
    subprocess.run([sys.executable, "scripts/third_party_licenses.py", "--check"], cwd=ROOT, check=True)
    text = (ROOT / "THIRD-PARTY-LICENSES.txt").read_text()
    for crate in ("arrow-array", "pyo3", "numpy", "ndarray"):
        assert f"\n{crate} " in text, crate
    assert "\nvolas-core " not in text and "\npyo3-macros " not in text
