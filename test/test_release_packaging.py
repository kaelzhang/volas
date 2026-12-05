"""What the published wheels and sdist are built from and carry.

- Every build targets the baseline CPU of its platform: no Cargo configuration adds
  target features (the FMA kernels choose their instructions at run time, see
  `volas_numeric::isa`), so a wheel and a build from the sdist compile the same code.
- Every publishable Rust crate carries the project's license text.
- The package metadata names the platforms the extension is built for, the
  development dependencies are dependency groups (not published extras), the sdist
  carries the toolchain pin, the stub ships once, and the notices of the linked
  third-party crates ship in every distribution.
"""

import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile

import yaml

from scripts.build_config import source_inputs
from scripts.third_party_licenses import metadata, notice_files
from test.pgo_toolchain import clean_env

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


def test_every_publishable_crate_ships_the_project_license(tmp_path):
    env = clean_env()
    workspace = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--offline", "--no-deps"],
        cwd=ROOT, env=env,
    ))
    packages = [
        package for package in workspace["packages"]
        if package["id"] in workspace["workspace_members"]
        and (package["publish"] is None or "crates-io" in package["publish"])
    ]
    assert "volas-numeric" in {package["name"] for package in packages}
    selection = [f"--package={package['name']}" for package in packages]
    target = tmp_path / "target"
    subprocess.run(
        ["cargo", "package", "--locked", "--offline", "--allow-dirty", "--no-verify",
         "--target-dir", str(target), *selection],
        cwd=ROOT, env=env, check=True,
    )

    license_text = (ROOT / "LICENSE").read_bytes()
    for package in packages:
        stem = f"{package['name']}-{package['version']}"
        with tarfile.open(target / "package" / f"{stem}.crate") as archive:
            license_path = f"{stem}/LICENSE"
            assert license_path in archive.getnames(), f"{stem} is missing LICENSE"
            assert archive.getmember(license_path).isfile(), license_path
            assert archive.extractfile(license_path).read() == license_text, license_path


def test_every_shipped_source_file_is_fingerprinted(tmp_path):
    maturin = [sys.executable, "-m", "maturin"]
    for args in (["sdist"], ["build", "--locked", "--strip", "--interpreter", sys.executable]):
        result = subprocess.run(
            [*maturin, *args, "--out", str(tmp_path)], cwd=ROOT, env=clean_env(),
            capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    covered = {path.relative_to(ROOT).as_posix() for path in source_inputs(ROOT)}
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as sdist:
        sdist_inputs = {member.name.split("/", 1)[1] for member in sdist if member.isfile()}
    assert sdist_inputs - covered == {"PKG-INFO"}
    assert {"crates/volas-numeric/" + name for name in ("Cargo.toml", "LICENSE", "src/lib.rs")} <= sdist_inputs
    stub_sources = {
        "volas_rs/__init__.pyi": "volas_rs.pyi",
        "volas/_timestamp.pyi": "volas/_timestamp.pyi",
    }
    assert set(stub_sources.values()) | {"rust-toolchain.toml", "volas/py.typed"} <= sdist_inputs

    module = PYPROJECT["tool"]["maturin"]["module-name"]
    with zipfile.ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        assert sorted(name for name in wheel.namelist() if name.endswith(".pyi")) == sorted(stub_sources)
        for marker in ("volas_rs/py.typed", "volas/py.typed"):
            assert wheel.namelist().count(marker) == 1
        for name, source in stub_sources.items():
            assert wheel.read(name) == (ROOT / source).read_bytes()
        wheel_inputs = set()
        for entry in wheel.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            package, _, relative = name.partition("/")
            if (ROOT / name).is_file():
                wheel_inputs.add(name)
            elif package.endswith(".dist-info"):
                if relative == "METADATA":
                    # The README is embedded in the description, not a separate file.
                    assert (ROOT / PYPROJECT["project"]["readme"]).read_bytes().strip() in wheel.read(entry)
                    wheel_inputs.add(PYPROJECT["project"]["readme"])
                elif relative.startswith("licenses/"):
                    wheel_inputs.add(relative.removeprefix("licenses/"))
                elif relative not in {"WHEEL", "RECORD"} and not relative.startswith("sboms/"):
                    wheel_inputs.add(name)
            elif name == f"{module}/__init__.pyi":
                wheel_inputs.add(f"{module}.pyi")
            elif name not in {f"{module}/__init__.py", f"{module}/py.typed"} and not (
                package == module and relative.startswith(f"{module}.")
                and name.endswith((".so", ".pyd"))
            ):
                wheel_inputs.add(name)
    assert not (wheel_inputs - covered), sorted(wheel_inputs - covered)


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
    for crate in ("arrow-array", "pyo3", "numpy", "ndarray", "num-bigint"):
        assert f"\n{crate} " in text, crate
    assert "\nvolas-numeric " not in text and "\nvolas-core " not in text and "\npyo3-macros " not in text


def test_notices_include_spdx_license_filenames_with_underscores(tmp_path):
    license_name = "LICENSE-Apache-2.0_WITH_LLVM-exception"
    notice = tmp_path / license_name
    notice.write_text("Apache License with LLVM exception")
    package = {"manifest_path": str(tmp_path / "Cargo.toml"), "license_file": None}
    assert notice_files(package) == [notice]

    text = (ROOT / "THIRD-PARTY-LICENSES.txt").read_text()
    sections = text.split("=" * 79 + "\n")
    for crate in ("wasip2", "wit-bindgen"):
        section = next(section for section in sections if section.startswith(crate + " "))
        assert f"--- {license_name} ---" in section, crate


def test_python_metadata_matches_locked_pyo3_and_build_matrices():
    ffi = next(package for package in metadata()["packages"] if package["name"] == "pyo3-ffi")
    source = Path(ffi["manifest_path"]).with_name("build.rs").read_text()
    supported = source.split("const SUPPORTED_VERSIONS_CPYTHON", 1)[1].split("};", 1)[0]
    version = r"PythonVersion\s*\{\s*major:\s*3,\s*minor:\s*(\d+)"
    constants = dict(re.findall(r"const (\w+): PythonVersion = " + version, source))
    bounds = dict(re.findall(r"(min|max):\s*(\w+)\s*,", supported))
    if bounds:
        pyo3_min, pyo3_max = (int(constants[bounds[key]]) for key in ("min", "max"))
    else:
        pyo3_min, pyo3_max = map(int, re.findall(r"(?:min|max):\s*" + version, supported))

    python_min = 11
    project = PYPROJECT["project"]
    assert pyo3_min <= python_min <= pyo3_max
    assert project["requires-python"] == f">=3.{python_min},<3.{pyo3_max + 1}"

    expected = [f"3.{minor}" for minor in range(python_min, pyo3_max + 1)]
    prefix = "Programming Language :: Python :: "
    classifiers = [c.removeprefix(prefix) for c in project["classifiers"] if re.fullmatch(prefix + r"3\.\d+", c)]
    assert classifiers == expected
    for name, job in [("ci", "test"), ("release", "build-wheels")]:
        workflow = yaml.safe_load((ROOT / ".github/workflows" / f"{name}.yml").read_text())
        assert workflow["jobs"][job]["strategy"]["matrix"]["python-version"] == expected, name


def test_release_docs_identify_the_numeric_crate_in_the_distribution():
    release = (ROOT / "DEVELOPMENT.md").read_text().split("### Benchmark & web report", 1)[0]
    assert re.search(r"`volas-numeric` (?:is published|goes) first", release)
    assert "`num-bigint`" in release
