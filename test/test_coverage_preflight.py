"""Only a release wheel built from the current sources can enter a test gate."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import build_config, build_install
from scripts.build_config import source_hash

ROOT = Path(__file__).resolve().parents[1]


def installed_release(tmp_path, monkeypatch, *, prepare=None):
    """A verified release install of the sources under `tmp_path`."""
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "rust-toolchain.toml", "volas_rs.pyi", "README.md",
                 "LICENSE", "THIRD-PARTY-LICENSES.txt"):
        shutil.copyfile(ROOT / name, source / name)
    (source / "Cargo.toml").write_text(
        '[workspace]\nresolver = "2"\nmembers = ["crates/volas-core", "crates/volas-python"]\n'
    )
    lock = "version = 4\n"
    for name in ("volas-core", "volas-python"):
        package = f'name = "{name}"\nversion = "0.0.0"\n'
        crate = source / "crates" / name
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text('[package]\n' + package + 'edition = "2021"\n')
        (crate / "src/lib.rs").touch()
        lock += "\n[[package]]\n" + package
    (source / "Cargo.lock").write_text(lock)
    (source / "volas").mkdir()
    (source / "volas/__init__.py").touch()
    (source / "volas/py.typed").touch()
    support = source / "crates/volas-python/tests/entry_budget/python.c"
    support.parent.mkdir(parents=True)
    support.touch()
    monkeypatch.setenv("CARGO_HOME", str(tmp_path / "cargo-home"))
    if prepare:
        prepare(source)
    site = tmp_path / "site"
    site.mkdir()
    wheel = tmp_path / "volas.whl"
    wheel.write_bytes(b"wheel")
    native = site / "volas_rs.so"
    native.write_bytes(b"native")
    monkeypatch.setattr(build_install.sysconfig, "get_path", lambda _: str(site))
    monkeypatch.setattr(build_install, "native_path", lambda: native)
    manifest = {
        "identity": {"source": source_hash(source)},
        "wheel": str(wheel),
        "wheel_sha256": build_install.digest(wheel),
        "native_sha256": build_install.digest(native),
    }
    (site / build_install.MANIFEST).write_text(json.dumps(manifest))
    return source, wheel


@pytest.mark.parametrize("edited", ["Cargo.toml", "crates/volas-core/src/lib.rs", "volas/__init__.py"])
def test_coverage_snapshot_refuses_a_wheel_after_source_changes(tmp_path, monkeypatch, edited):
    source, wheel = installed_release(tmp_path, monkeypatch)
    snapshot = tmp_path / "snapshot.json"
    assert build_install.save(snapshot, source) == str(wheel)
    original = snapshot.read_bytes()

    path = source / edited
    path.write_bytes(path.read_bytes() + b"\n")
    rejected = tmp_path / "stale.json"
    with pytest.raises(ValueError, match=r"build provenance mismatch.*make build"):
        build_install.save(rejected, source)
    assert not rejected.exists()
    assert snapshot.read_bytes() == original


@pytest.mark.parametrize("edited", [
    "volas_rs.pyi", "README.md", "LICENSE", "THIRD-PARTY-LICENSES.txt", "volas/py.typed",
    "crates/volas-python/tests/entry_budget/python.c",
])
def test_installed_release_refuses_a_wheel_after_a_packaging_input_changes(
    tmp_path, monkeypatch, edited,
):
    source, wheel = installed_release(tmp_path, monkeypatch)
    assert build_install.installed_release(source)[0] == str(wheel)

    path = source / edited
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="build provenance mismatch"):
        build_install.installed_release(source)


def test_a_new_file_matching_a_wheel_include_invalidates_the_installed_release(tmp_path, monkeypatch):
    def declare_include(source):
        pyproject = source / "pyproject.toml"
        text = pyproject.read_text().replace(
            "\ninclude = [\n", '\ninclude = [\n  { path = "payload/**/*.txt", format = "wheel" },\n'
        )
        pyproject.write_text(text)

    source, wheel = installed_release(tmp_path, monkeypatch, prepare=declare_include)
    assert build_install.installed_release(source)[0] == str(wheel)
    data = source / "payload/nested/data.txt"
    data.parent.mkdir(parents=True)
    data.write_text("new wheel input")
    with pytest.raises(ValueError, match="build provenance mismatch"):
        build_install.installed_release(source)


def test_editing_the_active_release_driver_invalidates_the_installed_release(tmp_path, monkeypatch):
    driver = tmp_path / "driver"
    shutil.copytree(ROOT / "scripts", driver / "scripts")
    for name in ("rust-toolchain.toml", "test/bench_workloads.py", "test/pgo_inventory.json",
                 "test/bench_tf_live.py", "test/bench_first_cache.py"):
        path = driver / name
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    monkeypatch.setattr(build_config, "__file__", str(driver / "scripts/build_config.py"))
    source, wheel = installed_release(tmp_path, monkeypatch)
    assert build_install.installed_release(source)[0] == str(wheel)
    with (driver / "scripts/release_artifacts.py").open("a") as script:
        script.write("\n# edited release driver\n")
    with pytest.raises(ValueError, match="build provenance mismatch"):
        build_install.installed_release(source)


def test_a_release_without_source_identity_is_refused(tmp_path, monkeypatch):
    source, _ = installed_release(tmp_path, monkeypatch)
    manifest = tmp_path / "site" / build_install.MANIFEST
    data = json.loads(manifest.read_text())
    del data["identity"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="build provenance mismatch"):
        build_install.save(tmp_path / "snapshot.json", source)


def test_coverage_checks_provenance_before_any_suite():
    lines = (ROOT / "scripts/coverage.sh").read_text().splitlines()
    code = [line for line in lines if not line.lstrip().startswith("#")]

    def first(command):
        return next(i for i, line in enumerate(code) if command in line)

    save = first("scripts/build_install.py save")
    for later in ("-m pytest", "test_python_budgets.py", "cargo "):
        assert save < first(later), f"coverage.sh checks provenance after {later!r}"


def stale_install(tmp_path):
    """Environment whose purelib holds a release manifest of other sources.

    The wheel and native hashes are valid, so only provenance can refuse it.
    """
    site = tmp_path / "site"
    site.mkdir()
    wheel = tmp_path / "volas.whl"
    wheel.write_bytes(b"wheel")
    (site / build_install.MANIFEST).write_text(json.dumps({
        "identity": {"source": "sources of an older tree"},
        "wheel": str(wheel),
        "wheel_sha256": build_install.digest(wheel),
        "native_sha256": build_install.digest(build_install.native_path()),
    }))
    (tmp_path / "sitecustomize.py").write_text(
        f"import sysconfig\nsysconfig.get_path = lambda _: {str(site)!r}\n"
    )
    return dict(os.environ, PYTHONPATH=str(tmp_path))


def test_coverage_entry_refuses_a_stale_release(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    result = subprocess.run(
        [sys.executable, "scripts/build_install.py", "save", str(snapshot)],
        cwd=ROOT, env=stale_install(tmp_path), capture_output=True, text=True,
    )
    assert result.returncode != 0, result.stdout
    assert "build provenance mismatch" in result.stderr
    assert not snapshot.exists()


def test_quick_tests_refuse_a_stale_release(tmp_path):
    result = subprocess.run(
        ["make", "-C", str(ROOT), "test-quick", "PYTHON=" + sys.executable,
         "PYTEST=false"],
        env=stale_install(tmp_path), capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "build provenance mismatch" in result.stderr
