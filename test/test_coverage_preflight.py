"""Only a release wheel built from the current sources can enter a test gate."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import build_install
from scripts.build_config import source_hash

ROOT = Path(__file__).resolve().parents[1]


def installed_release(tmp_path, monkeypatch):
    """A verified release install of the sources under `tmp_path`."""
    for name in ("Cargo.toml", "Cargo.lock", "pyproject.toml"):
        (tmp_path / name).write_text("")
    site = tmp_path / "site"
    site.mkdir()
    wheel = tmp_path / "volas.whl"
    wheel.write_bytes(b"wheel")
    native = site / "volas_rs.so"
    native.write_bytes(b"native")
    monkeypatch.setattr(build_install.sysconfig, "get_path", lambda _: str(site))
    monkeypatch.setattr(build_install, "native_path", lambda: native)
    manifest = {
        "identity": {"source": source_hash(tmp_path)},
        "wheel": str(wheel),
        "wheel_sha256": build_install.digest(wheel),
        "native_sha256": build_install.digest(native),
    }
    (site / build_install.MANIFEST).write_text(json.dumps(manifest))
    return wheel


@pytest.mark.parametrize("edited", ["Cargo.toml", "crates/volas-core/src/lib.rs", "volas/__init__.py"])
def test_coverage_snapshot_refuses_a_wheel_after_source_changes(tmp_path, monkeypatch, edited):
    wheel = installed_release(tmp_path, monkeypatch)
    snapshot = tmp_path / "snapshot.json"
    assert build_install.save(snapshot, tmp_path) == str(wheel)
    original = snapshot.read_bytes()

    (tmp_path / edited).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / edited).write_text("# edited but not rebuilt\n")
    rejected = tmp_path / "stale.json"
    with pytest.raises(ValueError, match=r"build provenance mismatch.*make build"):
        build_install.save(rejected, tmp_path)
    assert not rejected.exists()
    assert snapshot.read_bytes() == original


def test_a_release_without_source_identity_is_refused(tmp_path, monkeypatch):
    installed_release(tmp_path, monkeypatch)
    manifest = tmp_path / "site" / build_install.MANIFEST
    data = json.loads(manifest.read_text())
    del data["identity"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="build provenance mismatch"):
        build_install.save(tmp_path / "snapshot.json", tmp_path)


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
