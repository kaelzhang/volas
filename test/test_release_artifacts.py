"""`scripts/release_artifacts.py`: no build-machine path ships.

rustc remaps the workspace and the Cargo home to fixed names, the SBOM maturin
writes names the remapped workspace (with the wheel's RECORD updated), and every
file of a wheel or an sdist is checked for a build-machine path before it ships.
"""

import base64
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_artifacts as R  # noqa: E402

WORKSPACE = "/home/builder/src/volas"
CARGO_HOME = "/home/builder/.cargo"


def test_rustc_remaps_the_workspace_then_the_cargo_home():
    assert R.rustflags(WORKSPACE, CARGO_HOME) == [
        f"--remap-path-prefix={WORKSPACE}=/volas",
        f"--remap-path-prefix={CARGO_HOME}=/cargo",
    ]


def record_line(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def wheel(path, files):
    files = dict(files)
    record = "volas-1.dist-info/RECORD"
    files[record] = ("\n".join([*(record_line(n, d) for n, d in files.items()), f"{record},,"]) + "\n").encode()
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def sdist(path, files):
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


SBOM = f'{{"bom-ref": "path+file://{WORKSPACE}/crates/volas-core#1", "purl": "pkg:cargo/volas-core@1?download_url=file://."}}'.encode()


def test_the_sbom_names_the_remapped_workspace_and_the_record_follows(tmp_path):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {
        "volas/__init__.py": b"",
        "volas-1.dist-info/sboms/volas-python.cyclonedx.json": SBOM,
    })
    assert R.normalize(whl, WORKSPACE)
    with zipfile.ZipFile(whl) as z:
        sbom = z.read("volas-1.dist-info/sboms/volas-python.cyclonedx.json")
        record = z.read("volas-1.dist-info/RECORD").decode()
    assert sbom == SBOM.replace(f"file://{WORKSPACE}".encode(), b"file:///volas")
    assert record_line("volas-1.dist-info/sboms/volas-python.cyclonedx.json", sbom) in record.splitlines()
    assert not R.normalize(whl, WORKSPACE)
    R.check([whl], WORKSPACE, CARGO_HOME)


@pytest.mark.parametrize("leak", [
    f"{WORKSPACE}/crates/volas-core/src/lib.rs",
    f"{CARGO_HOME}/registry/src/index.crates.io-0/arrow-55/src/lib.rs",
    "/root/.cargo/registry/src/index.crates.io-0/pyo3-0.25/src/err.rs",
    "C:\\Users\\runner\\.cargo\\registry\\src\\pyo3\\src\\err.rs",
    "/opt/.rustup/toolchains/1.96.0/lib/rustlib/src/rust/library/core/src/panic.rs",
    str(Path.home() / "notes.txt"),
])
def test_a_build_machine_path_in_any_artifact_fails_the_release(tmp_path, leak):
    payload = b"\0\x7fELF panic at " + leak.encode() + b":12:5\0"
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.so": payload})
    with pytest.raises(ValueError, match="volas_rs/volas_rs.so"):
        R.check([whl], WORKSPACE, CARGO_HOME)
    tgz = sdist(tmp_path / "volas-1.tar.gz", {"volas-1/PKG-INFO": payload})
    with pytest.raises(ValueError, match="volas-1/PKG-INFO"):
        R.check([tgz], WORKSPACE, CARGO_HOME)


def test_remapped_paths_and_relative_sources_pass(tmp_path):
    clean = b"/cargo/registry/src/index.crates.io-0/arrow-55/src/lib.rs crates/volas-core/src/lib.rs /rustc/0/library/core/src/panic.rs"
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.so": clean})
    tgz = sdist(tmp_path / "volas-1.tar.gz", {"volas-1/crates/volas-core/src/lib.rs": clean})
    R.check([whl, tgz], WORKSPACE, CARGO_HOME)
    with pytest.raises(ValueError, match="not a wheel or an sdist"):
        R.check([tmp_path / "volas.zip"], WORKSPACE, CARGO_HOME)


def test_the_command_line_runs_each_step(tmp_path):
    script = [sys.executable, str(ROOT / "scripts/release_artifacts.py")]
    flags = subprocess.check_output([*script, "rustflags", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME], text=True)
    assert flags.split() == R.rustflags(WORKSPACE, CARGO_HOME)
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas-1.dist-info/sboms/s.json": SBOM})
    out = subprocess.check_output([*script, "normalize", "--workspace", WORKSPACE, str(whl)], text=True)
    assert "SBOM normalized" in out
    ok = subprocess.run([*script, "check", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME, str(whl)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = wheel(tmp_path / "volas-2-py3-none-any.whl", {"x.so": f"{CARGO_HOME}/registry/x".encode()})
    failed = subprocess.run([*script, "check", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME, str(bad)], capture_output=True, text=True)
    assert failed.returncode == 1 and "x.so" in failed.stderr
    assert subprocess.run([*script, "check"], capture_output=True).returncode == 2
