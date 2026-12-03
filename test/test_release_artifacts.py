"""`scripts/release_artifacts.py`: no build-machine path ships.

rustc remaps the workspace and the Cargo home to fixed names, the SBOM maturin
writes names the remapped workspace (with the wheel's RECORD updated), and every
file of a wheel or an sdist is checked for a build-machine path before it ships.
"""

import base64
import hashlib
import io
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tarfile
import zipfile

import pytest

from scripts import build_release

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

TYPING_FILES = ("volas_rs/__init__.pyi", "volas/_timestamp.pyi", "volas/py.typed")


@pytest.mark.parametrize("missing", TYPING_FILES)
def test_local_build_refuses_a_wheel_missing_any_typing_file(tmp_path, monkeypatch, missing):
    def build_wheel(command, log, root, env):
        output = Path(command[command.index("--out") + 1])
        output.mkdir()
        wheel(output / "volas-1-py3-none-any.whl", {
            name: b"" for name in (*TYPING_FILES, "unrelated.pyi") if name != missing
        })
        log.touch()

    def install(*args):
        pytest.fail(f"the wheel reached installation without {missing}")

    monkeypatch.setattr(build_release, "resolved_flags", lambda *args: [])
    monkeypatch.setattr(build_release, "tool_environment", lambda config: {})
    monkeypatch.setattr(build_release, "run", build_wheel)
    monkeypatch.setattr(build_release, "validate_argv", lambda *args: None)
    monkeypatch.setattr(build_release, "install", install)
    identity = {"configuration": {"flags": [], "tools": {"linker": {"path": "cc"}}}}
    with pytest.raises(ValueError, match=re.escape(missing)):
        build_release.build(ROOT, tmp_path / "artifacts", "normal", "test-target", identity)


def test_wheel_typing_files_follow_the_workspace_packaging_layout(tmp_path):
    assert R.wheel_typing_files(ROOT) == set(TYPING_FILES)

    with pytest.raises(ValueError, match="missing pyproject.toml"):
        R.wheel_typing_files(tmp_path)

    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n[tool.maturin]\npython-packages = ["pkg"]\n'
    )
    (minimal / "pkg/__pycache__").mkdir(parents=True)
    (minimal / "pkg/__init__.py").write_text("")
    (minimal / "pkg/extra.pyi").write_text("x: int\n")
    (minimal / "pkg/py.typed").write_text("")
    (minimal / "pkg/__pycache__/ignored.pyi").write_text("")
    assert R.wheel_typing_files(minimal) == {"demo/__init__.pyi", "pkg/extra.pyi", "pkg/py.typed"}

    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "pyproject.toml").write_text("[tool.maturin]\n")
    with pytest.raises(ValueError, match="extension module name"):
        R.wheel_typing_files(nameless)


def test_the_sbom_names_the_remapped_workspace_and_the_record_follows(tmp_path):
    workspace = PurePosixPath(WORKSPACE)
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {
        "volas/__init__.py": b"",
        "volas-1.dist-info/sboms/volas-python.cyclonedx.json": SBOM,
    })
    assert R.normalize(whl, workspace)
    with zipfile.ZipFile(whl) as z:
        sbom = z.read("volas-1.dist-info/sboms/volas-python.cyclonedx.json")
        record = z.read("volas-1.dist-info/RECORD").decode()
    assert sbom == SBOM.replace(f"file://{WORKSPACE}".encode(), b"file:///volas")
    assert record_line("volas-1.dist-info/sboms/volas-python.cyclonedx.json", sbom) in record.splitlines()
    assert not R.normalize(whl, workspace)
    R.check([whl], workspace, CARGO_HOME)


WORKSPACE_URIS = [
    (PurePosixPath("/home/build agent/volas"), "file:///home/build%20agent/volas"),
    (PurePosixPath("/home/builder/雪 @100%"), "file:///home/builder/%E9%9B%AA%20@100%25"),
    (PureWindowsPath(r"D:\a\volas\volas"), "file:///D:/a/volas/volas"),
    (PureWindowsPath(r"d:\a\volas @雪"), "file:///D:/a/volas%20@%e9%9b%aa"),
    (PureWindowsPath(r"D:\a\volas @雪"), "file:///d:/a/volas%20%40%E9%9B%AA"),
]


@pytest.mark.parametrize(("workspace", "uri"), WORKSPACE_URIS)
def test_normalize_rewrites_absolute_workspace_uris(tmp_path, workspace, uri):
    name = "volas-1.dist-info/sboms/volas-python.cyclonedx.json"
    sbom = f'{{"bom-ref": "path+{uri}/crates/volas-python#1"}}'.encode()
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {name: sbom, "data.txt": b"unchanged"})
    assert R.normalize(whl, workspace)
    normalized = b'{"bom-ref": "path+file:///volas/crates/volas-python#1"}'
    with zipfile.ZipFile(whl) as z:
        assert z.read(name) == normalized
        assert z.read("data.txt") == b"unchanged"
        assert record_line(name, normalized) in z.read("volas-1.dist-info/RECORD").decode().splitlines()
    assert not R.normalize(whl, workspace)
    R.check([whl], workspace, CARGO_HOME)


@pytest.mark.parametrize(("workspace", "uri"), WORKSPACE_URIS)
def test_check_rejects_absolute_workspace_uris(tmp_path, workspace, uri):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {
        "volas-1.dist-info/sboms/s.json": f'{{"bom-ref": "path+{uri}/crates/volas-python#1"}}'.encode(),
    })
    with pytest.raises(ValueError, match="volas-1.dist-info/sboms/s.json"):
        R.check([whl], workspace, CARGO_HOME)


@pytest.mark.parametrize("leak", [r"d:\a\volas\volas\src\lib.rs", "d:/a/volas/volas/src/lib.rs"])
def test_check_rejects_workspace_paths_with_another_drive_case(tmp_path, leak):
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas_rs/volas_rs.pyd": leak.encode()})
    with pytest.raises(ValueError, match="volas_rs/volas_rs.pyd"):
        R.check([whl], PureWindowsPath(r"D:\a\volas\volas"), CARGO_HOME)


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
    workspace = tmp_path / "workspace"
    sbom = SBOM.replace(PurePosixPath(WORKSPACE).as_uri().encode(), workspace.as_uri().encode())
    whl = wheel(tmp_path / "volas-1-py3-none-any.whl", {"volas-1.dist-info/sboms/s.json": sbom})
    out = subprocess.check_output([*script, "normalize", "--workspace", str(workspace), str(whl)], text=True)
    assert "SBOM normalized" in out
    ok = subprocess.run([*script, "check", "--workspace", str(workspace), "--cargo-home", CARGO_HOME, str(whl)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = wheel(tmp_path / "volas-2-py3-none-any.whl", {"x.so": f"{CARGO_HOME}/registry/x".encode()})
    failed = subprocess.run([*script, "check", "--workspace", WORKSPACE, "--cargo-home", CARGO_HOME, str(bad)], capture_output=True, text=True)
    assert failed.returncode == 1 and "x.so" in failed.stderr
    assert subprocess.run([*script, "check"], capture_output=True).returncode == 2
